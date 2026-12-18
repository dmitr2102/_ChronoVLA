"""Разбор проверок этапа 2, шаг 2а (удержание и повтор): python3 report2a.py [подстрока имени файла]

Читает файлы results/*__{mhold*,mrep*,m3seen,mlift}__*.json (их пишет eval3.py). Ничего не запускает.

Удержание без срока («держи», записи «закончить» нет): состояние должно дожить до конца эпизода (поле keep).
Удержание (записи вида END): длительность состояния — от своего события (касание; куб поднят) до его конца
(касание прекратилось; куб опустился ниже +5 см) — минус заданная длительность. Отдельно: начало действия, по
действиям («подними и держи», «нажми и держи»), по длительности удержания.
Повтор (звенья цепочки): ошибка каждого касания относительно t_1 + i·P, где t_1 — первое своё касание; по номеру
звена — копится ли ошибка; число касаний; период по соседним касаниям.
"""
import glob
import json
import os
import sys

import numpy as np

DT = 0.05
TOL = 0.15 + 1e-9


def frac(k, n):
    return f"{k} из {n}" + (f" ({100 * k / n:.1f} %)".replace(".", ",") if n else "")


def med(x):
    return "—" if not len(x) else f"{np.median(x):+.2f}".replace(".", ",")


def hold_part(d, name):
    open_ = [e for e in d["episodes"] if e["ints"][0].get("keep") is not None]
    if open_:
        for act in ("lift", "tap"):
            sel = [e for e in open_ if e["ints"][0]["name"] == act]
            if sel:
                x = [e["ints"][0] for e in sel]
                print(f"  «держи» без срока — {dict(lift='подними и держи', tap='нажми и держи')[act]}: эпизодов {len(sel)}, действие начато "
                      f"в момент или сделано {sum(i['done'] is not None and (not i['timed'] or (i['err'] is not None and abs(i['err']) <= TOL)) for i in x)}, "
                      f"состояние дожило до конца эпизода {sum(bool(i['keep']) for i in x)}, эпизод целиком {sum(e['ok'] for e in sel)}")
    eps = [e for e in d["episodes"] if any(x.get("est") and x["asp"] == 2 for x in e["ints"])]
    if not eps:
        return
    print(f"\n  удержание — {name}: эпизодов с длительностью {len(eps)}")
    print("    | действие | эпизодов | начало в момент или сделано | своё событие было | конец в 0,15 с | в 0,05 с | раньше срока | позже "
          "| состояние не кончилось | ошибка длительности, с: медиана (от – до) | эпизод целиком |")
    print("    |---|---|---|---|---|---|---|---|---|---|---|")
    for act in ("lift", "tap", None):
        sel = [e for e in eps if act is None or e["ints"][0]["name"] == act]
        if not sel:
            continue
        st = [e["ints"][0] for e in sel]
        en = [next(x for x in e["ints"] if x.get("est") and x["asp"] == 2) for e in sel]
        err = np.array([x["err"] for x in en if x["err"] is not None])
        own = sum(x["own"] is not None for x in en)
        rng = f"{med(err)} ({err.min():+.2f} … {err.max():+.2f})".replace(".", ",") if len(err) else "—"
        print(f"    | {dict(lift='подними и держи', tap='нажми и держи').get(act, 'все')} | {len(sel)} | {frac(sum(x['ok'] for x in st), len(sel))} "
              f"| {own} | {frac(int(np.sum(np.abs(err) <= TOL)), len(sel))} | {int(np.sum(np.abs(err) <= 0.05 + 1e-9))} | "
              f"{int(np.sum(err < -TOL))} | {int(np.sum(err > TOL))} | {sum(x['own'] is not None and x['done'] is None for x in en)} | {rng} | "
              f"{frac(sum(e['ok'] for e in sel), len(sel))} |")
    # по длительности удержания
    rows = []
    for lo, hi in ((0, 5), (5, 12), (12, 31), (31, 10**6)):
        sel = [next(x for x in e["ints"] if x.get("est") and x["asp"] == 2) for e in eps]
        sel = [x for x in sel if lo <= x["sec"] < hi]
        if sel:
            rows.append(f"{lo}–{hi if hi < 10**6 else '…'} с: {sum(x['ok'] for x in sel)} из {len(sel)}")
    print("    по длительности удержания (конец в 0,15 с): " + "; ".join(rows))


def repeat_part(d, name):
    eps = [e for e in d["episodes"] if any(x.get("rep") for x in e["ints"])]
    if not eps:
        return
    links = [x for e in eps for x in e["ints"] if x.get("rep")]
    err = np.array([x["err"] for x in links if x["err"] is not None])
    print(f"\n  повтор — {name}: эпизодов {len(eps)}, звеньев цепочки {len(links)}")
    print(f"    эпизод целиком (первое нажатие, каждое звено в 0,15 с, касаний ровно K): {frac(sum(e['ok'] for e in eps), len(eps))}; "
          f"число касаний верно: {frac(sum(bool(e.get('count_ok')) for e in eps), len(eps))}; "
          f"первое нажатие: {frac(sum(e['ints'][0]['ok'] for e in eps), len(eps))}")
    print(f"    звенья: в 0,15 с {frac(int(np.sum(np.abs(err) <= TOL)), len(links))}, в 0,05 с {int(np.sum(np.abs(err) <= 0.05 + 1e-9))}, "
          f"нажатия нет {len(links) - len(err)}; ошибка, с: медиана {med(err)}, от {err.min() if len(err) else 0:+.2f} до "
          f"{err.max() if len(err) else 0:+.2f}".replace(".", ","))
    print("    | номер нажатия | звеньев | в 0,15 с | нажатия нет | средняя ошибка, с | медиана |ошибки|, с |")
    print("    |---|---|---|---|---|---|")
    for r in sorted({x["rep"] for x in links}):
        sel = [x for x in links if x["rep"] == r]
        e = np.array([x["err"] for x in sel if x["err"] is not None])
        print(f"    | {r + 1} | {len(sel)} | {sum(x['ok'] for x in sel)} | {len(sel) - len(e)} | "
              f"{(f'{e.mean():+.3f}' if len(e) else '—')} | {(f'{np.median(np.abs(e)):.3f}' if len(e) else '—')} |".replace(".", ","))
    # ошибка последнего нажатия относительно первого и период по соседним касаниям
    last = [max((x for x in e["ints"] if x.get("rep")), key=lambda x: x["rep"]) for e in eps]
    le = np.array([x["err"] for x in last if x["err"] is not None])
    per = []
    for e in eps:
        p = round(e["ints"][1]["sec"] / e["ints"][1]["rep"] / DT)
        t = e["touches"]
        per += [(b - a - p) * DT for a, b in zip(t, t[1:])] if e.get("count_ok") else []
    per = np.array(per)
    print(f"    последнее нажатие относительно первого: в 0,15 с {frac(int(np.sum(np.abs(le) <= TOL)), len(last))}, медиана ошибки {med(le)} с; "
          f"интервал между соседними касаниями минус период (эпизоды с верным числом касаний): медиана {med(per)} с, "
          f"в 0,15 с {frac(int(np.sum(np.abs(per) <= TOL)), len(per))}")
    rows = []
    for lo, hi in ((0, 3), (3, 6), (6, 11), (11, 10**6)):
        sel = [e for e in eps if lo <= e["ints"][1]["sec"] / e["ints"][1]["rep"] < hi]
        if sel:
            rows.append(f"{lo}–{hi if hi < 10**6 else '…'} с: {sum(e['ok'] for e in sel)} из {len(sel)}")
    print("    по периоду (эпизод целиком): " + "; ".join(rows))


def start_part(d):
    """Эпизоды по виду начала: без времени, от «сейчас», от лампы (по первому намерению расписания)."""
    rows = {}
    for e in d["episodes"]:
        x = e["ints"][0]
        key = "без времени" if not x["timed"] else ("начать в момент" if x["asp"] == 1 else "выполнить к моменту")
        rows.setdefault(key, []).append(e)
    return "; ".join(f"{k}: {sum(e['ok'] for e in v)} из {len(v)}" for k, v in sorted(rows.items()))


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    files = sorted(f for f in glob.glob("results/*__m*__*.json") if sub in f and "smoke" not in f
                   and any(s in f for s in ("__mhold", "__mrep", "__m3seen")))
    if sub and not files:                      # отладочные файлы — только по прямой просьбе
        files = sorted(f for f in glob.glob("results/*__m*__*.json") if sub in f)
    for f in files:
        d = json.load(open(f))
        s = d["summary"]
        name = os.path.basename(f)[:-5]
        print(f"\n=== {name}: эпизодов {s['n']}, все в момент {frac(round(s['ok'] * s['n']), s['n'])}, фальстарт "
              f"{round(s['false_start'] * s['n'])}, после конца {round(s['post_move'] * s['n'])}, разбор верен "
              f"{'—' if s.get('parse_ok') is None else frac(round(s['parse_ok'] * s['n']), s['n'])}, вызовов {s['infer']:.0f}")
        print("  по началу: " + start_part(d))
        hold_part(d, name)
        repeat_part(d, name)
        bad = [e for e in d["episodes"] if not e["ok"]]
        for e in bad[:6]:
            print(f"    сбой {e['index']:3d}: " + "; ".join(
                f"{x['name']} {('ACC', 'BEG', 'END')[x['asp']]}{'#' + str(x['rep']) if x.get('rep') else ''} t={x['t']} "
                f"момент={x['moment']} ош={x['err']}" for x in e["ints"]) + f" | касания {e.get('touches')} | разбор "
                f"{e.get('parse_ok')} | {e['instruction'][:110]}")


if __name__ == "__main__":
    main()
