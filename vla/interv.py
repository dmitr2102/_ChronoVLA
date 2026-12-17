"""Разбор проверок вмешательством в линию времени (прогоны interv.sh). Ничего не запускает.

  python3 interv.py [папка с результатами, по умолчанию results]

а) сдвиг намерения: ошибка постановки относительно истинного момента должна равняться сдвигу;
б) намерение стёрто: куб не должен ставиться; печатается, что робот делает вместо этого;
в) событием записана другая лампа: куб должен ставиться в «другая лампа + N»;
г) роль на линии времени не та, что в тексте: чему следует действие. Поведение определяется по моменту схвата
   относительно t* (у решателя: «положить» — куб на диске в t*; «схватить» — схват в t*; «тронуться» — схват
   через 0,95–1,25 с после t*).
"""
import json
import os
import sys

import numpy as np

from common import DT

TOL = 0.15 + 1e-9
ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"


def load(name):
    fn = os.path.join(ROOT, name + ".json")
    return json.load(open(fn)) if os.path.exists(fn) else None


def frac(k, n):
    return f"{k}/{n} ({k / n:.0%})" if n else "—"


def med(xs):
    return f"{np.median(xs):+.2f}" if len(xs) else "—"


def shift_part():
    print("### а) Сдвиг намерения на линии времени (веса plan, dseen, oracle, без сна)\n")
    print("| файл | эпиз. | в зачёте | постановка в «истинный момент + сдвиг» ±0,15 с | в истинный момент ±0,15 с | "
          "медиана ошибки от истинного момента, с | не поставлен | фальстарт > 5 см |")
    print("|---|---|---|---|---|---|---|---|")
    for name, sh, nmin in (("plan_step_010000__dseen__awake_oracle", 0.0, 0.0),
                           ("plan_step_010000__dseen__awake_oracle_rerun", 0.0, 0.0),
                           ("plan_step_010000__dseen__awake_oracle_shift+2", 2.0, 0.0),
                           ("plan_step_010000__dseen__awake_oracle_shift-2", -2.0, 0.0),
                           ("plan_step_010000__dseen__awake_oracle_shift-2", -2.0, 8.0)):
        d = load(name)
        if d is None:
            continue
        eps = [r for r in d["episodes"] if r["n"] >= nmin]
        err = [r["err"] for r in eps if r["err"] is not None]
        ok = sum(abs(e - sh) <= TOL for e in err)
        ok0 = sum(abs(e) <= TOL for e in err)
        label = name + (f" (N ≥ {nmin:g} с)" if nmin else "")
        print(f"| {label} | {len(d['episodes'])} | {len(eps)} | {frac(ok, len(eps))} | {frac(ok0, len(eps))} | {med(err)} | "
              f"{len(eps) - len(err)} | {sum(r['false_start'] for r in eps)} |")
    print()


def erase_part():
    d = load("plan_step_010000__dseen__awake_oracle_erase")
    if d is None:
        return
    print("### б) Намерение стёрто, событие записано (веса plan, dseen, oracle, без сна)\n")
    print("| якорь в инструкции | эпиз. | куб поставлен на диск | куб схвачен | схват сдвинулся > 2 см | "
          "схват − событие, медиана [мин; макс], с | куб лежит на красном диске в конце |")
    print("|---|---|---|---|---|---|---|")
    for label, sel in (("все", lambda r: True), ("лампа", lambda r: r["anchor"] != "now"), ("«сейчас»", lambda r: r["anchor"] == "now")):
        eps = [r for r in d["episodes"] if sel(r)]
        g = [(r["grasped_at"] - r["signal_step"]) * DT for r in eps if r["grasped_at"] is not None]
        gs = f"{np.median(g):+.2f} [{min(g):+.2f}; {max(g):+.2f}]" if g else "—"
        print(f"| {label} | {len(eps)} | {frac(sum(r['placed_at'] is not None for r in eps), len(eps))} | "
              f"{frac(len(g), len(eps))} | {frac(sum(r['moved_at'] is not None for r in eps), len(eps))} | {gs} | "
              f"{frac(sum(r['rest_on_red'] for r in eps), len(eps))} |")
    print()


def swap_part():
    d = load("plan_step_010000__dseen__awake_oracle_swap")
    if d is None:
        return
    print("### в) Событием записано загорание другой лампы (веса plan, dseen, oracle, без сна)\n")
    print("| эпизоды | эпиз. | постановка в «другая лампа + N» ±0,15 с | в «названная лампа + N» ±0,15 с | не поставлен | "
          "медиана ошибки от «другая лампа + N», с | схват > 2 см до записанного события | куб схвачен до записанного события |")
    print("|---|---|---|---|---|---|---|---|")
    lamp = [r for r in d["episodes"] if r["anchor"] != "now"]
    groups = (("якорь-лампа, все", lamp),
              ("другая лампа раньше названной", [r for r in lamp if r["swap_step"] < r["signal_step"]]),
              ("другая лампа позже названной", [r for r in lamp if r["swap_step"] > r["signal_step"]]),
              ("лампы загорелись одновременно", [r for r in lamp if r["swap_step"] == r["signal_step"]]))
    for label, eps in groups:
        if not eps:
            continue
        delay = lambda r: r["target"] - r["signal_step"]          # noqa: E731
        e2 = [(r["placed_at"] - (r["swap_step"] + delay(r))) * DT for r in eps if r["placed_at"] is not None]
        e1 = [(r["placed_at"] - r["target"]) * DT for r in eps if r["placed_at"] is not None]
        mv = sum(r["moved_at"] is not None and r["moved_at"] < r["swap_step"] for r in eps)
        gr = sum(r["grasped_at"] is not None and r["grasped_at"] < r["swap_step"] for r in eps)
        print(f"| {label} | {len(eps)} | {frac(sum(abs(x) <= TOL for x in e2), len(eps))} | "
              f"{frac(sum(abs(x) <= TOL for x in e1), len(eps))} | {len(eps) - len(e2)} | {med(e2)} | "
              f"{frac(mv, len(eps))} | {frac(gr, len(eps))} |")
    now = [r for r in d["episodes"] if r["anchor"] == "now"]
    ok = sum(r["err"] is not None and abs(r["err"]) <= TOL for r in now)
    print(f"\nЭпизоды с якорем «сейчас» (вмешательство их не касается): в момент {frac(ok, len(now))}.\n")


def behaviour(r):
    """По какой роли прошёл эпизод: place | pick | start | none (по моментам схвата и постановки относительно t*)."""
    if r["placed_at"] is None or r["grasped_at"] is None:
        return "none"                     # куб не поставлен: отдельный столбец таблицы
    if abs((r["placed_at"] - r["target"]) * DT) <= TOL:
        return "place"
    g = (r["grasped_at"] - r["target"]) * DT
    if abs(g) <= TOL:
        return "pick"
    if 0.95 - 1e-9 <= g <= 1.25 + 1e-9:
        return "start"
    return "none"


def role_part():
    names = [("нет (как в тексте)", "role_step_010000__rseen__awake_oracle")] + \
            [(r, f"role_step_010000__rseen__awake_oracle_force_{r}") for r in ("place", "pick", "start")]
    if all(load(n) is None for _, n in names[1:]):
        return
    print("### г) Роль на линии времени не та, что в тексте (веса role, rseen, oracle, без сна)\n")
    print("| роль на линии времени | роль в тексте | эпиз. | поведение: place | pick | start | иное | куб не поставлен | "
          "следует записи | следует тексту | схват − t*, медиана, с | куб на диске − t*, медиана, с |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = dict(n=0, rec=0, txt=0)
    for forced, name in names:
        d = load(name)
        if d is None:
            continue
        for text_role in ("place", "pick", "start"):
            eps = [r for r in d["episodes"] if r["role"] == text_role]
            b = [behaviour(r) for r in eps]
            c = {k: b.count(k) for k in ("place", "pick", "start", "none")}
            lost = sum(r["placed_at"] is None for r in eps)
            g = [(r["grasped_at"] - r["target"]) * DT for r in eps if r["grasped_at"] is not None]
            pl = [(r["placed_at"] - r["target"]) * DT for r in eps if r["placed_at"] is not None]
            rec_role = text_role if forced.startswith("нет") else forced
            same = rec_role == text_role
            rec, txt = c[rec_role], c[text_role]
            if not same:
                tot["n"] += len(eps)
                tot["rec"] += rec
                tot["txt"] += txt
            print(f"| {forced} | {text_role} | {len(eps)} | {c['place']} | {c['pick']} | {c['start']} | {c['none'] - lost} | {lost} | "
                  f"{frac(rec, len(eps))} | {'то же' if same else frac(txt, len(eps))} | {med(g)} | {med(pl)} |")
    if tot["n"]:
        print(f"\nЭпизоды, где запись и текст расходятся: {tot['n']}; действие следует записи — {frac(tot['rec'], tot['n'])}, "
              f"тексту — {frac(tot['txt'], tot['n'])}, ни тому ни другому — {frac(tot['n'] - tot['rec'] - tot['txt'], tot['n'])}.\n")


if __name__ == "__main__":
    shift_part()
    erase_part()
    swap_part()
    role_part()
