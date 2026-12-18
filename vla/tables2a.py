"""Сводная таблица проверок этапа 2, шаг 2а: python3 tables2a.py [подстрока имени файла]

По строке на файл results/<модель>_step_012500__<набор>__*.json (кроме отладочных): эпизоды «все намерения в момент»,
фальстарты, движение после конца, верный разбор, вызовы модели; удержание — конец в 0,15 с (подъём / нажатие) и
«держи» без срока; повтор — звенья в 0,15 с, число касаний; намерения начала по видам. Ничего не запускает.
"""
import glob
import json
import os
import sys

import numpy as np

TOL = 0.15 + 1e-9


def line(f):
    d = json.load(open(f))
    s, eps = d["summary"], d["episodes"]
    n = len(eps)
    k = lambda x: int(round(x * n))  # noqa: E731
    out = [f"{os.path.basename(f)[:-5]:62s} все в момент {sum(e['ok'] for e in eps):2d}/{n}",
           f"фс {sum(e['false_start'] for e in eps)}", f"после {sum(e['post_move'] for e in eps)}"]
    if s.get("parse_ok") is not None:
        po = [e for e in eps if e.get("parse_ok")]
        out.append(f"разбор {len(po)}/{n} (при верном {sum(e['ok'] for e in po)}/{len(po)})")
    out.append(f"вызовов {s['infer']:.0f}" + (f" сон {s['slept']:.0f}" if s.get("slept") else ""))
    ends = [(e, x) for e in eps for x in e["ints"] if x.get("est") and x["asp"] == 2]
    if ends:
        for act, lab in (("lift", "подъём"), ("tap", "нажатие")):
            sel = [x for _, x in ends if x["name"] == act]
            if sel:
                er = np.array([x["err"] for x in sel if x["err"] is not None and not x.get("erased")])
                med = f"{np.median(er):+.2f}" if len(er) else "—"
                out.append(f"конец/{lab} {sum(x['ok'] for x in sel)}/{len(sel)} мед {med}")
    op = [e["ints"][0] for e in eps if e["ints"][0].get("keep") is not None]
    if op:
        out.append(f"без срока {sum(bool(x['keep']) and x['ok'] for x in op)}/{len(op)}")
    links = [x for e in eps for x in e["ints"] if x.get("rep")]
    if links:
        reps = [e for e in eps if any(x.get("rep") for x in e["ints"])]
        er = np.array([x["err"] for x in links if x["err"] is not None])
        out.append(f"звенья {sum(x['ok'] for x in links)}/{len(links)} (в 0,05: {int(np.sum(np.abs(er) <= 0.05 + 1e-9))})"
                   f" счёт {sum(bool(e.get('count_ok')) for e in reps)}/{len(reps)}")
    st = {}
    for e in eps:                               # намерения начала (не производные) по действию и виду
        for x in e["ints"]:
            if not x.get("est"):
                key = f"{x['name']}_{('ACC', 'BEG')[x['asp']]}" + ("" if x["timed"] else "0")
                st.setdefault(key, []).append(bool(x["ok"]))
    out.append("начала: " + " ".join(f"{k_} {sum(v)}/{len(v)}" for k_, v in sorted(st.items())))
    return " | ".join(out)


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    for f in sorted(glob.glob("results/*_step_012500__*.json")):
        if sub in f and "smoke" not in f:
            print(line(f))


if __name__ == "__main__":
    main()
