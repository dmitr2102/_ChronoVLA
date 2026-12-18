"""Разбор проверок шага 1в: python3 report1c.py [подстрока имени файла]

1. «Подними куб» со временем (набор mlift), отдельно по видам намерения.
   «Начать в момент»: робот тронулся в пределах 0,15 с от момента (и куб в итоге поднят).
   «Выполнить к моменту» — две меры: схват закрылся на кубе в пределах 0,15 с от момента (так исполняет скриптовый
   решатель: схват в момент, подъём после него) и куб поднят на 5 см в пределах 0,15 с от момента (строго; у
   решателя — на 0,45 с позже момента, то есть ни разу).
2. Сбой «схватил и сразу понёс» (наборы m2held, mseen, mact): команды «схвати к t₁ и поставь к t₂», в которых куб
   оказался на диске раньше срока больше чем на 1 с.
"""
import glob
import json
import os
import sys

import numpy as np

DT = 0.05


def lift_rows(f):
    d = json.load(open(f))
    out = {}
    for asp, name in ((1, "начать в момент"), (0, "выполнить к моменту")):
        eps = [e for e in d["episodes"] if e["ints"][0]["asp"] == asp]
        if not eps:
            continue
        x = [e["ints"][0] for e in eps]
        t = np.array([i["t"] for i in x])
        gr = np.array([np.nan if e["grasped_at"] is None else e["grasped_at"] for e in eps])
        li = np.array([np.nan if e["lifted_at"] is None else e["lifted_at"] for e in eps])
        mv = np.array([np.nan if i["moment"] is None else i["moment"] for i in x])
        row = dict(n=len(eps), lifted=int(np.sum(~np.isnan(li))), fs=int(sum(i["false_start"] for i in x)),
                   post=int(sum(e["post_move"] for e in eps)), infer=float(np.mean([e["n_infer"] for e in eps])))
        if asp == 1:
            err = (mv - t) * DT
            row.update(ok=int(sum(i["ok"] for i in x)), early=int(np.sum(err < -0.15 - 1e-9)), late=int(np.sum(err > 0.15 + 1e-9)),
                       med=float(np.nanmedian(err)) if np.any(~np.isnan(err)) else None)
        else:
            eg, el = (gr - t) * DT, (li - t) * DT
            row.update(ok=int(sum(i["ok"] for i in x)), grasp_ok=int(np.sum(np.abs(eg) <= 0.15 + 1e-9)),
                       early=int(np.sum(eg < -0.15 - 1e-9)), late=int(np.sum(eg > 0.15 + 1e-9)),
                       med=float(np.nanmedian(eg)) if np.any(~np.isnan(eg)) else None,
                       med_lift=float(np.nanmedian(el)) if np.any(~np.isnan(el)) else None)
        out[name] = row
    return out


def carry_rows(f):
    """Пары «схвати к t₁ и поставь к t₂» в одной команде: сколько их и в скольких куб на диске раньше срока на > 1 с."""
    d = json.load(open(f))
    n = bad = 0
    for e in d["episodes"]:
        x = e["ints"]
        if e["type"] != "double" or len(x) != 2:
            continue
        a, b = x
        if a["name"] == "pick" and b["name"] == "place" and a["asp"] == 0 and b["asp"] == 0 and a["timed"] and b["timed"]:
            n += 1
            bad += e["placed_at"] is not None and (e["placed_at"] - b["t"]) * DT < -1.0
    return n, bad


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    files = sorted(f for f in glob.glob("results/*__mlift__*.json") if sub in f and "smoke" not in f)
    print("«Подними куб» со временем (mlift)")
    for f in files:
        print(os.path.basename(f)[:-5])
        for name, r in lift_rows(f).items():
            med = "—" if r["med"] is None else f"{r['med']:+.2f}"
            if name == "начать в момент":
                print(f"    {name:20s} n={r['n']:2d}  в момент {r['ok']:2d}  раньше {r['early']:2d}  позже {r['late']:2d}  "
                      f"медиана ошибки {med} с  куб поднят {r['lifted']:2d}  фальстарт {r['fs']}  после конца {r['post']}  вызовов {r['infer']:.0f}")
            else:
                ml = "—" if r["med_lift"] is None else f"{r['med_lift']:+.2f}"
                print(f"    {name:20s} n={r['n']:2d}  схват в момент {r['grasp_ok']:2d}  раньше {r['early']:2d}  позже {r['late']:2d}  "
                      f"медиана {med} с | куб поднят в момент {r['ok']:2d} (медиана {ml} с)  куб поднят {r['lifted']:2d}  "
                      f"фальстарт {r['fs']}  после конца {r['post']}  вызовов {r['infer']:.0f}")
    print("\n«Схватил и сразу понёс»: пары «схвати к t₁ и поставь к t₂», куб на диске раньше срока больше чем на 1 с")
    for f in sorted(f for f in glob.glob("results/*__m*__*.json") if sub in f and "smoke" not in f):
        s = json.load(open(f))["summary"]
        if s.get("swap") or s.get("erase") or s.get("shift"):
            continue
        n, bad = carry_rows(f)
        if n:
            print(f"    {os.path.basename(f)[:-5]:60s} {bad} из {n}")


if __name__ == "__main__":
    main()
