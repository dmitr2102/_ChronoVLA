"""Разбор проверок варианта role по ролям намерения (results/role_step_010000__*.json).

По каждой роли: доля «в момент» (±0,15 с), сколько эпизодов зачтено и где куб в итоге на диске, фальстарты
до события, движение после конца, медиана и смещение ошибки. Для роли «тронуться» дополнительно:
  * где случился первый сдвиг схвата на 2 см (по нему симулятор считает момент старта);
  * независимая мера по тем же файлам: момент схвата относительно t*. У скриптового решателя в демонстрациях
    rtrain куб схвачен через 0,95–1,25 с после t* (медиана 1,10 с) — эталон печатается первой строкой.
    Эта мера выбрана после просмотра результатов, а не заранее.

  python3 summarize_roles.py [подстрока имени файла]
"""
import glob
import json
import os
import sys

import numpy as np

from common import DT, make_spec

GRASP_LO, GRASP_HI = 0.95, 1.25     # схват − t* у решателя для роли «тронуться», с


def demo_reference():
    rs = []
    for f in sorted(glob.glob("data/raw_rtrain/results_*.json")):
        rs += [r for r in json.load(open(f)) if r.get("kept")]
    sub = [r for r in rs if make_spec("rtrain", r["index"])["role"] == "start"]
    if not sub:
        return
    g = np.array([(r["grasped_at"] - r["target"]) * DT for r in sub])
    m = np.array([(r["moved_at"] - r["target"]) * DT for r in sub])
    p = np.array([(r["placed_at"] - r["target"]) * DT for r in sub])
    print(f"эталон (демонстрации rtrain, роль «тронуться», {len(sub)} эп.): схват − t* {np.median(g):+.2f} с "
          f"[{g.min():+.2f}; {g.max():+.2f}], сдвиг 2 см − t* {np.median(m):+.2f} с [{m.min():+.2f}; {m.max():+.2f}], "
          f"куб на диске − t* {np.median(p):+.2f} с [{p.min():+.2f}; {p.max():+.2f}]\n")


def main():
    sub_name = sys.argv[1] if len(sys.argv) > 1 else ""
    demo_reference()
    print("| файл | роль | эпиз. | в момент | зачтено | куб на диске | фальстарт > 5 см | после конца | медиана ошибки, с | "
          "среднее, с | p10 … p90, с |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    extra = []
    for f in sorted(glob.glob("results/role_step_010000__*.json")):
        name = os.path.basename(f)[:-5]
        if sub_name not in name:
            continue
        eps = json.load(open(f))["episodes"]
        for role in ("place", "pick", "start"):
            sub = [r for r in eps if r["role"] == role]
            if not sub:
                continue
            err = np.array([r["err"] for r in sub if r["err"] is not None])
            hit = int(np.sum(np.abs(err) <= 0.15 + 1e-9))
            q = (lambda p: f"{np.quantile(err, p):+.2f}") if len(err) else (lambda p: "—")
            print(f"| {name} | {role} | {len(sub)} | {hit}/{len(sub)} | {len(err)} | {sum(r['rest_on_red'] for r in sub)} | "
                  f"{sum(r['false_start'] for r in sub)} | {sum(r['post_move'] for r in sub)} | "
                  f"{np.median(err):+.2f} | {err.mean():+.2f} | {q(0.1)} … {q(0.9)} |")
            if role == "start":
                lamp = [r for r in sub if r["anchor"] != "now"]
                pre = sum(r["moved_at"] is not None and r["moved_at"] < r["signal_step"] for r in lamp)
                mid = sum(r["moved_at"] is not None and r["moved_at"] < r["target"] - 20 for r in sub)
                g = np.array([(r["grasped_at"] - r["target"]) * DT for r in sub if r["grasped_at"] is not None])
                ok = sum(r["grasped_at"] is not None and r["placed_at"] is not None
                         and GRASP_LO - 1e-9 <= (r["grasped_at"] - r["target"]) * DT <= GRASP_HI + 1e-9 for r in sub)
                extra.append(f"| {name} | {len(sub)} | {mid}/{len(sub)} | {pre}/{len(lamp)} | {np.median(g):+.2f} | "
                             f"{np.quantile(g, 0.1):+.2f} … {np.quantile(g, 0.9):+.2f} | {ok}/{len(sub)} |")
    if extra:
        print("\nРоль «тронуться»: первый сдвиг на 2 см и момент схвата\n")
        print("| файл | эпиз. | сдвиг 2 см раньше t* больше чем на 1 с | сдвиг 2 см до события (якорь-лампа) | "
              "схват − t*, медиана, с | p10 … p90, с | схват в 0,95–1,25 с после t* и куб на диске |")
        print("|---|---|---|---|---|---|---|")
        print("\n".join(extra))


if __name__ == "__main__":
    main()
