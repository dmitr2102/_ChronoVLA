"""Таблица по файлам results/*.json. Запуск: python3 summarize.py [подстрока имени]"""
import glob
import json
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else ""
rows = []
for f in sorted(glob.glob("results/*.json")):
    if pat not in f:
        continue
    d = json.load(open(f))
    s = d.get("summary", d)          # у расчётных границ (bound_*) сводка лежит в корне файла
    rows.append((f.split("/")[-1].replace(".json", ""), s))
print(f"{'прогон':46s} {'n':>4s} {'взял':>5s} {'пост.':>5s} {'лежит':>5s} {'±0,15':>6s} {'±0,5':>5s} {'MIKASA':>6s} "
      f"{'медиана':>7s} {'p90':>6s} {'рано':>5s} {'поздно':>6s} {'фальст.':>7s} {'после':>5s} {'вызовов':>7s}")
for name, s in rows:
    g = lambda k: s.get(k, float("nan"))
    print(f"{name:46s} {s['n']:4d} {g('grasped'):5.2f} {g('placed'):5.2f} {g('rest'):5.2f} {g('in_015'):6.2f} {g('in_05'):5.2f} "
          f"{g('mikasa'):6.2f} {g('med_abs'):7.2f} {g('p90_abs'):6.2f} {g('early'):5.2f} {g('late'):6.2f} {g('false_start'):7.2f} {g('post_move'):5.2f} {g('infer'):7.1f}")
