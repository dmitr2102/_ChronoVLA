"""Сводка проверок задачи с двумя лампами: итог и разбор по частям.

  python3 summarize_dual.py                 # results/plan*__d*.json
  python3 summarize_dual.py 'role*__*'      # свой шаблон имени файла (без папки и .json)

Столбцы ролей (роль верна, «в момент» по ролям) печатаются, только если они есть хотя бы в одном файле.
"""
import glob
import json
import os
import sys

cols = [("n", "эпиз.", "{:.0f}"), ("in_015", "±0,15 с", "{:.0%}"), ("in_015_now", "сейчас", "{:.0%}"),
        ("in_015_green", "зел.", "{:.0%}"), ("in_015_yellow", "жёлт.", "{:.0%}"), ("anchor_ok", "якорь", "{:.0%}"),
        ("event_exact", "событие точно", "{:.0%}"), ("event_on_other_lamp", "чужая лампа", "{:.0%}"),
        ("med_abs", "медиана", "{:.2f}"), ("early", "раньше >0,5 с", "{:.0%}"), ("infer", "вызовов", "{:.0f}")]
role_cols = [("role_ok", "роль", "{:.0%}"), ("in_015_place", "положить", "{:.0%}"),
             ("in_015_pick", "схватить", "{:.0%}"), ("in_015_start", "тронуться", "{:.0%}"),
             ("placed", "зачтено", "{:.0%}"), ("rest", "куб на диске", "{:.0%}"),
             ("false_start", "фальстарт >5 см", "{:.0%}"), ("post_move", "после конца", "{:.0%}")]

pattern = sys.argv[1] if len(sys.argv) > 1 else "plan*__d*"
rows = [(f, json.load(open(f))["summary"]) for f in sorted(glob.glob(f"results/{pattern}.json"))]
if any("role_ok" in s for _, s in rows):
    cols = cols + role_cols
print("| файл | " + " | ".join(c[1] for c in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for f, s in rows:
    row = [fmt.format(s[k]) if s.get(k) is not None else "—" for k, _, fmt in cols]
    print(f"| {os.path.basename(f)[:-5]} | " + " | ".join(row) + " |")
