"""Сводка проверок задачи с двумя лампами (results/plan*__d*.json): итог и разбор по частям."""
import glob
import json
import os

cols = [("n", "эпиз.", "{:.0f}"), ("in_015", "±0,15 с", "{:.0%}"), ("in_015_now", "сейчас", "{:.0%}"),
        ("in_015_green", "зел.", "{:.0%}"), ("in_015_yellow", "жёлт.", "{:.0%}"), ("anchor_ok", "якорь", "{:.0%}"),
        ("event_exact", "событие точно", "{:.0%}"), ("event_on_other_lamp", "чужая лампа", "{:.0%}"),
        ("med_abs", "медиана", "{:.2f}"), ("early", "раньше >0,5 с", "{:.0%}"), ("infer", "вызовов", "{:.0f}")]
print("| файл | " + " | ".join(c[1] for c in cols) + " |")
print("|---" * (len(cols) + 1) + "|")
for f in sorted(glob.glob("results/plan*__d*.json")):
    s = json.load(open(f))["summary"]
    row = [fmt.format(s[k]) if s.get(k) is not None else "—" for k, _, fmt in cols]
    print(f"| {os.path.basename(f)[:-5]} | " + " | ".join(row) + " |")
