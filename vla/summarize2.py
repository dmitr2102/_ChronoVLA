"""Сводка проверок шага 1б (eval2.py): python3 summarize2.py [подстрока имени файла]

Столбцы:
  эп.    — число эпизодов;
  все    — доля эпизодов, где каждое намерение исполнено: со временем — момент в пределах 0,15 с, без времени — сделано;
  момент — доля намерений со временем, попавших в 0,15 с (в скобках их число);
  сдел.  — доля намерений, действие которых вообще выполнено;
  фальст — доля эпизодов со сдвигом схвата больше 5 см, пока робот должен стоять;
  после  — доля эпизодов с движением больше 5 см после конца задания;
  итог   — куб в конце там, где должен быть;
  вызовы — среднее число вызовов модели на эпизод;
  разбор — доля эпизодов, где планировщик разобрал все команды верно (режим self);
  все|р  — «все» среди эпизодов с верным разбором;
  событ. — доля событий, момент которых наблюдатель записал точно (в скобках — пропущено событий).
"""
import glob
import json
import os
import sys


def pct(x, w=5):
    return " " * (w - 1) + "—" if x is None else f"{100 * x:{w}.1f}"


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    files = sorted(f for f in glob.glob("results/*__m*__*.json") if sub in f and "smoke" not in f)
    print(f"{'файл':66s} {'эп.':>4s} {'все':>5s} {'момент':>11s} {'сдел.':>5s} {'фальст':>6s} {'после':>5s} {'итог':>5s} "
          f"{'вызовы':>6s} {'разбор':>6s} {'все|р':>5s} {'событ.':>9s}")
    for f in files:
        s = json.load(open(f))["summary"]
        ev = f"{pct(s.get('event_exact'))}({s.get('events_missed', 0)})" if "events" in s else "        —"
        line = (f"{os.path.basename(f)[:-5]:66s} {s['n']:4d} {pct(s['ok'])} {pct(s['int_in_015'])} ({s['timed']:3d}) "
                f"{pct(s['int_done'])} {pct(s['false_start'], 6)} {pct(s['post_move'])} {pct(s['final_ok'])} {s['infer']:6.0f} "
                f"{pct(s.get('parse_ok'), 6)} {pct(s.get('ok_given_parse'))} {ev}")
        if "grasped" in s:
            line += f"  [вмешательство: схвачен {pct(s['grasped']).strip()} %, сдвиг>5см {pct(s['moved']).strip()} %]"
        print(line)
    if "-v" in sys.argv:
        for f in files:
            s = json.load(open(f))["summary"]
            print("\n" + os.path.basename(f))
            for k, v in s["by_intent"].items():
                print(f"    {k:28s} n={v['n']:3d} в момент/сделано {pct(v['ok'])}  сделано {pct(v['done'])}  фальстарт {pct(v['false_start'])}")
            for k, v in s["by_type"].items():
                print(f"    вид эпизода {k:10s} n={v['n']:3d} все {pct(v['ok'])}")


if __name__ == "__main__":
    main()
