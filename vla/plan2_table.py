"""Сводка шага 1а (планировщик на тексте) по файлам results/plan2_*__{dev,test,test2}.json.

    python3 plan2_table.py            # таблица в формате Markdown
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}".replace(".", ",")


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "results", "plan2_*__*.json"))):
        d = json.load(open(f))
        m = d["metrics"]
        g = lambda c, k, sub="all": m[c][sub].get(k)  # noqa: E731
        rows.append((d["name"], d["split"], m, g))
    print("| Прогон | Группа | Шаблоны: целиком | привязка | перекрёстные: привязка (команд) | Действия | События "
          "| Запись числа | Всё сразу | «Подними» со временем | Контроль «по порядку»: все / перекрёстные |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, split, m, g in rows:
        dc = m["tpl"]["double_cross"]
        print(f"| `{name}` | {split} | {pct(g('tpl', 'full'))} | {pct(g('tpl', 'bind'))} | "
              f"{pct(dc.get('bind'))} ({dc['count']}) | {pct(g('act', 'full'))} | {pct(g('evt', 'full'))} | "
              f"{pct(g('fmt', 'full'))} | {pct(g('all', 'full'))} | {pct(g('lift', 'full'))} | "
              f"{pct(g('tpl', 'order'))} / {pct(dc.get('order'))} |")
    print()
    for name, split, m, g in rows:
        v = {k[6:]: x for k, x in m.items() if k.startswith("value_")}
        if v:
            print(f"Контроль «сеть сама выдаёт значение», `{name}`: ошибка в секундах, медиана / 90-й процентиль / доля в пределах 0,15 с")
            for k, x in v.items():
                print(f"  {k}: {x['median']} / {x['p90']} / {pct(x['within_015'])} %  (n = {x['n']})")
    print()
    for name, split, m, g in rows:
        if split != "test2":
            continue
        print(f"`{name}`, {split}, условие «шаблоны» по видам команд (целиком / привязка / действие / вид / якорь / число), команд:")
        for k in ("single", "untimed", "double_inorder", "double_cross"):
            x = m["tpl"][k]
            print(f"  {k}: {pct(x.get('full'))} / {pct(x.get('bind'))} / {pct(x.get('act'))} / {pct(x.get('asp'))} / "
                  f"{pct(x.get('anchor'))} / {pct(x.get('num'))}, {x['count']}")


if __name__ == "__main__":
    main()
