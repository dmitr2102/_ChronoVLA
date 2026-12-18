"""Строит все картинки с результатами и описание к ним.

    PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-sim/bin/python figures/make.py [подстрока имени]

Картинки описаны в файлах figures/figs_*.py: функция с декоратором @figure читает файлы результатов, рисует и
возвращает описание. Здесь они вызываются по очереди; PNG кладутся в figures/, а из описаний собирается
figures/README.md. Картинка, которой не хватает файла результата, пропускается с сообщением.
После сборки каждая картинка проверяется: если рисунок упирается в край файла, печатается предупреждение.

Новая картинка: функция в подходящем figs_*.py (или новый файл figs_<тема>.py), затем запустить этот скрипт.
Имя картинки начинается с номера раздела RESULTS.md: r10_2_lift_transfer — раздел 10, вторая картинка.
"""
import glob
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

HEAD = """# Картинки с результатами

Каждая картинка построена скриптом из файлов результатов и может быть пересобрана:
`PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-sim/bin/python figures/make.py`.
Этот файл тоже собирает скрипт — править описания нужно в `figures/figs_*.py`, а не здесь.

Имя картинки начинается с номера раздела `RESULTS.md`, к которому она относится. Цвет закреплён за моделью и не
меняется от картинки к картинке; серым нарисованы контроли и нижние границы. «В момент» — ошибка момента не больше
0,15 с, если не сказано иное.

"""


def clipped(path):
    """Стороны, где рисунок упирается в край файла: признак обрезанной подписи."""
    import matplotlib.image as mpimg
    import numpy as np
    a = mpimg.imread(path)[..., :3].astype(float)
    d = np.abs(a - a[0, 0]).sum(-1) > 0.15
    edges = {"слева": d[:, :3], "справа": d[:, -3:], "сверху": d[:3], "снизу": d[-3:]}
    return [k for k, v in edges.items() if v.any()]


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    for f in sorted(glob.glob(os.path.join(common.OUT, "figs_*.py"))):
        importlib.import_module(os.path.basename(f)[:-3])
    done, skipped = {}, []
    for name, fn in sorted(common.FIGURES, key=lambda x: x[0]):
        path = os.path.join(common.OUT, name + ".png")
        if sub and sub not in name:
            continue
        try:
            done[name] = fn(path)
            print("построено", name)
            cut = clipped(path)
            if cut:
                print(f"  ВНИМАНИЕ: {name} — рисунок упирается в край ({', '.join(cut)}); проверьте, не обрезаны ли подписи")
        except FileNotFoundError as e:
            skipped.append((name, str(e)))
            print("пропущено", name, "—", e)
    if sub:                         # частичная сборка: описание не переписывается
        return
    out = [HEAD, "| Картинка | Что на ней | Раздел |\n|---|---|---|\n"]
    for name, d in done.items():
        out.append(f"| [`{name}.png`](#{name}) | {d['title']} | {d['section']} |\n")
    for name, d in done.items():
        out.append(f"\n## {name}\n\n![{d['title']}]({name}.png)\n\n**{d['title']}.** {d['what']}\n\n"
                   f"**Оговорки.** {d['notes']}\n\n**Откуда.** {d['section']}; файлы: " + ", ".join(f"`{s}`" for s in d["sources"]) + ".\n")
    if skipped:
        out.append("\n## Не построены\n\n" + "".join(f"- `{n}`: {why}\n" for n, why in skipped))
    with open(os.path.join(common.OUT, "README.md"), "w") as f:
        f.write("".join(out))
    print(f"картинок {len(done)}, пропущено {len(skipped)}; описание — figures/README.md")


if __name__ == "__main__":
    main()
