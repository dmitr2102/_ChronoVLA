"""Общие части картинок с результатами: оформление, чтение файлов результатов, реестр картинок.

Каждая картинка — функция с декоратором @figure. Она читает файлы из vla/results (или prototype/results), рисует
и возвращает описание: что проверялось, что нарисовано, какие файлы использованы, оговорки. make.py вызывает все
функции, сохраняет PNG и собирает figures/README.md из описаний, поэтому подпись не может разойтись с картинкой.

Оформление: белый фон, тонкие столбцы со скруглённым концом, сетка волосяной линией, подписи значений на концах
столбцов. Цвет закреплён за моделью (COLORS) и не меняется от картинки к картинке; контроли — серые.
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
VLA = os.path.join(ROOT, "vla", "results")
LOGS = os.path.join(ROOT, "vla", "logs")
PROTO = os.path.join(ROOT, "prototype", "results")
DPI = 200

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE_LIGHT = "#84b9f3"          # вторая ступень того же тона: более строгий допуск той же величины
AQUA_LIGHT = "#7fdcc8"          # вторая ступень тона надстройки с адаптерами: её второй запуск
GRAY = "#9a9a9a"                # контроли и нижние границы
# цвет закреплён за моделью
# второй запуск той же модели (tl2_b) — вторая ступень её тона
COLORS = dict(tl2_a=BLUE, tl2_b=BLUE_LIGHT, time_a=ORANGE, tlora_a=AQUA, tlora_b=AQUA_LIGHT, time_h=VIOLET, tlora_h=MAGENTA, skill_a=GRAY,
              none_a=GRAY,
              # этап 2: tl3_a — запись «закончить» после своего события; tl3_b — запись «держать» с самого начала
              tl3_a=BLUE, tl3_b=GREEN, none_b=GRAY)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": AXIS, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.linewidth": 0.6,
})

FIGURES = []


def figure(name):
    """Регистрирует функцию картинки. Функция получает путь к PNG, сохраняет его и возвращает dict(title, what,
    sources=[файлы относительно корня], notes)."""
    def deco(fn):
        FIGURES.append((name, fn))
        return fn
    return deco


def res(name):
    """Файл результата из vla/results по имени без расширения."""
    f = os.path.join(VLA, name + ".json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"нет файла vla/results/{name}.json")
    return json.load(open(f))


def rel(*names):
    return [f"vla/results/{n}.json" for n in names]


def train_loss(run):
    """Потеря по журналу обучения vla/logs/train_<имя>.log: шаги и значения (среднее за 100 шагов)."""
    f = os.path.join(LOGS, f"train_{run}.log")
    if not os.path.exists(f):
        raise FileNotFoundError(f"нет журнала vla/logs/train_{run}.log")
    steps, loss = [], []
    for line in open(f, errors="ignore"):
        p = line.split()
        if len(p) > 4 and p[0] == "шаг" and p[2] == "потеря":
            steps.append(int(p[1].split("/")[0]))
            loss.append(float(p[3]))
    return steps, loss


def canvas(width, height, left=2.4, right=0.3, top=1.0, bottom=0.8):
    """Холст с одной областью рисования; размер и поля в дюймах, чтобы толщина столбцов была известна заранее."""
    fig = plt.figure(figsize=(width, height), dpi=DPI)
    ax = fig.add_axes([left / width, bottom / height, 1 - (left + right) / width, 1 - (top + bottom) / height])
    return fig, ax


def titles(fig, title, subtitle=None, note=None):
    """Заголовок и подзаголовок сверху слева, сноска снизу (переносится по ширине холста)."""
    import textwrap
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.16 / h, title, ha="left", va="top", fontsize=11, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.02, 1 - 0.40 / h, subtitle, ha="left", va="top", fontsize=8.5, color=INK2)
    if note:
        fig.text(0.02, 0.08 / h, textwrap.fill(note, int(fig.get_figwidth() * 16)), ha="left", va="bottom", fontsize=7.5,
                 color=INK2, linespacing=1.35)


def style(ax, grid="x"):
    """Оси и сетка: сетка волосяной сплошной линией, видна только ось-основание столбцов (grid="x") или ось времени."""
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    hide, keep = ("bottom", "left") if grid == "x" else ("left", "bottom")
    ax.spines[hide].set_visible(False)
    ax.spines[keep].set_color(AXIS)
    ax.grid(axis=grid, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)


def _rbar(ax, x0, x1, yc, h, color):
    """Горизонтальный столбец от x0 до x1 со скруглённым концом (радиус 4 точки экрана) и прямым основанием."""
    if x1 <= x0:
        return
    fig = ax.figure
    bb = ax.get_position()
    wpx = bb.width * fig.get_figwidth() * 96 / (ax.get_xlim()[1] - ax.get_xlim()[0])
    hpx = bb.height * fig.get_figheight() * 96 / abs(ax.get_ylim()[1] - ax.get_ylim()[0])
    rx, ry = min(4 / wpx, (x1 - x0) / 2), min(4 / hpx, h / 2)
    y0, y1 = yc - h / 2, yc + h / 2
    verts = [(x0, y0), (x1 - rx, y0), (x1, y0), (x1, y0 + ry), (x1, y1 - ry), (x1, y1), (x1 - rx, y1), (x0, y1), (x0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def hbars(ax, groups, series, colors, xmax=100.0, unit=" %", labels=None, xlabel=None, fmt="{:.0f}"):
    """Сгруппированные горизонтальные столбцы.
    groups — подписи групп сверху вниз; series — {имя ряда: [значение или None на каждую группу]};
    colors — {имя ряда: цвет}; labels — {имя ряда: [подпись на конце столбца]} (по умолчанию значение с единицей).
    Столбец не толще 24 точек экрана; между соседними — просвет 2 точки."""
    names = list(series)
    n = len(names)
    fig = ax.figure
    bb = ax.get_position()
    span = len(groups)
    ax.set_xlim(0, xmax * 1.16)
    ax.set_ylim(span - 0.5, -0.5)
    hpx = bb.height * fig.get_figheight() * 96 / span             # высота группы в точках экрана
    bar = min(24.0, (hpx * 0.74 - 2 * (n - 1)) / n) / hpx        # толщина столбца в единицах оси
    gap = 2.0 / hpx
    total = n * bar + (n - 1) * gap
    for g in range(span):
        for i, name in enumerate(names):
            v = series[name][g]
            if v is None:
                continue
            yc = g - total / 2 + bar / 2 + i * (bar + gap)
            _rbar(ax, 0, v, yc, bar, colors[name])
            text = labels[name][g] if labels else fmt.format(v) + unit
            ax.text(v + xmax * 0.012, yc, text, va="center", ha="left", fontsize=7.5, color=INK, zorder=4)
    ax.set_yticks(range(span))
    ax.set_yticklabels(groups, fontsize=8.5)
    ax.set_xticks([t for t in (0, 25, 50, 75, 100) if t <= xmax] if xmax == 100 else ax.get_xticks())
    if xmax == 100:
        ax.set_xticklabels([f"{t} %" for t in (0, 25, 50, 75, 100)], fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5)
    style(ax, "x")


def legend(fig, ax, items, row=0):
    """Легенда строкой над областью рисования, от левого края холста: [(подпись, цвет)]. row — номер строки снизу."""
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=c, edgecolor="none", label=l) for l, c in items]
    y = ax.get_position().y1 + (0.06 + 0.21 * row) / fig.get_figheight()
    fig.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.02, y), ncol=len(items), frameon=False, fontsize=8,
               handlelength=1.0, handleheight=0.9, columnspacing=1.6, borderaxespad=0, labelcolor=INK2)


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def pct(x, n):
    return 100.0 * x / n if n else 0.0


def ru(x, nd=1):
    """Число с десятичной запятой."""
    return f"{x:.{nd}f}".replace(".", ",")


def all_files(pattern):
    return sorted(glob.glob(os.path.join(VLA, pattern)))
