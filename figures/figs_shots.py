"""Снимки сцены: что делает робот. Полосы кадров собираются из figures/shots/<имя>/ (их снимает figures/shots.sh
в симуляторе; здесь симулятор не нужен). Вид со стороны — для человека; модель видит две камеры 128×128."""
import json
import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from common import COLORS, DPI, INK, INK2, OUT, figure, ru, save, titles

DT = 0.05
SHOTS = os.path.join(OUT, "shots")
CROP = (60, 500, 45, 445)                    # вид со стороны: столбцы от и до, строки от и до (кадр 512×512)


def meta(name):
    f = os.path.join(SHOTS, name, "meta.json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"нет снимков figures/shots/{name} (их делает figures/shots.sh)")
    return json.load(open(f))


def side(name, k):
    x0, x1, y0, y1 = CROP
    return mpimg.imread(os.path.join(SHOTS, name, f"side_{k:05d}.jpg"))[y0:y1, x0:x1]


def cam(name, which, k):
    return mpimg.imread(os.path.join(SHOTS, name, f"{which}_{k:05d}.png"))


def when(k, t, word="момента", sep=" "):
    """Подпись времени кадра относительно шага t; sep — между числом и «до/после …» (перенос строки для узких кадров)."""
    if k == t:
        return "в момент" if word == "момента" else f"в момент {word}"
    d = (k - t) * DT
    return (f"за {sec(-d)}{sep}до {word}" if d < 0 else f"через {sec(d)}{sep}после {word}")


def sec(d):
    """Длительность в секундах: шаг 0,05 с, поэтому до сотых, если десятых не хватает."""
    nd = 1 if abs(d * 10 - round(d * 10)) < 1e-6 else 2
    return f"{ru(d, nd)} с"


def show(ax, img, head=None, cap=None):
    ax.imshow(img, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#c2c2c2")
        sp.set_linewidth(0.6)
    if head:
        ax.set_title(head, fontsize=8.5, color=INK, pad=4, fontweight="bold")
    if cap:
        ax.set_xlabel(cap, fontsize=8, color=INK2, labelpad=5)


def strip(path, name, heads, caps, title, subtitle, note, width=1.95):
    """Одна полоса кадров вида со стороны с подписями времени (над кадром) и происходящего (под кадром)."""
    m = meta(name)
    n = len(m["steps"])
    W, H = width * n + 0.3, width * 0.91 + 1.85
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    for i, k in enumerate(m["steps"]):
        ax = fig.add_axes([(0.15 + width * i + 0.04) / W, 0.72 / H, (width - 0.08) / W, (width * 0.91 - 0.08) / H])
        show(ax, side(name, k), heads[i], caps[i])
    titles(fig, title, subtitle, note)
    save(fig, path)
    return m


def src(*names):
    out = []
    for n in names:
        out.append(f"figures/shots/{n}/ (снимки и meta.json)")
    return out


@figure("s01_scene")
def s01(path):
    name = "tl2_a_place_by_moment"
    m = meta(name)
    k = m["steps"][0]
    W, H = 8.6, 5.2
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0.25 / W, 0.55 / H, 4.4 / W, 4.4 / H * 0.86])
    img = mpimg.imread(os.path.join(SHOTS, name, f"side_{k:05d}.jpg"))
    show(ax, img)
    notes = [((270, 135), (60, 55), "рука робота со схватом"), ((259, 283), (395, 300), "синий куб\nна зелёном диске"),
             ((325, 330), (400, 420), "красный диск:\nсюда ставят куб"), ((193, 300), (55, 330), "зелёная лампа\n(ещё не горит)"),
             ((233, 345), (95, 455), "жёлтая лампа\n(горит)")]
    for xy, xt, text in notes:
        ax.annotate(text, xy=xy, xytext=xt, fontsize=8, color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#c2c2c2", lw=0.6),
                    arrowprops=dict(arrowstyle="-", color="white", lw=1.4, shrinkA=0, shrinkB=2))
    for j, (which, label) in enumerate((("base", "камера над столом"), ("hand", "камера на руке"))):
        a = fig.add_axes([4.95 / W, (0.55 + (1 - j) * 2.0) / H, 1.75 / W, 1.75 / H])
        a.imshow(cam(name, which, k), interpolation="nearest")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#c2c2c2")
            sp.set_linewidth(0.6)
        fig.text(6.85 / W, (0.55 + (1 - j) * 2.0 + 1.55) / H, label, fontsize=8.5, color=INK, fontweight="bold", va="top")
        fig.text(6.85 / W, (0.55 + (1 - j) * 2.0 + 1.3) / H, "128×128 точек —\nэто видит модель", fontsize=8, color=INK2, va="top")
    titles(fig, "Сцена: стол, куб, два диска и две лампы", "Слева вид со стороны (для человека), справа — оба входа модели в тот же момент",
           f"Симулятор ManiSkill, сцена из MIKASA-Robo с добавленной второй лампой. Команда эпизода: «{m['instruction']}»")
    save(fig, path)
    return dict(title="Сцена, в которой работает робот, и что видит модель",
                what="Слева — вид со стороны: рука Franka Panda, синий куб на зелёном диске, красный диск, зелёная и жёлтая "
                     "лампы. Лампы загораются в случайные моменты; команда называет одну из них («через 6,5 секунды после "
                     "зелёной лампы»), вторая — помеха. Справа — два изображения 128×128, которые получает модель: камера над "
                     "столом и камера на руке. Вида со стороны у модели нет.",
                sources=src(name), section="RESULTS.md, разделы 3 и 9",
                notes="Кадр из эпизода модели `tl2_a` (набор `m1seen`, эпизод 4) за секунду до загорания зелёной лампы.")


@figure("s02_actions")
def s02(path):
    import textwrap
    rows = [("solver_place", "«поставь куб\nна красный диск»", ["команда получена", "подход к кубу", "куб схвачен", "перенос", "куб на диске", "рука отошла"]),
            ("solver_tap", "«нажми на куб»", ["команда получена", "закрытый схват\nнад кубом", "касание", "рука отошла"]),
            ("solver_lift", "«подними куб»", ["команда получена", "подход к кубу", "куб схвачен", "куб поднят"])]
    w, ncol, left = 1.4, 6, 1.95
    W, H = left + w * ncol + 0.2, 0.75 + len(rows) * (w * 0.91 + 0.72) + 0.35
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    used = []
    for r, (name, label, caps) in enumerate(rows):
        m = meta(name)
        used.append(name)
        y = H - 0.75 - (r + 1) * (w * 0.91 + 0.72) + 0.47
        fig.text(0.02, (y + w * 0.455 + 0.2) / H, label, fontsize=9, color=INK, va="center", fontweight="bold")
        fig.text(0.02, (y + w * 0.455 - 0.3) / H, textwrap.fill(m["instruction"], 30), fontsize=7, color=INK2, va="center", linespacing=1.3)
        for i, k in enumerate(m["steps"]):
            ax = fig.add_axes([(left + w * i + 0.03) / W, y / H, (w - 0.06) / W, (w * 0.91 - 0.06) / H])
            show(ax, side(name, k), f"{ru(k * DT, 1)} с", caps[i])
    titles(fig, "Действия, которые умеет робот", "Команды без времени, исполняет скриптовый решатель; над кадром — время от прихода команды",
           "На таких эпизодах обучается умение (шаг 1в); «схвати куб и поставь» выглядит как первая строка.")
    save(fig, path)
    return dict(title="Действия робота по командам без времени",
                what="Три действия из четырёх, по которым собраны демонстрации: «поставь куб на красный диск», «нажми на куб» "
                     "(закрытый схват касается верхней грани) и «подними куб». Четвёртое — «схвати куб и поставь» — выглядит "
                     "как первое. Кадры — вид со стороны в ключевые моменты; над кадром — время от прихода команды.",
                sources=src(*used), section="RESULTS.md, разделы 9 и 10",
                notes="Исполняет скриптовый решатель, а не модель: это образцы, по которым модель учится. В командах со временем "
                      "те же действия привязаны к моменту.")


@figure("s03_place_by_moment")
def s03(path):
    name = "tl2_a_place_by_moment"
    m = meta(name)
    t, lg = m["sched"][0]["t"], m["lamp_g"]
    st = m["steps"]
    heads = [when(st[0], lg, "лампы"), when(st[1], lg, "лампы"), when(st[2], t), when(st[3], t), when(st[4], t), when(st[5], t)]
    caps = ["робот стоит: зелёная лампа\nещё не горит (жёлтая — помеха)", "зелёная загорелась:\nотсчёт пошёл, робот стоит",
            "за 5 с до момента\nначал готовиться: взял куб", "ждёт с кубом\nнад красным диском", "куб на диске —\nточно в назначенный момент",
            "рука отошла,\nзадание закончено"]
    strip(path, name, heads, caps, "Шаг 1б: «поставь куб через 6,5 с после зелёной лампы» — исполняет модель tl2_a",
          f"Команда: «{m['instruction']}»",
          "Куб оказался на диске на шаге %d при назначенном %d (шаг — 0,05 с). Событие замечает наблюдатель, команду разбирает планировщик."
          % (m["events"]["place"], t))
    return dict(title="Шаг 1б: модель ставит куб в назначенный момент",
                what="Один эпизод модели `tl2_a` от текста до действия. Команда называет зелёную лампу и длительность. Робот "
                     "стоит, пока лампа не загорится и пока до момента далеко; за пять секунд до момента берёт куб, ждёт с ним "
                     "над красным диском и опускает так, чтобы куб оказался на диске в назначенный момент. Над кадром — время "
                     "относительно лампы и момента.",
                sources=src(name) + ["vla/results/tl2_a_step_010000__m1seen__awake_self_smoke_trace.json"], section="RESULTS.md, раздел 9",
                notes="Один эпизод, выбран как типичный удачный (на наборе `m1seen` в момент исполнено 94 из 96). Кадры получены "
                      "повтором записанных команд модели в симуляторе.")


@figure("s04_lift_three_models")
def s04(path):
    rows = [("time_a", "надстройка: только чтение\nлинии времени (time_a)"), ("tlora_a", "надстройка с адаптерами\n(tlora_a)"),
            ("tl2_a", "общее обучение\n(tl2_a)")]
    w, ncol, left, top = 1.6, 5, 2.75, 1.15
    W, H = left + w * ncol + 0.2, top + len(rows) * (w * 0.91 + 0.1) + 0.65
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    used, inst = [], ""
    for r, (model, label) in enumerate(rows):
        name = f"{model}_lift_by_moment"
        m = meta(name)
        used.append(name)
        inst, t = m["instruction"], m["sched"][0]["t"]
        y = H - top - (r + 1) * (w * 0.91 + 0.1) + 0.1
        yc = y + w * 0.455
        fig.patches.append(plt.Rectangle((0.02, (yc + 0.2 - 0.07) / H), 0.13 / W, 0.14 / H, transform=fig.transFigure,
                                         facecolor=COLORS[model], edgecolor="none"))
        fig.text(0.02 + 0.2 / W, (yc + 0.2) / H, label, fontsize=8.5, color=INK, va="center")
        e = m["events"]
        if e["lift"] is not None:
            did = f"куб схвачен {when(e['grasp'], t)},\nподнят {when(e['lift'], t)}"
        elif e["touch"] is not None:
            did = f"куб не схвачен: закрытый схват\nкоснулся его {when(e['touch'], t)}"
        else:
            did = "действие не выполнено"
        fig.text(0.02 + 0.2 / W, (yc - 0.3) / H, did, fontsize=7.5, color=INK2, va="center", linespacing=1.3)
        for i, k in enumerate(m["steps"]):
            ax = fig.add_axes([(left + w * i + 0.03) / W, y / H, (w - 0.06) / W, (w * 0.91 - 0.06) / H])
            show(ax, side(name, k), when(k, t, sep="\n") if r == 0 else None)
    titles(fig, "Шаг 1в: «подними куб» к моменту — действие, которого со временем в обучении не было",
           f"Один и тот же эпизод, три модели. Команда: «{inst}»",
           "Надстройка без адаптеров вместо подъёма нажимает на куб закрытым схватом; с адаптерами и при общем обучении схват "
           "закрывается на кубе в момент (tl2_a) или через 0,15 с после него (tlora_a), затем куб поднимается (так исполняет и скриптовый решатель).")
    save(fig, path)
    return dict(title="Шаг 1в: три модели исполняют «подними куб» к назначенному моменту",
                what="Команда «подними куб через 6,8 с после жёлтой лампы»; в обучении «подними куб» было только без времени. "
                     "Строки — три модели на одном и том же эпизоде, столбцы — одни и те же моменты относительно назначенного. "
                     "`time_a` (обучено только чтение линии времени) подводит закрытый схват и нажимает на куб; `tlora_a` (с "
                     "адаптерами) и `tl2_a` (общее обучение) хватают куб в момент и поднимают его.",
                sources=src(*used) + [f"vla/results/{m}_step_010000__mlift__awake_self_smoke_trace.json" for m, _ in rows],
                section="RESULTS.md, раздел 10",
                notes="Один эпизод из 28; у `time_a` так же заканчиваются 27 из 28. Короткая проверка с записью команд — отдельный "
                      "прогон, исход в нём может отличаться от основного на шаг-два.")


@figure("s05_two_intents")
def s05(path):
    name = "tl2_a_two_intents"
    m = meta(name)
    t0, t1, lg = m["sched"][0]["t"], m["sched"][1]["t"], m["lamp_g"]
    st = m["steps"]
    n = "\n"
    heads = [when(st[0], lg, "лампы", n), when(st[1], t0, "первого момента", n), "в первый момент" if st[2] == t0 else when(st[2], t0, "первого момента", n),
             when(st[3], t1, "второго момента", n), "во второй момент" if st[4] == t1 else when(st[4], t1, "второго момента", n),
             when(st[5], t1, "второго момента", n)]
    caps = ["зелёная лампа загорелась:\nот неё отсчитываются оба срока", "готовится к первому\nдействию: несёт куб", "куб на красном диске",
            "куб поставлен; робот стоит\nи ждёт времени нажатия", "нажал на куб", "рука отошла,\nзадание закончено"]
    strip(path, name, heads, caps, "Шаг 1б: два намерения в одной команде — исполняет модель tl2_a",
          "Поставить куб через 6 с после зелёной лампы и нажать на него через 12,3 с после неё",
          f"Команда целиком: «{m['instruction']}»", width=2.15)
    return dict(title="Шаг 1б: одна команда с двумя намерениями",
                what="Модель `tl2_a` исполняет команду, в которой два действия привязаны к одному событию с разными "
                     "длительностями, причём в тексте они названы в обратном порядке («the latter… the former…»). Куб должен "
                     "оказаться на красном диске через 6 с после зелёной лампы, касание — через 12,3 с.",
                sources=src(name) + ["vla/results/tl2_a_step_010000__m2held__awake_self_smoke_trace.json"], section="RESULTS.md, раздел 9",
                notes="Один эпизод набора `m2held` (отложенные шаблоны), выбран как удачный; на наборе оба действия в свой момент "
                      "в 93 эпизодах из 96.")


def first_move(model, suite, index, tag="_smoke_trace"):
    """Шаг начала движения по записи проверки (ints[0].moment) — для эпизодов, снятых повтором."""
    f = os.path.join(os.path.dirname(OUT), "vla", "results", f"{model}_step_010000__{suite}__awake_self{tag}.json")
    e = next(e for e in json.load(open(f))["episodes"] if e["index"] == index)
    return e["ints"][0]["moment"], f


@figure("s06_heldout_tap")
def s06(path):
    rows = [("time_a", "«нажми» со временем\nв обучении было (time_a)"), ("time_h", "«нажми» со временем\nв обучении не было (time_h)")]
    w, ncol, left, top = 1.45, 8, 2.6, 1.35
    W, H = left + w * ncol + 0.2, top + len(rows) * (w * 0.91 + 0.1) + 0.65
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    used, files, inst = [], [], ""
    for r, (model, label) in enumerate(rows):
        name = f"{model}_tap_begin"
        m = meta(name)
        used.append(name)
        inst, t, cmd, T = m["instruction"], m["sched"][0]["t"], 0, m["total_steps"]
        mv, f = first_move(model, m["suite"], m["index"])
        files.append(os.path.relpath(f, os.path.dirname(OUT)))
        y = H - top - (r + 1) * (w * 0.91 + 0.1) + 0.1
        yc = y + w * 0.455
        fig.patches.append(plt.Rectangle((0.02, (yc + 0.25 - 0.07) / H), 0.13 / W, 0.14 / H, transform=fig.transFigure,
                                         facecolor=COLORS[model], edgecolor="none"))
        fig.text(0.02 + 0.2 / W, (yc + 0.25) / H, label, fontsize=8.5, color=INK, va="center")
        e, p = m["events"], m["probe"][str(m["steps"][-1])]
        if e["touch"] is not None:
            did = f"рука пошла {when(mv, t)};\nзакрытый схват коснулся куба\n{when(e['touch'], t)}"
        else:
            did = (f"рука пошла {when(mv, t)};\nзакрытый схват остановился\nв {ru(p['dz'] * 100, 0)} см над центром куба,\nкасания нет")
        fig.text(0.02 + 0.2 / W, (yc - 0.35) / H, did, fontsize=7.5, color=INK2, va="center", linespacing=1.3)
        for i, k in enumerate(m["steps"]):
            ax = fig.add_axes([(left + w * i + 0.03) / W, y / H, (w - 0.06) / W, (w * 0.91 - 0.06) / H])
            if r:
                head = None
            elif i == 0:
                head = when(k, cmd, "команды", "\n")
            elif k == T:
                head = f"конец эпизода\n(+{sec((k - t) * DT)})"
            else:
                head = when(k, t, sep="\n")
            show(ax, side(name, k), head)
    titles(fig, "Шаг 1в: «нажми» со временем у надстройки, которая таких примеров не видела",
           f"Один и тот же эпизод, «начать в момент», две надстройки. Команда: «{inst}»",
           "time_h ведёт закрытый схват к кубу за несколько секунд до момента и оставляет его над кубом до конца эпизода; "
           "time_a стоит до момента, опускает схват и касается куба.")
    save(fig, path)
    return dict(title="Шаг 1в: «нажми» со временем у надстройки без таких примеров в обучении",
                what="Команда «нажми на куб через 4,8 с после жёлтой лампы» (вид намерения — «начать в момент»). Строки — "
                     "две надстройки чтения линии времени поверх одного умения на одном и том же эпизоде: `time_a` (в обучении "
                     "были примеры «нажми» со временем) и `time_h` (не было). Столбцы — одни и те же шаги. `time_a` стоит до "
                     "момента, затем опускает закрытый схват и касается куба. `time_h` трогается заранее, подводит закрытый "
                     "схват к кубу сверху (по горизонтали в 1 см от центра куба) и останавливается выше него; куб не тронут "
                     "до конца эпизода.",
                sources=src(*used) + files, section="RESULTS.md, раздел 10",
                notes="Один эпизод (`m1tap`, эпизод 0). Так же ведёт себя `time_h` в эпизоде «выполнить к моменту» "
                      "(`figures/shots/time_h_tap_by`, эпизод 5): закрытый схват зависает над кубом, касания нет. На всём наборе "
                      "`m1tap` у `time_h` касания нет в 48 эпизодах из 48. Короткая проверка с записью команд — отдельный прогон; "
                      "«рука пошла» — шаг начала движения по записи проверки.")


# ---------------------------------------------------------------- этап 2, шаг 2а: удержание и повтор (раздел 11)
@figure("s07_hold_lift")
def s07(path):
    name = "tl3_a_hold_lift"
    m = meta(name)
    ev, st = m["events"], m["steps"]
    lift, low = ev["lift"], ev["lower"]
    n = (low - lift) * DT
    heads = [when(k, lift, "подъёма", "\n") for k in st]
    caps = ["команда пришла,\nрука идёт к кубу", "схват закрылся\nна кубе", "куб поднят на 5 см:\nсвоё событие,\nотсчёт пошёл",
            "держит: на линии\nвремени запись\n«закончить к моменту»", "срок подходит:\nопускает куб", "куб на диске,\nсхват раскрыт",
            "рука отошла,\nзадание закончено"]
    strip(path, name, heads, caps, "Шаг 2а: «подними куб и держи 4 секунды» — исполняет модель tl3_a",
          f"Команда: «{m['instruction']}»",
          "Куб был поднят %s (от шага %d до шага %d; шаг — 0,05 с). Момент конца удержания отсчитан от события «куб поднят», "
          "которое робот получает от своих датчиков." % (sec(n), lift, low))
    return dict(title="Шаг 2а: модель держит куб поднятым заданное время",
                what="Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Робот "
                     "берёт куб и поднимает его; в момент, когда куб поднят на 5 см, на линии времени появляется запись "
                     "«закончить к моменту» — через 4 с после этого события. Робот держит куб и опускает его так, чтобы "
                     "куб опустился к этому моменту. Над кадром — время относительно подъёма.",
                sources=src(name) + ["vla/results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s22.json"],
                section="RESULTS.md, раздел 11",
                notes="Один эпизод, выбран как типичный удачный (на наборе `mholdt5` конец удержания «подними и держи» в момент "
                      "в 31 эпизоде из 32). Лампы в этом эпизоде в команде не названы и на исполнение не влияют. Кадры получены "
                      "повтором записанных команд модели в симуляторе.")


@figure("s08_hold_press")
def s08(path):
    name = "tl3_a_hold_press"
    m = meta(name)
    ev, st = m["events"], m["steps"]
    touch, rel_ = ev["touch"], ev["release"]
    n = (rel_ - touch) * DT
    heads = [when(k, touch, "касания", "\n") for k in st]
    caps = ["команда пришла,\nсхват закрывается", "рука опускается\nна куб", "касание: своё\nсобытие, отсчёт\nпошёл",
            "держит куб\nнажатым", "срок вышел:\nсхват ещё на кубе", "схват поднят", "рука отошла,\nзадание закончено"]
    strip(path, name, heads, caps, "Шаг 2а: «нажми на куб и держи 4,2 секунды» — исполняет модель tl3_a",
          f"Команда: «{m['instruction']}»",
          "Касание длилось %s при заданных 4,2 с (от шага %d до шага %d; шаг — 0,05 с): конец нажатия опаздывает на 2–3 шага, "
          "это задержка правила «стоять» исполнителя (RESULTS.md, раздел 11)." % (sec(n), touch, rel_))
    return dict(title="Шаг 2а: модель держит куб нажатым заданное время",
                what="Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Робот "
                     "закрытым схватом нажимает на куб сверху; в момент касания на линии времени появляется запись "
                     "«закончить к моменту» — через 4,2 с после касания. Робот держит куб нажатым и поднимает схват, когда "
                     "срок вышел. Над кадром — время относительно касания.",
                sources=src(name) + ["vla/results/tl3_a_step_012500__mholdt5__awake_self_smoke_trace_s16.json"],
                section="RESULTS.md, раздел 11",
                notes="Один эпизод. Конец нажатия здесь на 0,15 с позже срока — типичная величина: медиана по набору `mholdt5` "
                      "+0,15 с, в пределах 0,15 с — 44 эпизода из 51. После подъёма схват в этом эпизоде ещё дважды коротко "
                      "коснулся куба; мера этого не учитывает. Кадры получены повтором записанных команд модели.")


@figure("s09_repeat")
def s09(path):
    name = "tl3_a_repeat"
    m = meta(name)
    ev, st = m["events"], m["steps"]
    t1, t2, t3 = ev["touch1"], ev["touch2"], ev["touch3"]
    heads = ["в момент\nпервого нажатия" if k == t1 else when(k, t1, "первого нажатия", "\n") for k in st]
    caps = ["команда пришла:\nждать 4,5 с", "рука опускается\nк кубу", "первое нажатие —\nв назначенный момент",
            "поднялась и ждёт\nследующего", "второе нажатие", "поднялась и ждёт", "третье нажатие", "нажатий три,\nрука отошла"]
    strip(path, name, heads, caps, "Шаг 2а: «нажми на куб через 4,5 с, каждые 2,7 с, три раза» — исполняет модель tl3_a",
          f"Команда: «{m['instruction']}»",
          "Нажатия на шагах %d, %d и %d: интервалы %s и %s при заданных 2,7 с. На линии времени стоит только ближайшее "
          "намерение цепочки; следующее ставится, когда записано очередное касание." % (t1, t2, t3, sec((t2 - t1) * DT), sec((t3 - t2) * DT)))
    return dict(title="Шаг 2а: модель нажимает на куб с заданным периодом",
                what="Один эпизод модели `tl3_a` от текста до действия, шаблон команды из итоговой группы `test5`. Первое "
                     "нажатие — в момент, названный в команде; второе и третье — через период и два периода после первого "
                     "своего касания. Над кадром — время относительно первого нажатия.",
                sources=src(name) + ["vla/results/tl3_a_step_012500__mrept5__awake_self_smoke_trace_s62.json"],
                section="RESULTS.md, раздел 11",
                notes="Один эпизод, выбран как типичный удачный (на наборе `mrept5` — 92 эпизода из 96). Число нажатий и моменты "
                      "цепочки считает код исполнителя; модель исполняет ближайшее намерение. Кадры получены повтором "
                      "записанных команд модели.")


@figure("s10_hold_press_unseen_wording")
def s10(path):
    name = "tl3_b_hold_press_unseen"
    m = meta(name)
    ev, st = m["events"], m["steps"]
    t1, rel_, t2 = ev["touch1"], ev["release"], ev["touch2"]
    heads = ["в момент\nкасания" if k == t1 else when(k, t1, "касания", "\n") for k in st]
    caps = ["команда пришла,\nсхват закрывается", "касание: своё событие,\nотсчёт 2,5 с пошёл", "схват уже поднят:\nкуб не удержан",
            "ждёт над кубом", "к сроку нажимает\nещё раз", "и снова поднимает\nсхват", "конец эпизода"]
    strip(path, name, heads, caps, "Шаг 2а: незнакомая формулировка — «нажми и держи» превращается в два нажатия (модель tl3_b)",
          f"Команда: «{m['instruction']}»",
          "Первое касание длилось %s вместо 2,5 с (шаги %d–%d), второе — через %s после первого. Разбор команды от симулятора, "
          "на линии времени стояла запись «держать». У tl3_a на этом эпизоде то же." % (sec((rel_ - t1) * DT), t1, rel_, sec((t2 - t1) * DT)))
    return dict(title="Шаг 2а: срыв удержания при незнакомой формулировке действия",
                what="Один эпизод модели `tl3_b`, формулировка действия из итоговой группы `test5` («maintain pressure on the top "
                     "of the blue cube»), разбор команды от симулятора. Робот касается куба и через 0,3 с поднимает схват, как "
                     "при обычном «нажми»; к сроку, когда удержание должно кончиться, нажимает ещё раз. Над кадром — время "
                     "относительно первого касания.",
                sources=src(name) + ["vla/results/tl3_b_step_012500__mholdh5__awake_oracle_smoke_trace_s44.json"],
                section="RESULTS.md, раздел 11",
                notes="Так исполняются все 14 эпизодов набора `mholdh5` с этой формулировкой у обеих моделей (`tl3_a` и `tl3_b`): "
                      "ни одного удержания. Запись «держать» на линии времени у `tl3_b` этого не исправила. Кадры получены "
                      "повтором записанных команд модели.")
