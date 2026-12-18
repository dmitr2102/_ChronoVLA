"""Картинки этапа 2, шаг 2а (RESULTS.md, раздел 11): удержание и повтор. Разбор команд — файлы plan3.py
(vla/results/plan3_*__<группа>.json), проверки на роботе — файлы eval3.py (наборы mhold*, mrep*, m3seen)."""
import numpy as np

from common import BLUE, BLUE_LIGHT, COLORS, GRAY, INK2, ORANGE, VIOLET, canvas, figure, hbars, legend, rel, res, ru, save, titles

DT = 0.05
TOL = 0.15 + 1e-9
ONE_RUN = "Каждая модель обучена один раз; разница в 1–2 эпизода не установлена."


def _criterion(ax, x, text):
    """Порог штриховой линией; подписи значений получают белую подложку, чтобы линия их не перечёркивала."""
    for t in ax.texts:
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.axvline(x, color=INK2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(x, ax.get_ylim()[1] + 0.03, text, ha="right", va="bottom", fontsize=7.5, color=INK2)


def _m(name, cond, key):
    return 100 * res(name)["metrics"][cond]["all"][key]


# ---------------------------------------------------------------- разбор команд на тексте
@figure("r11_1_parse_hold_repeat")
def r11_1(path):
    rows = [("удержание:\nкоманда целиком", "hold_tpl", "full"), ("удержание:\nчисла привязаны к ролям", "hold_tpl", "bind"),
            ("удержание:\nтекст действия дословно", "hold_tpl", "act"), ("повтор:\nкоманда целиком", "repeat_tpl", "full"),
            ("повтор:\nчисла привязаны к ролям", "repeat_tpl", "bind"), ("повтор:\nтекст действия дословно", "repeat_tpl", "act")]
    series = [("первый заход (plan3_a), группа test4", "plan3_aens__test4", VIOLET),
              ("после доводки (plan3_c), test4 — группа подбора", "plan3_cens__test4", BLUE_LIGHT),
              ("после доводки (plan3_c), test5 — итоговая группа", "plan3_cens__test5", BLUE)]
    ctrl = "правило «числа по порядку в тексте», test5"
    vals = {lab: [_m(f, c, k) for _, c, k in rows] for lab, f, _ in series}
    vals[ctrl] = [_m("plan3_cens__test5", c, "order") if k == "bind" else None for _, c, k in rows]
    labs = {lab: [("" if v is None else f"{ru(v)} %") for v in vs] for lab, vs in vals.items()}
    colors = {lab: col for lab, _, col in series}
    colors[ctrl] = GRAY
    fig, ax = canvas(8.0, 6.3, left=2.0, top=1.35)
    hbars(ax, [g for g, _, _ in rows], vals, colors, labels=labs, xlabel="доля команд с незнакомыми шаблонами, 1000 команд в условии")
    _criterion(ax, 95, "критерий 95 %")
    items = [(lab, colors[lab]) for lab in vals]
    legend(fig, ax, items[2:], row=0)
    legend(fig, ax, items[:2], row=1)
    titles(fig, "Шаг 2а: разбор команд с удержанием и повтором на тексте",
           "Планировщик на замороженных состояниях языковой части; значения чисел читает код",
           "Группы test4 и test5 написаны отдельными агентами, не читавшими файлов проекта. По test4 грамматика обучения "
           "доводилась, на test5 запуск один. Ансамбли из трёх запусков.")
    save(fig, path)
    return dict(title="Шаг 2а: разбор команд с удержанием и повтором",
                what="Доля команд с незнакомыми шаблонами, разобранных планировщиком: целиком (действие, вид, якорь, число "
                     "начала, конец удержания, период с пределом, очищенный текст — всё верно); «числа привязаны к ролям» — "
                     "каждая длительность отнесена к своей роли и действию, событие — к своей лампе; «текст действия "
                     "дословно» — кусок фразы с действием вырезан точно. Фиолетовый — первый заход на группе `test4`, "
                     "голубой — после доводки грамматики на ней же (группа подбора), синий — итоговая группа `test5`. "
                     "Серый — контроль: роли раздаются по порядку чисел в тексте.",
                sources=rel("plan3_aens__test4", "plan3_cens__test4", "plan3_cens__test5"), section="RESULTS.md, раздел 11",
                notes="Критерий (95 % команд целиком на итоговой группе) не выполнен: 83,9 % и 83,0 %. Роли чисел при этом "
                      "назначаются верно (привязка 97,4 % и 95,3 %, конец удержания и период — 100 %), ошибки — в границах "
                      "текста действия («be so kind as to raise…» — в действие попадает «to»). Команды порождены "
                      "грамматикой, это не свободная речь.")


# ---------------------------------------------------------------- проверки на роботе
LAB = dict(tl3_a="tl3_a: запись «закончить» появляется после своего события",
           tl3_b="tl3_b: запись «держать» стоит с самого начала",
           none_b="обычная SmolVLA, полный текст (none_b)")


def _file(model, suite, mode="self", sleep=False, tag=""):
    tail = "" if model.startswith("none") else f"_{mode}"
    return f"{model}_step_012500__{suite}__{'sleep' if sleep else 'awake'}{tail}{tag}"


def _try(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except FileNotFoundError:
        return None


def _frac(k, n):
    return (100.0 * k / n, f"{ru(100.0 * k / n)} % ({k} из {n})") if n else (None, "")


def _episodes_ok(name):
    eps = res(name)["episodes"]
    return sum(e["ok"] for e in eps), len(eps)


def _ends(name, act=None):
    """Записи «закончить к моменту» файла проверки (по действию)."""
    return [x for e in res(name)["episodes"] for x in e["ints"] if x.get("est") and x["asp"] == 2 and act in (None, x["name"])]


def _table(rows, models, value):
    """rows — [(подпись, аргументы)], models — имена моделей; value(model, аргументы) -> (k, n) или None."""
    vals, labs, used = {}, {}, []
    for m in models:
        v, l = [], []
        for _, a in rows:
            r = _try(value, m, a)
            x, t = _frac(*r[:2]) if r else (None, "")
            if r and len(r) > 2:
                used.append(r[2])
                t += r[3] if len(r) > 3 else ""
            v.append(x)
            l.append(t)
        if any(x is not None for x in v):
            vals[LAB[m]], labs[LAB[m]] = v, l
    if not vals:
        raise FileNotFoundError("нет ни одного файла проверки для этой картинки")
    colors = {LAB[m]: COLORS[m] for m in models}
    return vals, labs, colors, used


def _legend_rows(fig, ax, vals, colors):
    for i, lab in enumerate(reversed(list(vals))):
        legend(fig, ax, [(lab, colors[lab])], row=i)


@figure("r11_2_hold_repeat_robot")
def r11_2(path):
    rows = [("удержание N секунд:\nнезнакомые шаблоны", "mholdt5"), ("повтор каждые P секунд:\nнезнакомые шаблоны", "mrept5"),
            ("удержание, повтор, «подними»:\nзнакомые команды", "m3seen"), ("«подними куб»\nсо временем", "mlift"),
            ("категория 1:\nодно намерение", "m1seen"), ("категория 1: два намерения,\nнезнакомые шаблоны", "m2held"),
            ("категория 1: две команды,\nнезнакомые шаблоны", "mc2held")]

    def value(m, suite):
        f = _file(m, suite)
        return (*_episodes_ok(f), f)
    vals, labs, colors, used = _table(rows, ("tl3_a", "tl3_b", "none_b"), value)
    fig, ax = canvas(8.4, 6.9, left=2.25, right=0.65, top=1.0 + 0.21 * len(vals))
    hbars(ax, [g for g, _ in rows], vals, colors, labels=labs,
          xlabel="эпизоды, где каждое намерение исполнено в свой момент (±0,15 с)")
    _criterion(ax, 90, "критерий 90 %")
    _legend_rows(fig, ax, vals, colors)
    titles(fig, "Шаг 2а: удержание и повтор в одной модели с категорией 1",
           "От текста до действия: планировщик, наблюдатель ламп, свои события от датчиков; без сна",
           "Шаблоны группы test5 модель и планировщик в обучении не видели. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 2а: удержание и повтор на роботе",
                what="Доля эпизодов, в которых каждое намерение исполнено в пределах 0,15 с от своего момента: начало "
                     "действия, конец удержания (длительность состояния от своего события), каждое нажатие повтора (и "
                     "нажатий ровно столько, сколько сказано). Синий — `tl3_a` (запись «закончить к моменту» появляется на "
                     "линии времени после своего события), зелёный — `tl3_b` (у действия с удержанием запись «держать» стоит "
                     "с самого начала), серый — контроль `none_b`: обычная SmolVLA с полным текстом на тех же демонстрациях.",
                sources=rel(*used), section="RESULTS.md, раздел 11",
                notes="Режим `self`: ошибки разбора команды входят в цифру. У `tl3_a` планировщик `plan3_c`, у `tl3_b` — "
                      "`plan3_d` (та же грамматика, плюс выход «держать»). Момент своего касания, схвата и подъёма куба модель "
                      "получает от симулятора. Цепочку повтора (следующее намерение после касания, счёт нажатий, остановка) "
                      "и запись «закончить» после своего события ставит код исполнителя; модель исполняет ближайшее "
                      "намерение (контроль — картинка `r11_7`). " + ONE_RUN)


@figure("r11_3_hold_repeat_precision")
def r11_3(path):
    m = "tl3_a"
    fh, fr = _file(m, "mholdt5"), _file(m, "mrept5")
    rows, w15, w05 = [], [], []

    def add(label, items):
        er = np.array([abs(x["err"]) if x["err"] is not None else 9.0 for x in items])
        rows.append(label)
        w15.append((int(np.sum(er <= TOL)), len(er)))
        w05.append((int(np.sum(er <= 0.05 + 1e-9)), len(er)))
    add("подними и держи N с:\nконец удержания", _ends(fh, "lift"))
    add("нажми и держи N с:\nконец удержания", _ends(fh, "tap"))
    links = [x for e in res(fr)["episodes"] for x in e["ints"] if x.get("rep")]
    for r in sorted({x["rep"] for x in links}):
        add(f"повтор: {r + 1}-е нажатие\n(момент t₁ + {r}·P)", [x for x in links if x["rep"] == r])
    a, b = "в пределах 0,15 с", "в пределах 0,05 с (один шаг)"
    vals = {a: [_frac(*x)[0] for x in w15], b: [_frac(*x)[0] for x in w05]}
    labs = {a: [_frac(*x)[1] for x in w15], b: [_frac(*x)[1] for x in w05]}
    fig, ax = canvas(8.4, 5.8, left=2.1, right=0.6)
    hbars(ax, rows, vals, {a: BLUE, b: BLUE_LIGHT}, labels=labs, xlabel="доля записей, исполненных с такой точностью")
    legend(fig, ax, [(a, BLUE), (b, BLUE_LIGHT)])
    titles(fig, "Шаг 2а: точность конца удержания и нажатий повтора", "Модель tl3_a, незнакомые шаблоны (mholdt5, mrept5)",
           "Момент отсчитан от своего события: конец удержания — от своего касания или подъёма куба, i-е нажатие — от первого. "
           "Конец нажатия опаздывает на 2–3 шага из-за правила «стоять» исполнителя (RESULTS.md, раздел 11).")
    save(fig, path)
    return dict(title="Шаг 2а: точность конца удержания и нажатий повтора",
                what="Доля записей, исполненных в пределах 0,15 с и в пределах одного шага (0,05 с), у модели `tl3_a` на "
                     "незнакомых шаблонах. Удержание: длительность состояния (куб поднят; схват касается куба) минус заданная. "
                     "Повтор: момент i-го нажатия относительно t₁ + (i − 1)·P, где t₁ — первое своё касание.",
                sources=rel(fh, fr), section="RESULTS.md, раздел 11",
                notes="Ошибка повтора не копится от нажатия к нажатию по устройству: каждое намерение цепочки код исполнителя "
                      "отсчитывает от первого касания, а не от предыдущего; измерено лишь, что исполнение этого не портит. "
                      "Записи, которых робот не исполнил вовсе, считаются промахом. Обучение одно.")


@figure("r11_4_hold_wording")
def r11_4(path):
    rows = [("нажми и держи:\nзнакомая формулировка", ("mholdt5", "tap")), ("нажми и держи:\nнезнакомая формулировка", ("mholdh5", "tap")),
            ("подними и держи:\nзнакомая формулировка", ("mholdt5", "lift")), ("подними и держи:\nнезнакомая формулировка", ("mholdh5", "lift"))]

    def value(m, a):
        f = _file(m, a[0], "oracle")
        x = _ends(f, a[1])
        return sum(i["ok"] for i in x), len(x), f
    vals, labs, colors, used = _table(rows, ("tl3_a", "tl3_b"), value)
    fig, ax = canvas(8.4, 4.6, left=2.1, right=0.65, top=1.0 + 0.21 * len(vals))
    hbars(ax, [g for g, _ in rows], vals, colors, labels=labs, xlabel="эпизоды с удержанием, где состояние кончилось в свой момент (±0,15 с)")
    _legend_rows(fig, ax, vals, colors)
    titles(fig, "Шаг 2а: откуда модель знает, что действие надо держать",
           "Удержание N секунд при знакомой и незнакомой формулировке действия; разбор команды — от симулятора",
           "Незнакомые формулировки — группа test5 («give the blue cube a firm press from above… keep pressing down on it»). "
           + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 2а: удержание при незнакомой формулировке действия",
                what="Доля эпизодов с удержанием, в которых состояние (куб поднят; схват касается куба) кончилось в пределах "
                     "0,15 с от заданного срока, при знакомой и при незнакомой формулировке действия. Разбор команды взят из "
                     "описания эпизода (режим oracle), чтобы ошибки планировщика не мешались. У `tl3_a` до своего события о "
                     "том, что действие — удержание, говорит только текст; у `tl3_b` на линии времени с самого начала стоит "
                     "запись «держать».",
                sources=rel(*used), section="RESULTS.md, раздел 11",
                notes="Сравниваются два обучения с одним зерном и на одних демонстрациях; обучение каждой модели одно.")


@figure("r11_5_hold_interventions")
def r11_5(path):
    rows = [("запись «закончить»\nне тронута", ""), ("запись сдвинута\nна +2 с", "_shift1p2"), ("запись сдвинута\nна −1 с", "_shift1m1"),
            ("запись стёрта: состояние\nдержится ещё 5 с и дольше", "_erase1")]

    def value(m, tag):
        f = _file(m, "mhold", tag=tag)
        x = _ends(f)
        return sum(i["ok"] for i in x), len(x), f
    vals, labs, colors, used = _table(rows, ("tl3_a", "tl3_b"), value)
    fig, ax = canvas(8.4, 4.6, left=2.1, right=0.65, top=1.0 + 0.21 * len(vals))
    hbars(ax, [g for g, _ in rows], vals, colors, labels=labs, xlabel="эпизоды с удержанием, где робот пошёл за записью")
    _legend_rows(fig, ax, vals, colors)
    titles(fig, "Шаг 2а: вмешательство в запись «закончить к моменту»",
           "Удержание N секунд, знакомые команды (mhold); запись меняется на линии времени, команда прежняя",
           "Сдвиг: состояние кончилось в пределах 0,15 с от сдвинутого момента. Стёртая запись: состояние не кончилось "
           "в течение 5 с после прежнего срока. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 2а: вмешательство в запись «закончить к моменту»",
                what="Те же 96 эпизодов набора `mhold`, запись о конце удержания на линии времени изменена, текст команды "
                     "прежний. Сдвиг на +2 с и на −1 с: доля эпизодов, где состояние кончилось в пределах 0,15 с от "
                     "сдвинутого момента. Стёртая запись: доля эпизодов, где состояние не кончилось в течение 5 с после "
                     "прежнего срока (у `tl3_b` на месте стёртой записи остаётся запись «держать»).",
                sources=rel(*used), section="RESULTS.md, раздел 11",
                notes="Начало действия вмешательством не затронуто: запись «закончить» появляется после своего события. "
                      "Обучение каждой модели одно.")


@figure("r11_6_hold_repeat_scale")
def r11_6(path):
    rows = [("удержание 2–30 с,\nсо сном", ("mholdt5", True)), ("повтор, период 2–10 с,\nсо сном", ("mrept5", True)),
            ("удержание около 10 минут,\nсо сном", ("mholdw5", True)), ("повтор, период около 2 минут,\nсо сном", ("mrepw5", True))]

    def value(m, a):
        f = _file(m, a[0], sleep=a[1])
        s = res(f)["summary"]
        return (*_episodes_ok(f), f, f", вызовов {s['infer']:.0f}")
    vals, labs, colors, used = _table(rows, ("tl3_a", "tl3_b"), value)
    fig, ax = canvas(9.2, 4.8, left=2.35, right=1.45, top=1.0 + 0.21 * len(vals))
    hbars(ax, [g for g, _ in rows], vals, colors, labels=labs, xlabel="эпизоды, где каждое намерение исполнено в свой момент (±0,15 с)")
    _legend_rows(fig, ax, vals, colors)
    titles(fig, "Шаг 2а: масштаб — удержание 10 минут и период 2 минуты",
           "Сон: пока до ближайшего намерения далеко, модель не вызывается, робот держит позу",
           "В обучении удержание не длиннее 30 с, период не длиннее 10 с. На длинных наборах по 24 эпизода. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 2а: масштаб удержания и повтора",
                what="Доля эпизодов, где каждое намерение исполнено в свой момент, при исполнении со сном: на тех же длинах, "
                     "что в обучении, и на длинах в 20 раз больше (удержание около 10 минут, период около 2 минут; по 24 "
                     "эпизода). В подписи на конце столбца — среднее число вызовов модели за эпизод.",
                sources=rel(*used), section="RESULTS.md, раздел 11",
                notes="Во сне робот повторяет зафиксированную позу, модель не вызывается; линия времени будит его перед "
                      "ближайшим намерением. Длины вне обучения проверены только со сном. Перенос по длине следует из "
                      "устройства (моменты считает код, кодирование времени насыщается, во сне позу держит исполнитель), а "
                      "не из обучения. Обучение каждой модели одно.")


@figure("r11_7_repeat_model_vs_code")
def r11_7(path):
    """Контроль к повтору: цепочку намерений ведёт код исполнителя; что из повтора делает модель?"""
    suites = [("незнакомые шаблоны", "mrept5"), ("знакомые команды", "mrep"), ("начало от лампы", "mreplamp")]
    models = [("tl3_a: повтор был в обучении", "tl3_a_step_012500", BLUE),
              ("tl2_a: модель этапа 1, повтора в обучении нет; код цепочки тот же", "tl2_a_step_010000", ORANGE)]
    groups, used = [], []
    vals = {lab: [] for lab, _, _ in models}
    labs = {lab: [] for lab, _, _ in models}
    for kind in ("first", "links"):
        for title, suite in suites:
            groups.append(("первое нажатие в момент\n(умение категории 1), " if kind == "first"
                           else "повторные нажатия в момент\n(звенья цепочки), ") + title)
            for lab, stem, _ in models:
                f = f"{stem}__{suite}__awake_self"
                eps = res(f)["episodes"]
                used.append(f)
                if kind == "first":
                    k, n = sum(bool(e["ints"][0]["ok"]) for e in eps), len(eps)
                else:
                    links = [x for e in eps for x in e["ints"] if x.get("rep")]
                    k, n = sum(bool(x["ok"]) for x in links), len(links)
                x, t = _frac(k, n)
                vals[lab].append(x)
                labs[lab].append(t)
    colors = {lab: c for lab, _, c in models}
    fig, ax = canvas(9.2, 5.6, left=2.95, right=0.9, top=1.0 + 0.21 * len(vals))
    hbars(ax, groups, vals, colors, labels=labs, xlabel="нажатия в пределах 0,15 с от своего момента")
    _legend_rows(fig, ax, vals, colors)
    titles(fig, "Шаг 2а: что в повторе делает модель, а что код исполнителя",
           "Следующее намерение цепочки после каждого касания ставит код; модель исполняет ближайшее намерение",
           "Обе модели получают одну и ту же цепочку намерений от одного и того же кода. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 2а: повтор — модель и код исполнителя",
                what="Контроль к категории 3. Цепочку повтора (поставить следующее намерение после касания, сосчитать "
                     "нажатия, остановиться) ведёт код исполнителя `eval3.py`. Оранжевый — модель этапа 1 `tl2_a`, в "
                     "обучении которой повтора не было, с тем же кодом и планировщиком; синий — `tl3_a`. Верхние три "
                     "группы — первое нажатие (обычное намерение категории 1), нижние три — повторные нажатия цепочки.",
                sources=rel(*sorted(set(used))), section="RESULTS.md, раздел 11, «Проверка после сессии»",
                notes="Первое нажатие обе модели исполняют одинаково. Повторные нажатия модель этапа 1 исполняет в момент "
                      "в 44–50 % случаев (часто на 2–3 с раньше срока или не исполняет): кода с цепочкой поверх модели "
                      "категории 1 недостаточно, исполнение повтора выучено. Ведение цепочки при этом остаётся в коде, а "
                      "не в модели — категория 3 в таком виде закрытой не считается. " + ONE_RUN)
