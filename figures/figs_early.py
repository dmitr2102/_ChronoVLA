"""Картинки ранних этапов: игрушечный мир и этап 0 на SmolVLA (RESULTS.md, разделы 1–8).

Все числа читаются из prototype/results/*.json и vla/results/*.json. Подсчёты повторяют скрипты разбора
(vla/summarize.py, summarize_roles.py, interv.py, wait_moves.py, diag.py, plan2_table.py); их модуль vla/common.py
здесь не импортируется (имя совпадает с figures/common.py), поэтому шаг управления и допуск записаны ниже.
"""
import json
import os

import numpy as np

from common import (AQUA, BLUE, GRAY, GRID, INK, INK2, ORANGE, PROTO, canvas, figure, hbars, legend, pct, rel, res, ru,
                    save, style, titles)

DT = 0.05                      # шаг управления в ManiSkill, с
TOL = 0.15 + 1e-9              # «в момент»
ONE_RUN = "Каждая модель обучена один раз; разница в 1–2 процентных пункта не установлена."
S3 = (BLUE, ORANGE, AQUA)      # проверенный порядок трёх рядов


def proto(name):
    f = os.path.join(PROTO, name + ".json")
    if not os.path.exists(f):
        raise FileNotFoundError(f"нет файла prototype/results/{name}.json")
    return json.load(open(f))


def prel(*names):
    return [f"prototype/results/{n}.json" for n in names]


def _of(k, n):
    """«97,9 % (94 из 96)»."""
    return f"{ru(pct(k, n))} % ({k} из {n})"


def _cnt(frac, n):
    return int(round(frac * n))


def _within(name):
    """Доля «в момент» из сводки файла vla/results: значение в %, подпись, число эпизодов."""
    s = res(name)["summary"]
    k = _cnt(s["in_015"], s["n"])
    return pct(k, s["n"]), _of(k, s["n"]), s


def _panel(fig, x, y, w, h):
    W, H = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def _ptitle(ax, text):
    ax.set_title(text, loc="left", fontsize=9, color=INK, pad=8, fontweight="bold")


# ---------------------------------------------------------------- раздел 1: игрушечный мир
PROTO_V = [("ours", "ours: своя разность времени\nу каждого действия чанка"),
           ("chunk", "chunk: одна разность\nна весь чанк"),
           ("raw", "raw: число из инструкции и\nпрошедшее время порознь"),
           ("ext", "ext: флажок внешнего таймера"),
           ("none", "none: времени нет")]
PROTO_FILE = "__seen+holes_N+x2+rate_fast+rate_slow+hit_only+pausable"


def _pf(v):
    """Файл варианта игрушечного мира; у внешнего таймера прогон назван ext_fire."""
    return ("ext_fire" if v == "ext" else v) + PROTO_FILE


@figure("r01_1_toy_time_input")
def r01_1(path):
    kinds = [("start", "старт в момент"), ("hit", "касание в момент"), ("release", "отпускание в момент")]
    vals = {lab: [] for _, lab in kinds}
    for v, _ in PROTO_V:
        d = proto(_pf(v))["seen"]
        for k, lab in kinds:
            vals[lab].append(100 * d[k]["within"])
    labs = {lab: [ru(x) + " %" for x in vals[lab]] for _, lab in kinds}
    fig, ax = canvas(8.0, 6.2, left=2.4, top=1.0)
    hbars(ax, [g for _, g in PROTO_V], vals, dict(zip(vals, S3)), labels=labs,
          xlabel="попытки, где момент выдержан (допуск — два шага управления + 0,05 с)")
    legend(fig, ax, list(zip(vals, S3)))
    titles(fig, "Игрушечный мир: как подавать время генератору действий",
           "Интервалы из обучения (до 60 с), без сна; одни и те же задания для всех вариантов",
           "Точечный робот, события даны готовыми, 1024 эпизода на вариант. " + ONE_RUN)
    save(fig, path)
    return dict(title="Игрушечный мир: пять способов подать время генератору действий",
                what="Политика с чанками действий в простом мире (точечный робот, кнопка, две лампы) должна начать движение, "
                     "коснуться кнопки или отпустить её в назначенный момент. Варианты различаются только тем, что о времени "
                     "получает генератор действий: разность до записи линии времени у каждого действия (`ours`), одну "
                     "разность на чанк (`chunk`), число и прошедшее время порознь (`raw`), флажок внешнего таймера (`ext`) "
                     "или ничего (`none`). Столбец — доля попыток в допуске.",
                sources=prel(*[_pf(v) for v, _ in PROTO_V]), section="RESULTS.md, раздел 1",
                notes="Записи линии времени даны готовыми, события — тоже; восприятия и настоящего языка нет. Внешний таймер "
                      "не знает расстояния до кнопки, поэтому «касание в момент» у него проваливается. Одно обучение на "
                      "вариант; подробности — `prototype/README.md`.")


@figure("r01_2_toy_long_wait")
def r01_2(path):
    left = [("ours__wait_600+hold_600+wait_3600", "первая версия, без сна"),
            ("ours_sleep__seen+wait_600+hold_600+wait_3600", "первая версия, сон\nпо предсказанной длительности"),
            ("ptr_sleep__seen+wait_600+hold_600+wait_3600", "сон по записи (ptr)"),
            ("sat__seen+holes_N+x2+rate_fast+rate_slow2+rate_slow+hit_only+wait", "насыщение, без сна (sat)"),
            ("aug_sleep__seen+wait_600+hold_600+wait_3600", "сон по записи + обучение\nна растянутых ожиданиях (aug)"),
            ("sat_sleep__seen+wait_600+hold_600+wait_3600", "сон по записи\n+ насыщение (sat)")]
    n1, n2 = "старт в момент", "касание в момент"
    lv = {n1: [], n2: []}
    for f, _ in left:
        d = proto(f)["wait_600"]
        lv[n1].append(100 * d["start"]["within"])
        lv[n2].append(100 * d["hit"]["within"])
    big = "sat_sleep__big_10min+big_1h+big_10h+big_week+big_hold_10h"
    right = [("big_10min", "10 минут"), ("big_1h", "1 час"), ("big_10h", "10 часов"), ("big_week", "1 неделя"),
             ("big_hold_10h", "удержание\nкнопки 10 часов")]
    B = proto(big)
    rv = [100 * B[k]["hit"]["within"] for k, _ in right]
    rl = [f"{ru(v)} % · {B[k]['decisions']:.0f} вызовов" for v, (k, _) in zip(rv, right)]
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10.0, 5.4), dpi=200)
    a1 = _panel(fig, 2.35, 0.85, 3.3, 3.3)
    a2 = _panel(fig, 7.05, 0.85, 2.6, 3.3)
    hbars(a1, [g for _, g in left], lv, {n1: BLUE, n2: ORANGE}, labels={k: [ru(x) + " %" for x in v] for k, v in lv.items()},
          xlabel="попытки в допуске")
    a1.set_xlim(0, 125)
    hbars(a2, [g for _, g in right], {n2: rv}, {n2: ORANGE}, labels={n2: rl}, xlabel="касание в допуске")
    a2.set_xlim(0, 175)
    a2.set_xticks([0, 50, 100])
    a2.set_xticklabels(["0 %", "50 %", "100 %"], fontsize=8)
    _ptitle(a1, "Ожидание 10 минут: шесть вариантов")
    _ptitle(a2, "sat со сном: от 10 минут до недели")
    legend(fig, a1, [(n1, BLUE), (n2, ORANGE)], row=1)
    titles(fig, "Игрушечный мир: долгое ожидание при обучении на интервалах до 60 с",
           "Слева — варианты на 10 минутах; справа — вариант sat со сном на ожиданиях до недели (у подписи — вызовов модели на эпизод)",
           "Шаг управления 0,1 с. Записи линии времени даны готовыми. Справа — по 1024 эпизода на ожидание. " + ONE_RUN)
    save(fig, path)
    return dict(title="Игрушечный мир: долгое ожидание — сон по записи и насыщение кодирования",
                what="Политика обучена на интервалах до 60 с. Слева — ожидание 10 минут: без сна робот уползает с места, сон "
                     "по предсказанной длительности просыпает момент; сон по записи линии времени (модель выбирает, до какой "
                     "записи спать, момент пробуждения считает код) и насыщение (разности больше 30 с подаются как 30 с) "
                     "вместе дают 100 %. Справа — тот же вариант на ожиданиях от 10 минут до недели: доля касаний в допуске "
                     "и число вызовов модели на эпизод.",
                sources=prel(*[f for f, _ in left], big), section="RESULTS.md, раздел 1",
                notes="Записи линии времени даны готовыми (без планировщика). Число вызовов растёт примерно на три с каждым "
                      "удесятерением ожидания. Без сна даже с насыщением робот уползает почти во всех эпизодах. Подробности и "
                      "полный путь от инструкции (`plan_sat`) — `prototype/README.md`.")


# ---------------------------------------------------------------- раздел 2: SmolVLA, одна лампа
VARS2 = [("ours", "ours: линия времени,\nразность у каждого действия"), ("chunk", "chunk: одна разность на чанк"),
         ("ext", "ext: флажок внешнего\nтаймера (обученный)"), ("raw", "raw: сырые числа\nв векторе состояния"),
         ("none", "none: времени нет")]


@figure("r02_1_smolvla_time_input")
def r02_1(path):
    sets = [("seen", "задержки 4–60 с из обучения"), ("holes", "«дыры» в задержках (не было в обучении)"),
            ("x2", "60–120 с (длиннее обучения)")]
    vals, labs, used = {}, {}, []
    for s, lab in sets:
        vals[lab], labs[lab] = [], []
        for v, _ in VARS2:
            f = f"{v}_step_010000__{s}__awake"
            x, t, _ = _within(f)
            used.append(f)
            vals[lab].append(x)
            labs[lab].append(t)
    fig, ax = canvas(8.0, 6.4, left=2.2, top=1.25)
    hbars(ax, [g for _, g in VARS2], vals, dict(zip(vals, S3)), labels=labs,
          xlabel="эпизоды, где куб поставлен на диск в назначенный момент (±0,15 с)")
    ax.set_xlim(0, 135)
    legend(fig, ax, list(zip(vals, S3))[:2], row=1)
    legend(fig, ax, list(zip(vals, S3))[2:])
    titles(fig, "SmolVLA, одна лампа: как подавать время генератору действий",
           "«Поставь куб через N с после того, как загорится лампа»; без сна",
           "Момент лампы сообщает симулятор, момент цели считает код. 96 эпизодов (60–120 с — 48). " + ONE_RUN)
    save(fig, path)
    return dict(title="SmolVLA, одна лампа: линия времени против других способов подать время",
                what="SmolVLA обучена ставить куб на диск через N секунд после загорания лампы. Варианты различаются входом "
                     "времени: разность до момента цели у каждого действия чанка (`ours`), одна разность на чанк (`chunk`), "
                     "флажок обученного внешнего таймера (`ext`), сырые числа (`raw`), ничего (`none`). Столбцы — доля "
                     "эпизодов, где куб поставлен в пределах 0,15 с от момента, на трёх наборах задержек.",
                sources=rel(*used), section="RESULTS.md, раздел 2",
                notes="Момент лампы — подсказка симулятора, момент цели считает код; модель здесь только исполняет. Флажок "
                      "таймера и сырые числа подаются через вектор состояния, разности — на вход генератора действий (пути "
                      "сигнала разные). Без времени куб ставится через ~4 с при любом N. У `ours` без поправки «стоять "
                      "после конца» робот двигается после конца задания во всех эпизодах (у `ours_t` — 0–1 %). На задаче с "
                      "переменной высотой (`ours_v`, `ext_v`, `bound_fixed_lead`) картинки нет.")


@figure("r02_2_smolvla_sleep")
def r02_2(path):
    groups = [("seen", None, "4–60 с"), ("x2", None, "60–120 с"), ("w600", None, "около 10 минут"),
              ("w3600", None, "около 1 часа"), ("w36000", None, "около 10 часов")]
    na, ns = "без сна: модель вызывается каждые 0,5 с", "со сном: модель вызывается, только когда нужна"
    vals, labs, used = {na: [], ns: []}, {na: [], ns: []}, []
    for s, _, _ in groups:
        for key, tag in ((na, "awake"), (ns, "sleep")):
            f = f"ours_step_010000__{s}__{tag}"
            try:
                x, t, sm = _within(f)
            except FileNotFoundError:
                vals[key].append(None)
                labs[key].append("")
                continue
            used.append(f)
            k = _cnt(sm["in_015"], sm["n"])
            vals[key].append(sm["infer"])
            labs[key].append(f"{sm['infer']:.0f} вызовов; в момент {k} из {sm['n']}")
    fig, ax = canvas(8.0, 5.0, left=1.5, top=1.25)
    hbars(ax, [g for *_, g in groups], vals, {na: ORANGE, ns: BLUE}, labels=labs, xmax=1300,
          xlabel="вызовов модели на эпизод")
    ax.set_xlim(0, 1900)
    ax.set_xticks([0, 250, 500, 750, 1000, 1250])
    ax.set_xticklabels(["0", "250", "500", "750", "1000", "1250"], fontsize=8)
    legend(fig, ax, [(na, ORANGE)], row=1)
    legend(fig, ax, [(ns, BLUE)])
    titles(fig, "SmolVLA, одна лампа: сон по линии времени",
           "Модель ours; задержка от лампы до момента цели — от секунд до 10 часов",
           "Без сна 1 ч и 10 ч не проверялись. 10 мин без сна — 16 эпизодов, со сном 48; 1 ч — 24; 10 ч — 16. Одно обучение.")
    save(fig, path)
    return dict(title="SmolVLA, одна лампа: ожидание со сном и без",
                what="Та же модель `ours`. Без сна исполнитель вызывает модель на каждом чанке (каждые 0,5 с); со сном — "
                     "спит до записи на линии времени и просыпается заранее. Длина столбца — среднее число вызовов модели на "
                     "эпизод, у подписи — сколько эпизодов выполнено в момент. Со сном число вызовов не зависит от длины "
                     "ожидания (около 17), точность не падает.",
                sources=rel(*used), section="RESULTS.md, раздел 2",
                notes="Правило сна простое и задано кодом исполнителя; на задаче с переменной высотой один сбой на 96 "
                      "эпизодов. Момент лампы — подсказка симулятора. Наборы небольшие (16–48 эпизодов на долгих ожиданиях).")


# ---------------------------------------------------------------- раздел 3: две лампы, модель строит линию времени
@figure("r03_1_two_lamps_self")
def r03_1(path):
    rows = [("dseen__awake_oracle", "подсказка симулятора\n(oracle)"),
            ("dseen__awake_self", "модель сама,\nпервый наблюдатель"),
            ("dseen__awake_self_w2", "модель сама,\nвторой наблюдатель"),
            ("dheld__awake_self_w2", "отложенные шаблоны"),
            ("dholes__awake_self_w2", "«дыры» 8–10 и 25–35 с"),
            ("dnovel__awake_self_w2", "незнакомые числа,\nодин знак"),
            ("dnovel2__awake_self_w2", "незнакомые числа,\nдва знака"),
            ("dx2__awake_self_w2", "60–120 с"),
            ("dseen__sleep_self", "со сном\n(первый наблюдатель)"),
            ("dw600__sleep_self", "около 10 минут, со сном\n(первый наблюдатель)")]
    n1, n2 = "в момент (±0,15 с)", "фальстарт: схват ушёл больше чем на 5 см до события"
    vals, labs, used = {n1: [], n2: []}, {n1: [], n2: []}, []
    for f, _ in rows:
        name = "plan_step_010000__" + f
        x, t, s = _within(name)
        used.append(name)
        k = _cnt(s["false_start"], s["n"])
        vals[n1].append(x)
        labs[n1].append(t)
        vals[n2].append(pct(k, s["n"]))
        labs[n2].append(_of(k, s["n"]))
    fig, ax = canvas(8.0, 8.4, left=1.9, top=1.25)
    hbars(ax, [g for _, g in rows], vals, {n1: BLUE, n2: ORANGE}, labels=labs, xlabel="эпизоды")
    ax.set_xlim(0, 135)
    legend(fig, ax, [(n1, BLUE)], row=1)
    legend(fig, ax, [(n2, ORANGE)])
    titles(fig, "SmolVLA, две лампы: модель сама строит линию времени",
           "Модель plan; задержки и шаблоны из обучения, без сна, второй наблюдатель — если не сказано иное",
           "Режим «сама»: событие замечает наблюдатель по кадрам, якорь выбирает планировщик по тексту; значение числа читает "
           "код. 96 эпизодов, 60–120 с — 48, 10 минут — 24. " + ONE_RUN)
    save(fig, path)
    return dict(title="SmolVLA, две лампы: модель сама строит линию времени",
                what="Две лампы загораются в случайные моменты, отсчёт — от названной лампы или от «сейчас». В режиме «сама» "
                     "момент события записывает наблюдатель по кадрам камеры, якорь выбирает планировщик по тексту; в режиме "
                     "oracle то и другое даёт симулятор. Синие столбцы — доля эпизодов, где куб поставлен в момент; оранжевые — "
                     "доля эпизодов, где схват ушёл больше чем на 5 см до события.",
                sources=rel(*used), section="RESULTS.md, раздел 3",
                notes="В каждой инструкции одно число, и его значение читает код регулярным выражением: указатель числа не "
                      "проверен. Якорь двоичный («сейчас» или названная лампа), единица одна — секунды. Отложенные шаблоны — "
                      "новые сочетания виденных фраз. Фальстарты без сна 8–15 % есть и с подсказкой симулятора; их причина "
                      "разобрана в разделах 6 и 7. Контрольных вариантов на этой задаче нет.")


# ---------------------------------------------------------------- раздел 4: роли намерения
@figure("r04_1_intent_roles")
def r04_1(path):
    rows = [("rseen__awake_oracle", "обученные шаблоны,\nподсказка симулятора"), ("rseen__awake_self", "обученные шаблоны"),
            ("rheld__awake_self", "отложенные шаблоны"), ("rnovel2__awake_self", "числа с двумя знаками"),
            ("rx2__awake_self", "60–120 с"), ("rseen__sleep_self", "обученные шаблоны,\nсо сном")]
    roles = [("place", "«положить к t*»: куб на диске в t*"), ("pick", "«схватить в t*»: куб схвачен в t*"),
             ("start", "«тронуться в t*»: схват сдвинулся в t*")]
    vals = {lab: [] for _, lab in roles}
    labs = {lab: [] for _, lab in roles}
    used = []
    for f, _ in rows:
        name = "role_step_010000__" + f
        eps = res(name)["episodes"]
        used.append(name)
        for r, lab in roles:
            sub = [e for e in eps if e["role"] == r]
            k = sum(e["err"] is not None and abs(e["err"]) <= TOL for e in sub)
            vals[lab].append(pct(k, len(sub)))
            labs[lab].append(f"{k} из {len(sub)}")
    fig, ax = canvas(8.0, 7.0, left=1.8, top=1.25)
    hbars(ax, [g for _, g in rows], vals, dict(zip(vals, S3)), labels=labs, xlabel="намерения, исполненные в момент (±0,15 с)")
    legend(fig, ax, list(zip(vals, S3))[:2], row=1)
    legend(fig, ax, list(zip(vals, S3))[2:])
    titles(fig, "SmolVLA, две лампы: что должно произойти в момент t*",
           "Модель role: роль намерения выбирает планировщик и пишет на линию времени; без сна, если не сказано иное",
           "96 эпизодов на набор, 60–120 с — 48. Провал «со сном» — ошибка исполнителя, см. r07_2. " + ONE_RUN)
    save(fig, path)
    return dict(title="SmolVLA, две лампы: роли намерения «положить», «схватить», «тронуться»",
                what="В инструкции сказано, что должно произойти в момент t*: куб лежит на диске, куб схвачен или робот "
                     "трогается. Столбцы — доля намерений каждой роли, исполненных в пределах 0,15 с от t*. «Тронуться» "
                     "засчитывается по первому сдвигу схвата на 2 см (минус 5 шагов), заданному заранее.",
                sources=rel(*used), section="RESULTS.md, раздел 4",
                notes="«Тронуться» без сна проваливается: схват уползает от исходной точки за время ожидания, хотя сам перенос "
                      "начинается по расписанию (мера по моменту схвата выбрана после просмотра результатов; на картинке её "
                      "нет). Провал «схватить» и «тронуться» со сном оказался ошибкой исполнителя (раздел 7, картинка r07_2). "
                      "Текст инструкции виден генератору действий напрямую, и роль он берёт из текста (раздел 5, r05_1). "
                      "Значение числа читает код.")


# ---------------------------------------------------------------- раздел 5: вмешательство в линию времени
def _behaviour(r):
    """По какой роли прошёл эпизод (правила vla/interv.py)."""
    if r["placed_at"] is None or r["grasped_at"] is None:
        return "none"
    if abs((r["placed_at"] - r["target"]) * DT) <= TOL:
        return "place"
    g = (r["grasped_at"] - r["target"]) * DT
    if abs(g) <= TOL:
        return "pick"
    if 0.95 - 1e-9 <= g <= 1.25 + 1e-9:
        return "start"
    return "none"


@figure("r05_1_interventions_stage0")
def r05_1(path):
    P = "plan_step_010000__dseen__awake_oracle"
    rec, txt, lrec, ltxt, groups, used = [], [], [], [], [], []

    def row(g, a, b, la, lb):
        groups.append(g)
        rec.append(a)
        txt.append(b)
        lrec.append(la)
        ltxt.append(lb)

    eps = res(P)["episodes"]
    used.append(P)
    k = sum(e["err"] is not None and abs(e["err"]) <= TOL for e in eps)
    row("без вмешательства", pct(k, len(eps)), None, _of(k, len(eps)) + ": в момент", "")
    for sh, tag in ((2.0, "+2"), (-2.0, "-2")):
        f = f"{P}_shift{tag}"
        eps = res(f)["episodes"]
        used.append(f)
        a = sum(e["err"] is not None and abs(e["err"] - sh) <= TOL for e in eps)
        b = sum(e["err"] is not None and abs(e["err"]) <= TOL for e in eps)
        row(f"момент намерения\nсдвинут на {tag.replace('-', '−')} с", pct(a, len(eps)), pct(b, len(eps)),
            _of(a, len(eps)) + ": в сдвинутый момент", _of(b, len(eps)) + ": в момент из текста")
    f = f"{P}_erase"
    eps = res(f)["episodes"]
    used.append(f)
    a = sum(e["placed_at"] is None for e in eps)
    b = sum(e["grasped_at"] is not None for e in eps)
    row("намерение стёрто\n(событие записано)", pct(a, len(eps)), pct(b, len(eps)),
        _of(a, len(eps)) + ": куб не поставлен", _of(b, len(eps)) + ": куб всё же схвачен")
    f = f"{P}_swap"
    eps = [e for e in res(f)["episodes"] if e["anchor"] != "now"]
    used.append(f)
    a = b = 0
    for e in eps:
        if e["placed_at"] is None:
            continue
        a += abs((e["placed_at"] - (e["swap_step"] + e["target"] - e["signal_step"])) * DT) <= TOL
        b += abs((e["placed_at"] - e["target"]) * DT) <= TOL
    row("событием записана\nдругая лампа", pct(a, len(eps)), pct(b, len(eps)),
        _of(a, len(eps)) + ": «другая лампа + N»", _of(b, len(eps)) + ": «названная лампа + N»")
    n = a = b = 0
    for forced in ("place", "pick", "start"):
        f = f"role_step_010000__rseen__awake_oracle_force_{forced}"
        used.append(f)
        for e in res(f)["episodes"]:
            if e["role"] == forced:
                continue
            n += 1
            beh = _behaviour(e)
            a += beh == forced
            b += beh == e["role"]
    row("роль на линии времени\nне та, что в тексте", pct(a, n), pct(b, n), _of(a, n) + ": роль из записи",
        _of(b, n) + ": роль из текста")
    n1, n2 = "поведение идёт за записью на линии времени", "поведение идёт за текстом (или за прежним моментом)"
    fig, ax = canvas(8.6, 6.4, left=1.85, right=0.2, top=1.25)
    hbars(ax, groups, {n1: rec, n2: txt}, {n1: BLUE, n2: ORANGE}, labels={n1: lrec, n2: ltxt}, xlabel="эпизоды")
    ax.set_xlim(0, 175)
    legend(fig, ax, [(n1, BLUE)], row=1)
    legend(fig, ax, [(n2, ORANGE)])
    titles(fig, "Этап 0: что управляет действием — запись на линии времени или текст",
           "Меняется только запись; текст инструкции и картинки прежние. Модель plan (роль — модель role), подсказка симулятора, без сна",
           "96 эпизодов; подмена лампы — 70 эпизодов с отсчётом от лампы; подмена роли — 192 эпизода, где запись и текст "
           "расходятся. " + ONE_RUN)
    save(fig, path)
    return dict(title="Этап 0: вмешательство в линию времени",
                what="Проверка, определяет ли действие запись на линии времени. В запись вносится изменение — момент намерения "
                     "сдвинут на 2 с, намерение стёрто, событием записана другая лампа, роль намерения заменена, — а текст и "
                     "картинки остаются прежними. Синий столбец — доля эпизодов, где робот повёл себя так, как требует "
                     "изменённая запись; оранжевый — как требуют текст или прежний момент.",
                sources=rel(*used), section="RESULTS.md, раздел 5",
                notes="Момент постановки идёт за записью (сдвиг, подмена лампы), опускание куба без намерения не происходит. "
                      "Но начало переноса записью-намерением не управляется (при стёртом намерении куб схвачен в 79 % эпизодов), "
                      "а роль намерения модель берёт из текста. Режим oracle: событие и якорь дал симулятор. Сдвиг на 2 с "
                      "равносилен другому N из обученного диапазона. Повтор проверки без вмешательства отличается на 2 эпизода из 96.")


# ---------------------------------------------------------------- раздел 6: лампа-помеха и длительность ожидания
S4 = ("dseen", "dheld", "dholes", "dx2")
S6 = S4 + ("dnovel", "dnovel2")
BINS = ((0, 4), (4, 6), (6, 8), (8, 10.01))


def _lamp(run, suites, tag):
    out, used = [], []
    for s in suites:
        f = f"{run}_step_010000__{s}__{tag}"
        out += [e for e in res(f)["episodes"] if e["anchor"] != "now"]
        used.append(f)
    return out, used


@figure("r06_1_false_starts_by_wait")
def r06_1(path):
    series = [("plan", S6, "awake_self_w2", "без сна: модель plan, 6 наборов", BLUE),
              ("plan_d", S4, "awake_self_w2", "без сна: plan_d (+ кадры «помеха горит»), 4 набора", ORANGE),
              ("plan", ("dseen",), "sleep_self", "со сном: модель plan, набор dseen, первый наблюдатель", AQUA)]
    vals, labs, used = {}, {}, []
    for run, suites, tag, lab, _ in series:
        E, u = _lamp(run, suites, tag)
        used += u
        vals[lab], labs[lab] = [], []
        for lo, hi in BINS:
            X = [e for e in E if lo <= e["signal_step"] * DT < hi]
            k = sum(e["false_start"] for e in X)
            vals[lab].append(pct(k, len(X)) if X else None)
            labs[lab].append(_of(k, len(X)) if X else "")
    groups = ["событие через 0–4 с", "4–6 с", "6–8 с", "8–10 с"]
    fig, ax = canvas(8.0, 5.6, left=1.6, top=1.45)
    hbars(ax, groups, vals, {lab: c for *_, lab, c in series}, labels=labs, xmax=50,
          xlabel="эпизоды с фальстартом: схват ушёл больше чем на 5 см до события")
    ax.set_xlim(0, 75)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xticklabels([f"{t} %" for t in (0, 10, 20, 30, 40, 50)], fontsize=8)
    for i, (*_, lab, c) in enumerate(series):
        legend(fig, ax, [(lab, c)], row=2 - i)
    titles(fig, "Этап 0: фальстарты зависят от того, сколько робот ждёт события",
           "Строки — когда от начала эпизода загорелась названная лампа; режим «сама», отсчёт от лампы",
           "Без сна — второй наблюдатель, наборы dseen, dheld, dholes, dx2 (+ dnovel, dnovel2 у plan). plan и plan_d обучены по "
           "одному разу. Со сном до события модель не вызывается, позу держит исполнитель.")
    save(fig, path)
    return dict(title="Этап 0: доля фальстартов растёт с длительностью ожидания; со сном их нет",
                what="Фальстарт — схват ушёл от исходной точки больше чем на 5 см до того, как загорелась названная лампа. "
                     "Эпизоды разбиты по тому, через сколько секунд от начала загорелась лампа. Без сна (модель вызывается "
                     "каждые 0,5 с) доля фальстартов растёт с длиной ожидания; `plan_d` — та же модель, при обучении которой в "
                     "каждый пакет добавлено 5 кадров «помеха горит, названная ещё нет» с меткой «стоять». Со сном до события "
                     "модель не вызывается.",
                sources=rel(*used), section="RESULTS.md, раздел 6",
                notes="Предположение, что фальстарты вызывает загоревшаяся лампа-помеха, не подтвердилось: при равном времени с "
                      "начала эпизода частоты почти равны, а добавка кадров (`plan_d`) порог 2 % не достигла. Разница plan и "
                      "plan_d не установлена (одно обучение, p = 0,15). У plan на тех же четырёх наборах, что у plan_d, другие "
                      "знаменатели (97 / 47 / 47 / 62 эпизода).")


# ---------------------------------------------------------------- раздел 7: диагностика ожидания и сна
@figure("r07_1_arm_drift")
def r07_1(path):
    name = "plan_step_010000__dseen__awake_self_w2_trace"
    E = [e for e in res(name)["episodes"] if e["anchor"] != "now"]
    for e in E:
        tr = np.array(json.loads(e["trace"]) if isinstance(e["trace"], str) else e["trace"])
        e["tr"] = tr[tr[:, 0] <= e["signal_step"]]
    ts, med, p90, cnt = [], [], [], []
    k = 1
    while True:
        d = np.array([e["tr"][k - 1, 1] for e in E if e["signal_step"] >= k and len(e["tr"]) >= k])
        if len(d) < 18:
            break
        ts.append(k * DT)
        med.append(np.median(d))
        p90.append(np.quantile(d, 0.9))
        cnt.append(len(d))
        k += 1
    calls = [c for e in E for c in json.loads(e["calls"]) if c[0] < e["signal_step"]]
    stand = pct(sum(c[1] for c in calls), len(calls))
    fig, ax = canvas(8.0, 4.6, left=0.85, right=2.4, top=0.85)
    for y, text in ((20, "2 см"), (50, "5 см — фальстарт")):
        ax.axhline(y, color=GRAY, linewidth=0.8, zorder=2)
        ax.text(ts[-1] + 0.12, y, text, va="center", ha="left", fontsize=7.5, color=INK2, clip_on=False)
    from common import BLUE_LIGHT
    ax.plot(ts, p90, color=BLUE_LIGHT, linewidth=1.5, solid_capstyle="round", zorder=3)
    ax.plot(ts, med, color=BLUE, linewidth=1.5, solid_capstyle="round", zorder=3)
    for ys, c, text in ((p90, BLUE_LIGHT, "90-й процентиль"), (med, BLUE, "медиана")):
        ax.plot([ts[-1]], [ys[-1]], "o", color=c, markersize=5.5, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.text(ts[-1] + 0.12, ys[-1], f"{text}: {ys[-1]:.0f} мм", va="center", ha="left", fontsize=8, color=INK, clip_on=False)
    ax.set_xlim(0, ts[-1])
    ax.set_ylim(0, max(p90) * 1.08)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("прошло с начала эпизода, с (событие ещё не наступило)", fontsize=8.5)
    ax.set_ylabel("уход схвата от исходной точки, мм", fontsize=8.5)
    style(ax, "y")
    ax.tick_params(axis="y", colors=INK2)
    titles(fig, "Этап 0: без сна рука медленно сползает, пока робот ждёт события",
           f"Модель plan, набор dseen, без сна; {cnt[0]} эпизодов с отсчётом от лампы, к {ru(ts[-1], 2)} с событие ещё не наступило в {cnt[-1]}",
           f"Чанк модели до события означает «стоять» в {stand:.0f} % из {len(calls)} вызовов, но «стоять» отсчитывается от уже "
           "сползшей позы. Линии обрезаны там, где ждущих эпизодов меньше 18. Одна проверка, одно обучение.")
    save(fig, path)
    return dict(title="Этап 0: как движется рука, пока робот без сна ждёт события",
                what="Уход схвата от исходной точки по шагам управления до события, по всем эпизодам с отсчётом от лампы, где "
                     "событие ещё не наступило: медиана и 90-й процентиль. Рука сползает с первой секунды и во всех эпизодах; "
                     "когда уход достигает около 5 см, начинается подход к кубу — это и есть фальстарт.",
                sources=rel(name), section="RESULTS.md, раздел 7",
                notes="Прогон с журналом пути (`--trace 1`), в нём фальстартов 15 против 10 в прежнем прогоне на тех же сценах "
                      "— разброс между запусками проверки. Почему «стоять» у модели смещено в сторону куба, не проверялось. "
                      "Со сном позу держит исполнитель, и фальстартов нет (r06_1).")


@figure("r07_2_sleep_fix")
def r07_2(path):
    runs = [("role_step_010000__rseen__awake_self", "без сна"),
            ("role_step_010000__rseen__sleep_self", "со сном, прежний исполнитель"),
            ("role_step_010000__rseen__sleep_self_fresh", "со сном, интервал проверок сброшен при событии")]
    roles = [("place", "«положить к t*»"), ("pick", "«схватить в t*»"), ("start", "«тронуться в t*»")]
    vals, labs = {}, {}
    for f, lab in runs:
        eps = res(f)["episodes"]
        vals[lab], labs[lab] = [], []
        for r, _ in roles:
            sub = [e for e in eps if e["role"] == r]
            k = sum(e["err"] is not None and abs(e["err"]) <= TOL for e in sub)
            vals[lab].append(pct(k, len(sub)))
            labs[lab].append(f"{k} из {len(sub)}")
    fig, ax = canvas(8.0, 5.0, left=1.5, top=1.45)
    hbars(ax, [g for _, g in roles], vals, dict(zip(vals, S3)), labels=labs, xlabel="намерения, исполненные в момент (±0,15 с)")
    for i, (lab, c) in enumerate(zip(vals, S3)):
        legend(fig, ax, [(lab, c)], row=2 - i)
    titles(fig, "Этап 0: сбои сна были ошибкой исполнителя",
           "Модель role, набор rseen, режим «сама»; одни и те же веса и сцены",
           "Исполнитель проверял модель всё реже (1, 2, 4, 8 с) и не сбрасывал интервал после события. Ключ сброса — "
           "диагностика, а не новое правило сна. 96 эпизодов, одна проверка на вариант.")
    save(fig, path)
    return dict(title="Этап 0: сон на ролях «схватить» и «тронуться» — исправление исполнителя",
                what="Одна модель (`role`), три способа исполнения: без сна; со сном по прежнему правилу; со сном, где интервал "
                     "проверок «сна без срока» сбрасывается, когда событие записано. Столбцы — доля намерений каждой роли, "
                     "исполненных в момент. После исправления сон точнее работы без сна, в том числе на роли «тронуться», "
                     "которая без сна проваливалась из-за сползания руки (r07_1).",
                sources=rel(*[f for f, _ in runs]), section="RESULTS.md, раздел 7",
                notes="Прогон с журналом решений (`…_sleep_self_trace`) повторяет прежний один в один. Два оставшихся промаха "
                      "«тронуться» — старт на 0,35 и 1,05 с раньше срока. На весах `plan` ключ не проверялся.")


# ---------------------------------------------------------------- раздел 8: шаг 1а, разбор команды на тексте
def _p2(run, split):
    return res(f"plan2_{run}__{split}")["metrics"]


@figure("r08_1_parser_heldout")
def r08_1(path):
    rows = [("f", "dev", "f: подбор, dev"), ("f", "test", "f: подбор, test"), ("f", "test2", "f: итоговая группа test2"),
            ("g", "dev", "g: подбор, dev"), ("g", "test", "g: подбор, test"), ("g", "test2", "g: подбор, test2"),
            ("g", "test3", "g: итоговая группа test3"), ("g", "test3new", "g: test3, только 18 новых\nпостроений из 34")]
    colors = dict(f=ORANGE, g=BLUE)
    used, pts = [], []
    for v, split, _ in rows:
        xs = []
        for i in range(3):
            run = f"{v}{i}"
            if split == "test3new":
                m = res(f"plan2_{run}__test3_bytpl")["metrics"]["by_tpl"]
                new = [x for x in m.values() if x["status"] == "new"]
                xs.append(100 * sum(x["full"] * x["count"] for x in new) / sum(x["count"] for x in new))
                used.append(f"plan2_{run}__test3_bytpl")
            else:
                xs.append(100 * _p2(run, split)["tpl"]["all"]["full"])
                used.append(f"plan2_{run}__{split}")
        pts.append(xs)
    fig, ax = canvas(8.0, 5.4, left=2.0, right=2.0, top=1.0)
    lo = 85
    ax.set_xlim(lo, 100.6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axvline(95, color=GRAY, linewidth=1.0, zorder=2)
    for i, ((v, _, _), xs) in enumerate(zip(rows, pts)):
        ax.plot([min(xs), max(xs)], [i, i], color=colors[v], linewidth=1.2, alpha=0.5, zorder=3, solid_capstyle="round")
        ax.scatter(xs, [i] * 3, s=46, color=colors[v], edgecolor="white", linewidth=1.2, zorder=4)
        ax.text(101.2, i, " / ".join(ru(x) for x in xs) + " %", va="center", ha="left", fontsize=7.5, color=INK, clip_on=False)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([g for *_, g in rows], fontsize=8.5)
    ax.set_xticks([85, 90, 95, 100])
    ax.set_xticklabels(["85 %", "90 %", "95 %", "100 %"], fontsize=8)
    ax.set_xlabel("команды с незнакомыми шаблонами, разобранные целиком (точка — запуск обучения 0, 1, 2)", fontsize=8.5)
    style(ax, "x")
    legend(fig, ax, [("вариант f: готовые шаблоны", ORANGE), ("вариант g: составные выражения времени", BLUE),
                     ("порог шага 95 %", GRAY)])
    titles(fig, "Шаг 1а: разбор команды планировщиком на незнакомых шаблонах",
           "Ось начинается с 85 %; у подписи справа — три запуска обучения",
           "Только текст, робота нет; значение длительности читает код. 1000 команд на условие (новые построения test3 — 558). "
           "Группы dev, test, test2, test3 теперь все просмотрены.")
    save(fig, path)
    return dict(title="Шаг 1а: доля команд, разобранных целиком, на группах подбора и на итоговых группах",
                what="Планировщик (2,2 млн параметров поверх замороженной языковой части SmolVLA) выделяет куски действий и "
                     "событий, связывает каждую длительность с действием и событием и определяет вид намерения. Точка — один "
                     "запуск обучения; мера — доля команд с незнакомыми шаблонами, разобранных целиком. Вариант f (готовые "
                     "шаблоны) не прошёл порог 95 % на своей итоговой группе `test2`; вариант g (составные выражения времени) "
                     "прошёл на новой итоговой группе `test3`, написанной отдельным агентом, но на её 18 новых построениях — "
                     "92–93 %.",
                sources=rel(*used), section="RESULTS.md, раздел 8 и «Дополнение»",
                notes="Все команды порождены грамматикой: три действия со временем, две лампы; это не свободная речь. Группы "
                      "подбора видели при разработке. Вся разница на новых построениях test3 — один шаблон, который не "
                      "разбирается ни разу. Различия в 1–2 п. п. между запусками не установлены.")


@figure("r08_2_parser_binding")
def r08_2(path):
    rows = [("f", "test2", "double_cross", "итоговая группа test2 (f):\nперекрёстные команды"),
            ("g", "test3", "double_cross", "итоговая группа test3 (g):\nперекрёстные команды"),
            ("g", "test3", "all", "итоговая группа test3 (g):\nвсе команды")]
    n1, n2 = "планировщик (главный запуск)", "контроль: число к действию по порядку в тексте"
    vals, labs, used = {n1: [], n2: []}, {n1: [], n2: []}, []
    for v, split, kind, _ in rows:
        ms = [_p2(f"{v}{i}", split)["tpl"][kind] for i in range(3)]
        used += [f"plan2_{v}{i}__{split}" for i in range(3)]
        b = [100 * m["bind"] for m in ms]
        o = 100 * ms[0]["order"]
        vals[n1].append(b[0])
        labs[n1].append(f"{ru(b[0])} %; три запуска: {' / '.join(ru(x) for x in b)}; команд {ms[0]['count']}")
        vals[n2].append(o)
        labs[n2].append(f"{ru(o)} %")
    fig, ax = canvas(8.6, 4.6, left=2.1, top=1.25)
    hbars(ax, [g for *_, g in rows], vals, {n1: BLUE, n2: GRAY}, labels=labs,
          xlabel="команды, где каждое число и событие привязаны к своему действию")
    ax.set_xlim(0, 200)
    legend(fig, ax, [(n1, BLUE)], row=1)
    legend(fig, ax, [(n2, GRAY)])
    titles(fig, "Шаг 1а: какое число к какому действию относится",
           "Перекрёстные команды: числа идут не в порядке действий («…the second 8 seconds after…, the first 5 seconds after…»)",
           "Незнакомые шаблоны. Значение числа читает код; сеть выбирает, к какому действию и событию оно относится.")
    save(fig, path)
    return dict(title="Шаг 1а: привязка числа и события к действию против правила «по порядку»",
                what="Доля команд, где планировщик связал каждую длительность с нужным действием и событием. Серый — контроль: "
                     "числа раздаются действиям по порядку их появления в тексте. На перекрёстных командах (числа идут не в "
                     "порядке действий) контроль не работает совсем, планировщик — почти всегда.",
                sources=rel(*used), section="RESULTS.md, раздел 8 и «Дополнение»",
                notes="Подпись у синего столбца — главный запуск и все три запуска. Ошибки привязки на test3 (все команды) — "
                      "почти целиком один шаблон, где вторая длительность привязывается к «сейчас». Грамматика шаблонная, это "
                      "не свободная речь.")
