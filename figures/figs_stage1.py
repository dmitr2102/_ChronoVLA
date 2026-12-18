"""Картинки этапа 1: шаг 1б (RESULTS.md, раздел 9) и шаг 1в (раздел 10). Наборы m*, файлы проверок eval2.py."""
import numpy as np

from common import (AQUA, BLUE, COLORS, GRAY, INK, INK2, ORANGE, canvas, figure, hbars, legend, pct, rel, res, ru, save, style,
                    titles, train_loss)

ORANGE_DARK = "#9c3a08"     # вторая ступень оранжевого: тот же time_a, другой способ исполнения
DT = 0.05
ONE_RUN = "Каждая модель обучена один раз; разница в 1–2 эпизода не установлена."


def _ok(name):
    """Доля эпизодов «все намерения в момент» и подпись «97,9 % (94 из 96)»."""
    s = res(name)["summary"]
    k = round(s["ok"] * s["n"])
    return 100 * s["ok"], f"{ru(100 * s['ok'])} % ({k} из {s['n']})"


def _series(models, suites, fname):
    vals, labs, used = {}, {}, []
    for m, label in models:
        v, l = [], []
        for s, _ in suites:
            try:
                x, t = _ok(fname(m, s))
                used.append(fname(m, s))
            except FileNotFoundError:
                x, t = None, ""
            v.append(x)
            l.append(t)
        vals[label], labs[label] = v, l
    return vals, labs, used


# ---------------------------------------------------------------- шаг 1б
@figure("r09_1_tl2_vs_control")
def r09_1(path):
    suites = [("muntimed", "команды без времени"), ("m1seen", "одно намерение,\nзнакомые шаблоны"),
              ("m1held", "одно намерение,\nотложенные шаблоны"), ("m2held", "два намерения\nв одной команде"),
              ("mc2held", "две команды\nв разное время"), ("mact", "незнакомые формулировки\nдействия")]
    models = [("tl2_a", "модель со списком записей (tl2_a)"), ("none_a", "обычная SmolVLA, полный текст (none_a)")]
    fname = lambda m, s: f"{m}_step_010000__{s}__awake" + ("_self" if m == "tl2_a" else "")  # noqa: E731
    vals, labs, used = _series(models, suites, fname)
    fig, ax = canvas(8.0, 5.4, left=2.1)
    hbars(ax, [g for _, g in suites], vals, {models[0][1]: COLORS["tl2_a"], models[1][1]: COLORS["none_a"]}, labels=labs,
          xlabel="эпизоды, где каждое намерение исполнено в свой момент (±0,15 с)")
    legend(fig, ax, [(models[0][1], COLORS["tl2_a"]), (models[1][1], COLORS["none_a"])])
    titles(fig, "Шаг 1б: действие в назначенный момент", "Линия времени списком записей против той же SmolVLA без неё; те же демонстрации",
           "От текста до действия (режим self), без сна. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 1б: модель со списком записей против обычной SmolVLA",
                what="Доля эпизодов, в которых каждое намерение со временем исполнено в пределах 0,15 с от своего момента, а "
                     "каждое намерение без времени — исполнено. Синие столбцы — модель шага 1б (`tl2_a`): текст на входе очищен "
                     "от слов о времени, момент и содержание действия задаёт запись на линии времени. Серые — контроль "
                     "(`none_a`): обычная SmolVLA с полным текстом команды, обученная на тех же демонстрациях.",
                sources=rel(*used), section="RESULTS.md, раздел 9",
                notes="Контроль умеет действия (команды без времени — 48 из 48), но не умеет ждать. В наборе `mact` у контроля "
                      "засчитаны только эпизоды без времени (17 из 17), со временем — ни одного. У контроля наборы `m1held` и "
                      "`mact` посчитаны на 48 эпизодах, у `tl2_a` — на 96. Обучение каждой модели одно.")


@figure("r09_2_interventions")
def r09_2(path):
    rows = [("tl2_a_step_010000__mswap__awake_self_swap", "содержание двух записей\nпереставлено", "ok",
             "действия поменялись местами,\nоба в свой момент"),
            ("tl2_a_step_010000__mshift__awake_self_shift0p2", "первая запись\nсдвинута на +2 с", "ok", "оба действия в ожидаемый момент"),
            ("tl2_a_step_010000__mshift__awake_self_shift1m2", "вторая запись\nсдвинута на −2 с", "ok", "оба действия в ожидаемый момент"),
            ("tl2_a_step_010000__m1seen__awake_self_erase", "все намерения стёрты\n(событие записано)", "erase", "куб не схвачен")]
    vals, labs = [], []
    for f, _, kind, text in rows:
        s = res(f)["summary"]
        v = s["ok"] if kind == "ok" else 1.0 - s["grasped"]
        vals.append(100 * v)
        labs.append(f"{ru(100 * v)} % ({round(v * s['n'])} из {s['n']}): {text}")
    fig, ax = canvas(8.0, 3.9, left=1.9, right=0.2, top=0.75)
    name = "поведение идёт за записью"
    hbars(ax, [g for _, g, _, _ in rows], {name: vals}, {name: BLUE}, labels={name: labs}, xmax=100,
          xlabel="эпизоды, где поведение соответствует изменённой записи")
    ax.set_xlim(0, 190)
    titles(fig, "Шаг 1б: вмешательство в линию времени", "Текст команды и картинки не меняются — меняется только запись; модель tl2_a",
           "Без сна. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 1б: вмешательство в линию времени",
                what="Проверка того, что действие и его момент задаёт запись на линии времени, а не текст. В запись вносится "
                     "изменение (содержание двух намерений переставлено; момент одной записи сдвинут на 2 с; намерения стёрты), "
                     "текст команды и картинки остаются прежними. Столбец — доля эпизодов, где робот повёл себя так, как "
                     "требует изменённая запись.",
                sources=rel(*[r[0] for r in rows]), section="RESULTS.md, раздел 9",
                notes="На этапе 0 (модель с двумя местами на линии времени) подмена роли шла за записью в 3 % эпизодов, а при "
                      "стёртом намерении куб был схвачен в 79 % (RESULTS.md, раздел 5). Подмена содержания проверена на одной "
                      "паре действий («нажми» и «поставь»). Обучение одно.")


@figure("r09_3_executor_rule")
def r09_3(path):
    files = [("tl2_a_step_010000__m2held__awake_self_fix0", "правило до шага 1б:\nпоза обновляется\nкаждым чанком"),
             ("tl2_a_step_010000__m2held__awake_self_fix1", "строгое «стоять»:\nкоманды перед стартом\nне заменяются"),
             ("tl2_a_step_010000__m2held__awake_self", "правило шага 1б:\nпоза зафиксирована\nдо начала движения")]
    ok, fs, lo, lf = [], [], [], []
    for f, _ in files:
        eps = [e for e in res(f)["episodes"] if e["index"] < 48]
        a, b = sum(e["ok"] for e in eps), sum(e["false_start"] for e in eps)
        ok.append(pct(a, len(eps)))
        fs.append(pct(b, len(eps)))
        lo.append(f"{ru(pct(a, len(eps)))} % ({a} из {len(eps)})")
        lf.append(f"{ru(pct(b, len(eps)))} % ({b})")
    n1, n2 = "все намерения в момент", "фальстарт: схват ушёл больше чем на 5 см"
    fig, ax = canvas(8.0, 3.9, left=2.6)
    hbars(ax, [g for _, g in files], {n1: ok, n2: fs}, {n1: BLUE, n2: ORANGE}, labels={n1: lo, n2: lf}, xlabel="эпизоды")
    legend(fig, ax, [(n1, BLUE), (n2, ORANGE)])
    titles(fig, "Шаг 1б: результат держится на правиле «стоять» исполнителя", "Одни и те же веса tl2_a, набор m2held, первые 48 эпизодов",
           "Неподвижность при ожидании обеспечивает исполнитель, а не модель.")
    save(fig, path)
    return dict(title="Шаг 1б: три правила «стоять» у исполнителя на одних и тех же весах",
                what="Одна модель (`tl2_a`), один набор (`m2held`, первые 48 эпизодов), три варианта того, как исполнитель "
                     "держит позу, пока модель говорит «стоять». Синие столбцы — доля эпизодов, где оба намерения исполнены в "
                     "свой момент; оранжевые — доля эпизодов с фальстартом.",
                sources=rel(*[f for f, _ in files]), section="RESULTS.md, раздел 9",
                notes="Главная оговорка шага 1б: с прежним правилом те же веса дают 29 %. Правило отлаживалось на части этих же "
                      "эпизодов.")


@figure("r09_4_second_run")
def r09_4(path):
    runs = [("tl2_a", "первый запуск обучения (tl2_a)"), ("tl2_b", "второй запуск, другое зерно (tl2_b)")]
    rows = [("m1seen", "", "ok", "одно намерение\n(категория 1)"), ("m2held", "", "ok", "два намерения\nв одной команде"),
            ("mc2held", "", "ok", "две команды\nв разное время"), ("mshift", "_shift0p2", "ok", "первая запись\nсдвинута на +2 с"),
            ("mshift", "_shift1m2", "ok", "вторая запись\nсдвинута на −2 с"), ("mswap", "_swap", "ok", "содержание записей\nпереставлено"),
            ("m1seen", "_erase", "erase", "намерения стёрты:\nкуб не схвачен"),
            ("mlift", "", "beg", "«подними», начать в момент\n(без примеров со временем)"),
            ("mlift", "", "grasp", "«подними» к моменту:\nсхват закрыт в момент")]
    vals, labs, used = {}, {}, []
    for m, label in runs:
        v, l = [], []
        for s, tag, kind, _ in rows:
            f = f"{m}_step_010000__{s}__awake_self{tag}"
            used.append(f)
            if kind in ("beg", "grasp"):
                k, n = _lift(f)[kind]
            else:
                sm = res(f)["summary"]
                n = sm["n"]
                k = round((sm["ok"] if kind == "ok" else 1.0 - sm["grasped"]) * n)
            v.append(pct(k, n))
            l.append(f"{k} из {n}")
        vals[label], labs[label] = v, l
    fig, ax = canvas(8.0, 7.6, left=2.3, top=1.0)
    hbars(ax, [g for *_, g in rows], vals, {label: COLORS[m] for m, label in runs}, labels=labs,
          xlabel="эпизоды, где поведение соответствует записи (допуск 0,15 с)")
    legend(fig, ax, [(label, COLORS[m]) for m, label in runs])
    titles(fig, "Шаг 1б: два запуска обучения одной и той же модели", "Те же демонстрации, наборы и исполнитель; отличается только зерно обучения",
           "От текста до действия (режим self), без сна. Два запуска — два наблюдения; разница в 1–3 эпизода не установлена.")
    save(fig, path)
    return dict(title="Шаг 1б: два запуска обучения одной и той же модели",
                what="Модель шага 1б обучена дважды на одних и тех же демонстрациях с разным зерном (`tl2_a`, `tl2_b`). Первые "
                     "три группы — доля эпизодов, где каждое намерение исполнено в свой момент; следующие четыре — вмешательства "
                     "в линию времени (оба действия в ожидаемый момент; при стёртых намерениях — куб не схвачен); последние две — "
                     "«подними куб» со временем, которого в обучении не было (20 и 28 эпизодов набора `mlift`).",
                sources=rel(*dict.fromkeys(used)), section="RESULTS.md, раздел 9",
                notes="Критерии шага 1б у второго запуска выполнены на тех же или лучших цифрах. Расходится последняя группа: "
                      "«подними куб к моменту» второй запуск исполняет в 13 эпизодах из 28 (первый — в 26), в 12 эпизодах "
                      "нажимает на куб вместо подъёма. У второго запуска нет проверок со сном и наборов `m1held`, `mact`, "
                      "`m1w600`, `m2w600`, `mc2w600`.")


# ---------------------------------------------------------------- шаг 1в
M1C = [("skill_a", "умение, время не обучалось (skill_a)"), ("time_a", "надстройка: чтение линии времени, 1,5 млн (time_a)"),
       ("tlora_a", "надстройка с адаптерами, 4,9 млн (tlora_a)"), ("tl2_a", "общее обучение, 101 млн (tl2_a)")]
LBL = dict(M1C)


@figure("r10_1_addon_vs_joint")
def r10_1(path):
    suites = [("muntimed", "команды без времени"), ("m1seen", "«поставь» со временем"), ("m1tap", "«нажми» со временем"),
              ("m1pick", "«схвати и поставь»\nсо временем"), ("m2held", "два намерения\nв одной команде"),
              ("mc2held", "две команды\nв разное время")]
    vals, labs, used = _series(M1C, suites, lambda m, s: f"{m}_step_010000__{s}__awake_self")
    fig, ax = canvas(8.0, 7.5, left=1.9, top=1.25)
    hbars(ax, [g for _, g in suites], vals, {LBL[m]: COLORS[m] for m, _ in M1C}, labels=labs,
          xlabel="эпизоды, где каждое намерение исполнено в свой момент (±0,15 с)")
    legend(fig, ax, [(LBL[m], COLORS[m]) for m, _ in M1C[:2]], row=1)
    legend(fig, ax, [(LBL[m], COLORS[m]) for m, _ in M1C[2:]])
    titles(fig, "Шаг 1в: время как надстройка над замороженным умением",
           "В скобках у модели — сколько параметров обучалось на эпизодах со временем",
           "От текста до действия (режим self), без сна. У skill_a проверены только первые два набора. " + ONE_RUN)
    save(fig, path)
    return dict(title="Шаг 1в: время как надстройка над замороженным умением",
                what="Доля эпизодов, где каждое намерение исполнено в свой момент. Умение (`skill_a`) обучено только на командах "
                     "без времени и заморожено. `time_a` — поверх него обучено только чтение линии времени (1,5 млн параметров "
                     "из 451 млн). `tlora_a` — то же и малые адаптеры в генераторе действий (4,9 млн). `tl2_a` — общее обучение "
                     "шага 1б (101 млн обучаемых параметров), для сравнения.",
                sources=rel(*used), section="RESULTS.md, раздел 10",
                notes="Серый столбец на «поставь» со временем — нижняя граница: умение ждать не умеет. У `skill_a` остальные "
                      "наборы со временем не проверялись. Обучение каждой модели одно; наборы по 48–96 эпизодов.")


def _lift(name):
    d = res(name)
    beg = [e for e in d["episodes"] if e["ints"][0]["asp"] == 1]
    acc = [e for e in d["episodes"] if e["ints"][0]["asp"] == 0]
    t = lambda e: e["ints"][0]["t"]  # noqa: E731
    near = lambda e, key: e[key] is not None and abs(e[key] - t(e)) * DT <= 0.15 + 1e-9  # noqa: E731
    return dict(beg=(sum(e["ints"][0]["ok"] for e in beg), len(beg)), grasp=(sum(near(e, "grasped_at") for e in acc), len(acc)),
                lifted=(sum(near(e, "lifted_at") for e in acc), len(acc)))


@figure("r10_2_lift_transfer")
def r10_2(path):
    groups = [("beg", "«начать в момент»:\nробот тронулся в момент"), ("grasp", "«выполнить к моменту»:\nсхват закрыт в момент"),
              ("lifted", "«выполнить к моменту»:\nкуб поднят в момент")]
    models = M1C + [("tl2_b", "общее обучение, второй запуск (tl2_b)")]
    vals, labs, used = {}, {}, []
    for m, label in models:
        f = f"{m}_step_010000__mlift__awake_self"
        try:
            r = _lift(f)
            used.append(f)
        except FileNotFoundError:
            vals[label], labs[label] = [None] * 3, [""] * 3
            continue
        vals[label] = [pct(*r[k]) for k, _ in groups]
        labs[label] = [f"{r[k][0]} из {r[k][1]}" for k, _ in groups]
    fig, ax = canvas(8.0, 5.8, left=2.2, top=1.45)
    hbars(ax, [g for _, g in groups], vals, {label: COLORS[m] for m, label in models}, labels=labs, xlabel="эпизоды (допуск 0,15 с)")
    legend(fig, ax, [(label, COLORS[m]) for m, label in models[:2]], row=2)
    legend(fig, ax, [(label, COLORS[m]) for m, label in models[2:4]], row=1)
    legend(fig, ax, [(label, COLORS[m]) for m, label in models[4:]])
    titles(fig, "Шаг 1в: перенос времени на действие «подними куб»",
           "В обучении «подними куб» было только без времени",
           "Набор mlift, 48 эпизодов. Скриптовый решатель закрывает схват в момент и поднимает куб после, поэтому по третьей "
           "мере он сам даёт ноль. Общее обучение запущено дважды, остальные модели — по одному разу.")
    save(fig, path)
    return dict(title="Шаг 1в: перенос времени на действие «подними куб»",
                what="«Подними куб» в обучении встречалось только без времени. Три меры: для намерений «начать в момент» — "
                     "робот тронулся в пределах 0,15 с от момента (20 эпизодов); для «выполнить к моменту» (28 эпизодов) — схват "
                     "закрылся на кубе в момент (так исполняет решатель) и куб поднят на 5 см в момент (строго).",
                sources=rel(*used), section="RESULTS.md, раздел 10",
                notes="«Начать в момент» переносится у всех моделей с обученным временем. «Выполнить к моменту» у надстройки "
                      "`time_a` не переносится: в 27 эпизодах из 28 робот нажимает на куб вместо подъёма. У общего обучения "
                      "перенос «к моменту» зависит от запуска: 26 из 28 у `tl2_a` и 13 из 28 у `tl2_b` (в 12 эпизодах — "
                      "нажатие вместо подъёма). По строгой мере ноль у всех, включая решатель. 20 и 28 эпизодов.")


def _acc(name, key=None):
    """Намерения «выполнить к моменту»: сколько в пределах 0,15 и 0,05 с. key — событие эпизода вместо меры из файла."""
    d = res(name)
    err = []
    for e in d["episodes"]:
        for x in e["ints"]:
            if x["asp"] == 0 and x["timed"]:
                v = x["err"] if key is None else (None if e[key] is None else (e[key] - x["t"]) * DT)
                err.append(None if v is None else abs(v))
    n = len(err)
    return [sum(v is not None and v <= lim + 1e-9 for v in err) for lim in (0.15, 0.05)], n


@figure("r10_3_begin_minus_duration")
def r10_3(path):
    rows = [("m1tap", "_lead20", None, "«нажми»"), ("m1pick", "_lead22", None, "«схвати и поставь»"),
            ("m1seen", "_lead55", None, "«поставь»"), ("mlift", "_lead31", "lifted_at", "«подними»\n(без примеров\nсо временем)")]
    n1, n2 = "выученное «к моменту»: подойти, ждать в готовой позе, довести", "«начать за длительность действия до момента»"
    fig = None
    used, panels = [], []
    for lim_i, lim in enumerate(("0,15 с", "0,05 с")):
        v1, v2, l1, l2 = [], [], [], []
        for s, tag, key, _ in rows:
            a, n = _acc(f"time_a_step_010000__{s}__awake_self", key)
            b, _ = _acc(f"time_a_step_010000__{s}__awake_self{tag}", key)
            v1.append(pct(a[lim_i], n)); v2.append(pct(b[lim_i], n))
            l1.append(f"{a[lim_i]} из {n}"); l2.append(f"{b[lim_i]} из {n}")
            if lim_i == 0:
                used += [f"time_a_step_010000__{s}__awake_self", f"time_a_step_010000__{s}__awake_self{tag}"]
        panels.append((lim, {n1: v1, n2: v2}, {n1: l1, n2: l2}))
    import matplotlib.pyplot as plt
    W, H = 9.0, 5.0
    fig = plt.figure(figsize=(W, H), dpi=200)
    axes = [fig.add_axes([1.9 / W, 0.85 / H, 3.2 / W, 1 - 2.1 / H]), fig.add_axes([5.55 / W, 0.85 / H, 3.2 / W, 1 - 2.1 / H])]
    for ax, (lim, vals, labs) in zip(axes, panels):
        hbars(ax, [g for *_, g in rows], vals, {n1: ORANGE, n2: ORANGE_DARK}, labels=labs, xlabel=f"намерения в пределах {lim} от момента")
        ax.set_xlim(0, 135)
    axes[1].set_yticklabels([])
    legend(fig, axes[0], [(n1, ORANGE)], row=1)
    legend(fig, axes[0], [(n2, ORANGE_DARK)])
    titles(fig, "Шаг 1в: «выполнить к моменту» двумя способами на одной модели (time_a)",
           "Длительность действия измерена по исполнениям той же моделью команд без времени на других эпизодах",
           "Для «подними» событие — куб поднят на 5 см. Длительность — константа, её считает код. Одно обучение.")
    save(fig, path)
    return dict(title="Шаг 1в: «выполнить к моменту» — выученное поведение против «начать за длительность действия»",
                what="Одна модель (`time_a`), намерения «выполнить к моменту t». Светлые столбцы — модель получает запись "
                     "«выполнить к t» и ведёт себя, как выучила по демонстрациям со временем. Тёмные — исполнитель подаёт ту же "
                     "запись как «начать в t − D», где D — медианная длительность этого действия в исполнениях той же моделью "
                     "команд без времени (набор `muntimed`): 20 шагов для «нажми», 22 для «схвати», 55 для «поставь», 31 для "
                     "«подними». Слева допуск 0,15 с, справа 0,05 с.",
                sources=rel(*used) + rel("time_a_step_010000__muntimed__awake_self"), section="RESULTS.md, раздел 10",
                notes="Приём общий (работает на действии без примеров со временем), но грубее выученного: в 0,05 с попадает "
                      "меньше намерений. D — константа, которую считает код по событиям симулятора; на этой сцене длительности "
                      "действий почти не зависят от положения куба. 23–50 намерений на строку, одно обучение.")


@figure("r10_4_training_loss")
def r10_4(path):
    runs = [("tl2_a", "tl2_a, общее обучение"), ("time_a", "time_a, только чтение линии времени"), ("tlora_a", "tlora_a, с адаптерами")]
    fig, ax = canvas(8.0, 4.4, left=0.85, right=3.0, top=0.85)
    ends = []
    for m, label in runs:
        s, l = train_loss(m)
        ax.plot(s, l, color=COLORS[m], linewidth=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        tail = float(np.mean(l[-5:]))
        ax.plot([s[-1]], [l[-1]], "o", color=COLORS[m], markersize=5.5, markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ends.append((tail, s[-1], f"{label}: {ru(tail, 3)}"))
    ax.set_yscale("log")
    ax.set_xlim(0, 10000)
    ys = sorted(ends)                                    # подписи концов линий; раздвигаются, если ближе 12 %
    for i in range(1, len(ys)):
        if ys[i][0] < ys[i - 1][0] * 1.3:
            ys[i] = (ys[i - 1][0] * 1.3, ys[i][1], ys[i][2])
    for y, x, text in ys:
        ax.text(x + 180, y, text, va="center", ha="left", fontsize=8, color=INK, clip_on=False)
    ax.set_xlabel("шаг обучения", fontsize=8.5)
    ax.set_ylabel("потеря (логарифмическая шкала)", fontsize=8.5)
    ax.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    ax.set_yticklabels(["0,01", "0,02", "0,05", "0,1", "0,2", "0,5", "1"])
    ax.minorticks_off()
    style(ax, "y")
    ax.tick_params(axis="y", colors=INK2)
    titles(fig, "Шаг 1в: потеря при обучении на эпизодах со временем",
           "Одни и те же демонстрации; у подписи — среднее за последние 500 шагов",
           "time_a и tlora_a начинают с замороженного умения skill_a; у tl2_a обучается весь генератор действий.")
    save(fig, path)
    return dict(title="Шаг 1в: потеря при обучении трёх моделей на одних и тех же демонстрациях",
                what="Потеря (среднее за 100 шагов) по журналам обучения. `tl2_a` — общее обучение генератора действий; "
                     "`time_a` — поверх замороженного умения обучается только чтение линии времени; `tlora_a` — оно же и "
                     "адаптеры. Демонстрации одни и те же (`raw_mtrain`, 1575 эпизодов).",
                sources=[f"vla/logs/train_{m}.log" for m, _ in runs], section="RESULTS.md, раздел 10",
                notes="Потеря на обучении, не на проверке. Показывает, насколько каждая модель способна подогнать поведение со "
                      "временем: одно чтение линии времени останавливается заметно выше.")


@figure("r10_5_heldout_tap")
def r10_5(path):
    models = [("time_a", "чтение линии времени, «нажми» со временем было (time_a)"),
              ("time_h", "чтение линии времени, не было (time_h)"),
              ("tlora_a", "с адаптерами, «нажми» со временем было (tlora_a)"),
              ("tlora_h", "с адаптерами, не было (tlora_h)")]
    groups = [("muntimed", "команды без времени"), ("m1seen", "«поставь» со временем"),
              ("m1pick", "«схвати и поставь»\nсо временем"), ("m1tap", "«нажми» со временем"),
              ("mlift", "«подними», начать в момент:\nкуб поднят")]
    vals, labs, used = {}, {}, []
    for m, label in models:
        v, l = [], []
        for s, _ in groups:
            f = f"{m}_step_010000__{s}__awake_self"
            try:
                eps = res(f)["episodes"]
                used.append(f)
            except FileNotFoundError:
                v.append(None)
                l.append("")
                continue
            if s == "mlift":
                eps = [e for e in eps if e["ints"][0]["asp"] == 1]
                k = sum(e["lifted_at"] is not None for e in eps)
            else:
                k = sum(bool(e["ok"]) for e in eps)
            v.append(pct(k, len(eps)))
            l.append(f"{k} из {len(eps)}")
        vals[label], labs[label] = v, l
    fig, ax = canvas(8.0, 7.4, left=2.1, top=1.45)
    hbars(ax, [g for _, g in groups], vals, {label: COLORS[m] for m, label in models}, labels=labs, xlabel="эпизоды")
    legend(fig, ax, [(label, COLORS[m]) for m, label in models[:2]], row=1)
    legend(fig, ax, [(label, COLORS[m]) for m, label in models[2:]])
    titles(fig, "Шаг 1в: надстройка без примеров „нажми“ со временем",
           "Четыре надстройки поверх одного замороженного умения: без адаптеров и с ними;\n"
           "в каждой паре модели отличаются тем, было ли „нажми“ со временем в обучении",
           "Одно обучение каждой модели. У time_h и tlora_h в обучении 952 эпизода вместо 1575.")
    save(fig, path)
    return dict(title="Шаг 1в: надстройка без примеров «нажми» со временем",
                what="Четыре надстройки поверх одного замороженного умения (`skill_a`): у `time_a` и `time_h` обучается только "
                     "чтение линии времени, у `tlora_a` и `tlora_h` — оно же и малые адаптеры в генераторе действий. У `time_a` "
                     "и `tlora_a` в обучении были эпизоды, где у «нажми» есть время; у `time_h` и `tlora_h` их нет "
                     "(`--no_timed tap`): «нажми» со временем для них отложенное действие. В первых четырёх группах — доля "
                     "эпизодов, где все намерения исполнены в свой момент (±0,15 с); в последней — доля эпизодов «подними "
                     "куб, начать в момент», где куб вообще поднят.",
                sources=rel(*used), section="RESULTS.md, раздел 10",
                notes="«Подними куб» со временем не было в обучении ни у одной из четырёх моделей. В последней группе 20 эпизодов "
                      "набора `mlift`, в остальных — 48 или 96. У `time_h` и `tlora_h` в обучении 952 эпизода вместо 1575: из "
                      "набора убраны все эпизоды с «нажми» со временем. С адаптерами отложенное «нажми» со временем чаще "
                      "доводится до касания (29 эпизодов из 48 против 0), но не в свой момент: рука уходит к кубу заранее. "
                      "Обучение каждой модели одно.")


@figure("r10_6_addon_second_run")
def r10_6(path):
    runs = [("tlora_a", "первый запуск обучения (tlora_a)"), ("tlora_b", "второй запуск, другое зерно (tlora_b)")]
    rows = [("m1seen", "", "ok", "одно намерение:\n«поставь»"), ("m1tap", "", "ok", "одно намерение:\n«нажми»"),
            ("m1pick", "", "ok", "одно намерение:\n«схвати»"), ("m2held", "", "ok", "два намерения\nв одной команде"),
            ("mc2held", "", "ok", "две команды\nв разное время"), ("mswap", "_swap", "ok", "содержание записей\nпереставлено"),
            ("m1seen", "_erase", "erase", "намерения стёрты:\nкуб не схвачен"),
            ("mlift", "", "beg", "«подними», начать в момент\n(без примеров со временем)"),
            ("mlift", "", "grasp", "«подними» к моменту:\nсхват закрыт в момент")]
    vals, labs, used = {}, {}, []
    for m, label in runs:
        v, l = [], []
        for s, tag, kind, _ in rows:
            f = f"{m}_step_010000__{s}__awake_self{tag}"
            used.append(f)
            if kind in ("beg", "grasp"):
                k, n = _lift(f)[kind]
            else:
                eps = res(f)["episodes"]
                n = len(eps)
                k = sum(bool(e["ok"]) for e in eps) if kind == "ok" else sum(e["grasped_at"] is None for e in eps)
            v.append(pct(k, n))
            l.append(f"{k} из {n}")
        vals[label], labs[label] = v, l
    fig, ax = canvas(8.0, 7.6, left=2.3, top=1.0)
    hbars(ax, [g for *_, g in rows], vals, {label: COLORS[m] for m, label in runs}, labels=labs,
          xlabel="эпизоды, где поведение соответствует записи (допуск 0,15 с)")
    legend(fig, ax, [(label, COLORS[m]) for m, label in runs])
    titles(fig, "Шаг 1в: два запуска обучения надстройки с адаптерами",
           "То же замороженное умение, демонстрации, наборы и исполнитель; отличается только зерно обучения",
           "От текста до действия (режим self), без сна. Два запуска — два наблюдения; разница в 1–2 эпизода не установлена.")
    save(fig, path)
    return dict(title="Шаг 1в: два запуска обучения надстройки с адаптерами",
                what="Надстройка с адаптерами (чтение линии времени и LoRA ранга 16 поверх замороженного умения `skill_a`) "
                     "обучена дважды с разным зерном (`tlora_a`, `tlora_b`). Первые пять групп — доля эпизодов, где каждое "
                     "намерение исполнено в свой момент; следующие две — вмешательства в линию времени (оба действия в "
                     "ожидаемый момент; при стёртых намерениях — куб не схвачен); последние две — «подними куб» со "
                     "временем, которого в обучении не было (20 и 28 эпизодов набора `mlift`).",
                sources=rel(*dict.fromkeys(used)), section="RESULTS.md, раздел 10",
                notes="На наборах с примерами со временем второй запуск повторяет первый в пределах двух эпизодов; вывод "
                      "«чтения линии времени и адаптеров хватает, чтобы доучить время поверх замороженного умения» держится "
                      "на двух обучениях. «Подними куб к моменту» как «схват в момент» — 24 и 20 эпизодов из 28. Проверок со "
                      "сном у надстроек нет. Второго запуска надстроек без «нажми» со временем (`time_h`, `tlora_h`) и "
                      "надстройки без адаптеров (`time_a`) нет.")
