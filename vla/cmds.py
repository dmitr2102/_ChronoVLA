"""Грамматика команд этапа 1 (шаг 1а): текст команды и разметка для планировщика.

Команда содержит до двух намерений. У намерения есть: кусок фразы с действием, вид («выполнить к моменту» —
ACC, «начать в момент» — BEG), якорь («сейчас» или событие, названное в команде) и длительность.
Команда без времени — одно намерение «начать сейчас». Слова о времени (якорь, длительность, связки) помечены
как вырезаемые: генератор действий получит команду без них (ROADMAP, этап 1, решение 4). Очищенный текст
собирается из кусков действий: «pick up the blue cube and put it on the red disc».

Обозначения в шаблонах: {A}, {A1}, {A2} — действие; {E}… — событие; {Q}… — длительность; {R} — продолжение
после «схвати» (остаётся в тексте, своего времени не имеет); [ … ] — вырезаемая часть.

Формулировки и шаблоны разбиты на группы: train — обучение; dev, test и test2 — подбор (test и test2 по очереди
были итоговыми и после своего прогона просмотрены); test3 — итоговая проверка, её написал отдельный агент, не
видевший шаблонов обучения (файл cmds_test3.py).

Кроме готовых шаблонов обучения есть составные (compose_tpl): выражение времени собирается из частей — наречие,
длительность, связка, слова ожидания, место события. Шаблон, дословно совпавший с шаблоном любой отложенной
группы, в обучение не попадает.

    make_cmd(rng, split, held, kind, lift) -> dict(text, clean, kind, cross, ints=[…], cut=[…])
"""
import re

import numpy as np

from common import HOLES, fmt_n, in_hole
from quant import quantities, words

ACC, BEG = 0, 1
COLORS = ("green", "yellow")

ACTIONS = {
    "place": dict(train=("put the blue cube on the red disc", "place the blue cube on the red disc",
                         "move the blue cube to the red disc", "move the blue cube from the green disc to the red disc"),
                  dev=("set the blue cube on the red disc",), test=("bring the blue cube over to the red disc",),
                  test2=("lay the blue cube on the red disc",)),
    "place_it": dict(train=("put it on the red disc", "place it on the red disc", "move it to the red disc"),
                     dev=("set it on the red disc",), test=("bring it over to the red disc",), test2=("lay it on the red disc",)),
    "pick": dict(train=("pick up the blue cube", "grab the blue cube", "grasp the blue cube"),
                 dev=("take hold of the blue cube",), test=("get a grip on the blue cube",), test2=("clutch the blue cube",)),
    "tap": dict(train=("tap the blue cube", "press down on the blue cube", "touch the top of the blue cube"),
                dev=("push down on the blue cube",), test=("tap on the top of the blue cube",), test2=("knock on the blue cube",)),
    # «подними куб» в обучении встречается только без времени (проверка переноса, шаг 1в)
    "lift": dict(train=("lift the blue cube", "raise the blue cube"),
                 dev=("lift the blue cube up",), test=("raise the blue cube into the air",), test2=("elevate the blue cube",)),
}
CONT = (" and {P}", ", then {P}", " and then {P}")
# Разнообразие для обучения разбора: случайные глагольные фразы на месте действия (aug в make_cmd), чтобы кусок
# действия находился по строению фразы, а не по знакомому глаголу. Глаголов из групп dev и test здесь нет.
AUG_VERBS = ("shift", "slide", "nudge", "rotate", "flip", "drag", "carry", "drop", "hold", "squeeze", "check",
             "inspect", "clean", "wipe", "roll", "turn", "tilt", "shake", "lower", "release", "cover", "flatten",
             "stack", "park", "rest", "position", "deliver", "transfer", "relocate", "return", "slip", "pull",
             "swing", "guide", "steer", "send", "hand", "toss", "fetch", "collect", "hoist", "haul", "tug",
             "twist", "spin", "bump", "brush", "scrub", "polish", "tip", "prop", "wedge", "pin", "clamp", "pinch",
             "cradle", "balance", "align", "center", "level", "load", "unload", "pack", "stow", "store", "hide",
             "show", "present", "offer", "pass", "throw", "catch", "sweep", "scoop", "dump", "weigh", "measure",
             "mark", "tag", "scan", "paint", "seal", "open", "close", "lock", "free")
AUG_PART = ("up", "down", "over", "out", "away", "off", "back")
AUG_LIGHT = ("take a look at", "have a go at", "make a grab for", "keep an eye on", "take care of",
             "put pressure on", "get rid of", "make contact with", "give a push to", "take a swing at")
AUG_PREP = ("on", "at", "against", "onto")
AUG_DEST = ("", "", "", " to the red disc", " onto the red disc", " on the green disc", " near the green disc",
            " away from the red disc", " off the green disc", " up", " down", " aside")
AUG_TAIL = ("", "", "", "", "", " gently", " carefully", " slowly", " again", " into the bin", " in mid-air",
            " off the table", " above the table", " for me", " right there")
EVENTS = dict(train=("the {c} lamp lights up", "the lamp turns {c}", "the {c} light comes on"),
              dev=("the {c} lamp switches on",), test=("the {c} light turns on",), test2=("the {c} lamp goes on",))

SINGLE = {
    (ACC, "lamp"): dict(train=("{A} [exactly {Q} after {E}]{R}.", "{A} [{Q} after {E}]{R}.", "[{Q} after {E},] {A}{R}.",
                               "[{Q} after {E}] {A}{R}.", "{A} [{Q} after the instant {E}]{R}."),
                        test2=("{A} [just {Q} after {E}]{R}.", "[right {Q} after {E},] {A}{R}."),
                        dev=("{A} [precisely {Q} after {E}]{R}.",),
                        test=("{A} [{Q} after the moment {E}]{R}.", "[exactly {Q} after {E},] {A}{R}.")),
    (ACC, "now"): dict(train=("{A} [exactly {Q} from now]{R}.", "{A} [in {Q}]{R}.", "{A} [{Q} from now]{R}."),
                       test2=("{A} [just {Q} from now]{R}.", "{A} [in precisely {Q}]{R}."),
                       dev=("{A} [in exactly {Q}]{R}.",), test=("{A} [{Q} from this moment]{R}.",)),
    (BEG, "lamp"): dict(train=("[when {E}, wait {Q}, then] {A}{R}.", "[wait {Q} after {E} and then] {A}{R}.",
                               "[after {E}, wait {Q} and] {A}{R}.", "[after {E}, wait for {Q}, then] {A}{R}."),
                        test2=("[as soon as {E}, wait {Q}, then] {A}{R}.", "[wait {Q} once {E}, and then] {A}{R}."),
                        dev=("[once {E}, wait {Q} and then] {A}{R}.",),
                        test=("[when {E}, hold on for {Q}, then] {A}{R}.", "[wait for {Q} after {E}, then] {A}{R}.")),
    (BEG, "now"): dict(train=("[wait {Q}, then] {A}{R}.", "[wait {Q} from now and then] {A}{R}.",
                              "[first wait {Q}, then] {A}{R}.", "[please wait {Q} and then] {A}{R}."),
                       test2=("[wait {Q} first, then] {A}{R}.", "[just wait {Q}, then] {A}{R}."),
                       dev=("[wait for {Q} and then] {A}{R}.",), test=("[hold on for {Q}, then] {A}{R}.",)),
}
UNTIMED = dict(train=("{A}{R}.", "please {A}{R}.", "{A}{R} [right now].", "can you {A}{R}?", "{A}{R}, please."),
               dev=("go ahead and {A}{R}.",), test=("{A}{R} [immediately].", "could you {A}{R}?"),
               test2=("kindly {A}{R}.", "would you {A}{R}?", "[now] {A}{R}."))
# (шаблон, вид первого, вид второго, якорь первого, якорь второго); якорь — имя события или "now"
DOUBLE = dict(
    train=(
        ("{A1} [{Q1} after {E1}] and {A2} [{Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("[{Q1} after {E1},] {A1}, and [{Q2} after {E2},] {A2}.", ACC, ACC, "E1", "E2"),
        ("[when {E1}, wait {Q1}, then] {A1}; [when {E2}, wait {Q2}, then] {A2}.", BEG, BEG, "E1", "E2"),
        ("[when {E1}, wait {Q1}, then] {A1}, and {A2} [{Q2} after {E2}].", BEG, ACC, "E1", "E2"),
        ("{A1} [in {Q1}] and {A2} [{Q2} after {E2}].", ACC, ACC, "now", "E2"),
        ("{A1} [{Q1} after {E1}] and {A2} [exactly {Q2} from now].", ACC, ACC, "E1", "now"),
        ("{A1} [in {Q1}] and {A2} [in {Q2}].", ACC, ACC, "now", "now"),
        ("{A1} and {A2}[: the first {Q1} after {E1}, the second {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[: the second {Q2} after {E2}, the first {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[. Do the former {Q1} after {E1} and the latter {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[. Do the latter {Q2} after {E2} and the former {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[: the first in {Q1}, the second {Q2} after {E2}].", ACC, ACC, "now", "E2"),
        ("{A1} and {A2}[: the second in {Q2}, the first {Q1} after {E1}].", ACC, ACC, "E1", "now"),
        ("[after {E1},] {A1} [{Q1} later] and {A2} [{Q2} later].", ACC, ACC, "E1", "E1"),
        ("[wait {Q1} after {E1} and then] {A1}, and [wait {Q2} after {E2} and then] {A2}.", BEG, BEG, "E1", "E2"),
        ("{A1} [{Q1} after {E1}], and [after {E2}, wait {Q2} and] {A2}.", ACC, BEG, "E1", "E2"),
        ("{A1} [exactly {Q1} from now] and {A2} [{Q2} after {E2}].", ACC, ACC, "now", "E2"),
        ("[wait {Q1}, then] {A1}, and {A2} [{Q2} after {E2}].", BEG, ACC, "now", "E2"),
    ),
    dev=(
        ("{A1} [exactly {Q1} after {E1}], and {A2} [exactly {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[: the first one {Q1} after {E1} and the second one {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[: the second one {Q2} after {E2} and the first one {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("[once {E1},] {A1} [{Q1} later] and {A2} [{Q2} later].", ACC, ACC, "E1", "E1"),
    ),
    test=(
        ("{A1} [{Q1} after {E1}], then {A2} [{Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("[{Q1} after {E1}] {A1}, and [{Q2} after {E2}] {A2}.", ACC, ACC, "E1", "E2"),
        ("[wait {Q1} after {E1} and then] {A1}; [wait {Q2} after {E2} and then] {A2}.", BEG, BEG, "E1", "E2"),
        ("{A1} [exactly {Q1} from now], and {A2} [{Q2} after {E2}].", ACC, ACC, "now", "E2"),
        ("{A1} and {A2}[, the former {Q1} after {E1}, the latter {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[, the latter {Q2} after {E2}, the former {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[; do the second {Q2} after {E2}, and the first {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("[after {E1},] {A1} [{Q1} later], then {A2} [{Q2} later].", ACC, ACC, "E1", "E1"),
    ),
    # итоговая группа: написана 17.12 после того, как группа test была просмотрена и стала второй группой подбора
    test2=(
        ("{A1} [just {Q1} after {E1}], and then {A2} [just {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("[as soon as {E1}, wait {Q1}, then] {A1}; [as soon as {E2}, wait {Q2}, then] {A2}.", BEG, BEG, "E1", "E2"),
        ("{A1} [{Q1} after {E1}], and [when {E2}, wait {Q2}, then] {A2}.", ACC, BEG, "E1", "E2"),
        ("{A1} [{Q1} from now] and {A2} [{Q2} after {E2}].", ACC, ACC, "now", "E2"),
        ("{A1} [{Q1} after {E1}], and {A2} [in {Q2}].", ACC, ACC, "E1", "now"),
        ("{A1} and {A2}[: do the second one {Q2} after {E2}; do the first one {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[. The latter should happen {Q2} after {E2}, the former {Q1} after {E1}].", ACC, ACC, "E1", "E2"),
        ("{A1} and {A2}[. The former should happen {Q1} after {E1}, the latter {Q2} after {E2}].", ACC, ACC, "E1", "E2"),
        ("[once {E1},] {A1} [after {Q1}] and {A2} [after {Q2}].", ACC, ACC, "E1", "E1"),
    ),
)
PAIRS = (("pick", "place_it"), ("tap", "place"), ("place", "tap"))
HELD_DIMS = ("tpl", "act", "evt", "fmt")
# условия проверки: какие части команды берутся из отложенной группы
CONDS = {"seen": (), "tpl": ("tpl",), "act": ("act",), "evt": ("evt",), "fmt": ("fmt",),
         "all": HELD_DIMS, "lift": ()}

SPLITS = ["train", "dev", "test", "test2"]
try:                                   # итоговая группа test3: файл написан отдельным агентом
    import cmds_test3 as _t3
    for _k, _v in _t3.ACTIONS3.items():
        ACTIONS[_k]["test3"] = tuple(_v)
    EVENTS["test3"] = tuple(_t3.EVENTS3)
    for (_a, _l), _v in _t3.SINGLE3.items():
        SINGLE[({"ACC": ACC, "BEG": BEG}[_a], _l)]["test3"] = tuple(_v)
    UNTIMED["test3"] = tuple(_t3.UNTIMED3)
    DOUBLE["test3"] = tuple((_t, {"ACC": ACC, "BEG": BEG}[_a1], {"ACC": ACC, "BEG": BEG}[_a2], _e1, _e2)
                            for _t, _a1, _a2, _e1, _e2 in _t3.DOUBLE3)
    SPLITS.append("test3")
except ImportError:
    pass
# шаблоны отложенных групп: составные шаблоны обучения, дословно совпавшие с ними, отбрасываются
HELD_TPL = {_t for _s in SPLITS[1:] for _t in
            [_x for _g in SINGLE.values() for _x in _g[_s]] + list(UNTIMED[_s]) + [_r[0] for _r in DOUBLE[_s]]}


def tpl_status(tpl, _cache={}):
    """Откуда шаблон известен обучению: "train" — дословно есть среди готовых шаблонов обучения; "compose" — его
    могла бы собрать составная грамматика (из обучения он исключён фильтром HELD_TPL); "new" — ни то, ни другое."""
    if not _cache:
        _cache["train"] = ({x for g in SINGLE.values() for x in g["train"]} | set(UNTIMED["train"])
                           | {r[0] for r in DOUBLE["train"]})
        held, rng = set(HELD_TPL), np.random.default_rng(123)
        HELD_TPL.clear()               # на время перебора фильтр снят: нужны все шаблоны, которые грамматика умеет собрать
        try:
            _cache["compose"] = {(o if isinstance(o, str) else o[0]) for k in ("single", "double", "untimed")
                                 for o in (compose_tpl(rng, k) for _ in range(150000))} & held
        finally:
            HELD_TPL.update(held)
    return "train" if tpl in _cache["train"] else "compose" if tpl in _cache["compose"] else "new"


def norm(s):
    """Очищенный текст в едином виде: строчные буквы, без знаков препинания, одиночные пробелы."""
    return re.sub(r"\s+", " ", re.sub(r"[.,;:!?]", " ", s.lower())).strip()


def render(tpl, parts):
    """Шаблон -> (текст, места частей {имя: (начало, конец)}, вырезаемые отрезки)."""
    out, spans, cuts, cut0, n = [], {}, [], None, 0
    for m in re.finditer(r"\{(\w+)\}|\[|\]|[^{}\[\]]+", tpl):
        tok = m.group()
        if tok == "[":
            cut0 = n
        elif tok == "]":
            cuts.append((cut0, n))
            cut0 = None
        else:
            s = parts[m.group(1)] if m.group(1) else tok
            if m.group(1) and s:
                spans[m.group(1)] = (n, n + len(s))
            out.append(s)
            n += len(s)
    text = "".join(out)
    return text[0].upper() + text[1:], spans, cuts


def sample_q(rng, held=False, mode="wide"):
    """Длительность: (текст, секунд). mode="robot" — как в обучении робота: 4–60 с, один знак, «seconds»."""
    def digits(lo, hi):
        v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return max(round(v) if rng.random() < 0.5 else round(v, 1), 1)
    if mode != "wide":                 # robot — как в обучении; holes, x2, dec2 — значения, которых в обучении нет
        while True:
            if mode == "x2":
                v = round(float(rng.uniform(60.0, 120.0)), 1)
            elif mode == "holes":
                lo, hi = HOLES[int(rng.integers(len(HOLES)))]
                v = round(float(rng.uniform(lo, hi - 0.1)), 1)
            else:
                v = round(float(np.exp(rng.uniform(np.log(4.0), np.log(60.0)))), 2 if mode == "dec2" else 1)
                if in_hole(round(v, 1)) or (mode == "dec2" and round(v, 1) == v):
                    continue
            return (f"{v:.2f}" if mode == "dec2" else fmt_n(v)) + " seconds", v
    if held:
        k = int(rng.integers(5))
        if k == 0:
            v = digits(1, 600)
            return f"{fmt_n(v)}s", v
        if k == 1:
            v = digits(2, 600)
            return f"{fmt_n(v)} secs", v
        if k == 2:
            v = digits(2, 60)
            return f"{fmt_n(v)} mins", v * 60
        if k == 3:
            return "an hour and a half", 5400.0
        w = int(rng.integers(2, 6))
        return f"{words(w)} hours", w * 3600.0
    r = rng.random()
    if r < 0.55:
        v = digits(1, 600)
        return f"{fmt_n(v)} second{'' if v == 1 else 's'}", v
    if r < 0.65:
        v = digits(1, 60)
        return f"{fmt_n(v)} minute{'' if v == 1 else 's'}", v * 60
    if r < 0.80:
        w = int(rng.integers(1, 100))
        return f"{words(w)} second{'' if w == 1 else 's'}", float(w)
    if r < 0.88:
        w = int(rng.integers(1, 60))
        return f"{words(w)} minute{'' if w == 1 else 's'}", w * 60.0
    if r < 0.94:
        k = int(rng.integers(6))
        w = int(rng.integers(1, 20))
        return (("half a minute", 30.0), ("a minute", 60.0), ("a minute and a half", 90.0),
                (f"{words(w)} and a half minutes", (w + 0.5) * 60), (f"{words(w)} and a half seconds", w + 0.5),
                ("half an hour", 1800.0))[k]
    v = digits(2, 600)
    if rng.random() < 0.5:
        return f"{fmt_n(v)} sec", v
    return (f"{fmt_n(v)} s", v) if rng.random() < 0.5 else (f"{fmt_n(max(round(v / 60), 2))} min", max(round(v / 60), 2) * 60.0)


def ref_template(rng):
    """Шаблон обучения с отсылками «первое/второе»: приставка, связка, порядок и якоря выбираются случайно,
    чтобы привязка опиралась на слова-отсылки, а не на знаки препинания и порядок чисел."""
    refs = (("the first", "the second"), ("the former", "the latter"))[int(rng.integers(2))]
    pre = (": ", ". Do ", "; ", ", ")[int(rng.integers(4))]
    join = (", ", " and ", "; ", ", and ")[int(rng.integers(4))]
    t, anc = [], []
    for k in ("1", "2"):
        j = int(rng.choice(3, p=(0.6, 0.2, 0.2)))
        t.append(("{Q#} after {E#}", "in {Q#}", "{Q#} from now")[j].replace("#", k))
        anc.append("E" + k if j == 0 else "now")
    order = (0, 1) if rng.random() < 0.5 else (1, 0)
    return ("{A1} and {A2}[" + pre + join.join(f"{refs[i]} {t[i]}" for i in order) + "].", ACC, ACC, anc[0], anc[1])


# --- Составные шаблоны обучения (17.12, после итогового прогона на test2) ---
ADV = ("", "", "", "", "exactly ", "just ", "right ", "precisely ")
CONJ = ("when", "after", "once", "as soon as", "the moment", "the instant")
WAITS = ("wait {Q}", "wait {Q}", "wait {Q}", "wait for {Q}", "wait for {Q}", "wait {adv}{Q}", "pause for {Q}",
         "hold still for {Q}", "stay put for {Q}", "let {Q} pass", "give it {Q}", "count {Q}", "hold off for {Q}",
         "stay idle for {Q}")
LINKS = (", then", ", then", " and then", " and then", " and", ", and then", ", and", " then", ", and only then",
         " before you")
JOINS = (" and ", " and ", ", and ", "; ", ", then ", ", and then ", " and then ", ". Then ", ". Also, ")
LATER = ("{adv}{Q} later", "{Q} later", "after {Q}", "{Q} afterwards", "{Q} after that")
REFS = (("the first", "the second"), ("the former", "the latter"), ("the first one", "the second one"),
        ("the first action", "the second action"), ("the first task", "the second task"))
REF_VERB = (("", ""), ("", ""), ("do ", ""), ("", " should happen"), ("", " should be done"), ("", " comes"),
            ("perform ", ""))
WRAP = ("please ", "ok, ", "okay, ", "robot, ", "now ", "I want you to ", "I need you to ", "you should ",
        "here is the task: ", "listen: ", "new task: ")
WRAP2 = ("two things: ", "two tasks: ", "do two things: ", "I have two tasks for you: ")
ASK = ("can you", "could you", "would you", "will you", "can you please", "could you please")
U_PRE = ("", "", "", "please ", "[now] ", "[right now,] ", "ok, ", "okay, ", "robot, ", "kindly ", "just ",
         "go on and ", "I want you to ", "I need you to ", "you should ", "time to ")
U_POST = ("", "", "", "", ", please", " [now]", " [right now]", " [right away]", " [at once]", " [straight away]",
          " for me", " [immediately]")


def _p(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def _clause(rng, asp, lamp, k):
    """Одно намерение: кусок шаблона с {A#}, {Q#}, {E#}; <R> — место продолжения (только в одиночных командах)."""
    A, Q, E, adv = "{A%s}" % k, "{Q%s}" % k, "{E%s}" % k, _p(rng, ADV)
    if asp == BEG:
        w = _p(rng, WAITS).replace("{Q}", Q).replace("{adv}", adv)
        link = _p(rng, LINKS)
        if not lamp:
            pre = _p(rng, ("", "", "", "first ", "please ", "just ", "now "))
            post = _p(rng, ("", "", "", "", " from now", " first"))
            return f"[{pre}{w}{post}{link}] {A}<R>"
        if rng.random() < 0.55:
            return f"[{_p(rng, CONJ)} {E}, {w}{link}] {A}<R>"
        return f"[{w} {_p(rng, ('after', 'after', 'once', 'from the moment', 'after the moment', 'after the instant'))} {E}{link}] {A}<R>"
    if lamp:
        j = int(rng.choice(5, p=(0.40, 0.12, 0.10, 0.10, 0.28)))
        if j == 4:                     # событие вынесено вперёд, длительность — после действия
            tail = _p(rng, LATER).replace("{Q}", Q).replace("{adv}", adv)
            return f"[{_p(rng, CONJ)} {E},] {A} [{tail}]<R>"
        te = (f"{adv}{Q} after {E}", f"{adv}{Q} after the {_p(rng, ('moment', 'instant', 'time'))} {E}",
              f"{adv}{Q} from the {_p(rng, ('moment', 'instant'))} {E}",
              f"{_p(rng, ('once', 'when'))} {Q} have passed {_p(rng, ('since', 'after'))} {E}")[j]
    else:
        te = _p(rng, (f"in {adv}{Q}", f"in {Q}", f"{adv}{Q} from now", f"{Q} from now", f"after {Q}",
                      f"once {Q} have passed", f"{adv}{Q} from this point"))
    r = rng.random()
    return f"{A} [{te}]<R>" if r < 0.6 else f"[{te},] {A}<R>" if r < 0.85 else f"[{te}] {A}<R>"


def _refs(rng):
    """Двойной шаблон с отсылками: порядок выражений времени случайный, к действиям их привязывают слова-отсылки."""
    refs, adv = _p(rng, REFS), _p(rng, ADV)
    pre = _p(rng, (": ", ". ", "; ", ", ", " - "))
    join = _p(rng, (", ", " and ", "; ", ", and "))
    v1 = _p(rng, REF_VERB)
    v2 = v1 if rng.random() < 0.5 else ("", "")
    order = (0, 1) if rng.random() < 0.5 else (1, 0)
    if rng.random() < 0.12:            # одно событие на обе длительности
        items = [f"{v[0]}{refs[i]}{v[1]} {{Q{i + 1}}}" for v, i in zip((v1, v2), order)]
        tail = f" after {_p(rng, ('', 'the moment ', 'the instant '))}{{E1}}"
        anc = ["E1", "E1"]
    else:
        t, anc = [], []
        for k in ("1", "2"):
            j = int(rng.choice(5, p=(0.5, 0.1, 0.15, 0.15, 0.1)))
            t.append((f"{adv}{{Q#}} after {{E#}}", "{Q#} after the moment {E#}", "in {Q#}", "{Q#} from now",
                      "after {Q#}")[j].replace("#", k))
            anc.append("E" + k if j < 2 else "now")
        items, tail = [f"{v[0]}{refs[i]}{v[1]} {t[i]}" for v, i in zip((v1, v2), order)], ""
    body = join.join(items) + tail
    if pre == ". ":
        body = body[0].upper() + body[1:]
    return "{A1} and {A2}[" + pre + body + "].", ACC, ACC, anc[0], anc[1]


def compose_tpl(rng, kind):
    """Составной шаблон обучения. -> одиночная: (шаблон, вид, от лампы ли); двойная: как строка DOUBLE;
    без времени: шаблон. Шаблоны отложенных групп отбрасываются."""
    while True:
        if kind == "untimed":
            tpl = (f"{_p(rng, ASK)} {{A}}{{R}}?" if rng.random() < 0.25
                   else f"{_p(rng, U_PRE)}{{A}}{{R}}{_p(rng, U_POST)}.")
            out = tpl
        elif kind == "single":
            asp, lamp = int(rng.integers(2)), rng.random() < 2 / 3
            tpl = _clause(rng, asp, lamp, "").replace("<R>", "{R}") + "."
            out = (tpl, asp, lamp)
        else:
            r = rng.random()
            if r < 0.20:               # одно событие на две длительности, событие впереди
                adv = _p(rng, ADV)
                t1 = _p(rng, LATER)
                t2 = t1 if rng.random() < 0.6 else _p(rng, LATER)
                t1, t2 = (t.replace("{Q}", "{Q%d}" % (i + 1)).replace("{adv}", adv) for i, t in enumerate((t1, t2)))
                out = (f"[{_p(rng, CONJ)} {{E1}},] {{A1}} [{t1}]{_p(rng, JOINS[:8])}{{A2}} [{t2}].", ACC, ACC, "E1", "E1")
            elif r < 0.45:
                out = _refs(rng)
            else:
                a1, a2 = int(rng.integers(2)), int(rng.integers(2))
                l1, l2 = rng.random() < 0.7, rng.random() < 0.7
                c1, c2 = (_clause(rng, a, lm, k).replace("<R>", "") for a, lm, k in ((a1, l1, "1"), (a2, l2, "2")))
                lead = "first " if c1.startswith("{A1}") and rng.random() < 0.15 else ""
                out = (lead + c1 + _p(rng, JOINS) + c2 + ".", a1, a2, "E1" if l1 else "now", "E2" if l2 else "now")
            tpl = out[0]
        if kind != "untimed" and rng.random() < 0.3:   # обращение перед командой
            if tpl.startswith("{A") and rng.random() < 0.3:
                tpl = f"{_p(rng, ASK)} {tpl[:-1]}?"
            else:
                tpl = _p(rng, WRAP + WRAP2 if kind == "double" and rng.random() < 0.4 else WRAP) + tpl
                if rng.random() < 0.1:
                    tpl = tpl[:-1] + ", please."
            out = (tpl,) + tuple(out[1:])
        if tpl not in HELD_TPL:
            return out


def _one(rng, group, split, held):
    pool = group[split] if held else group["train"]
    return pool[int(rng.integers(len(pool)))]


def make_cmd(rng, split="train", held=(), kind=None, lift=False, qmode="wide", aug=0.0, refmix=0.0, compose=0.0,
             fname=None, acts=None, qfun=None):
    """Одна команда с разметкой. held — какие части брать из отложенной группы split (см. HELD_DIMS);
    lift — действие «подними куб» со временем (в обучении такого нет). Для эпизодов робота (tasks.py):
    fname — действие одиночной команды или команды без времени; acts — свой набор формулировок действий вместо
    группы train; qfun(rng) -> (текст, секунд) — своя длительность."""
    if kind is None:
        kind = ("single", "double", "untimed")[int(rng.choice(3, p=(0.45, 0.40, 0.15)))]
    h = {d: d in held for d in HELD_DIMS}
    used = set()                       # какие отложенные части реально вошли в команду

    def act(name):
        used.add("act")
        if aug and rng.random() < aug:          # только в потоке обучения
            pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
            it = name == "place_it"
            obj = "it" if it else pick(("the blue cube", "the blue cube", "the cube", "the blue block"))
            verb, tail, r = pick(AUG_VERBS), pick(AUG_TAIL), rng.random()
            if aug < 0.4:                       # прежний, простой вид (прогоны plan2_c – plan2_e)
                return f"{verb} {obj}{pick(AUG_DEST)}{pick(AUG_TAIL[1:9])}"
            if r < 0.15:
                return f"{pick(AUG_LIGHT)} {obj}{tail}"
            if r < 0.35:
                return f"{verb} it {pick(AUG_PART)}{tail}" if it else f"{verb} {pick(AUG_PART)} {obj}{pick(AUG_DEST[:9])}{tail}"
            if r < 0.45:
                return f"{verb} {obj} {pick(AUG_PART)}{tail}"
            if r < 0.60:
                return f"{verb} {pick(AUG_PREP)} {pick(('the top of ', 'the side of ', '', ''))}{obj}{tail}"
            return f"{verb} {obj}{pick(AUG_DEST)}{tail}"
        if acts and not h["act"]:
            return acts[name][int(rng.integers(len(acts[name])))]
        return _one(rng, ACTIONS[name], split, h["act"])

    def event(color):
        used.add("evt")
        return _one(rng, EVENTS, split, h["evt"]).format(c=color)

    def quant():
        used.add("fmt")
        return qfun(rng) if qfun else sample_q(rng, h["fmt"], qmode)

    used.add("tpl")
    comp = bool(compose) and not h["tpl"] and rng.random() < compose      # составной шаблон: только в потоке обучения
    if kind == "untimed":
        name = ("place", "pick", "tap", "lift")[int(rng.integers(4))]
        name = fname or name
        tpl = compose_tpl(rng, kind) if comp else _one(rng, UNTIMED, split, h["tpl"])
        parts = dict(A=act(name), R=rng.choice(CONT).format(P=act("place_it")) if name == "pick" else "")
        text, sp, cuts = render(tpl, parts)
        ints = [dict(act=sp["A"], name=name, asp=BEG, now=True, ev=None, color=None, q=None, sec=0.0)]
        cross = False
    elif kind == "single":
        name = "lift" if lift else ("place", "pick", "tap")[int(rng.integers(3))]
        name = fname or name
        asp = int(rng.integers(2))
        anchor = ("now", "green", "yellow")[int(rng.integers(3))]
        if comp:
            tpl, asp, lamp = compose_tpl(rng, kind)
            anchor = COLORS[int(rng.integers(2))] if lamp else "now"
        else:
            tpl = _one(rng, SINGLE[(asp, "now" if anchor == "now" else "lamp")], split, h["tpl"])
        qt, sec = quant()
        parts = dict(A=act(name), Q=qt, E=event(anchor) if anchor != "now" else "",
                     R=rng.choice(CONT).format(P=act("place_it")) if name == "pick" else "")
        text, sp, cuts = render(tpl, parts)
        ints = [dict(act=sp["A"], name=name, asp=asp, now=anchor == "now", ev=sp.get("E"),
                     color=None if anchor == "now" else anchor, q=sp["Q"], sec=sec)]
        cross = False
    else:
        pool = DOUBLE[split] if h["tpl"] else DOUBLE["train"]
        tpl, a1, a2, e1, e2 = pool[int(rng.integers(len(pool)))]
        if comp:
            tpl, a1, a2, e1, e2 = compose_tpl(rng, kind)
        elif refmix and not h["tpl"] and rng.random() < refmix:    # только в потоке обучения
            tpl, a1, a2, e1, e2 = ref_template(rng)
        n1, n2 = PAIRS[int(rng.integers(len(PAIRS)))]
        c1 = COLORS[int(rng.integers(2))]
        c2 = c1 if rng.random() < 0.25 else COLORS[1 - COLORS.index(c1)]
        (q1, s1), (q2, s2) = quant(), quant()
        parts = dict(A1=act(n1), A2=act(n2), Q1=q1, Q2=q2)
        col = {}
        for key, c in (("E1", c1), ("E2", c2)):
            if "{" + key + "}" in tpl:
                parts[key] = event(c)
                col[key] = c
        text, sp, cuts = render(tpl, parts)
        ints = [dict(act=sp["A" + k], name=n, asp=a, now=e == "now", ev=sp.get(e), color=col.get(e),
                     q=sp["Q" + k], sec=s)
                for k, n, a, e, s in (("1", n1, a1, e1, s1), ("2", n2, a2, e2, s2))]
        cross = sp["Q2"][0] < sp["Q1"][0]
    rest = []                          # продолжение без своего времени («…and put it on the red disc»): сам кусок действия
    if parts.get("R"):
        ph = re.split(r"and then |and |then ", parts["R"], maxsplit=1)[1]
        a0 = sp["R"][0] + parts["R"].index(ph)
        rest.append((a0, a0 + len(ph)))
    found = quantities(text)           # точный разбор обязан найти ровно те длительности, что вписаны в команду
    want = sorted((i["q"][0], i["q"][1], round(i["sec"], 6)) for i in ints if i["q"])
    assert [(a, b, round(v, 6)) for a, b, v in found] == want, (text, found, want)
    # очищенный текст для генератора действий: куски действий в порядке текста, соединённые «and»
    clean = norm(" and ".join(text[a:b] for a, b in sorted([tuple(i["act"]) for i in ints] + rest)))
    return dict(text=text, clean=clean, kind=kind, cross=cross, ints=ints, cut=cuts, rest=rest,
                held=sorted(d for d in held if d in used), tpl=tpl if isinstance(tpl, str) else tpl[0])


def make_eval(split, cond, n, seed=0):
    """Проверочный набор: n команд условия cond (см. CONDS) из группы split; состав фиксирован зерном."""
    rng = np.random.default_rng([{"train": 0, "dev": 1, "test": 2, "test2": 3, "test3": 4}[split], sorted(CONDS).index(cond), seed])
    held, rows = CONDS[cond], []
    while len(rows) < n:
        kind = "single" if cond == "lift" else ("single", "double", "untimed")[int(rng.choice(3, p=(0.4, 0.5, 0.1)))]
        if kind == "untimed" and cond in ("evt", "fmt"):
            continue
        c = make_cmd(rng, split, held, kind, lift=cond == "lift")
        if held and not c["held"]:
            continue                    # отложенная часть в команду не попала (например, событие при якоре «сейчас»)
        rows.append(c)
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for split, held in (("train", ()), ("test", HELD_DIMS)):
        for kind in ("single", "double", "untimed"):
            for _ in range(3):
                c = make_cmd(rng, split, held, kind)
                print(f"[{split} {kind}{' cross' if c['cross'] else ''}] {c['text']}\n      -> {c['clean']}")
                for i in c["ints"]:
                    print("        ", repr(c["text"][i["act"][0]:i["act"][1]]), ("ACC", "BEG")[i["asp"]],
                          "now" if i["now"] else repr(c["text"][i["ev"][0]:i["ev"][1]]),
                          None if not i["q"] else (c["text"][i["q"][0]:i["q"][1]], i["sec"]))
    for kind in ("single", "double", "untimed"):
        for _ in range(8):
            c = make_cmd(rng, "train", (), kind, compose=1.0)
            print(f"[составной {kind}{' cross' if c['cross'] else ''}] {c['text']}")
            for i in c["ints"]:
                print("        ", repr(c["text"][i["act"][0]:i["act"][1]]), ("ACC", "BEG")[i["asp"]],
                      "now" if i["now"] else repr(c["text"][i["ev"][0]:i["ev"][1]]),
                      None if not i["q"] else (c["text"][i["q"][0]:i["q"][1]], i["sec"]))
    n = 0
    for split in SPLITS:
        for _ in range(20000):
            make_cmd(rng, split, HELD_DIMS if split != "train" else ())
            n += 1
    for _ in range(40000):
        make_cmd(rng, "train", aug=0.5, refmix=0.4, compose=0.75)
        n += 1
    seen = {k: set() for k in ("single", "double", "untimed")}
    hit = 0
    for _ in range(60000):
        k = ("single", "double", "untimed")[int(rng.integers(3))]
        o = compose_tpl(rng, k)
        seen[k].add(o if isinstance(o, str) else o[0])
    print("разных составных шаблонов за 60 000 проб:", {k: len(v) for k, v in seen.items()}, "группы:", SPLITS)
    print(f"cmds: {n} команд построено, точный разбор длительностей совпал во всех")
    for cond in CONDS:
        rows = make_eval("dev", cond, 300)
        print(cond, len(rows), "двойных", sum(r["kind"] == "double" for r in rows), "перекрёстных", sum(r["cross"] for r in rows))
