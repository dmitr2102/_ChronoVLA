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

Этап 2, шаг 2а (удержание и повтор). У действия может быть до четырёх выражений времени: начало (как выше),
конец удержания — {D} («…and hold it [for {D}]», третий вид намерения END, якорь — своё действие), период {P}
(«[every {P}, …]») и предел повтора — счётчик {N} («five times») или общая длительность {M}. Слова «и держи» —
продолжение {H}: оно остаётся в очищенном тексте, вырезается только длительность. Виды команд hold и repeat;
формулировки и хвосты — в HOLD_* и REPEAT_*; итоговая группа test4 — файл cmds_test4.py (пишет отдельный агент).

    make_cmd(rng, split, held, kind, lift) -> dict(text, clean, kind, cross, ints=[…], cut=[…])
"""
import re

import numpy as np

from common import HOLES, fmt_n, in_hole
from quant import counts, quantities, words

ACC, BEG = 0, 1
END = 2                                # этап 2: «закончить к моменту» — состояние, созданное действием, кончается в t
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
# с этапа 2 (aug3): обороты со словами «hold» и «keep» внутри обычного действия — чтобы они не принимались за удержание
AUG_LIGHT3 = AUG_LIGHT + ("get hold of", "grab hold of", "catch hold of", "lay hold of", "get a hold on", "keep track of",
                          "keep clear of", "take control of")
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
# --- Этап 2, шаг 2а: удержание и повтор ---
# Продолжение «…и держи» после действия (остаётся в очищенном тексте) и одно действие-удержание.
HOLD_CONT = {
    "lift": dict(train=("hold it", "keep it up", "hold it there", "keep it in the air"), dev=("hold it up",)),
    "tap": dict(train=("keep it pressed", "hold it down", "keep pressing", "hold it pressed"), dev=("keep it held down",)),
}
HOLD_ACT = {
    "lift": dict(train=("hold the blue cube in the air", "keep the blue cube lifted", "hold the blue cube up",
                        "keep the blue cube above the table"), dev=("keep the blue cube up in the air",)),
    "tap": dict(train=("press and hold the blue cube", "hold the blue cube down", "keep the blue cube pressed",
                       "keep pressing the blue cube"), dev=("hold down the blue cube",)),
}
HOLD_CONN = dict(train=(" and ", " and ", ", then ", " and then ", ", and "), dev=(", and then ",))
HOLD_FOR = dict(train=("for {D}", "for {D}", "for exactly {D}", "for a full {D}", "for {D} straight", "for just {D}"),
                dev=("for precisely {D}", "for a period of {D}"))
# время начала стоит после удержания: (шаблон, вид начала, от лампы ли); {T} — хвост удержания
HOLD_CROSS = dict(train=(("{A}{T}[, starting {Q} after {E}].", BEG, True), ("{A}{T}[, starting in {Q}].", BEG, False),
                         ("{A}{T}[, beginning {Q} from now].", BEG, False),
                         ("{A}{T}[, starting {Q} after the moment {E}].", BEG, True)),
                  dev=(("{A}{T}[, starting exactly {Q} after {E}].", BEG, True), ("{A}{T}[, beginning in {Q}].", BEG, False)))
# хвост повтора после действия: (хвост, вид предела); {N} — счётчик («five times»), {M} — общая длительность
REPEAT_TAIL = dict(
    train=((" [every {P}, {N}]", "count"), (" [{N}, once every {P}]", "count"), (" [{N}, every {P}]", "count"),
           (" [every {P}, {N} in total]", "count"), (" [once every {P}, {N}]", "count"),
           (" [every {P} for {M}]", "total"), (" [once every {P} for {M}]", "total"), (" [every {P}, for {M} in total]", "total"),
           (" [every {P} for the next {M}]", "total"), (" [every {P} until {M} have passed]", "total")),
    dev=((" [{N} at intervals of {P}]", "count"), (" [at intervals of {P} for {M}]", "total")))
# повтор, период впереди действия (только без времени начала)
REPEAT_PRE = dict(train=(("[every {P},] {A}[, {N}].", "count"), ("[{N}, every {P},] {A}.", "count"),
                         ("[every {P} for {M},] {A}.", "total"), ("[for {M}, every {P},] {A}.", "total")),
                  dev=(("[once every {P},] {A}[, {N}].", "count"), ("[for {M}, once every {P},] {A}.", "total")))
OWN = dict(lift="lifted", tap="touch")          # встроенное событие, от которого отсчитывается конец удержания и период

# --- Составные хвосты и разнообразие формулировок удержания и повтора (18.12, после прогона на группе test4) ---
# Только в потоке обучения планировщика (compose, aug в make_cmd). Части, дословно совпавшие с частями отложенных
# групп (dev, test4, test5), в обучение не попадают (_HELD3).
AUG3_OBJ = ("the blue cube", "the blue cube", "the cube", "the blue block")
AUG3_VERB = dict(
    lift=("lift", "raise", "hoist", "elevate", "heave", "pick up", "pull up", "bring up", "take up", "haul up", "draw up",
          "move up", "carry up", "boost"),
    tap=("press", "push", "press down on", "push down on", "tap", "touch", "poke", "pat", "bump", "squeeze", "press on",
         "push on", "lean on", "bear down on", "touch the top of", "press the top of", "push the top of", "poke the top of",
         "pat the top of"))
AUG3_TAIL = dict(
    lift=("", "", "", " up", " high", " into the air", " off the table", " off the disc", " above the table", " a little",
          " straight up", " from the disc", " with the gripper", " carefully"),
    tap=("", "", "", " from above", " with the gripper", " with the closed gripper", " gently", " firmly", " downwards",
         " with the fingertips", " lightly", " with the gripper closed"))
AUG3_STATE = dict(
    lift=("up", "raised", "lifted", "in the air", "aloft", "above the table", "off the table", "elevated", "high", "in mid-air",
          "off the disc", "suspended", "up there", "off the surface", "airborne"),
    tap=("pressed", "down", "pressed down", "pushed down", "pinned", "pinned down", "held down", "under pressure",
         "squeezed down", "pressed in", "depressed", "pushed in"))
AUG3_KEEP = ("hold", "keep", "hold", "keep", "maintain", "leave")
AUG3_ING = dict(lift=("holding up", "lifting", "raising", "holding", "supporting", "carrying"),
                tap=("pressing", "pushing down on", "pressing on", "pushing on", "pressing down on", "squeezing", "holding down",
                     "leaning on", "pushing"))
AUG3_PAIR = dict(lift=("lift and hold", "raise and hold", "pick up and hold", "lift and keep hold of"),
                 tap=("press and hold", "push and hold", "press and keep holding", "touch and hold", "push down and hold"))
AUG3_CONT = dict(lift=("hold it", "hold it there", "keep it there", "keep holding it", "don't put it down", "keep hold of it"),
                 tap=("keep pressing", "keep pushing", "keep the pressure on", "don't let go", "stay on it", "keep it there"))
C3_CONN = (" and ", " and ", " and ", ", then ", " and then ", ", and ", ", and then ", " and afterwards ", ", after that ",
           " and after that ", ", and afterwards ", " and just ", ", and after that ", "; then ", " and next ", " and continue to ",
           ", and continue to ", " and go on to ")
C3_FOR_PRE = ("", "", "", "", "exactly ", "precisely ", "just ", "a full ", "a whole ", "a solid ", "a total of ", "a period of ",
              "a duration of ", "a stretch of ", "a span of ", "an interval of ", "the next ", "the following ")
C3_FOR_POST = ("", "", "", "", "", "", " straight", " in total", " in a row", " exactly", " without a break", " altogether")
C3_FOR = ("for {pre}{D}{post}", "for {pre}{D}{post}", "for {pre}{D}{post}", "over {pre}{D}", "{D} long", "during {pre}{D}",
          "throughout {pre}{D}", "and count {D}", "until {D} have passed", "until {D} are up")
# время начала после удержания: (кусок, от лампы ли); вид начала — BEG
C3_CROSS = (("starting {Q} after {E}", True), ("beginning {Q} after {E}", True), ("but only start {Q} after {E}", True),
            ("and get going {Q} after {E}", True), ("but start only {Q} after {E}", True), ("commencing {Q} after {E}", True),
            ("starting {Q} from the moment {E}", True), ("but wait {Q} after {E} before starting", True),
            ("once {Q} have passed after {E}", True), ("and begin this {Q} after {E}", True),
            ("starting in {Q}", False), ("beginning {Q} from now", False), ("but don't start for another {Q}", False),
            ("but don't begin for {Q}", False), ("but first wait {Q}", False), ("but first let {Q} go by", False),
            ("starting {Q} from now", False), ("after waiting {Q}", False), ("but only after {Q}", False),
            ("and begin this in {Q}", False), ("but hold off for {Q} first", False))
C3_PERIOD = ("every {P}", "every {P}", "every {P}", "once every {P}", "once every {P}", "at intervals of {P}", "at {P} intervals",
             "{P} apart", "spaced {P} apart", "each {P}", "one press every {P}", "repeating every {P}", "with a period of {P}",
             "on a {P} cycle", "with {P} from one press to the next", "once per {P}", "with a repeat every {P}",
             "separated by {P}", "at a rate of one press every {P}")
C3_COUNT = ("{N}", "{N}", "{N}", "{N} in total", "{N} altogether", "{N} in a row", "a total of {N}", "for a total of {N}",
            "{N} overall", "{N} in all", "do it {N}", "exactly {N}")
C3_TOTAL = ("for {M}", "for {M}", "for {M}", "for the next {M}", "over the next {M}", "over {M}", "for {M} in total",
            "until {M} have passed", "and keep that up for {M}", "and continue for {M}", "and keep going for {M}",
            "for a total of {M}", "during the next {M}", "and go on like that for {M}", "throughout the next {M}",
            "and repeat this for {M}", "for a period of {M}", "and stop after {M}")
C3_JOIN = (", ", ", ", " ", ", and ", " and ", "; ")
C3_AGAIN = ("", "", "", "", "again and again ", "repeatedly ", "over and over ")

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
try:                                   # итоговая группа test4 (этап 2): файл написан отдельным агентом
    import cmds_test4 as _t4
    for _k, _v in _t4.ACTIONS4.items():
        ACTIONS[_k]["test4"] = tuple(_v)
    EVENTS["test4"] = tuple(_t4.EVENTS4)
    for (_a, _l), _v in _t4.SINGLE4.items():
        SINGLE[({"ACC": ACC, "BEG": BEG}[_a], _l)]["test4"] = tuple(_v)
    UNTIMED["test4"] = tuple(_t4.UNTIMED4)
    for _k in ("lift", "tap"):
        HOLD_CONT[_k]["test4"] = tuple(_t4.HOLD_CONT4[_k])
        HOLD_ACT[_k]["test4"] = tuple(_t4.HOLD_ACT4[_k])
    HOLD_CONN["test4"] = tuple(_t4.HOLD_CONN4)
    HOLD_FOR["test4"] = tuple(_t4.HOLD_FOR4)
    HOLD_CROSS["test4"] = tuple((_t, {"ACC": ACC, "BEG": BEG}[_a], bool(_l)) for _t, _a, _l in _t4.HOLD_CROSS4)
    REPEAT_TAIL["test4"] = tuple(tuple(_x) for _x in _t4.REPEAT_TAIL4)
    REPEAT_PRE["test4"] = tuple(tuple(_x) for _x in _t4.REPEAT_PRE4)
    SPLITS.append("test4")
except ImportError:
    pass
try:                                   # вторая итоговая группа этапа 2 (test5): её пишет другой агент после того, как test4
    import cmds_test5 as _t5           # просмотрена и стала группой подбора
    for _k, _v in _t5.ACTIONS5.items():
        ACTIONS[_k]["test5"] = tuple(_v)
    EVENTS["test5"] = tuple(_t5.EVENTS5)
    for (_a, _l), _v in _t5.SINGLE5.items():
        SINGLE[({"ACC": ACC, "BEG": BEG}[_a], _l)]["test5"] = tuple(_v)
    UNTIMED["test5"] = tuple(_t5.UNTIMED5)
    for _k in ("lift", "tap"):
        HOLD_CONT[_k]["test5"] = tuple(_t5.HOLD_CONT5[_k])
        HOLD_ACT[_k]["test5"] = tuple(_t5.HOLD_ACT5[_k])
    HOLD_CONN["test5"] = tuple(_t5.HOLD_CONN5)
    HOLD_FOR["test5"] = tuple(_t5.HOLD_FOR5)
    HOLD_CROSS["test5"] = tuple((_t, {"ACC": ACC, "BEG": BEG}[_a], bool(_l)) for _t, _a, _l in _t5.HOLD_CROSS5)
    REPEAT_TAIL["test5"] = tuple(tuple(_x) for _x in _t5.REPEAT_TAIL5)
    REPEAT_PRE["test5"] = tuple(tuple(_x) for _x in _t5.REPEAT_PRE5)
    SPLITS.append("test5")
except ImportError:
    pass
SPLITS3 = [_s for _s in ("train", "dev", "test4", "test5") if _s == "train" or _s in HOLD_FOR]   # группы с удержанием и повтором
# шаблоны отложенных групп: составные шаблоны обучения, дословно совпавшие с ними, отбрасываются
HELD_TPL = {_t for _s in SPLITS[1:] for _t in
            [_x for _g in SINGLE.values() for _x in _g[_s]] + list(UNTIMED[_s]) + [_r[0] for _r in DOUBLE.get(_s, ())]}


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


UNTIL_IDLE = ("wait", "do nothing", "sit tight", "stay put", "hold still", "stay idle", "hang on", "stand by", "hold on")
UNTIL_MORE = (" and for {Q} after that", ", then wait {Q}", "; wait {Q} more", " and then for another {Q}",
              ", stay still for {Q} longer", " plus {Q}", ", then let {Q} pass", " and {Q} beyond that", ", then count {Q}",
              " and wait another {Q}")


def _clause(rng, asp, lamp, k, extra=False):
    """Одно намерение: кусок шаблона с {A#}, {Q#}, {E#}; <R> — место продолжения (только в одиночных командах).
    extra — ещё построение «ждать до события и после него ещё Q» (поток обучения этапа 2)."""
    A, Q, E, adv = "{A%s}" % k, "{Q%s}" % k, "{E%s}" % k, _p(rng, ADV)
    if extra and asp == BEG and lamp and rng.random() < 0.15:
        more = _p(rng, UNTIL_MORE).replace("{Q}", Q)
        return f"[{_p(rng, UNTIL_IDLE)} until {E}{more}{_p(rng, LINKS)}] {A}<R>"
    if extra and asp == BEG and lamp and rng.random() < 0.08:
        return f"[{_p(rng, CONJ)} {E}, wait another {Q}{_p(rng, LINKS)}] {A}<R>"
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


def compose_tpl(rng, kind, extra=False):
    """Составной шаблон обучения. -> одиночная: (шаблон, вид, от лампы ли); двойная: как строка DOUBLE;
    без времени: шаблон. Шаблоны отложенных групп отбрасываются. extra — см. _clause."""
    while True:
        if kind == "untimed":
            tpl = (f"{_p(rng, ASK)} {{A}}{{R}}?" if rng.random() < 0.25
                   else f"{_p(rng, U_PRE)}{{A}}{{R}}{_p(rng, U_POST)}.")
            out = tpl
        elif kind == "single":
            asp, lamp = int(rng.integers(2)), rng.random() < 2 / 3
            tpl = _clause(rng, asp, lamp, "", extra).replace("<R>", "{R}") + "."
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
                c1, c2 = (_clause(rng, a, lm, k, extra).replace("<R>", "") for a, lm, k in ((a1, l1, "1"), (a2, l2, "2")))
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


def count_text(rng, k):
    """Счётчик повторов словами или цифрами: «five times», «5 times», «twice»."""
    if k == 2 and rng.random() < 0.4:
        return "twice"
    return f"{words(k) if k < 100 and rng.random() < 0.5 else k} times"


def make_cmd(rng, split="train", held=(), kind=None, lift=False, qmode="wide", aug=0.0, refmix=0.0, compose=0.0,
             fname=None, acts=None, qfun=None, rfun=None, start=None, nodur=False, aug3=False):
    """Одна команда с разметкой. held — какие части брать из отложенной группы split (см. HELD_DIMS);
    lift — действие «подними куб» со временем (в обучении такого нет). Для эпизодов робота (tasks.py):
    fname — действие одиночной команды или команды без времени; acts — свой набор формулировок действий вместо
    группы train; qfun(rng) -> (текст, секунд) — своя длительность.
    Виды hold и repeat (этап 2): rfun(rng, роль) -> (текст, значение) для ролей hold (длительность удержания),
    period, count (число повторов); start — начало: None (случайно), "untimed", "now", "lamp", "cross";
    nodur — удержание без длительности («держи», конца нет); aug3 — в потоке обучения планировщика: случайные
    формулировки удержания (доля aug) и составные хвосты удержания и повтора (доля compose)."""
    if kind is None:
        kind = ("single", "double", "untimed")[int(rng.choice(3, p=(0.45, 0.40, 0.15)))]
    h = {d: d in held for d in HELD_DIMS}
    used = set()                       # какие отложенные части реально вошли в команду

    def act(name, noaug=False):
        used.add("act")
        if aug and not noaug and rng.random() < aug:          # только в потоке обучения
            pick = lambda xs: xs[int(rng.integers(len(xs)))]  # noqa: E731
            it = name == "place_it"
            obj = "it" if it else pick(("the blue cube", "the blue cube", "the cube", "the blue block"))
            verb, tail, r = pick(AUG_VERBS), pick(AUG_TAIL), rng.random()
            if aug < 0.4:                       # прежний, простой вид (прогоны plan2_c – plan2_e)
                return f"{verb} {obj}{pick(AUG_DEST)}{pick(AUG_TAIL[1:9])}"
            if r < 0.15:
                return f"{pick(AUG_LIGHT3 if aug3 else AUG_LIGHT)} {obj}{tail}"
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
    if kind in ("hold", "repeat"):
        return _make_cmd3(rng, split, h, used, held, kind, comp, act, event, quant, fname, rfun, start, nodur, qmode,
                          aug if aug3 else 0.0, compose if aug3 else 0.0)
    if kind == "untimed":
        name = ("place", "pick", "tap", "lift")[int(rng.integers(4))]
        name = fname or name
        tpl = compose_tpl(rng, kind, aug3) if comp else _one(rng, UNTIMED, split, h["tpl"])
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
            tpl, asp, lamp = compose_tpl(rng, kind, aug3)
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
            tpl, a1, a2, e1, e2 = compose_tpl(rng, kind, aug3)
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


def _held3():
    """Части хвостов отложенных групп (всё, кроме train): составные части обучения, совпавшие с ними, отбрасываются."""
    out = set()
    for d in (HOLD_CONN, HOLD_FOR):
        out |= {x for k, v in d.items() if k != "train" for x in v}
    for d in (HOLD_CROSS, REPEAT_TAIL, REPEAT_PRE):
        out |= {x[0] for k, v in d.items() if k != "train" for x in v}
    for d in (HOLD_CONT, HOLD_ACT):
        out |= {x for g in d.values() for k, v in g.items() if k != "train" for x in v}
    out |= {x for k in ("lift", "tap") for sp, v in ACTIONS[k].items() if sp != "train" for x in v}
    return out


def aug_act3(rng, name, single):
    """Случайная формулировка действия для удержания: смысл (подъём или нажатие) сохраняется, слова меняются.
    single — одно действие-удержание («keep the cube raised»), иначе обычное действие («hoist the cube high»)."""
    held = _held3()
    while True:
        obj, tail = _p(rng, AUG3_OBJ), _p(rng, AUG3_TAIL[name])
        if not single:
            out = f"{_p(rng, AUG3_VERB[name])} {obj}{tail}"
        else:
            r = rng.random()
            if r < 0.45:
                out = f"{_p(rng, AUG3_KEEP)} {obj} {_p(rng, AUG3_STATE[name])}{tail if rng.random() < 0.3 else ''}"
            elif r < 0.7:
                out = f"keep {_p(rng, AUG3_ING[name])} {obj}{tail}"
            elif r < 0.85:
                out = f"{_p(rng, AUG3_PAIR[name])} {obj}{tail}"
            else:
                out = f"hold {'up' if name == 'lift' else 'down'} {obj}{tail}"
        if out not in held:
            return out


def aug_cont3(rng, name):
    """Случайное продолжение «…и держи»."""
    held = _held3()
    while True:
        out = (f"{_p(rng, AUG3_KEEP)} it {_p(rng, AUG3_STATE[name])}" if rng.random() < 0.6 else _p(rng, AUG3_CONT[name]))
        if out not in held:
            return out


def compose_for3(rng):
    """Составное выражение длительности удержания с {D}."""
    held = _held3()
    while True:
        out = _p(rng, C3_FOR).replace("{pre}", _p(rng, C3_FOR_PRE)).replace("{post}", _p(rng, C3_FOR_POST))
        if out not in held:
            return out


def compose_repeat3(rng, pre):
    """Составной хвост повтора: -> (хвост или шаблон с {A}, вид предела). pre — повтор стоит перед действием."""
    held = _held3()
    while True:
        lim_kind = ("count", "total")[int(rng.integers(2))]
        pe = _p(rng, C3_PERIOD)
        lim = _p(rng, C3_COUNT if lim_kind == "count" else C3_TOTAL)
        again = _p(rng, C3_AGAIN)
        if lim.startswith("and "):                       # «…, and keep that up for M» — только после периода
            body, order = f"{again}{pe}, {lim}", 0
        else:
            order = int(rng.integers(2))
            body = again + (pe + _p(rng, C3_JOIN) + lim if order == 0 else lim + _p(rng, C3_JOIN) + pe)
        if pre:
            r = rng.random()
            if lim.startswith("and ") or r < 0.4:
                out = f"[{body}{_p(rng, (',', ':', ','))}] {{A}}."
            elif r < 0.7:                                # период впереди, предел после действия
                out = f"[{pe}{_p(rng, (',', ','))}] {{A}}[{_p(rng, (', ', ' '))}{lim}]."
            else:
                out = f"[{_p(rng, ('do this ', 'do the following ', 'repeat this '))}{body}:] {{A}}."
        else:
            out = f" [{body}]"
        if out not in held:
            return out, lim_kind


def compose_cross3(rng):
    """Составной шаблон «время начала после удержания»: -> (шаблон с {A}{T}, вид начала, от лампы ли)."""
    held = _held3()
    while True:
        piece, lamp = _p(rng, C3_CROSS)
        out = f"{{A}}{{T}}[{_p(rng, (', ', ', ', ' ', ' - '))}{piece}]."
        if rng.random() < 0.2:
            out = f"{_p(rng, ASK)} {out[:-1]}?"
        if out not in held:
            return out, BEG, lamp


def _base_tpl(rng, split, h, comp, start, extra=False):
    """Шаблон начала с местом {R} для хвоста: -> (шаблон, вид начала, якорь "now" | "lamp" | None — без времени)."""
    if start == "untimed":
        return (compose_tpl(rng, "untimed", extra) if comp else _one(rng, UNTIMED, split, h["tpl"])), BEG, None
    lamp = start == "lamp"
    if comp:
        while True:
            tpl, asp, lm = compose_tpl(rng, "single", extra)
            if lm == lamp:
                return tpl, asp, "lamp" if lamp else "now"
    asp = int(rng.integers(2))
    return _one(rng, SINGLE[(asp, "lamp" if lamp else "now")], split, h["tpl"]), asp, "lamp" if lamp else "now"


def _make_cmd3(rng, split, h, used, held, kind, comp, act, event, quant, fname, rfun, start, nodur, qmode, aug=0.0, comp3=0.0):
    """Команды этапа 2: удержание (hold) и повтор (repeat). Одно действие; у него до трёх выражений времени.
    aug, comp3 — доли случайных формулировок удержания и составных хвостов (только поток обучения планировщика)."""
    assert split in SPLITS3, f"в группе {split} нет удержания и повтора"

    def role(r):
        if rfun:
            return rfun(rng, r)
        if r == "count":
            k = int(rng.integers(2, 21))
            return count_text(rng, k), k
        return sample_q(rng, h["fmt"], qmode)

    parts, color = {}, None
    if kind == "hold":
        name = fname or ("lift", "tap")[int(rng.integers(2))]
        two = rng.random() < 0.6                      # действие и продолжение «…и держи» либо одно действие-удержание
        with_d = not nodur and (start is not None or rng.random() < 0.85)
        if start is None:
            start = ("untimed", "now", "lamp", "cross")[int(rng.choice(4, p=(0.45, 0.2, 0.2, 0.15)))]
        ag = bool(aug) and not h["act"] and rng.random() < aug          # случайная формулировка того же смысла
        c3 = bool(comp3) and not h["tpl"] and rng.random() < comp3      # составной хвост
        if two:
            if ag:
                used.add("act")
                parts["A"] = aug_act3(rng, name, False)
            else:
                parts["A"] = act(name, noaug=bool(aug))     # случайный глагол без смысла подъёма или нажатия здесь не годится
            parts["H"] = aug_cont3(rng, name) if ag and rng.random() < 0.7 else _one(rng, HOLD_CONT[name], split, h["act"])
            tail = (_p(rng, C3_CONN) if c3 else _one(rng, HOLD_CONN, split, h["tpl"])) + "{H}"
        else:
            used.add("act")
            parts["A"] = aug_act3(rng, name, True) if ag else _one(rng, HOLD_ACT[name], split, h["act"])
            tail = ""
        if with_d:
            tail += " [" + (compose_for3(rng) if c3 else _one(rng, HOLD_FOR, split, h["tpl"])) + "]"
            parts["D"], dsec = role("hold")
        if start == "cross":
            pool = HOLD_CROSS[split] if h["tpl"] else HOLD_CROSS["train"]
            tpl, asp, lamp = compose_cross3(rng) if c3 else pool[int(rng.integers(len(pool)))]
            tpl, anchor = tpl.replace("{T}", tail), "lamp" if lamp else "now"
        else:
            tpl, asp, anchor = _base_tpl(rng, split, h, comp, start, bool(comp3))
            tpl = tpl.replace("{R}", tail)
    else:
        name = "tap"
        if start is None:
            start = ("untimed", "now")[int(rng.choice(2, p=(0.6, 0.4)))]
        if bool(aug) and not h["act"] and rng.random() < aug:
            # формулировка нажатия с хвостом («…with the gripper closed»): без неё всякое «with …» после действия
            # в командах с повтором было периодом («with a period of P»), и планировщик plan3_b0 резал хвост действия
            used.add("act")
            parts["A"] = aug_act3(rng, name, False)
        else:
            parts["A"] = act(name)
        pre = start == "untimed" and rng.random() < 0.2
        pool = (REPEAT_PRE if pre else REPEAT_TAIL)[split if h["tpl"] else "train"]
        tail, lim_kind = pool[int(rng.integers(len(pool)))]
        if comp3 and not h["tpl"] and rng.random() < comp3:
            tail, lim_kind = compose_repeat3(rng, pre)
        parts["P"], psec = role("period")
        if lim_kind == "count":
            parts["N"], reps = role("count")
        elif rfun:                                    # эпизоды робота: общая длительность под заданное число повторов
            _, reps = role("count")
            while True:
                msec = round((reps - 1) * psec + float(rng.uniform(0.0, 0.8)) * psec, 1)
                if int(msec / psec + 1e-9) + 1 == reps:
                    break
            parts["M"] = f"{fmt_n(msec)} seconds"
        else:
            parts["M"], msec = role("total")
            reps = int(msec / psec + 1e-9) + 1
        if pre:
            tpl, asp, anchor = tail, BEG, None
        else:
            tpl, asp, anchor = _base_tpl(rng, split, h, comp, start, bool(comp3))
            tpl = tpl.replace("{R}", tail)
    sec = 0.0
    if anchor is not None:
        parts["Q"], sec = quant()
        if anchor == "lamp":
            color = COLORS[int(rng.integers(2))]
            parts["E"] = event(color)
    parts.setdefault("R", "")
    text, sp, cuts = render(tpl, parts)
    it = dict(act=sp["A"], name=name, asp=asp, now=anchor != "lamp", ev=sp.get("E"), color=color,
              q=sp.get("Q"), sec=sec, own=OWN[name])
    want = [(sp["Q"][0], sp["Q"][1], round(sec, 6))] if "Q" in sp else []
    rest, cwant = [], []
    if kind == "hold":
        it.update(hold=True, end_q=sp.get("D"), end_sec=dsec if "D" in sp else None)
        if "D" in sp:
            want.append((sp["D"][0], sp["D"][1], round(dsec, 6)))
        if "H" in sp:
            rest.append(sp["H"])
        cross = "Q" in sp and "D" in sp and sp["Q"][0] > sp["D"][0]
    else:
        it.update(every_q=sp["P"], every_sec=psec, lim_kind=lim_kind, lim_q=sp["N" if lim_kind == "count" else "M"],
                  lim_val=reps if lim_kind == "count" else msec, reps=reps)
        want.append((sp["P"][0], sp["P"][1], round(psec, 6)))
        if lim_kind == "count":
            cwant.append((sp["N"][0], sp["N"][1], reps))
        else:
            want.append((sp["M"][0], sp["M"][1], round(msec, 6)))
        cross = "Q" in sp and sp["Q"][0] > sp["P"][0]
    found = quantities(text)           # точный разбор обязан найти ровно те длительности и счётчики, что вписаны в команду
    assert [(a, b, round(v, 6)) for a, b, v in found] == sorted(want), (text, found, sorted(want))
    assert counts(text) == cwant, (text, counts(text), cwant)
    clean = norm(" and ".join(text[a:b] for a, b in sorted([tuple(it["act"])] + rest)))
    return dict(text=text, clean=clean, kind=kind, cross=cross, ints=[it], cut=cuts, rest=rest,
                held=sorted(d for d in held if d in used), tpl=tpl, start=start)


def make_eval3(split, kind, held, n, seed=0, start=None):
    """Проверочный набор команд этапа 2: n команд вида kind (hold | repeat) из группы split; held — отложенные части."""
    rng = np.random.default_rng([77, SPLITS3.index(split), ("hold", "repeat").index(kind), len(held), seed,
                                 0 if start is None else 1 + ("untimed", "now", "lamp", "cross").index(start)])
    return [make_cmd(rng, split, held, kind, start=start) for _ in range(n)]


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
        if split not in DOUBLE:                    # в группах test4 и test5 прежних видов команд нет
            continue
        for _ in range(20000):
            make_cmd(rng, split, HELD_DIMS if split != "train" else ())
            n += 1
    for _ in range(40000):
        make_cmd(rng, "train", aug=0.5, refmix=0.4, compose=0.75)
        n += 1
    for split, held in (("train", ()), ("dev", HELD_DIMS)):
        for kind in ("hold", "repeat"):
            for _ in range(6):
                c = make_cmd(rng, split, held, kind, compose=0.0 if held else 0.5)
                i = c["ints"][0]
                g = lambda k: None if not i.get(k) else c["text"][i[k][0]:i[k][1]]  # noqa: E731
                print(f"[{split} {kind} {c['start']}{' cross' if c['cross'] else ''}] {c['text']}\n      -> {c['clean']} | начало "
                      f"{('ACC', 'BEG')[i['asp']]} {'now' if i['now'] else g('ev')} {g('q')} | конец {g('end_q')} | период {g('every_q')} "
                      f"| предел {g('lim_q')} ({i.get('reps')})")
    for split in SPLITS3:
        for _ in range(20000):
            k = ("hold", "repeat")[int(rng.integers(2))]
            make_cmd(rng, split, HELD_DIMS if split != "train" else (), k)
            make_cmd(rng, "train", (), k, aug=0.5, compose=0.75)
            make_cmd(rng, "train", (), k, aug=0.5, compose=0.75, aug3=True)
            make_cmd(rng, "train", (), ("single", "double", "untimed")[int(rng.integers(3))], aug=0.5, refmix=0.4, compose=0.75, aug3=True)
            n += 4
    for k in ("hold", "repeat"):
        for _ in range(12):
            c = make_cmd(rng, "train", (), k, aug=0.5, compose=0.75, aug3=True)
            print(f"[составной {k} {c['start']}] {c['text']}\n      -> {c['clean']}")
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
