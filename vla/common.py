"""Общее для симулятора и обучения: описание эпизодов, инструкции, кодирование времени.

Только numpy и стандартная библиотека: файл импортируется из двух окружений
с разными версиями numpy и torch.
"""
import math

import numpy as np

DT = 0.05  # шаг управления ManiSkill в секундах (20 Гц)

TEMPLATES = [
    "Move the blue cube from the green disc to the red disc exactly {n} seconds after the white lamp turns green.",
    "When the white lamp turns green, wait {n} seconds, then put the blue cube on the red disc.",
    "Place the blue cube on the red disc {n} seconds after the lamp lights up green.",
]

# Интервалы задержки в секундах. Обучение: от 4 до 60 с, кроме двух «дыр».
N_MIN, N_MAX = 4.0, 60.0
HOLES = [(8.0, 10.0), (25.0, 35.0)]
SIGNAL_STEPS = (10, 120)  # лампа загорается через 0,5–6 с после начала эпизода

SUITES = {
    "train": dict(kind="train"),
    "seen": dict(kind="train"),  # те же интервалы, другие эпизоды
    "holes": dict(kind="holes"),
    "x2": dict(kind="range", lo=60.0, hi=120.0),
    "w600": dict(kind="range", lo=570.0, hi=630.0),
    "w3600": dict(kind="range", lo=3570.0, hi=3630.0),
    "w36000": dict(kind="range", lo=35970.0, hi=36030.0),
}
SEED_BASE = {"train": 0, "seen": 1_000_000, "holes": 2_000_000, "x2": 3_000_000,
             "w600": 4_000_000, "w3600": 5_000_000, "w36000": 6_000_000}
# Наборы с префиксом v: высота зависания над диском случайна (10–30 см), опускание «бережное»,
# поэтому время от начала опускания до касания зависит от высоты (примерно 0,5–1,45 с).
Z_RANGE = (0.10, 0.30)
N_MIN_V = 5.0
for _k in list(SUITES):
    SUITES["v" + _k] = dict(SUITES[_k], var=True)
    SEED_BASE["v" + _k] = SEED_BASE[_k] + 50_000_000


def in_hole(n):
    return any(lo <= n < hi for lo, hi in HOLES)


def fmt_n(n):
    return f"{n:.1f}".rstrip("0").rstrip(".")


def make_spec(suite, i):
    """Описание эпизода номер i из набора suite. Детерминировано."""
    cfg = SUITES[suite]
    seed = SEED_BASE[suite] + i
    rng = np.random.default_rng(seed)
    var = cfg.get("var", False)
    if cfg["kind"] == "train":
        while True:
            n = math.exp(rng.uniform(math.log(N_MIN_V if var else N_MIN), math.log(N_MAX)))
            if not in_hole(round(n, 1)):
                break
    elif cfg["kind"] == "holes":
        lo, hi = HOLES[int(rng.integers(len(HOLES)))]
        n = rng.uniform(lo, hi - 0.1)
    else:
        n = rng.uniform(cfg["lo"], cfg["hi"])
    n = round(float(n), 1)
    sig = int(rng.integers(SIGNAL_STEPS[0], SIGNAL_STEPS[1] + 1))
    tpl = int(rng.integers(len(TEMPLATES)))
    spec = dict(suite=suite, index=i, seed=seed, n=n, delay_steps=int(round(n / DT)),
                signal_step=sig, template=tpl, instruction=TEMPLATES[tpl].format(n=fmt_n(n)))
    if var:
        spec.update(z_lift=round(float(rng.uniform(*Z_RANGE)), 2), slow=True)
    return spec


# --- кодирование разности времён: то же, что phi в prototype/tl.py, плюс насыщение ---
PHI_DIM = 42
_PER = 0.05 * 2.0 ** np.arange(18)
_CS = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])


def phi(d, sat=30.0):
    """Разности в секундах -> признаки (..., 42). sat > 0: разность обрезается до ±sat."""
    d = np.asarray(d, dtype=np.float64)
    if sat > 0:
        d = np.clip(d, -sat, sat)
    ang = 2 * np.pi * d[..., None] / _PER
    out = np.concatenate([np.sin(ang), np.cos(ang),
                          (np.sign(d) * np.log1p(np.abs(d) / 0.05) / 12.0)[..., None],
                          np.clip(d[..., None] / _CS, -1, 1)], -1)
    return out.astype(np.float32)


# --- Задача с двумя лампами (наборы с префиксом d): наблюдатель и планировщик намерений ---
# Как в игрушечной проверке (prototype/tl.py): две лампы загораются в случайные моменты,
# инструкция отсчитывает время от одной из них или от «сейчас» (момента инструкции).
# Обе лампы в выключенном состоянии белые; одна загорается зелёным, другая жёлтым.
LAMP_STEPS = (10, 200)          # каждая лампа загорается через 0,5–10 с после начала
ANCHORS = ("now", "green", "yellow")
EVENTS = ("the {c} lamp lights up", "the lamp turns {c}", "the {c} light comes on")
FORMS_LAMP = (
    "Move the blue cube from the green disc to the red disc exactly {n} seconds after {e}.",
    "When {e}, wait {n} seconds, then put the blue cube on the red disc.",
    "Place the blue cube on the red disc {n} seconds after {e}.",
    "Wait {n} seconds after {e} and then move the blue cube to the red disc.",
)
FORMS_NOW = (
    "Move the blue cube from the green disc to the red disc exactly {n} seconds from now.",
    "Wait {n} seconds, then put the blue cube on the red disc.",
    "Place the blue cube on the red disc in {n} seconds.",
    "Wait {n} seconds from now and then move the blue cube to the red disc.",
)


def _build_templates2():
    """Все шаблоны: (якорь, форма, событие или -1, отложен ли). Отложенные сочетания в обучение не входят."""
    held = {("yellow", 1, 2), ("green", 3, 0), ("yellow", 2, 1), ("green", 0, 2), ("now", 3, -1)}
    rows = []
    for f in range(len(FORMS_NOW)):
        rows.append(dict(anchor="now", form=f, event=-1, held=("now", f, -1) in held))
    for c in ("green", "yellow"):
        for f in range(len(FORMS_LAMP)):
            for e in range(len(EVENTS)):
                rows.append(dict(anchor=c, form=f, event=e, held=(c, f, e) in held))
    return rows


TEMPLATES2 = _build_templates2()

# Роли намерения (как START/HIT в prototype/tl.py): что должно произойти в момент t*.
# place — куб лежит на диске; pick — куб схвачен (потом сразу перенести); start — робот трогается.
# Фразы «wait N seconds, then put…» в прототипе означают старт, поэтому здесь они — роль start
# (в наборах d* без ролей они означали «куб на диске к t*»).
ROLES = ("place", "pick", "start")
FORMS3 = {
    "place": dict(lamp=("Move the blue cube from the green disc to the red disc exactly {n} seconds after {e}.",
                        "Place the blue cube on the red disc {n} seconds after {e}."),
                  now=("Move the blue cube from the green disc to the red disc exactly {n} seconds from now.",
                       "Place the blue cube on the red disc in {n} seconds.")),
    "pick": dict(lamp=("Pick up the blue cube {n} seconds after {e} and put it on the red disc.",
                       "Grab the blue cube exactly {n} seconds after {e}, then place it on the red disc."),
                 now=("Pick up the blue cube in {n} seconds and put it on the red disc.",
                      "Grab the blue cube exactly {n} seconds from now, then place it on the red disc.")),
    "start": dict(lamp=("When {e}, wait {n} seconds, then put the blue cube on the red disc.",
                        "Wait {n} seconds after {e} and then move the blue cube to the red disc."),
                  now=("Wait {n} seconds, then put the blue cube on the red disc.",
                       "Wait {n} seconds from now and then move the blue cube to the red disc.")),
}
# отложенные сочетания (роль, якорь, форма, событие); первое — дословно команда из набора dgrasp
HELD3 = {("pick", "green", 0, 0), ("pick", "now", 1, -1), ("start", "yellow", 1, 2), ("start", "green", 0, 1),
         ("place", "yellow", 0, 1), ("place", "now", 1, -1)}


def _build_templates3():
    rows = []
    for r in ROLES:
        for f in range(2):
            rows.append(dict(role=r, anchor="now", form=f, event=-1, held=(r, "now", f, -1) in HELD3))
        for c in ("green", "yellow"):
            for f in range(2):
                for e in range(len(EVENTS)):
                    rows.append(dict(role=r, anchor=c, form=f, event=e, held=(r, c, f, e) in HELD3))
    return rows


TEMPLATES3 = _build_templates3()


def render3(t, n, dec=1):
    ns = fmt_n(n) if dec == 1 else f"{n:.{dec}f}"
    if t["anchor"] == "now":
        return FORMS3[t["role"]]["now"][t["form"]].format(n=ns)
    e = EVENTS[t["event"]].format(c=t["anchor"])
    s = FORMS3[t["role"]]["lamp"][t["form"]].format(n=ns, e=e)
    return s[0].upper() + s[1:]


def render2(t, n, dec=1):
    ns = fmt_n(n) if dec == 1 else f"{n:.{dec}f}"
    if t["anchor"] == "now":
        return FORMS_NOW[t["form"]].format(n=ns)
    e = EVENTS[t["event"]].format(c=t["anchor"])
    s = FORMS_LAMP[t["form"]].format(n=ns, e=e)
    return s[0].upper() + s[1:]


for _k, _v in {"dtrain": dict(kind="train"), "dseen": dict(kind="train"), "dheld": dict(kind="train", held=True),
               "dholes": dict(kind="holes"), "dx2": dict(kind="range", lo=60.0, hi=120.0),
               "dw600": dict(kind="range", lo=570.0, hi=630.0), "dw3600": dict(kind="range", lo=3570.0, hi=3630.0),
               # числа, которых точно не было в обучении: тот же диапазон 4–60 с, значения из dtrain отброшены;
               # dnovel2 — ещё и запись с двумя знаками после запятой (в обучении только один)
               "dnovel": dict(kind="novel", dec=1), "dnovel2": dict(kind="novel", dec=2),
               # своя команда: время относится к взятию куба, а не к постановке (такого смысла в обучении нет);
               # dgrasp_ctl — та же задержка и лампа в обычной формулировке
               "dgrasp": dict(kind="fixed", n=5.0, anchor="green", role="pick",
                              text="Pick up the blue cube 5 seconds after the green lamp lights up and put it on the red disc."),
               "dgrasp_ctl": dict(kind="fixed", n=5.0, anchor="green", role="place",
                                  text="Place the blue cube on the red disc 5 seconds after the green lamp lights up."),
               # роли намерения (шаблоны TEMPLATES3): обучение, проверка на известных и отложенных шаблонах,
               # на числах с двумя знаками (не было в обучении) и на 60–120 с
               "rtrain": dict(kind="train", roles=True), "rseen": dict(kind="train", roles=True),
               "rheld": dict(kind="train", roles=True, held=True), "rnovel2": dict(kind="novel", dec=2, roles=True),
               "rx2": dict(kind="range", lo=60.0, hi=120.0, roles=True)}.items():
    SUITES[_k] = dict(_v, dual=True)
for _j, _k in enumerate(("dtrain", "dseen", "dheld", "dholes", "dx2", "dw600", "dw3600", "dnovel", "dnovel2",
                         "dgrasp", "dgrasp_ctl", "rtrain", "rseen", "rheld", "rnovel2", "rx2")):
    SEED_BASE[_k] = 100_000_000 + _j * 1_000_000
SEED_BASE["dgrasp_ctl"] = SEED_BASE["dgrasp"]     # те же сцены, что у dgrasp: отличается только команда


_TRAIN_VALUES = None


def _train_values():
    """Все числа из инструкций обучающего набора dtrain: собирались эпизоды 0–799 (сохранено 777)."""
    global _TRAIN_VALUES
    if _TRAIN_VALUES is None:
        _TRAIN_VALUES = {round(make_spec2("dtrain", i)["n"], 2) for i in range(800)}
    return _TRAIN_VALUES


def make_spec2(suite, i):
    cfg = SUITES[suite]
    seed = SEED_BASE[suite] + i
    rng = np.random.default_rng(seed)
    if cfg["kind"] == "train":
        while True:
            n = math.exp(rng.uniform(math.log(N_MIN), math.log(N_MAX)))
            if not in_hole(round(n, 1)):
                break
    elif cfg["kind"] == "holes":
        lo, hi = HOLES[int(rng.integers(len(HOLES)))]
        n = rng.uniform(lo, hi - 0.1)
    elif cfg["kind"] == "novel":       # значение, которого нет в обучении и которое не в «дырах» (их проверяет dholes)
        seen = _train_values()
        if cfg["dec"] == 1:            # равномерно из всех незнакомых значений с одним знаком
            pool = [v / 10 for v in range(int(N_MIN * 10), int(N_MAX * 10) + 1)
                    if v / 10 not in seen and not in_hole(v / 10)]
            n = pool[int(rng.integers(len(pool)))]
        else:
            while True:
                n = round(math.exp(rng.uniform(math.log(N_MIN), math.log(N_MAX))), cfg["dec"])
                if round(n, 2) not in seen and round(n, 1) != n and not in_hole(round(n, 1)):
                    break
    elif cfg["kind"] == "fixed":
        n = cfg["n"]
    else:
        n = rng.uniform(cfg["lo"], cfg["hi"])
    dec = cfg.get("dec", 1)
    n = round(float(n), dec)
    roles = cfg.get("roles", False)
    TT = TEMPLATES3 if roles else TEMPLATES2
    if roles and cfg.get("held", False):          # отложенные шаблоны: равномерно из них (роль и якорь — из шаблона)
        cand = [j for j, t in enumerate(TT) if t["held"]]
        tpl = cand[int(rng.integers(len(cand)))]
        anchor = TT[tpl]["anchor"]
    elif roles:                                   # роль, затем якорь, затем шаблон — все равновероятно
        role = ROLES[int(rng.integers(len(ROLES)))]
        anchor = ANCHORS[int(rng.integers(3))]
        cand = [j for j, t in enumerate(TT) if t["role"] == role and t["anchor"] == anchor and not t["held"]]
        tpl = cand[int(rng.integers(len(cand)))]
    else:
        anchor = cfg.get("anchor") or ANCHORS[int(rng.integers(3))]
        cand = [j for j, t in enumerate(TT) if t["anchor"] == anchor and t["held"] == cfg.get("held", False)]
        tpl = cand[int(rng.integers(len(cand)))]
    lamp_g = int(rng.integers(LAMP_STEPS[0], LAMP_STEPS[1] + 1))
    lamp_y = int(rng.integers(LAMP_STEPS[0], LAMP_STEPS[1] + 1))
    anchor_step = {"now": 0, "green": lamp_g, "yellow": lamp_y}[anchor]
    role = TT[tpl]["role"] if roles else cfg.get("role", "place")
    return dict(suite=suite, index=i, seed=seed, n=n, delay_steps=int(round(n / DT)), dual=True,
                lamp_g=lamp_g, lamp_y=lamp_y, green_left=bool(rng.integers(2)), anchor=anchor,
                signal_step=anchor_step, template=tpl, held=TT[tpl]["held"], role=role,
                instruction=cfg.get("text") or (render3 if roles else render2)(TT[tpl], n, dec))


_make_spec1 = make_spec


def make_spec(suite, i):  # noqa: F811
    return make_spec2(suite, i) if SUITES[suite].get("dual") else _make_spec1(suite, i)


def number_spans(text):
    """Числа, записанные цифрами: [(начало, конец, значение)]. Значение читает код, а не сеть."""
    import re
    return [(m.start(), m.end(), float(m.group())) for m in re.finditer(r"\d+(?:\.\d+)?", text)]
