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
