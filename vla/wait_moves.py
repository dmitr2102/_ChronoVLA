"""Движения до события: от чего они зависят — от лампы-помехи или от длительности ожидания.

Читает готовые файлы results/*.json (ничего не запускает). Берутся эпизоды с отсчётом от лампы, без сна.
В файлах есть только: шаг первого ухода схвата на 2 см (moved_at), наибольший уход до события (pre_disp,
фальстарт — больше 5 см), шаг схвата куба (grasped_at), шаги загорания обеих ламп.

  python3 wait_moves.py            # plan и plan_d рядом, затем проверка вывода о картинке названной лампы
"""
import json
import os

import numpy as np

from common import DT

S4 = ("dseen", "dheld", "dholes", "dx2")
S6 = S4 + ("dnovel", "dnovel2")


def lamp_eps(run, suites, tag="awake_self_w2"):
    out = []
    for s in suites:
        fn = f"results/{run}_step_010000__{s}__{tag}.json"
        if os.path.exists(fn):
            out += [dict(r, suite=s) for r in json.load(open(fn))["episodes"] if r["anchor"] != "now"]
    return out


def other(r):
    return r["lamp_y"] if r["anchor"] == "green" else r["lamp_g"]


def early(r, ev="signal_step"):
    return r["moved_at"] is not None and r["moved_at"] < r[ev]


def rate(xs, key):
    return f"{sum(bool(key(x)) for x in xs)}/{len(xs)}" if xs else "—"


def exposure(E, width):
    """По отрезкам времени с начала эпизода: сколько секунд робот ждал (до первого сдвига на 2 см или до события)
    в состоянии «не горит ни одна лампа» (A) и «горит только помеха» (B) и сколько сдвигов началось в каждом."""
    nb = int(10 / width) + 1
    on, ex = np.zeros((2, nb)), np.zeros((2, nb))
    for r in E:
        sig, o, m = r["signal_step"], other(r), r["moved_at"]
        end = m if early(r) else sig
        for k in range(end):
            ex[int(k >= o), int(k * DT / width)] += DT
        if early(r):
            on[int(m >= o), int(m * DT / width)] += 1
    return on, ex


def ratio(E, width=1.0):
    """Отношение частот начала сдвига (B к A) при равном времени с начала эпизода (оценка Мантеля — Хензеля)."""
    on, ex = exposure(E, width)
    T = ex.sum(0)
    ok = T > 0
    den = (on[0, ok] * ex[1, ok] / T[ok]).sum()
    return (on[1, ok] * ex[0, ok] / T[ok]).sum() / den if den > 0 else float("nan")


def compare():
    print("### 1. plan и plan_d: те же сцены, без сна, второй наблюдатель\n")
    print("| набор | прогон | эпиз. | в момент | не поставлен | фальстарт > 5 см | помеха раньше: > 2 см | > 5 см | "
          "помеха позже: > 2 см | > 5 см | схват до события | после конца | вызовов |")
    print("|---" * 13 + "|")
    for s in S4:
        for run in ("plan", "plan_d"):
            d = json.load(open(f"results/{run}_step_010000__{s}__awake_self_w2.json"))
            eps, sm = d["episodes"], d["summary"]
            L = [r for r in eps if r["anchor"] != "now"]
            a = [r for r in L if other(r) < r["signal_step"]]
            b = [r for r in L if other(r) >= r["signal_step"]]
            ok = sum(r["err"] is not None and abs(r["err"]) <= 0.15 + 1e-9 for r in eps)
            print(f"| {s} | {run} | {len(eps)} | {ok}/{len(eps)} | {sum(r['err'] is None for r in eps)} | "
                  f"{rate(eps, lambda r: r['false_start'])} | {rate(a, early)} | {rate(a, lambda r: r['false_start'])} | "
                  f"{rate(b, early)} | {rate(b, lambda r: r['false_start'])} | "
                  f"{rate(L, lambda r: r['grasped_at'] is not None and r['grasped_at'] < r['signal_step'])} | "
                  f"{sum(r['post_move'] for r in eps)} | {sm['infer']:.0f} |")
    print()


def by_time(name, E):
    print(f"### {name}: {len(E)} эпизодов с отсчётом от лампы\n")
    print("| прошло с начала эпизода | не горит ни одна лампа: сдвигов > 2 см / секунд ожидания (в минуту) | "
          "горит только помеха: то же |")
    print("|---|---|---|")
    on, ex = exposure(E, 2.0)
    for b in range(5):
        cell = [f"{on[i, b]:.0f} / {ex[i, b]:.0f} с ({on[i, b] / ex[i, b] * 60:.0f})" if ex[i, b] >= 5 else "—" for i in (0, 1)]
        print(f"| {2 * b}–{2 * b + 2} с | {cell[0]} | {cell[1]} |")
    on, ex = exposure(E, 1.0)
    crude = (on[1].sum() / ex[1].sum()) / (on[0].sum() / ex[0].sum())
    rng = np.random.default_rng(0)
    bs = [ratio([E[i] for i in rng.integers(0, len(E), len(E))]) for _ in range(1000)]
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    print(f"\nОтношение частот «горит помеха» к «не горит ни одна»: без учёта времени {crude:.2f}; при равном времени с "
          f"начала эпизода (шаг 1 с) {ratio(E):.2f}, 95 % интервал {lo:.2f}–{hi:.2f} (повторная выборка эпизодов, 1000 раз).\n")
    print("| событие-якорь наступило через | > 2 см до события | фальстарт > 5 см: все | помеха раньше | помеха позже | схват до события |")
    print("|---|---|---|---|---|---|")
    fs = lambda r: r["false_start"]  # noqa: E731
    for lo, hi in ((0, 4), (4, 6), (6, 8), (8, 10.01)):
        X = [r for r in E if lo <= r["signal_step"] * DT < hi]
        a = [r for r in X if other(r) < r["signal_step"]]
        b = [r for r in X if other(r) >= r["signal_step"]]
        print(f"| {lo}–{hi:.0f} с | {rate(X, early)} | {rate(X, fs)} | {rate(a, fs)} | {rate(b, fs)} | "
              f"{rate(X, lambda r: r['grasped_at'] is not None and r['grasped_at'] < r['signal_step'])} |")
    F = [r for r in E if r["false_start"]]
    print(f"\nИз {len(F)} фальстартов > 5 см первый сдвиг на 2 см начался до загорания любой лампы в "
          f"{sum(r['moved_at'] < min(other(r), r['signal_step']) for r in F)}; уход больше 20 см — в "
          f"{sum(r['pre_disp'] > 0.20 for r in F)}.\n")


def swap_check():
    """Раздел 5, пункт в: названная лампа горит, а записи на линии времени ещё нет. Сравнение с обычными прогонами,
    где событие-якорь наступает в то же время (там до события не горит названная лампа)."""
    fn = "results/plan_step_010000__dseen__awake_oracle_swap.json"
    if not os.path.exists(fn):
        return
    print("### 3. Картинка названной лампы без записи (прогон _swap) против обычного ожидания той же длины\n")
    print("| записанное событие наступило через | подмена, названная лампа уже горит: > 2 см до записи | схват до записи | "
          "без вмешательства (oracle, прежний прогон и повтор): > 2 см до события | схват до события |")
    print("|---|---|---|---|---|")
    G = [r for r in json.load(open(fn))["episodes"] if r["anchor"] != "now" and r["swap_step"] > r["signal_step"]]
    B = lamp_eps("plan", ("dseen",), "awake_oracle") + lamp_eps("plan", ("dseen",), "awake_oracle_rerun")
    for lo, hi in ((0, 4), (4, 7), (7, 10.01)):
        g = [r for r in G if lo <= r["swap_step"] * DT < hi]
        b = [r for r in B if lo <= r["signal_step"] * DT < hi]
        print(f"| {lo}–{hi:.0f} с | {rate(g, lambda r: early(r, 'swap_step'))} | "
              f"{rate(g, lambda r: r['grasped_at'] is not None and r['grasped_at'] < r['swap_step'])} | {rate(b, early)} | "
              f"{rate(b, lambda r: r['grasped_at'] is not None and r['grasped_at'] < r['signal_step'])} |")
    print()


if __name__ == "__main__":
    compare()
    print("### 2. Что определяет ранние движения: помеха или время ожидания\n")
    by_time("plan, наборы dseen, dheld, dholes, dx2, dnovel, dnovel2", lamp_eps("plan", S6))
    by_time("plan_d, наборы dseen, dheld, dholes, dx2", lamp_eps("plan_d", S4))
    swap_check()
