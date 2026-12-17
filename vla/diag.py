"""Разбор диагностических прогонов (evalvla.py --trace 1): ничего не запускает, читает файлы результатов.

  python3 diag.py wait    # как движется схват, пока робот без сна ждёт события (веса plan, dseen)
  python3 diag.py sleep   # почему со сном срываются роли «схватить» и «тронуться» (веса role, rseen)

Файлы: results/plan_step_010000__dseen__awake_self_w2_trace.json,
       results/role_step_010000__rseen__sleep_self{,_trace,_fresh}.json
"""
import json
import sys

import numpy as np

from common import DT


def load(name):
    return json.load(open(f"results/{name}.json"))["episodes"]


def cross(tr, thr):
    """Первый шаг, на котором уход схвата (мм) превысил порог, или None."""
    idx = np.where(tr[:, 1] > thr)[0]
    return int(tr[idx[0], 0]) if len(idx) else None


def wait():
    E = [r for r in load("plan_step_010000__dseen__awake_self_w2_trace") if r["anchor"] != "now"]
    for r in E:
        tr = np.array(json.loads(r["trace"]))
        r["tr"] = tr[tr[:, 0] <= r["signal_step"]]          # только до события
        r["calls_"] = json.loads(r["calls"])
    print(f"Эпизодов с отсчётом от лампы {len(E)}; фальстартов > 5 см {sum(r['false_start'] for r in E)}; "
          f"сдвиг > 2 см до события {sum(r['moved_at'] is not None and r['moved_at'] < r['signal_step'] for r in E)}\n")
    print("| прошло с начала | эпизодов, где событие ещё не наступило | уход схвата: медиана, мм | 90-й процентиль | > 2 см | > 5 см |")
    print("|---|---|---|---|---|---|")
    for t in (0.5, 1, 2, 3, 4, 6, 8, 9.5):
        k = int(round(t / DT))
        d = np.array([r["tr"][k - 1, 1] for r in E if r["signal_step"] >= k])
        if len(d):
            print(f"| {t} с | {len(d)} | {np.median(d):.0f} | {np.quantile(d, 0.9):.0f} | {np.sum(d > 20)} | {np.sum(d > 50)} |")
    print("\nФальстарты (> 5 см до события): как быстро нарастает уход и куда идёт схват\n")
    print("| эпизод | событие, с | 1 см, с | 2 см, с | 5 см, с | 10 см, с | от 2 до 10 см, с | наибольший уход, мм | "
          "до куба: в начале → наименьшее, мм | вызов модели перед 2 см: шаг, чанк «стоять» |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    fast = []
    for r in E:
        if not r["false_start"]:
            continue
        tr = r["tr"]
        c = {thr: cross(tr, thr) for thr in (10, 20, 50, 100)}
        f = lambda x: "—" if x is None else f"{x * DT:.2f}"  # noqa: E731
        rise = None if c[100] is None or c[20] is None else (c[100] - c[20]) * DT
        if rise is not None:
            fast.append(rise)
        before = [x for x in r["calls_"] if c[20] is not None and x[0] < c[20]]
        last = before[-1] if before else None
        print(f"| {r['index']} | {r['signal_step'] * DT:.2f} | {f(c[10])} | {f(c[20])} | {f(c[50])} | {f(c[100])} | "
              f"{'—' if rise is None else f'{rise:.2f}'} | {tr[:, 1].max()} | {tr[0, 2]} → {tr[:, 2].min()} | "
              f"{'—' if last is None else f'{last[0]}, {last[1]}'} |")
    if fast:
        print(f"\nОт 2 до 10 см: медиана {np.median(fast):.2f} с (у решателя подход к кубу, около 20 см, занимает примерно 1 с).")
    # эпизоды без фальстарта: насколько уходит схват и растёт ли уход со временем
    G = [r for r in E if not r["false_start"] and r["signal_step"] * DT >= 6]
    if G:
        a = np.array([r["tr"][int(2 / DT) - 1, 1] for r in G])
        b = np.array([r["tr"][-1, 1] for r in G])
        m = np.array([r["tr"][:, 1].max() for r in G])
        print(f"\nБез фальстарта, событие позже 6 с ({len(G)} эп.): уход на 2-й секунде, медиана {np.median(a):.0f} мм; "
              f"в момент события {np.median(b):.0f} мм; наибольший за ожидание {np.median(m):.0f} мм (от {m.min()} до {m.max()}).")
    # как меняется уход внутри полусекундного отрезка между вызовами модели (до события)
    step, bound = [], []
    for r in E:
        tr = r["tr"]
        dd = np.abs(np.diff(tr[:, 1]))
        kk = tr[1:, 0]
        bound += dd[(kk % 10) == 1].tolist()
        step += dd[(kk % 10) != 1].tolist()
    print(f"Изменение ухода за шаг: на первом шаге после нового чанка {np.mean(bound):.2f} мм, на остальных {np.mean(step):.2f} мм.")
    st = [x[1] for r in E for x in r["calls_"] if x[0] < r["signal_step"]]
    print(f"Вызовов модели до события {len(st)}, из них чанк признан «стоять» (правило сна) в {np.mean(st):.0%}.")


def grp(sig):
    if sig <= 0:
        return "якорь «сейчас»"
    return ["раньше 1 с", "1–3 с", "3–7 с", "7–10 с"][sum(sig >= x for x in (20, 60, 140))]


def sleep():
    runs = (("прежний прогон", "role_step_010000__rseen__sleep_self"),
            ("повтор с журналом", "role_step_010000__rseen__sleep_self_trace"),
            ("интервал сброшен при событии", "role_step_010000__rseen__sleep_self_fresh"))
    order = ["якорь «сейчас»", "раньше 1 с", "1–3 с", "3–7 с", "7–10 с"]
    ok = lambda r: r["err"] is not None and abs(r["err"]) <= 0.15 + 1e-9  # noqa: E731
    print("В момент (±0,15 с) по ролям и по времени загорания лампы-якоря; со сном, веса role, набор rseen\n")
    print("| прогон | роль | " + " | ".join(order) + " | всего | куб на диске |")
    print("|---|---|" + "---|" * (len(order) + 2))
    for title, name in runs:
        try:
            E = load(name)
        except FileNotFoundError:
            continue
        for role in ("place", "pick", "start"):
            X = [r for r in E if r["role"] == role]
            cells = []
            for g in order:
                Y = [r for r in X if grp(r["signal_step"]) == g]
                cells.append(f"{sum(ok(r) for r in Y)}/{len(Y)}" if Y else "—")
            print(f"| {title} | {role} | " + " | ".join(cells) + f" | {sum(ok(r) for r in X)}/{len(X)} | "
                  f"{sum(r['rest_on_red'] for r in X)}/{len(X)} |")
    try:
        E = load("role_step_010000__rseen__sleep_self_trace")
    except FileNotFoundError:
        return
    print("\nПовтор с журналом: что сделал исполнитель на первом вызове модели после сна до намерения (проснулся за 3 с до t*)\n")
    print("| роль | лампа-якорь загорелась | эпизодов | решение и длина сна, с | опоздание (схват или сдвиг − t*), с |")
    print("|---|---|---|---|---|")
    for role in ("place", "pick", "start"):
        for g in order:
            X = [r for r in E if r["role"] == role and grp(r["signal_step"]) == g]
            if not X:
                continue
            dec, late = {}, []
            for r in X:
                calls = json.loads(r["calls"])
                i = next((j for j, c in enumerate(calls) if c[2] == "sleep_intent"), None)
                nxt = calls[i + 1] if i is not None and i + 1 < len(calls) else None
                key = "—" if nxt is None else (f"{nxt[2]} {nxt[3] * DT:g}" if nxt[2] != "run" else "run")
                dec[key] = dec.get(key, 0) + 1
                m = r["moved_at"] if role == "start" else r["grasped_at"]
                if m is not None and not ok(r):
                    late.append((m - r["target"]) * DT)
            print(f"| {role} | {g} | {len(X)} | {', '.join(f'{k}: {v}' for k, v in sorted(dec.items()))} | "
                  f"{'—' if not late else f'{min(late):.2f}…{max(late):.2f}'} |")


if __name__ == "__main__":
    {"wait": wait, "sleep": sleep}[sys.argv[1] if len(sys.argv) > 1 else "wait"]()
