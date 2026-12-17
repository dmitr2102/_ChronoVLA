"""Ранние движения до события: зависит ли их доля от того, загорелась ли раньше лампа-помеха.

Читает готовые файлы results/*.json (ничего не запускает). Для эпизодов с отсчётом от лампы считает долю
эпизодов, где схват ушёл от исходной точки до события: больше чем на 2 см (moved_at < signal_step)
и больше чем на 5 см (false_start), отдельно для случаев «лампа-помеха загорелась раньше названной» и «позже».
Для задачи с одной лампой помехи нет — печатается одна строка.

  python3 early_moves.py [подстрока имени файла]
"""
import glob
import json
import os
import sys


def rate(xs, key):
    return f"{sum(key(x) for x in xs)}/{len(xs)}" if xs else "—"


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    print("| файл | помеха раньше: > 2 см | > 5 см | помеха позже: > 2 см | > 5 см |")
    print("|---|---|---|---|---|")
    for f in sorted(glob.glob("results/*__awake*.json")):
        name = os.path.basename(f)[:-5]
        if sub not in name or "video" in name:
            continue
        d = json.load(open(f))
        eps = d.get("episodes")
        if not eps or "moved_at" not in eps[0] or "signal_step" not in eps[0]:
            continue
        early = lambda r: r["moved_at"] is not None and r["moved_at"] < r["signal_step"]  # noqa: E731
        fs = lambda r: bool(r["false_start"])  # noqa: E731
        if "anchor" in eps[0]:
            lamp = [r for r in eps if r["anchor"] != "now"]
            other = lambda r: r["lamp_y"] if r["anchor"] == "green" else r["lamp_g"]  # noqa: E731
            a = [r for r in lamp if other(r) < r["signal_step"]]
            b = [r for r in lamp if other(r) >= r["signal_step"]]
            print(f"| {name} | {rate(a, early)} | {rate(a, fs)} | {rate(b, early)} | {rate(b, fs)} |")
        else:
            print(f"| {name} | — | — | {rate(eps, early)} | {rate(eps, fs)} |")


if __name__ == "__main__":
    main()
