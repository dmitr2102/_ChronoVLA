"""Print the result files from results/ as compact tables."""
import glob, json, os, sys

rows = {}
for f in sorted(glob.glob("results/*.json")):
    tag, suites = os.path.basename(f)[:-5].split("__", 1)
    d = json.load(open(f))
    if suites == "binding":
        continue
    for suite, m in d.items():
        rows[(suite, tag)] = m


def cell(m, key):
    if key not in m:
        return "      -      "
    x = m[key]
    return f"{100 * x['within']:5.1f}% {x.get('med_abs', float('nan')):6.3f}"


order = sys.argv[1:] or sorted({s for s, _ in rows})
print("в допуске = доля попыток с ошибкой момента не больше 2 шагов управления + 0.05 с; мед = медиана |ошибки|, с")
for suite in order:
    print(f"\n== {suite}")
    print(f"{'вариант':22s} {'старт: в допуске, мед':>22s} {'касание: в допуске, мед':>24s} {'отпускание':>14s} "
          f"{'ложн.старт':>10s} {'уход при удерж.':>15s} {'решений':>8s}")
    for (s, tag), m in rows.items():
        if s != suite:
            continue
        extra = f"  corr(ошибка, расстояние)={m['corr_err_dist']}" if "corr_err_dist" in m else ""
        print(f"{tag:22s} {cell(m, 'start'):>22s} {cell(m, 'hit'):>24s} {cell(m, 'release'):>14s} "
              f"{100 * m['premature_wait']:9.1f}% {100 * m['premature_hold']:14.1f}% {m['decisions']:8.1f}{extra}")

for f in sorted(glob.glob("results/*__binding.json")):
    print("\nпривязка", os.path.basename(f)[:-14], json.dumps(json.load(open(f))))
