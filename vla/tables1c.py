"""Таблицы результатов шага 1в в Markdown: python3 tables1c.py > файл.md

Все числа читаются из готовых файлов vla/results/, vla/data/raw_mskill/ и vla/logs/train_*.log.
Отсутствующий файл даёт «—» в ячейке; список отсутствующих — в конце вывода.
"""
import glob
import json
import os
import re
from collections import OrderedDict

import numpy as np

DT = 0.05
TOL = 0.15 + 1e-9
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
MODELS = ["skill_a", "time_a", "tlora_a", "tl2_a"]
TIME_MODELS = ["time_a", "tlora_a", "tl2_a"]
DASH = "—"
missing = []
_cache = {}


def fname(model, suite, end=""):
    if model == "none_a":
        return f"{model}_step_010000__{suite}__awake{end}.json"
    return f"{model}_step_010000__{suite}__awake_self{end}.json"


def load(model, suite, end=""):
    name = fname(model, suite, end)
    if name in _cache:
        return _cache[name]
    p = os.path.join(RES, name)
    d = json.load(open(p)) if os.path.exists(p) else None
    if d is None and name not in missing:
        missing.append(name)
    _cache[name] = d
    return d


def have(model, suite, end=""):
    return os.path.exists(os.path.join(RES, fname(model, suite, end)))


def num(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return DASH
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace(".", ",")


def pct(a, b):
    return DASH if not b else num(100.0 * a / b) + " %"


def frac(a, b):
    return f"{a} из {b} ({pct(a, b)})"


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def p(s=""):
    print(s)


# ---------------------------------------------------------------- A
def table_a():
    p("### Таблица A. Эпизоды, где все намерения в момент")
    p()
    models = MODELS + (["time_h"] if glob.glob(os.path.join(RES, "time_h_step_010000__*__awake_self.json")) else [])
    rows = []
    for s in ["muntimed", "m1seen", "m1tap", "m1pick", "m2held", "mc2held"]:
        row = [s]
        for m in models:
            d = load(m, s)
            if d is None:
                row.append(DASH)
            else:
                e = d["episodes"]
                row.append(frac(sum(x["ok"] for x in e), len(e)))
        rows.append(row)
    p(table(["набор"] + models, rows))
    p()


# ---------------------------------------------------------------- B
def table_b():
    p("### Таблица B. Остальные мерила тех же прогонов")
    p()
    head = ["модель", "набор", "намерений со временем в момент", "эпизодов с фальстартом", "движение после конца",
            "куб в конце на месте", "вызовов модели на эпизод", "разбор команд верен", "момент события записан точно"]
    rows = []
    for m in TIME_MODELS:
        for s in ["m1seen", "m1tap", "m1pick", "m2held", "mc2held"]:
            d = load(m, s)
            if d is None:
                rows.append([m, s] + [DASH] * 7)
                continue
            e, S = d["episodes"], d["summary"]
            ti = [i for x in e for i in x["ints"] if i["timed"]]
            n = len(e)
            rows.append([m, s, f"{sum(i['ok'] for i in ti)} из {len(ti)}",
                         f"{sum(x['false_start'] for x in e)} из {n}", f"{sum(x['post_move'] for x in e)} из {n}",
                         f"{sum(x['final_ok'] for x in e)} из {n}", f"{np.mean([x['n_infer'] for x in e]):.0f}",
                         DASH if S.get("parse_ok") is None else num(100 * S["parse_ok"]) + " %",
                         DASH if S.get("event_exact") is None else num(100 * S["event_exact"]) + " %"])
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- C
def table_c():
    p("### Таблица C. «Подними куб» со временем (mlift)")
    p()
    head = ["модель", "«начать»: эпизодов", "«начать»: в момент", "«начать»: медиана ошибки, с", "«начать»: куб поднят",
            "«к моменту»: эпизодов", "схват в момент", "куб поднят в момент", "куб поднят вообще",
            "нажал вместо подъёма", "медиана (схват − момент), с", "медиана (нажатие − момент), с",
            "эпизодов с фальстартом"]
    rows = []
    for m in ["none_a"] + MODELS + ["time_h"]:
        d = load(m, "mlift")
        if d is None:
            rows.append([m] + [DASH] * (len(head) - 1))
            continue
        e = d["episodes"]
        b = [x for x in e if x["ints"][0]["asp"] == 1]
        a = [x for x in e if x["ints"][0]["asp"] == 0]
        nb, na = len(b), len(a)

        def dt(x, key):
            return None if x[key] is None else (x[key] - x["ints"][0]["t"]) * DT

        gr = [dt(x, "grasped_at") for x in a]
        li = [dt(x, "lifted_at") for x in a]
        tc = [dt(x, "touched_at") for x in a]
        rows.append([
            m, nb, f"{sum(x['ints'][0]['ok'] for x in b)} из {nb}",
            num(med([x["ints"][0]["err"] for x in b]), 2, True),
            f"{sum(x['lifted_at'] is not None for x in b)} из {nb}",
            na,
            f"{sum(g is not None and abs(g) <= TOL for g in gr)} из {na}",
            f"{sum(v is not None and abs(v) <= TOL for v in li)} из {na}",
            f"{sum(v is not None for v in li)} из {na}",
            f"{sum(x['touched_at'] is not None and x['grasped_at'] is None for x in a)} из {na}",
            num(med(gr), 2, True), num(med(tc), 2, True),
            f"{sum(x['false_start'] for x in e)} из {len(e)}"])
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- D
def table_d():
    p("### Таблица D. Вмешательства")
    p()
    p("Подмена содержания (`mswap`, `_swap`) и стёртое намерение (`m1seen`, `_erase`).")
    p()
    head = ["модель", "подмена: эпизодов «оба в ожидаемый момент»", "подмена: намерений в момент",
            "стёрто: куб схвачен", "стёрто: сдвиг схвата > 5 см"]
    rows = []
    for m in TIME_MODELS:
        row = [m]
        d = load(m, "mswap", "_swap")
        if d is None:
            row += [DASH, DASH]
        else:
            e = d["episodes"]
            ints = [i for x in e for i in x["ints"]]
            row += [frac(sum(x["ok"] for x in e), len(e)), frac(sum(i["ok"] for i in ints), len(ints))]
        d = load(m, "m1seen", "_erase")
        if d is None:
            row += [DASH, DASH]
        else:
            e = d["episodes"]
            row += [f"{sum(x['grasped_at'] is not None for x in e)} из {len(e)}",
                    f"{sum(x['max_disp'] > 0.05 for x in e)} из {len(e)}"]
        rows.append(row)
    p(table(head, rows))
    p()
    p("Стёртое намерение на командах без времени (`muntimed`, `_erase`).")
    p()
    head = ["модель", "действий выполнено", "куб схвачен", "сдвиг схвата > 5 см", "движение после конца"]
    rows = []
    for m in ["skill_a", "tl2_a"]:
        d = load(m, "muntimed", "_erase")
        if d is None:
            rows.append([m] + [DASH] * 4)
            continue
        e = d["episodes"]
        n = len(e)
        ints = [i for x in e for i in x["ints"]]
        rows.append([m, f"{sum(i['done'] is not None for i in ints)} из {len(ints)}",
                     f"{sum(x['grasped_at'] is not None for x in e)} из {n}",
                     f"{sum(x['max_disp'] > 0.05 for x in e)} из {n}", f"{sum(x['post_move'] for x in e)} из {n}"])
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- E
def lead_stats(model, suite, end):
    d = load(model, suite, end)
    if d is None:
        return [DASH] * 7
    err = []
    for x in d["episodes"]:
        for i in x["ints"]:
            if i["asp"] != 0:
                continue
            if suite == "mlift":
                err.append(None if x["lifted_at"] is None else (x["lifted_at"] - i["t"]) * DT)
            else:
                err.append(i["err"])
    v = [z for z in err if z is not None]
    return [len(err), sum(abs(z) <= TOL for z in v), sum(abs(z) <= 0.05 + 1e-9 for z in v), len(v),
            num(med(v), 2, True), num(min(v), 2, True) if v else DASH, num(max(v), 2, True) if v else DASH]


def table_e():
    p("### Таблица E. «Выполнить к моменту» двумя способами")
    p()
    p("Только намерения «выполнить к моменту» (`asp == 0`). Для `mlift` ошибка — (куб поднят − момент), "
      "для остальных — `err` намерения; секунды.")
    p()
    cols = ["всего", "≤ 0,15 с", "≤ 0,05 с", "выполнено", "медиана", "мин", "макс"]
    head = ["модель", "набор", "файл"] + cols
    rows = []
    for m, s, end in [("time_a", "m1tap", "_lead20"), ("time_a", "m1pick", "_lead22"), ("time_a", "m1seen", "_lead55"),
                      ("time_a", "mlift", "_lead31"), ("tl2_a", "mlift", "_lead32")]:
        rows.append([m, s, "обычный"] + lead_stats(m, s, ""))
        rows.append([m, s, end] + lead_stats(m, s, end))
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- F
EV = OrderedDict([("tap", ["touched_at"]), ("pick", ["grasped_at", "placed_at"]), ("place", ["placed_at"]),
                  ("lift", ["lifted_at"])])


def dur_rows(eps, label):
    rows = []
    for act, keys in EV.items():
        for k in keys:
            sel = [x for x in eps if x["ints"][0]["name"] == act]
            v = [x[k] for x in sel if x[k] is not None]
            if not sel:
                continue
            if not v:
                rows.append([label, act, k, f"0 из {len(sel)}", DASH, DASH, DASH, DASH])
                continue
            mdn = float(np.median(v))
            rows.append([label, act, k, f"{len(v)} из {len(sel)}", num(mdn, 1), min(v), max(v),
                         pct(sum(abs(z - mdn) <= 3 for z in v), len(v))])
    return rows


def table_f():
    p("### Таблица F. Длительность действия по командам без времени")
    p()
    p("Шаг события от начала эпизода (шаг 0,05 с). «Эпизодов» — с событием из всех эпизодов с этим действием.")
    p()
    head = ["источник", "действие", "событие", "эпизодов", "медиана, шагов", "мин", "макс", "в пределах ±3 шагов от медианы"]
    files = sorted(glob.glob(os.path.join(HERE, "data", "raw_mskill", "results_*.json")))
    rows = []
    if not files:
        missing.append("data/raw_mskill/results_*.json")
    else:
        eps = [x for f in files for x in json.load(open(f)) if x.get("kept")]
        rows += dur_rows(eps, "решатель (демонстрации)")
    for m in MODELS:
        d = load(m, "muntimed")
        if d is not None:
            rows += dur_rows(d["episodes"], m)
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- G
def ep_key(x):
    parts = []
    for i in x["ints"]:
        s = i["name"] + ("+put" if i.get("cont") else "") + (" к" if i["asp"] == 0 else " нач")
        if not i["timed"]:
            s += " (сейчас)"
        parts.append(s)
    return " → ".join(parts)


def table_g():
    p("### Таблица G. Пары действий в m2held и mc2held")
    p()
    p("Ключ — намерения по порядку: «к» — выполнить к моменту, «нач» — начать в момент, «+put» — «…и поставь». "
      "Ячейка — эпизодов «все в момент» из эпизодов с этим ключом.")
    p()
    head = ["набор", "ключ", "эпизодов"] + TIME_MODELS
    rows = []
    for s in ["m2held", "mc2held"]:
        per = {}
        for m in TIME_MODELS:
            d = load(m, s)
            if d is None:
                continue
            c = {}
            for x in d["episodes"]:
                k = ep_key(x)
                n, ok = c.get(k, (0, 0))
                c[k] = (n + 1, ok + bool(x["ok"]))
            per[m] = c
        if not per:
            continue
        ref = per[next(iter(per))]
        for k, (n, _) in sorted(ref.items(), key=lambda kv: (-kv[1][0], kv[0])):
            if n < 5:
                continue
            row = [s, k, n]
            for m in TIME_MODELS:
                if m not in per or k not in per[m]:
                    row.append(DASH)
                else:
                    nm, ok = per[m][k]
                    row.append(f"{ok} из {nm}")
            rows.append(row)
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- H
def table_h():
    p("### Таблица H. Потеря в конце обучения и объём обучения")
    p()
    head = ["модель", "последний шаг в журнале", "средняя потеря (5 последних записей)", "обучаемых параметров, млн",
            "всего параметров, млн", "виды эпизодов"]
    rows = []
    for m in ["skill_a", "time_a", "tlora_a", "time_h", "tl2_a"]:
        f = os.path.join(HERE, "logs", f"train_{m}.log")
        if not os.path.exists(f):
            missing.append(f"logs/train_{m}.log")
            rows.append([m] + [DASH] * 5)
            continue
        steps, loss, par, kinds = [], [], None, DASH
        for line in open(f, errors="replace"):
            r = re.search(r"шаг\s+(\d+)/(\d+)\s+потеря\s+([0-9.eE+-]+)", line)
            if r:
                steps.append(int(r.group(1)))
                loss.append(float(r.group(3)))
            r = re.search(r"обучаемых параметров\s+([0-9.]+)\s+млн из\s+([0-9.]+)\s+млн", line)
            if r:
                par = (r.group(1), r.group(2))
            if line.startswith("виды эпизодов:"):
                kinds = line.strip().replace("|", "\\|")
        rows.append([m, f"{steps[-1]}" if steps else DASH, num(float(np.mean(loss[-5:])), 4) if loss else DASH,
                     num(float(par[0])) if par else DASH, num(float(par[1])) if par else DASH, kinds])
    p(table(head, rows))
    p()


# ---------------------------------------------------------------- I
def table_i():
    p("### Таблица I. «Схватил и сразу понёс» (m2held)")
    p()
    p("Пары «схвати к t₁ и поставь к t₂» в одной команде (оба намерения со временем, «выполнить к моменту»); "
      "сбой — куб на диске раньше срока второго намерения больше чем на 1 с.")
    p()
    rows = []
    for m in TIME_MODELS:
        d = load(m, "m2held")
        if d is None:
            rows.append([m, DASH, DASH])
            continue
        n = bad = 0
        for x in d["episodes"]:
            it = x["ints"]
            if x["type"] != "double" or len(it) != 2:
                continue
            a, b = it
            if a["name"] == "pick" and b["name"] == "place" and a["asp"] == 0 and b["asp"] == 0 and a["timed"] and b["timed"]:
                n += 1
                bad += x["placed_at"] is not None and (x["placed_at"] - b["t"]) * DT < -1.0
        rows.append([m, n, frac(bad, n)])
    p(table(["модель", "таких эпизодов", "сбоев"], rows))
    p()


# ---------------------------------------------------------------- J
def table_j():
    p("### Таблица J. Отложенное действие: надстройка без примеров «нажми» со временем")
    p()
    p("`time_a`, `tlora_a` — в обучении «нажми» со временем было; `time_h`, `tlora_h` — не было "
      "(`--no_timed tap`). `time_*` — только чтение линии времени, `tlora_*` — то же и адаптеры.")
    p()
    models = ["time_a", "time_h", "tlora_a", "tlora_h"]
    p("Эпизодов, где все намерения в момент.")
    p()
    rows = []
    for s in ["muntimed", "m1seen", "m1pick", "m1tap", "mlift"]:
        row = [s]
        for m in models:
            d = load(m, s)
            if d is None:
                row.append(DASH)
            else:
                e = d["episodes"]
                row.append(frac(sum(x["ok"] for x in e), len(e)))
        rows.append(row)
    p(table(["набор"] + models, rows))
    p()
    p("По видам намерения (`ints[0].asp`): 1 — «начать в момент», 0 — «выполнить к моменту». "
      "«Тронулся в момент» — |`moment` − t| ≤ 0,15 с (только для «начать»); медиана (`moment` − t) — по эпизодам, "
      "где `moment` есть; «действие выполнено» — нажатие (`m1tap`) или подъём (`mlift`). "
      "`moment` у «начать» — шаг, когда робот тронулся (−2 — сразу в начале эпизода), у «к моменту» — шаг, "
      "когда действие выполнено (`sim.py`).")
    p()
    head = ["набор", "вид", "модель", "эпизодов", "тронулся в момент", "медиана (moment − t), с",
            "действие выполнено", "куб схвачен", "фальстарт", "сдвиг схвата > 5 см"]
    rows = []
    for s, key in [("m1tap", "touched_at"), ("mlift", "lifted_at")]:
        for asp, vid in [(1, "начать"), (0, "к моменту")]:
            for m in models:
                d = load(m, s)
                if d is None:
                    rows.append([s, vid, m] + [DASH] * 7)
                    continue
                e = [x for x in d["episodes"] if x["ints"][0]["asp"] == asp]
                n = len(e)
                mv = [(x["ints"][0]["moment"] - x["ints"][0]["t"]) * DT for x in e
                      if x["ints"][0].get("moment") is not None]
                started = DASH if asp != 1 else f"{sum(abs(v) <= TOL for v in mv)} из {n}"
                rows.append([s, vid, m, n, started, num(med(mv), 2, True),
                             f"{sum(x[key] is not None for x in e)} из {n}",
                             f"{sum(x['grasped_at'] is not None for x in e)} из {n}",
                             f"{sum(bool(x['ints'][0]['false_start']) for x in e)} из {n}",
                             f"{sum(x['max_disp'] > 0.05 for x in e)} из {n}"])
    p(table(head, rows))
    p()


def main():
    for t in (table_a, table_b, table_c, table_d, table_e, table_f, table_g, table_h, table_i, table_j):
        t()
    p("### Отсутствующие файлы")
    p()
    if missing:
        for m in missing:
            p(f"- `{m}`")
    else:
        p("нет")


if __name__ == "__main__":
    main()
