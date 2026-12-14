"""Record a few closed-loop episodes of the trained variants and build viz.html (self-contained page).

Usage (from this folder):  python viz.py
Every checkpoint that is missing in runs/ is skipped, so the page can be rebuilt as new variants finish.
"""
import glob, json, os
import torch
import tl

dev = "cuda"


def ru(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def make_task(role, anchor, hold, N, M, home, btn, t_red, t_blue, dt):
    torch.manual_seed(0)
    tk = tl.sample_tasks(1, dev, split="train", role=role, anchor=anchor, hold=hold, N=(N, N), M=(M, M), dt=(dt, dt))
    tk["home"][:] = torch.tensor(home, dtype=tl.F64, device=dev)
    tk["btn"][:] = torch.tensor(btn, dtype=tl.F64, device=dev)
    tk["t_red"][:], tk["t_blue"][:] = t_red, t_blue
    tl.finish(tk)
    return tk


def instruction(tk):
    nums = [ru(v, 0) if abs(v - round(v)) < 1e-6 else ru(v, 1) for v in tk["nvals"][0].tolist()]
    out, k = [], 0
    for i in tk["ins"][0].tolist():
        if i == 0:
            break
        w = tl.WORDS[i]
        if w == "NUM":
            w, k = nums[k], k + 1
        out.append(w)
    return " ".join(out)


# aggregate numbers of the full checks, to put next to the single example episode
AGG = {}
for f in sorted(glob.glob("results/*.json")):
    tag, suites = os.path.basename(f)[:-5].split("__", 1)
    if suites != "binding":
        for suite, m in json.load(open(f)).items():
            AGG[(suite, tag)] = m


def agg_text(suite, tag, keys):
    m = AGG.get((suite, tag))
    if not m:
        return "полная проверка этого варианта ещё не посчитана"
    names = {"start": "старт", "hit": "касание", "release": "отпускание"}
    parts = [f"{names[k]} в допуске {ru(100 * m[k]['within'], 1)} %" for k in keys if k in m]
    s = f"Полная проверка, {tl.SUITES[suite][1]} эпизодов: " + ", ".join(parts)
    if suite.startswith("wait"):
        s += f"; уползание с места в {ru(100 * m['premature_wait'], 0)} % эпизодов"
    return s


def run_one(tk, ckpt, **kw):
    torch.manual_seed(1)
    model = None if ckpt is None else tl.load(ckpt)
    return tl.rollout(tk, model, record=True, **kw)


def describe(kind, tk, r):
    """Outcome of the example episode in words. Returns list of [ok, text]."""
    dt = tk["dt"][0].item()
    tol = 2 * dt + 0.05
    t1, M = tk["t1"][0].item(), tk["M"][0].item()
    fm, tc, lv, con = r["first_move"][0].item(), r["t_c"][0].item(), r["leave"][0].item(), bool(r["con"][0])
    out = []

    def when(e, what):
        if abs(e) < 0.005:
            return f"{what} точно в момент"
        return f"{what} на {ru(abs(e))} с {'позже' if e > 0 else 'раньше'} момента"
    if kind == "hit":
        if con:
            e = tc - t1
            out.append([abs(e) <= tol, when(e, "касание")])
        else:
            out.append([False, "кнопки не коснулся"])
    else:
        if fm == fm:
            e = fm - t1
            out.append([abs(e) <= tol, when(e, "старт")])
        else:
            out.append([False, "с места не тронулся"])
        if kind == "hold":
            if con and lv == lv:
                e = lv - (tc + M)
                out.append([abs(e) <= tol, when(e, "отпускание")])
            else:
                out.append([False, "кнопку не отпустил" if con else "до кнопки не дошёл"])
        if kind == "long":
            dr = r["disp_wait"][0].item()
            out.append([dr <= 0.03, f"за время ожидания сместился на {ru(dr)}" if dr > 0.005 else "за время ожидания не сдвинулся"])
            out.append([None, f"обращений к модели: {int(r['ndec'][0].item())}"])
    return out


def scenario(sid, title, gloss, kind, tk, runs, suite, keys, ds, speed):
    dt = tk["dt"][0].item()
    sc = dict(id=sid, title=title, gloss=gloss, kind=kind, instruction=instruction(tk),
              home=[round(v, 4) for v in tk["home"][0].tolist()], btn=[round(v, 4) for v in tk["btn"][0].tolist()],
              d=round(tk["d"][0].item(), 4), step=dt * ds, speed=speed, tol=round(2 * dt + 0.05, 3),
              anchor=int(tk["anchor"][0]), t_red=tk["t_red"][0].item(), t_blue=tk["t_blue"][0].item(),
              ta=tk["ta"][0].item(), t1=tk["t1"][0].item(), M=tk["M"][0].item() if bool(tk["hold"][0]) else None,
              runs=[])
    for key, name, ckpt, tag, kw in runs:
        if ckpt is not None and not os.path.exists(f"runs/{ckpt}.pt"):
            continue
        r = run_one(tk, ckpt, **kw)
        t, p, sl = r["rec"]
        xy = p[::ds, 0]
        sc["runs"].append(dict(
            key=key, name=name, x=[round(v, 4) for v in xy[:, 0].tolist()], y=[round(v, 4) for v in xy[:, 1].tolist()],
            sleep="".join("1" if v else "0" for v in sl[::ds, 0].tolist()),
            t_c=r["t_c"][0].item() if bool(r["con"][0]) else None,
            outcome=describe(kind, tk, r), agg=agg_text(suite, tag, keys)))
        sc["tmax"] = round(float(t[-1, 0]), 2)
        print(sid, key, sc["runs"][-1]["outcome"], flush=True)
    return sc


BASE = [("oracle", "Эталон (скрипт)", None, "oracle", {}),
        ("ours", "Наш: время у каждого действия", "ours", "ours", {}),
        ("chunk", "Одно значение времени на чанк", "chunk", "chunk", {}),
        ("raw", "Число и прошедшее время порознь", "raw", "raw", {}),
        ("ext", "Внешний таймер", "ext", "ext_fire", dict(replan_on_fire=True)),
        ("none", "Без времени", "none", "none", {})]
LONG = [("oracle", "Эталон (скрипт)", None, "oracle", {}),
        ("ours", "Первая версия, без сна", "ours", "ours", {}),
        ("v1sleep", "Первая версия, сон по догадке", "ours", "ours_sleep", dict(use_sleep=True)),
        ("v2sleep", "Вторая версия, сон по линии времени", "sat", "sat_sleep", dict(use_sleep=True)),
        ("v2awake", "Вторая версия, без сна", "sat", "sat", {})]

scs = [
    scenario("hit", "Коснуться точно в момент", "Коснуться кнопки ровно через 8 секунд: выехать надо заранее, с поправкой "
             "на расстояние.", "hit",
             make_task(tl.HIT, 0, False, 8.0, 1.0, (0.16, 0.22), (0.82, 0.74), 30.0, 30.0, 0.1), BASE, "hit_only", ["hit"], 1, 1),
    scenario("hold", "После лампы: подождать, нажать, удержать", "Момент отсчитывается от события (загорелась красная "
             "лампа), удержание — от фактического касания. Синяя лампа — помеха.", "hold",
             make_task(tl.START, 1, True, 5.0, 6.0, (0.2, 0.72), (0.74, 0.3), 4.0, 10.5, 0.1), BASE, "seen",
             ["start", "release"], 1, 2),
    scenario("long", "Ждать 10 минут", "Обучение было на интервалах до 1 минуты. Здесь надо простоять 600 секунд и "
             "поехать вовремя.", "long",
             make_task(tl.START, 0, False, 600.0, 1.0, (0.2, 0.25), (0.75, 0.7), 30.0, 30.0, 0.1), LONG, "wait_600",
             ["start", "hit"], 5, 60),
]
html = open("viz_template.html", encoding="utf-8").read().replace("/*DATA*/null", json.dumps(dict(scenarios=scs), ensure_ascii=False))
open("viz.html", "w", encoding="utf-8").write(html)
print("viz.html", len(html) // 1024, "KB")
