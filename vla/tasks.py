"""Задания шага 1б этапа 1: эпизоды со списком команд и намерений (наборы с префиксом m).

Только numpy и стандартная библиотека: файл импортируется из двух окружений.

Эпизод — сцена с двумя лампами и список команд; команда приходит на своём шаге (`at`) и содержит одно или два
намерения. Намерение: действие (place — куб на красном диске, pick — куб схвачен, tap — закрытый схват коснулся
верхней грани куба, lift — куб поднят), вид (ACC — к моменту t* действие выполнено, BEG — в момент t* робот
трогается), якорь («сейчас» — приход команды, или загорание названной лампы) и длительность. Команда без времени —
намерение «начать сейчас».

Расписание скриптового решателя: намерения исполняются в порядке моментов. К намерению вида ACC робот начинает
готовиться за PREP шагов до момента (или сразу, как намерение стало известно, если времени меньше), до этого стоит.
Намерение вида BEG — стоит до момента. Эпизоды, где действия наложились бы, не строятся (feasible).

    make_spec_m(suite, i) -> описание эпизода
"""
import numpy as np

import cmds
from cmds import ACC, BEG, make_cmd, norm
from common import DT, EVENTS, FORMS_LAMP, FORMS_NOW, HOLES, LAMP_STEPS, TEMPLATES2, fmt_n, in_hole, make_spec2

# За сколько шагов до момента решатель начинает готовиться к намерению вида ACC и какой наименьший запас нужен,
# если намерение стало известно позже (подобрано по калибровке: sim.py calib2).
PREP = dict(place=100, pick=60, tap=60, lift=60)
NOTICE = dict(place=85, pick=45, tap=45, lift=45)
# Через сколько шагов после момента действие заведомо закончено: (действие, вид, есть ли продолжение «…и поставь»)
POST = {("place", ACC, False): 40, ("place", BEG, False): 130, ("pick", ACC, False): 12, ("pick", ACC, True): 100,
        ("pick", BEG, False): 60, ("pick", BEG, True): 150, ("tap", ACC, False): 30, ("tap", BEG, False): 80,
        ("lift", BEG, False): 90, ("lift", ACC, False): 40}
GAP = 20                    # наименьшая пауза между концом одного действия и началом подготовки к следующему
PREP_MAX = max(PREP.values())

# Формулировки действий для эпизодов робота: шире, чем группа train в cmds.py. Генератор действий текста команды
# не видит (только очищенный текст и содержание записей), поэтому формулировок можно дать больше; формулировки
# отложенных групп (dev, test, test2, test3) сюда не входят — глаголы подобраны другие, совпадения отбрасываются.
ROBOT_ACTS = dict(
    place=("put the blue cube on the red disc", "place the blue cube on the red disc",
           "move the blue cube to the red disc", "move the blue cube from the green disc to the red disc",
           "carry the blue cube to the red disc", "shift the blue cube onto the red disc",
           "relocate the blue cube to the red disc", "position the blue cube on the red disc",
           "deliver the blue cube to the red disc", "put the blue cube down on the red disc",
           "leave the blue cube on the red disc"),
    place_it=("put it on the red disc", "place it on the red disc", "move it to the red disc",
              "carry it to the red disc", "shift it onto the red disc", "relocate it to the red disc",
              "position it on the red disc", "deliver it to the red disc", "put it down on the red disc",
              "leave it on the red disc"),
    pick=("pick up the blue cube", "grab the blue cube", "grasp the blue cube", "pick the blue cube up",
          "grip the blue cube", "catch the blue cube", "snatch the blue cube", "get the blue cube"),
    tap=("tap the blue cube", "press down on the blue cube", "touch the top of the blue cube",
         "press the top of the blue cube", "press on the blue cube", "touch the blue cube from above",
         "pat the blue cube", "bump the top of the blue cube", "press the blue cube from above"),
    lift=("lift the blue cube", "raise the blue cube", "hold the blue cube up", "lift the blue cube high",
          "raise the blue cube above the table", "hold the blue cube above the table"),
)
_HELD_ACTS = {p for g in cmds.ACTIONS.values() for s in cmds.SPLITS[1:] for p in g.get(s, ())}
ROBOT_ACTS = {k: tuple(p for p in v if p not in _HELD_ACTS) for k, v in ROBOT_ACTS.items()}
HELD_SPLITS = ("dev", "test", "test2")          # отложенные группы шаблонов и формулировок для проверок на роботе

# Наборы. types — доли видов эпизода: untimed (команда без времени), single (одно намерение), double (одна команда,
# два намерения), twocmd (две команды в разное время). held — какие части команды брать из отложенных групп.
# long — одно из ожиданий около 10 минут. swap — «нажми и поставь», оба вида ACC, исполнимо в обоих порядках.
_MIX = dict(untimed=0.30, single=0.30, double=0.22, twocmd=0.18)
MSUITES = {
    "mtrain": dict(types=_MIX),
    "mseen": dict(types=_MIX),
    "mheld": dict(types=_MIX, held=("tpl",)),
    "m2seen": dict(types=dict(double=1.0)),
    "m2held": dict(types=dict(double=1.0), held=("tpl",)),
    "mc2seen": dict(types=dict(twocmd=1.0)),
    "mc2held": dict(types=dict(twocmd=1.0), held=("tpl",)),
    "m2w600": dict(types=dict(double=1.0), held=("tpl",), long=True),
    "mc2w600": dict(types=dict(twocmd=1.0), held=("tpl",), long=True),
    "mact": dict(types=dict(untimed=0.25, single=0.40, double=0.35), held=("act",)),
    "mact3": dict(types=dict(untimed=0.25, single=0.40, double=0.35), held=("act",), split="test3"),
    "mheld3": dict(types=dict(single=0.5, double=0.5), held=("tpl",), split="test3"),
    "mswap": dict(types=dict(double=1.0), swap=True, slack=60),
    "mshift": dict(types=dict(double=0.6, twocmd=0.4), slack=60),
    "muntimed": dict(types=dict(untimed=1.0)),
    "mlift": dict(types=dict(single=1.0), lift=True),       # «подними куб» со временем: в обучении такого нет (шаг 1в)
    # категория 1 по новому соглашению: те же сцены, числа и тексты, что в dseen, dheld, dw600
    "m1seen": dict(old="dseen"), "m1held": dict(old="dheld"), "m1w600": dict(old="dw600"),
    "m1holes": dict(old="dholes"), "m1x2": dict(old="dx2"),
    # шаг 1в: демонстрации для «умения» — только команды без времени (новые наборы добавлять в конец: от места зависит зерно)
    "mskill": dict(types=dict(untimed=1.0)),
    # шаг 1в: одно намерение со временем, действие задано (проверка переноса времени на действие, отложенное в обучении)
    "m1tap": dict(types=dict(single=1.0), fname="tap"),
    "m1pick": dict(types=dict(single=1.0), fname="pick"),
}
MSEED = {k: 300_000_000 + j * 1_000_000 for j, k in enumerate(MSUITES)}


def _robot_q(rng, lo=4.0, hi=60.0):
    while True:
        v = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 1)
        if not in_hole(v):
            return f"{fmt_n(v)} seconds", v


def _long_q(rng):
    v = round(float(rng.uniform(570.0, 630.0)), 1)
    return f"{fmt_n(v)} seconds", v


def flatten(cmd_list, lamps):
    """Намерения всех команд одним списком с моментами в шагах. None — событие названо после того, как случилось."""
    out = []
    for ci, c in enumerate(cmd_list):
        for k, it in enumerate(c["ints"]):
            if it["anchor"] == "now":
                known = c["at"]
            else:
                known = lamps[it["anchor"]]
                if known < c["at"] + 10:
                    return None
            timed = it["sec"] is not None
            out.append(dict(cmd=ci, k=k, name=it["name"], asp=it["asp"], anchor=it["anchor"], timed=timed,
                            sec=it["sec"] or 0.0, known=known, t=known + int(round((it["sec"] or 0.0) / DT)),
                            cont=bool(it.get("cont")), act=it["act"]))
    return out


def feasible(ints, slack=0):
    """Расписание: намерения по порядку моментов с началом подготовки s и запасом post; None, если не исполнимо."""
    sched = sorted(ints, key=lambda x: x["t"])
    prev_end, holding, placed = -10**9, False, False
    for it in sched:
        name, asp = it["name"], it["asp"]
        if name == "place" and placed or name in ("pick", "lift") and (holding or placed) or name == "tap" and holding:
            return None
        p = PREP[name] if asp == ACC and it["timed"] else 0
        s = max(it["known"], it["t"] - p)
        if asp == ACC and it["timed"] and it["t"] - it["known"] < NOTICE[name] + slack:
            return None
        if s < prev_end + GAP + slack:
            return None
        post = POST[(name, asp, it["cont"])]
        it.update(s=s, post=post)
        prev_end = it["t"] + post
        holding = name in ("pick", "lift") and not it["cont"] or holding and name != "place"
        placed = placed or name == "place" or it["cont"]
    return sched


def _cmd(rng, at, kind, split, held, qfun, fname=None, lift=False, acts=ROBOT_ACTS):
    """Команда из грамматики cmds.py в виде, нужном эпизоду: текст, очищенный текст, намерения с фразами."""
    c = make_cmd(rng, split, held, kind, lift=lift, fname=fname, acts=acts, qfun=qfun)
    t, ints = c["text"], []
    for it in c["ints"]:
        ints.append(dict(name="place" if it["name"] == "place_it" else it["name"], asp=it["asp"],
                         anchor="now" if it["now"] else it["color"], sec=it["sec"] if it["q"] else None,
                         act=norm(t[it["act"][0]:it["act"][1]]), ev=None if it["now"] else t[it["ev"][0]:it["ev"][1]],
                         cont=bool(c["rest"]) and it["name"] == "pick"))
    return dict(at=at, text=t, clean=c["clean"], ints=ints, tpl=c["tpl"], kind=c["kind"], cross=bool(c["cross"]),
                rest=[norm(t[a:b]) for a, b in c["rest"]])


def _from_old(suite, i):
    """Эпизод категории 1 из прежнего набора d*: та же сцена, число, якорь и текст; вид намерения — по новому
    соглашению («wait N seconds, then …» — начать в момент, обстоятельство времени — выполнить к моменту)."""
    o = make_spec2(MSUITES[suite]["old"], i)
    t = TEMPLATES2[o["template"]]
    asp = (ACC, BEG, ACC, BEG)[t["form"]]
    act = ("move the blue cube from the green disc to the red disc", "put the blue cube on the red disc",
           "place the blue cube on the red disc", "move the blue cube to the red disc")[t["form"]]
    assert act in o["instruction"].lower(), o["instruction"]
    assert (FORMS_NOW if o["anchor"] == "now" else FORMS_LAMP)[t["form"]].lower().split("{")[0] in o["instruction"].lower()
    ev = None if o["anchor"] == "now" else EVENTS[t["event"]].format(c=o["anchor"])
    c = dict(at=0, text=o["instruction"], clean=act, tpl=f"old{t['form']}", kind="single", cross=False, rest=[],
             ints=[dict(name="place", asp=asp, anchor=o["anchor"], sec=o["n"], act=act, ev=ev, cont=False)])
    return dict(seed=o["seed"], lamp_g=o["lamp_g"], lamp_y=o["lamp_y"], green_left=o["green_left"], cmds=[c],
                type="single", old_held=bool(o["held"]))


def make_spec_m(suite, i):
    cfg = MSUITES[suite]
    seed = MSEED[suite] + i
    if "old" in cfg:
        sp = _from_old(suite, i)
        lamps = dict(green=sp["lamp_g"], yellow=sp["lamp_y"])
        ints = flatten(sp["cmds"], lamps)
        sched = feasible(ints)
        if sched is None:               # прежние наборы строились без проверки расписания: исполнять как есть
            sched = sorted(ints, key=lambda x: x["t"])
            for it in sched:
                p = PREP[it["name"]] if it["asp"] == ACC else 0
                it.update(s=max(it["known"], it["t"] - p), post=POST[(it["name"], it["asp"], it["cont"])])
    else:
        r0 = np.random.default_rng(seed)
        names = list(cfg["types"])
        typ = names[int(r0.choice(len(names), p=np.array([cfg["types"][k] for k in names])))]
        held = cfg.get("held", ())
        long_ = cfg.get("long", False)
        for attempt in range(100000):
            rng = np.random.default_rng([seed, attempt])
            split = cfg.get("split") or (HELD_SPLITS[int(rng.integers(len(HELD_SPLITS)))] if held else "train")
            lamps = dict(green=int(rng.integers(LAMP_STEPS[0], LAMP_STEPS[1] + 1)),
                         yellow=int(rng.integers(LAMP_STEPS[0], LAMP_STEPS[1] + 1)))
            which = int(rng.integers(2))                # при long: какое из двух ожиданий длинное
            qn = [0]

            def qfun(r, long_=long_, which=which, qn=qn):
                qn[0] += 1
                return _long_q(r) if long_ and (qn[0] - 1) % 2 == which else _robot_q(r)
            if typ == "untimed":
                cl = [_cmd(rng, 0, "untimed", split, held, qfun)]
            elif typ == "single":
                cl = [_cmd(rng, 0, "single", split, held, qfun, lift=cfg.get("lift", False), fname=cfg.get("fname"))]
            elif typ == "double":
                cl = [_cmd(rng, 0, "double", split, held, qfun)]
                if cfg.get("swap") and not ({x["name"] for x in cl[0]["ints"]} == {"tap", "place"}
                                            and all(x["asp"] == ACC for x in cl[0]["ints"])):
                    continue
            else:                                       # две команды: одна про постановку, другая «нажми»
                first = ("tap", ("place", "pick")[int(rng.integers(2))])
                if rng.random() < 0.5:
                    first = first[::-1]
                c1 = _cmd(rng, 0, "single", split, held, qfun, fname=first[0])
                k2 = "untimed" if rng.random() < 0.4 else "single"
                c2 = _cmd(rng, 0, k2, split, held, qfun, fname=first[1])
                i1 = flatten([c1], lamps)
                s1 = None if i1 is None else feasible(i1)
                if s1 is None or s1[0]["s"] < 60:
                    continue
                c2["at"] = int(rng.integers(20, s1[0]["s"] - 20))    # вторая команда приходит во время ожидания
                cl = [c1, c2]
            ints = flatten(cl, lamps)
            sched = None if ints is None else feasible(ints, cfg.get("slack", 0))
            if sched is None:
                continue
            if cfg.get("swap"):                         # то же расписание с переставленным содержанием
                sw = [dict(x) for x in ints]
                sw[0]["name"], sw[1]["name"] = sw[1]["name"], sw[0]["name"]
                if feasible(sw, cfg.get("slack", 0)) is None:
                    continue
            break
        else:
            raise RuntimeError(f"не удалось построить эпизод {suite} {i}")
        sp = dict(seed=seed, lamp_g=lamps["green"], lamp_y=lamps["yellow"], green_left=bool(r0.integers(2)), cmds=cl,
                  type=typ)
    sp.update(suite=suite, index=i, multi=True, dual=True, sched=sched, held=bool(cfg.get("held")),
              instruction=" | ".join(c["text"] for c in sp["cmds"]),
              # для совместимости со старым кодом симулятора (окно успеха MIKASA не используется)
              signal_step=0, delay_steps=100, n=0.0, anchor="now")
    return sp


def end_step(spec):
    """Шаг, после которого задание заведомо закончено."""
    return max(it["t"] + it["post"] for it in spec["sched"])


if __name__ == "__main__":
    for suite in MSUITES:
        n, types, lens = 40, {}, []
        for i in range(n):
            sp = make_spec_m(suite, i)
            types[sp["type"]] = types.get(sp["type"], 0) + 1
            lens.append(end_step(sp))
        print(f"{suite:8s} {types} длина эпизода, шагов: медиана {int(np.median(lens))}, наибольшая {max(lens)}")
    for i in range(12):
        sp = make_spec_m("mtrain", i)
        print(f"[{sp['type']}] лампы {sp['lamp_g']}/{sp['lamp_y']}")
        for c in sp["cmds"]:
            print(f"    шаг {c['at']:4d}: {c['text']}   -> {c['clean']}")
        for it in sp["sched"]:
            print(f"        {it['name']:5s} {('ACC', 'BEG')[it['asp']]} якорь {it['anchor']:6s} известно {it['known']:4d} "
                  f"подготовка с {it['s']:4d} момент {it['t']:4d} {'(без времени)' if not it['timed'] else ''} «{it['act']}»")
    print("формулировок действий для робота:", {k: len(v) for k, v in ROBOT_ACTS.items()})
