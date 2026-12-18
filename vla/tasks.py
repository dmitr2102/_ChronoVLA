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

Этап 2, шаг 2а (удержание и повтор). У намерения появляются производные записи расписания, момент которых
зависит от исполнения и до эпизода известен только примерно (est=True; точные значения решатель и подсчёт берут из
событий эпизода):
  * удержание: намерение вида END («закончить к моменту») — состояние, созданное действием (куб поднят; схват давит
    на куб), кончается через sec секунд после своего события own («lifted» или «touch»);
  * повтор: цепочка намерений «нажми к моменту» t_i = t_1 + i·P, где t_1 — первое своё касание.

    make_spec_m(suite, i) -> описание эпизода
"""
import numpy as np

import cmds
from cmds import ACC, BEG, END, count_text, make_cmd, norm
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
# Этап 2. Примерное время от начала действия до своего события (шагов): по нему строится примерное расписание.
OWN_LAG = {("tap", ACC): 0, ("tap", BEG): 19, ("lift", ACC): 9, ("lift", BEG): 31}
END_LEAD = dict(lift=14, tap=3)     # за сколько шагов до конца удержания решатель начинает заканчивать (примерно)
END_POST = dict(lift=50, tap=30)    # через сколько шагов после конца удержания действие заведомо закончено
CHAIN_LEAD, CHAIN_POST = 12, 30     # повтор: начало спуска до момента касания (примерно) и конец отхода после него
HOLD_SEC, PERIOD_SEC, REPS = (2.0, 30.0), (2.0, 10.0), (2, 5)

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
    # этап 2, шаг 2а: удержание (категория 2) и повтор (категория 3). Виды эпизода: liftT — «подними куб» со временем
    # (теперь с примерами), hold — «подними и держи N с» / «нажми и держи N с», repeat — «нажимай каждые P с, K раз».
    "m3train": dict(types=dict(liftT=0.14, hold=0.50, repeat=0.36)),
    "m3seen": dict(types=dict(liftT=0.14, hold=0.50, repeat=0.36)),
    "mhold": dict(types=dict(hold=1.0), dur=True),                                     # удержание с длительностью, знакомые шаблоны
    "mholdh": dict(types=dict(hold=1.0), dur=True, held=("tpl", "act"), split="test4"),     # отложенные шаблоны и формулировки
    "mrep": dict(types=dict(repeat=1.0)),
    "mreph": dict(types=dict(repeat=1.0), held=("tpl", "act"), split="test4"),
    "mholdw": dict(types=dict(hold=1.0), dur=True, held=("tpl", "act"), split="test4", long=True, start="untimed"),   # удержание 10 минут
    "mrepw": dict(types=dict(repeat=1.0), held=("tpl", "act"), split="test4", long=True, start="untimed"),          # период 2 минуты
    "mreplamp": dict(types=dict(repeat=1.0), start="lamp"),           # повтор с началом от лампы: такого сочетания в обучении нет
    # вторая итоговая группа шаблонов (test5): test4 просмотрена при доводке планировщика
    "mholdh5": dict(types=dict(hold=1.0), dur=True, held=("tpl", "act"), split="test5"),
    "mreph5": dict(types=dict(repeat=1.0), held=("tpl", "act"), split="test5"),
    # отложены только шаблоны (как m2held на этапе 1): формулировки действия — из обучения; по ним считается критерий
    "mholdt5": dict(types=dict(hold=1.0), dur=True, held=("tpl",), split="test5"),
    "mrept5": dict(types=dict(repeat=1.0), held=("tpl",), split="test5"),
    # масштаб без смены формулировок действия: удержание около 10 минут, период около 2 минут
    "mholdw5": dict(types=dict(hold=1.0), dur=True, held=("tpl",), split="test5", long=True, start="untimed"),
    "mrepw5": dict(types=dict(repeat=1.0), held=("tpl",), split="test5", long=True, start="untimed"),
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
    """Намерения всех команд одним списком с моментами в шагах. None — событие названо после того, как случилось.
    Удержание и повтор (этап 2) добавляют производные записи с примерным моментом (est=True)."""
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
            base = dict(cmd=ci, k=k, name=it["name"], asp=it["asp"], anchor=it["anchor"], timed=timed,
                        sec=it["sec"] or 0.0, known=known, t=known + int(round((it["sec"] or 0.0) / DT)),
                        cont=bool(it.get("cont")), act=it["act"])
            out.append(base)
            if not (it.get("hold") or it.get("reps")):
                continue
            ref = len(out) - 1
            own_t = base["t"] + OWN_LAG[(it["name"], it["asp"] if timed else BEG)]      # примерный шаг своего события
            if it.get("hold"):
                base["hold"] = True
                if it.get("end_sec") is not None:
                    out.append(dict(cmd=ci, k=k, name=it["name"], asp=END, anchor="own", own=it["own"], ref=ref, timed=True,
                                    sec=it["end_sec"], known=own_t, t=own_t + int(round(it["end_sec"] / DT)), cont=False,
                                    act=it["act"], est=True))
            else:
                base.update(reps=it["reps"], period=it["every_sec"])
                per = int(round(it["every_sec"] / DT))
                for i in range(1, it["reps"]):
                    out.append(dict(cmd=ci, k=k, name=it["name"], asp=ACC, anchor="chain", own=it["own"], ref=ref, rep=i,
                                    timed=True, sec=round(i * it["every_sec"], 6), known=own_t + (i - 1) * per,
                                    t=own_t + i * per, cont=False, act=it["act"], est=True))
    return out


def feasible(ints, slack=0):
    """Расписание: намерения по порядку моментов с началом подготовки s и запасом post; None, если не исполнимо."""
    sched = sorted(ints, key=lambda x: x["t"])
    prev_end, holding, placed = -10**9, False, False
    for it in sched:
        name, asp = it["name"], it["asp"]
        if it.get("est"):               # производная запись (конец удержания, звено повтора): робот уже на месте
            lead, post = (END_LEAD[name], END_POST[name]) if asp == END else (CHAIN_LEAD, CHAIN_POST)
            if asp == ACC and it["t"] - lead < prev_end - CHAIN_POST + 16:
                return None             # период короче, чем отход после нажатия и новый спуск
            it.update(s=it["t"] - lead, post=post)
            prev_end = it["t"] + post
            holding = holding and not (asp == END and name == "lift")
            continue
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


def _cmd(rng, at, kind, split, held, qfun, fname=None, lift=False, acts=ROBOT_ACTS, **kw):
    """Команда из грамматики cmds.py в виде, нужном эпизоду: текст, очищенный текст, намерения с фразами.
    kw — аргументы make_cmd для удержания и повтора (rfun, start, nodur)."""
    c = make_cmd(rng, split, held, kind, lift=lift, fname=fname, acts=acts, qfun=qfun, **kw)
    t, ints = c["text"], []
    for it in c["ints"]:
        x = dict(name="place" if it["name"] == "place_it" else it["name"], asp=it["asp"],
                 anchor="now" if it["now"] else it["color"], sec=it["sec"] if it["q"] else None,
                 act=norm(t[it["act"][0]:it["act"][1]]), ev=None if it["now"] else t[it["ev"][0]:it["ev"][1]],
                 cont=bool(c["rest"]) and it["name"] == "pick")
        if it.get("hold"):              # удержание: конец через end_sec после своего события own (None — держать без срока)
            x.update(hold=True, end_sec=it["end_sec"], own=it["own"])
        if it.get("reps"):              # повтор: период и число повторов (вместе с первым)
            x.update(reps=it["reps"], every_sec=it["every_sec"], lim_kind=it["lim_kind"], lim_val=it["lim_val"], own=it["own"])
        ints.append(x)
    return dict(at=at, text=t, clean=c["clean"], ints=ints, tpl=c["tpl"], kind=c["kind"], cross=bool(c["cross"]),
                rest=[norm(t[a:b]) for a, b in c["rest"]])


def _rfun(long_):
    """Длительность удержания, период и число повторов для эпизодов робота. long_ — удержание около 10 минут,
    период около 2 минут."""
    def f(rng, role):
        if role == "count":
            k = int(rng.integers(2, 4 if long_ else REPS[1] + 1))
            return count_text(rng, k), k
        lo, hi = HOLD_SEC if role == "hold" else PERIOD_SEC
        if long_:
            v = round(float(rng.uniform(570.0, 630.0) if role == "hold" else rng.uniform(110.0, 130.0)), 1)
        else:
            v = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 1)
        return f"{fmt_n(v)} seconds", v
    return f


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
            elif typ in ("liftT", "hold", "repeat"):     # этап 2: начало ждут не дольше 30 с
                q3 = lambda r: _robot_q(r, 4.0, 30.0)  # noqa: E731
                if typ == "liftT":
                    cl = [_cmd(rng, 0, "single", split, held, q3, lift=True)]
                else:
                    cl = [_cmd(rng, 0, typ, split, held, q3, rfun=_rfun(long_), start=cfg.get("start"),
                               nodur=False if cfg.get("dur") else (typ == "hold" and rng.random() < 0.15))]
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
    for suite in ("m3train", "mreplamp"):
        for i in range(10):
            sp = make_spec_m(suite, i)
            print(f"[{suite} {sp['type']}] лампы {sp['lamp_g']}/{sp['lamp_y']}  {sp['cmds'][0]['text']}   -> {sp['cmds'][0]['clean']}")
            for it in sp["sched"]:
                print(f"        {it['name']:5s} {('ACC', 'BEG', 'END')[it['asp']]} якорь {it['anchor']:6s} известно {it['known']:4d} "
                      f"с {it['s']:4d} момент {it['t']:4d}{' (примерно)' if it.get('est') else ''}{' удержание' if it.get('hold') else ''}"
                      f"{' повторов ' + str(it['reps']) if it.get('reps') else ''}")
    print("формулировок действий для робота:", {k: len(v) for k, v in ROBOT_ACTS.items()})
