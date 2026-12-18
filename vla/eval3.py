"""Проверка этапа 2 (шаг 2а) в замкнутом контуре: эпизоды со списком команд, включая удержание и повтор.
Окружение chronovla-train.

  python eval3.py --ckpt runs/tl3_a/step_012500.pt --suite mholdh --n 96
  python eval3.py --ckpt runs/tl3_a/step_012500.pt --suite mholdw --n 24 --sleep 1

Что модель получает сама и что подаётся от симулятора:
  * --mode self (по умолчанию): команду разбирает планировщик (plan3.Planner3, по тексту): действия и при каждом —
    начало, конец удержания, период и предел повтора; значения длительностей и счётчика читает код (quant.py);
    событие-лампу на линию времени пишет наблюдатель по кадрам. От симулятора напрямую идут только: шаг прихода
    команды, текущее время и показания датчиков робота — «схват закрылся на кубе», «куб поднят» и свои касания;
  * --mode oracle: разбор команды и моменты событий-ламп берутся из описания эпизода (подсказка симулятора);
  * вариант none (контроль): текст — команды целиком, линии времени нет.

Что делает код, а не сеть (этап 2):
  * конец удержания: когда датчик дал своё событие (касание или «куб поднят» — какое из них, выбрал планировщик), на
    линию времени ставится намерение «закончить к моменту» t = t_события + N;
  * повтор: после первого своего касания t_1 ставится намерение «нажми к моменту» t_1 + P; когда записано очередное
    касание (или прошло полпериода после его момента), оно заменяется следующим t_1 + i·P, пока не выполнено K
    нажатий. Счёт K и перевод «в течение M» в K = ⌊M / P⌋ + 1 ведёт код.

Исполнитель — тот же, что в eval2.py (правило «стоять» --fix_pose 2, сон, пересчёт чанка раз в --replan шагов).
О своём событии исполнитель узнаёт, когда кончаются очередные команды рукам, то есть с опозданием до --replan шагов;
момент события при этом точный.
Вмешательства в линию времени (текст и картинки не меняются, только без сна): --shift i:S — момент намерения i (по
порядку расписания, включая конец удержания и звенья повтора) сдвинут на S секунд; --erase i|all — намерения нет;
--swap 1 — содержание двух намерений команды переставлено.
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np
import torch

from cmds import ACC, BEG, COLORS, END, norm
from common import DT
from evalvla import Worker, hold_pose
from model import H, PEND, PhraseStates, Stats, Tokenizer, Watcher, load_ckpt, make_batch, set_timeline, vision_tokens
from tasks import MSUITES, POST, PREP, PREP_MAX, make_spec_m

ASP = ("ACC", "BEG", "END", "HOLD")


def unpack(o):
    return dict(base=np.frombuffer(o["base"], dtype=np.uint8).reshape(128, 128, 3),
                hand=np.frombuffer(o["hand"], dtype=np.uint8).reshape(128, 128, 3),
                qpos=np.frombuffer(o["qpos"], dtype=np.float32), k=o["k"], grasp_at=o.get("grasp_at"),
                touch_at=o.get("touch_at"), lifted_at=o.get("lifted_at"), touches=list(o.get("touches") or []))


class Ep:
    def __init__(self, spec, obs):
        self.spec, self.obs = spec, obs
        self.next_cmd = 0
        self.cmds, self.recs, self.pending = [], [], []
        self.queue, self.fixed, self.standing = [], None, False
        self.sleep, self.watch_left, self.backoff = None, 0, 20
        self.n_infer = self.slept = 0
        self.own = {}                # тип своего события -> запись на линии времени
        self.holds, self.chains = [], []     # ожидающие концы удержания и цепочки повтора
        self.parse = []              # по командам: верно ли разобрана
        self.ev_err = []             # по событиям: ошибка момента в шагах

    @property
    def k(self):
        return self.obs["k"]

    def wake(self):
        self.backoff, self.queue, self.sleep, self.watch_left = 20, [], None, 0

    def fire(self, p, k):
        """Событие записано: запись о событии и намерения, которые от него отсчитываются."""
        p["t"] = k
        self.recs.append(dict(type="event", t=k))
        for r in p["ints"]:
            self.recs.append(dict(type="intent", t=k + int(round(r["sec"] / DT)), asp=r["asp"], c=r["c"], sid=r["sid"]))
            if r.get("pend") is not None and not r["pend"].get("gone"):
                self.recs.append(r["pend"])
        true = self.spec["lamp_g"] if p["color"] == "green" else self.spec["lamp_y"] if p["color"] == "yellow" else None
        self.ev_err.append(None if true is None else k - true)
        self.wake()

    types = None                 # типы записей, которые умеет читать модель (задаёт main)

    def own_events(self):
        """Датчики робота: свой схват, «куб поднят», последнее своё касание; от них — конец удержания и повтор."""
        o, changed = self.obs, False
        for key, typ in (("grasp_at", "grasp"), ("lifted_at", "lifted")):
            if Ep.types is not None and typ not in Ep.types:     # у модели нет такого типа записи (tl2 и «куб поднят»)
                continue
            if o[key] is not None and typ not in self.own:
                self.own[typ] = dict(type=typ, t=int(o[key]))
                self.recs.append(self.own[typ])
        if o["touches"]:
            last = int(o["touches"][-1])
            if "touch" not in self.own:
                self.own["touch"] = dict(type="touch", t=last)
                self.recs.append(self.own["touch"])
            self.own["touch"]["t"] = last
        for h in self.holds:                     # конец удержания: t = своё событие + N
            if h["done"]:
                continue
            ev = (next((t for t in o["touches"] if t >= h["from"]), None) if h["own"] == "touch" else o["lifted_at"])
            if ev is not None:
                h["done"] = True
                if h.get("pend") is not None:    # запись «держать» сменяется записью «закончить к моменту»
                    self.recs = [r for r in self.recs if r is not h["pend"]]
                    h["pend"]["gone"] = True
                self.recs.append(dict(type="intent", t=int(ev) + h["steps"], asp=END, c=h["c"], sid=h["sid"]))
                changed = True
        for ch in self.chains:                   # повтор: на линии времени — только ближайшее намерение цепочки
            ts = [t for t in o["touches"] if t >= ch["from"]]
            if not ts:
                continue
            if ch["t1"] is None:
                ch["t1"] = int(ts[0])
            while ch["i"] < ch["reps"]:
                if ch["rec"] is None:            # следующее намерение цепочки
                    ch["rec"] = dict(type="intent", t=ch["t1"] + ch["i"] * ch["per"], asp=ACC, c=ch["c"], sid=ch["sids"].get(ch["i"]))
                    self.recs.append(ch["rec"])
                    changed = True
                t = ch["t1"] + ch["i"] * ch["per"]           # момент текущего намерения (без вмешательств)
                hit = any(abs(x - t) <= ch["per"] / 2 for x in ts[1:])
                if (hit or self.k > t + ch["per"] / 2) and ch["i"] + 1 < ch["reps"]:
                    self.recs = [r for r in self.recs if r is not ch["rec"]]   # исполнено (или пропущено): его сменяет следующее
                    ch["rec"], ch["i"] = None, ch["i"] + 1
                else:
                    break
        if changed:
            self.wake()

    def lim(self, oracle):
        """Сколько шагов можно сделать до прихода следующей команды (и, в режиме oracle, до события)."""
        n = 10**9
        if self.next_cmd < len(self.spec["cmds"]):
            n = self.spec["cmds"][self.next_cmd]["at"] - self.k
        if oracle:
            for p in self.pending:
                if p["t"] is None:
                    n = min(n, (self.spec["lamp_g"] if p["color"] == "green" else self.spec["lamp_y"]) - self.k)
        return max(1, n)


def expected(spec, shift=None, swap=False):
    """Ожидаемое расписание при вмешательстве: какое действие когда должно случиться, если робот идёт за записью.
    У производных записей (конец удержания, повтор) момент примерный: точный считает симулятор по событиям эпизода."""
    sched = [dict(x) for x in spec["sched"]]
    if swap and len(sched) == 2:
        sched[0]["name"], sched[1]["name"] = sched[1]["name"], sched[0]["name"]
        sched[0]["act"], sched[1]["act"] = sched[1]["act"], sched[0]["act"]
    if shift is not None and shift[0] >= len(sched):    # в эпизоде нет такой записи (удержание без срока): сдвигать нечего
        shift = None
    if shift is not None:
        sched[shift[0]]["t"] += shift[1]
    for it in sched:
        if it.get("est"):
            if shift is not None and it is sched[shift[0]]:
                it["s"] += shift[1]
            continue
        p = PREP[it["name"]] if it["asp"] == ACC and it["timed"] else 0
        it.update(s=max(it["known"], it["t"] - p), post=POST[(it["name"], it["asp"], it["cont"])])
    return sorted(sched, key=lambda x: x["t"]) if not any(x.get("est") for x in sched) else sched


def summarize(rs):
    n = len(rs)
    ints = [x for r in rs for x in r["ints"]]
    timed = [x for x in ints if x["timed"] and not x.get("erased")]
    err = np.array([abs(x["err"]) for x in timed if x["err"] is not None])
    out = dict(n=n, ok=float(np.mean([r["ok"] for r in rs])), final_ok=float(np.mean([r["final_ok"] for r in rs])),
               false_start=float(np.mean([r["false_start"] for r in rs])),
               post_move=float(np.mean([r["post_move"] for r in rs])),
               infer=float(np.mean([r["n_infer"] for r in rs])), slept=float(np.mean([r["slept"] for r in rs])),
               intents=len(ints), timed=len(timed),
               int_in_015=float(np.mean([x["ok"] for x in timed])) if timed else None,
               int_in_005=float(np.mean([x["err"] is not None and abs(x["err"]) <= 0.05 + 1e-9 for x in timed])) if timed else None,
               int_done=float(np.mean([x["done"] is not None for x in ints])),
               int_false_start=float(np.mean([x["false_start"] for x in ints])),
               med_abs=float(np.median(err)) if len(err) else None, p90_abs=float(np.quantile(err, 0.9)) if len(err) else None)
    by = {}
    for x in ints:
        kind = "chain" if x.get("rep") else ASP[x["asp"]]
        key = f"{x['name']}{'+put' if x['cont'] else ''}_{kind}_{'timed' if x['timed'] else 'untimed'}"
        by.setdefault(key, []).append(x)
    out["by_intent"] = {k: dict(n=len(v), ok=float(np.mean([x["ok"] for x in v])),
                                done=float(np.mean([x["done"] is not None for x in v])),
                                false_start=float(np.mean([x["false_start"] for x in v])))
                        for k, v in sorted(by.items())}
    out["by_type"] = {t: dict(n=len(v), ok=float(np.mean([r["ok"] for r in v])))
                      for t in sorted({r["type"] for r in rs}) for v in [[r for r in rs if r["type"] == t]]}
    cnt = [r["count_ok"] for r in rs if "count_ok" in r]
    if cnt:
        out["count_ok"] = float(np.mean(cnt))
    if any("parse_ok" in r for r in rs):
        po = [r for r in rs if r["parse_ok"]]
        out.update(parse_ok=len(po) / n, ok_given_parse=float(np.mean([r["ok"] for r in po])) if po else None)
        ev = [x for r in rs for x in r["ev_err"]]
        if ev:
            out.update(events=len(ev), event_exact=float(np.mean([x == 0 for x in ev])),
                       event_within1=float(np.mean([x is not None and abs(x) <= 1 for x in ev])))
        out["events_missed"] = int(sum(r["ev_missed"] for r in rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="m3seen")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--sleep", type=int, default=0)
    ap.add_argument("--margin", type=float, default=(PREP_MAX + H) * DT,
                    help="за сколько секунд до намерения просыпаться: подготовка к действию плюс длина чанка")
    ap.add_argument("--still", type=float, default=0.08, help="порог неподвижности чанка, рад")
    ap.add_argument("--after", type=float, default=8.0, help="сколько секунд после конца задания длится эпизод")
    ap.add_argument("--mode", default="self", choices=["self", "oracle"])
    ap.add_argument("--planner", default="plan3_a0,plan3_a1,plan3_a2")
    ap.add_argument("--watcher", default="runs/watch_m/watcher.pt")
    ap.add_argument("--shift", default=None, help="вмешательство i:S — намерение i сдвинуто на S секунд")
    ap.add_argument("--swap", type=int, default=0, help="вмешательство: содержание двух намерений переставлено")
    ap.add_argument("--erase", default=None, help="вмешательство: намерения i (или all) на линии времени нет")
    ap.add_argument("--fix_pose", type=int, default=2)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    assert args.suite in MSUITES
    name = os.path.basename(os.path.dirname(args.ckpt)) + "_" + os.path.basename(args.ckpt).replace(".pt", "")
    fn = lambda mode: f"results/{name}__{args.suite}__{'sleep' if args.sleep else 'awake'}{mode}{args.tag}.json"  # noqa: E731

    dev = "cuda"
    policy, ck = load_ckpt(args.ckpt, dev)
    targs = ck["args"]
    variant, sat = targs["variant"], targs["sat"]
    tl = variant in ("tl2", "tl3", "tl3p")
    pend = variant == "tl3p"                # запись «держать» на линии времени, пока конец удержания не назначен
    if tl:
        Ep.types = set(policy.model.action_in_proj.types)
    out_fn = fn(f"_{args.mode}" if tl else "")
    assert not os.path.exists(out_fn), f"{out_fn} уже есть: нужен другой --tag"
    policy.eval()
    tok = Tokenizer(policy)
    tok.max_len = targs.get("max_len", 96)
    stats = Stats(**ck["stats"])
    ph = PhraseStates(policy)
    content = lambda s: ph.mean(s, dev)  # noqa: E731
    self_mode = tl and args.mode == "self"
    oracle = tl and args.mode == "oracle"
    interv = bool(args.shift or args.swap or args.erase)
    assert not interv or tl, "вмешательства в линию времени — только у вариантов с линией времени"
    assert not interv or not args.sleep, "вмешательства проверяются без сна"
    shift = None
    if args.shift:
        i, sec = args.shift.split(":")
        shift = (int(i), int(round(float(sec) / DT)))
    din = policy.model.vlm_with_expert.config.text_config.hidden_size
    if self_mode:
        import plan3
        ptext = plan3.Text(dev, policy)
        planner = plan3.load_planner(args.planner, din, dev)
        watcher = Watcher(din=din).to(dev).eval()
        watcher.load_state_dict(torch.load(args.watcher, map_location="cpu")["state"])

    def gt_frames(gt):
        """Разбор команды из описания эпизода — в том же виде, что выдаёт parse."""
        out = []
        for x in gt["ints"]:
            it = dict(act=x["act"], asp=x["asp"], now=x["anchor"] == "now", ev=x["ev"] or "", sec=x["sec"], end=None, every=None,
                      hold=bool(x.get("hold")))
            if x.get("hold") and x.get("end_sec") is not None:
                it["end"] = dict(sec=x["end_sec"], own=x["own"])
            if x.get("reps"):
                it["every"] = dict(sec=x["every_sec"], own=x["own"], reps=x["reps"])
            out.append(it)
        return out

    @torch.no_grad()
    def parse(text):
        """Разбор команды планировщиком: очищенный текст и действия с выражениями времени; значения читает код."""
        c = dict(text=text)
        b = ptext([c])
        out = planner(b["hs"], b["mask"], b["cand"])
        ints, clean = plan3.decode(c, out, b, 0)
        cs = b["qs"][0]
        for it in ints:
            it["sec"] = cs[it["q"]][2] if it["q"] is not None else None
            if it["end"] is not None:
                it["end"] = dict(sec=cs[it["end"]["q"]][2], own=it["end"]["own"])
            if it["every"] is not None:
                per, lim = cs[it["every"]["q"]][2], it["limit"]
                if lim is None or per <= 0:
                    reps = None                 # предел не найден: повтор не назначается
                elif cs[lim][3]:
                    reps = int(cs[lim][2])      # счётчик «K раз»
                else:
                    reps = int(cs[lim][2] / per + 1e-9) + 1     # «в течение M»: K = ⌊M / P⌋ + 1
                it["every"] = None if reps is None else dict(sec=per, own=it["every"]["own"], reps=reps)
        return clean, ints

    def color_of(phrase):
        cs = [c for c in COLORS if c in phrase]
        return cs[0] if len(cs) == 1 else None

    def same(a, b):
        """Совпадает ли разбор действия a с разметкой b."""
        ok = (norm(a["act"]) == b["act"] and a["now"] == b["now"] and (a["sec"] is None) == (b["sec"] is None)
              and (b["sec"] is None or (abs(a["sec"] - b["sec"]) < 1e-6 and a["asp"] == b["asp"]))
              and (b["now"] or color_of(a["ev"]) == color_of(b["ev"])))
        for key in ("end", "every"):
            x, y = a[key], b[key]
            ok = ok and (x is None) == (y is None) and (y is None or (abs(x["sec"] - y["sec"]) < 1e-6 and x["own"] == y["own"]
                                                                      and x.get("reps") == y.get("reps")))
        if pend:                                # у варианта tl3p в разбор входит и признак «держать»
            ok = ok and bool(a.get("hold")) == bool(b.get("hold"))
        return bool(ok)

    def deliver(e):
        """Команды, пришедшие к этому шагу: разбор и записи на линии времени."""
        sp = e.spec
        while e.next_cmd < len(sp["cmds"]) and sp["cmds"][e.next_cmd]["at"] <= e.k:
            ci, gt = e.next_cmd, sp["cmds"][e.next_cmd]
            e.next_cmd += 1
            if not tl:
                e.cmds.append(dict(at=e.k, text=gt["text"], clean=gt["clean"]))
                e.wake()
                continue
            gt_ints = gt_frames(gt)
            if self_mode:
                clean, ints = parse(gt["text"])
                ok = clean == gt["clean"] and len(ints) == len(gt_ints) and all(same(a, b) for a, b in zip(ints, gt_ints))
                e.parse.append(bool(ok))
            else:
                clean, ints = gt["clean"], gt_ints
            if args.swap and len(ints) == 2:           # вмешательство: содержание намерений переставлено
                ints[0]["act"], ints[1]["act"] = ints[1]["act"], ints[0]["act"]
            e.cmds.append(dict(at=e.k, text=gt["text"], clean=clean))
            e.recs.append(dict(type="command", t=e.k))
            for j, it in enumerate(ints):
                mine = [i for i, s in enumerate(sp["sched"]) if s["cmd"] == ci and s["k"] == j] if len(ints) == len(gt_ints) else []
                sid = next((i for i in mine if not sp["sched"][i].get("est")), None)
                if not norm(it["act"]):             # действие найдено, а его текст не выделен: намерение не назначается
                    continue
                c = content(norm(it["act"]))
                # производные записи появятся от своих событий (Ep.own_events)
                if it["end"] is not None and it["end"]["own"] in ("touch", "lifted"):
                    e.holds.append(dict(own=it["end"]["own"], steps=int(round(it["end"]["sec"] / DT)), c=c, done=False, **{"from": e.k},
                                        sid=next((i for i in mine if sp["sched"][i].get("est") and sp["sched"][i]["asp"] == END), None)))
                if it["every"] is not None:
                    e.chains.append(dict(per=int(round(it["every"]["sec"] / DT)), reps=it["every"]["reps"], c=c, t1=None, i=1, rec=None,
                                         **{"from": e.k}, sids={sp["sched"][i]["rep"]: i for i in mine if sp["sched"][i].get("rep")}))
                r = dict(sid=sid, asp=it["asp"], sec=it["sec"] or 0.0, c=c)
                if pend and it.get("hold"):         # «держать»: появляется вместе с намерением начала
                    r["pend"] = dict(type="intent", t=None, asp=PEND, c=c, sid=None)
                    if it["end"] is not None and it["end"]["own"] in ("touch", "lifted"):
                        e.holds[-1]["pend"] = r["pend"]
                if it["now"]:
                    e.recs.append(dict(type="intent", t=e.k + int(round(r["sec"] / DT)), asp=r["asp"], c=r["c"], sid=sid))
                    if r.get("pend") is not None:
                        e.recs.append(r["pend"])
                    continue
                key = norm(it["ev"])
                if self_mode and not key:
                    # планировщик назвал якорем событие, а куска с событием в тексте не выделил: намерение не
                    # назначается (это ошибка разбора, она уже посчитана), робот остаётся стоять
                    continue
                p = next((p for p in e.pending if p["key"] == key), None)
                if p is None:
                    p = dict(key=key, color=color_of(key), ints=[], t=None, prev=None)
                    if self_mode:
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            p["qv"] = watcher.query(*ph.batch([key], dev)).float()
                    e.pending.append(p)
                p["ints"].append(r)
            e.wake()

    def timeline(e):
        """Записи для модели; здесь же вмешательства в линию времени."""
        recs = []
        for r in e.recs:
            if r["type"] == "intent":
                if args.erase and r.get("sid") is not None and (args.erase == "all" or r["sid"] == int(args.erase)):
                    if pend and r["asp"] == END:    # конец удержания стёрт: остаётся запись «держать»
                        recs.append(dict(type="intent", t=None, asp=PEND, c=r["c"], sid=None))
                    continue
                if shift and r.get("sid") == shift[0]:
                    r = dict(r, t=r["t"] + shift[1])
            recs.append(r)
        return recs

    margin = int(round(args.margin / DT))
    after = int(round(args.after / DT))
    specs = [make_spec_m(args.suite, args.start + i) for i in range(args.n)]
    exp = {id(sp): expected(sp, shift, bool(args.swap)) for sp in specs}
    todo = list(specs)
    tmp = tempfile.mkdtemp(prefix="chrono_eval3_")
    workers = [Worker(i, tmp) for i in range(min(args.workers, args.n))]
    for w in workers:
        w.connect()
    eps = [None] * len(workers)
    results, t0 = [], time.time()

    def start(i):
        if todo:
            spec = todo.pop(0)
            workers[i].conn.send(("reset", spec))
            eps[i] = Ep(spec, unpack(workers[i].conn.recv()))
        else:
            eps[i] = None

    for i in range(len(workers)):
        start(i)

    while any(e is not None for e in eps):
        for e in eps:
            if e is not None:
                deliver(e)
                if tl:
                    e.own_events()
        # 1. вызов модели для тех, у кого нет команд рукам
        need = [e for e in eps if e is not None and not e.queue and e.sleep is None and e.watch_left <= 0]
        if need:
            z = np.zeros(len(need))
            texts = [(" and ".join(c["clean"] for c in e.cmds) if tl else " ".join(c["text"] for c in e.cmds)) for e in need]
            batch = make_batch(policy, tok, stats, "none", sat, np.stack([e.obs["base"] for e in need]),
                               np.stack([e.obs["hand"] for e in need]), np.stack([e.obs["qpos"] for e in need]),
                               [e.k for e in need], z, z, texts, dev)
            tls = [timeline(e) for e in need]
            if tl:
                set_timeline(policy, [e.k for e in need], tls, sat, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                images, img_masks = policy.prepare_images(batch)
                state = policy.prepare_state(batch)
                act = policy.model.sample_actions(images, img_masks, batch["observation.language.tokens"],
                                                  batch["observation.language.attention_mask"], state)
            act = stats.unnorm_action(act[:, :, :8].float().cpu().numpy())
            for e, a, tline in zip(need, act, tls):
                e.n_infer += 1
                hold, still = hold_pose(a, args.still)
                if args.fix_pose:
                    still = still and bool(np.abs(a[:10, :7] - hold[:7]).max() < args.still)
                    if still and e.standing and np.abs(hold[:7] - e.fixed[:7]).max() >= 2 * args.still:
                        still = False               # модель стоит в другой позе, чем зафиксирована: это движение
                if os.environ.get("CHRONO_DEBUG"):
                    ref = e.fixed if e.fixed is not None else a[0]
                    dv = np.abs(a[:, :7] - ref[:7]).max(1)
                    print(f"k={e.k:5d} still={still} standing={e.standing} откл. от позы: " +
                          " ".join(f"{dv[i]:.2f}" for i in (0, 5, 9, 15, 20, 30, 40, 49)) + f" схват {a[0, 7]:+.1f}/{a[49, 7]:+.1f}"
                          + " записи: " + " ".join(f"{r['type'][:3]}{ASP[r['asp']] if r['type'] == 'intent' else ''}"
                                                    + (f"{r['t'] - e.k:+d}" if r["t"] is not None else "?") for r in tline), flush=True)
                if not still:
                    lead = 0
                    if args.fix_pose == 2 and e.standing and np.abs(a[0, :7] - e.fixed[:7]).max() < 2 * args.still:
                        w = a[:args.replan]         # начало движения — уход команды от начала чанка дальше порога
                        mv = (np.abs(w[:, :7] - w[0, :7]).max(1) >= args.still) | (np.abs(w[:, 7] - e.fixed[7]) >= 0.7)
                        lead = int(np.argmax(mv)) if mv.any() else len(w)
                    e.queue = [e.fixed] * lead + list(a[lead:args.replan])
                    if lead < args.replan:
                        e.standing, e.backoff = False, 20
                    continue
                if not e.standing or not args.fix_pose:     # поза ожидания фиксируется первым чанком «стоять»
                    e.standing, e.fixed = True, np.concatenate([np.median(a[10:45, :7], 0), hold[7:]]).astype(np.float32)
                if not args.sleep:
                    e.queue = [e.fixed] * args.replan
                    continue
                future = [r["t"] for r in tline if r["type"] == "intent" and r["t"] is not None and r["t"] > e.k]
                watching = self_mode and any(p["t"] is None for p in e.pending)
                if future and min(future) - margin > e.k:   # сон до ближайшего намерения
                    n, e.backoff = min(future) - margin - e.k, 20
                elif future:                                # намерение близко: не спать
                    e.queue = [e.fixed] * args.replan
                    continue
                else:                                       # будущего намерения нет: проверки всё реже
                    n = e.backoff
                    e.backoff = min(e.backoff * 2, 1200)
                if watching:
                    e.watch_left = n
                else:
                    e.sleep = n
        # 2. шаги симуляторов
        active = [i for i, e in enumerate(eps) if e is not None]
        got, asleep = {}, {}
        for i in active:
            e = eps[i]
            lim = e.lim(oracle)
            asleep[i] = e.sleep is not None or e.watch_left > 0
            want = self_mode and any(p["t"] is None for p in e.pending)
            if e.sleep is not None:
                workers[i].conn.send(("sleep", np.asarray(e.fixed, dtype=np.float32).tobytes(), int(min(e.sleep, lim)), False))
            elif e.watch_left > 0:
                n = min(10, e.watch_left, lim)
                e.watch_left -= n
                workers[i].conn.send(("run", np.stack([e.fixed] * n).astype(np.float32).tobytes(), False, True))
            else:
                workers[i].conn.send(("run", np.stack(e.queue[:lim]).astype(np.float32).tobytes(), False, want))
        for i in active:
            e = eps[i]
            msg = workers[i].conn.recv()
            if len(msg) > 2 and msg[2]:
                got[i] = msg[2]
            e.obs = unpack(msg[0])
            if asleep[i]:
                e.slept += msg[1]
            e.sleep, e.queue = None, []
            if oracle:                                       # события от симулятора
                for p in e.pending:
                    step = e.spec["lamp_g"] if p["color"] == "green" else e.spec["lamp_y"]
                    if p["t"] is None and e.k >= step:
                        e.fire(p, step)
        if got:                                              # наблюдатель на новых кадрах, по всем ожидаемым событиям
            frames = [(i, k, b, h) for i, fr in got.items() for k, b, h in fr]
            vis = []                                         # зрительные токены считаются один раз на кадр
            for j in range(0, len(frames), 32):
                part = frames[j:j + 32]
                base = np.stack([np.frombuffer(b, dtype=np.uint8).reshape(128, 128, 3) for _, _, b, _ in part])
                hand = np.stack([np.frombuffer(h, dtype=np.uint8).reshape(128, 128, 3) for *_, h in part])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    vis.append(vision_tokens(policy, base, hand, dev))
            vis = torch.cat(vis)
            items = [(fi, i, pi) for fi, (i, *_) in enumerate(frames) for pi, p in enumerate(eps[i].pending) if p["t"] is None]
            ps = []
            for j in range(0, len(items), 128):
                part = items[j:j + 128]
                qv = torch.cat([eps[i].pending[pi]["qv"] for _, i, pi in part])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ps.append(torch.sigmoid(watcher(qv, vis[[fi for fi, _, _ in part]])).float().cpu().numpy())
            for (fi, i, pi), pr in zip(items, np.concatenate(ps) if ps else []):
                p, k = eps[i].pending[pi], frames[fi][1]
                if p["t"] is None and p["prev"] is not None and p["prev"][1] > 0.5 and pr > 0.5:
                    eps[i].fire(p, p["prev"][0])            # событие — первый из двух подряд уверенных кадров
                p["prev"] = (k, float(pr))
            del vis
        for i in active:
            e = eps[i]
            ex = exp[id(e.spec)]
            if e.k >= max(it["t"] + it["post"] for it in ex) + after:
                mods = None
                if interv and any(it.get("est") for it in ex):   # вмешательства в производные записи считает симулятор
                    mods = dict(shift={shift[0]: shift[1]} if shift else {},
                                erase=list(range(len(ex))) if args.erase == "all" else [int(args.erase)] if args.erase else [])
                workers[i].conn.send(("result", ex if interv else None, mods))
                r = workers[i].conn.recv()
                r.update(n_infer=e.n_infer, slept=e.slept, instruction=e.spec["instruction"])
                if self_mode:
                    r.update(parse_ok=all(e.parse), ev_err=e.ev_err, ev_missed=sum(p["t"] is None for p in e.pending),
                             clean=" and ".join(c["clean"] for c in e.cmds))
                results.append(r)
                if len(results) % 8 == 0:
                    print(f"  готово {len(results)}/{args.n}, {time.time() - t0:.0f} с", flush=True)
                start(i)

    for w in workers:
        w.close()
    s = summarize(results)
    s.update(ckpt=args.ckpt, suite=args.suite, sleep=args.sleep, replan=args.replan, variant=variant, mode=args.mode if tl else None,
             fix_pose=args.fix_pose, planner=args.planner if self_mode else None, seconds=round(time.time() - t0))
    if interv:
        s.update(shift=args.shift, swap=args.swap, erase=args.erase,
                 grasped=float(np.mean([r["grasped_at"] is not None for r in results])),
                 moved=float(np.mean([r["max_disp"] > 0.05 for r in results])))
    os.makedirs("results", exist_ok=True)
    assert not os.path.exists(out_fn), f"{out_fn} уже есть: не перезаписываю, нужен другой --tag"
    with open(out_fn, "w") as f:
        json.dump(dict(summary=s, episodes=results), f, ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))
    print("записано", out_fn)


if __name__ == "__main__":
    main()
