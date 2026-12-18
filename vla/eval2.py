"""Проверка шага 1б в замкнутом контуре: эпизоды со списком команд (наборы m*, tasks.py). Окружение chronovla-train.

  python eval2.py --ckpt runs/tl2_a/step_010000.pt --suite m2held --n 96
  python eval2.py --ckpt runs/tl2_a/step_010000.pt --suite m2w600 --n 48 --sleep 1

Что модель получает сама и что подаётся от симулятора:
  * --mode self (по умолчанию): команду разбирает планировщик (plan2.Planner2, по тексту), значение длительности
    читает точный разбор (quant.py), событие на линию времени пишет наблюдатель по кадрам камер (запрос — кусок
    фразы с событием). От симулятора напрямую идут только: шаг прихода команды, показания «схват закрылся на кубе»
    и «своё касание» (стоят за датчики робота) и текущее время;
  * --mode oracle: разбор команды и моменты событий берутся из описания эпизода (подсказка симулятора);
  * вариант none (контроль): текст — команды целиком, линии времени нет.

Исполнитель:
  * политика выдаёт чанк из 50 команд, исполняются первые --replan, затем пересчёт;
  * пока чанк означает «стоять» (все 50 команд в пределах порога --still от одной позы, схват не переключается),
    робот держит одну позу — ту, что дал первый такой чанк; от следующих чанков «стоять» она не обновляется. Когда в чанке появляется движение, его команды до начала движения (до
    первой команды, ушедшей от начала чанка дальше порога --still) тоже заменяются зафиксированной позой: иначе
    рука за 2 с до старта сползает на 1–5 см («стоять» у модели перед началом движения смещено);
  * новая команда: разбор, на линию времени добавляются запись «получена команда» и намерения (или запросы
    наблюдателю); очередь команд рукам сбрасывается, модель вызывается заново;
  * --sleep 1: пока модель говорит «стоять», она не вызывается до ближайшего намерения минус --margin; если
    будущего намерения нет — проверки всё реже (1, 2, 4, … с). Будят: ближайшее намерение, записанное событие,
    новая команда; при любом пробуждении интервал проверок сбрасывается;
  * вмешательства в линию времени (текст и картинки не меняются, только без сна):
    --shift i:S — момент намерения i (по порядку моментов) сдвинут на S секунд;
    --swap 1 — содержание двух намерений команды переставлено; --erase i|all — намерения на линии времени нет;
  * --acc_lead N (шаг 1в, разбор): намерение «выполнить к моменту t» подаётся модели как «начать в момент t − N шагов».
    N — длительность действия, измеренная заранее по исполнениям той же моделью команд без времени; расписание,
    по которому считается результат, не меняется (действие должно быть выполнено к t).
"""
import argparse
import json
import os
import tempfile
import time

import numpy as np
import torch

from cmds import ACC, BEG, COLORS, norm
from common import DT
from evalvla import Worker, hold_pose
from model import H, PhraseStates, Stats, Tokenizer, Watcher, load_ckpt, make_batch, set_timeline, vision_tokens
from tasks import MSUITES, POST, PREP, PREP_MAX, make_spec_m


def unpack(o):
    return dict(base=np.frombuffer(o["base"], dtype=np.uint8).reshape(128, 128, 3),
                hand=np.frombuffer(o["hand"], dtype=np.uint8).reshape(128, 128, 3),
                qpos=np.frombuffer(o["qpos"], dtype=np.float32), k=o["k"], grasp_at=o.get("grasp_at"),
                touch_at=o.get("touch_at"))


class Ep:
    def __init__(self, spec, obs):
        self.spec, self.obs = spec, obs
        self.next_cmd = 0
        self.cmds, self.recs, self.pending = [], [], []
        self.queue, self.fixed, self.standing = [], None, False
        self.sleep, self.watch_left, self.backoff = None, 0, 20
        self.n_infer = self.slept = 0
        self.own = set()
        self.parse = []              # по командам: верно ли разобрана
        self.ev_err = []             # по событиям: ошибка момента в шагах
        self.log = []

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
        true = self.spec["lamp_g"] if p["color"] == "green" else self.spec["lamp_y"] if p["color"] == "yellow" else None
        self.ev_err.append(None if true is None else k - true)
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
    """Ожидаемое расписание при вмешательстве: какое действие когда должно случиться, если робот идёт за записью."""
    sched = [dict(x) for x in spec["sched"]]
    if swap and len(sched) == 2:
        sched[0]["name"], sched[1]["name"] = sched[1]["name"], sched[0]["name"]
        sched[0]["act"], sched[1]["act"] = sched[1]["act"], sched[0]["act"]
    if shift is not None:
        sched[shift[0]]["t"] += shift[1]
    for it in sched:
        p = PREP[it["name"]] if it["asp"] == ACC and it["timed"] else 0
        it.update(s=max(it["known"], it["t"] - p), post=POST[(it["name"], it["asp"], it["cont"])])
    return sorted(sched, key=lambda x: x["t"])


def summarize(rs):
    n = len(rs)
    ints = [x for r in rs for x in r["ints"]]
    timed = [x for x in ints if x["timed"]]
    err = np.array([abs(x["err"]) for x in timed if x["err"] is not None])
    out = dict(n=n, ok=float(np.mean([r["ok"] for r in rs])), final_ok=float(np.mean([r["final_ok"] for r in rs])),
               false_start=float(np.mean([r["false_start"] for r in rs])),
               post_move=float(np.mean([r["post_move"] for r in rs])),
               infer=float(np.mean([r["n_infer"] for r in rs])), slept=float(np.mean([r["slept"] for r in rs])),
               intents=len(ints), timed=len(timed),
               int_in_015=float(np.mean([x["ok"] for x in timed])) if timed else None,
               int_done=float(np.mean([x["done"] is not None for x in ints])),
               int_false_start=float(np.mean([x["false_start"] for x in ints])),
               med_abs=float(np.median(err)) if len(err) else None, p90_abs=float(np.quantile(err, 0.9)) if len(err) else None)
    by = {}
    for x in ints:
        key = f"{x['name']}{'+put' if x['cont'] else ''}_{('ACC', 'BEG')[x['asp']]}_{'timed' if x['timed'] else 'untimed'}"
        by.setdefault(key, []).append(x)
    out["by_intent"] = {k: dict(n=len(v), ok=float(np.mean([x["ok"] for x in v])),
                                done=float(np.mean([x["done"] is not None for x in v])),
                                false_start=float(np.mean([x["false_start"] for x in v])))
                        for k, v in sorted(by.items())}
    out["by_type"] = {t: dict(n=len(v), ok=float(np.mean([r["ok"] for r in v])))
                      for t in sorted({r["type"] for r in rs}) for v in [[r for r in rs if r["type"] == t]]}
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
    ap.add_argument("--suite", default="mseen")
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
    ap.add_argument("--planner", default="plan2_g0,plan2_g1,plan2_g2")
    ap.add_argument("--watcher", default="runs/watch_m/watcher.pt")
    ap.add_argument("--shift", default=None, help="вмешательство i:S — намерение i сдвинуто на S секунд")
    ap.add_argument("--swap", type=int, default=0, help="вмешательство: содержание двух намерений переставлено")
    ap.add_argument("--erase", default=None, help="вмешательство: намерения i (или all) на линии времени нет")
    ap.add_argument("--acc_lead", type=int, default=None,
                    help="намерение «выполнить к моменту t» подать как «начать в момент t − N шагов» (N — длительность действия)")
    ap.add_argument("--fix_pose", type=int, default=2,
                    help="0 — поза ожидания обновляется от каждого чанка «стоять» (как до шага 1б); 1 — фиксируется первым "
                         "чанком «стоять»; 2 — то же, и команды чанка до начала движения в нём заменяются ею")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    assert args.suite in MSUITES
    name = os.path.basename(os.path.dirname(args.ckpt)) + "_" + os.path.basename(args.ckpt).replace(".pt", "")
    fn = lambda mode: f"results/{name}__{args.suite}__{'sleep' if args.sleep else 'awake'}{mode}{args.tag}.json"  # noqa: E731
    for m_ in ("", "_self", "_oracle"):
        assert not os.path.exists(fn(m_)) or m_ != ("" if "none" in name else f"_{args.mode}"), f"{fn(m_)} уже есть: нужен другой --tag"

    dev = "cuda"
    policy, ck = load_ckpt(args.ckpt, dev)      # если веса доучивались поверх других (шаг 1в), модель собирается из двух файлов
    targs = ck["args"]
    variant, sat = targs["variant"], targs["sat"]
    tl2 = variant == "tl2"
    policy.eval()
    tok = Tokenizer(policy)
    tok.max_len = targs.get("max_len", 96)
    stats = Stats(**ck["stats"])
    ph = PhraseStates(policy)
    content = lambda s: ph.mean(s, dev)  # noqa: E731
    self_mode = tl2 and args.mode == "self"
    oracle = tl2 and args.mode == "oracle"
    interv = bool(args.shift or args.swap or args.erase)
    assert not (interv or args.acc_lead) or tl2, "вмешательства в линию времени — только у варианта tl2"
    assert not interv or not args.sleep, "вмешательства проверяются без сна"
    shift = None
    if args.shift:
        i, sec = args.shift.split(":")
        shift = (int(i), int(round(float(sec) / DT)))
    din = policy.model.vlm_with_expert.config.text_config.hidden_size
    if self_mode:
        import plan2
        from quant import quantities  # noqa: F401
        ptext = plan2.Text(dev, policy)
        planner = plan2.load_planner(args.planner, din, dev)
        watcher = Watcher(din=din).to(dev).eval()
        watcher.load_state_dict(torch.load(args.watcher, map_location="cpu")["state"])

    @torch.no_grad()
    def parse(text):
        """Разбор команды планировщиком: очищенный текст и намерения (кусок действия, вид, якорь, секунды)."""
        c = dict(text=text)
        b = ptext([c])
        out = planner(b["hs"], b["mask"], b["cand"])
        ints, clean = plan2.decode(c, out, b, 0)
        for it in ints:
            it["sec"] = b["qs"][0][it["q"]][2] if it["q"] is not None else None
        return clean, ints

    def color_of(phrase):
        cs = [c for c in COLORS if c in phrase]
        return cs[0] if len(cs) == 1 else None

    def deliver(e):
        """Команды, пришедшие к этому шагу: разбор и записи на линии времени."""
        sp = e.spec
        while e.next_cmd < len(sp["cmds"]) and sp["cmds"][e.next_cmd]["at"] <= e.k:
            ci, gt = e.next_cmd, sp["cmds"][e.next_cmd]
            e.next_cmd += 1
            if not tl2:
                e.cmds.append(dict(at=e.k, text=gt["text"], clean=gt["clean"]))
                e.wake()
                continue
            gt_ints = [dict(act=x["act"], asp=x["asp"], now=x["anchor"] == "now", ev=x["ev"] or "", sec=x["sec"]) for x in gt["ints"]]
            if self_mode:
                clean, ints = parse(gt["text"])
                ok = clean == gt["clean"] and len(ints) == len(gt_ints) and all(
                    norm(a["act"]) == b["act"] and a["now"] == b["now"] and (a["sec"] is None) == (b["sec"] is None)
                    and (b["sec"] is None or (abs(a["sec"] - b["sec"]) < 1e-6 and a["asp"] == b["asp"]))
                    and (b["now"] or color_of(a["ev"]) == color_of(b["ev"])) for a, b in zip(ints, gt_ints))
                e.parse.append(bool(ok))
            else:
                clean, ints = gt["clean"], gt_ints
            if args.swap and len(ints) == 2:           # вмешательство: содержание намерений переставлено
                ints[0]["act"], ints[1]["act"] = ints[1]["act"], ints[0]["act"]
            e.cmds.append(dict(at=e.k, text=gt["text"], clean=clean))
            e.recs.append(dict(type="command", t=e.k))
            for j, it in enumerate(ints):
                sid = next((i for i, s in enumerate(sp["sched"]) if s["cmd"] == ci and s["k"] == j), None) \
                    if len(ints) == len(gt_ints) else None
                r = dict(sid=sid, asp=it["asp"], sec=it["sec"] or 0.0, c=content(norm(it["act"])))
                if it["now"]:
                    e.recs.append(dict(type="intent", t=e.k + int(round(r["sec"] / DT)), asp=r["asp"], c=r["c"], sid=sid))
                    continue
                key = norm(it["ev"])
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
                if args.erase and (args.erase == "all" or r.get("sid") == int(args.erase)):
                    continue
                if shift and r.get("sid") == shift[0]:
                    r = dict(r, t=r["t"] + shift[1])
                if args.acc_lead is not None and r["asp"] == ACC:      # «к моменту» как «начать за длительность действия»
                    r = dict(r, asp=BEG, t=r["t"] - args.acc_lead)
            recs.append(r)
        return recs

    margin = int(round(args.margin / DT))
    after = int(round(args.after / DT))
    specs = [make_spec_m(args.suite, args.start + i) for i in range(args.n)]
    exp = {id(sp): expected(sp, shift, bool(args.swap)) for sp in specs}
    todo = list(specs)
    tmp = tempfile.mkdtemp(prefix="chrono_eval2_")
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
        # 1. вызов модели для тех, у кого нет команд рукам
        need = [e for e in eps if e is not None and not e.queue and e.sleep is None and e.watch_left <= 0]
        if need:
            z = np.zeros(len(need))
            texts = [(" and ".join(c["clean"] for c in e.cmds) if tl2 else " ".join(c["text"] for c in e.cmds)) for e in need]
            batch = make_batch(policy, tok, stats, "none", sat, np.stack([e.obs["base"] for e in need]),
                               np.stack([e.obs["hand"] for e in need]), np.stack([e.obs["qpos"] for e in need]),
                               [e.k for e in need], z, z, texts, dev)
            tls = [timeline(e) for e in need]
            if tl2:
                set_timeline(policy, [e.k for e in need], tls, sat, dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                images, img_masks = policy.prepare_images(batch)
                state = policy.prepare_state(batch)
                act = policy.model.sample_actions(images, img_masks, batch["observation.language.tokens"],
                                                  batch["observation.language.attention_mask"], state)
            act = stats.unnorm_action(act[:, :, :8].float().cpu().numpy())
            for e, a, tl in zip(need, act, tls):
                e.n_infer += 1
                hold, still = hold_pose(a, args.still)
                if args.fix_pose:
                    # строгое «стоять»: от позы не уходит ни одна команда чанка, включая первые 0,5 с. Иначе чанк
                    # «дойти и встать» (или «нажать и вернуться») считался бы ожиданием, и движение пропускалось бы
                    still = still and bool(np.abs(a[:10, :7] - hold[:7]).max() < args.still)
                    if still and e.standing and np.abs(hold[:7] - e.fixed[:7]).max() >= 2 * args.still:
                        still = False               # модель стоит в другой позе, чем зафиксирована: это движение
                if os.environ.get("CHRONO_DEBUG"):
                    ref = e.fixed if e.fixed is not None else a[0]
                    dv = np.abs(a[:, :7] - ref[:7]).max(1)
                    print(f"k={e.k:5d} still={still} standing={e.standing} откл. от позы: " +
                          " ".join(f"{dv[i]:.2f}" for i in (0, 5, 9, 15, 20, 30, 40, 49)) + f" схват {a[0, 7]:+.1f}/{a[49, 7]:+.1f}"
                          + " записи: " + " ".join(f"{r['type'][:3]}{r['t'] - e.k:+d}" for r in tl), flush=True)
                if not still:
                    # чанк уже не «стоять», но движение в нём может начинаться не сразу: до первой команды, которая
                    # ушла от начала чанка дальше порога, робот держит зафиксированную позу (--fix_pose 2)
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
                    # поза — медиана команд чанка после первых 0,5 с (начало возможного движения в хвосте не мешает)
                    e.standing, e.fixed = True, np.concatenate([np.median(a[10:45, :7], 0), hold[7:]]).astype(np.float32)
                if not args.sleep:
                    e.queue = [e.fixed] * args.replan
                    continue
                future = [r["t"] for r in tl if r["type"] == "intent" and r["t"] > e.k]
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
            for key, typ in (("grasp_at", "grasp"), ("touch_at", "touch")):    # датчики робота: свой схват и касание
                if tl2 and e.obs[key] is not None and typ not in e.own:
                    e.own.add(typ)
                    e.recs.append(dict(type=typ, t=int(e.obs[key])))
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
                workers[i].conn.send(("result", ex if interv else None))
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
    s.update(ckpt=args.ckpt, suite=args.suite, sleep=args.sleep, replan=args.replan, variant=variant, mode=args.mode if tl2 else None,
             fix_pose=args.fix_pose, acc_lead=args.acc_lead, seconds=round(time.time() - t0))
    if interv:
        s.update(shift=args.shift, swap=args.swap, erase=args.erase,
                 grasped=float(np.mean([r["grasped_at"] is not None for r in results])),
                 moved=float(np.mean([r["max_disp"] > 0.05 for r in results])))
    os.makedirs("results", exist_ok=True)
    fn = fn(f"_{args.mode}" if tl2 else "")
    assert not os.path.exists(fn), f"{fn} уже есть: не перезаписываю, нужен другой --tag"
    with open(fn, "w") as f:
        json.dump(dict(summary=s, episodes=results), f, ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))
    print("записано", fn)


if __name__ == "__main__":
    main()
