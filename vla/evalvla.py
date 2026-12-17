"""Проверка обученной политики в замкнутом контуре. Окружение chronovla-train.

Политика работает здесь (на видеокарте), симуляторы — отдельными процессами в окружении
chronovla-sim; обмен идёт через сокеты (см. serve в sim.py).

  python evalvla.py --ckpt runs/ours/step_020000.pt --suite seen --n 64
  python evalvla.py --ckpt runs/ours/step_020000.pt --suite w600 --n 32 --sleep 1

Исполнитель:
  * политика выдаёт чанк из 50 команд, исполняются первые --replan, затем пересчёт;
  * для всех вариантов, кроме none, наблюдатель (здесь — сам симулятор) сообщает о загорании
    лампы, и пересчёт делается сразу; момент цели считает код: момент сигнала плюс N;
  * вариант plan (задача с двумя лампами, наборы d*), --mode self: подсказок симулятора нет. Якорь и число
    выбирает планировщик модели по тексту инструкции, момент события пишет наблюдатель по кадрам камер
    (--watcher), момент цели считает код. --mode oracle: якорь, число и момент события берутся из симулятора;
  * вмешательства в линию времени (варианты plan и role; текст и картинки не меняются):
    --shift S — момент намерения сдвинут на S секунд; --erase 1 — намерения на линии времени нет;
    --swap 1 — событием записано загорание другой лампы (только --mode oracle);
    --force_role R — на линии времени записана роль R, а не та, что в тексте (вариант role);
  * диагностика (по умолчанию выключена, поведение прежнее): --trace 1 — в файл результата пишутся путь схвата
    до события (trace: [шаг, уход от исходной точки, расстояние до куба] в мм) и решения исполнителя на каждом
    вызове модели (calls: [шаг, чанк «стоять», что сделано, на сколько шагов]); --fresh_backoff 1 — интервал
    проверок сна без срока сбрасывается, когда событие записано (без этого он растёт, пока робот ждёт события,
    и тот же интервал используется после пробуждения перед намерением);
  * --sleep 1: если новый чанк означает «стоять» (см. hold_pose) и на линии времени есть будущее
    намерение, исполнитель держит позу без вызовов политики до момента намерения минус --margin;
    если намерения нет — держит позу до события, проверяя всё реже (1, 2, 4, … с).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client

import numpy as np
import torch

from common import DT, make_spec
from model import (EXT_LEAD, PLAN_VARIANTS, ROLES, Stats, TextStates, Tokenizer, Watcher, build_policy, make_batch, plan_timeline,
                   vision_tokens)

SIM_PY = "/home/dmitr2102/miniconda3/envs/chronovla-sim/bin/python"
HERE = os.path.dirname(os.path.abspath(__file__))


class Worker:
    def __init__(self, i, tmp):
        self.sock = os.path.join(tmp, f"sim{i}.sock")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        self.proc = subprocess.Popen([SIM_PY, "-W", "ignore", os.path.join(HERE, "sim.py"), "serve", "--sock", self.sock],
                                     env=env, stdout=subprocess.DEVNULL, stderr=open(os.path.join(tmp, f"sim{i}.err"), "w"))
        self.conn = None

    def connect(self, timeout=120):
        t0 = time.time()
        while not os.path.exists(self.sock):
            if self.proc.poll() is not None or time.time() - t0 > timeout:
                raise RuntimeError("симулятор не запустился: " + open(self.sock.replace(".sock", ".err")).read()[-2000:])
            time.sleep(0.2)
        self.conn = Client(self.sock, family="AF_UNIX")

    def close(self):
        try:
            self.conn.send(("close",))
        except Exception:
            pass
        self.proc.wait(timeout=20)


def unpack(o):
    return dict(base=np.frombuffer(o["base"], dtype=np.uint8).reshape(128, 128, 3),
                hand=np.frombuffer(o["hand"], dtype=np.uint8).reshape(128, 128, 3),
                qpos=np.frombuffer(o["qpos"], dtype=np.float32), k=o["k"], signal_on=o["signal_on"])


class Episode:
    def __init__(self, spec, obs, plan=None, shift=0, swap=False):
        self.spec, self.obs = spec, obs
        self.shift = shift       # вмешательство: сдвиг момента намерения, шагов
        # вмешательство: событием записывается загорание другой лампы (шаг известен из описания эпизода)
        self.swap_step = None
        if swap and spec["anchor"] != "now":
            self.swap_step = spec["lamp_y"] if spec["anchor"] == "green" else spec["lamp_g"]
        # plan: None — как раньше (одна лампа, событие от симулятора); иначе dict(mode, anchor, num, val, qv)
        self.plan = plan
        self.sig = -1            # шаг, на котором наблюдатель увидел лампу
        self.target = 0          # шаг намерения: считает код
        self.tvalid = False      # есть ли намерение на линии времени
        self.wprev = None        # (шаг, уверенность наблюдателя) на предыдущем кадре
        self.watch_left = 0      # сон без срока в режиме self: сколько шагов ещё держать позу и смотреть
        self.queue = []          # команды к исполнению
        self.sleep = None        # (команда, число шагов, будить по событию)
        self.backoff = 20        # шагов до следующей проверки при сне без срока
        self.fresh = False       # диагностика: сбрасывать backoff, когда событие записано
        self.log = []            # диагностика: решения исполнителя на каждом вызове модели
        self.n_infer = 0
        self.slept = 0
        self.note_event()

        if plan is not None and plan["anchor"] == 0:       # якорь «сейчас»: намерение известно сразу
            self.target, self.tvalid = int(round(plan["val"] / DT)) + self.shift, True

    @property
    def waiting(self):
        """Ждём события, от которого отсчитывается намерение."""
        return self.sig < 0 and (self.plan is None or self.plan["anchor"] == 1)

    @property
    def watched(self):
        """Событие пишет обученный наблюдатель по кадрам (а не симулятор)."""
        return self.plan is not None and self.plan["mode"] == "self"

    def set_event(self, k):
        self.sig = k
        val = self.spec["n"] if self.plan is None else self.plan["val"]
        self.target, self.tvalid = k + int(round(val / DT)) + self.shift, True
        if self.fresh:
            self.backoff = 20

    def note_event(self):
        """Событие от симулятора (старые варианты и режим oracle)."""
        if self.swap_step is not None:
            if self.waiting and self.obs["k"] >= self.swap_step:
                self.set_event(self.swap_step)
        elif self.waiting and not self.watched and self.obs["signal_on"]:
            self.set_event(self.obs["k"])

    def see(self, k, p, thr=0.5):
        """Кадр шага k с уверенностью наблюдателя p. Событие — первый из двух подряд уверенных кадров."""
        if self.waiting and self.wprev is not None and self.wprev[1] > thr and p > thr:
            self.set_event(self.wprev[0])
        self.wprev = (k, p)

    @property
    def k(self):
        return self.obs["k"]


def hold_pose(a, thr):
    """Чанк a (H, 8) означает «стоять», если после первых 0,5 с все команды рукам лежат в пределах thr радиан
    от позы, к которой чанк сходится, а схват не меняет состояние. Возвращает эту позу как команду и признак."""
    hold = a[40:, :7].mean(0)
    grip = 1.0 if a[:, 7].mean() > 0 else -1.0
    still = bool(np.abs(a[10:, :7] - hold).max() < thr and np.abs(a[:, 7] - grip).max() < 0.7)
    return np.concatenate([hold, [grip]]).astype(np.float32), still


def summarize(rs):
    err = np.array([r["err"] for r in rs if r["err"] is not None])
    a = np.abs(err)
    n = len(rs)
    out = dict(n=n, placed=len(err) / n, grasped=float(np.mean([r["grasped_at"] is not None for r in rs])),
               rest=float(np.mean([r["rest_on_red"] for r in rs])),
               false_start=float(np.mean([r["false_start"] for r in rs])),
               pre_disp_cm=float(np.median([r["pre_disp"] for r in rs]) * 100),
               post_move=float(np.mean([r["post_move"] for r in rs])),
               mikasa=float(np.mean([r["mikasa_success"] for r in rs])),
               infer=float(np.mean([r["n_infer"] for r in rs])), slept=float(np.mean([r["slept"] for r in rs])))
    for tol, key in ((0.15, "in_015"), (0.5, "in_05"), (1.0, "in_1")):
        out[key] = float(np.sum(a <= tol + 1e-9) / n)
    if len(err):
        out.update(med_abs=float(np.median(a)), p90_abs=float(np.quantile(a, 0.9)), bias=float(np.median(err)),
                   early=float(np.sum(err < -0.5) / n), late=float(np.sum(err > 0.5) / n))
    return out


def plan_summary(rs):
    """Разбор по частям: якорь, число, момент события (наблюдатель), итог — по видам якоря."""
    out = {}
    ok_anchor = [(r["anchor_hat"] == (0 if r["anchor"] == "now" else 1)) for r in rs]
    out["anchor_ok"] = float(np.mean(ok_anchor))
    out["number_ok"] = float(np.mean([abs(r["val_hat"] - r["n"]) < 1e-6 for r in rs]))
    lamp = [r for r in rs if r["anchor"] != "now"]
    if lamp:
        ev_err = [None if r["event_hat"] < 0 else r["event_hat"] - r["signal_step"] for r in lamp]
        out["event_found"] = float(np.mean([x is not None for x in ev_err]))
        out["event_exact"] = float(np.mean([x == 0 for x in ev_err]))
        out["event_within1"] = float(np.mean([x is not None and abs(x) <= 1 for x in ev_err]))
        other = [r["lamp_y"] if r["anchor"] == "green" else r["lamp_g"] for r in lamp]
        out["event_on_other_lamp"] = float(np.mean([r["event_hat"] >= 0 and abs(r["event_hat"] - o) <= 1
                                                    and abs(r["event_hat"] - r["signal_step"]) > 1 for r, o in zip(lamp, other)]))
    for a in ("now", "green", "yellow"):
        sub = [r for r in rs if r["anchor"] == a]
        if sub:
            out[f"in_015_{a}"] = float(np.mean([r["err"] is not None and abs(r["err"]) <= 0.15 + 1e-9 for r in sub]))
    if any("role_hat" in r for r in rs):          # вариант role: роль намерения и итог по ролям
        out["role_ok"] = float(np.mean([r["role_hat"] == r["role"] for r in rs]))
        for role in ROLES:
            sub = [r for r in rs if r["role"] == role]
            if sub:
                out[f"in_015_{role}"] = float(np.mean([r["err"] is not None and abs(r["err"]) <= 0.15 + 1e-9 for r in sub]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", default="seen")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--sleep", type=int, default=0)
    ap.add_argument("--margin", type=float, default=3.0, help="за сколько секунд до намерения просыпаться")
    ap.add_argument("--still", type=float, default=0.08, help="порог неподвижности чанка, рад")
    ap.add_argument("--after", type=float, default=8.0, help="сколько секунд после цели длится эпизод")
    ap.add_argument("--tag", default="")
    ap.add_argument("--indices", default=None, help="номера эпизодов через запятую вместо --start/--n")
    ap.add_argument("--record", default=None, help="папка, куда записать ролики эпизодов")
    ap.add_argument("--title", default="", help="заголовок в ролике")
    ap.add_argument("--mode", default="self", choices=["self", "oracle"], help="вариант plan: кто пишет линию времени")
    ap.add_argument("--watcher", default="runs/watch/watcher.pt")
    ap.add_argument("--shift", type=float, default=0.0, help="вмешательство: сдвиг момента намерения на линии времени, с")
    ap.add_argument("--erase", type=int, default=0, help="вмешательство: намерения на линии времени нет")
    ap.add_argument("--swap", type=int, default=0, help="вмешательство: событием записывается загорание другой лампы")
    ap.add_argument("--force_role", default=None, choices=ROLES, help="вмешательство: роль на линии времени (вариант role)")
    ap.add_argument("--trace", type=int, default=0, help="диагностика: писать путь схвата до события и решения исполнителя")
    ap.add_argument("--fresh_backoff", type=int, default=0, help="диагностика: сбрасывать интервал проверок сна при событии")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    variant, sat = targs["variant"], targs["sat"]
    dev = "cuda"
    policy = build_policy(variant, dev)
    missing = policy.load_state_dict(ck["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    policy.eval()
    tok = Tokenizer(policy)
    stats = Stats(**ck["stats"])
    use_event = variant != "none"
    plan_v = variant in PLAN_VARIANTS
    role_v = variant == "role"
    ts = TextStates(policy) if plan_v else None
    shift_steps = int(round(args.shift / DT))
    interv = bool(shift_steps or args.erase or args.swap or args.force_role)
    assert not interv or plan_v, "вмешательства в линию времени есть только у вариантов plan и role"
    assert not interv or not args.sleep, "вмешательства проверяются без сна"
    assert not args.swap or args.mode == "oracle", "--swap: шаг другой лампы берётся из симулятора, нужен --mode oracle"
    assert not args.force_role or role_v, "--force_role только для варианта role"
    watcher = None
    if plan_v and args.mode == "self":
        watcher = Watcher(din=policy.model.vlm_with_expert.config.text_config.hidden_size).to(dev).eval()
        watcher.load_state_dict(torch.load(args.watcher, map_location="cpu")["state"])

    @torch.no_grad()
    def make_plan(spec):
        """Что модель решила по тексту инструкции (self) или что было задано (oracle)."""
        if args.mode == "oracle":
            role = args.force_role or spec.get("role", "place")
            return dict(mode="oracle", anchor=0 if spec["anchor"] == "now" else 1, num=0, val=spec["n"],
                        role=ROLES.index(role))
        st = ts([spec["instruction"]], dev)
        out = policy.planner(*st[:4])
        a, n = int(out[0].argmax(-1)), int(out[1].argmax(-1))
        r = int(out[2].argmax(-1)) if len(out) > 2 else 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qv = watcher.query(st[0], st[1]).float()
        if args.force_role:
            r = ROLES.index(args.force_role)
        return dict(mode="self", anchor=a, num=n, val=float(st[4][0, n]), qv=qv, role=r)
    margin = int(round(args.margin / DT))
    after = int(round(args.after / DT))

    idx = [int(x) for x in args.indices.split(",")] if args.indices else [args.start + i for i in range(args.n)]
    args.n = len(idx)
    specs = [make_spec(args.suite, i) for i in idx]
    if args.record:
        os.makedirs(args.record, exist_ok=True)
        for sp in specs:
            sp["record"] = os.path.abspath(os.path.join(args.record, f"{args.suite}_{sp['index']:04d}.mp4"))
            sp["title"] = args.title
    if args.trace:
        for sp in specs:
            sp["trace"] = True
    todo = list(specs)
    tmp = tempfile.mkdtemp(prefix="chrono_eval_")
    workers = [Worker(i, tmp) for i in range(min(args.workers, args.n))]
    for w in workers:
        w.connect()
    eps = [None] * len(workers)
    results, t0 = [], time.time()

    def start(i):
        if todo:
            spec = todo.pop(0)
            workers[i].conn.send(("reset", spec))
            eps[i] = Episode(spec, unpack(workers[i].conn.recv()), make_plan(spec) if plan_v else None,
                             shift=shift_steps, swap=bool(args.swap))
            eps[i].fresh = bool(args.fresh_backoff)
        else:
            eps[i] = None

    for i in range(len(workers)):
        start(i)

    while any(e is not None for e in eps):
        # 1. пересчёт для тех, у кого нет команд
        need = [i for i, e in enumerate(eps) if e is not None and not e.queue and e.sleep is None and e.watch_left <= 0]
        if need:
            es = [eps[i] for i in need]
            batch = make_batch(policy, tok, stats, variant, sat,
                               np.stack([e.obs["base"] for e in es]), np.stack([e.obs["hand"] for e in es]),
                               np.stack([e.obs["qpos"] for e in es]), [e.k for e in es], [e.sig for e in es],
                               [e.target for e in es], [e.spec["instruction"] for e in es], dev)
            if plan_v:
                with torch.no_grad():
                    plan_timeline(policy, ts([e.spec["instruction"] for e in es], dev), [e.sig for e in es],
                                  [e.k for e in es], sat, dev,
                                  force=[(e.plan["anchor"], e.plan["num"]) + ((e.plan["role"],) if role_v else ())
                                         for e in es],
                                  shift=np.full(len(es), shift_steps) if shift_steps else None,
                                  erase=np.ones(len(es), dtype=bool) if args.erase else None)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                images, img_masks = policy.prepare_images(batch)
                state = policy.prepare_state(batch)
                act = policy.model.sample_actions(images, img_masks, batch["observation.language.tokens"],
                                                  batch["observation.language.attention_mask"], state)
            act = stats.unnorm_action(act[:, :, :8].float().cpu().numpy())
            for e, a in zip(es, act):
                e.n_infer += 1
                hold, still = hold_pose(a, args.still)
                if args.sleep and still:
                    pending = (e.sig >= 0 or e.tvalid) and e.tvalid and e.target - margin > e.k
                    if plan_v:
                        pending = e.tvalid and e.target - margin > e.k
                    if pending:                       # сон до своего намерения
                        e.log.append([e.k, 1, "sleep_intent", e.target - margin - e.k])
                        e.sleep = (hold, e.target - margin - e.k, False)
                    elif e.watched and e.waiting:     # сон без срока, будит обученный наблюдатель: смотреть кадры
                        e.log.append([e.k, 1, "watch", e.backoff])
                        e.watch_left, e.hold = e.backoff, hold
                        e.backoff = min(e.backoff * 2, 1200)
                    else:                             # сон без срока: проверки всё реже
                        e.log.append([e.k, 1, "sleep_open", e.backoff])
                        e.sleep = (hold, e.backoff, use_event and e.sig < 0)
                        e.backoff = min(e.backoff * 2, 1200)
                else:
                    e.backoff = 20
                    n = args.replan
                    if variant == "ext" and e.sig >= 0:  # noqa: SIM102       # внешний таймер: пересчёт ровно в момент срабатывания
                        fire = e.target - EXT_LEAD
                        if e.k < fire < e.k + n:
                            n = fire - e.k
                    e.log.append([e.k, int(still), "run", n])
                    e.queue = list(a[:n])
        # 2. шаги симуляторов (все процессы работают одновременно)
        active = [i for i, e in enumerate(eps) if e is not None]
        got = {}                                       # кадры для наблюдателя: i -> [(шаг, base, hand)]
        for i in active:
            e = eps[i]
            if args.record and e.plan is not None:     # подписи ролика: что думает модель
                workers[i].conn.send(("note", dict(anchor=e.plan["anchor"], val=e.plan["val"], color=e.spec["anchor"],
                                                   ev=e.sig if e.plan["anchor"] == 1 else -1,
                                                   tgt=e.target if e.tvalid else None,
                                                   role=ROLES[e.plan["role"]] if role_v else None)))
            stop = use_event and e.waiting and not e.watched     # симулятор останавливает на событии (знание симулятора)
            if e.swap_step is not None:                           # подмена события: пересчёт ровно на шаге другой лампы
                stop = False
                if e.waiting and e.queue:
                    e.queue = e.queue[:max(1, e.swap_step - e.k)]
            want = e.watched and e.waiting                        # наблюдатель смотрит каждый кадр
            if e.sleep is not None:
                a, n, ev = e.sleep
                workers[i].conn.send(("sleep", np.asarray(a, dtype=np.float32).tobytes(), int(n), ev))
            elif e.watch_left > 0:
                n = min(10, e.watch_left)
                e.watch_left -= n
                workers[i].conn.send(("run", np.stack([e.hold] * n).astype(np.float32).tobytes(), False, True))
            else:
                workers[i].conn.send(("run", np.stack(e.queue).astype(np.float32).tobytes(), stop, want))
        for i in active:
            e = eps[i]
            msg = workers[i].conn.recv()
            o, done = msg[0], msg[1]
            if len(msg) > 2:
                got[i] = msg[2]
            e.obs = unpack(o)
            if e.sleep is not None:
                e.slept += done
                e.sleep = None
            e.queue = []
            e.note_event()
        if got:                                        # наблюдатель на всех новых кадрах
            items = [(i, k, b, h) for i, fr in got.items() for k, b, h in fr]
            ps = []
            for j in range(0, len(items), 96):
                part = items[j:j + 96]
                base = np.stack([np.frombuffer(b, dtype=np.uint8).reshape(128, 128, 3) for _, _, b, _ in part])
                hand = np.stack([np.frombuffer(h, dtype=np.uint8).reshape(128, 128, 3) for _, _, _, h in part])
                qv = torch.cat([eps[i].plan["qv"] for i, _, _, _ in part])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ps.append(torch.sigmoid(watcher(qv, vision_tokens(policy, base, hand, dev))).float().cpu().numpy())
            for (i, k, _, _), p in zip(items, np.concatenate(ps)):
                eps[i].see(k, float(p))
            for i in got:
                if not eps[i].waiting:
                    eps[i].watch_left = 0              # событие найдено: разбудить модель
        for i in active:
            e = eps[i]
            # конец эпизода: прошло --after секунд после цели (или после сигнала + N, если сигнал не замечен)
            true_t = e.spec["signal_step"] + e.spec["delay_steps"]
            end = (max(true_t, e.target) if (e.sig >= 0 or e.tvalid) else true_t) + after
            if e.k >= end:
                workers[i].conn.send(("result",))
                r = workers[i].conn.recv()
                r.update(n_infer=e.n_infer, slept=e.slept)
                if e.plan is not None:
                    r.update(anchor=e.spec["anchor"], held=e.spec["held"], lamp_g=e.spec["lamp_g"], lamp_y=e.spec["lamp_y"],
                             instruction=e.spec["instruction"], mode=e.plan["mode"], anchor_hat=e.plan["anchor"],
                             val_hat=e.plan["val"], event_hat=e.sig, target_hat=e.target if e.tvalid else None)
                    if role_v:
                        r.update(role=e.spec.get("role", "place"), role_hat=ROLES[e.plan["role"]])
                    if interv:
                        r.update(shift_steps=e.shift, erased=bool(args.erase), swap_step=e.swap_step)
                if args.trace:                         # одной строкой, чтобы файл результата не разрастался
                    r["calls"] = json.dumps(e.log, separators=(",", ":"))
                    if "trace" in r:
                        r["trace"] = json.dumps(r["trace"], separators=(",", ":"))
                results.append(r)
                if len(results) % 8 == 0:
                    print(f"  готово {len(results)}/{args.n}, {time.time() - t0:.0f} с", flush=True)
                start(i)

    for w in workers:
        w.close()
    s = summarize(results)
    s.update(ckpt=args.ckpt, suite=args.suite, sleep=args.sleep, replan=args.replan, variant=variant,
             seconds=round(time.time() - t0))
    if interv:
        s.update(shift=args.shift, erase=args.erase, swap=args.swap, force_role=args.force_role)
    if args.trace or args.fresh_backoff:
        s.update(trace=args.trace, fresh_backoff=args.fresh_backoff)
    name = os.path.basename(os.path.dirname(args.ckpt)) + "_" + os.path.basename(args.ckpt).replace(".pt", "")
    os.makedirs("results", exist_ok=True)
    if plan_v:
        args.tag = f"_{args.mode}" + args.tag
        s.update(plan_summary(results))
    fn = f"results/{name}__{args.suite}__{'sleep' if args.sleep else 'awake'}{args.tag}.json"
    with open(fn, "w") as f:
        json.dump(dict(summary=s, episodes=results), f, ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))
    print("записано", fn)


if __name__ == "__main__":
    main()
