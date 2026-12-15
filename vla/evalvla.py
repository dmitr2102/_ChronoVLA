"""Проверка обученной политики в замкнутом контуре. Окружение chronovla-train.

Политика работает здесь (на видеокарте), симуляторы — отдельными процессами в окружении
chronovla-sim; обмен идёт через сокеты (см. serve в sim.py).

  python evalvla.py --ckpt runs/ours/step_020000.pt --suite seen --n 64
  python evalvla.py --ckpt runs/ours/step_020000.pt --suite w600 --n 32 --sleep 1

Исполнитель:
  * политика выдаёт чанк из 50 команд, исполняются первые --replan, затем пересчёт;
  * для всех вариантов, кроме none, наблюдатель (здесь — сам симулятор) сообщает о загорании
    лампы, и пересчёт делается сразу; момент цели считает код: момент сигнала плюс N;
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
from model import EXT_LEAD, Stats, Tokenizer, build_policy, make_batch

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
    def __init__(self, spec, obs):
        self.spec, self.obs = spec, obs
        self.sig = -1            # шаг, на котором наблюдатель увидел лампу
        self.target = 0          # шаг намерения: считает код
        self.queue = []          # команды к исполнению
        self.sleep = None        # (команда, число шагов, будить по событию)
        self.backoff = 20        # шагов до следующей проверки при сне без срока
        self.n_infer = 0
        self.slept = 0
        self.note_event()

    def note_event(self):
        if self.sig < 0 and self.obs["signal_on"]:
            self.sig = self.obs["k"]
            self.target = self.sig + self.spec["delay_steps"]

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
            eps[i] = Episode(spec, unpack(workers[i].conn.recv()))
        else:
            eps[i] = None

    for i in range(len(workers)):
        start(i)

    while any(e is not None for e in eps):
        # 1. пересчёт для тех, у кого нет команд
        need = [i for i, e in enumerate(eps) if e is not None and not e.queue and e.sleep is None]
        if need:
            es = [eps[i] for i in need]
            batch = make_batch(policy, tok, stats, variant, sat,
                               np.stack([e.obs["base"] for e in es]), np.stack([e.obs["hand"] for e in es]),
                               np.stack([e.obs["qpos"] for e in es]), [e.k for e in es], [e.sig for e in es],
                               [e.target for e in es], [e.spec["instruction"] for e in es], dev)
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
                    pending = e.sig >= 0 and e.target - margin > e.k
                    if pending:                       # сон до своего намерения
                        e.sleep = (hold, e.target - margin - e.k, False)
                    else:                             # сон без срока: проверки всё реже
                        e.sleep = (hold, e.backoff, use_event and e.sig < 0)
                        e.backoff = min(e.backoff * 2, 1200)
                else:
                    e.backoff = 20
                    n = args.replan
                    if variant == "ext" and e.sig >= 0:       # внешний таймер: пересчёт ровно в момент срабатывания
                        fire = e.target - EXT_LEAD
                        if e.k < fire < e.k + n:
                            n = fire - e.k
                    e.queue = list(a[:n])
        # 2. шаги симуляторов (все процессы работают одновременно)
        active = [i for i, e in enumerate(eps) if e is not None]
        for i in active:
            e = eps[i]
            if e.sleep is not None:
                a, n, ev = e.sleep
                workers[i].conn.send(("sleep", np.asarray(a, dtype=np.float32).tobytes(), int(n), ev))
            else:
                workers[i].conn.send(("run", np.stack(e.queue).astype(np.float32).tobytes(), use_event and e.sig < 0))
        for i in active:
            e = eps[i]
            o, done = workers[i].conn.recv()
            e.obs = unpack(o)
            if e.sleep is not None:
                e.slept += done
                e.sleep = None
            e.queue = []
            e.note_event()
            # конец эпизода: прошло --after секунд после цели (или после сигнала + N, если сигнал не замечен)
            end = (e.target if e.sig >= 0 else e.spec["signal_step"] + e.spec["delay_steps"]) + after
            if e.k >= end:
                workers[i].conn.send(("result",))
                r = workers[i].conn.recv()
                r.update(n_infer=e.n_infer, slept=e.slept)
                results.append(r)
                if len(results) % 8 == 0:
                    print(f"  готово {len(results)}/{args.n}, {time.time() - t0:.0f} с", flush=True)
                start(i)

    for w in workers:
        w.close()
    s = summarize(results)
    s.update(ckpt=args.ckpt, suite=args.suite, sleep=args.sleep, replan=args.replan, variant=variant,
             seconds=round(time.time() - t0))
    name = os.path.basename(os.path.dirname(args.ckpt)) + "_" + os.path.basename(args.ckpt).replace(".pt", "")
    os.makedirs("results", exist_ok=True)
    fn = f"results/{name}__{args.suite}__{'sleep' if args.sleep else 'awake'}{args.tag}.json"
    with open(fn, "w") as f:
        json.dump(dict(summary=s, episodes=results), f, ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))
    print("записано", fn)


if __name__ == "__main__":
    main()
