"""Обучение SmolVLA на демонстрациях ChronoTransfer. Окружение chronovla-train.

  PYTHONNOUSERSITE=1 env -u PYTHONPATH ~/miniconda3/envs/chronovla-train/bin/python -W ignore train.py --name ours --variant ours
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

import torch.nn.functional as F

from model import (H, PLAN_VARIANTS, ROLES, VARIANTS, Stats, TextStates, Tokenizer, build_policy, extra_state, make_batch, plan_timeline,
                   trainable_state)


class Demos:
    """Демонстрации в памяти. Кадры хранятся без повторов, как их записал sim.py."""

    def __init__(self, root, limit=None):
        files = sorted(glob.glob(os.path.join(root, "ep_*.npz")))[:limit]
        assert files, f"нет эпизодов в {root}"
        self.eps = []
        ep_id, frame, informative, distr = [], [], [], []
        for e, f in enumerate(files):
            d = np.load(f)
            spec = json.loads(str(d["spec"]))
            a = d["action"].astype(np.float32)
            T = len(a)
            sig = spec["signal_step"]
            dual = bool(spec.get("dual"))
            if dual:   # две лампы: якорь — названная лампа или «сейчас» (шаг 0)
                assert spec["anchor"] == "now" or bool(d["lamps"][sig, ("green", "yellow").index(spec["anchor"])])
            else:
                assert bool(d["signal_on"][sig]) and not bool(d["signal_on"][sig - 1])
            self.eps.append(dict(base_u=d["base_u"], base_i=d["base_i"], hand_u=d["hand_u"], hand_i=d["hand_i"],
                                 qpos=d["qpos"].astype(np.float32), action=a, T=T, sig=sig,
                                 target=sig + spec["delay_steps"], text=spec["instruction"], dual=dual,
                                 now=dual and spec["anchor"] == "now", role=ROLES.index(spec.get("role", "place"))))
            # кадр «содержательный», если в ближайшие H шагов команда меняется
            ch = np.abs(a[1:] - a[:-1]).max(1) > 1e-6                     # изменение между шагами j и j+1
            cs = np.concatenate([[0], np.cumsum(ch)])
            j = np.arange(T)
            moving = cs[np.minimum(j + H - 1, T - 1)] - cs[j] > 0
            moving &= j >= sig                                           # до сигнала метка — «стоять» (см. chunk)
            # кадр «с помехой»: названная лампа ещё не загорелась, а другая уже горит (метка там — «стоять»)
            if dual and spec["anchor"] != "now" and "lamps" in d.files:
                other = 1 - ("green", "yellow").index(spec["anchor"])
                dis = d["lamps"][:T, other].astype(bool) & (j < sig)
            else:
                dis = np.zeros(T, dtype=bool)
            ep_id.append(np.full(T, e))
            frame.append(j)
            informative.append(moving)
            distr.append(dis)
        self.ep_id = np.concatenate(ep_id)
        self.frame = np.concatenate(frame)
        self.inf_idx = np.where(np.concatenate(informative))[0]
        self.distr_idx = np.where(np.concatenate(distr))[0]
        self.n = len(self.frame)

    def chunk(self, ep, j):
        """Метка для кадра j: H будущих команд. До сигнала робот не знает, когда он будет,
        поэтому метка — стоять все H шагов, даже если в записи сигнал наступает раньше."""
        a = ep["action"]
        if j < ep["sig"]:
            return np.repeat(a[j:j + 1], H, 0)
        out = a[j:j + H]
        if len(out) < H:
            out = np.concatenate([out, np.repeat(a[-1:], H - len(out), 0)])
        return out

    def known(self, ep, j):
        """Что робот знает на кадре j: шаг сигнала (или -1) и шаг цели. При якоре «сейчас» события нет,
        а намерение известно с начала."""
        if ep.get("now"):
            return -1, ep["target"]
        return (ep["sig"], ep["target"]) if j >= ep["sig"] else (-1, 0)

    def stats(self, variant):
        q = np.concatenate([e["qpos"] for e in self.eps])
        k0 = self.frame
        sig = np.concatenate([np.where(np.arange(e["T"]) >= e["sig"], e["sig"], -1) for e in self.eps])
        tgt = np.concatenate([np.full(e["T"], e["target"]) for e in self.eps])
        st = np.concatenate([q, extra_state(k0, sig, tgt, variant)], -1)
        a = np.concatenate([e["action"] for e in self.eps])
        return Stats(st.mean(0), np.maximum(st.std(0), 1e-3), a.mean(0), np.maximum(a.std(0), 1e-3))

    def sample(self, bs, rng, frac_inf=0.5, frac_idle=0.0, frac_distr=0.0):
        """Половина пакета — кадры, где скоро движение; frac_idle — кадры «после конца» (см. ниже);
        frac_distr — кадры «лампа-помеха горит, названная ещё нет» (берутся за счёт случайных; при 0
        порядок обращений к генератору случайных чисел прежний); остальное — случайные кадры."""
        n_inf, n_idle = int(bs * frac_inf), int(round(bs * frac_idle))
        n_distr = int(round(bs * frac_distr))
        idx = np.concatenate([rng.choice(self.inf_idx, n_inf), rng.integers(0, self.n, bs - n_inf - n_idle - n_distr)])
        if n_distr:
            idx = np.concatenate([idx, rng.choice(self.distr_idx, n_distr)])
        items = [(self.eps[self.ep_id[i]], int(self.frame[i]), int(self.frame[i])) for i in idx]
        # Демонстрация кончается через ~2 с после цели, а робот продолжает существовать. Сцена после
        # конца неподвижна, поэтому такие кадры можно достроить: последнее наблюдение, более позднее
        # время, метка «стоять». Задержка до 40 с — дальше признаки времени всё равно насыщаются.
        for _ in range(n_idle):
            ep = self.eps[rng.integers(len(self.eps))]
            extra = int(np.exp(rng.uniform(0, np.log(800))))
            items.append((ep, ep["T"] - 1, ep["T"] - 1 + extra))
        out = dict(base=[], hand=[], qpos=[], k0=[], sig=[], target=[], texts=[], actions=[], y_anchor=[], y_role=[])
        for ep, j, k0 in items:
            sig, tgt = self.known(ep, j)
            out["base"].append(ep["base_u"][ep["base_i"][j]])
            out["hand"].append(ep["hand_u"][ep["hand_i"][j]])
            out["qpos"].append(ep["qpos"][j])
            out["k0"].append(k0)
            out["sig"].append(sig)
            out["target"].append(tgt)
            out["texts"].append(ep["text"])
            out["actions"].append(self.chunk(ep, j))
            out["y_anchor"].append(0 if ep.get("now") else 1)
            out["y_role"].append(ep["role"])
        return {k: (v if k == "texts" else np.stack(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=VARIANTS, default="ours")
    ap.add_argument("--data", default="data/raw_train")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--sat", type=float, default=30.0)
    ap.add_argument("--idle", type=float, default=0.1, help="доля кадров «после конца эпизода: стоять»")
    ap.add_argument("--distr", type=float, default=0.0,
                    help="доля кадров «лампа-помеха горит, названная ещё нет» в пакете (0 — как раньше)")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sup", type=float, default=1.0, help="вариант plan: вес подсказок для указателей (0 — без подсказок)")
    ap.add_argument("--bench", type=int, default=0, help="сделать столько шагов и напечатать скорость и память")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    t0 = time.time()
    ds = Demos(args.data, args.limit)
    stats = ds.stats(args.variant)
    print(f"эпизодов {len(ds.eps)}, кадров {ds.n}, содержательных {len(ds.inf_idx)}, с помехой до события {len(ds.distr_idx)}; "
          f"загрузка {time.time() - t0:.0f} с", flush=True)
    policy = build_policy(args.variant, dev)
    tok = Tokenizer(policy)
    ts = TextStates(policy) if args.variant in PLAN_VARIANTS else None
    params = [p for p in policy.parameters() if p.requires_grad]
    print(f"обучаемых параметров {sum(p.numel() for p in params) / 1e6:.1f} млн из "
          f"{sum(p.numel() for p in policy.parameters()) / 1e6:.1f} млн", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    total = args.bench or args.steps

    def lr_at(s):
        if s < args.warmup:
            return (s + 1) / args.warmup
        p = (s - args.warmup) / max(1, total - args.warmup)
        return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    out = os.path.join("runs", args.name)
    os.makedirs(out, exist_ok=True)
    policy.train()
    torch.cuda.reset_peak_memory_stats()
    t0, acc, log = time.time(), [], open(os.path.join(out, "train.log"), "a")
    acc_ptr, acc_role = [], []
    for step in range(1, total + 1):
        b = ds.sample(args.batch, rng, frac_idle=args.idle, frac_distr=args.distr)
        batch = make_batch(policy, tok, stats, args.variant, args.sat, b["base"], b["hand"], b["qpos"],
                           b["k0"], b["sig"], b["target"], b["texts"], dev, actions=b["actions"])
        l_ptr = None
        if args.variant in PLAN_VARIANTS:
            pout = plan_timeline(policy, ts(b["texts"], dev), b["sig"], b["k0"], args.sat, dev)
            al, nl = pout[0], pout[1]
            y = torch.as_tensor(b["y_anchor"], device=dev)
            # подсказка числа: число в инструкции одно, поэтому указатель числа здесь всегда 0
            l_ptr = F.cross_entropy(al.float(), y) + F.cross_entropy(nl.float(), torch.zeros_like(y))
            acc_ptr.append(float((al.argmax(-1) == y).float().mean()))
            if len(pout) > 2:                      # вариант role: подсказка роли
                yr = torch.as_tensor(b["y_role"], device=dev)
                l_ptr = l_ptr + F.cross_entropy(pout[2].float(), yr)
                acc_role.append(float((pout[2].argmax(-1) == yr).float().mean()))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            loss, _ = policy.forward(batch)
        if l_ptr is not None and args.sup > 0:
            loss = loss + args.sup * l_ptr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        acc.append(float(loss))
        if step % 100 == 0 or step == total:
            el = time.time() - t0
            msg = (f"шаг {step:6d}/{total} потеря {np.mean(acc):.4f} lr {sched.get_last_lr()[0]:.2e} "
                   f"{step / el:.2f} шаг/с осталось {(total - step) / (step / el) / 60:.0f} мин "
                   f"память {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ"
                   + (f" якорь верно {np.mean(acc_ptr):.3f}" if acc_ptr else "")
                   + (f" роль верно {np.mean(acc_role):.3f}" if acc_role else ""))
            acc_ptr, acc_role = [], []
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            acc = []
        if not args.bench and (step % args.save_every == 0 or step == total or step == 1000):
            torch.save(dict(state=trainable_state(policy), stats=stats.to_dict(), args=vars(args), step=step),
                       os.path.join(out, f"step_{step:06d}.pt"))


if __name__ == "__main__":
    main()
