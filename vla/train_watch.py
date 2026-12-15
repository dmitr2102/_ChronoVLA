"""Обучение наблюдателя событий (METHOD.md, разд. 4.3; стадия 2 «Восприятие» из разд. 7.3). Окружение chronovla-train.

Наблюдатель получает запрос из инструкции (замороженные состояния языковой части SmolVLA) и кадр обеих камер
(замороженные зрительные токены SmolVLA) и решает, горит ли лампа, названная в инструкции. Разметка — состояние
ламп из симулятора. Момент события при работе — первый из двух подряд кадров, где наблюдатель уверен больше 0,5.

  python train_watch.py --data data/raw_dtrain --steps 3000
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import TextStates, Watcher, build_policy, vision_tokens

COLORS = ("green", "yellow")


def load(root):
    eps = []
    for f in sorted(glob.glob(os.path.join(root, "ep_*.npz"))):
        d = np.load(f)
        spec = json.loads(str(d["spec"]))
        if spec["anchor"] == "now":       # в инструкции нет события — наблюдателю нечего искать
            continue
        c = COLORS.index(spec["anchor"])
        eps.append(dict(base_u=d["base_u"], base_i=d["base_i"], hand_u=d["hand_u"], hand_i=d["hand_i"],
                        lab=d["lamps"][:, c].astype(np.float32), other=d["lamps"][:, 1 - c],
                        text=spec["instruction"], sig=spec["signal_step"], spec=spec))
    return eps


def frames(ep, js):
    return ep["base_u"][ep["base_i"][js]], ep["hand_u"][ep["hand_i"][js]]


def fire_step(p, thr=0.5):
    """Первый шаг j, где p[j] и p[j+1] больше порога; -1, если такого нет."""
    ok = (p[:-1] > thr) & (p[1:] > thr)
    return int(np.argmax(ok)) if ok.any() else -1


@torch.no_grad()
def event_check(watcher, policy, ts, eps, dev, bs=128):
    """Для каждого эпизода — наблюдатель на всех кадрах от начала до события + 1 с: ошибка момента в шагах."""
    out = []
    for ep in eps:
        js = np.arange(0, min(len(ep["lab"]), ep["sig"] + 20))
        hs, mask, *_ = ts([ep["text"]], dev)
        qv = watcher.query(hs, mask)
        ps = []
        for i in range(0, len(js), bs):
            b, h = frames(ep, js[i:i + bs])
            vis = vision_tokens(policy, b, h, dev)
            ps.append(torch.sigmoid(watcher(qv.expand(len(b), -1), vis)).float().cpu().numpy())
        p = np.concatenate(ps)
        f = fire_step(p)
        other_first = int(np.argmax(ep["other"])) if ep["other"].any() else -1
        out.append(dict(index=ep["spec"]["index"], sig=ep["sig"], fire=f, err=None if f < 0 else f - ep["sig"],
                        other_on=other_first, other_before=0 <= other_first < ep["sig"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw_dtrain")
    ap.add_argument("--name", default="watch")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=float, default=0.1, help="доля эпизодов для проверки")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    eps = load(args.data)
    n_val = max(1, int(len(eps) * args.val))
    train, val = eps[:-n_val], eps[-n_val:]
    print(f"эпизодов с событием: обучение {len(train)}, проверка {len(val)}", flush=True)
    policy = build_policy("none", dev).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    ts = TextStates(policy)
    watcher = Watcher(din=policy.model.vlm_with_expert.config.text_config.hidden_size).to(dev)
    opt = torch.optim.AdamW(watcher.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    out = os.path.join("runs", args.name)
    os.makedirs(out, exist_ok=True)
    t0, acc, ls = time.time(), [], []
    for step in range(1, args.steps + 1):
        # половина пакета — кадры около загорания любой из ламп (включая лампу-помеху), половина — любые
        bb, hh, yy, tx = [], [], [], []
        for i in range(args.batch):
            ep = train[rng.integers(len(train))]
            T = len(ep["lab"])
            if i < args.batch // 2:
                edges = [ep["sig"]] + ([int(np.argmax(ep["other"]))] if ep["other"].any() else [])
                j = int(np.clip(edges[rng.integers(len(edges))] + rng.integers(-6, 7), 0, T - 1))
            else:
                j = int(rng.integers(T))
            b, h = frames(ep, np.array([j]))
            bb.append(b[0]); hh.append(h[0]); yy.append(ep["lab"][j]); tx.append(ep["text"])
        hs, mask, *_ = ts(tx, dev)
        vis = vision_tokens(policy, np.stack(bb), np.stack(hh), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = watcher(watcher.query(hs, mask), vis)
        y = torch.as_tensor(np.array(yy), device=dev)
        loss = F.binary_cross_entropy_with_logits(logit.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(watcher.parameters(), 1.0)
        opt.step()
        sched.step()
        ls.append(float(loss))
        acc.append(float(((logit > 0).float() == y).float().mean()))
        if step % 100 == 0:
            el = time.time() - t0
            print(f"шаг {step}/{args.steps} потеря {np.mean(ls):.4f} верно {np.mean(acc):.4f} "
                  f"{step / el:.2f} шаг/с осталось {(args.steps - step) / (step / el) / 60:.0f} мин", flush=True)
            ls, acc = [], []
    torch.save(dict(state=watcher.state_dict(), args=vars(args)), os.path.join(out, "watcher.pt"))
    watcher.eval()
    r = event_check(watcher, policy, ts, val, dev)
    err = np.array([x["err"] for x in r if x["err"] is not None])
    s = dict(n=len(r), fired=len(err) / len(r), exact=float(np.mean(err == 0)) * len(err) / len(r),
             within1=float(np.mean(np.abs(err) <= 1)) * len(err) / len(r),
             early=float(np.mean(err < 0)) * len(err) / len(r), late2=float(np.mean(err > 1)) * len(err) / len(r),
             other_before=int(sum(x["other_before"] for x in r)),
             exact_when_other_before=float(np.mean([x["err"] == 0 for x in r if x["other_before"]] or [np.nan])))
    print(json.dumps(s, ensure_ascii=False))
    with open(os.path.join(out, "event_check.json"), "w") as f:
        json.dump(dict(summary=s, episodes=r), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
