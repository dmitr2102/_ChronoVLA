"""Наблюдатель шага 1б: запрос — кусок фразы с событием, закодированный отдельно от остальной команды.
Окружение chronovla-train.

Наблюдатель (model.Watcher) получает запрос — состояния языковой части SmolVLA для фразы вида «the green lamp
lights up» — и кадр обеих камер (замороженные зрительные токены SmolVLA) и решает, наступило ли событие (горит ли
названная лампа). Разметка — состояние ламп из симулятора. Обучение — на формулировках группы train (cmds.EVENTS);
проверка — на отложенных эпизодах и на формулировках каждой группы, включая те, которых в обучении не было.
Момент события при работе — первый из двух подряд кадров с уверенностью больше 0,5.

  python train_watch2.py --data data/raw_mtrain --name watch_m --steps 3000
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from cmds import EVENTS
from model import PhraseStates, Watcher, build_policy, vision_tokens
from train2 import Demos2, frames

COLORS = ("green", "yellow")


def fire_step(p, thr=0.5):
    ok = (p[:-1] > thr) & (p[1:] > thr)
    return int(np.argmax(ok)) if ok.any() else -1


@torch.no_grad()
def event_check(watcher, policy, ph, eps, dev, bs=128):
    """Для каждого отложенного эпизода, цвета и формулировки: ошибка момента события в шагах."""
    rows = []
    groups = [(g, f) for g, fs in EVENTS.items() for f in fs]
    for ep in eps:
        T = ep["T"]
        n = min(T, max(ep["lamp"].values()) + 20)
        vis = []
        for i in range(0, n, bs):
            fr = [frames(ep, j) for j in range(i, min(n, i + bs))]
            vis.append(vision_tokens(policy, np.stack([f[0] for f in fr]), np.stack([f[1] for f in fr]), dev))
        vis = torch.cat(vis)
        for g, f in groups:
            for c, col in enumerate(COLORS):
                hs, mask = ph.batch([f.format(c=col)], dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    qv = watcher.query(hs, mask)
                    p = torch.cat([torch.sigmoid(watcher(qv.expand(len(v), -1), v)).float() for v in vis.split(bs)]).cpu().numpy()
                fire, sig, other = fire_step(p), ep["lamp"][col], ep["lamp"][COLORS[1 - c]]
                rows.append(dict(index=ep["spec"]["index"], group=g, color=col, sig=sig if sig < n else None, fire=fire,
                                 err=None if (fire < 0 or sig >= n) else fire - sig,
                                 false_fire=bool(sig >= n and fire >= 0), other_first=bool(other < sig)))
    return rows


def summary(rows):
    out = {}
    for g in EVENTS:
        r = [x for x in rows if x["group"] == g and x["sig"] is not None]
        nf = [x for x in rows if x["group"] == g and x["sig"] is None]
        err = np.array([x["err"] for x in r if x["err"] is not None])
        ob = [x for x in r if x["other_first"]]
        out[g] = dict(n=len(r), fired=len(err) / max(1, len(r)), exact=float(np.sum(err == 0)) / max(1, len(r)),
                      within1=float(np.sum(np.abs(err) <= 1)) / max(1, len(r)), early=float(np.sum(err < -1)) / max(1, len(r)),
                      late=float(np.sum(err > 1)) / max(1, len(r)),
                      exact_other_first=float(np.mean([x["err"] == 0 for x in ob] or [np.nan])), n_other_first=len(ob),
                      no_event=len(nf), false_fire=float(np.mean([x["false_fire"] for x in nf] or [np.nan])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw_mtrain")
    ap.add_argument("--name", default="watch_m")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=int, default=100, help="сколько последних эпизодов оставить для проверки")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join("runs", args.name)
    assert not os.path.exists(os.path.join(out, "watcher.pt")), f"{out}: веса уже есть, новому прогону — новое имя"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    ds = Demos2(args.data, args.limit)
    train, val = ds.eps[:-args.val], ds.eps[-args.val:]
    print(f"эпизодов: обучение {len(train)}, проверка {len(val)}", flush=True)
    policy = build_policy("none", dev).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    ph = PhraseStates(policy)
    watcher = Watcher(din=policy.model.vlm_with_expert.config.text_config.hidden_size).to(dev)
    opt = torch.optim.AdamW(watcher.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    os.makedirs(out, exist_ok=True)
    t0, acc, ls = time.time(), [], []
    for step in range(1, args.steps + 1):
        # половина пакета — кадры около загорания любой из ламп, половина — любые; лампа и формулировка случайны
        bb, hh, yy, tx = [], [], [], []
        for i in range(args.batch):
            ep = train[rng.integers(len(train))]
            T, c = ep["T"], int(rng.integers(2))
            edges = [s for s in ep["lamp"].values() if s < T]
            if i < args.batch // 2 and edges:
                j = int(np.clip(edges[rng.integers(len(edges))] + rng.integers(-6, 7), 0, T - 1))
            else:
                j = int(rng.integers(T))
            b, h = frames(ep, j)
            bb.append(b)
            hh.append(h)
            yy.append(float(ep["lamps"][j, c]))
            tx.append(EVENTS["train"][rng.integers(len(EVENTS["train"]))].format(c=COLORS[c]))
        hs, mask = ph.batch(tx, dev)
        vis = vision_tokens(policy, np.stack(bb), np.stack(hh), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = watcher(watcher.query(hs, mask), vis)
        y = torch.as_tensor(np.array(yy, dtype=np.float32), device=dev)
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
    rows = event_check(watcher, policy, ph, val, dev)
    s = summary(rows)
    for g, x in s.items():
        print(g, json.dumps(x, ensure_ascii=False))
    with open(os.path.join(out, "event_check.json"), "w") as f:
        json.dump(dict(summary=s, rows=rows), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
