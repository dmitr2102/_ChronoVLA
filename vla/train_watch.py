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

from common import TEMPLATES2, TEMPLATES3, render2, render3
from model import TextStates, Watcher, build_policy, vision_tokens

COLORS = ("green", "yellow")


def load(root, use_now=True, seed=0):
    """Эпизоды с отсчётом от лампы — как есть. Эпизоды с якорем «сейчас» (use_now) — с инструкцией, где названа
    одна из ламп (обычная формулировка, не отложенная), и разметкой по настоящему состоянию этой лампы.
    Зачем: в эпизодах с якорем-лампой рука двигается только после события, и наблюдатель выучивает примету
    «рука пошла — лампа горит». В эпизодах с якорем «сейчас» рука движется при любом состоянии ламп."""
    rng = np.random.default_rng(seed)
    lamp_t = {c: [t for t in TEMPLATES2 if t["anchor"] == c and not t["held"]] for c in COLORS}
    lamp_t3 = {c: [t for t in TEMPLATES3 if t["anchor"] == c and not t["held"]] for c in COLORS}   # наборы с ролями
    eps = []
    for f in sorted(glob.glob(os.path.join(root, "ep_*.npz"))):
        d = np.load(f)
        spec = json.loads(str(d["spec"]))
        now = spec["anchor"] == "now"
        if now and not use_now:
            continue
        c = int(rng.integers(2)) if now else COLORS.index(spec["anchor"])
        lab = d["lamps"][:, c]
        lt, rd = (lamp_t3, render3) if "role" in spec else (lamp_t, render2)
        text = rd(lt[COLORS[c]][int(rng.integers(len(lt[COLORS[c]])))], spec["n"]) if now else spec["instruction"]
        eps.append(dict(base_u=d["base_u"], base_i=d["base_i"], hand_u=d["hand_u"], hand_i=d["hand_i"],
                        lab=lab.astype(np.float32), other=d["lamps"][:, 1 - c], qpos=d["qpos"],
                        text=text, sig=int(np.argmax(lab)) if lab.any() else len(lab), now=now, spec=spec))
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
        mv = np.linalg.norm(ep["qpos"][js] - ep["qpos"][0], axis=1) > 0.02
        off = ep["lab"][js] < 0.5
        out.append(dict(index=ep["spec"]["index"], now=ep["now"], sig=ep["sig"], fire=f,
                        err=None if (f < 0 or ep["sig"] >= len(ep["lab"])) else f - ep["sig"],
                        missed_none=bool(ep["sig"] >= len(ep["lab"]) and f >= 0),
                        other_on=other_first, other_before=0 <= other_first < ep["sig"],
                        moving_off=int((mv & off).sum()), moving_off_fp=int(((p > 0.5) & mv & off).sum())))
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
    ap.add_argument("--use_now", type=int, default=1, help="учить и на эпизодах с якорем «сейчас» (рука движется)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    eps = load(args.data, use_now=bool(args.use_now), seed=args.seed)
    n_val = max(1, int(len(eps) * args.val))
    train, val = eps[:-n_val], eps[-n_val:]
    print(f"эпизодов: обучение {len(train)} (из них с якорем «сейчас» {sum(e['now'] for e in train)}), "
          f"проверка {len(val)}", flush=True)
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
    r_all = event_check(watcher, policy, ts, val, dev)
    r = [x for x in r_all if not x["now"]]
    rn = [x for x in r_all if x["now"]]
    err = np.array([x["err"] for x in r if x["err"] is not None])
    s = dict(n=len(r), fired=len(err) / len(r), exact=float(np.mean(err == 0)) * len(err) / len(r),
             within1=float(np.mean(np.abs(err) <= 1)) * len(err) / len(r),
             early=float(np.mean(err < 0)) * len(err) / len(r), late2=float(np.mean(err > 1)) * len(err) / len(r),
             other_before=int(sum(x["other_before"] for x in r)),
             exact_when_other_before=float(np.mean([x["err"] == 0 for x in r if x["other_before"]] or [np.nan])),
             # эпизоды с якорем «сейчас» (рука движется): доля кадров «рука движется, лампа не горит» с ответом «горит»
             now_eps=len(rn), moving_off_frames=sum(x["moving_off"] for x in rn),
             moving_off_fp=sum(x["moving_off_fp"] for x in rn) / max(1, sum(x["moving_off"] for x in rn)),
             now_exact=float(np.mean([x["err"] == 0 for x in rn if x["err"] is not None] or [np.nan])))
    print(json.dumps(s, ensure_ascii=False))
    with open(os.path.join(out, "event_check.json"), "w") as f:
        json.dump(dict(summary=s, episodes=r_all), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
