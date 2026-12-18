"""Обучение шага 1б: SmolVLA на эпизодах со списком намерений (наборы m*, tasks.py). Окружение chronovla-train.

Варианты:
  tl2  — линия времени списком записей (model.TL2In); текст на входе — очищенная команда (без слов о времени);
  none — контроль: обычная SmolVLA на тех же демонстрациях; текст — команды целиком, линии времени нет.

Что модель знает на кадре j — только то, что уже случилось: пришедшие команды, загоревшиеся лампы, названные
в этих командах, намерения, у которых известен момент, свои схват и касание. Метка — будущие команды решателя до
первого действия, которое вызвано ещё не известным намерением; дальше — «стоять».

  python train2.py --name tl2_a --variant tl2 --data data/raw_mtrain --steps 10000

Шаг 1в («время как надстройка»):
  --types untimed            — брать только эпизоды этих видов (умение: команды без времени);
  --no_timed tap             — не брать эпизоды, где у этих действий есть время (действие отложено для проверки переноса);
  --data a,b                 — несколько папок с демонстрациями;
  --init runs/x/step_N.pt    — начать с готовых весов (нормировка берётся из них);
  --train tl | tl+lora       — обучать только чтение линии времени (и адаптеры ранга --lora), остальное заморожено.
В файл весов идут только обучавшиеся веса и ссылка base на исходный файл; контрольная сумма замороженных весов
сверяется при каждом сохранении.

  python train2.py --name skill_a --data data/raw_mtrain,data/raw_mskill --types untimed
  python train2.py --name time_a --init runs/skill_a/step_010000.pt --train tl
"""
import argparse
import glob
import json
import math
import os
import time
import zlib
from multiprocessing import Pool

import cv2
import numpy as np
import torch

from model import (H, TRAIN_MODES, PhraseStates, Stats, Tokenizer, add_lora, build_policy, frozen_checksum, has_lora, load_ckpt,
                   make_batch, set_timeline, set_trainable, trainable_state)

OPEN = 1.0


def _load(arg):
    """Эпизод с диска; кадры сжимаются без потерь (верхняя камера — разность с первым кадром, камера руки — PNG).
    types — виды эпизодов, которые нужны (None — все); остальные не читаются."""
    f, types, no_timed = arg
    d = np.load(f)
    spec = json.loads(str(d["spec"]))
    if types and spec["type"] not in types:
        return None
    if no_timed and any(it["timed"] and it["name"] in no_timed for it in spec["sched"]):
        return None
    bu, hu = d["base_u"], d["hand_u"]
    return dict(spec=spec, res=json.loads(str(d["result"])), b0=bu[0].copy(),
                bz=[zlib.compress((x - bu[0]).tobytes(), 1) for x in bu],
                hz=[cv2.imencode(".png", x, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes() for x in hu],
                base_i=d["base_i"], hand_i=d["hand_i"], qpos=d["qpos"].astype(np.float32),
                action=d["action"].astype(np.float32), lamps=d["lamps"].astype(bool))


def frames(ep, j):
    b = np.frombuffer(zlib.decompress(ep["bz"][ep["base_i"][j]]), np.uint8).reshape(ep["b0"].shape) + ep["b0"]
    h = cv2.imdecode(np.frombuffer(ep["hz"][ep["hand_i"][j]], np.uint8), cv2.IMREAD_COLOR)
    return b, h


def timeline(ep, j, content, erase=None, eps=0):
    """Линия времени, известная на кадре j. erase — номер намерения в ep["sched"], которого на линии нет
    (вмешательство «намерение стёрто»); eps — шум момента события в шагах (как ошибка наблюдателя)."""
    cmds = [c for c in ep["cmds"] if c["at"] <= j]
    recs = [dict(type="command", t=c["at"]) for c in cmds]
    named = {it["anchor"] for c in cmds for it in c["ints"] if it["anchor"] != "now"}
    for col in sorted(named):
        if ep["lamp"][col] <= j:
            recs.append(dict(type="event", t=ep["lamp"][col] + eps))
    for i, it in enumerate(ep["sched"]):
        if it["known"] <= j and i != erase:
            recs.append(dict(type="intent", t=it["t"] + (eps if it["anchor"] != "now" else 0), asp=it["asp"],
                             c=content(it["act"])))
    for key, typ in (("grasp_at", "grasp"), ("touch_at", "touch")):
        if ep[key] is not None and ep[key] <= j:
            recs.append(dict(type=typ, t=ep[key]))
    return recs, cmds


class Demos2:
    def __init__(self, root, limit=None, workers=12, types=None, no_timed=None):
        files = []
        for r in root.split(","):
            fs = sorted(glob.glob(os.path.join(r, "ep_*.npz")))
            assert fs, f"нет эпизодов в {r}"
            files += fs
        with Pool(workers) as pool:
            self.eps = [e for e in pool.map(_load, [(f, types, no_timed) for f in files[:limit]], chunksize=8) if e is not None]
        assert self.eps, f"в {root} нет эпизодов видов {types}"
        ep_id, frame, inf = [], [], []
        self.near, self.erasable = [], []        # (эпизод, от, до): окна около моментов; (эпизод, намерение, от, до)
        for e, ep in enumerate(self.eps):
            sp, a = ep["spec"], ep["action"]
            T = len(a)
            ep.update(T=T, cmds=sp["cmds"], sched=sp["sched"], lamp=dict(green=sp["lamp_g"], yellow=sp["lamp_y"]),
                      grasp_at=ep["res"]["grasped_at"], touch_at=ep["res"]["touched_at"],
                      act0=np.concatenate([ep["qpos"][0, :7], [OPEN]]).astype(np.float32))
            for (g, t) in ((ep["lamp"]["green"], 0), (ep["lamp"]["yellow"], 1)):   # разметка ламп согласована с описанием
                assert g >= T or (ep["lamps"][g, t] and not ep["lamps"][g - 1, t]), (sp["suite"], sp["index"])
            j = np.arange(T)
            # cend[j] — шаг, с которого начинается действие по намерению, ещё не известному на кадре j
            cend = np.full(T, T + H)
            for it in sp["sched"]:
                cend = np.where(j < it["known"], np.minimum(cend, it["s"]), cend)
            ep["cend"] = cend
            ch = np.abs(a[1:] - a[:-1]).max(1) > 1e-6
            cs = np.concatenate([[0], np.cumsum(ch)])
            last = np.minimum(np.minimum(j + H, cend), T) - 1
            ep_id.append(np.full(T, e))
            frame.append(j)
            inf.append((last > j) & (cs[np.maximum(last, j)] - cs[j] > 0))   # в ближайшие H шагов команда меняется
            for i, it in enumerate(sp["sched"]):
                self.near.append((e, max(0, it["s"] - 60), min(T - 1, it["t"] + 20)))
                lo = max(it["known"], it["s"] - H)
                if lo <= min(it["s"], T - 1):
                    self.erasable.append((e, i, lo, min(it["s"], T - 1)))
        self.ep_id, self.frame = np.concatenate(ep_id), np.concatenate(frame)
        self.inf_idx = np.where(np.concatenate(inf))[0]
        self.n = len(self.frame)

    def chunk(self, ep, j, erase=None):
        """Метка для кадра j: команды решателя до первого действия по неизвестному (или стёртому) намерению,
        дальше — стоять."""
        a, c = ep["action"], int(ep["cend"][j])
        if erase is not None:
            c = min(c, ep["sched"][erase]["s"])
        out = a[j:min(j + H, c)]
        hold = out[-1] if len(out) else (a[j - 1] if j > 0 else ep["act0"])
        if len(out) < H:
            out = np.concatenate([out.reshape(-1, 8), np.repeat(hold[None], H - len(out), 0)])
        return out

    def stats(self):
        q = np.concatenate([e["qpos"] for e in self.eps])
        a = np.concatenate([e["action"] for e in self.eps])
        return Stats(q.mean(0), np.maximum(q.std(0), 1e-3), a.mean(0), np.maximum(a.std(0), 1e-3))

    def sample(self, bs, rng, variant, content, frac_inf=0.5, frac_idle=0.1, frac_erase=0.1, frac_near=0.15, noise=0.2):
        n_inf, n_idle = int(bs * frac_inf), int(round(bs * frac_idle))
        n_er = int(round(bs * frac_erase)) if variant == "tl2" else 0
        n_near = int(round(bs * frac_near))
        items = []                                            # (эпизод, кадр, время чанка, стёртое намерение)
        for i in np.concatenate([rng.choice(self.inf_idx, n_inf), rng.integers(0, self.n, bs - n_inf - n_idle - n_er - n_near)]):
            items.append((self.eps[self.ep_id[i]], int(self.frame[i]), int(self.frame[i]), None))
        for _ in range(n_near):                               # окна около назначенных моментов
            e, lo, hi = self.near[rng.integers(len(self.near))]
            j = int(rng.integers(lo, hi + 1))
            items.append((self.eps[e], j, j, None))
        for _ in range(n_er):                                 # намерение стёрто: стоять, хотя событие записано
            e, i, lo, hi = self.erasable[rng.integers(len(self.erasable))]
            j = int(rng.integers(lo, hi + 1))
            items.append((self.eps[e], j, j, i))
        # после конца эпизода: последнее наблюдение, более позднее время, метка «стоять» (сцена неподвижна)
        for _ in range(n_idle):
            ep = self.eps[rng.integers(len(self.eps))]
            items.append((ep, ep["T"] - 1, ep["T"] - 1 + int(np.exp(rng.uniform(0, np.log(800)))), None))
        out = dict(base=[], hand=[], qpos=[], k0=[], texts=[], actions=[], recs=[])
        for ep, j, k0, er in items:
            b, h = frames(ep, j)
            eps = int(rng.choice((-1, 1))) if rng.random() < noise else 0
            recs, cmds = timeline(ep, j, content, er, eps)
            out["base"].append(b)
            out["hand"].append(h)
            out["qpos"].append(ep["qpos"][j])
            out["k0"].append(k0)
            out["recs"].append([recs[i] for i in rng.permutation(len(recs))])
            out["texts"].append(" and ".join(c["clean"] for c in cmds) if variant == "tl2" else " ".join(c["text"] for c in cmds))
            out["actions"].append(self.chunk(ep, j, er) if k0 == j else np.repeat(ep["action"][-1:], H, 0))
        return {k: (v if k in ("texts", "recs") else np.stack(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=("tl2", "none"), default="tl2")
    ap.add_argument("--data", default="data/raw_mtrain", help="папка с демонстрациями или несколько через запятую")
    ap.add_argument("--types", default=None, help="виды эпизодов через запятую: untimed, single, double, twocmd (по умолчанию все)")
    ap.add_argument("--no_timed", default=None, help="действия через запятую: эпизоды, где у них есть время, не брать")
    ap.add_argument("--init", default=None, help="начать с этих весов (файл step_*.pt); нормировка берётся из них")
    ap.add_argument("--train", choices=TRAIN_MODES, default="all",
                    help="all — генератор целиком; tl — только чтение линии времени; tl+lora — оно же и адаптеры")
    ap.add_argument("--lora", type=int, default=16, help="ранг адаптеров при --train tl+lora")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--sat", type=float, default=30.0)
    ap.add_argument("--erase", type=float, default=0.1, help="доля примеров «намерение стёрто — стоять» (tl2)")
    ap.add_argument("--noise", type=float, default=0.2, help="доля примеров с моментом события, сдвинутым на шаг")
    ap.add_argument("--max_len", type=int, default=96, help="наибольшая длина текста в токенах")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join("runs", args.name)
    assert args.bench or not glob.glob(os.path.join(out, "step_*.pt")), f"{out}: веса уже есть, новому прогону — новое имя"

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    t0 = time.time()
    types = set(args.types.split(",")) if args.types else None
    ds = Demos2(args.data, args.limit, types=types, no_timed=set(args.no_timed.split(",")) if args.no_timed else None)
    stats = ds.stats()
    kinds = {}
    for e in ds.eps:
        kinds[e["spec"]["type"]] = kinds.get(e["spec"]["type"], 0) + 1
    timed = {}
    for e in ds.eps:
        for it in e["spec"]["sched"]:
            if it["timed"]:
                timed[it["name"]] = timed.get(it["name"], 0) + 1
    print("виды эпизодов:", dict(sorted(kinds.items())), "| намерений со временем:", dict(sorted(timed.items())), flush=True)
    mem = sum(sum(map(len, e["bz"])) + sum(map(len, e["hz"])) for e in ds.eps) / 2**30
    print(f"эпизодов {len(ds.eps)}, кадров {ds.n}, содержательных {len(ds.inf_idx)}, окон «стёрто» {len(ds.erasable)}; "
          f"кадры в памяти {mem:.1f} ГБ; загрузка {time.time() - t0:.0f} с", flush=True)
    assert args.train == "all" or (args.init and args.variant == "tl2"), "части времени доучиваются поверх готовых весов tl2"
    if args.init:
        policy, ck0 = load_ckpt(args.init, dev)
        assert ck0["args"]["variant"] == args.variant and ck0["args"]["sat"] == args.sat, "вариант и sat должны совпадать с исходными"
        stats = Stats(**ck0["stats"])             # замороженный генератор обучен с этой нормировкой
        print(f"начальные веса {args.init} (шаг {ck0['step']})", flush=True)
    else:
        policy = build_policy(args.variant, dev)
    if args.train == "tl+lora" and not has_lora(policy):
        print(f"адаптеры ранга {args.lora}: слоёв {add_lora(policy, args.lora)}", flush=True)
    set_trainable(policy, args.train)
    base = args.init if args.train != "all" else None      # в файле весов только обучавшиеся части
    cs0 = frozen_checksum(policy)
    print(f"обучается: {args.train}; контрольная сумма замороженных весов {cs0}", flush=True)
    tok = Tokenizer(policy)
    tok.max_len = args.max_len
    ph = PhraseStates(policy)
    content = lambda s: ph.mean(s, dev)  # noqa: E731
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
    os.makedirs(out, exist_ok=True)
    policy.train()
    torch.cuda.reset_peak_memory_stats()
    t0, acc, log = time.time(), [], open(os.path.join(out, "train.log"), "a")
    for step in range(1, total + 1):
        b = ds.sample(args.batch, rng, args.variant, content, frac_erase=args.erase, noise=args.noise)
        z = np.zeros(len(b["k0"]))
        batch = make_batch(policy, tok, stats, "none", args.sat, b["base"], b["hand"], b["qpos"], b["k0"], z, z,
                           b["texts"], dev, actions=b["actions"])
        if args.variant == "tl2":
            set_timeline(policy, b["k0"], b["recs"], args.sat, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.amp)):
            loss, _ = policy.forward(batch)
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
                   f"память {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            acc = []
        if not args.bench and (step % args.save_every == 0 or step == total or step == 1000):
            cs = frozen_checksum(policy)
            assert cs == cs0, f"замороженные веса изменились: {cs0} -> {cs}"
            torch.save(dict(state=trainable_state(policy), stats=stats.to_dict(), args=vars(args), step=step, base=base,
                            frozen_checksum=cs), os.path.join(out, f"step_{step:06d}.pt"))
            print(f"шаг {step}: веса записаны, контрольная сумма замороженных весов прежняя ({cs})", flush=True)


if __name__ == "__main__":
    main()
