"""Обучение этапа 2 (шаг 2а): SmolVLA на эпизодах категорий 1, 2 и 3 — прежние наборы m* и новые (удержание,
повтор, «подними» со временем; tasks.py, набор m3train). Окружение chronovla-train.

Варианты:
  tl3  — линия времени списком записей (model.TL2In, шесть типов записей, три вида намерения); текст на входе —
         очищенная команда (без слов о времени);
  tl3p — как tl3, плюс запись «держать» (model.PEND) у действия с удержанием, пока конец не назначен: с появления
         намерения начала до прихода записи «закончить к моменту» (у удержания без срока и при стёртой записи
         «закончить» — до конца эпизода);
  none — контроль: обычная SmolVLA на тех же демонстрациях; текст — команды целиком, линии времени нет.

Отличия от train2.py:
  * расписание эпизода берётся таким, как оно сложилось у решателя (result["sched"]): у производных записей —
    конца удержания и звеньев повтора — момент отсчитан от своего события (касания, «куб поднят»);
  * на линии времени есть запись «куб поднят»; запись «своё касание» — последнее касание; из цепочки повтора
    лежит только ближайшее намерение (следующее появляется, когда записано касание предыдущего);
  * свои события и всё, что от них отсчитано, в части примеров подаются с опозданием до 10 шагов: исполнитель
    узнаёт о событии, когда заканчивает очередные 10 команд рукам. Метка при этом та же, что и без записи:
    действие по ещё не известному намерению в чанк не входит.

  python train3.py --name tl3_a --variant tl3 --data data/raw_mtrain,data/raw_m3train --steps 12500
"""
import argparse
import glob
import math
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from model import H, PEND, PhraseStates, Stats, Tokenizer, build_policy, frozen_checksum, make_batch, set_timeline, trainable_state
from cmds import END
from train2 import OPEN, _load, frames

LAG_MAX = 10                        # наибольшее опоздание своих событий, шагов (исполнитель пересчитывает чанк раз в 10 шагов)
LAMPS = ("green", "yellow")


def known_at(it, lag):
    """Шаг, с которого запись расписания известна модели: производная запись — с опозданием своих событий."""
    return it["known"] + (lag if it.get("est") else 0)


def timeline(ep, j, content, erase=None, eps=0, lag=0, pend=False):
    """Линия времени, известная на кадре j. erase — номер намерения в ep["sched"], которого на линии нет;
    eps — шум момента события-лампы в шагах (как ошибка наблюдателя); lag — опоздание своих событий в шагах;
    pend (вариант tl3p) — запись «держать» у действия с удержанием, пока конец не назначен (или стёрт, или его нет)."""
    cmds = [c for c in ep["cmds"] if c["at"] <= j]
    recs = [dict(type="command", t=c["at"]) for c in cmds]
    named = {it["anchor"] for c in cmds for it in c["ints"] if it["anchor"] in LAMPS}
    for col in sorted(named):
        if ep["lamp"][col] <= j:
            recs.append(dict(type="event", t=ep["lamp"][col] + eps))
    sched = ep["sched"]
    for i, it in enumerate(sched):
        if known_at(it, lag) > j or i == erase:
            continue
        if it.get("rep") is not None:        # цепочка повтора: на линии только ближайшее намерение
            nxt = next((x for x in sched if x.get("rep") == it["rep"] + 1 and x["cmd"] == it["cmd"] and x["k"] == it["k"]), None)
            if nxt is not None and known_at(nxt, lag) <= j:
                continue
        recs.append(dict(type="intent", t=it["t"] + (eps if it["anchor"] in LAMPS else 0), asp=it["asp"], c=content(it["act"])))
    if pend:
        for i, it in enumerate(sched):
            if not it.get("hold") or it.get("est") or known_at(it, lag) > j or i == erase:
                continue
            end = next((n for n, x in enumerate(sched) if x.get("est") and x["asp"] == END and x.get("ref") == i), None)
            if end is None or end == erase or known_at(sched[end], lag) > j:
                recs.append(dict(type="intent", t=None, asp=PEND, c=content(it["act"])))
    for key, typ in (("grasp_at", "grasp"), ("lifted_at", "lifted")):
        if ep[key] is not None and ep[key] + lag <= j:
            recs.append(dict(type=typ, t=ep[key]))
    seen = [t for t in ep["touches"] if t + lag <= j]
    if seen:
        recs.append(dict(type="touch", t=seen[-1]))
    return recs, cmds


class Demos3:
    def __init__(self, root, limit=None, workers=12, types=None):
        files = []
        for r in root.split(","):
            fs = sorted(glob.glob(os.path.join(r, "ep_*.npz")))
            assert fs, f"нет эпизодов в {r}"
            files += fs
        with Pool(workers) as pool:
            self.eps = [e for e in pool.map(_load, [(f, types, None) for f in files[:limit]], chunksize=8) if e is not None]
        assert self.eps, f"в {root} нет эпизодов видов {types}"
        ep_id, frame, inf = [], [], []
        self.near, self.erasable = [], []        # (эпизод, от, до): окна около моментов; (эпизод, намерение, от, до)
        for e, ep in enumerate(self.eps):
            sp, res, a = ep["spec"], ep["res"], ep["action"]
            T = len(a)
            sched = res.get("sched") or sp["sched"]          # расписание, как оно сложилось (этап 2); иначе из описания
            touches = res.get("touches")
            if touches is None:
                touches = [] if res["touched_at"] is None else [res["touched_at"]]
            ep.update(T=T, cmds=sp["cmds"], sched=sched, lamp=dict(green=sp["lamp_g"], yellow=sp["lamp_y"]),
                      grasp_at=res["grasped_at"], lifted_at=res.get("lifted_at"), touches=touches,
                      act0=np.concatenate([ep["qpos"][0, :7], [OPEN]]).astype(np.float32))
            for (g, t) in ((ep["lamp"]["green"], 0), (ep["lamp"]["yellow"], 1)):   # разметка ламп согласована с описанием
                assert g >= T or (ep["lamps"][g, t] and not ep["lamps"][g - 1, t]), (sp["suite"], sp["index"])
            for it in sched:
                assert it["known"] <= it["s"] <= it["t"] or not it.get("est"), (sp["suite"], sp["index"], it)
            j = np.arange(T)
            ep["cend"] = self.cend(ep, j, 0)
            ch = np.abs(a[1:] - a[:-1]).max(1) > 1e-6
            cs = np.concatenate([[0], np.cumsum(ch)])
            last = np.minimum(np.minimum(j + H, ep["cend"]), T) - 1
            ep_id.append(np.full(T, e))
            frame.append(j)
            inf.append((last > j) & (cs[np.maximum(last, j)] - cs[j] > 0))   # в ближайшие H шагов команда меняется
            for i, it in enumerate(sched):
                self.near.append((e, max(0, it["s"] - 60), min(T - 1, it["t"] + 20)))
                lo = max(it["known"], it["s"] - H)
                if lo <= min(it["s"], T - 1):
                    self.erasable.append((e, i, lo, min(it["s"], T - 1)))
        self.ep_id, self.frame = np.concatenate(ep_id), np.concatenate(frame)
        self.inf_idx = np.where(np.concatenate(inf))[0]
        self.n = len(self.frame)

    @staticmethod
    def cend(ep, j, lag):
        """Шаг, с которого начинается действие по намерению, ещё не известному на кадре j (j — число или массив)."""
        c = np.full(np.shape(j), ep["T"] + H)
        for it in ep["sched"]:
            c = np.where(j < known_at(it, lag), np.minimum(c, it["s"]), c)
        return c

    def chunk(self, ep, j, erase=None, lag=0):
        """Метка для кадра j: команды решателя до первого действия по неизвестному (или стёртому) намерению,
        дальше — стоять."""
        a, c = ep["action"], int(self.cend(ep, j, lag))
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

    def sample(self, bs, rng, variant, content, frac_inf=0.5, frac_idle=0.1, frac_erase=0.1, frac_near=0.15, noise=0.2,
               frac_lag=0.5):
        tl = variant != "none"
        n_inf, n_idle = int(bs * frac_inf), int(round(bs * frac_idle))
        n_er = int(round(bs * frac_erase)) if tl else 0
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
            # опоздание своих событий — только у модели с линией времени; стёртое намерение — без опоздания
            lag = int(rng.integers(1, LAG_MAX + 1)) if tl and er is None and k0 == j and rng.random() < frac_lag else 0
            recs, cmds = timeline(ep, j, content, er, eps, lag, pend=variant == "tl3p")
            out["base"].append(b)
            out["hand"].append(h)
            out["qpos"].append(ep["qpos"][j])
            out["k0"].append(k0)
            out["recs"].append([recs[i] for i in rng.permutation(len(recs))])
            out["texts"].append(" and ".join(c["clean"] for c in cmds) if tl else " ".join(c["text"] for c in cmds))
            out["actions"].append(self.chunk(ep, j, er, lag) if k0 == j else np.repeat(ep["action"][-1:], H, 0))
        return {k: (v if k in ("texts", "recs") else np.stack(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", choices=("tl3", "tl3p", "none"), default="tl3")
    ap.add_argument("--data", default="data/raw_mtrain,data/raw_m3train", help="папки с демонстрациями через запятую")
    ap.add_argument("--types", default=None, help="виды эпизодов через запятую (по умолчанию все)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--steps", type=int, default=12500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--sat", type=float, default=30.0)
    ap.add_argument("--erase", type=float, default=0.1, help="доля примеров «намерение стёрто — стоять» (tl3)")
    ap.add_argument("--noise", type=float, default=0.2, help="доля примеров с моментом события, сдвинутым на шаг")
    ap.add_argument("--lag", type=float, default=0.5, help="доля примеров, где свои события известны с опозданием до 10 шагов")
    ap.add_argument("--max_len", type=int, default=96, help="наибольшая длина текста в токенах")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    args = ap.parse_args()
    args.train = "all"
    out = os.path.join("runs", args.name)
    assert args.bench or not glob.glob(os.path.join(out, "step_*.pt")), f"{out}: веса уже есть, новому прогону — новое имя"

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda"
    t0 = time.time()
    ds = Demos3(args.data, args.limit, types=set(args.types.split(",")) if args.types else None)
    stats = ds.stats()
    kinds, timed = {}, {}
    for e in ds.eps:
        kinds[e["spec"]["type"]] = kinds.get(e["spec"]["type"], 0) + 1
        for it in e["sched"]:
            if it["timed"]:
                key = it["name"] + ("-конец" if it["asp"] == 2 else "-цепь" if it.get("rep") else "")
                timed[key] = timed.get(key, 0) + 1
    print("виды эпизодов:", dict(sorted(kinds.items())), "| намерений со временем:", dict(sorted(timed.items())), flush=True)
    mem = sum(sum(map(len, e["bz"])) + sum(map(len, e["hz"])) for e in ds.eps) / 2**30
    print(f"эпизодов {len(ds.eps)}, кадров {ds.n}, содержательных {len(ds.inf_idx)}, окон «стёрто» {len(ds.erasable)}; "
          f"кадры в памяти {mem:.1f} ГБ; загрузка {time.time() - t0:.0f} с", flush=True)
    policy = build_policy(args.variant, dev)
    cs0 = frozen_checksum(policy)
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
        b = ds.sample(args.batch, rng, args.variant, content, frac_erase=args.erase, noise=args.noise, frac_lag=args.lag)
        z = np.zeros(len(b["k0"]))
        batch = make_batch(policy, tok, stats, "none", args.sat, b["base"], b["hand"], b["qpos"], b["k0"], z, z,
                           b["texts"], dev, actions=b["actions"])
        if args.variant != "none":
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
            torch.save(dict(state=trainable_state(policy), stats=stats.to_dict(), args=vars(args), step=step, base=None,
                            frozen_checksum=cs), os.path.join(out, f"step_{step:06d}.pt"))
            print(f"шаг {step}: веса записаны, контрольная сумма замороженных весов прежняя ({cs})", flush=True)


if __name__ == "__main__":
    main()
