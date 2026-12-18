"""Планировщик этапа 2 (шаг 2а): разбор команды на тексте, без робота. Окружение chronovla-train.

Отличие от plan2.py — «рамка действия»: у действия может быть несколько выражений времени. Кандидаты — все
длительности команды и счётчики повторов («five times») в порядке текста; значение каждого читает код (quant.py).
Сеть выдаёт:
  - метки токенов: кусок действия A1, A2; REST — продолжение без своего времени («…and put it», «…and hold it»);
    EQ1..EQS — кусок события, от которого отсчитывается кандидат;
  - по каждому кандидату: вид — ACC («выполнить к моменту»), BEG («начать в момент»), END («закончить к моменту»,
    конец удержания), EVERY (период повтора), LIMIT (предел повтора: счётчик или общая длительность); якорь —
    событие из команды, «сейчас» или своё действие (встроенное событие: «своё касание» или «куб поднят»);
    владелец — какому из K действий кандидат принадлежит (указатель от кандидата к действию);
  - по каждому действию: есть ли оно и указатель на длительность начала (как в plan2; «нет» — начать сейчас).
Вид и якорь — свойства выражения времени, поэтому считаются по кандидату. Начало действие выбирает прежним
указателем среди кандидатов вида ACC и BEG; конец, период и предел приписываются действию-владельцу.

    python plan3.py train --name plan3_a0 --aug 0.5 --refmix 0.4 --compose 0.75 --robot_acts 1 --seed 0
    python plan3.py test  --name plan3_a0,plan3_a1,plan3_a2 --tag plan3_aens --split test4     # удержание и повтор
    python plan3.py test  --name plan3_a0,plan3_a1,plan3_a2 --tag plan3_aens --split test3     # прежние виды команд

Что подаётся напрямую: только текст команды. Разметка (cmds.py) используется в обучении и для оценки.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmds import ACC, BEG, COLORS, CONDS, END, SPLITS3, make_cmd, make_eval, make_eval3, norm  # noqa: E402
from plan2 import L_MAX, _run  # noqa: E402
from quant import counts, quantities  # noqa: E402

K, S = 2, 4                     # действий на команду, кандидатов (длительности и счётчики)
N_TAG = K + 1 + S               # A1..AK, REST, EQ1..EQS
EVERY, LIMIT = 3, 4             # виды кандидата сверх ACC, BEG, END
N_KIND = 5
A_EVENT, A_NOW, A_TOUCH, A_LIFTED = range(4)        # якорь кандидата
OWN = {"touch": A_TOUCH, "lifted": A_LIFTED}
OWN_NAME = {A_TOUCH: "touch", A_LIFTED: "lifted"}
KINDS3 = ("single", "double", "untimed", "hold", "repeat")


def candidates(text):
    """Кандидаты команды в порядке текста: [(начало, конец, значение, это счётчик?)]."""
    c = [(a, b, v, False) for a, b, v in quantities(text)] + [(a, b, float(v), True) for a, b, v in counts(text)]
    return sorted(c)[:S]


class Planner3(nn.Module):
    def __init__(self, din=960, d=256, hold=False):
        """hold — ещё один выход по действию: создаёт ли оно состояние, которое держат («…and keep it pressed»,
        «hold the cube up»), с длительностью или без неё (прогоны plan3_d)."""
        super().__init__()
        self.d = d
        self.inp = nn.Linear(din, d)
        self.pos = nn.Parameter(torch.randn(L_MAX, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.tags = nn.Linear(d, N_TAG)
        self.slot = nn.Parameter(torch.randn(1, K, d) * 0.5)
        self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ex = nn.Linear(d, 1)              # есть ли действие
        self.kind = nn.Linear(d, N_KIND)       # по кандидату: вид
        self.anc = nn.Linear(d, 4)             # по кандидату: якорь
        self.num_q = nn.Linear(d, d)           # указатель действия на длительность начала
        self.none = nn.Linear(d, 1)
        self.own_q = nn.Linear(d, d)           # указатель кандидата на действие-владельца
        self.hold = nn.Linear(d, 1) if hold else None      # по действию: «держать»

    def forward(self, hs, mask, cand):
        """hs (B, L, din); mask (B, L); cand (B, S, L) — токены каждого кандидата.
        -> метки (B, L, N_TAG), есть ли действие (B, K), указатель начала (B, K, S+1), вид (B, S, 5), якорь (B, S, 4),
        владелец (B, S, K)."""
        h = self.enc(self.inp(hs.float()) + self.pos[: hs.shape[1]], src_key_padding_mask=~mask)
        z, _ = self.xattn(self.slot.expand(len(h), -1, -1), h, h, key_padding_mask=~mask)
        cf = cand.float()
        hc = cf @ h / cf.sum(-1, keepdim=True).clamp(min=1)
        num = torch.einsum("bkd,bsd->bks", self.num_q(z), hc) / self.d ** 0.5
        num = num.masked_fill(~cand.any(-1)[:, None, :], -1e4)
        num = torch.cat([num, self.none(z)], -1)
        own = torch.einsum("bkd,bsd->bsk", self.own_q(z), hc) / self.d ** 0.5
        hold = self.hold(z).squeeze(-1) if self.hold is not None else None
        return self.tags(h), self.ex(z).squeeze(-1), num, self.kind(hc), self.anc(hc), own, hold


class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, hs, mask, cand):
        outs = [m(hs, mask, cand) for m in self.models]
        return tuple(None if o[0] is None else torch.stack(o).mean(0) for o in zip(*outs))


def load_planner(names, din, dev, here=None):
    """Планировщик по имени прогона; несколько имён через запятую — ансамбль."""
    here = here or os.path.dirname(os.path.abspath(__file__))
    ms = []
    for n in names.split(","):
        ck = torch.load(os.path.join(here, "runs", n, "planner3.pt"), map_location=dev)
        m = Planner3(din, hold=bool(ck.get("args", {}).get("hold", 0))).to(dev)
        m.load_state_dict(ck["model"])
        ms.append(m.eval())
    return ms[0] if len(ms) == 1 else Ensemble(ms).eval()


def frame(it, cs):
    """Разметка одного действия по кандидатам cs: {номер кандидата: (вид, якорь или None)} и номер длительности начала."""
    idx = lambda span: next(s for s, c in enumerate(cs) if (c[0], c[1]) == tuple(span))  # noqa: E731
    out, start = {}, None
    if it.get("q"):
        start = idx(it["q"])
        out[start] = (it["asp"], A_NOW if it["now"] else A_EVENT)
    if it.get("end_q"):
        out[idx(it["end_q"])] = (END, OWN[it["own"]])
    if it.get("every_q"):
        out[idx(it["every_q"])] = (EVERY, OWN[it["own"]])
        out[idx(it["lim_q"])] = (LIMIT, None)
    return out, start


class Text:
    """Токены команды, замороженные состояния языковой части и разметка по токенам."""

    def __init__(self, device, policy=None):
        if policy is None:
            from model import build_policy
            policy = build_policy("none", device)
        self.tok = policy.model.vlm_with_expert.processor.tokenizer
        self.lm = policy.model.vlm_with_expert.get_vlm_model().text_model
        self.din = policy.model.vlm_with_expert.config.text_config.hidden_size
        self.device = device

    @torch.no_grad()
    def __call__(self, cmds):
        dev = self.device
        enc = self.tok([c["text"] + "\n" for c in cmds], return_offsets_mapping=True, padding="longest",
                       padding_side="right", truncation=True, max_length=L_MAX, return_tensors="pt")
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].bool().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = self.lm(input_ids=ids, attention_mask=mask).last_hidden_state
        B, L = ids.shape
        offs = enc["offset_mapping"].numpy().copy()
        tags = np.zeros((B, L, N_TAG), dtype=np.float32)
        cand = np.zeros((B, S, L), dtype=bool)
        ex = np.zeros((B, K), dtype=np.float32)
        ptr = np.full((B, K), S, dtype=np.int64)
        kind = np.zeros((B, S), dtype=np.int64)
        anc = np.zeros((B, S), dtype=np.int64)
        own = np.zeros((B, S), dtype=np.int64)
        has = np.zeros((B, S), dtype=bool)          # кандидат размечен
        has_a = np.zeros((B, S), dtype=bool)        # у кандидата есть якорь (у предела повтора его нет)
        hold = np.zeros((B, K), dtype=np.float32)   # действие — удержание
        qs = []
        for b, c in enumerate(cmds):
            t = c["text"]
            for i in range(L):                      # место токена без пробела в начале
                a, e = offs[b, i]
                while a < e and t[a:a + 1] == " ":
                    a += 1
                offs[b, i] = (a, e)
            q = candidates(t)
            qs.append(q)

            def over(span):
                return (offs[b, :, 0] < span[1]) & (offs[b, :, 1] > span[0]) & (offs[b, :, 1] > offs[b, :, 0])
            for s, (a, e, _, _) in enumerate(q):
                cand[b, s] = over((a, e))
            for a, e in c.get("rest", ()):
                tags[b, :, K] = np.maximum(tags[b, :, K], over((a, e)))
            for k, it in enumerate(c.get("ints", ())):
                ex[b, k] = 1
                hold[b, k] = float(bool(it.get("hold")))
                tags[b, :, k] = over(it["act"])
                fr, start = frame(it, q)
                if start is not None:
                    ptr[b, k] = start
                    if it["ev"]:
                        tags[b, :, K + 1 + start] = over(it["ev"])
                for s, (kd, an) in fr.items():
                    kind[b, s], own[b, s], has[b, s] = kd, k, True
                    if an is not None:
                        anc[b, s], has_a[b, s] = an, True
        g = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731
        return dict(hs=hs, mask=mask, cand=g(cand), tags=g(tags), ex=g(ex), ptr=g(ptr), kind=g(kind), anc=g(anc), own=g(own),
                    has=g(has), has_a=g(has_a), hold=g(hold), offs=offs, qs=qs)


def loss_fn(out, b):
    tags, ex, num, kind, anc, own, hold = out
    m = b["mask"][:, :, None].float()
    lt = (F.binary_cross_entropy_with_logits(tags, b["tags"], reduction="none") * m).sum() / m.sum() / N_TAG
    le = F.binary_cross_entropy_with_logits(ex, b["ex"])
    e = b["ex"] > 0
    lp = F.cross_entropy(num[e], b["ptr"][e])
    h, ha = b["has"], b["has_a"]
    lk = F.cross_entropy(kind[h], b["kind"][h])
    la = F.cross_entropy(anc[ha], b["anc"][ha])
    lo = F.cross_entropy(own[h], b["own"][h])
    parts = dict(tags=lt, ex=le, kind=lk, anc=la, ptr=lp, own=lo)
    total = 4 * lt + le + lk + la + lp + lo
    if hold is not None:
        parts["hold"] = F.binary_cross_entropy_with_logits(hold[e], b["hold"][e])
        total = total + parts["hold"]
    return total, parts


def decode(c, out, b, i):
    """Разбор одной команды из выходов сети: действия с их выражениями времени и очищенный текст.
    Действие: act, asp, now, ev, q (длительность начала или None), end — dict(q, own) или None, every — dict(q, own)
    или None, limit — номер кандидата или None, hold — действие-удержание (есть конец удержания либо так решил выход
    «держать», если он у планировщика есть)."""
    tags, ex, num, kind, anc, own, hold = out
    t, offs, cs = c["text"], b["offs"][i], b["qs"][i]
    n = int(b["mask"][i].sum())
    on = (tags[i, :n] > 0).cpu().numpy()
    pieces = []

    def span(col, keep=False):
        r = _run([j for j in range(n) if on[j, col] and offs[j, 1] > offs[j, 0]])
        if r and keep:
            pieces.append((int(offs[r[0], 0]), t[offs[r[0], 0]:offs[r[-1], 1]]))
        return t[offs[r[0], 0]:offs[r[-1], 1]] if r else ""
    kd = [int(kind[i, s].argmax()) for s in range(len(cs))]
    kd = [LIMIT if cs[s][3] else k for s, k in enumerate(kd)]      # счётчик повторов («five times») — всегда предел
    an = [int(anc[i, s].argmax()) for s in range(len(cs))]
    ow = [int(own[i, s].argmax()) for s in range(len(cs))]
    ints = []
    for k in range(K):
        if ex[i, k] <= 0:
            continue
        lg = num[i, k].clone()
        for s in range(S):                         # начало выбирается только среди кандидатов вида ACC и BEG
            if s >= len(cs) or kd[s] not in (ACC, BEG):
                lg[s] = -1e9
        p = int(lg.argmax())
        it = dict(act=span(k, True), asp=BEG, now=True, ev="", q=None, end=None, every=None, limit=None)
        if p < len(cs):
            isnow = an[p] != A_EVENT
            it.update(asp=kd[p], now=isnow, ev="" if isnow else span(K + 1 + p), q=p)
        for s in range(len(cs)):                   # конец, период и предел — у действия-владельца
            if ow[s] != k or s == p:
                continue
            if kd[s] == END and it["end"] is None:
                it["end"] = dict(q=s, own=OWN_NAME.get(an[s]))
            elif kd[s] == EVERY and it["every"] is None:
                it["every"] = dict(q=s, own=OWN_NAME.get(an[s]))
            elif kd[s] == LIMIT and it["limit"] is None:
                it["limit"] = s
        it["hold"] = bool(it["end"] is not None or (hold is not None and it["every"] is None and float(hold[i, k]) > 0))
        ints.append(it)
    span(K, True)
    clean = norm(" and ".join(x for _, x in sorted(pieces)))
    return ints, clean


def score(c, ints, clean, cs):
    """Сравнение разбора с разметкой. Возвращает словарь признаков «верно ли»."""
    g, t = c["ints"], c["text"]
    r = dict(n=len(ints) == len(g))
    if r["n"]:
        fr = [frame(x, cs) for x in g]
        r["act"] = all(norm(p["act"]) == norm(t[x["act"][0]:x["act"][1]]) for p, x in zip(ints, g))
        r["num"] = all(p["q"] == f[1] for p, f in zip(ints, fr))
        r["asp"] = all(p["asp"] == x["asp"] for p, x in zip(ints, g))
        r["anchor"] = all(p["now"] == x["now"] and (x["now"] or norm(p["ev"]) == norm(t[x["ev"][0]:x["ev"][1]]))
                          for p, x in zip(ints, g))
        r["color"] = all(p["now"] == x["now"] and (x["now"] or (x["color"] in p["ev"] and not any(
            o in p["ev"] for o in COLORS if o != x["color"]))) for p, x in zip(ints, g))

        def role(p, f, kd):                        # (номер кандидата, якорь) этой роли: в разборе и в разметке
            want = next(((s, a) for s, (k_, a) in f[0].items() if k_ == kd), None)
            if kd == LIMIT:
                return (p["limit"], None) == (want if want else (None, None))
            got = p["end"] if kd == END else p["every"]
            return (None if got is None else (got["q"], OWN.get(got["own"]))) == want
        r["end"] = all(role(p, f, END) for p, f in zip(ints, fr))
        r["every"] = all(role(p, f, EVERY) and role(p, f, LIMIT) for p, f in zip(ints, fr))
        r["hold"] = all(bool(p.get("hold")) == bool(x.get("hold")) for p, x in zip(ints, g))
    else:
        r.update(act=False, asp=False, num=False, anchor=False, color=False, end=False, every=False, hold=False)
    r["clean"] = clean == c["clean"]
    r["bind"] = r["n"] and r["num"] and r["color"] and r["end"] and r["every"]
    r["full"] = all(r[k] for k in ("n", "act", "asp", "num", "anchor", "end", "every", "clean"))
    # контроль «по порядку»: первая длительность команды — начало, вторая — конец удержания или период, третья — предел
    if c["kind"] in ("hold", "repeat") and r["n"]:
        f = fr[0][0]
        order = [k_ for _, (k_, _) in sorted(f.items())]
        want = ([ACC, BEG], [END, EVERY], [LIMIT])
        r["order"] = all(k_ in want[j + (0 if g[0].get("q") else 1)] for j, k_ in enumerate(order)) if order else True
    else:
        timed = [f[1] for f in ([frame(x, cs) for x in g])]
        timed = [q for q in timed if q is not None]
        evs = [tuple(x["ev"]) for x in g if x["ev"]]
        r["order"] = timed == list(range(len(timed))) and evs == sorted(set(evs))[: len(evs)] and len(set(evs)) == len(evs)
    return r


KEYS = ("full", "bind", "n", "act", "asp", "num", "anchor", "color", "end", "every", "clean", "order", "hold")


@torch.no_grad()
def evaluate(model, text, rows, bs=128, by_tpl=False):
    model.eval()
    res, bad = [], []
    for j in range(0, len(rows), bs):
        cs = rows[j:j + bs]
        b = text(cs)
        out = model(b["hs"], b["mask"], b["cand"])
        for i, c in enumerate(cs):
            ints, clean = decode(c, out, b, i)
            r = score(c, ints, clean, b["qs"][i])
            res.append(dict(r, kind=c["kind"], cross=c["cross"], tpl=c.get("tpl"), start=c.get("start")))
            if not r["full"] and len(bad) < 12:
                bad.append(dict(text=c["text"], want_clean=c["clean"], got_clean=clean, got=ints,
                                wrong=[k for k in ("n", "act", "asp", "num", "anchor", "end", "every", "clean") if not r[k]]))

    def agg(sel):
        return dict(count=len(sel), **{k: round(float(np.mean([x[k] for x in sel])), 4) for k in KEYS}) if sel else dict(count=0)
    m = dict(all=agg(res))
    for kd in KINDS3:
        m[kd] = agg([x for x in res if x["kind"] == kd])
    m["double_cross"] = agg([x for x in res if x["kind"] == "double" and x["cross"]])
    m["cross3"] = agg([x for x in res if x["kind"] in ("hold", "repeat") and x["cross"]])
    for st in ("untimed", "now", "lamp", "cross"):
        m["start_" + st] = agg([x for x in res if x.get("start") == st])
    if by_tpl:
        m["by_tpl"] = {t: dict(count=len(sel), full=round(float(np.mean([x["full"] for x in sel])), 4))
                       for t in sorted({x["tpl"] for x in res}) for sel in [[x for x in res if x["tpl"] == t]]}
    return m, bad


def eval_all(model, text, split, n):
    """Проверка на группе split: прежние виды команд (условия CONDS, если в группе есть двойные шаблоны) и новые —
    удержание и повтор (если они есть в группе) со знакомыми и отложенными частями."""
    from cmds import DOUBLE
    rep, bad = {}, {}
    if split in DOUBLE:
        for cond in CONDS:
            rep[cond], bad[cond] = evaluate(model, text, make_eval(split, cond, n))
    if split in SPLITS3:
        held = () if split == "train" else ("tpl", "act", "evt", "fmt")
        for kd in ("hold", "repeat"):
            rep[kd], bad[kd] = evaluate(model, text, make_eval3(split, kd, held, n), by_tpl=True)
            if split != "train":                    # по одной отложенной части
                for dim in ("tpl", "act"):
                    rep[f"{kd}_{dim}"], bad[f"{kd}_{dim}"] = evaluate(model, text, make_eval3(split, kd, (dim,), n))
        # сочетание, которого нет в обучении: повтор с началом от лампы
        rep["repeat_lamp"], bad["repeat_lamp"] = evaluate(model, text, make_eval3(split, "repeat", held, n, start="lamp"))
    return rep, bad


def train_cmd(rng, args, racts):
    """Команда потока обучения. --aug3 1 (прогоны plan3_b): случайные формулировки удержания и составные хвосты
    удержания и повтора (cmds.py, «Составные хвосты…»), новых видов команд в потоке больше."""
    a3 = bool(args.aug3)
    kd = KINDS3[int(rng.choice(5, p=(0.30, 0.26, 0.08, 0.19, 0.17) if a3 else (0.34, 0.30, 0.10, 0.14, 0.12)))]
    if kd in ("hold", "repeat"):
        # повтор с началом от лампы в обучение не входит (start=None его не порождает): это отложенное сочетание
        return make_cmd(rng, "train", kind=kd, qmode=args.qmode, aug=args.aug, compose=args.compose, acts=racts, aug3=a3)
    return make_cmd(rng, "train", kind=kd, qmode=args.qmode, aug=args.aug, refmix=args.refmix, compose=args.compose, acts=racts,
                    aug3=a3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "test"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--qmode", default="wide")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="dev", help="группа шаблонов для команды test")
    ap.add_argument("--tag", default="", help="имя файла результата (обязательно для ансамбля)")
    ap.add_argument("--refmix", type=float, default=0.0)
    ap.add_argument("--aug", type=float, default=0.0)
    ap.add_argument("--robot_acts", type=int, default=0)
    ap.add_argument("--compose", type=float, default=0.0)
    ap.add_argument("--aug3", type=int, default=0, help="составные хвосты и случайные формулировки удержания и повтора в обучении")
    ap.add_argument("--hold", type=int, default=0, help="выход «держать» по действию (plan3_d)")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    run = os.path.join(here, "runs", args.name)
    wpath = os.path.join(run, "planner3.pt")
    dev = "cuda"
    torch.manual_seed(args.seed)
    text = Text(dev)
    if args.cmd == "train":
        assert not os.path.exists(wpath), f"{wpath} уже есть: новому прогону — новое имя"
        os.makedirs(run, exist_ok=True)
        model = Planner3(text.din, hold=bool(args.hold)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
        rng = np.random.default_rng(args.seed)
        racts = None
        if args.robot_acts:
            from tasks import ROBOT_ACTS as racts
        print(f"параметров {sum(p.numel() for p in model.parameters()) / 1e6:.2f} млн", flush=True)
        t0 = time.time()
        for step in range(1, args.steps + 1):
            model.train()
            b = text([train_cmd(rng, args, racts) for _ in range(args.batch)])
            loss, parts = loss_fn(model(b["hs"], b["mask"], b["cand"]), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 250 == 0 or step == args.steps:
                print(f"шаг {step} {time.time() - t0:.0f} с  " +
                      " ".join(f"{k} {float(v):.4f}" for k, v in parts.items()), flush=True)
            if step % 1000 == 0 and step < args.steps:
                m, _ = evaluate(model, text, make_eval("dev", "all", 300))
                m3, _ = evaluate(model, text, make_eval3("dev", "hold", ("tpl", "act"), 150) + make_eval3("dev", "repeat", ("tpl", "act"), 150))
                print(f"   dev: прежние виды целиком {m['all']['full']:.3f}, удержание и повтор {m3['all']['full']:.3f}", flush=True)
        torch.save(dict(model=model.state_dict(), args=vars(args)), wpath)
        split = "dev"
    else:
        model = load_planner(args.name, text.din, dev, here)
        split = args.split
        if "," in args.name:
            assert args.tag, "для ансамбля нужен --tag: имя файла результата"
        args.name = args.tag or args.name
    out = os.path.join(here, "results", f"{args.name}__{split}.json")
    assert not os.path.exists(out), f"{out} уже есть"
    rep, bad = eval_all(model, text, split, args.n)
    json.dump(dict(name=args.name, split=split, n=args.n, train_args=vars(args), metrics=rep, failures=bad),
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\n{split}: условие — целиком / привязка / действие / вид / якорь / конец / период / текст | контроль «по порядку» | «держать»")
    for cond, v in rep.items():
        a = v["all"]
        if a["count"]:
            print(f"  {cond:12s} {a['full']:.3f} / {a['bind']:.3f} / {a['act']:.3f} / {a['asp']:.3f} / {a['anchor']:.3f} / "
                  f"{a['end']:.3f} / {a['every']:.3f} / {a['clean']:.3f} | {a['order']:.3f} | {a['hold']:.3f}  ({a['count']})")
    print("->", out)


if __name__ == "__main__":
    main()
