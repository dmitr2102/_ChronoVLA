"""Планировщик этапа 1 (шаг 1а): разбор команды на тексте, без робота. Окружение chronovla-train.

Вход — замороженные состояния языковой части SmolVLA для токенов команды (как у Planner в model.py).
Выход на команду, до K = 2 намерений:
  - метки токенов: кусок действия A1, A2; REST — действие-продолжение без своего времени; EQ1..EQ3 — кусок
    события, от которого отсчитывается каждая длительность команды;
  - по каждой длительности: отсчёт от «сейчас» или от события; вид (выполнить к моменту / начать в момент);
  - по каждому намерению: есть ли оно и указатель на одну из длительностей команды (или «нет» — начать сейчас).
Значение длительности читает точный разбор (quant.py), сеть только выбирает, какая длительность чья.
Якорь и вид — свойства выражения времени («wait 5 seconds after X, then…»), поэтому они считаются по
длительности, а намерение получает их через указатель. В первом варианте (прогоны plan2_a–plan2_c) их выдавали
головы намерения; на незнакомых шаблонах это работало хуже (RESULTS.md, раздел 8).

    python plan2.py train --name plan2_a              # обучение на тексте и проверка на группе dev
    python plan2.py test  --name plan2_a --split test2   # проверка на другой группе шаблонов
    python plan2.py train --name plan2_val --value 1 --qmode robot   # контроль: сеть сама выдаёт значение числа
    python plan2.py train --name plan2_g0 --aug 0.5 --refmix 0.4 --compose 0.75   # с составными шаблонами обучения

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
from cmds import ACC, BEG, COLORS, CONDS, make_cmd, make_eval, norm, sample_q  # noqa: E402,F401
from quant import quantities  # noqa: E402

K, S, L_MAX = 2, 3, 96          # намерений на команду, длительностей-кандидатов, токенов
N_TAG = K + 1 + S               # A1..AK, REST, EQ1..EQS


class Planner2(nn.Module):
    def __init__(self, din=960, d=256, value=False):
        super().__init__()
        self.d = d
        self.inp = nn.Linear(din, d)
        self.pos = nn.Parameter(torch.randn(L_MAX, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        self.tags = nn.Linear(d, N_TAG)
        self.slot = nn.Parameter(torch.randn(1, K, d) * 0.5)
        self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.ex = nn.Linear(d, 1)              # есть ли намерение
        self.qhead = nn.Linear(d, 3)           # по длительности: отсчёт от «сейчас»; вид (2 логита)
        self.num_q = nn.Linear(d, d)
        self.none = nn.Linear(d, 1)
        self.val = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)) if value else None

    def forward(self, hs, mask, cand):
        """hs (B, L, din); mask (B, L); cand (B, S, L) — токены каждой длительности.
        -> метки (B, L, N_TAG), есть ли намерение (B, K), указатель (B, K, S+1), якорь и вид длительности
        (B, S, 3), значение (B, S) или None."""
        h = self.enc(self.inp(hs.float()) + self.pos[: hs.shape[1]], src_key_padding_mask=~mask)
        z, _ = self.xattn(self.slot.expand(len(h), -1, -1), h, h, key_padding_mask=~mask)
        cf = cand.float()
        hc = cf @ h / cf.sum(-1, keepdim=True).clamp(min=1)
        num = torch.einsum("bkd,bsd->bks", self.num_q(z), hc) / self.d ** 0.5
        num = num.masked_fill(~cand.any(-1)[:, None, :], -1e4)
        num = torch.cat([num, self.none(z)], -1)
        return (self.tags(h), self.ex(z).squeeze(-1), num, self.qhead(hc),
                self.val(hc).squeeze(-1) if self.val is not None else None)


class Ensemble(nn.Module):
    """Среднее выходов нескольких планировщиков (запуски с разными зёрнами): границы кусков на незнакомых
    формулировках у одного запуска зависят от зерна (RESULTS.md, раздел 8)."""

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
        ck = torch.load(os.path.join(here, "runs", n, "planner2.pt"), map_location=dev)
        m = Planner2(din, value=bool(ck["args"]["value"])).to(dev)
        m.load_state_dict(ck["model"])
        ms.append(m.eval())
    return ms[0] if len(ms) == 1 else Ensemble(ms).eval()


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
        qnow = np.zeros((B, S), dtype=np.float32)
        qasp = np.zeros((B, S), dtype=np.int64)
        qown = np.zeros((B, S), dtype=bool)
        val = np.zeros((B, S), dtype=np.float32)
        qs = []
        for b, c in enumerate(cmds):
            t = c["text"]
            for i in range(L):                      # место токена без пробела в начале
                a, e = offs[b, i]
                while a < e and t[a:a + 1] == " ":
                    a += 1
                offs[b, i] = (a, e)
            q = quantities(t)[:S]
            qs.append(q)

            def over(span):
                return (offs[b, :, 0] < span[1]) & (offs[b, :, 1] > span[0]) & (offs[b, :, 1] > offs[b, :, 0])
            for s, (a, e, v) in enumerate(q):
                cand[b, s] = over((a, e))
                val[b, s] = math.log(max(v, 1e-3))
            for a, e in c.get("rest", ()):
                tags[b, :, K] = np.maximum(tags[b, :, K], over((a, e)))
            for k, it in enumerate(c.get("ints", ())):
                ex[b, k] = 1
                tags[b, :, k] = over(it["act"])
                if it["q"]:
                    s = next(s for s, (a, e, _) in enumerate(q) if (a, e) == tuple(it["q"]))
                    ptr[b, k], qown[b, s], qnow[b, s], qasp[b, s] = s, True, float(it["now"]), it["asp"]
                    if it["ev"]:
                        tags[b, :, K + 1 + s] = over(it["ev"])
        g = lambda x: torch.as_tensor(x, device=dev)  # noqa: E731
        return dict(hs=hs, mask=mask, cand=g(cand), tags=g(tags), ex=g(ex), ptr=g(ptr), qnow=g(qnow), qasp=g(qasp),
                    qown=g(qown), val=g(val), offs=offs, qs=qs)


def loss_fn(out, b):
    tags, ex, num, qh, val = out
    m = b["mask"][:, :, None].float()
    lt = (F.binary_cross_entropy_with_logits(tags, b["tags"], reduction="none") * m).sum() / m.sum() / N_TAG
    le = F.binary_cross_entropy_with_logits(ex, b["ex"])
    e = b["ex"] > 0
    lp = F.cross_entropy(num[e], b["ptr"][e])
    o = b["qown"]
    ln = F.binary_cross_entropy_with_logits(qh[..., 0][o], b["qnow"][o])
    la = F.cross_entropy(qh[..., 1:3][o], b["qasp"][o])
    parts = dict(tags=lt, ex=le, asp=la, now=ln, ptr=lp)
    if val is not None:
        cm = b["cand"].any(-1)
        parts["val"] = F.smooth_l1_loss(val[cm], b["val"][cm])
    return 4 * lt + le + la + ln + lp + parts.get("val", 0.0), parts


def _run(idx):
    """Самый длинный непрерывный отрезок среди номеров токенов."""
    best, cur = [], []
    for i in idx:
        cur = cur + [i] if cur and i == cur[-1] + 1 else [i]
        if len(cur) > len(best):
            best = cur
    return best


def decode(c, out, b, i):
    """Разбор одной команды из выходов сети: намерения и очищенный текст."""
    tags, ex, num, qh, val = out
    t, offs = c["text"], b["offs"][i]
    n = int(b["mask"][i].sum())
    on = (tags[i, :n] > 0).cpu().numpy()
    pieces = []                                   # куски действий с их местом в тексте — для очищенного текста

    def span(col, keep=False):
        r = _run([j for j in range(n) if on[j, col] and offs[j, 1] > offs[j, 0]])
        if r and keep:
            pieces.append((int(offs[r[0], 0]), t[offs[r[0], 0]:offs[r[-1], 1]]))
        return t[offs[r[0], 0]:offs[r[-1], 1]] if r else ""
    ints = []
    for k in range(K):
        if ex[i, k] <= 0:
            continue
        p = int(num[i, k].argmax())
        if p < len(b["qs"][i]):                   # якорь и вид берутся у выбранной длительности
            isnow = bool(qh[i, p, 0] > 0)
            ints.append(dict(act=span(k, True), asp=int(qh[i, p, 1:3].argmax()), now=isnow,
                             ev="" if isnow else span(K + 1 + p), q=p))
        else:                                     # длительности нет: начать сейчас
            ints.append(dict(act=span(k, True), asp=BEG, now=True, ev="", q=None))
    span(K, True)
    clean = norm(" and ".join(x for _, x in sorted(pieces)))
    return ints, clean


def score(c, ints, clean, qs):
    """Сравнение разбора с разметкой. Возвращает словарь признаков «верно ли»."""
    g = c["ints"]
    t = c["text"]
    r = dict(n=len(ints) == len(g))
    gq = [None if not it["q"] else next(s for s, (a, e, _) in enumerate(qs) if (a, e) == tuple(it["q"])) for it in g]
    if r["n"]:
        r["act"] = all(norm(p["act"]) == norm(t[x["act"][0]:x["act"][1]]) for p, x in zip(ints, g))
        r["asp"] = all(p["asp"] == x["asp"] for p, x in zip(ints, g))
        r["num"] = all(p["q"] == q for p, q in zip(ints, gq))
        r["anchor"] = all(p["now"] == x["now"] and (x["now"] or norm(p["ev"]) == norm(t[x["ev"][0]:x["ev"][1]]))
                          for p, x in zip(ints, g))
        r["color"] = all(p["now"] == x["now"] and (x["now"] or (x["color"] in p["ev"] and not any(
            o in p["ev"] for o in COLORS if o != x["color"]))) for p, x in zip(ints, g))
    else:
        r.update(act=False, asp=False, num=False, anchor=False, color=False)
    r["clean"] = clean == c["clean"]
    r["bind"] = r["n"] and r["num"] and r["color"]                       # что к чему привязано
    r["full"] = all(r[k] for k in ("n", "act", "asp", "num", "anchor", "clean"))
    # контроль «по порядку»: k-е по счёту намерение со временем берёт k-ю длительность, k-е с событием — k-е событие
    timed = [q for q in gq if q is not None]
    evs = [tuple(x["ev"]) for x in g if x["ev"]]
    r["order_num"] = timed == list(range(len(timed)))
    r["order"] = r["order_num"] and evs == sorted(set(evs))[: len(evs)] and len(set(evs)) == len(evs)
    return r


@torch.no_grad()
def evaluate(model, text, rows, bs=128, by_tpl=False):
    model.eval()
    res, bad, verr = [], [], []
    for j in range(0, len(rows), bs):
        cs = rows[j:j + bs]
        b = text(cs)
        out = model(b["hs"], b["mask"], b["cand"])
        for i, c in enumerate(cs):
            ints, clean = decode(c, out, b, i)
            r = score(c, ints, clean, b["qs"][i])
            res.append(dict(r, kind=c["kind"], cross=c["cross"], tpl=c.get("tpl")))
            if not r["full"] and len(bad) < 8:
                bad.append(dict(text=c["text"], want_clean=c["clean"], got_clean=clean, got=ints,
                                wrong=[k for k in ("n", "act", "asp", "num", "anchor", "clean") if not r[k]]))
            if out[4] is not None:
                for s, (_, _, v) in enumerate(b["qs"][i]):
                    verr.append(abs(math.exp(float(out[4][i, s])) - v))
    keys = ("full", "bind", "n", "act", "asp", "num", "anchor", "color", "clean", "order_num", "order")

    def agg(sel):
        return dict(count=len(sel), **{k: round(float(np.mean([x[k] for x in sel])), 4) for k in keys}) if sel else dict(count=0)
    m = dict(all=agg(res), single=agg([x for x in res if x["kind"] == "single"]),
             untimed=agg([x for x in res if x["kind"] == "untimed"]),
             double_inorder=agg([x for x in res if x["kind"] == "double" and not x["cross"]]),
             double_cross=agg([x for x in res if x["kind"] == "double" and x["cross"]]))
    if by_tpl:                      # по шаблонам: доля «целиком» и откуда шаблон известен обучению
        from cmds import tpl_status
        m["by_tpl"] = {t: dict(count=len(sel), full=round(float(np.mean([x["full"] for x in sel])), 4),
                               bind=round(float(np.mean([x["bind"] for x in sel])), 4), status=tpl_status(t))
                       for t in sorted({x["tpl"] for x in res}) for sel in [[x for x in res if x["tpl"] == t]]}
        for st in ("train", "compose", "new"):
            sel = [x for x in res if tpl_status(x["tpl"]) == st]
            m["status_" + st] = dict(agg(sel), templates=sum(v["status"] == st for v in m["by_tpl"].values()))
    if verr:
        v = np.array(verr)
        m["value"] = dict(n=len(v), median=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3),
                          within_015=round(float((v <= 0.15).mean()), 4))
    return m, bad


def eval_all(model, text, split, n, value):
    rep, bad = {}, {}
    for cond in CONDS:
        rep[cond], bad[cond] = evaluate(model, text, make_eval(split, cond, n))
    if value:                       # значения, которых не было в обучении: «дыры», вдвое длиннее, два знака
        for mode in ("robot", "holes", "x2", "dec2"):
            rng = np.random.default_rng([7, ("robot", "holes", "x2", "dec2").index(mode)])
            rows = [make_cmd(rng, "train", (), "single", qmode=mode) for _ in range(n)]
            rep["value_" + mode] = evaluate(model, text, rows)[0]["value"]
    return rep, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "test", "bytpl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--value", type=int, default=0)
    ap.add_argument("--qmode", default="wide")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", help="группа шаблонов для команды test")
    ap.add_argument("--tag", default="", help="имя файла результата (обязательно для ансамбля)")
    ap.add_argument("--refmix", type=float, default=0.0, help="доля двойных команд обучения с составными отсылками")
    ap.add_argument("--aug", type=float, default=0.0, help="доля случайных глагольных фраз на месте действия в обучении")
    ap.add_argument("--robot_acts", type=int, default=0,
                    help="в обучении формулировки действий — из набора для робота (tasks.ROBOT_ACTS), а не только группа train")
    ap.add_argument("--compose", type=float, default=0.0, help="доля команд обучения с составным шаблоном (cmds.compose_tpl)")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    run = os.path.join(here, "runs", args.name)
    wpath = os.path.join(run, "planner2.pt")
    dev = "cuda"
    torch.manual_seed(args.seed)
    text = Text(dev)
    if args.cmd == "train":
        assert not os.path.exists(wpath), f"{wpath} уже есть: новому прогону — новое имя"
        os.makedirs(run, exist_ok=True)
        model = Planner2(text.din, value=bool(args.value)).to(dev)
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
            b = text([make_cmd(rng, "train", qmode=args.qmode, aug=args.aug, refmix=args.refmix, compose=args.compose,
                               acts=racts) for _ in range(args.batch)])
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
                print(f"   dev/all: целиком {m['all']['full']:.3f} привязка {m['all']['bind']:.3f}", flush=True)
        torch.save(dict(model=model.state_dict(), args=vars(args)), wpath)
        split = "dev"
    else:                               # --name a,b,c — ансамбль; файл результата называется по --tag
        model = load_planner(args.name, text.din, dev, here)
        args.value = 0
        split = args.split
        if "," in args.name:
            assert args.tag, "для ансамбля нужен --tag: имя файла результата"
        args.name = args.tag or args.name
    if args.cmd == "bytpl":             # разбивка условия «незнакомые шаблоны» по шаблонам
        out = os.path.join(here, "results", f"{args.name}__{split}_bytpl.json")
        assert not os.path.exists(out), f"{out} уже есть"
        m, _ = evaluate(model, text, make_eval(split, "tpl", args.n), by_tpl=True)
        json.dump(dict(name=args.name, split=split, n=args.n, metrics=m), open(out, "w"), ensure_ascii=False, indent=1)
        for st in ("train", "compose", "new"):
            x = m["status_" + st]
            print(f"  {st:8s} шаблонов {x['templates']:2d}, команд {x['count']:4d}, целиком {x.get('full')}, привязка {x.get('bind')}")
        for t, v in m["by_tpl"].items():
            if v["full"] < 0.995:
                print(f"    {v['full']:.3f} [{v['status']}] {t}")
        print("->", out)
        return
    out = os.path.join(here, "results", f"{args.name}__{split}.json")
    assert not os.path.exists(out), f"{out} уже есть"
    rep, bad = eval_all(model, text, split, args.n, bool(args.value))
    json.dump(dict(name=args.name, split=split, n=args.n, train_args=vars(args), metrics=rep, failures=bad),
              open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\n{split}: условие — целиком / привязка / действие / событие / текст | контроль «по порядку»")
    for cond in CONDS:
        a = rep[cond]["all"]
        dc = rep[cond]["double_cross"]
        print(f"  {cond:5s} {a['full']:.3f} / {a['bind']:.3f} / {a['act']:.3f} / {a['anchor']:.3f} / {a['clean']:.3f}"
              f" | {a['order']:.3f}" + (f"   перекрёстные ({dc['count']}): привязка {dc['bind']:.3f}, по порядку {dc['order']:.3f}"
                                         if dc["count"] else ""))
    for k, v in rep.items():
        if k.startswith("value_"):
            print(f"  {k}: ошибка значения, с — медиана {v['median']}, 90 % {v['p90']}, в пределах 0,15 с {v['within_015']:.3f}")
    print("->", out)


if __name__ == "__main__":
    main()
