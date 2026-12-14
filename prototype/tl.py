"""Toy check of the "timeline" method (see ../METHOD.md, version 2, and README.md here).

World: a point robot on a 2D table, one button, two lamps that turn on at random times.
Task: start moving / hit the button at a moment t1 = anchor + N, optionally hold the
button for M seconds counted from the actual contact, then go home.
Everything is state-based (no images); the policy is a small flow-matching chunk generator.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

VC = 0.3          # cruise speed of the scripted oracle, table units per second
VMAX = 1.5 * VC   # top speed
H, R = 10, 5      # chunk length, steps executed before replanning
MARGIN = 1.0      # sleep ends this many seconds before the model has to act
SCAP = 7200.0     # sleep label when there is nothing scheduled at all
START, HIT = 0, 1
F64 = torch.float64
HOLES = [(4.0, 6.0), (20.0, 30.0)]   # durations never shown in training
L = 24            # max instruction length


def phi(d):
    """Multi-scale encoding of a time difference in seconds -> 42 features."""
    d = d.to(F64)
    per = 0.05 * 2.0 ** torch.arange(18, device=d.device, dtype=F64)
    ang = 2 * math.pi * d.unsqueeze(-1) / per
    cs = torch.tensor([0.1, 1.0, 10.0, 100.0, 1000.0], device=d.device, dtype=F64)
    out = torch.cat([ang.sin(), ang.cos(),
                     (torch.sign(d) * torch.log1p(d.abs() / 0.05) / 12.0).unsqueeze(-1),
                     (d.unsqueeze(-1) / cs).clamp(-1, 1)], -1)
    return out.float()


PHI = 42

# ----------------------------------------------------------------------------- instructions
WORDS = ("PAD PRESS THE BUTTON WAIT NUM SEC AFTER RED BLUE LAMP TURNS ON THEN EXACTLY IN AND "
         "HOLD IT FOR WHEN ONCE ; KEEP PRESSED LIGHTS UP").split()
V = {w: i for i, w in enumerate(WORDS)}


def build_templates():
    """Enumerate all instruction templates with their meaning."""
    anchors = [(0, 0, [])]
    for code, col in ((1, "RED"), (2, "BLUE")):
        anchors.append((code, 1, ["AFTER", col, "LAMP", "TURNS", "ON"]))
        anchors.append((code, 2, ["ONCE", "THE", col, "LAMP", "LIGHTS", "UP"]))
        anchors.append((code, 3, ["WHEN", col, "LAMP", "ON"]))
    rows = []
    for main in ("S1", "S2", "H1", "H2"):
        for anc, ph, a in anchors:
            if main == "S1":
                m = ["WAIT", "NUM", "SEC"] + a + ["THEN", "PRESS", "THE", "BUTTON"]
            elif main == "S2":
                m = a + ["WAIT", "NUM", "SEC", "AND", "PRESS", "THE", "BUTTON"]
            elif main == "H1":
                m = ["PRESS", "THE", "BUTTON", "EXACTLY"] + (["IN"] if anc == 0 else []) + ["NUM", "SEC"] + a
            else:
                m = ["EXACTLY"] + (["IN"] if anc == 0 else []) + ["NUM", "SEC"] + a + ["PRESS", "THE", "BUTTON"]
            for hold in ("none", "K1", "K2", "K3", "K4"):
                if hold == "none":
                    w, idxN = m, 0
                elif hold == "K1":
                    w, idxN = m + ["AND", "HOLD", "IT", "FOR", "NUM", "SEC"], 0
                elif hold == "K3":
                    w, idxN = m + ["AND", "KEEP", "IT", "PRESSED", "NUM", "SEC"], 0
                elif hold == "K2":
                    w, idxN = ["HOLD", "THE", "BUTTON", "FOR", "NUM", "SEC", ";"] + m, 1
                else:
                    w, idxN = ["KEEP", "THE", "BUTTON", "PRESSED", "FOR", "NUM", "SEC", ";"] + m, 1
                held = ((main == "H2" and anc == 2 and hold in ("K2", "K4")) or
                        (main == "S2" and anc == 1 and ph == 2 and hold == "K3") or
                        (main == "S1" and anc == 0 and hold == "K4") or
                        (main == "H1" and anc == 1 and ph == 3 and hold == "K1"))
                ids = [V[x] for x in w]
                assert len(ids) <= L, len(ids)
                npos = [i for i, x in enumerate(w) if x == "NUM"]
                rows.append(dict(ids=ids + [0] * (L - len(ids)), role=START if main[0] == "S" else HIT,
                                 anchor=anc, hold=hold != "none", idxN=idxN,
                                 npos=npos + [0] * (2 - len(npos)), held=held))
    return rows


_T = build_templates()


_TT = {}


def template_table(dev):
    if dev not in _TT:
        g = lambda k, dt=torch.long: torch.tensor([r[k] for r in _T], device=dev, dtype=dt)
        _TT[dev] = dict(ids=g("ids"), role=g("role"), anchor=g("anchor"), hold=g("hold", torch.bool),
                        idxN=g("idxN"), npos=g("npos"), held=g("held", torch.bool))
    return _TT[dev]


# ----------------------------------------------------------------------------- tasks
def sample_dur(B, dev, nmax, long_frac, long_max, holes):
    def draw(n):
        x = torch.exp(math.log(0.2) + torch.rand(n, device=dev, dtype=F64) * (math.log(nmax) - math.log(0.2)))
        small = torch.rand(n, device=dev) < 0.1
        x = torch.where(small, torch.rand(n, device=dev, dtype=F64) * 0.2, x)
        if long_frac > 0:
            lg = torch.rand(n, device=dev) < long_frac
            xl = torch.exp(math.log(nmax) + torch.rand(n, device=dev, dtype=F64) * (math.log(long_max) - math.log(nmax)))
            x = torch.where(lg, xl, x)
        return x
    x = draw(B)
    if holes:
        for _ in range(8):
            bad = torch.zeros(B, dtype=torch.bool, device=dev)
            for lo, hi in HOLES:
                bad |= (x >= lo) & (x < hi)
            if not bad.any():
                break
            x = torch.where(bad, draw(B), x)
        for lo, hi in HOLES:
            x = torch.where((x >= lo) & (x < hi), torch.full_like(x, lo * 0.98), x)
    return x


def sample_tasks(B, dev, nmax=60.0, long_frac=0.0, long_max=7200.0, holes=True, split="train",
                 N=None, M=None, dt=None, role=None, hold=None, anchor=None):
    tt = template_table(dev)
    ok = {"train": ~tt["held"], "heldout": tt["held"], "any": torch.ones_like(tt["held"])}[split].clone()
    if role is not None:
        ok &= tt["role"] == role
    if hold is not None:
        ok &= tt["hold"] == hold
    if anchor is not None:
        ok &= tt["anchor"] == anchor
    cand = ok.nonzero().squeeze(1)
    assert len(cand) > 0, "no instruction template matches this filter"
    ti = cand[torch.randint(0, len(cand), (B,), device=dev)]
    home = torch.rand(B, 2, device=dev, dtype=F64) * 0.8 + 0.1
    btn = torch.rand(B, 2, device=dev, dtype=F64) * 0.8 + 0.1
    for _ in range(20):
        close = (btn - home).norm(dim=-1) < 0.2
        if not close.any():
            break
        btn = torch.where(close[:, None], torch.rand(B, 2, device=dev, dtype=F64) * 0.8 + 0.1, btn)
    u = lambda a, b: torch.rand(B, device=dev, dtype=F64) * (b - a) + a
    tk = dict(home=home, btn=btn, ti=ti, role1=tt["role"][ti], anchor=tt["anchor"][ti], hold=tt["hold"][ti],
              idxN=tt["idxN"][ti], ins=tt["ids"][ti], npos=tt["npos"][ti],
              dt=torch.exp(u(math.log(0.05), math.log(0.2))) if dt is None else u(dt[0], dt[1]),
              t_red=u(0.5, 15.0), t_blue=u(0.5, 15.0),
              N=sample_dur(B, dev, nmax, long_frac, long_max, holes) if N is None else u(N[0], N[1]),
              M=sample_dur(B, dev, nmax, long_frac, long_max, holes) if M is None else u(M[0], M[1]))
    finish(tk)
    return tk


def finish(tk):
    z = torch.zeros_like(tk["t_red"])
    tk["ta"] = torch.where(tk["anchor"] == 0, z, torch.where(tk["anchor"] == 1, tk["t_red"], tk["t_blue"]))
    tk["t1"] = tk["ta"] + tk["N"]
    tk["d"] = (tk["btn"] - tk["home"]).norm(dim=-1)
    tk["t_go"] = torch.where(tk["role1"] == START, tk["t1"], torch.maximum(tk["t1"] - tk["d"] / VC, tk["ta"]))
    # numbers in order of appearance in the instruction
    first = torch.where(tk["idxN"] == 0, tk["N"], tk["M"])
    second = torch.where(tk["idxN"] == 0, tk["M"], tk["N"])
    tk["nvals"] = torch.stack([first, second], 1)
    tk["nmask"] = torch.stack([torch.ones_like(tk["hold"]), tk["hold"]], 1)
    tk["idxM"] = 1 - tk["idxN"]
    tk["fire1"] = torch.where(tk["role1"] == START, tk["t1"], tk["t1"] - 0.52 / VC)  # 0.52 ~ mean distance


def sel(d, m):
    return {k: v[m] for k, v in d.items()}


def oracle_v(tk, p, t, anc_k, con_k, t_c, fire=None):
    """Scripted feedback policy given what is known at the moment. Returns velocity.
    START: begin moving at t1 with cruise speed.
    HIT:   touch the button exactly at t1 -- leave home when the needed speed reaches cruise speed,
           then keep the speed that arrives exactly on time.
    fire=(f1, f2): behaviour available to a policy that only gets flags from an external timer.
    """
    to_b, to_h = tk["btn"] - p, tk["home"] - p
    db, dh = to_b.norm(dim=-1), to_h.norm(dim=-1)
    cruise = torch.clamp(db / tk["dt"], max=VC)
    if fire is None:
        need = db / torch.clamp(tk["t1"] - t, min=tk["dt"])
        thr = torch.where(dh <= 0.02, torch.full_like(db, VC * (1 - 1e-6)), torch.full_like(db, 0.5 * VC))
        start = tk["role1"] == START
        s1 = torch.where(start, cruise, torch.clamp(need, max=VMAX))
        late = t >= tk["t1"] - tk["dt"]          # the moment is here: close whatever gap is left
        go1 = anc_k & ~con_k & torch.where(start, t >= tk["t1"] - 1e-6, (need >= thr) | late)
        go2 = con_k & tk["hold"] & (t >= t_c + tk["M"] - 1e-6)
    else:
        s1 = cruise
        go1 = anc_k & ~con_k & fire[0]
        go2 = con_k & tk["hold"] & fire[1]
    sh = torch.clamp(dh / tk["dt"], max=VC)
    return (go1 * s1 / (db + 1e-9))[:, None] * to_b + (go2 * sh / (dh + 1e-9))[:, None] * to_h


def make_state(tk, p):
    rb, rh = tk["btn"] - p, tk["home"] - p
    return torch.cat([p, rb, rh, torch.tanh(rb * 20), torch.tanh(rh * 20),
                      torch.log(tk["dt"])[:, None] + 2.3], 1).float()


def build_inputs(tk, t0, p0, red_k, blue_k, anc_k, con_k, t_c):
    """Everything a model may see at decision time t0 (knowledge frozen at t0)."""
    z = torch.zeros_like(t0)
    tc = torch.where(con_k, t_c, z)
    t2 = tc + tk["M"]
    ev_t = torch.stack([tk["t_red"], tk["t_blue"], tc], 1)
    ev_v = torch.stack([red_k, blue_k, con_k], 1)
    it_t = torch.stack([tk["t1"], t2], 1)
    it_v = torch.stack([anc_k, con_k & tk["hold"]], 1)
    valid = torch.cat([ev_v, it_v], 1)
    tok_t = torch.where(valid, torch.cat([ev_t, it_t], 1), t0[:, None])
    tok_anc = torch.where(valid, torch.cat([ev_t, torch.stack([tk["ta"], tc], 1)], 1), t0[:, None])
    tok_fire = torch.where(valid, torch.cat([ev_t, torch.stack([tk["fire1"], t2], 1)], 1), t0[:, None] + 1e6)
    types = torch.cat([torch.tensor([0, 1, 2], device=t0.device).expand(len(t0), 3),
                       torch.stack([3 + tk["role1"], torch.full_like(tk["role1"], 5)], 1)], 1)
    anc_avail = torch.stack([torch.ones_like(red_k), red_k, blue_k, con_k], 1)
    anc_times = torch.where(anc_avail, torch.stack([z, tk["t_red"], tk["t_blue"], tc], 1), t0[:, None])
    state = make_state(tk, p0)
    return dict(state=state, t0=t0, dt=tk["dt"], types=types, tok_t=tok_t, tok_anc=tok_anc, tok_fire=tok_fire,
                valid=valid, ins=tk["ins"], npos=tk["npos"], nvals=tk["nvals"], nmask=tk["nmask"],
                anc_times=anc_times, anc_avail=anc_avail)


def sample_train(B, dev, cfg):
    tk = sample_tasks(B, dev, **cfg)
    spd = torch.where(tk["role1"] == START, torch.full_like(tk["d"], VC),
                      torch.clamp(tk["d"] / (tk["t1"] - tk["t_go"]).clamp(min=1e-3), min=VC, max=VMAX))
    t_arr = tk["t_go"] + tk["d"] / spd
    t2 = t_arr + tk["M"]
    t_home = t2 + tk["d"] / VC
    t_end = torch.where(tk["hold"], t_home, t_arr) + 3.0
    r = lambda: torch.rand(B, device=dev, dtype=F64)
    comp = torch.randint(0, 6, (B,), device=dev)
    base = torch.stack([tk["ta"], tk["t_go"], t_arr, torch.where(tk["hold"], t2, t_arr), r() * t_end, r() * t_end], 1)
    base = base.gather(1, comp[:, None]).squeeze(1)
    t0 = torch.where(comp < 4, base + r() * 3.5 - 2.5, base).clamp(min=0)
    t0 = torch.round(t0 / tk["dt"]) * tk["dt"]
    u = (tk["btn"] - tk["home"]) / tk["d"][:, None]
    p = tk["home"].clone()
    m1 = (t0 >= tk["t_go"]) & (t0 < t_arr)
    p = torch.where(m1[:, None], tk["home"] + ((t0 - tk["t_go"]) * spd)[:, None] * u, p)
    at_b = (t0 >= t_arr) & (~tk["hold"] | (t0 < t2))
    p = torch.where(at_b[:, None], tk["btn"], p)
    m2 = tk["hold"] & (t0 >= t2) & (t0 < t_home)
    p = torch.where(m2[:, None], tk["btn"] - ((t0 - t2) * VC)[:, None] * u, p)
    noisy = (torch.rand(B, device=dev) < 0.5)[:, None]
    p = p + noisy * 0.01 * torch.randn(B, 2, device=dev, dtype=F64)
    red_k, blue_k = t0 >= tk["t_red"], t0 >= tk["t_blue"]
    anc_k, con_k = t0 >= tk["ta"], t0 >= t_arr
    b = build_inputs(tk, t0, p, red_k, blue_k, anc_k, con_k, t_arr)
    # labels: roll the oracle forward with knowledge frozen at t0
    def roll(fire):
        q, acts = p.clone(), []
        for j in range(H):
            v = oracle_v(tk, q, t0 + j * tk["dt"], anc_k, con_k, t_arr, fire)
            acts.append(v)
            q = q + v * tk["dt"][:, None]
        return (torch.stack(acts, 1) / VC).float()
    b["A"] = roll(None)
    b["A_ext"] = roll((t0 >= tk["fire1"] - 1e-6, t0 >= t2 - 1e-6))
    db0, dh0 = (tk["btn"] - p).norm(dim=-1), (tk["home"] - p).norm(dim=-1)
    tgo = torch.where(tk["role1"] == START, tk["t1"], tk["t1"] - db0 / VC)
    s1 = (tgo - t0 - MARGIN).clamp(min=0)
    cap = torch.full_like(s1, SCAP)
    s2 = torch.where(tk["hold"], torch.where(t0 < t2, (t2 - t0 - MARGIN).clamp(min=0),
                                             torch.where(dh0 < 0.02, cap, torch.zeros_like(s1))), cap)
    b["sleep"] = torch.log1p(torch.where(~anc_k, cap, torch.where(~con_k, s1, s2))).float()
    # pointer form of the same decision: 0 stay awake, 1 sleep until an event, 2/3 sleep until intention 1/2
    # minus a margin; the far interval itself is never regressed, it is computed from the timeline
    L_ = lambda v: torch.full_like(tk["role1"], v)
    in_hold = torch.where(t0 < t2, torch.where(t2 - MARGIN - t0 > 1.0, L_(3), L_(0)),
                          torch.where(dh0 < 0.02, L_(1), L_(0)))
    b["sl_cls"] = torch.where(~anc_k, L_(1), torch.where(~con_k, torch.where(tgo - MARGIN - t0 > 1.0, L_(2), L_(0)),
                                                         torch.where(tk["hold"], in_hold, L_(1))))
    b["sl_mar"] = torch.where(b["sl_cls"] == 2, tk["t1"] - tgo + MARGIN, torch.full_like(tgo, MARGIN)).float()
    # planner supervision
    b["y_role"] = torch.stack([1 + tk["role1"], torch.where(tk["hold"], 3, 0)], 1)
    b["y_anc"] = torch.stack([tk["anchor"], torch.full_like(tk["anchor"], 3)], 1)
    b["y_num"] = torch.stack([tk["idxN"], tk["idxM"]], 1)
    b["hold"] = tk["hold"]
    return b


# ----------------------------------------------------------------------------- model
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class Net(nn.Module):
    """variant: how time reaches the action generator.
    ours  - every action sees its own time difference to every timeline entry
    chunk - one time difference per chunk (measured from the decision moment)
    raw   - the number N and the elapsed time as two separate encodings, no difference
    ext   - a binary flag set by an external timer; none - no time at all
    planner=True: intentions are not given; the model derives them from the instruction
    """

    def __init__(s, variant="ours", planner=False, d=128, sleep_head="reg", sat=0.0):
        super().__init__()
        s.variant, s.planner, s.d, s.sleep_head, s.sat = variant, planner, d, sleep_head, sat
        fdim = {"ours": PHI, "chunk": PHI, "raw": 2 * PHI, "none": 0, "ext": 1}[variant]
        s.type_emb = nn.Embedding(6, 32)
        s.tok = mlp(32 + fdim, d, d)
        s.state = mlp(11, d, d)
        s.act_in = nn.Linear(2, d)
        s.pos = nn.Parameter(torch.randn(H, d) * 0.02)
        s.semb = mlp(32, d, d)
        layer = nn.TransformerEncoderLayer(d, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        s.out = nn.Linear(d, 2)
        s.sleep = mlp(2 * d, d, 1 if sleep_head == "reg" else 5)
        if planner:
            s.wemb = nn.Embedding(len(WORDS), d)
            s.ppos = nn.Parameter(torch.randn(L, d) * 0.02)
            pl = nn.TransformerEncoderLayer(d, 4, 256, dropout=0.0, batch_first=True, norm_first=True)
            s.enc = nn.TransformerEncoder(pl, 2, enable_nested_tensor=False)
            s.slotq = nn.Parameter(torch.randn(2, d) * 0.5)
            s.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
            s.role_head, s.anc_head, s.num_q = nn.Linear(d, 4), nn.Linear(d, 4), nn.Linear(d, d)
            s.role_emb = nn.Embedding(3, 32)
            s.intm = mlp(32 + PHI, d, d)

    def ph(s, dlt):
        """Encoding of a time difference; with sat > 0 everything farther than sat seconds looks the same."""
        return phi(dlt.clamp(-s.sat, s.sat) if s.sat > 0 else dlt)

    def plan(s, b):
        pad = b["ins"] == 0
        hs = s.enc(s.wemb(b["ins"]) + s.ppos, src_key_padding_mask=pad)
        z, _ = s.xattn(s.slotq.expand(len(pad), -1, -1), hs, hs, key_padding_mask=pad)
        hn = hs.gather(1, b["npos"][:, :, None].expand(-1, -1, s.d))
        num = torch.einsum("bsd,bnd->bsn", s.num_q(z), hn) / math.sqrt(s.d)
        num = num.masked_fill(~b["nmask"][:, None, :], -1e4)
        return s.role_head(z), s.anc_head(z), num

    def cond(s, b):
        B, dev = len(b["t0"]), b["t0"].device
        ta = b["t0"][:, None] + torch.arange(H, device=dev, dtype=F64)[None] * b["dt"][:, None]   # [B,H]
        K = 3 if s.planner else 5
        tt, valid = b["tok_t"][:, :K], b["valid"][:, :K]
        te = s.type_emb(b["types"][:, :K])[:, None].expand(-1, H, -1, -1)
        if s.variant == "ours":
            f = s.ph(tt[:, None, :] - ta[:, :, None])
        elif s.variant == "chunk":
            f = s.ph(tt - b["t0"][:, None])[:, None].expand(-1, H, -1, -1)
        elif s.variant == "raw":
            anc = b["tok_anc"][:, :K]
            f = torch.cat([s.ph(tt - anc), s.ph(b["t0"][:, None] - anc)], -1)[:, None].expand(-1, H, -1, -1)
        elif s.variant == "ext":
            f = (b["t0"][:, None] >= b["tok_fire"][:, :K] - 1e-6).float()[:, None, :, None].expand(-1, H, -1, -1)
        else:
            f = te[..., :0]
        c = (s.tok(torch.cat([te, f], -1)) * valid[:, None, :, None]).sum(2)           # [B,H,d]
        aux = None
        s.it_t, s.it_v = b["tok_t"][:, 3:5], b["valid"][:, 3:5]     # intention times for the sleep arithmetic
        if s.planner:
            rl, al, nl = s.plan(b)
            aux = (rl, al, nl)
            pr = rl.softmax(-1)[..., 1:]                                               # [B,S,3]
            pa = al.softmax(-1) * b["anc_avail"][:, None, :]                           # [B,S,4]
            pn = nl.softmax(-1)                                                        # [B,S,2]
            w = (pr[:, :, :, None, None] * pa[:, :, None, :, None] * pn[:, :, None, None, :]).sum(1)  # [B,3,4,2]
            tstar = b["anc_times"][:, :, None] + b["nvals"][:, None, :]               # [B,4,2]
            f = s.ph(tstar[:, None] - ta[:, :, None, None])                            # [B,H,4,2,PHI]
            ai, ni = al.argmax(-1), nl.argmax(-1)                                      # hard choice per slot
            s.it_t = b["anc_times"].gather(1, ai) + b["nvals"].gather(1, ni)
            s.it_v = (rl.argmax(-1) != 0) & b["anc_avail"].gather(1, ai)
            inp = torch.cat([s.role_emb.weight[None, None, :, None, None, :].expand(B, H, 3, 4, 2, 32),
                             f[:, :, None].expand(B, H, 3, 4, 2, PHI)], -1)
            c = c + (s.intm(inp) * w[:, None, ..., None]).sum((2, 3, 4))
        return c, aux

    def field(s, b, c, x, sv):
        fr = torch.exp(-torch.arange(16, device=x.device) * 0.5)[None] * sv[:, None] * 30
        se = s.semb(torch.cat([fr.sin(), fr.cos()], -1))
        st = s.state(b["state"])
        h = s.act_in(x) + s.pos[None] + se[:, None] + st[:, None] + c
        return s.out(s.tr(h))

    def forward(s, b, x, sv):
        c, aux = s.cond(b)
        st = s.state(b["state"])
        so = s.sleep(torch.cat([st, c[:, 0]], -1))
        return s.field(b, c, x, sv), (so.squeeze(-1) if s.sleep_head == "reg" else so), aux

    def wake_time(s, b, so, safe=False):
        """Absolute time until which the model wants to sleep (t0 = stay awake, inf = until an event).
        safe: the model only decides whether to sleep and how early to wake up; the target is always the
        earliest intention that is still ahead, so a wrong pointer cannot make it sleep past its own plan."""
        t0 = b["t0"]
        if s.sleep_head == "reg":
            return t0 + torch.expm1(so.squeeze(-1).double()).clamp(min=0)
        if safe:
            ahead = torch.where(s.it_v & (s.it_t > t0[:, None]), s.it_t, torch.full_like(s.it_t, float("inf")))
            tgt = ahead.min(1).values - F.softplus(so[:, 4]).double()
            return torch.where(so[:, :4].argmax(-1) == 0, t0, tgt)
        logits = so[:, :4].clone()
        logits[:, 2:] = logits[:, 2:].masked_fill(~s.it_v, -1e4)
        cls = logits.argmax(-1)
        margin = F.softplus(so[:, 4]).double()
        tgt = s.it_t.gather(1, (cls - 2).clamp(min=0)[:, None]).squeeze(1) - margin
        inf = torch.full_like(t0, float("inf"))
        return torch.where(cls == 0, t0, torch.where(cls == 1, inf, tgt))

    @torch.no_grad()
    def sample(s, b, n=8, safe=False):
        c, _ = s.cond(b)
        x = torch.randn(len(b["t0"]), H, 2, device=c.device)
        for i in range(n):
            sv = torch.full((len(x),), i / n, device=c.device)
            x = x + s.field(b, c, x, sv) / n
        st = s.state(b["state"])
        return x, s.wake_time(b, s.sleep(torch.cat([st, c[:, 0]], -1)), safe)


def binding_acc(aux, b, parts=False):
    """Share of examples where the decoded set of intentions equals the true one (slot order free)."""
    rl, al, nl = aux
    r, a, n = rl.argmax(-1), al.argmax(-1), nl.argmax(-1)
    yr, ya, yn = b["y_role"], b["y_anc"], b["y_num"]
    act = yr != 0

    def match(p):
        rr, aa, nn_ = r[:, p], a[:, p], n[:, p]
        k_role, k_anc, k_num = (rr == yr), ~act | (aa == ya), ~act | (nn_ == yn)
        return (k_role & k_anc & k_num).all(1), k_role.all(1), k_anc.all(1), k_num.all(1)
    m0, m1 = match([0, 1]), match([1, 0])
    full = (m0[0] | m1[0]).float()
    if not parts:
        return full
    best = m0[0] | ~m1[0]          # which slot order to report the parts for
    pick = lambda i: torch.where(best, m0[i], m1[i]).float().mean().item()
    return dict(full=round(full.mean().item(), 4), role=round(pick(1), 4), anchor=round(pick(2), 4),
                number=round(pick(3), 4))


# ----------------------------------------------------------------------------- training
def train(a):
    dev = "cuda"
    torch.manual_seed(a.seed)
    model = Net(a.variant, a.planner, sleep_head=a.sleep_head, sat=a.sat).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.03)
    cfg = dict(nmax=a.nmax, long_frac=a.long_frac, long_max=a.long_max, holes=True, split="train")
    t_start, log = time.time(), []
    for it in range(a.steps):
        b = sample_train(a.batch, dev, cfg)
        A = b["A_ext"] if a.variant == "ext" else b["A"]
        eps = torch.randn_like(A)
        sv = torch.rand(a.batch, device=dev)
        x = (1 - sv)[:, None, None] * eps + sv[:, None, None] * A
        pred, slp, aux = model(b, x, sv)
        l_act = F.mse_loss(pred, A - eps)
        if a.sleep_head == "reg":
            l_slp = F.smooth_l1_loss(slp, b["sleep"])
        else:
            timed = (b["sl_cls"] >= 2).float()
            l_slp = 3 * F.cross_entropy(slp[:, :4], b["sl_cls"]) + \
                3 * (F.smooth_l1_loss(F.softplus(slp[:, 4]), b["sl_mar"], reduction="none") * timed).mean()
        loss = l_act + 0.1 * l_slp
        if a.planner and a.sup:
            rl, al, nl = aux
            act = (b["y_role"] != 0).float()
            ce = F.cross_entropy(rl.flatten(0, 1), b["y_role"].flatten())
            ce = ce + (F.cross_entropy(al.flatten(0, 1), b["y_anc"].flatten(), reduction="none") * act.flatten()).mean()
            ce = ce + (F.cross_entropy(nl.flatten(0, 1), b["y_num"].flatten(), reduction="none") * act.flatten()).mean()
            loss = loss + 0.3 * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 1000 == 0 or it == a.steps - 1:
            rec = dict(it=it, act=round(l_act.item(), 5), slp=round(l_slp.item(), 4), sec=round(time.time() - t_start))
            if a.planner:
                rec["bind"] = round(binding_acc(aux, b).mean().item(), 4)
            log.append(rec)
            print(json.dumps(rec), flush=True)
    os.makedirs("runs", exist_ok=True)
    torch.save(dict(sd=model.state_dict(), variant=a.variant, planner=a.planner, args=vars(a), log=log),
               f"runs/{a.name}.pt")


def load(name, dev="cuda"):
    ck = torch.load(f"runs/{name}.pt", map_location=dev)
    m = Net(ck["variant"], ck["planner"], sleep_head=ck["args"].get("sleep_head", "reg"),
            sat=ck["args"].get("sat", 0.0)).to(dev)
    m.load_state_dict(ck["sd"])
    return m.eval()


# ----------------------------------------------------------------------------- closed loop
@torch.no_grad()
def rollout(tk, model=None, use_sleep=False, replan_on_fire=False, pause=False, record=False, safe=False):
    """Closed-loop run. model=None runs the scripted oracle (reference)."""
    dev, B = tk["dt"].device, len(tk["dt"])
    dt, home, btn = tk["dt"], tk["home"], tk["btn"]
    p = home.clone()
    con_k = torch.zeros(B, dtype=torch.bool, device=dev)
    t_c = torch.full((B,), 1e9, dtype=F64, device=dev)
    prev = torch.zeros(B, 5, dtype=torch.bool, device=dev)
    chunk = torch.zeros(B, H, 2, device=dev)
    idx = torch.full((B,), R, device=dev)
    sleep_until = torch.zeros(B, dtype=F64, device=dev)
    backoff = torch.ones(B, dtype=F64, device=dev)     # check-in interval of a sleep that has no target time
    nan = lambda: torch.full((B,), float("nan"), dtype=F64, device=dev)
    first_move, leave = nan(), nan()
    disp_wait = torch.zeros(B, dtype=F64, device=dev)
    disp_hold = torch.zeros(B, dtype=F64, device=dev)
    ndec = torch.zeros(B, device=dev)
    t_end = tk["t1"] + 2 * tk["d"] / VC + torch.where(tk["hold"], tk["M"] + tk["d"] / VC, torch.zeros_like(dt)) + 4.0
    nsteps = int(torch.ceil(t_end / dt).max().item())
    ar = torch.arange(B, device=dev)
    rec = []
    # optional stall of the whole control loop: the clock keeps running, the robot gets no commands
    p_start = tk["ta"] + 0.5 + 2.0 * torch.rand(B, device=dev, dtype=F64)
    p_len = (2.0 + 2.0 * torch.rand(B, device=dev, dtype=F64)) * (1.0 if pause else 0.0)
    jumped = torch.zeros(B, dtype=torch.bool, device=dev)
    ff = model is not None and use_sleep and not pause and not replan_on_fire and not record
    inf = torch.full((B,), float("inf"), dtype=F64, device=dev)
    k = -1
    while k + 1 < nsteps:
        k += 1
        jump_now = (k * dt >= p_start) & pause
        t = k * dt + jump_now * p_len
        resumed = jump_now & ~jumped
        jumped = jump_now
        active = t <= t_end
        red_k, blue_k, anc_k = t >= tk["t_red"] - 1e-9, t >= tk["t_blue"] - 1e-9, t >= tk["ta"] - 1e-9
        fired1 = anc_k & (t >= tk["fire1"] - 1e-9)
        fired2 = con_k & tk["hold"] & (t >= t_c + tk["M"] - 1e-9)
        known = torch.stack([red_k, blue_k, con_k, fired1 & replan_on_fire, fired2 & replan_on_fire], 1)
        new_ev = (known & ~prev).any(1) | resumed
        prev = known
        asleep = torch.zeros(B, dtype=torch.bool, device=dev)
        if model is None:
            v = oracle_v(tk, p, t, anc_k, con_k, t_c)
        else:
            asleep = (t < sleep_until) & ~new_ev
            need = active & ~asleep & ((idx >= R) | new_ev)
            if need.any():
                b = build_inputs(sel(tk, need), t[need], p[need], red_k[need], blue_k[need], anc_k[need],
                                 con_k[need], t_c[need])
                a_, wake = model.sample(b, safe=safe)
                chunk[need], idx[need] = a_, 0
                ndec[need] += 1
                sleep_until[need] = 0
                if use_sleep:
                    rem = wake - t[need]                 # check in again after half of the remaining time
                    ni = need.nonzero().squeeze(1)
                    backoff[ni[new_ev[ni] | (rem <= 1.0) | torch.isfinite(rem)]] = 1.0
                    ii, dur = ni[rem > 1.0], rem[rem > 1.0] / 2
                    if safe:                             # no target time: check in after 1, 2, 4, ... seconds
                        dur = torch.where(torch.isfinite(dur), dur, backoff[ii])
                        backoff[ii] = torch.where(torch.isfinite(rem[rem > 1.0]), backoff[ii], backoff[ii] * 2)
                    sleep_until[ii] = t[ii] + dur
                    idx[ii] = R
            asleep = t < sleep_until
            v = chunk[ar, idx.clamp(max=H - 1)].double() * VC
            v = v * (~asleep & active)[:, None]
            idx = torch.where(asleep, idx, idx + 1)
        moving = v.norm(dim=-1) > 0.5 * VC
        fm = moving & first_move.isnan() & ~con_k
        first_move[fm] = t[fm]
        lv = moving & con_k & leave.isnan()
        leave[lv] = t[lv]
        if record:
            rec.append((t.float().cpu(), p.float().cpu(), asleep.cpu()))
        p = p + v * dt[:, None]
        dh, db = (p - home).norm(dim=-1), (p - btn).norm(dim=-1)
        disp_wait = torch.maximum(disp_wait, torch.where((t < tk["t_go"] - 0.5) & ~con_k, dh, torch.zeros_like(dh)))
        disp_hold = torch.maximum(disp_hold, torch.where(con_k & tk["hold"] & (t < t_c + tk["M"] - 0.5), db,
                                                         torch.zeros_like(db)))
        newc = ~con_k & (db < 0.01)
        t_c[newc] = (t + dt)[newc]
        con_k |= newc
        if ff:
            # skip the stretch in which every robot sleeps and no lamp can turn on: nothing changes there
            tn = (k + 1) * dt
            live = tn <= t_end
            if not live.any():
                break
            if (~live | (tn < sleep_until)).all():
                nxt = sleep_until.clone()
                for ev in (tk["t_red"], tk["t_blue"]):
                    nxt = torch.minimum(nxt, torch.where(ev > t, ev, inf))
                nxt = torch.minimum(nxt, t_end)
                k_to = int(torch.floor(torch.where(live, nxt / dt, inf).min()).item()) - 2   # land a step early
                if k_to > k:
                    k = min(k_to, nsteps - 1)
    out = dict(first_move=first_move, t_c=t_c, leave=leave, disp_wait=disp_wait, disp_hold=disp_hold,
               ndec=ndec, con=con_k)
    if record:
        out["rec"] = (torch.stack([r_[0] for r_ in rec]), torch.stack([r_[1] for r_ in rec]),
                      torch.stack([r_[2] for r_ in rec]))
    return out


def metrics(tk, r):
    """Timing errors in seconds relative to the instruction, plus failure rates."""
    out = {}
    tol = 2 * tk["dt"] + 0.05

    def summ(name, e, mask, miss):
        e, tl = e[mask & ~miss], tol[mask & ~miss]
        n = int(mask.sum().item())
        if n == 0:
            return
        out[name] = dict(n=n, miss=round(miss[mask].float().mean().item(), 4))
        if len(e):
            out[name].update(bias=round(e.mean().item(), 3), med_abs=round(e.abs().median().item(), 3),
                             p90_abs=round(e.abs().quantile(0.9).item(), 3),
                             within=round((e.abs() <= tl).float().sum().item() / n, 4))
    st = tk["role1"] == START
    summ("start", r["first_move"] - tk["t1"], st, r["first_move"].isnan())
    feas = (tk["role1"] == HIT) & (tk["N"] >= tk["d"] / VC + 0.3)
    summ("hit", r["t_c"] - tk["t1"], feas, ~r["con"])
    summ("release", r["leave"] - (r["t_c"] + tk["M"]), tk["hold"] & r["con"], r["leave"].isnan())
    out["premature_wait"] = round((r["disp_wait"] > 0.03).float().mean().item(), 4)
    out["premature_start_role"] = round((r["disp_wait"][st] > 0.03).float().mean().item(), 4) if st.any() else 0.0
    out["premature_hold"] = round((r["disp_hold"][tk["hold"]] > 0.03).float().mean().item(), 4) if tk["hold"].any() else 0.0
    out["drift_wait_max"] = round(r["disp_wait"].max().item(), 4)
    out["decisions"] = round(r["ndec"].mean().item(), 1)
    return out


SUITES = {
    # name: (kwargs for sample_tasks, batch)
    "seen":     (dict(holes=True), 1024),
    "holes_N":  (dict(N=(4.0, 6.0), M=(20.0, 30.0)), 1024),
    "x2":       (dict(N=(60.0, 120.0), M=(60.0, 120.0)), 512),
    "rate_fast": (dict(dt=(0.03, 0.035), N=(1.0, 30.0), M=(1.0, 30.0)), 512),
    "rate_slow": (dict(dt=(0.3, 0.33), N=(3.0, 30.0), M=(3.0, 30.0)), 512),
    "hit_only": (dict(role=HIT, hold=False, N=(6.0, 20.0)), 1024),
    "pausable": (dict(N=(12.0, 20.0), hold=False), 1024),
    "wait_600": (dict(N=(500.0, 800.0), hold=False, dt=(0.1, 0.1)), 256),
    "hold_600": (dict(N=(1.0, 5.0), M=(500.0, 800.0), hold=True, dt=(0.1, 0.1)), 256),
    "wait_3600": (dict(N=(3000.0, 4000.0), hold=False, dt=(0.2, 0.2)), 128),
    "wait_36000": (dict(N=(30000.0, 40000.0), hold=False, dt=(0.25, 0.25)), 64),
    "rate_slow2": (dict(dt=(0.24, 0.26), N=(3.0, 30.0), M=(3.0, 30.0)), 512),
    "long_any": (dict(N=(3000.0, 4000.0), M=(1.0, 20.0), dt=(0.2, 0.2)), 128),
    "hit_dt02": (dict(role=HIT, hold=False, N=(6.0, 20.0), dt=(0.2, 0.2)), 1024),
    "hit_dt01": (dict(role=HIT, hold=False, N=(6.0, 20.0), dt=(0.1, 0.1)), 1024),
    "long_any01": (dict(N=(3000.0, 4000.0), M=(1.0, 20.0), dt=(0.1, 0.1)), 128),
    "wait_10h": (dict(N=(30000.0, 40000.0), hold=False, dt=(0.1, 0.1)), 64),
    # large samples; the waits end within one minute of each other so that the awake phases are simulated together
    "big_10min": (dict(N=(600.0, 660.0), M=(1.0, 20.0), dt=(0.1, 0.1)), 1024),
    "big_1h": (dict(N=(3600.0, 3660.0), M=(1.0, 20.0), dt=(0.1, 0.1)), 1024),
    "big_10h": (dict(N=(36000.0, 36060.0), M=(1.0, 20.0), dt=(0.1, 0.1)), 1024),
    "big_week": (dict(N=(604800.0, 604860.0), M=(1.0, 20.0), dt=(0.1, 0.1)), 1024),
    "big_hold_10h": (dict(N=(1.0, 20.0), M=(36000.0, 36060.0), hold=True, dt=(0.1, 0.1)), 1024),
}


def evaluate(a):
    dev = "cuda"
    res = {}
    for name in a.suites.split(","):
        kw, B = SUITES[name]
        torch.manual_seed(1234)
        tk = sample_tasks(B, dev, split=a.split, **kw)
        t0 = time.time()
        if a.name == "oracle":
            r = rollout(tk, pause=a.pause)
        else:
            torch.manual_seed(a.seed)
            r = rollout(tk, load(a.name), use_sleep=a.sleep, replan_on_fire=a.fire, pause=a.pause, safe=a.safe)
        res[name] = metrics(tk, r)
        res[name]["sec"] = round(time.time() - t0)
        if name == "hit_only":   # does the arrival error depend on the distance to the button?
            e = (r["t_c"] - tk["t1"])
            ok = r["con"]
            if ok.sum() > 10:
                res[name]["corr_err_dist"] = round(torch.corrcoef(torch.stack([e[ok], tk["d"][ok]]))[0, 1].item(), 3)
        print(name, json.dumps(res[name]), flush=True)
    os.makedirs("results", exist_ok=True)
    tag = (a.name + ("_sleep" if a.sleep else "") + ("_safe" if a.safe else "") + ("_fire" if a.fire else "")
           + ("_pause" if a.pause else "")
           + ("_" + a.split if a.split != "train" else ""))
    json.dump(res, open(f"results/{tag}__{a.suites.replace(',', '+')[:60]}.json", "w"), indent=1)


@torch.no_grad()
def bind_eval(a):
    dev = "cuda"
    m = load(a.name)
    out = {}
    for split in ("train", "heldout"):
        torch.manual_seed(7)
        b = sample_train(8192, dev, dict(split=split, holes=False))
        _, aux = m.cond(b)
        out[split] = binding_acc(aux, b, parts=True)
    print(json.dumps(out))
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(f"results/{a.name}__binding.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "bind"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--planner", action="store_true")
    ap.add_argument("--sup", action="store_true", help="supervise the planner's pointers")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--nmax", type=float, default=60.0)
    ap.add_argument("--long_frac", type=float, default=0.0)
    ap.add_argument("--long_max", type=float, default=7200.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sleep_head", default="reg", choices=["reg", "ptr"],
                    help="reg: regress the sleep length; ptr: point at a timeline entry, code computes the time")
    ap.add_argument("--sat", type=float, default=0.0, help="time differences beyond this many seconds look the same")
    ap.add_argument("--suites", default="seen,holes_N,x2")
    ap.add_argument("--split", default="train")
    ap.add_argument("--sleep", action="store_true")
    ap.add_argument("--fire", action="store_true", help="external timer: replan on the frame the timer fires")
    ap.add_argument("--pause", action="store_true", help="stall the control loop for 2-4 s during the wait")
    ap.add_argument("--safe", action="store_true", help="sleep target = earliest pending intention; untimed sleep backs off")
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "bind": bind_eval}[a.cmd](a)
