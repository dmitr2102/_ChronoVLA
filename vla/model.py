"""SmolVLA с входом линии времени. Окружение chronovla-train.

Варианты:
  none  — SmolVLA без изменений: картинки, инструкция, суставы;
  ours  — каждое действие чанка получает разности времени до записей линии времени;
  chunk — те же разности, но одни на весь чанк (взяты для первого действия);
  raw   — в вектор состояния добавлены числа: сигнал был, секунд с сигнала, задержка N;
  ext   — в вектор состояния добавлен флаг внешнего таймера;
  tl2   — шаг 1б этапа 1: линия времени — список до 8 записей (событие, намерение, «получена команда», свой
          схват, своё касание); у намерения есть вид (выполнить к моменту / начать в момент) и содержание —
          состояния языковой части для куска фразы с действием, закодированного отдельно. Каждое действие чанка
          читает список вниманием по записям (класс TL2In). Текст на входе — очищенная команда без слов о времени;
  tl3   — этап 2, шаг 2а: как tl2, но типов записей шесть (добавлено своё событие «куб поднят») и видов намерения
          три (добавлен «закончить к моменту» — конец удержания);
  tl3p  — как tl3, плюс четвёртый вид записи-намерения «держать» (PEND): у действия есть удержание, а конец ещё
          не назначен. Запись стоит на линии времени вместе с намерением начала, момента у неё нет; когда случилось
          своё событие, её сменяет запись «закончить к моменту» (у удержания без срока она остаётся);
  plan  — как ours, но намерение строит сама модель: планировщик намерений (головы-указатели поверх
          замороженных состояний языковой части SmolVLA) выбирает якорь («сейчас» или событие,
          названное в инструкции) и число из инструкции; момент считает код. Событие на линию
          времени пишет наблюдатель (класс Watcher, обучается отдельно, train_watch.py).
Код LeRobot не правится: слой action_in_proj оборачивается модулем, который прибавляет
признаки времени к вложению каждого действия.

Шаг 1в («время как надстройка»): вариант tl2 можно обучать по частям (set_trainable): all — генератор действий
целиком, как в шаге 1б; tl — только чтение линии времени (TL2In без исходного слоя вложения действий), всё
остальное заморожено; tl+lora — оно же и малые адаптеры (LoRALinear) во всех линейных слоях генератора. В файле
весов лежат только обучавшиеся веса и ссылка на файл, поверх которого шло обучение; модель собирает load_ckpt.
"""
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DT, PHI_DIM, number_spans, phi  # noqa: E402

BASE = "lerobot/smolvla_base"
H = 50                      # длина чанка SmolVLA: 2,5 с при 20 Гц
K_REC = 2                   # записи линии времени: событие «лампа», намерение «поставить куб»
TL_DIM = K_REC * (1 + PHI_DIM)
# Внешний таймер срабатывает за столько шагов до цели. 9 — длина опускания в основной задаче;
# для задачи с переменной высотой задаётся переменной окружения (лучшее фиксированное значение — 15).
EXT_LEAD = int(os.environ.get("CHRONO_EXT_LEAD", 9))
VARIANTS = ("none", "ours", "chunk", "raw", "ext", "plan", "role", "tl2", "tl3", "tl3p")
S_NUM = 2                   # сколько чисел из инструкции может рассматривать указатель числа
# Роль намерения (вариант role; как START/HIT в prototype/tl.py): что должно произойти в момент t*.
ROLES = ("place", "pick", "start")   # куб лежит на диске | куб схвачен | робот трогается
N_ROLE = len(ROLES)
PLAN_VARIANTS = ("plan", "role")
IMG_KEYS = ("observation.images.base", "observation.images.hand")


def state_dim(variant):
    return 9 + {"raw": 3, "ext": 1}.get(variant, 0)


def tl_features(k0, sig, target, variant, sat):
    """Признаки линии времени для чанка, начатого на шаге k0.

    k0, sig, target — массивы (B,) в шагах; sig < 0 означает, что сигнала ещё не было
    (записей нет). Возвращает (B, H, TL_DIM).
    """
    k0 = np.asarray(k0, dtype=np.float64)
    sig = np.asarray(sig, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    i = np.zeros(H) if variant == "chunk" else np.arange(H, dtype=np.float64)
    t = (k0[:, None] + i[None, :]) * DT
    valid = (sig >= 0).astype(np.float32)[:, None, None] * np.ones((1, H, 1), dtype=np.float32)
    d_ev = sig[:, None] * DT - t
    d_int = target[:, None] * DT - t
    out = np.concatenate([valid, phi(d_ev, sat), valid, phi(d_int, sat)], -1)
    return out * valid


def extra_state(k0, sig, target, variant):
    """Добавка к вектору состояния для вариантов raw и ext. (B, 3), (B, 1) или (B, 0)."""
    k0 = np.asarray(k0, dtype=np.float64)
    sig = np.asarray(sig, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    on = sig >= 0
    if variant == "raw":
        return np.stack([on, np.where(on, (k0 - sig) * DT, 0.0), np.where(on, (target - sig) * DT, 0.0)], -1).astype(np.float32)
    if variant == "ext":
        return (on & (k0 >= target - EXT_LEAD)).astype(np.float32)[:, None]
    return np.zeros((len(k0), 0), dtype=np.float32)


def tl_features2(k0, ev, target, tvalid, sat, role=None):
    """Как tl_features, но наличие намерения задаётся отдельно от события (якорь «сейчас» — без события).
    k0, ev, target: (B,) в шагах, ev < 0 — события нет; tvalid: (B,) есть ли намерение. -> (B, H, TL_DIM)."""
    k0, ev, target = (np.asarray(x, dtype=np.float64) for x in (k0, ev, target))
    t = (k0[:, None] + np.arange(H, dtype=np.float64)[None, :]) * DT
    ve = np.broadcast_to((ev >= 0).astype(np.float32)[:, None, None], (len(k0), H, 1))
    vi = np.broadcast_to(np.asarray(tvalid, dtype=np.float32)[:, None, None], (len(k0), H, 1))
    fe = phi(ev[:, None] * DT - t, sat) * ve
    fi = phi(target[:, None] * DT - t, sat) * vi
    out = [ve, fe, vi, fi]
    if role is not None:              # роль намерения (вариант role): one-hot, только когда намерение есть
        r = np.eye(N_ROLE, dtype=np.float32)[np.asarray(role, dtype=np.int64)]
        out.append(np.broadcast_to(r[:, None, :], (len(k0), H, N_ROLE)) * vi)
    return np.concatenate(out, -1).astype(np.float32)


class TLIn(nn.Module):
    """Обёртка над action_in_proj: вложение действия плюс проекция признаков времени."""

    def __init__(self, lin, hidden, din=TL_DIM):
        super().__init__()
        self.lin = lin
        self.tl = nn.Sequential(nn.Linear(din, 512), nn.SiLU(), nn.Linear(512, hidden))
        nn.init.zeros_(self.tl[-1].weight)   # в начале обучения добавка равна нулю
        nn.init.zeros_(self.tl[-1].bias)
        self.feats = None

    def forward(self, x):
        y = self.lin(x)
        if self.feats is not None:
            if self.feats.ndim == 4:      # варианты линии времени (B, C, H, D) с весами (B, C): смесь, как в prototype/tl.py
                e = self.tl(self.feats.to(y.dtype))
                y = y + (self.wts.to(y.dtype)[:, :, None, None] * e).sum(1)
            else:
                y = y + self.tl(self.feats.to(y.dtype))
        return y


# --- Вариант tl2: линия времени списком записей ---
R_MAX = 8
REC_TYPES = ("event", "intent", "command", "grasp", "touch")
N_TYPE = len(REC_TYPES)
REC_DIM = N_TYPE + 2 + PHI_DIM          # тип записи, вид намерения (ACC, BEG), φ(Δt)
_REC_PRIO = dict(intent=0, grasp=1, touch=1, lifted=1, event=2, command=3)
# вариант tl3 (этап 2): ещё один тип записи и третий вид намерения (END — «закончить к моменту»)
REC_TYPES3 = REC_TYPES + ("lifted",)
N_ASP3 = 3
REC_DIM3 = len(REC_TYPES3) + N_ASP3 + PHI_DIM
# вариант tl3p: четвёртый вид записи-намерения — «держать»: у действия есть удержание, а конец ещё не назначен
# (до своего события либо удержание без срока). Момента у такой записи нет (t=None): признаки времени нулевые.
N_ASP3P, PEND = 4, 3


def tl2_features(k0, recs, sat, din_c=960, types=REC_TYPES, n_asp=2):
    """Признаки линии времени для чанков, начатых на шагах k0 (B,).
    recs — на каждый пример список записей dict(type, t — шаг, asp — вид (для намерения), c — содержание (din_c,)).
    Записей больше R_MAX — остаются намерения, затем свои схват и касание, события, команды (поздние раньше).
    types, n_asp — набор типов записей и число видов намерения (вариант tl3 — REC_TYPES3 и 3).
    -> признаки (B, R_MAX, H, REC_DIM), содержание (B, R_MAX, din_c), есть ли запись (B, R_MAX)."""
    B = len(k0)
    n_type = len(types)
    feats = np.zeros((B, R_MAX, H, n_type + n_asp + PHI_DIM), dtype=np.float32)
    cont = np.zeros((B, R_MAX, din_c), dtype=np.float32)
    mask = np.zeros((B, R_MAX), dtype=bool)
    i = np.arange(H, dtype=np.float64)
    for b, rs in enumerate(recs):
        if len(rs) > R_MAX:
            rs = sorted(rs, key=lambda r: (_REC_PRIO[r["type"]], -(r["t"] if r["t"] is not None else 10**9)))[:R_MAX]
        t = (float(k0[b]) + i) * DT
        for j, r in enumerate(rs):
            mask[b, j] = True
            feats[b, j, :, types.index(r["type"])] = 1.0
            if r["type"] == "intent":
                feats[b, j, :, n_type + int(r["asp"])] = 1.0
                cont[b, j] = r["c"]
            if r["t"] is not None:
                feats[b, j, :, n_type + n_asp:] = phi(r["t"] * DT - t, sat)
    return feats, cont, mask


class TL2In(nn.Module):
    """Обёртка над action_in_proj для варианта tl2: каждое действие чанка читает список записей линии времени.
    Запись -> вектор (тип, вид, φ(Δt) до этого действия, содержание); слой внимания между записями; чтение
    вниманием, запрос — вложение действия. В начале обучения добавка равна нулю."""

    def __init__(self, lin, hidden, din_c=960, d=256, heads=4, types=REC_TYPES, n_asp=2):
        super().__init__()
        self.lin = lin
        self.types, self.n_asp = tuple(types), n_asp
        self.key = nn.Sequential(nn.Linear(len(types) + n_asp + PHI_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.cnorm = nn.LayerNorm(din_c)
        self.content = nn.Linear(din_c, d)
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)       # «записи нет»: на неё можно смотреть всегда
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.q = nn.Linear(hidden, d)
        self.q0 = nn.Parameter(torch.randn(d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.rec = None                 # (признаки, содержание, маска) — выставляет set_timeline
        self.last_w = None              # веса чтения последнего вызова (B, H, R_MAX + 1) — для разбора

    def forward(self, x):
        y = self.lin(x)
        if self.rec is None:
            return y
        feats, cont, mask = self.rec
        B, R, Hh, _ = feats.shape
        is_int = feats[:, :, 0, REC_TYPES.index("intent")].to(y.dtype)[:, :, None]
        c = self.content(self.cnorm(cont.float()).to(y.dtype)) * is_int
        e = self.key(feats.to(y.dtype)) + c[:, :, None, :]                       # (B, R, H, d)
        e = e.permute(0, 2, 1, 3).reshape(B * Hh, R, -1)
        e = torch.cat([self.null.to(e.dtype).expand(B * Hh, 1, -1), e], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), ~mask], 1)
        pad = pad[:, None, :].expand(B, Hh, R + 1).reshape(B * Hh, R + 1)
        e = self.enc(e, src_key_padding_mask=pad)
        q = (self.q(y) + self.q0.to(y.dtype)).reshape(B * Hh, 1, -1)
        o, w = self.attn(q, e, e, key_padding_mask=pad)
        self.last_w = w.detach().reshape(B, Hh, R + 1)
        return y + self.out(o.reshape(B, Hh, -1))


def set_timeline(policy, k0, recs, sat, device):
    """Вариант tl2: выставить линию времени для следующего вызова генератора действий."""
    m = policy.model.action_in_proj
    feats, cont, mask = tl2_features(k0, recs, sat, m.content.in_features, m.types, m.n_asp)
    m.rec = (torch.as_tensor(feats, device=device), torch.as_tensor(cont, device=device), torch.as_tensor(mask, device=device))


class PhraseStates:
    """Состояния языковой части SmolVLA для куска фразы, закодированного отдельно от остального текста:
    содержание намерения (среднее по токенам) и запрос наблюдателя (состояния токенов). Кэш по строке."""

    def __init__(self, policy):
        self.tok = policy.model.vlm_with_expert.processor.tokenizer
        self.lm = policy.model.vlm_with_expert.get_vlm_model().text_model
        self.cache = {}

    @torch.no_grad()
    def seq(self, text, device="cuda"):
        """Состояния токенов фразы: (L, din), bfloat16."""
        if text not in self.cache:
            ids = torch.tensor([self.tok(text)["input_ids"]], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.cache[text] = self.lm(input_ids=ids).last_hidden_state[0].to(torch.bfloat16)
        return self.cache[text]

    def mean(self, text, device="cuda"):
        """Содержание: среднее состояний по токенам фразы, numpy (din,)."""
        return self.seq(text, device).float().mean(0).cpu().numpy()

    def batch(self, texts, device="cuda"):
        """Состояния нескольких фраз с дополнением: (B, L, din), маска (B, L)."""
        items = [self.seq(t, device) for t in texts]
        L = max(len(x) for x in items)
        hs = torch.zeros(len(items), L, items[0].shape[-1], device=device, dtype=torch.bfloat16)
        mask = torch.zeros(len(items), L, dtype=torch.bool, device=device)
        for i, h in enumerate(items):
            hs[i, : len(h)] = h
            mask[i, : len(h)] = True
        return hs, mask


class Planner(nn.Module):
    """Планировщик намерений (METHOD.md, разд. 4.3; устройство — как Net.plan в prototype/tl.py).
    Вход — замороженные состояния языковой части SmolVLA для токенов инструкции.
    Выход: указатель якоря (0 — «сейчас», момент инструкции; 1 — событие, названное в инструкции)
    и указатель числа (одно из чисел, записанных цифрами). Значение числа читает код."""

    def __init__(self, din=960, d=256, L=64, n_role=0):
        super().__init__()
        self.d = d
        self.n_role = n_role
        self.inp = nn.Linear(din, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.slot = nn.Parameter(torch.randn(1, 1, d) * 0.5)
        self.xattn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.anc = nn.Linear(d, 2)
        self.num_q = nn.Linear(d, d)
        if n_role:
            self.role = nn.Linear(d, n_role)   # голова роли: что должно произойти в момент намерения

    def forward(self, hs, mask, npos, nmask):
        """hs (B, L, din), mask (B, L) — настоящие токены; npos (B, S) — первый токен каждого числа;
        nmask (B, S). Возвращает логиты якоря (B, 2) и числа (B, S)."""
        pad = ~mask
        h = self.enc(self.inp(hs.float()) + self.pos[: hs.shape[1]], src_key_padding_mask=pad)
        z, _ = self.xattn(self.slot.expand(len(h), -1, -1), h, h, key_padding_mask=pad)
        z = z[:, 0]
        hn = h.gather(1, npos[:, :, None].expand(-1, -1, self.d))
        num = torch.einsum("bd,bsd->bs", self.num_q(z), hn) / self.d ** 0.5
        num = num.masked_fill(~nmask, -1e4)
        if self.n_role:
            return self.anc(z), num, self.role(z)
        return self.anc(z), num


class Watcher(nn.Module):
    """Наблюдатель (METHOD.md, разд. 4.3): запрос из инструкции + небольшая сеть, которая на каждом кадре
    решает, наступило ли названное событие (здесь — горит ли названная лампа). Вход — замороженные
    состояния языковой части и замороженные зрительные токены SmolVLA обеих камер."""

    def __init__(self, din=960, d=256, L=64, n_img=64):
        super().__init__()
        self.t_in = nn.Linear(din, d)
        self.t_pos = nn.Parameter(torch.randn(L, d) * 0.02)
        tl = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.0, batch_first=True, norm_first=True)
        self.t_enc = nn.TransformerEncoder(tl, 1, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.5)
        self.pool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.v_in = nn.Linear(din, d)
        self.v_pos = nn.Parameter(torch.randn(2, n_img, d) * 0.02)   # камера и место токена
        layer = nn.TransformerEncoderLayer(d, 4, 512, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def query(self, hs, mask):
        """Запрос события из инструкции: (B, d). Считается один раз на эпизод."""
        h = self.t_enc(self.t_in(hs.float()) + self.t_pos[: hs.shape[1]], src_key_padding_mask=~mask)
        z, _ = self.pool(self.q.expand(len(h), -1, -1), h, h, key_padding_mask=~mask)
        return z[:, 0]

    def forward(self, qv, vis):
        """qv (B, d); vis (B, 2, n_img, din) — токены верхней камеры и камеры руки. -> логит (B,)."""
        v = self.v_in(vis.float()) + self.v_pos[None]
        x = torch.cat([qv[:, None], v.flatten(1, 2)], 1)
        return self.out(self.enc(x)[:, 0]).squeeze(-1)


class TextStates:
    """Замороженные состояния языковой части SmolVLA (первые num_vlm_layers слоёв SmolVLM) для текста
    инструкции и положения чисел в нём. Кэш по строке: инструкция в эпизоде не меняется."""

    def __init__(self, policy, max_len=64):
        self.tok = policy.model.vlm_with_expert.processor.tokenizer
        self.lm = policy.model.vlm_with_expert.get_vlm_model().text_model
        self.max_len = max_len
        self.cache = {}

    @torch.no_grad()
    def one(self, text, device):
        if text not in self.cache:
            enc = self.tok(text + "\n", return_offsets_mapping=True, truncation=True, max_length=self.max_len)
            ids = torch.tensor([enc["input_ids"]], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = self.lm(input_ids=ids).last_hidden_state[0]
            offs = enc["offset_mapping"]
            npos, nval = [], []
            for a, b, v in number_spans(text)[:S_NUM]:
                npos.append(next(i for i, (x, y) in enumerate(offs) if y > a))
                nval.append(v)
            self.cache[text] = (hs.to(torch.bfloat16), npos, nval)
        return self.cache[text]

    def __call__(self, texts, device):
        items = [self.one(t, device) for t in texts]
        B, L = len(items), max(len(x[0]) for x in items)
        hs = torch.zeros(B, L, items[0][0].shape[-1], device=device, dtype=torch.bfloat16)
        mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        npos = torch.zeros(B, S_NUM, dtype=torch.long, device=device)
        nmask = torch.zeros(B, S_NUM, dtype=torch.bool, device=device)
        nval = np.zeros((B, S_NUM))
        for i, (h, p, v) in enumerate(items):
            hs[i, : len(h)] = h
            mask[i, : len(h)] = True
            npos[i, : len(p)] = torch.tensor(p, device=device)
            nmask[i, : len(p)] = True
            nval[i, : len(v)] = v
        return hs, mask, npos, nmask, nval


@torch.no_grad()
def vision_tokens(policy, base, hand, device):
    """Замороженные зрительные токены SmolVLA для кадров обеих камер: (B, 2, 64, 960)."""
    batch = {IMG_KEYS[0]: torch.as_tensor(base, device=device).permute(0, 3, 1, 2),
             IMG_KEYS[1]: torch.as_tensor(hand, device=device).permute(0, 3, 1, 2)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        imgs, _ = policy.prepare_images(batch)
        return torch.stack([policy.model.vlm_with_expert.embed_image(x) for x in imgs], 1)


def build_policy(variant, device="cuda"):
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = PreTrainedConfig.from_pretrained(BASE)
    cfg.input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 128, 128)) for k in IMG_KEYS}
    cfg.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(state_dim(variant),))
    cfg.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(8,))}
    cfg.chunk_size = H
    cfg.n_action_steps = H
    cfg.empty_cameras = 0
    cfg.device = device
    policy = SmolVLAPolicy.from_pretrained(BASE, config=cfg)
    # LeRobot создаёт генератор действий в bfloat16 (тип наследуется от языковой модели).
    # При обучении в такой точности шаги оптимизатора порядка 1e-4 теряются при округлении,
    # поэтому обучаемые веса держим в float32; замороженная языковая модель остаётся в bfloat16.
    policy.model.vlm_with_expert.lm_expert.float()
    for n, p in policy.named_parameters():
        assert not p.requires_grad or p.dtype == torch.float32, (n, p.dtype)
    if variant in ("ours", "chunk", "plan", "role"):
        m = policy.model
        m.action_in_proj = TLIn(m.action_in_proj, m.vlm_with_expert.expert_hidden_size,
                                TL_DIM + (N_ROLE if variant == "role" else 0))
    if variant in ("tl2", "tl3", "tl3p"):
        m = policy.model
        kw = dict(types=REC_TYPES3, n_asp=N_ASP3P if variant == "tl3p" else N_ASP3) if variant != "tl2" else {}
        m.action_in_proj = TL2In(m.action_in_proj, m.vlm_with_expert.expert_hidden_size,
                                 din_c=m.vlm_with_expert.config.text_config.hidden_size, **kw)
    if variant in PLAN_VARIANTS:
        policy.planner = Planner(din=policy.model.vlm_with_expert.config.text_config.hidden_size,
                                 n_role=N_ROLE if variant == "role" else 0)
    return policy.to(device)


def trainable_state(policy):
    names = {n for n, p in policy.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in policy.state_dict().items() if k in names}


# --- Шаг 1в: время как надстройка над замороженным умением ---
TRAIN_MODES = ("all", "tl", "tl+lora")
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Малый адаптер к замороженному линейному слою: y = W x + B A x. B в начале равна нулю, поэтому до обучения
    слой работает как исходный."""

    def __init__(self, lin, r=16):
        super().__init__()
        self.lin = lin
        self.a = nn.Linear(lin.in_features, r, bias=False)
        self.b = nn.Linear(r, lin.out_features, bias=False)
        nn.init.zeros_(self.b.weight)

    @property
    def weight(self):                   # код LeRobot берёт тип данных слоя из .weight
        return self.lin.weight

    def forward(self, x):
        return self.lin(x) + self.b(self.a(x))


def add_lora(policy, r):
    """Адаптеры ранга r ко всем линейным слоям генератора действий (внимание и MLP). -> число слоёв с адаптером."""
    n = 0
    for layer in policy.model.vlm_with_expert.lm_expert.layers:
        for part in (layer.self_attn, layer.mlp):
            for name in LORA_TARGETS:
                lin = getattr(part, name, None)
                if isinstance(lin, nn.Linear):
                    setattr(part, name, LoRALinear(lin, r).to(lin.weight.device))
                    n += 1
    return n


def has_lora(policy):
    return any(isinstance(m, LoRALinear) for m in policy.modules())


def set_trainable(policy, mode):
    """Что обучается: all — как построено (генератор действий целиком); tl — только чтение линии времени; tl+lora —
    чтение линии времени и адаптеры."""
    assert mode in TRAIN_MODES, mode
    if mode == "all":
        return
    for p in policy.parameters():
        p.requires_grad_(False)
    for n, p in policy.model.action_in_proj.named_parameters():
        if not n.startswith("lin."):
            p.requires_grad_(True)
    if mode == "tl+lora":
        assert has_lora(policy)
        for m in policy.modules():
            if isinstance(m, LoRALinear):
                m.a.weight.requires_grad_(True)
                m.b.weight.requires_grad_(True)


def frozen_checksum(policy):
    """Контрольная сумма необучаемых весов (сумма модулей и сумма квадратов, float64): до и после обучения одна и та же."""
    a = q = 0.0
    for p in policy.parameters():
        if not p.requires_grad:
            x = p.detach().double()
            a += float(x.abs().sum())
            q += float((x * x).sum())
    return f"{a:.6f}/{q:.6f}"


def load_ckpt(path, device="cuda"):
    """Модель из файла весов. В файле только обучавшиеся веса; если обучение шло поверх другого файла (ключ base),
    сначала загружается он. -> policy, словарь последнего файла (в нём args и stats)."""
    chain = [torch.load(path, map_location="cpu", weights_only=False)]
    while chain[0].get("base"):
        chain.insert(0, torch.load(chain[0]["base"], map_location="cpu", weights_only=False))
    policy = build_policy(chain[-1]["args"]["variant"], device)
    for ck in chain:
        if ck["args"].get("train", "all") == "tl+lora" and not has_lora(policy):
            add_lora(policy, ck["args"]["lora"])
        res = policy.load_state_dict(ck["state"], strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
    return policy, chain[-1]


class Tokenizer:
    """Как в процессоре SmolVLA: перевод строки в конце, дополнение до самой длинной, не длиннее 48."""

    def __init__(self, policy):
        self.tok = policy.model.vlm_with_expert.processor.tokenizer
        self.max_len = policy.config.tokenizer_max_length
        self.cache = {}

    def __call__(self, texts, device):
        key = tuple(texts)
        if key not in self.cache:
            if len(self.cache) > 4096:
                self.cache.clear()
            enc = self.tok([t if t.endswith("\n") else t + "\n" for t in texts], max_length=self.max_len,
                           truncation=True, padding="longest", padding_side="right", return_tensors="pt")
            self.cache[key] = (enc["input_ids"], enc["attention_mask"].bool())
        ids, mask = self.cache[key]
        return ids.to(device), mask.to(device)


class Stats:
    """Нормировка состояния и действий по среднему и разбросу обучающих данных."""

    def __init__(self, state_mean, state_std, action_mean, action_std):
        self.sm, self.ss, self.am, self.as_ = [np.asarray(x, dtype=np.float32) for x in
                                               (state_mean, state_std, action_mean, action_std)]

    def to_dict(self):
        return dict(state_mean=self.sm.tolist(), state_std=self.ss.tolist(),
                    action_mean=self.am.tolist(), action_std=self.as_.tolist())

    def norm_state(self, s):
        return (s - self.sm) / self.ss

    def norm_action(self, a):
        return (a - self.am) / self.as_

    def unnorm_action(self, a):
        return a * self.as_ + self.am


def make_batch(policy, tok, stats, variant, sat, base, hand, qpos, k0, sig, target, texts, device, actions=None):
    """Собирает пакет для SmolVLA и выставляет признаки времени.

    base, hand: uint8 (B, 128, 128, 3); qpos: (B, 9); k0, sig, target: (B,) в шагах;
    actions: (B, H, 8) в исходных единицах или None при выводе.
    """
    st = np.concatenate([np.asarray(qpos, dtype=np.float32), extra_state(k0, sig, target, variant)], -1)
    ids, mask = tok(texts, device)
    batch = {
        IMG_KEYS[0]: torch.as_tensor(base, device=device).permute(0, 3, 1, 2),
        IMG_KEYS[1]: torch.as_tensor(hand, device=device).permute(0, 3, 1, 2),
        "observation.state": torch.as_tensor(stats.norm_state(st), device=device),
        "observation.language.tokens": ids,
        "observation.language.attention_mask": mask,
    }
    if actions is not None:
        batch["action"] = torch.as_tensor(stats.norm_action(np.asarray(actions, dtype=np.float32)), device=device)
    if variant in ("ours", "chunk"):
        policy.model.action_in_proj.feats = torch.as_tensor(tl_features(k0, sig, target, variant, sat), device=device)
    return batch


def plan_timeline(policy, texts_states, ev, k0, sat, device, force=None, shift=None, erase=None):
    """Линия времени вариантов plan и role. Кандидаты намерения: якорь (сейчас | событие) × число из инструкции
    [× роль, вариант role]; момент кандидата t = t_якоря + число, его считает код. Генератор получает смесь
    кандидатов с весами p(якорь) · p(число) [· p(роль)] (как в prototype/tl.py); якорь «событие» доступен,
    только когда событие записано. force (B, 2 или 3): жёсткий выбор (якорь, число[, роль]) — при проверке.
    Вмешательства при проверке (по умолчанию выключены, обучение их не использует): shift (B,) — на сколько
    шагов сдвинуть момент намерения на линии времени; erase (B,) bool — намерения на линии времени нет
    (запись о событии остаётся). Текст инструкции и картинки при этом не меняются.
    Возвращает логиты указателей: (якорь, число) или (якорь, число, роль)."""
    hs, mask, npos, nmask, nval = texts_states
    out = policy.planner(hs, mask, npos, nmask)
    al, nl = out[0], out[1]
    rl = out[2] if len(out) > 2 else None
    B = len(k0)
    ev = np.asarray(ev, dtype=np.float64)
    if force is None:
        pa, pn = al.float().softmax(-1), nl.float().softmax(-1)
        pr = rl.float().softmax(-1) if rl is not None else None
    else:
        f = torch.as_tensor(np.asarray(force), device=device)
        pa = nn.functional.one_hot(f[:, 0], 2).float()
        pn = nn.functional.one_hot(f[:, 1], S_NUM).float()
        pr = nn.functional.one_hot(f[:, 2], N_ROLE).float() if rl is not None else None
    avail = torch.as_tensor(np.stack([np.ones(B), ev >= 0], 1), device=device, dtype=torch.float32)
    roles = range(N_ROLE) if rl is not None else [None]
    feats, w = [], []
    for a in range(2):
        for n in range(S_NUM):
            t_anchor = np.zeros(B) if a == 0 else ev
            target = t_anchor + nval[:, n] / DT
            ok = (np.ones(B, bool) if a == 0 else ev >= 0) & nmask[:, n].cpu().numpy()
            if shift is not None:
                target = target + np.asarray(shift, dtype=np.float64)
            if erase is not None:
                ok = ok & ~np.asarray(erase, dtype=bool)
            for r in roles:
                feats.append(tl_features2(k0, ev if a == 1 else np.full(B, -1.0), target, ok, sat,
                                          None if r is None else np.full(B, r)))
                wr = pa[:, a] * avail[:, a] * pn[:, n] * nmask[:, n].float()
                w.append(wr if r is None else wr * pr[:, r])
    m = policy.model.action_in_proj
    m.feats = torch.as_tensor(np.stack(feats, 1), device=device)
    m.wts = torch.stack(w, 1)
    return (al, nl) if rl is None else (al, nl, rl)
