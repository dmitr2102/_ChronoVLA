"""SmolVLA с входом линии времени. Окружение chronovla-train.

Варианты:
  none  — SmolVLA без изменений: картинки, инструкция, суставы;
  ours  — каждое действие чанка получает разности времени до записей линии времени;
  chunk — те же разности, но одни на весь чанк (взяты для первого действия);
  raw   — в вектор состояния добавлены числа: сигнал был, секунд с сигнала, задержка N;
  ext   — в вектор состояния добавлен флаг внешнего таймера;
  plan  — как ours, но намерение строит сама модель: планировщик намерений (головы-указатели поверх
          замороженных состояний языковой части SmolVLA) выбирает якорь («сейчас» или событие,
          названное в инструкции) и число из инструкции; момент считает код. Событие на линию
          времени пишет наблюдатель (класс Watcher, обучается отдельно, train_watch.py).
Код LeRobot не правится: слой action_in_proj оборачивается модулем, который прибавляет
признаки времени к вложению каждого действия.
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
VARIANTS = ("none", "ours", "chunk", "raw", "ext", "plan", "role")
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
    if variant in PLAN_VARIANTS:
        policy.planner = Planner(din=policy.model.vlm_with_expert.config.text_config.hidden_size,
                                 n_role=N_ROLE if variant == "role" else 0)
    return policy.to(device)


def trainable_state(policy):
    names = {n for n, p in policy.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in policy.state_dict().items() if k in names}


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
