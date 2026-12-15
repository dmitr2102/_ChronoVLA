"""SmolVLA с входом линии времени. Окружение chronovla-train.

Варианты:
  none  — SmolVLA без изменений: картинки, инструкция, суставы;
  ours  — каждое действие чанка получает разности времени до записей линии времени;
  chunk — те же разности, но одни на весь чанк (взяты для первого действия);
  raw   — в вектор состояния добавлены числа: сигнал был, секунд с сигнала, задержка N;
  ext   — в вектор состояния добавлен флаг внешнего таймера.
Код LeRobot не правится: слой action_in_proj оборачивается модулем, который прибавляет
признаки времени к вложению каждого действия.
"""
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DT, PHI_DIM, phi  # noqa: E402

BASE = "lerobot/smolvla_base"
H = 50                      # длина чанка SmolVLA: 2,5 с при 20 Гц
K_REC = 2                   # записи линии времени: событие «лампа», намерение «поставить куб»
TL_DIM = K_REC * (1 + PHI_DIM)
# Внешний таймер срабатывает за столько шагов до цели. 9 — длина опускания в основной задаче;
# для задачи с переменной высотой задаётся переменной окружения (лучшее фиксированное значение — 15).
EXT_LEAD = int(os.environ.get("CHRONO_EXT_LEAD", 9))
VARIANTS = ("none", "ours", "chunk", "raw", "ext")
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


class TLIn(nn.Module):
    """Обёртка над action_in_proj: вложение действия плюс проекция признаков времени."""

    def __init__(self, lin, hidden):
        super().__init__()
        self.lin = lin
        self.tl = nn.Sequential(nn.Linear(TL_DIM, 512), nn.SiLU(), nn.Linear(512, hidden))
        nn.init.zeros_(self.tl[-1].weight)   # в начале обучения добавка равна нулю
        nn.init.zeros_(self.tl[-1].bias)
        self.feats = None

    def forward(self, x):
        y = self.lin(x)
        if self.feats is not None:
            y = y + self.tl(self.feats.to(y.dtype))
        return y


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
    if variant in ("ours", "chunk"):
        m = policy.model
        m.action_in_proj = TLIn(m.action_in_proj, m.vlm_with_expert.expert_hidden_size)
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
