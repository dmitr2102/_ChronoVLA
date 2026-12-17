"""Сколько в обучении кадров «лампа-помеха уже горит, названная лампа ещё нет».

Ничего не запускает на видеокарте: читает демонстрации и повторяет выбор кадров из Demos.sample (train.py).
Пишет results/distr_frames__<папка>.json.

  python3 distr_count.py [data/raw_dtrain]
"""
import glob
import json
import os
import sys

import numpy as np

H = 50
BS, FRAC_INF, FRAC_IDLE = 32, 0.5, 0.1      # как в train.py по умолчанию


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "data/raw_dtrain"
    files = sorted(glob.glob(os.path.join(root, "ep_*.npz")))
    informative, distr, pre = [], [], []
    n_now = 0
    for f in files:
        d = np.load(f)
        spec = json.loads(str(d["spec"]))
        a = d["action"].astype(np.float32)
        T, sig = len(a), spec["signal_step"]
        j = np.arange(T)
        ch = np.abs(a[1:] - a[:-1]).max(1) > 1e-6
        cs = np.concatenate([[0], np.cumsum(ch)])
        informative.append((cs[np.minimum(j + H - 1, T - 1)] - cs[j] > 0) & (j >= sig))
        if spec["anchor"] == "now":
            n_now += 1
            distr.append(np.zeros(T, bool))
            pre.append(np.zeros(T, bool))
        else:
            other = 1 - ("green", "yellow").index(spec["anchor"])
            distr.append(d["lamps"][:, other].astype(bool) & (j < sig))
            pre.append(j < sig)
    informative, distr, pre = (np.concatenate(x) for x in (informative, distr, pre))
    n, inf_idx = len(distr), np.where(informative)[0]
    n_inf, n_idle = int(BS * FRAC_INF), int(round(BS * FRAC_IDLE))
    n_rand = BS - n_inf - n_idle
    # имитация выбора тем же способом, что в обучении
    rng, cnt, packs = np.random.default_rng(0), 0, 2000
    for _ in range(packs):
        idx = np.concatenate([rng.choice(inf_idx, n_inf), rng.integers(0, n, n_rand)])
        cnt += int(distr[idx].sum())
    out = dict(data=root, episodes=len(files), episodes_now=n_now, frames=n, informative=len(inf_idx),
               distr_frames=int(distr.sum()), distr_share_of_frames=float(distr.mean()),
               pre_event_share_of_frames=float(pre.mean()), distr_among_informative=int((informative & distr).sum()),
               batch=BS, batch_informative=n_inf, batch_idle=n_idle, batch_random=n_rand,
               distr_share_of_batch=float(n_rand / BS * distr.mean()), distr_frames_per_batch=float(n_rand * distr.mean()),
               distr_share_of_batch_simulated=cnt / (packs * BS))
    os.makedirs("results", exist_ok=True)
    fn = f"results/distr_frames__{os.path.basename(os.path.normpath(root))}.json"
    with open(fn, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    print("записано", fn)


if __name__ == "__main__":
    main()
