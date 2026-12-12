"""Hard parity: the same task with room to accelerate (fixes the floor effect).

First parity run (RESULTS_20): control grokked at the first evaluation point
(200 steps), so "no acceleration" was uninformative. Here:
  NBITS = 10 per token (vocab 1024), 3 relevant bits per token, train fraction 20%
so onset should be far from the floor.

Conds: none, random32, fourier8, bitbasis (the "structured but wrong" control)
Seeds 0,1 -> 8 runs.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "parity2")
NBITS = 10
BITS_A = (0, 3, 7)
BITS_B = (1, 5, 8)
TRAIN_FRAC = 0.2
CONDS = ["none", "random32", "fourier8", "bitbasis"]
SEEDS = [0, 1]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 80000
SPEC_EVERY = 200
MARGIN = 2000
BATCH = 8192


def make_parity(dev):
    n = 1 << NBITS
    a = torch.arange(n, device=dev)
    A, B = torch.meshgrid(a, a, indexing="ij")

    def par(x, bits):
        out = torch.zeros_like(x)
        for k in bits:
            out = out ^ ((x >> k) & 1)
        return out

    Y = (par(A, BITS_A) ^ par(B, BITS_B)).reshape(-1)
    X = torch.stack([A.reshape(-1), B.reshape(-1)], 1)
    return X, Y


def split(X, Y, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g).to(X.device)
    n_tr = int(round(X.shape[0] * TRAIN_FRAC))
    return X[perm[:n_tr]], Y[perm[:n_tr]], X[perm[n_tr:]], Y[perm[n_tr:]]


class SeedEmbed(nn.Module):
    def __init__(self, n, d, B):
        super().__init__()
        self.emb = nn.Embedding(n, d)
        self.register_buffer("B", B)
        self.s = nn.Parameter(torch.ones(B.shape[1]))

    def forward(self, x):
        e = self.emb(x).clone()
        m = self.B.shape[1]
        e[..., :m] = e[..., :m] + self.s * self.B[x]
        return e


def base(kind, n, seed):
    x = torch.arange(n, dtype=torch.float32)
    if kind == "random32":
        g = torch.Generator().manual_seed(777 + seed)
        cols = []
        for _ in range(16):
            f = float(torch.randint(1, n // 2, (1,), generator=g))
            ph = float(torch.rand(1, generator=g) * 2 * math.pi)
            ang = 2 * math.pi * f * x / n + ph
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, 1)
    if kind == "fourier8":
        cols = []
        for k in range(1, 5):
            ang = 2 * math.pi * k * x / n
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, 1)
    # bitbasis: raw bits (the parity-relevant coordinates!) as features
    bits = torch.stack([((torch.arange(n) >> k) & 1).float() for k in range(NBITS)], 1)
    return torch.stack([EPS * (2 * bits[:, k] - 1) for k in range(NBITS)], 1)


def run(kind, seed, n):
    torch.manual_seed(seed)
    X, Y = make_parity(DEV)
    xtr, ytr, xte, yte = split(X, Y, seed)
    m = GrokTransformer(2, d_model=128).to(DEV).train()
    m.emb = nn.Embedding(n, m.emb.weight.shape[1]).to(DEV)
    if kind != "none":
        m.emb = SeedEmbed(n, m.emb.weight.shape[1], base(kind, n, seed).to(DEV)).to(DEV)
        decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
        nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    grok, lam_onset, best = None, None, 0.0
    n_tr = xtr.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(seed + 999)
    # 子采样：全量评估/全量 Hessian 在 21 万样本上会打爆 16GB
    xev, yev = xte[:20000], yte[:20000]
    xh, yh = xtr[:8192], ytr[:8192]
    for step in range(1, MAX_STEPS + 1):
        idx = torch.randint(0, n_tr, (min(BATCH, n_tr),), generator=gen, device=DEV)
        xb, yb = xtr[idx], ytr[idx]
        loss = torch.nn.functional.cross_entropy(m(xb.long()), yb.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xev.long()).argmax(-1) == yev.long()).float().mean())
            m.train()
            best = max(best, acc)
            if acc >= 0.99 and grok is None:
                grok = step
                lam_onset, _ = top_eigenvalue(m, xh, yh)
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(task="parity2", cond=kind, seed=seed, grok99=grok, best_acc=best,
                lam_onset=lam_onset, steps_run=step,
                s_mean=float(m.emb.s.detach().abs().mean()) if hasattr(m.emb, "s") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    n = 1 << NBITS
    tasks = [(c, s) for c in CONDS for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[parity2] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for cond, seed in tasks:
        name = f"parity2_{cond}_s{seed}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(cond, seed, n)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: grok99={r['grok99']} best={r['best_acc']:.3f} "
              f"steps={r['steps_run']} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
