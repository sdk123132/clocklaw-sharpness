"""Parity task (new family, outside modular arithmetic).

Inputs: two tokens a, b in [0, 2^8-1]  -> 16 bits total.
Label:  XOR of 6 chosen bits (3 from a, 3 from b) -> balanced 50/50.

Why: parity is maximally non-linear; Fourier features of the token index and
random features should both be useless. The probe criterion (RESULTS_11/15/16)
should therefore predict NO acceleration for every injected basis -- a NULL
prediction, which is a harder test than predicting a win.

Usage: python scripts/parity.py --shard i --nshards 6
Conds: none, random32, log32, fourier8  (log is meaningless here; included as a control)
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
OUT = os.path.join(ROOT, "results", "parity")
NBITS = 8                      # per token
BITS_A = (0, 2, 5)
BITS_B = (1, 3, 6)
CONDS = ["none", "random32", "log32", "fourier8"]
SEEDS = [0, 1]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 60000
SPEC_EVERY = 200
MARGIN = 1500
TRAIN_FRAC = 0.5


def make_parity(dev):
    n = 1 << NBITS
    a = torch.arange(n, device=dev)
    b = torch.arange(n, device=dev)
    A, B = torch.meshgrid(a, b, indexing="ij")
    def par(x, bits):
        out = torch.zeros_like(x)
        for k in bits:
            out = out ^ ((x >> k) & 1)
        return out
    Y = (par(A, BITS_A) ^ par(B, BITS_B)).reshape(-1)
    X = torch.stack([A.reshape(-1), B.reshape(-1)], dim=1)
    return X, Y


def split(X, Y, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g).to(X.device)
    n_tr = int(round(X.shape[0] * TRAIN_FRAC))
    return X[perm[:n_tr]], Y[perm[:n_tr]], X[perm[n_tr:]], Y[perm[n_tr:]]


class SeedEmbed(nn.Module):
    """emb + s * B[x]; B is indexed by the raw integer value (0..2^8-1)."""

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
    # log32: no meaningful group structure on bit patterns; use bit-parity harmonics
    # (this is the "wrong but structured" control)
    bits = torch.stack([((torch.arange(n) >> k) & 1).float() for k in range(NBITS)], 1)
    cols = [EPS * (2 * bits[:, k] - 1) for k in range(NBITS)]
    return torch.stack(cols, 1)


def run(kind, seed, n):
    torch.manual_seed(seed)
    X, Y = make_parity(DEV)
    xtr, ytr, xte, yte = split(X, Y, seed)
    m = GrokTransformer(2, d_model=128).to(DEV).train()   # 2 output classes
    # GrokTransformer 用 p 同时作词表大小与类数；这里词表是 2**NBITS，必须替换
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
    for step in range(1, MAX_STEPS + 1):
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
            m.train()
            best = max(best, acc)
            if acc >= 0.99 and grok is None:
                grok = step
                lam_onset, _ = top_eigenvalue(m, xtr, ytr)
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(task="parity", cond=kind, seed=seed, grok99=grok,
                best_acc=best, lam_onset=lam_onset,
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
    print(f"[parity] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for cond, seed in tasks:
        name = f"parity_{cond}_s{seed}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(cond, seed, n)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: grok99={r['grok99']} best={r['best_acc']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
