"""Probe prediction for the parity task: expect ~chance for every basis."""
import json
import math
import os
import sys

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

OUT = os.path.join(ROOT, "results", "predict_parity.json")
EPS = 8.0
NBITS = 8
BITS_A = (0, 2, 5)
BITS_B = (1, 3, 6)


def make_parity():
    n = 1 << NBITS
    a = torch.arange(n)
    A, B = torch.meshgrid(a, a, indexing="ij")

    def par(x, bits):
        out = torch.zeros_like(x)
        for k in bits:
            out = out ^ ((x >> k) & 1)
        return out

    Y = (par(A, BITS_A) ^ par(B, BITS_B)).reshape(-1)
    X = torch.stack([A.reshape(-1), B.reshape(-1)], 1)
    return X, Y


def base(kind, n, seed=0):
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
    bits = torch.stack([((torch.arange(n) >> k) & 1).float() for k in range(NBITS)], 1)
    return torch.stack([EPS * (2 * bits[:, k] - 1) for k in range(NBITS)], 1)


def feats(B, x):
    fa, fb = B[x[:, 0]], B[x[:, 1]]
    outer = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, outer], 1)


def probe(B, X, Y, seed=0, lam=1e-2):
    g = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    perm = torch.randperm(n, generator=g)
    k = int(n * 0.5)
    tr, te = perm[:k], perm[k:]
    Ftr, Fte = feats(B, X[tr]).double(), feats(B, X[te]).double()
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    Ytr = torch.nn.functional.one_hot(Y[tr], 2).double()
    d = Ftr.shape[1]
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * k * torch.eye(d, dtype=Ftr.dtype), Ftr.T @ Ytr)
    return float(((Fte @ W).argmax(1) == Y[te]).float().mean())


X, Y = make_parity()
n = 1 << NBITS
out = {}
print(f"{'basis':10s} {'probe':>6s}")
for kind in ("random32", "fourier8", "log32"):
    a = probe(base(kind, n), X, Y)
    out[kind] = a
    print(f"{kind:10s} {a:6.3f}")
print("\nchance = 0.5 ; criterion predicts NO acceleration for any basis if all <=0.55")
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
print("wrote", OUT)
