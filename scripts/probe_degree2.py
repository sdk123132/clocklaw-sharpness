"""Degree-ladder probe, corrected feature family.

v1 (RESULTS_21) lacked WITHIN-token products, so a 2-bit XOR inside one token was
unreadable (0.49). Here the feature map is

    phi(a,b) = [ B[a], B[b], triu(B[a] (x) B[a]), triu(B[b] (x) B[b]), B[a] (x) B[b] ]

so all degree<=2 monomials in the bit features are available.

Prediction (to be checked BEFORE training):
    k=1,2  -> probe ~1.0   (degree <=2)
    k>=3   -> probe ~0.5   (degree >=3)
"""
import json
import math
import os
import sys

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

OUT = os.path.join(ROOT, "results", "predict_degree2.json")
NBITS = 12
EPS = 8.0
KS = [1, 2, 3, 4, 6, 8]
# bits chosen from a and from b for each k
BITS = {
    1: ((0,), ()),
    2: ((0,), (1,)),
    3: ((0, 3), (1,)),
    4: ((0, 3), (1, 4)),
    6: ((0, 3, 5), (1, 4, 7)),
    8: ((0, 2, 3, 5), (1, 4, 7, 8)),
}


def make_data(k):
    n = 1 << NBITS
    a = torch.arange(n)
    A, B = torch.meshgrid(a, a, indexing="ij")
    ba, bb = BITS[k]

    def par(x, bits):
        out = torch.zeros_like(x)
        for j in bits:
            out = out ^ ((x >> j) & 1)
        return out

    Y = (par(A, ba) ^ par(B, bb)).reshape(-1)
    X = torch.stack([A.reshape(-1), B.reshape(-1)], 1)
    return X, Y


def bit_feats(n):
    bits = torch.stack([((torch.arange(n) >> j) & 1).float() for j in range(NBITS)], 1)
    return torch.stack([EPS * (2 * bits[:, j] - 1) for j in range(NBITS)], 1)


def phi(Bm, x, triu_idx):
    fa, fb = Bm[x[:, 0]], Bm[x[:, 1]]
    aa = torch.einsum("ni,nj->nij", fa, fa)[:, triu_idx[0], triu_idx[1]]
    bb = torch.einsum("ni,nj->nij", fb, fb)[:, triu_idx[0], triu_idx[1]]
    ab = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, aa, bb, ab], 1)


def probe(k, X, Y, seed=0, n_pairs=300000):
    n = 1 << NBITS
    Bm = bit_feats(n).double()
    iu = torch.triu_indices(NBITS, NBITS, offset=0)
    g = torch.Generator().manual_seed(seed)
    # 子采样：全量 1670 万对的 324 维双精度特征会爆内存
    n_take = min(n_pairs, X.shape[0])
    sel = torch.randperm(X.shape[0], generator=g)[:n_take]
    Xs, Ys = X[sel], Y[sel]
    perm = torch.randperm(n_take, generator=g)
    k_tr = n_take // 2
    tr, te = perm[:k_tr], perm[k_tr:]
    Ftr, Fte = phi(Bm, Xs[tr], iu), phi(Bm, Xs[te], iu)
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    d = Ftr.shape[1]
    Ytr = torch.nn.functional.one_hot(Ys[tr], 2).double()
    W = torch.linalg.solve(Ftr.T @ Ftr + 1e-2 * tr.numel() * torch.eye(d, dtype=Ftr.dtype),
                           Ftr.T @ Ytr)
    return float(((Fte @ W).argmax(1) == Ys[te]).float().mean())


out = {}
print(f"{'k':>2s} {'probe':>6s}   degree  prediction")
for k in KS:
    X, Y = make_data(k)
    a = probe(k, X, Y)
    out[k] = a
    deg = k
    pred = "accelerate" if deg <= 2 else "no effect"
    print(f"{k:2d} {a:6.3f}   {deg:<6d} {pred}")
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
print("wrote", OUT)
