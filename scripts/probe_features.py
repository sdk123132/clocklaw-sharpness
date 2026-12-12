"""Frozen-feature linear probe: predicts whether an injected basis will speed up grokking.

Idea
  If a linear readout on FROZEN injected features already solves the task, the
  network can take a shortcut -> fast onset. If not, the basis is dead weight ->
  delay (dismantling cost).

Features for token pair (a,b) with basis B (p x m):
    [ B[a] , B[b] , vec(B[a] (x) B[b]) ]        dims = m + m + m^2
  (the outer-product block lets it express multiplicative interactions:
   cos(k(log a + log b)) = cos(k la)cos(k lb) - sin(k la)sin(k lb))

Readout: ridge regression (closed form), trained on the same 50/50 split as the
network runs. Reports test accuracy, to be compared with observed onset ratios.

No training, no GPU: runs in seconds.
"""
import json
import math
import os
import sys

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from src.data import make_dataset, split_dataset   # noqa: E402

EPS = 8.0
OUT = os.path.join(ROOT, "results", "probe.json")


def primitive_root(p):
    for g in range(2, p):
        seen, x = set(), 1
        for _ in range(p - 1):
            seen.add(x)
            x = (x * g) % p
        if len(seen) == p - 1:
            return g
    raise RuntimeError


def dlog_table(p):
    g = primitive_root(p)
    tbl, x = [0] * p, 1
    for k in range(p - 1):
        tbl[x] = k
        x = (x * g) % p
    return tbl


def base(kind, p, seed=0):
    a = torch.arange(p, dtype=torch.float32)
    if kind == "random32":
        g = torch.Generator().manual_seed(777 + seed)
        freqs = torch.randint(2, max(3, p // 2), (16,), generator=g).tolist()
        phases = (torch.rand(16, generator=g) * 2 * math.pi).tolist()
        cols = []
        for k, ph in zip(freqs, phases):
            ang = 2 * math.pi * k * a / p + ph
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, 1)
    la = torch.tensor(dlog_table(p), dtype=torch.float32)
    n = 16 if kind == "log32" else 4
    cols = []
    for k in range(1, n + 1):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    if kind == "fourier8":
        cols = []
        for k in range(1, 5):
            ang = 2 * math.pi * k * a / p
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def features(B, x):
    fa = B[x[:, 0]]
    fb = B[x[:, 1]]
    outer = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, outer], 1)


def ridge_probe(B, X, Y, seed=0, lam=1e-2):
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    Ftr, Fte = features(B, xtr), features(B, xte)
    mu, sd = Ftr.mean(0, keepdim=True), Ftr.std(0, keepdim=True).clamp_min(1e-6)
    Ftr = (Ftr - mu) / sd
    Fte = (Fte - mu) / sd
    p = int(Y.max()) + 1
    Ytr = torch.nn.functional.one_hot(ytr, p).float()
    n, d = Ftr.shape
    A = Ftr.T @ Ftr + lam * n * torch.eye(d)
    W = torch.linalg.solve(A, Ftr.T @ Ytr)
    pred = (Fte @ W).argmax(1)
    return float((pred == yte).float().mean())


def main():
    cells = [(97, "add"), (97, "mul"), (113, "add"), (113, "mul"),
             (151, "add"), (151, "mul"), (199, "add")]
    kinds = ["random32", "log32", "fourier8"]
    rows = []
    print(f"{'cell':12s} " + " ".join(f"{k:>10s}" for k in kinds))
    for p, op in cells:
        X, Y = make_dataset(p, "cpu", op)
        accs = {}
        for k in kinds:
            B = base(k, p)
            accs[k] = ridge_probe(B, X, Y)
        rows.append(dict(p=p, op=op, **accs))
        print(f"{op}_p{p:<8d} " + " ".join(f"{accs[k]:10.3f}" for k in kinds), flush=True)
    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
