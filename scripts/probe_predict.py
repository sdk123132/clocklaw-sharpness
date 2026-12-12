"""Prospective (blind) test of the probe criterion.

We compute the frozen-feature linear-probe accuracy for combinations that have
NEVER been trained, write the predicted ordering down (pre-registration), then
train those exact combinations and compare.

Candidates (new moduli / new task-basis pairings):
    (167, add) x {random32, fourier8, log32}
    (131, mul) x {log32, random32, fourier8}
    (181, add) x {random32, fourier8}

Outputs results/predict.json : per-cell probe accuracy and the implied ordering.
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
OUT = os.path.join(ROOT, "results", "predict.json")
CELLS = [(167, "add"), (131, "mul"), (181, "add")]
KINDS = ["random32", "fourier8", "log32"]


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
    if kind == "fourier8":
        cols = []
        for k in range(1, 5):
            ang = 2 * math.pi * k * a / p
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, 1)
    la = torch.tensor(dlog_table(p), dtype=torch.float32)
    cols = []
    for k in range(1, 17):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def feats(B, x):
    fa, fb = B[x[:, 0]], B[x[:, 1]]
    outer = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, outer], 1)


def probe(B, X, Y, seed=0, lam=1e-2):
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    Ftr, Fte = feats(B, xtr).double(), feats(B, xte).double()
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    p = int(Y.max()) + 1
    Ytr = torch.nn.functional.one_hot(ytr, p).double()
    n, d = Ftr.shape
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * n * torch.eye(d, dtype=Ftr.dtype), Ftr.T @ Ytr)
    return float(((Fte @ W).argmax(1) == yte).float().mean())


def main():
    out = {}
    print(f"{'cell':12s} {'random32':>9s} {'fourier8':>9s} {'log32':>9s}   predicted fastest→slowest")
    for p, op in CELLS:
        X, Y = make_dataset(p, "cpu", op)
        accs = {k: probe(base(k, p), X, Y) for k in KINDS}
        order = sorted(accs, key=lambda k: -accs[k])
        out[f"{op}_p{p}"] = {"probe": accs, "predicted_order": order}
        print(f"{op}_p{p:<8d} " + " ".join(f"{accs[k]:9.3f}" for k in KINDS) +
              "   " + " > ".join(order))
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
