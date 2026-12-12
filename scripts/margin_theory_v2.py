"""Margin theory v2: fix the three diagnosed defects.

v1 defect list (RESULTS_12):
  1. scale incomparable across tasks (m_min ~ 6e3 for add, ~5 for mul)
  2. whitening dominated by near-zero eigenvalues
  3. single slowest mode ignores (a) other modes and (b) the number of classes

v2 computes, per (task, basis), from frozen features:
    margins m_{c,c'} in whitened space (pairwise, c<c')
    m_min, m_med, m_ratio = m_min / m_med
    S   = sum_{c<c'} 1/m_{c,c'}          (all modes contribute their own time)
    P   = p (number of classes)
and fits several models against the 14 measured onsets:

    log T = a + b log X,  X in { 1/m_min, 1/m_ratio, S, S*log p, 1/(1-probe) }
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
OUT = os.path.join(ROOT, "results", "margin_v2.json")

T_OBS = {
    ("add", 97, "random32"): 400, ("add", 97, "fourier8"): 2800, ("add", 97, "log32"): 1200,
    ("add", 113, "random32"): 400, ("add", 113, "fourier8"): 3200, ("add", 113, "log32"): 1200,
    ("add", 151, "random32"): 400, ("add", 199, "random32"): 400,
    ("mul", 113, "log32"): 600, ("mul", 151, "log32"): 900,
    ("mul", 97, "random32"): 2800, ("mul", 113, "random32"): 1200, ("mul", 151, "random32"): 2800,
    ("mul", 97, "log32"): 2200,
}
CTRL = {("add", 97): 1600, ("add", 113): 1200, ("add", 151): 1200, ("add", 199): 1200,
        ("mul", 97): 1400, ("mul", 113): 1200, ("mul", 151): 1000}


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
    n = 16 if kind == "log32" else 4
    cols = []
    for k in range(1, n + 1):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def feats(B, x):
    fa, fb = B[x[:, 0]], B[x[:, 1]]
    outer = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, outer], 1)


def stats(B, X, Y, seed=0, lam=1e-2):
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    Ftr, Fte = feats(B, xtr), feats(B, xte)
    mu_, sd_ = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu_) / sd_, (Fte - mu_) / sd_
    p = int(Y.max()) + 1
    Ytr = torch.nn.functional.one_hot(ytr, p).float()
    n, d = Ftr.shape
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * n * torch.eye(d), Ftr.T @ Ytr)
    acc = float(((Fte @ W).argmax(1) == yte).float().mean())

    Fd = Ftr.double()
    mus = torch.zeros(p, d, dtype=torch.float64)
    counts = torch.zeros(p, dtype=torch.float64)
    mus.index_add_(0, ytr, Fd)
    counts.index_add_(0, ytr, torch.ones(n, dtype=torch.float64))
    mus = mus / counts.clamp_min(1).unsqueeze(1)
    cent = Fd - mus[ytr]
    Sw = cent.T @ cent / n
    ev = torch.linalg.eigvalsh(Sw)
    floor = float(ev.max()) * 1e-4                      # 抑制近零特征值放大
    Sw = Sw + floor * torch.eye(d, dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(Sw)
    Wm = evecs @ torch.diag(evals.clamp_min(1e-12).rsqrt()) @ evecs.T
    M = (Wm @ mus.T).T
    dm = torch.cdist(M, M)
    iu = torch.triu_indices(p, p, offset=1)
    margins = dm[iu[0], iu[1]]
    m_min = float(margins.min())
    m_med = float(margins.median())
    return dict(probe=acc, m_min=m_min, m_med=m_med, m_ratio=m_min / max(m_med, 1e-12),
                S=float((1.0 / margins.clamp_min(1e-9)).sum()), p=p, d=d)


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return a, b, 1 - ss_res / ss_tot, n


def main():
    rows = []
    for (op, p) in sorted(CTRL):
        X, Y = make_dataset(p, "cpu", op)
        for kind in ("random32", "fourier8", "log32"):
            st = stats(base(kind, p), X, Y)
            st.update(op=op, p2=p, kind=kind, T=T_OBS.get((op, p, kind)))
            rows.append(st)

    print(f"{'cell':14s} {'kind':10s} {'probe':>6s} {'m_min':>9s} {'m_ratio':>8s} "
          f"{'S':>10s} {'T':>5s}")
    for r in rows:
        print(f"{r['op']}_p{r['p2']:<10d} {r['kind']:10s} {r['probe']:6.3f} {r['m_min']:9.2f} "
              f"{r['m_ratio']:8.4f} {r['S']:10.1f} {str(r['T']):>5s}")

    ys = [math.log(r["T"]) for r in rows if r["T"]]
    models = {
        "1/m_min": [math.log(1 / r["m_min"]) for r in rows if r["T"]],
        "1/m_ratio": [math.log(1 / max(r["m_ratio"], 1e-9)) for r in rows if r["T"]],
        "S": [math.log(r["S"]) for r in rows if r["T"]],
        "S*log p": [math.log(r["S"] * math.log(r["p"])) for r in rows if r["T"]],
        "1/(1-probe)": [math.log(1 / max(1 - r["probe"], 1e-3)) for r in rows if r["T"]],
    }
    print()
    for name, xs in models.items():
        a, b, r2, n = fit(xs, ys)
        print(f"{name:12s} slope={b:+.3f}  R2={r2:.3f}  n={n}")

    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
