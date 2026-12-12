"""First-principles clock: the slowest discriminative margin sets the onset time.

Theory sketch
  A linear readout trained with GD on features phi converges as a sum of modes
  exp(-eta * lambda_i * t). The last mode to converge is the one with the
  smallest discriminative margin, i.e. the smallest between-class distance in
  the whitened feature space:
        m_min = min_{c != c'} || Sigma_w^{-1/2} (mu_c - mu_c') ||
  Hence the readout needs time ~ 1 / m_min (or 1/m_min^2 for margin-driven
  logistic growth). If grokking is "the readout discovering the solution",
  onset should scale with 1/m_min of the INITIAL (frozen) features.

This script computes, for every (task, basis) pair:
    probe accuracy (ridge readout), m_min, and the margin spectrum.
Then fits log T_obs vs log(1/m_min) using the T values measured in
RESULTS_04/07/08/09/10 (hard-coded here with their source).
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
OUT = os.path.join(ROOT, "results", "margin_theory.json")

# observed onsets (grok99) from earlier experiments, median over seeds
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


def probe_and_margin(B, X, Y, seed=0, lam=1e-2):
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    Ftr, Fte = feats(B, xtr), feats(B, xte)
    mu_, sd_ = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu_) / sd_, (Fte - mu_) / sd_
    p = int(Y.max()) + 1
    Ytr = torch.nn.functional.one_hot(ytr, p).float()
    n, d = Ftr.shape
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * n * torch.eye(d), Ftr.T @ Ytr)
    acc = float(((Fte @ W).argmax(1) == yte).float().mean())

    # class means + pooled within-class covariance on training features
    Fd = Ftr.double()
    mus = torch.zeros(p, d, dtype=torch.float64)
    counts = torch.zeros(p, dtype=torch.float64)
    mus.index_add_(0, ytr, Fd)
    counts.index_add_(0, ytr, torch.ones(n, dtype=torch.float64))
    mus = mus / counts.clamp_min(1).unsqueeze(1)
    cent = Fd - mus[ytr]
    Sw = cent.T @ cent / n
    evals, evecs = torch.linalg.eigh(Sw + 1e-6 * torch.eye(d, dtype=torch.float64))
    Wm = evecs @ torch.diag(evals.clamp_min(1e-8).rsqrt()) @ evecs.T
    M = (Wm @ mus.T).T                       # whitened class means (p x d)
    # nearest-neighbour distance among class means
    dmat = torch.cdist(M, M)
    dmat.fill_diagonal_(float("inf"))
    m_min = float(dmat.min())
    return acc, m_min


def main():
    rows = []
    print(f"{'cell':14s} {'kind':10s} {'probe':>6s} {'m_min':>8s} {'1/m':>9s} "
          f"{'T_obs':>6s} {'T/ctl':>6s}")
    for (op, p), _ in sorted(CTRL.items()):
        X, Y = make_dataset(p, "cpu", op)
        for kind in ("random32", "fourier8", "log32"):
            try:
                B = base(kind, p)
                acc, m_min = probe_and_margin(B, X, Y)
            except Exception as exc:  # noqa: BLE001
                print(f"{op}_p{p:<10d} {kind:10s} FAIL {exc}")
                continue
            T = T_OBS.get((op, p, kind))
            rows.append(dict(op=op, p=p, kind=kind, probe=acc, m_min=m_min, T=T))
            print(f"{op}_p{p:<10d} {kind:10s} {acc:6.3f} {m_min:8.4f} {1/m_min:9.2f} "
                  f"{str(T):>6s} {('%.2f' % (T/CTRL[(op,p)])) if T else '  --':>6s}")

    # fit log T ~ log(1/m) on rows with T
    xs = [math.log(1 / r["m_min"]) for r in rows if r["T"]]
    ys = [math.log(r["T"]) for r in rows if r["T"]]
    if len(xs) >= 4:
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        b = sxy / sxx
        a = my - b * mx
        ss_tot = sum((y - my) ** 2 for y in ys)
        ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
        print(f"\nfit: log T = {a:+.3f} + {b:+.3f} log(1/m_min)   R2={1-ss_res/ss_tot:.3f}  n={n}")

    # same fit against probe accuracy
    xs2 = [math.log(max(1e-3, 1 - r["probe"])) for r in rows if r["T"]]
    n = len(xs2)
    mx, my = sum(xs2) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs2)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs2, ys))
    b2 = sxy / sxx
    a2 = my - b2 * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a2 + b2 * x)) ** 2 for x, y in zip(xs2, ys))
    print(f"fit: log T = {a2:+.3f} + {b2:+.3f} log(1-probe)   R2={1-ss_res/ss_tot:.3f}  n={n}")

    json.dump(rows, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
