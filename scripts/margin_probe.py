"""Scale-sensitive readout statistics: can they separate the failed cell (mul_p157)?

probe accuracy puts mul_p157 (0.163) between the successes p=109 (0.189) and
p=131 (0.172), yet p=157 got 1.73x SLOWER while the others got faster.
Accuracy is scale-free (features are standardised). The useful quantity should
depend on HOW confidently the readout separates, not just how often:

    margin  = min over test points of (logit_true - max_other logit)
    m_frac  = fraction of test points with margin > 0
    fisher  = between-class scatter / within-class scatter (mean over classes)

Computed on the ridge readout of frozen features (eps=8), no training.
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

OUT = os.path.join(ROOT, "results", "margin_probe.json")
EPS = 8.0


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
    cols = []
    for k in range(1, 17):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def feats(B, x):
    fa, fb = B[x[:, 0]], B[x[:, 1]]
    outer = torch.einsum("ni,nj->nij", fa, fb).reshape(x.shape[0], -1)
    return torch.cat([fa, fb, outer], 1)


def stats(B, X, Y, seed=0, lam=1e-2):
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    Ftr, Fte = feats(B, xtr).double(), feats(B, xte).double()
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    p = int(Y.max()) + 1
    Ytr = torch.nn.functional.one_hot(ytr, p).double()
    n, d = Ftr.shape
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * n * torch.eye(d, dtype=Ftr.dtype), Ftr.T @ Ytr)
    logits = Fte @ W
    acc = float((logits.argmax(1) == yte).float().mean())
    true_l = logits.gather(1, yte.view(-1, 1)).squeeze(1)
    other = logits.clone()
    other.scatter_(1, yte.view(-1, 1), -1e9)
    gap = true_l - other.max(1).values
    margin_min = float(gap.min())
    m_frac = float((gap > 0).float().mean())
    # Fisher ratio on standardised training features
    mus = torch.zeros(p, d, dtype=torch.float64)
    cnt = torch.zeros(p, dtype=torch.float64)
    mus.index_add_(0, ytr, Ftr)
    cnt.index_add_(0, ytr, torch.ones(n, dtype=torch.float64))
    mus = mus / cnt.clamp_min(1).unsqueeze(1)
    cent = Ftr - mus[ytr]
    Sw = float((cent ** 2).sum() / n)
    Sb = float((cnt.view(-1, 1) * (mus - Ftr.mean(0, True)) ** 2).sum() / n)
    return dict(acc=acc, margin_min=margin_min, margin_frac=m_frac, fisher=Sb / max(Sw, 1e-12))


def main():
    cases = [("mul", 109, "log32"), ("mul", 131, "log32"), ("mul", 157, "log32"),
             ("add", 139, "random32"), ("add", 173, "random32")]
    out = {}
    print(f"{'cell':16s} {'probe':>6s} {'min gap':>9s} {'gap>0 frac':>11s} {'fisher':>9s}")
    for op, p, kind in cases:
        X, Y = make_dataset(p, "cpu", op)
        st = stats(base(kind, p), X, Y)
        key = f"{op}_p{p}_{kind}"
        out[key] = st
        print(f"{key:16s} {st['acc']:6.3f} {st['margin_min']:9.3f} "
              f"{st['margin_frac']:11.3f} {st['fisher']:9.3f}")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
