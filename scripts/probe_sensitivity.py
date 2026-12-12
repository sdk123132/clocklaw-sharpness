"""Can a second quantity separate the failed multiplicative cell (p=157)?

probe alone puts mul_p157 (0.163) next to the successes p=109 (0.189) and
p=131 (0.172), but the outcome differs (1.73x slower vs 0.54x faster).

Hypothesis: the *local sensitivity* of the probe to the injection amplitude,
    S = d probe / d log(eps)   around eps=8,
separates "robustly usable" from "knife-edge" bases: a base that only works in
a narrow amplitude window should show a large |S| (small perturbation flips it).

Computes probe at eps in {4, 8, 16, 32} for mul p in {109, 131, 157} (log32)
and for add p in {139, 173} (random32) as positive controls.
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

OUT = os.path.join(ROOT, "results", "probe_sensitivity.json")
MUL = [109, 131, 157]
ADD = [139, 173]
EPSS = [4.0, 8.0, 16.0, 32.0]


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


def base(kind, p, eps, seed=0):
    a = torch.arange(p, dtype=torch.float32)
    if kind == "random32":
        g = torch.Generator().manual_seed(777 + seed)
        freqs = torch.randint(2, max(3, p // 2), (16,), generator=g).tolist()
        phases = (torch.rand(16, generator=g) * 2 * math.pi).tolist()
        src, n = freqs, phases
        cols = []
        for k, ph in zip(src, n):
            ang = 2 * math.pi * k * a / p + ph
            cols += [eps * torch.cos(ang), eps * torch.sin(ang)]
        return torch.stack(cols, 1)
    la = torch.tensor(dlog_table(p), dtype=torch.float32)
    cols = []
    for k in range(1, 17):
        ang = 2 * math.pi * k * la / p
        cols += [eps * torch.cos(ang), eps * torch.sin(ang)]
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
    print(f"{'cell':16s} " + " ".join(f"eps={e:>4g}" for e in EPSS) + "    S=dP/dlog eps")
    for op, ps, kind in (("mul", MUL, "log32"), ("add", ADD, "random32")):
        for p in ps:
            X, Y = make_dataset(p, "cpu", op)
            accs = [probe(base(kind, p, e), X, Y) for e in EPSS]
            xs = [math.log(e) for e in EPSS]
            n = len(xs)
            mx, my = sum(xs) / n, sum(accs) / n
            s = sum((x - mx) * (a - my) for x, a in zip(xs, accs)) / sum((x - mx) ** 2 for x in xs)
            key = f"{op}_p{p}"
            out[key] = dict(kind=kind, accs=accs, slope=s)
            print(f"{key:16s} " + " ".join(f"{a:10.3f}" for a in accs) + f"    {s:+.3f}")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
