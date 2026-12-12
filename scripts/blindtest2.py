"""Blind test #2 (PREREG_05): 4 new moduli + 2 two-layer cells.

Cells: (139,add,1) (173,add,1) (109,mul,1) (157,mul,1) (113,add,2) (131,mul,2)
Conds: none, random32, log32, fourier8 ; seeds 0,1 -> 48 runs.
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

from src.data import make_dataset, split_dataset   # noqa: E402
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "blind2")
CELLS = [(139, "add", 1), (173, "add", 1), (109, "mul", 1), (157, "mul", 1),
         (113, "add", 2), (131, "mul", 2)]
SEEDS = [0, 1]
CONDS = ["none", "random32", "log32", "fourier8"]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 45000
SPEC_EVERY = 200
MARGIN = 1200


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


class SeedEmbed(nn.Module):
    def __init__(self, p, d, B):
        super().__init__()
        self.emb = nn.Embedding(p, d)
        self.register_buffer("B", B)
        self.s = nn.Parameter(torch.ones(B.shape[1]))

    def forward(self, x):
        e = self.emb(x).clone()
        m = self.B.shape[1]
        e[..., :m] = e[..., :m] + self.s * self.B[x]
        return e


def base(kind, p, seed):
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
    n = 4 if kind == "fourier8" else 16
    cols = []
    for k in range(1, n + 1):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def run(p, op, L, seed, cond):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p, nlayer=L).to(DEV).train()
    if cond != "none":
        m.emb = SeedEmbed(p, m.emb.weight.shape[1], base(cond, p, seed).to(DEV)).to(DEV)
        decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
        nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    grok, lam_onset = None, None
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
            if acc >= 0.99 and grok is None:
                grok = step
                lam_onset, _ = top_eigenvalue(m, xtr, ytr)
            if grok is not None and step >= grok + MARGIN:
                break
    s_mean = float(m.emb.s.detach().abs().mean()) if hasattr(m.emb, "s") else None
    return dict(p=p, op=op, nlayer=L, seed=seed, cond=cond, grok99=grok,
                lam_onset=lam_onset, s_mean=s_mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tasks = [(p, op, L, s, c) for (p, op, L) in CELLS for s in SEEDS for c in CONDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[blind2] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for p, op, L, seed, cond in tasks:
        name = f"{op}_p{p}_L{L}_s{seed}_{cond}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, L, seed, cond)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: T={r['grok99']} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
