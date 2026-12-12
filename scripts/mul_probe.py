"""Mul probe: why did the log-basis acceleration vanish at p=151?

The matched (discrete-log) basis gave 1.5x at p=113 but nothing at p=151.
Two candidate causes: amplitude (eps) or bandwidth (number of frequencies).

Conditions (per-dim trainable s, init 1, wd=0):
  log32_e2 / log32_e8 / log32_e32   k=1..16, eps = 2 / 8 / 32
  log64_e8                          k=1..32, eps = 8
Cells: (113,mul), (151,mul), (199,mul); seeds 0,1 -> 3 x 4 x 2 = 24 runs (+ controls already on disk).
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
OUT = os.path.join(ROOT, "results", "mulprobe")
CELLS = [113, 151, 199]
SEEDS = [0, 1]
CONDS = [("log32", 2.0), ("log32", 8.0), ("log32", 32.0), ("log64", 8.0)]
WD = 1.0
LR = 1e-3
MAX_STEPS = 40000
SPEC_EVERY = 200
MARGIN = 1500


def primitive_root(p):
    for g in range(2, p):
        seen, x, ok = set(), 1, True
        for _ in range(p - 1):
            seen.add(x)
            x = (x * g) % p
        if len(seen) == p - 1:
            return g
    raise RuntimeError("no root")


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


def base_log(p, nfreq, eps):
    la = torch.tensor(dlog_table(p), dtype=torch.float32)
    cols = []
    for k in range(1, nfreq + 1):
        ang = 2 * math.pi * k * la / p
        cols += [eps * torch.cos(ang), eps * torch.sin(ang)]
    return torch.stack(cols, 1)


def run(p, seed, kind, eps):
    op = "mul"
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    nfreq = 16 if kind == "log32" else 32
    m.emb = SeedEmbed(p, m.emb.weight.shape[1], base_log(p, nfreq, eps).to(DEV)).to(DEV)
    decay = [prm for n, prm in m.named_parameters() if not n.endswith(".s")]
    nodecay = [prm for n, prm in m.named_parameters() if n.endswith(".s")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR)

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
    return dict(p=p, op=op, seed=seed, kind=kind, eps=eps, grok99=grok,
                lam_onset=lam_onset, s_mean=float(m.emb.s.detach().abs().mean()),
                s_frac_kept=float((m.emb.s.detach().abs() > 0.05).float().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, s, k, e) for p in CELLS for s in SEEDS for (k, e) in CONDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[mulprobe] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    for p, seed, kind, eps in tasks:
        name = f"mul_p{p}_s{seed}_{kind}_e{eps:g}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, seed, kind, eps)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: grok99={r['grok99']} |s|={r['s_mean']:.3f} "
              f"kept={r['s_frac_kept']:.2f} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
