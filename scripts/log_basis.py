"""Log-basis for multiplication: does the RIGHT structure collapse grokking time?

Multiplication mod p is solved via discrete logs: a*b = g^(log_g a + log_g b).
Multiplication is the task where every basis tried so far (Fourier-in-a, random,
true Fourier) was rejected (|s|<=0.003, onset 2400-2800 vs control 1400).

Conditions (per-dim trainable s, init 1, wd=0, eps=8):
  none    : no injection (control)
  log8    : cos/sin(2*pi*k*log_g(a)/p), k=1..4      -> 8 dims   (the right structure)
  log32   : same, k=1..16                            -> 32 dims
  rand8   : random phases on the same 8 dims         -> capacity/amplitude control
  wrong8  : cos/sin(2*pi*k*a/p), i.e. additive structure on a multiplicative task

Grid: 5 conditions x 2 cells (mul p=97, mul p=113) x 3 seeds = 30 runs.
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
OUT = os.path.join(ROOT, "results", "logbasis")
CELLS = [(97, "mul"), (113, "mul")]
SEEDS = [0, 1, 2]
CONDS = ["none", "log8", "log32", "rand8", "wrong8"]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
SPEC_EVERY = 200
MARGIN = 1500


def primitive_root(p):
    for g in range(2, p):
        seen, x = set(), 1
        for _ in range(p - 1):
            seen.add(x)
            x = (x * g) % p
        if len(seen) == p - 1:
            return g
    raise RuntimeError("no primitive root")


def dlog_table(p):
    g = primitive_root(p)
    tbl = [0] * p
    x = 1
    for k in range(p - 1):
        tbl[x] = k
        x = (x * g) % p
    return tbl, g


class SeedEmbed(nn.Module):
    def __init__(self, p, d, B):
        super().__init__()
        self.emb = nn.Embedding(p, d)
        self.register_buffer("B", B)
        self.s = nn.Parameter(torch.ones(B.shape[1]))

    def forward(self, x):
        e = self.emb(x)
        m = self.B.shape[1]
        e = e.clone()
        e[..., :m] = e[..., :m] + self.s * self.B[x]
        return e


def make_base(p, cond, seed):
    a = torch.arange(p, dtype=torch.float32)
    if cond == "none":
        return torch.zeros(p, 0)
    if cond in ("log8", "log32"):
        tbl, g = dlog_table(p)
        la = torch.tensor(tbl, dtype=torch.float32)
        ks = range(1, 5) if cond == "log8" else range(1, 17)
        cols = []
        for k in ks:
            ang = 2 * math.pi * k * la / p
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, dim=1)
    if cond == "rand8":
        g_ = torch.Generator().manual_seed(2024 + seed)
        ph = (torch.rand(8, generator=g_) * 2 * math.pi)
        cols = []
        for i in range(4):
            ang = ph[2 * i] * torch.ones(p)
            cols += [EPS * torch.cos(ang + ph[2 * i + 1]), EPS * torch.sin(ang + ph[2 * i + 1])]
        return torch.stack(cols, dim=1)
    # wrong8: additive-structure basis on a multiplicative task
    cols = []
    for k in range(1, 5):
        ang = 2 * math.pi * k * a / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, dim=1)


def run(p, op, seed, cond):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    B = make_base(p, cond, seed)
    if B.shape[1] > 0:
        m.emb = SeedEmbed(p, m.emb.weight.shape[1], B.to(DEV)).to(DEV)
        decay = [prm for n, prm in m.named_parameters() if not n.endswith(".s")]
        nodecay = [prm for n, prm in m.named_parameters() if n.endswith(".s")]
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
    return dict(p=p, op=op, seed=seed, cond=cond, grok99=grok, lam_onset=lam_onset,
                s_mean=s_mean, s_final=m.emb.s.detach().cpu().tolist() if hasattr(m.emb, "s") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, op, s, c) for (p, op) in CELLS for s in SEEDS for c in CONDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[logbasis] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    for p, op, seed, cond in tasks:
        name = f"{op}_p{p}_s{seed}_{cond}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, seed, cond)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {op}_p{p} s{seed} {cond}: grok99={r['grok99']} "
              f"mean|s|={r['s_mean'] if r['s_mean'] is None else round(r['s_mean'],3)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
