"""Distance theory: measure the missing variable.

T ~ D / v, where D is how far the INITIAL representation is from a linearly
readable one. Frozen-scalar accessibility (probe) only sees "is the region
already reached"; it cannot see the distance the optimizer must travel.

For every run we save
  E0 : embedding right after injection, before any gradient step
  E* : embedding at onset
and compute with a ridge readout fitted on the train split:
  L(E)   = test cross-entropy
  acc(E) = test accuracy
Then D = L(E0) - L(E*), and we test whether T tracks D.

Cells: (97,add), (113,add), (113,mul), (151,mul)
Conds: none, matched(random32 for add / log32 for mul), mismatched
Seeds: 0,1  -> 4 x 3 x 2 = 24 runs.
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
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "disttheory")
CELLS = [(97, "add"), (113, "add"), (113, "mul"), (151, "mul")]
SEEDS = [0, 1]
CONDS = ["none", "matched", "mismatched"]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 40000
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


def make_base(p, op, cond, seed):
    a = torch.arange(p, dtype=torch.float32)
    if cond == "none":
        return None
    want_log = (op == "mul") == (cond == "matched")
    if want_log:
        la = torch.tensor(dlog_table(p), dtype=torch.float32)
        cols = []
        for k in range(1, 17):
            ang = 2 * math.pi * k * la / p
            cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
        return torch.stack(cols, 1)
    g = torch.Generator().manual_seed(777 + seed)
    freqs = torch.randint(2, max(3, p // 2), (16,), generator=g).tolist()
    phases = (torch.rand(16, generator=g) * 2 * math.pi).tolist()
    cols = []
    for k, ph in zip(freqs, phases):
        ang = 2 * math.pi * k * a / p + ph
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def readout_metrics(E, xtr, ytr, xte, yte, lam=1e-2):
    """Ridge readout on frozen embedding E (p x d). Returns (CE, acc)."""
    Ed = E.double()
    Ftr, Fte = Ed[xtr[:, 0]] + Ed[xtr[:, 1]], Ed[xte[:, 0]] + Ed[xte[:, 1]]
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    pcl = E.shape[0]
    Ytr = torch.nn.functional.one_hot(ytr, pcl).double()
    n, d = Ftr.shape
    W = torch.linalg.solve(Ftr.T @ Ftr + lam * n * torch.eye(d, dtype=Ftr.dtype, device=Ftr.device),
                           Ftr.T @ Ytr)
    logits = Fte @ W
    ce = float(torch.nn.functional.cross_entropy(logits, yte.long()))
    acc = float((logits.argmax(1) == yte).float().mean())
    return ce, acc


def run(p, op, seed, cond):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    B = make_base(p, op, cond, seed)
    if B is not None:
        m.emb = SeedEmbed(p, m.emb.weight.shape[1], B.to(DEV)).to(DEV)
        decay = [prm for n, prm in m.named_parameters() if not n.endswith(".s")]
        nodecay = [prm for n, prm in m.named_parameters() if n.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    inner = m.emb.emb if hasattr(m.emb, "emb") else m.emb
    E0 = inner.weight.detach().clone()
    ce0, acc0 = readout_metrics(E0, xtr, ytr, xte, yte)

    grok, E_star, stats_star = None, None, None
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
                E_star = inner.weight.detach().clone()
                stats_star = readout_metrics(E_star, xtr, ytr, xte, yte)
            if grok is not None and step >= grok + MARGIN:
                break

    if E_star is None:
        return dict(p=p, op=op, seed=seed, cond=cond, grok99=None,
                    ce0=ce0, acc0=acc0)
    ce1, acc1 = stats_star
    return dict(p=p, op=op, seed=seed, cond=cond, grok99=grok,
                ce0=ce0, acc0=acc0, ce1=ce1, acc1=acc1, D=ce0 - ce1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tasks = [(p, op, s, c) for (p, op) in CELLS for s in SEEDS for c in CONDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[dist] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for p, op, seed, cond in tasks:
        name = f"{op}_p{p}_s{seed}_{cond}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, seed, cond)
        json.dump(r, open(path, "w", encoding="utf-8"))
        d = r.get("D")
        print(f"[run] {name}: T={r['grok99']} ce0={r['ce0']:.2f} acc0={r['acc0']:.3f} "
              f"D={('%.2f' % d) if d is not None else '--'} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
