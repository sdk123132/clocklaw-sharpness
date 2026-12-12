"""Early-warning signals (EWS) for grokking onset.

If onset is a critical transition, standard complex-systems EWS should appear in
the 100-300 steps BEFORE it: rising variance and rising lag-1 autocorrelation of
lambda_max(t).

Protocol: log lambda_max, test acc and mean|s| every 20 steps (fine), run to
onset + 400 steps, then analyse sliding windows.

Cells: (97,add) (97,mul) (113,add) (131,mul) x {none, injected} x 2 seeds = 16 runs
  injected = random32 for add, log32 for mul (matched, i.e. the fast arm)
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
OUT = os.path.join(ROOT, "results", "ews")
CELLS = [(97, "add"), (97, "mul"), (113, "add"), (131, "mul")]
SEEDS = [0, 1]
CONDS = ["none", "matched"]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
EVERY = 20
POST = 400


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


def base(op, p, cond, seed):
    if cond != "matched":
        return None
    a = torch.arange(p, dtype=torch.float32)
    if op == "add":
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


def run(p, op, cond, seed):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    B = base(op, p, cond, seed)
    if B is not None:
        m.emb = SeedEmbed(p, m.emb.weight.shape[1], B.to(DEV)).to(DEV)
        decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
        nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    recs, grok, stop_after = [], None, None
    for step in range(1, MAX_STEPS + 1):
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
            m.train()
            lam, _ = top_eigenvalue(m, xtr, ytr)
            recs.append(dict(step=step, acc=acc, lam=lam))
            if acc >= 0.99 and grok is None:
                grok = step
                stop_after = step + POST
            if stop_after and step >= stop_after:
                break
    return dict(p=p, op=op, cond=cond, seed=seed, grok99=grok, recs=recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tasks = [(p, op, c, s) for (p, op) in CELLS for c in CONDS for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[ews] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for p, op, cond, seed in tasks:
        name = f"{op}_p{p}_s{seed}_{cond}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, cond, seed)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: T={r['grok99']} n_recs={len(r['recs'])} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
