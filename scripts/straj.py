"""Early s-trajectory: does the speed of |s| decay separate usable from dismantled bases?

Motivation (RESULTS_16/17): probe ranks bases 8/9 correctly but cannot resolve the
0.15-0.20 band, where mul_p157 (probe 0.163) lost while mul_p109/131 (0.189/0.172)
won. Frozen features do not carry the "distance" the optimizer must travel; the
rate at which the trainable scale s collapses should.

Design: same configs as blind test #2, but log mean|s| every 20 steps for the
first 400 steps, then train to onset.

Cells: mul p in {109,131,157} (log32), add p in {139,173} (random32); seeds 0,1 -> 10 runs.
Deterministic: grok99 should reproduce the previous values (free replication check).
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
OUT = os.path.join(ROOT, "results", "straj")
CASES = [(109, "mul", "log32"), (131, "mul", "log32"), (157, "mul", "log32"),
         (139, "add", "random32"), (173, "add", "random32")]
SEEDS = [0, 1]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 45000
SPEC_EVERY = 200
MARGIN = 1200
TRAJ_EVERY = 20
TRAJ_UNTIL = 400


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
    cols = []
    for k in range(1, 17):
        ang = 2 * math.pi * k * la / p
        cols += [EPS * torch.cos(ang), EPS * torch.sin(ang)]
    return torch.stack(cols, 1)


def run(p, op, kind, seed):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    m.emb = SeedEmbed(p, m.emb.weight.shape[1], base(kind, p, seed).to(DEV)).to(DEV)
    decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
    nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR)

    traj, grok = [], None
    for step in range(1, MAX_STEPS + 1):
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % TRAJ_EVERY == 0 and step <= TRAJ_UNTIL:
            traj.append((step, float(m.emb.s.detach().abs().mean())))
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
            m.train()
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(p=p, op=op, kind=kind, seed=seed, grok99=grok,
                traj=traj, s_end=float(m.emb.s.detach().abs().mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tasks = [(p, op, k, s) for (p, op, k) in CASES for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[straj] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for p, op, kind, seed in tasks:
        name = f"{op}_p{p}_s{seed}_{kind}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, kind, seed)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: T={r['grok99']} s@40={dict(r['traj']).get(40)} "
              f"s_end={r['s_end']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
