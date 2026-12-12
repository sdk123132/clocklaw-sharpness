"""Frequency selectivity: which imposed Fourier component does the network keep?

Extends RESULTS_05 (single scalar s) to one trainable scalar PER injected dimension.
Conditions impose different frequency content (each 2 dims: cos & sin):
    k1, k2, k3, k4  -> one frequency each
    all             -> k=1..4 (8 dims)
    random          -> 4 random frequencies (8 dims, control)

Outcome: per-dimension s at the end of training (survival), grok99, lambda.
If the network keeps only some components, |s| per dimension tells us which.

Grid: 6 conditions x 3 cells x 3 seeds = 54 runs.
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
from src.fourier import fourier_metrics            # noqa: E402
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "freqsel")
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
SEEDS = [0, 1, 2]
CONDS = ["k1", "k2", "k3", "k4", "all", "random"]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
SPEC_EVERY = 400
MARGIN = 1500


class MultiSeedEmbed(nn.Module):
    def __init__(self, p, d, B):
        super().__init__()
        self.emb = nn.Embedding(p, d)
        self.register_buffer("B", B)                       # (p, m)
        self.s = nn.Parameter(torch.ones(B.shape[1]))

    def forward(self, x):
        e = self.emb(x)
        m = self.B.shape[1]
        e = e.clone()
        e[..., :m] = e[..., :m] + self.s * self.B[x]
        return e


def make_base(p, cond, seed):
    a = torch.arange(p, dtype=torch.float32)
    if cond == "random":
        g = torch.Generator().manual_seed(12345 + seed)
        freqs = torch.randint(2, max(3, p // 2), (4,), generator=g).tolist()
        phases = (torch.rand(4, generator=g) * 2 * math.pi).tolist()
    else:
        freqs = [1, 2, 3, 4] if cond == "all" else [int(cond[1])]
        phases = [0.0] * len(freqs)
    cols = []
    for k, ph in zip(freqs, phases):
        ang = 2 * math.pi * k * a / p + ph
        cols.append(EPS * torch.cos(ang))
        cols.append(EPS * torch.sin(ang))
    return torch.stack(cols, dim=1)


def run(p, op, seed, cond):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    B = make_base(p, cond, seed).to(DEV)
    m.emb = MultiSeedEmbed(p, m.emb.weight.shape[1], B).to(DEV)

    decay = [prm for n, prm in m.named_parameters() if not n.endswith(".s")]
    nodecay = [prm for n, prm in m.named_parameters() if n.endswith(".s")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR)

    grok, s_traj = None, []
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
            sv = m.emb.s.detach().cpu().tolist()
            s_traj.append(dict(step=step, acc=acc, s=sv))
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(p=p, op=op, seed=seed, cond=cond, grok99=grok,
                s_final=m.emb.s.detach().cpu().tolist(), s_traj=s_traj[-3:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, op, s, c) for (p, op) in CELLS for s in SEEDS for c in CONDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[freqsel] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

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
              f"s={[round(x,3) for x in r['s_final']]} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
