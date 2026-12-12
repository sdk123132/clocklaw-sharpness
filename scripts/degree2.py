"""Degree test with the corrected feature family (online sampling).

Probe prediction (results/predict_degree2.json, computed BEFORE this run):
    k=1,2 -> 1.000 (accelerate)      k=3,6 -> 0.500 (no effect)

Training uses online sampling of (a,b) pairs (12-bit tokens, no grid enumeration),
batch 8192, eval on a fixed 20k sample, so the task is hard enough to have range.

Conds: none, bitbasis ; k in {1,2,3,6} ; seeds 0,1 -> 16 runs.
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

from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "degree2")
NBITS = 12
N = 1 << NBITS
KS = [1, 2, 3, 6]
CONDS = ["none", "bitbasis"]
SEEDS = [0, 1]
BITS = {
    1: ((0,), ()),
    2: ((0,), (1,)),
    3: ((0, 3), (1,)),
    6: ((0, 3, 5), (1, 4, 7)),
}
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 60000
SPEC_EVERY = 200
MARGIN = 2000
BATCH = 8192
EVAL_N = 20000


def labels(a, b, k):
    ba, bb = BITS[k]

    def par(x, bits):
        out = torch.zeros_like(x)
        for j in bits:
            out = out ^ ((x >> j) & 1)
        return out

    return par(a, ba) ^ par(b, bb)


def sample(n, gen):
    return torch.randint(0, N, (n,), generator=gen, device=DEV)


def bit_feats():
    bits = torch.stack([((torch.arange(N) >> j) & 1).float() for j in range(NBITS)], 1)
    return torch.stack([EPS * (2 * bits[:, j] - 1) for j in range(NBITS)], 1)


class SeedEmbed(nn.Module):
    def __init__(self, n, d, B):
        super().__init__()
        self.emb = nn.Embedding(n, d)
        self.register_buffer("B", B)
        self.s = nn.Parameter(torch.ones(B.shape[1]))

    def forward(self, x):
        e = self.emb(x).clone()
        m = self.B.shape[1]
        e[..., :m] = e[..., :m] + self.s * self.B[x]
        return e


def run(k, cond, seed):
    torch.manual_seed(seed)
    m = GrokTransformer(2, d_model=128).to(DEV).train()
    m.emb = nn.Embedding(N, m.emb.weight.shape[1]).to(DEV)
    if cond == "bitbasis":
        m.emb = SeedEmbed(N, m.emb.weight.shape[1], bit_feats().to(DEV)).to(DEV)
        decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
        nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    g_tr = torch.Generator(device=DEV).manual_seed(seed + 7)
    g_ev = torch.Generator(device=DEV).manual_seed(seed + 77)
    ae, be = sample(EVAL_N, g_ev), sample(EVAL_N, g_ev)
    ye = labels(ae, be, k)
    xh = torch.stack([ae[:4096], be[:4096]], 1)
    yh = ye[:4096]

    grok, lam_onset = None, None
    for step in range(1, MAX_STEPS + 1):
        a, b = sample(BATCH, g_tr), sample(BATCH, g_tr)
        xb = torch.stack([a, b], 1)
        loss = torch.nn.functional.cross_entropy(m(xb.long()), labels(a, b, k).long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(torch.stack([ae, be], 1).long()).argmax(-1) == ye).float().mean())
            m.train()
            if acc >= 0.99 and grok is None:
                grok = step
                lam_onset, _ = top_eigenvalue(m, xh, yh)
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(k=k, cond=cond, seed=seed, grok99=grok, lam_onset=lam_onset,
                s_mean=float(m.emb.s.detach().abs().mean()) if hasattr(m.emb, "s") else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    tasks = [(k, c, s) for k in KS for c in CONDS for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[degree2] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for k, cond, seed in tasks:
        name = f"k{k}_{cond}_s{seed}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(k, cond, seed)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: grok99={r['grok99']} "
              f"s={None if r['s_mean'] is None else round(r['s_mean'], 3)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
