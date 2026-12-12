"""Learnable seed scale: does the network REJECT an imposed basis, or is it just harmed?

RESULTS_04: injecting the Fourier basis (k=1..4) at eps=8 delayed grokking 1.7-2.5x;
random-frequency basis at the same amplitude made it instant (a shortcut solution).

Here the injected basis is multiplied by a trainable scalar s (init 1.0, no weight decay):
    emb_eff(x) = emb(x) + s * B[x]
If the optimizer drives s -> 0, the network is actively rejecting the imposed basis.
If s stays ~1 (or grows), the delay is not rejection but interference.

Arms: base in {fourier, random}; 3 cells x 3 seeds = 18 runs.
Logs s, acc, lambda, pr every 200 steps.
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
OUT = os.path.join(ROOT, "results", "sseed")
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
SEEDS = [0, 1, 2]
BASES = ["fourier", "random"]
K = 4
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
SPEC_EVERY = 200
MARGIN = 1500


class SeededEmbed(nn.Module):
    """nn.Embedding + s * B[x], with s a single trainable scalar."""

    def __init__(self, p, d, B):
        super().__init__()
        self.emb = nn.Embedding(p, d)
        self.register_buffer("B", B)          # (p, 2K)
        self.s = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        e = self.emb(x)
        if self.s is not None:
            e = e.clone()
            e[..., : self.B.shape[1]] = e[..., : self.B.shape[1]] + self.s * self.B[x]
        return e


def make_base(p, kind, seed):
    B = torch.zeros(p, 2 * K)
    a = torch.arange(p, dtype=torch.float32)
    if kind == "fourier":
        for k in range(1, K + 1):
            ang = 2 * math.pi * k * a / p
            B[:, 2 * (k - 1)] = EPS * torch.cos(ang)
            B[:, 2 * (k - 1) + 1] = EPS * torch.sin(ang)
    else:
        g = torch.Generator().manual_seed(12345 + seed)
        freqs = torch.randint(2, max(3, p // 2), (K,), generator=g).tolist()
        phases = (torch.rand(K, generator=g) * 2 * math.pi).tolist()
        for k in range(K):
            ang = 2 * math.pi * freqs[k] * a / p + phases[k]
            B[:, 2 * k] = EPS * torch.cos(ang)
            B[:, 2 * k + 1] = EPS * torch.sin(ang)
    return B


def run(p, op, seed, kind):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    m.emb = SeededEmbed(p, m.emb.weight.shape[1], make_base(p, kind, seed).to(DEV)).to(DEV)

    decay, nodecay = [], []
    for n, prm in m.named_parameters():
        if n.endswith(".s") or n == "s":
            nodecay.append(prm)
        else:
            decay.append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR)

    grok, recs = None, []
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
            lam, _ = top_eigenvalue(m, xtr, ytr)
            pr, share, kmax = fourier_metrics(m.emb.emb.weight, p)
            recs.append(dict(step=step, acc=acc, lam=lam, pr=pr, s=float(m.emb.s)))
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(p=p, op=op, seed=seed, base=kind, grok99=grok, s_init=1.0,
                s_final=float(m.emb.s), recs=recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, op, s, b) for (p, op) in CELLS for s in SEEDS for b in BASES]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[sseed] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    for p, op, seed, kind in tasks:
        name = f"{op}_p{p}_s{seed}_{kind}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, seed, kind)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {op}_p{p} s{seed} {kind}: grok99={r['grok99']} "
              f"s_final={r['s_final']:+.3f} ({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
