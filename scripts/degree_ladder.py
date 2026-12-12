"""Degree ladder: is the real variable the algebraic degree of the target in the basis?

Hypothesis
  The probe uses features up to PAIRWISE products, so it can represent targets of
  degree <= 2 in the basis features. Therefore:
      k = 1,2 bits XOR  (degree 1-2)  -> probe ~1.0  -> injection accelerates
      k = 3,4,6 bits XOR (degree >=3) -> probe ~0.5  -> injection does not help
  If confirmed, the "why" behind add-works / mul-parity-fails is the DEGREE of
  the target in the injected basis, not the task family per se.

Tasks: label = XOR of k chosen bits of (a,b), a,b in [0,255].
Basis: bitbasis (the raw bits, degree-1 coordinates).
Conds: none vs bitbasis; k in {1,2,3,4,6}; seeds 0,1 -> 20 runs.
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
OUT = os.path.join(ROOT, "results", "degree")
NBITS = 8
TRAIN_FRAC = 0.2
KS = [1, 2, 3, 4, 6]
CONDS = ["none", "bitbasis"]
SEEDS = [0, 1]
EPS = 8.0
WD = 1.0
LR = 1e-3
MAX_STEPS = 60000
SPEC_EVERY = 200
MARGIN = 1500
BATCH = 8192

# bit selections per k: (bits of a, bits of b)
BITS = {1: ((0,), ()), 2: ((0, 3), ()), 3: ((0, 3, 5), ()),
        4: ((0, 3, 5), (1,)), 6: ((0, 3, 5), (1, 4, 7))}


def make_data(k, dev):
    n = 1 << NBITS
    a = torch.arange(n, device=dev)
    A, Bm = torch.meshgrid(a, a, indexing="ij")
    ba, bb = BITS[k]

    def par(x, bits):
        out = torch.zeros_like(x)
        for j in bits:
            out = out ^ ((x >> j) & 1)
        return out

    Y = par(A, ba) ^ par(Bm, bb)
    X = torch.stack([A.reshape(-1), Bm.reshape(-1)], 1)
    return X, Y.reshape(-1)


def split(X, Y, seed):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g).to(X.device)
    n_tr = int(round(X.shape[0] * TRAIN_FRAC))
    return X[perm[:n_tr]], Y[perm[:n_tr]], X[perm[n_tr:]], Y[perm[n_tr:]]


def bit_feats(n):
    bits = torch.stack([((torch.arange(n) >> j) & 1).float() for j in range(NBITS)], 1)
    return torch.stack([EPS * (2 * bits[:, j] - 1) for j in range(NBITS)], 1)


def probe_acc(X, Y, n, seed=0):
    """Ridge readout on [B[a], B[b], outer(B[a],B[b])]."""
    B = bit_feats(n)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(X.shape[0], generator=g)
    i_tr, i_te = perm[: X.shape[0] // 2], perm[X.shape[0] // 2:]
    def F(idx):
        fa, fb = B[X[idx, 0]], B[X[idx, 1]]
        outer = torch.einsum("ni,nj->nij", fa, fb).reshape(idx.numel(), -1)
        return torch.cat([fa, fb, outer], 1).double()
    Ftr, Fte = F(i_tr), F(i_te)
    mu, sd = Ftr.mean(0, True), Ftr.std(0, True).clamp_min(1e-6)
    Ftr, Fte = (Ftr - mu) / sd, (Fte - mu) / sd
    Ytr = torch.nn.functional.one_hot(Y[i_tr], 2).double()
    d = Ftr.shape[1]
    W = torch.linalg.solve(Ftr.T @ Ftr + 1e-2 * i_tr.numel() * torch.eye(d, dtype=Ftr.dtype),
                           Ftr.T @ Ytr)
    return float(((Fte @ W).argmax(1) == Y[i_te]).float().mean())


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


def run(k, cond, seed, n):
    torch.manual_seed(seed)
    X, Y = make_data(k, DEV)
    xtr, ytr, xte, yte = split(X, Y, seed)
    m = GrokTransformer(2, d_model=128).to(DEV).train()
    m.emb = nn.Embedding(n, m.emb.weight.shape[1]).to(DEV)
    if cond == "bitbasis":
        m.emb = SeedEmbed(n, m.emb.weight.shape[1], bit_feats(n).to(DEV)).to(DEV)
        decay = [prm for n_, prm in m.named_parameters() if not n_.endswith(".s")]
        nodecay = [prm for n_, prm in m.named_parameters() if n_.endswith(".s")]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=LR)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)

    grok, lam_onset = None, None
    n_tr = xtr.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(seed + 999)
    xev, yev = xte[:20000], yte[:20000]
    xh, yh = xtr[:8192], ytr[:8192]
    for step in range(1, MAX_STEPS + 1):
        idx = torch.randint(0, n_tr, (min(BATCH, n_tr),), generator=gen, device=DEV)
        loss = torch.nn.functional.cross_entropy(m(xtr[idx].long()), ytr[idx].long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xev.long()).argmax(-1) == yev.long()).float().mean())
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
    n = 1 << NBITS
    tasks = [(k, c, s) for k in KS for c in CONDS for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[degree] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)
    for k, cond, seed in tasks:
        name = f"xor{k}_{cond}_s{seed}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(k, cond, seed, n)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {name}: grok99={r['grok99']} "
              f"s={None if r['s_mean'] is None else round(r['s_mean'],3)} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
