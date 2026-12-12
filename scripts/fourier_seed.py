"""Fourier seeding: is circuit formation (not sharpness) the clock?

Known fact (Nanda et al.): modular addition is solved by a Fourier circuit, and
the participation ratio of the embedding collapses at grokking. RESULTS_03 shows
that changing lambda_max (5-46x) never moves the onset time.

This experiment seeds the *solution structure* instead of the curvature:
  emb[a, 2k]   += eps * cos(2*pi*k*a/p)
  emb[a, 2k+1] += eps * sin(2*pi*k*a/p)      k = 1..K, K=4
If onset collapses toward step 0 while the lambda trajectory is unchanged, then
the clock is circuit formation and lambda is a downstream readout.

Arms: eps in {0.0, 0.05, 0.2, 0.5}; cells (97,add),(97,mul),(113,add); seeds 0,1,2
Total 36 runs. Logs lambda and Fourier participation ratio every 200 steps.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from src.data import make_dataset, split_dataset   # noqa: E402
from src.fourier import fourier_metrics            # noqa: E402
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "fourseed")
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
SEEDS = [0, 1, 2]
EPSS = [0.0, 1.0, 3.0, 8.0]
K = 4
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
SPEC_EVERY = 200
MARGIN = 1500


def seed_fourier(m, p, eps, basis="fourier"):
    if eps == 0.0:
        return
    with torch.no_grad():
        if basis == "fourier":
            a = torch.arange(p, device=m.emb.weight.device, dtype=m.emb.weight.dtype)
            for k in range(1, K + 1):
                ang = 2 * math.pi * k * a / p
                m.emb.weight[:, 2 * k] += eps * torch.cos(ang)
                m.emb.weight[:, 2 * k + 1] += eps * torch.sin(ang)
        else:
            # 控制臂：同样 8 维、同样幅度、同样的“逐 token 波形”形式，
            # 但频率与相位随机（结构对等、方向随机）
            a = torch.arange(p, device=m.emb.weight.device, dtype=m.emb.weight.dtype)
            g = torch.Generator(device="cpu").manual_seed(12345)
            freqs = torch.randint(2, max(3, p // 2), (K,), generator=g).tolist()
            phases = (torch.rand(K, generator=g) * 2 * math.pi).tolist()
            for k in range(K):
                ang = 2 * math.pi * freqs[k] * a / p + phases[k]
                m.emb.weight[:, 2 * k] += eps * torch.cos(ang)
                m.emb.weight[:, 2 * k + 1] += eps * torch.sin(ang)


def run(p, op, seed, eps, basis="fourier"):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    seed_fourier(m, p, eps, basis)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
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
            pr, share, kmax = fourier_metrics(m.emb.weight, p)
            recs.append(dict(step=step, acc=acc, lam=lam, pr=pr, share=share))
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(p=p, op=op, seed=seed, eps=eps, basis=basis, grok99=grok, n=len(recs),
                recs=recs[:6] + recs[-4:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--basis", choices=("fourier", "random"), default="fourier")
    ap.add_argument("--eps", type=float, default=None)
    args = ap.parse_args()

    eps_list = [args.eps] if args.eps is not None else EPSS
    tasks = [(p, op, s, e) for (p, op) in CELLS for s in SEEDS for e in eps_list]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[fourseed] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    for p, op, seed, eps in tasks:
        suffix = "" if args.basis == "fourier" else "_" + args.basis
        name = f"{op}_p{p}_s{seed}_e{eps:g}{suffix}.json"
        path = os.path.join(OUT, name)
        if os.path.exists(path):
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        r = run(p, op, seed, eps, args.basis)
        json.dump(r, open(path, "w", encoding="utf-8"))
        print(f"[run] {op}_p{p} s{seed} eps={eps:g}: grok99={r['grok99']} "
              f"lam0={r['recs'][0]['lam']:.1f} pr0={r['recs'][0]['pr']:.2f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
