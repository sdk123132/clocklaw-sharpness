"""Timing sweep: WHEN (if ever) does lambda matter for generalization?

One-shot, function-preserving reparameterisation applied at t_int, with the
optimizer-equivariant transform (moments scaled, decay compensated, optimizer
never rebuilt). No feedback loop -> no target chasing.

Grid: 3 cells x 3 seeds x t_int in {300,600,900,1200} x alpha in {0.7,1.4}
      (+ one untreated control per unit)  = 9 units x 9 runs = 81 runs

Question: does the effect of a lambda change grow as the intervention moves
closer to onset? If lambda gates generalization in a critical window, the
effect should be ~0 at t=300 (already measured) and strong at t=900/1200.

Usage: python scripts/time_sweep.py --shard i --nshards 6
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from src.data import make_dataset, split_dataset   # noqa: E402
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "timesweep")
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
SEEDS = [0, 1, 2]
TINTS = [300, 600, 900, 1200]
ALPHAS = [0.7, 1.4]
WD = 1.0
LR = 1e-3
MAX_STEPS = 30000
SPEC_EVERY = 200
MARGIN = 1500


def build_opt(model, wd):
    other, emb, head = [], None, None
    for n, prm in model.named_parameters():
        if n == "emb.weight":
            emb = prm
        elif n == "head.weight":
            head = prm
        else:
            other.append(prm)
    return torch.optim.AdamW(
        [{"params": other, "weight_decay": wd},
         {"params": [emb], "weight_decay": wd},
         {"params": [head], "weight_decay": wd}], lr=LR)


def rescale_once(m, opt, a, wd):
    """emb *= a, head /= a with Adam-equivariant moments; decay force unchanged."""
    with torch.no_grad():
        m.emb.weight.mul_(a)
        m.head.weight.div_(a)
    for prm, s in ((m.emb.weight, a), (m.head.weight, 1.0 / a)):
        st = opt.state.get(prm)
        if st and "exp_avg" in st:
            st["exp_avg"].mul_(s)
            st["exp_avg_sq"].mul_(s * s)
    for g in opt.param_groups:
        if len(g["params"]) == 1 and g["params"][0] is m.emb.weight:
            g["weight_decay"] = wd / a
        elif len(g["params"]) == 1 and g["params"][0] is m.head.weight:
            g["weight_decay"] = wd * a


def run(p, op, seed, t_int, a):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    opt = build_opt(m, WD)
    grok, lam_before, lam_after = None, None, None
    for step in range(1, MAX_STEPS + 1):
        if t_int and step == t_int:
            lam_before, _ = top_eigenvalue(m, xtr, ytr)
            rescale_once(m, opt, a, WD)
            lam_after, _ = top_eigenvalue(m, xtr, ytr)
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
            if grok is not None and step >= grok + MARGIN:
                break
    return dict(p=p, op=op, seed=seed, t_int=t_int or 0, alpha=a, grok99=grok,
                lam_before=lam_before, lam_after=lam_after)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    units = [(p, op, s) for (p, op) in CELLS for s in SEEDS]
    units = [u for i, u in enumerate(units) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[timesweep] shard {args.shard}/{args.nshards}: {len(units)} units", flush=True)

    for p, op, seed in units:
        tag = f"{op}_p{p}_s{seed}"
        ctl_path = os.path.join(OUT, f"{tag}_ctl.json")
        if not os.path.exists(ctl_path):
            r = run(p, op, seed, 0, 1.0)
            json.dump(r, open(ctl_path, "w", encoding="utf-8"))
            print(f"[ctl] {tag}: grok99={r['grok99']}", flush=True)
        for t in TINTS:
            for a in ALPHAS:
                path = os.path.join(OUT, f"{tag}_t{t}_a{a:g}.json")
                if os.path.exists(path):
                    print(f"[skip] {tag} t={t} a={a}", flush=True)
                    continue
                t0 = time.time()
                r = run(p, op, seed, t, a)
                json.dump(r, open(path, "w", encoding="utf-8"))
                print(f"[run] {tag} t={t} a={a}: grok99={r['grok99']} "
                      f"lam {r['lam_before']:.1f}->{r['lam_after']:.1f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
