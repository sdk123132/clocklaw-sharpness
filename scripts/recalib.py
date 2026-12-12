"""Recalibration test: at onset, rescale the trained weights by alpha and re-measure lambda_max.

Purpose (THEORY.md §4.3):
  Across runs we observe lam_onset ~ |W|^q with q ~ -5 (larger weights => flatter).
  But that is a between-run relation. Within ONE trained network, what does
  rescaling do? For a homogeneous network the Hessian scales as alpha^(2k-2)
  (positive exponent). If we measure that positive exponent here, then the
  negative cross-run q is NOT a scale effect: networks trained with larger wd
  really are geometrically sharper at the same weight norm.

Output: results/recalib.jsonl  one record per (run, alpha)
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

from src.data import make_dataset, split_dataset            # noqa: E402
from src.hessian import top_eigenvalue                      # noqa: E402
from src.model import GrokTransformer                       # noqa: E402

OUT = os.path.join(ROOT, "results", "recalib.jsonl")
ALPHAS = [0.70, 0.85, 1.00, 1.15, 1.30]
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
WDS = [0.3, 1.0, 3.0]
SEEDS = [0, 1]
LR = 1e-3
DEV = "cuda"


def train_to_onset(p, op, wd, seed, steps=40000, margin=500):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    model = GrokTransformer(p).to(DEV).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    grok = None
    for step in range(1, steps + 1):
        logits = model(xtr.long())
        loss = torch.nn.functional.cross_entropy(logits, ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                model.eval()
                acc = float((model(xte.long()).argmax(-1) == yte.long()).float().mean())
                model.train()
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + margin:
                break
    return model, xtr, ytr, xte, yte, grok


def wnorm(model):
    tot = 0.0
    for n, prm in model.named_parameters():
        if "weight" in n and "norm" not in n:
            tot += float(prm.detach().double().pow(2).sum())
    return math.sqrt(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, op, wd, seed) for (p, op) in CELLS for wd in WDS for seed in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    print(f"[recalib] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    t0 = time.time()
    with open(OUT, "a", encoding="utf-8") as fh:
        for p, op, wd, seed in tasks:
                if True:
                    model, xtr, ytr, xte, yte, grok = train_to_onset(p, op, wd, seed)
                    if grok is None:
                        rec = dict(p=p, op=op, wd=wd, seed=seed, grok99=None, error="no grok")
                        fh.write(json.dumps(rec) + "\n"); fh.flush()
                        print(f"[skip] {op}_p{p} wd{wd} s{seed}: no grok", flush=True)
                        continue
                    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    for a in ALPHAS:
                        sd = {k: (v * a if v.is_floating_point() else v) for k, v in base.items()}
                        model.load_state_dict(sd)
                        model.eval()
                        lam, _ = top_eigenvalue(model, xtr, ytr)
                        with torch.no_grad():
                            acc = float((model(xte.long()).argmax(-1) == yte.long()).float().mean())
                        rec = dict(p=p, op=op, wd=wd, seed=seed, alpha=a, grok99=grok,
                                   lam=lam, wnorm=wnorm(model), test_acc=acc)
                        fh.write(json.dumps(rec) + "\n"); fh.flush()
                        print(f"[{op}_p{p} wd{wd:g} s{seed}] a={a:.2f} lam={lam:.4g} "
                              f"wn={rec['wnorm']:.3f} acc={acc:.3f}", flush=True)
                    model.load_state_dict(base)
                    del model, base
                    torch.cuda.empty_cache()
    print(f"[recalib done] {time.time()-t0:.0f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
