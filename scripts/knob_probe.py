"""Knob probe: which function-preserving reparametrisation actually moves lambda_max?

Candidate knobs (all applied to a trained network):
  A global   : every parameter * alpha            (function NOT preserved)
  B emb      : token embedding * alpha            (LayerNorm should cancel it)
  C balanced : emb * alpha, head * (1/alpha)      (logits preserved to first order)
  D block    : all encoder linears * alpha, head * (1/alpha)

For each knob and alpha we report lambda_max, test accuracy and ||W||.
The knob that keeps accuracy ~1.0 while producing a wide lambda range is the
instrument for the intervention experiment (lambda-clamp).
"""
import json
import math
import os
import sys

import torch

ROOT = "/home/debian/clocklaw"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from src.data import make_dataset, split_dataset   # noqa: E402
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "knob_probe.jsonl")
ALPHAS = [0.7, 0.85, 1.0, 1.2, 1.4]
CASES = [(97, "add", 1.0, 0), (97, "mul", 1.0, 0), (113, "add", 1.0, 1)]


def train(p, op, wd, seed, steps=6000):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    for s in range(1, steps + 1):
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m, xtr, ytr, xte, yte


def wnorm(m):
    tot = 0.0
    for n, prm in m.named_parameters():
        if "weight" in n and "norm" not in n:
            tot += float(prm.detach().double().pow(2).sum())
    return math.sqrt(tot)


def acc(m, x, y):
    m.eval()
    with torch.no_grad():
        a = float((m(x.long()).argmax(-1) == y.long()).float().mean())
    m.train()
    return a


def apply_knob(m, base, knob, a):
    sd = {k: v.clone() for k, v in base.items()}
    if knob == "global":
        sd = {k: (v * a if v.is_floating_point() else v) for k, v in sd.items()}
    elif knob == "emb":
        sd["emb.weight"] = sd["emb.weight"] * a
    elif knob == "balanced":
        sd["emb.weight"] = sd["emb.weight"] * a
        sd["head.weight"] = sd["head.weight"] / a
    elif knob == "block":
        for k in list(sd):
            if k.startswith("encoder") and k.endswith("weight"):
                sd[k] = sd[k] * a
        sd["head.weight"] = sd["head.weight"] / a
    m.load_state_dict(sd)


def main():
    with open(OUT, "w", encoding="utf-8") as fh:
        for p, op, wd, seed in CASES:
            m, xtr, ytr, xte, yte = train(p, op, wd, seed)
            base = {k: v.detach().clone() for k, v in m.state_dict().items()}
            a0 = acc(m, xte, yte)
            print(f"\n=== {op}_p{p} wd{wd} s{seed}  acc={a0:.3f} wn={wnorm(m):.2f}", flush=True)
            for knob in ("global", "emb", "balanced", "block"):
                row = []
                for a in ALPHAS:
                    apply_knob(m, base, knob, a)
                    lam, _ = top_eigenvalue(m, xtr, ytr)
                    a1 = acc(m, xte, yte)
                    rec = dict(p=p, op=op, wd=wd, seed=seed, knob=knob, alpha=a,
                               lam=lam, acc=a1, wnorm=wnorm(m))
                    fh.write(json.dumps(rec) + "\n")
                    row.append(f"a={a:.2f}: lam={lam:7.2f} acc={a1:.2f}")
                print(f"  {knob:9s} " + " | ".join(row), flush=True)
            m.load_state_dict(base)
            del m, base
            torch.cuda.empty_cache()
    print(f"\n[knob done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
