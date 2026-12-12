"""Continuous lambda clamp v2 — optimizer-equivariant reparameterisation.

v1 failure (observed): every clamp rebuilt the optimizer, zeroing Adam moments
400 times per run. All arms (c=0.25 … c=4) then failed to grok, i.e. the effect
was the instrument, not lambda. v2 fixes that.

Mechanism now:
  params *= s   ->   exp_avg *= s , exp_avg_sq *= s^2     (Adam equivariance)
  weight_decay per group adjusted to wd/s and wd*s so the decay force is unchanged
  optimizer object is created once and never rebuilt

The c=1.0 arm is a sham: it runs the identical code path with target = natural
lambda, so its grok time must match the control (instrument-neutrality gate).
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
from src.hessian import top_eigenvalue             # noqa: E402
from src.model import GrokTransformer              # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "clampc")
CELLS = [(97, "add", 1.0), (97, "mul", 1.0), (113, "add", 1.0),
         (97, "add", 0.3), (97, "add", 3.0)]
SEEDS = [0, 1, 2]
CS = [1.0, 0.25, 0.5, 2.0, 4.0]
LR = 1e-3
MAX_STEPS = 30000
CLAMP_EVERY = 100
SPEC_EVERY = 200
MARGIN = 1500
P_LOCAL = 4.9


def build_opt(model, wd):
    other = []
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


def rescale_params(m, a):
    """emb *= a, head /= a  (function-preserving under LayerNorm)."""
    with torch.no_grad():
        m.emb.weight.mul_(a)
        m.head.weight.div_(a)


def transform_moments(m, opt, a, wd):
    """Apply the Adam-equivalent transform for a param rescale by a."""
    pairs = [(m.emb.weight, a), (m.head.weight, 1.0 / a)]
    for prm, s in pairs:
        st = opt.state.get(prm)
        if st and "exp_avg" in st:
            st["exp_avg"].mul_(s)
            st["exp_avg_sq"].mul_(s * s)
    for g in opt.param_groups:
        if len(g["params"]) == 1 and g["params"][0] is m.emb.weight:
            g["weight_decay"] = wd / a
        elif len(g["params"]) == 1 and g["params"][0] is m.head.weight:
            g["weight_decay"] = wd * a


def hit_target(m, xtr, ytr, target):
    """Secant search: rescale params until lambda ~ target. Returns cumulative a."""
    cur, _ = top_eigenvalue(m, xtr, ytr)
    if cur <= 0 or target <= 0:
        return 1.0
    a_total = 1.0
    step = min(max((target / cur) ** (1.0 / P_LOCAL), 0.5), 2.0)
    rescale_params(m, step)
    a_total *= step
    for _ in range(2):
        new, _ = top_eigenvalue(m, xtr, ytr)
        if new <= 0 or abs(math.log(new / target)) < 0.15:
            break
        step = min(max((target / new) ** (1.0 / P_LOCAL), 0.7), 1.4)
        rescale_params(m, step)
        a_total *= step
    return a_total


def train_control(p, op, wd, seed):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    opt = build_opt(m, wd)
    lam_t, grok = {}, None
    for step in range(1, MAX_STEPS + 1):
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % CLAMP_EVERY == 0:
            lam, _ = top_eigenvalue(m, xtr, ytr)
            lam_t[step] = lam
        if step % SPEC_EVERY == 0:
            m.eval()
            with torch.no_grad():
                acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
            m.train()
            if acc >= 0.99 and grok is None:
                grok = step
            if grok is not None and step >= grok + MARGIN:
                break
    return lam_t, grok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    units = [(p, op, wd, s) for (p, op, wd) in CELLS for s in SEEDS]
    units = [u for i, u in enumerate(units) if i % args.nshards == args.shard]
    os.makedirs(OUT, exist_ok=True)
    print(f"[clampc2] shard {args.shard}/{args.nshards}: {len(units)} units", flush=True)

    for p, op, wd, seed in units:
        tag = f"{op}_p{p}_wd{wd:g}_s{seed}"
        ctl_path = os.path.join(OUT, f"{tag}_ctl.json")
        if not os.path.exists(ctl_path):
            t0 = time.time()
            lam_t, grok = train_control(p, op, wd, seed)
            json.dump(dict(p=p, op=op, wd=wd, seed=seed, grok99=grok,
                           lam={str(k): v for k, v in lam_t.items()}),
                      open(ctl_path, "w", encoding="utf-8"))
            print(f"[ctl] {tag}: grok99={grok} ({time.time()-t0:.0f}s)", flush=True)
        ctl = json.load(open(ctl_path, encoding="utf-8"))
        if not ctl.get("grok99"):
            print(f"[skip arms] {tag}: control did not grok", flush=True)
            continue
        schedule = {int(k): v for k, v in ctl["lam"].items()}

        for c in CS:
            out_path = os.path.join(OUT, f"{tag}_c{c:g}.json")
            if os.path.exists(out_path):
                print(f"[skip] {tag} c={c}", flush=True)
                continue
            t0 = time.time()
            torch.manual_seed(seed)
            X, Y = make_dataset(p, DEV, op)
            xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
            m = GrokTransformer(p).to(DEV).train()
            opt = build_opt(m, wd)
            grok, applied = None, []
            for step in range(1, MAX_STEPS + 1):
                loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % CLAMP_EVERY == 0 and step in schedule:
                    a = hit_target(m, xtr, ytr, c * schedule[step])
                    transform_moments(m, opt, a, wd)
                    applied.append((step, a))
                if step % SPEC_EVERY == 0:
                    m.eval()
                    with torch.no_grad():
                        acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
                    m.train()
                    if acc >= 0.99 and grok is None:
                        grok = step
                    if grok is not None and step >= grok + MARGIN:
                        break
            alphas = sorted(a for _, a in applied)
            json.dump(dict(p=p, op=op, wd=wd, seed=seed, c=c, grok99=grok,
                           ctl_grok99=ctl["grok99"], n_clamps=len(applied),
                           alpha_median=alphas[len(alphas) // 2] if alphas else None,
                           alpha_min=alphas[0] if alphas else None,
                           alpha_max=alphas[-1] if alphas else None),
                      open(out_path, "w", encoding="utf-8"))
            print(f"[arm] {tag} c={c:g}: grok99={grok} (ctl {ctl['grok99']}) "
                  f"a_med={alphas[len(alphas)//2] if alphas else None} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
