"""Lambda-clamp causal test.

Treatment: at step INTERVENE, apply a *function-preserving* balanced rescaling
(emb *= a, head /= a) and compensate weight decay per group (wd/α for emb,
wd*α for head) so the decay force is unchanged. Only lambda_max is moved.

Arms: alpha in {0.70, 0.85, 1.00, 1.15, 1.40}; alpha=1.0 is the sham (code path
identical, no change).

Outcome: grok99 step; lambda at onset; acc trajectory.

Prediction (from the fitted law T ~ lam^{-1/0.87}):
  if lambda is causal, onset time scales as lam^{-1.15}:
  alpha=0.70 (lambda ~5x lower) -> onset ~5.6x later
  alpha=1.40 (lambda ~0.7x)     -> onset ~1.4x later
If onset does not move with alpha, lambda is an epiphenomenon.

Usage: python scripts/lambda_clamp.py --shard i --nshards 6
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
OUTDIR = os.path.join(ROOT, "results", "clamp")
CELLS = [(97, "add"), (97, "mul"), (113, "add")]
ALPHAS = [0.70, 0.85, 1.00, 1.15, 1.40]
SEEDS = [0, 1, 2]
WD = 1.0
LR = 1e-3
INTERVENE = 300
MAX_STEPS = 40000
SPEC_EVERY = 200
MARGIN = 1500


def build_opt(model, a):
    groups = []
    other = []
    for n, prm in model.named_parameters():
        if n == "emb.weight":
            groups.append({"params": [prm], "weight_decay": WD / a})
        elif n == "head.weight":
            groups.append({"params": [prm], "weight_decay": WD * a})
        else:
            other.append(prm)
    groups.insert(0, {"params": other, "weight_decay": WD})
    return torch.optim.AdamW(groups, lr=LR)


def run(p, op, a, seed):
    torch.manual_seed(seed)
    X, Y = make_dataset(p, DEV, op)
    xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
    m = GrokTransformer(p).to(DEV).train()
    opt = build_opt(m, 1.0)

    recs, grok99 = [], None
    for step in range(1, MAX_STEPS + 1):
        if step == INTERVENE:
            sd = m.state_dict()
            sd["emb.weight"] = sd["emb.weight"] * a
            sd["head.weight"] = sd["head.weight"] / a
            m.load_state_dict(sd)
            opt = build_opt(m, a)          # decay compensated
        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % SPEC_EVERY == 0 or step == INTERVENE:
            m.eval()
            with torch.no_grad():
                acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
            m.train()
            lam, _ = top_eigenvalue(m, xtr, ytr)
            recs.append(dict(step=step, lam=lam, acc=acc))
            if acc >= 0.99 and grok99 is None:
                grok99 = step
            if grok99 is not None and step >= grok99 + MARGIN:
                break

    out = dict(p=p, op=op, alpha=a, seed=seed, grok99=grok99,
               lam_intervene=next((r["lam"] for r in recs if r["step"] == INTERVENE), None),
               lam_onset=next((r["lam"] for r in recs if r["acc"] >= 0.90), None),
               n_records=len(recs), recs=recs[-40:])
    os.makedirs(OUTDIR, exist_ok=True)
    name = f"{op}_p{p}_a{a:g}_s{seed}"
    with open(os.path.join(OUTDIR, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    return out, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(p, op, a, s) for (p, op) in CELLS for a in ALPHAS for s in SEEDS]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    print(f"[clamp] shard {args.shard}/{args.nshards}: {len(tasks)} runs", flush=True)

    for p, op, a, s in tasks:
        t0 = time.time()
        name = f"{op}_p{p}_a{a:g}_s{s}"
        if os.path.exists(os.path.join(OUTDIR, name + ".json")):
            print(f"[skip] {name}", flush=True)
            continue
        try:
            out, _ = run(p, op, a, s)
            print(f"[done] {name}: grok99={out['grok99']} "
                  f"lam@300={out['lam_intervene']:.2f} lam@onset={out['lam_onset']} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {name}: {type(exc).__name__}: {str(exc)[:150]}", flush=True)
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
