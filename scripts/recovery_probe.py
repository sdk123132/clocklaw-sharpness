"""Recovery probe: after a one-shot balanced rescaling, how fast does lambda drift back?

If lambda snaps back within ~100 steps, a single intervention is useless and the
clamp must be applied continuously; if it persists for hundreds of steps, a
one-shot intervention is a valid causal treatment.

Runs: (add_p97, mul_p97) x alpha in {0.7, 1.4} x seed 0.
Trains 3000 steps, intervenes once, then tracks lambda every 100 steps for 1200.
"""
import json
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
OUT = os.path.join(ROOT, "results", "recovery_probe.jsonl")
CASES = [(97, "add", 1.0, 0), (97, "mul", 1.0, 0)]
ALPHAS = [0.7, 1.4]
PRE = 3000
POST = 1500
EVERY = 100


def main():
    with open(OUT, "w", encoding="utf-8") as fh:
        for p, op, wd, seed in CASES:
            torch.manual_seed(seed)
            X, Y = make_dataset(p, DEV, op)
            xtr, ytr, xte, yte = split_dataset(X, Y, 0.5, seed)
            m = GrokTransformer(p).to(DEV).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
            for s in range(1, PRE + 1):
                loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

            base = {k: v.detach().clone() for k, v in m.state_dict().items()}
            lam0, _ = top_eigenvalue(m, xtr, ytr)
            print(f"\n=== {op}_p{p} step{PRE} lam0={lam0:.2f}", flush=True)

            for a in [1.0] + ALPHAS:
                m.load_state_dict(base)
                sd = {k: v.clone() for k, v in base.items()}
                sd["emb.weight"] = sd["emb.weight"] * a
                sd["head.weight"] = sd["head.weight"] / a
                m.load_state_dict(sd)
                lam_i, _ = top_eigenvalue(m, xtr, ytr)
                # one optimizer step so AdamW sees the rescaled params
                for _ in range(1):
                    loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                traj = []
                for k in range(1, POST // EVERY + 1):
                    for _ in range(EVERY - 1 if k == 1 else EVERY):
                        loss = torch.nn.functional.cross_entropy(m(xtr.long()), ytr.long())
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    lam, _ = top_eigenvalue(m, xtr, ytr)
                    m.eval()
                    with torch.no_grad():
                        acc = float((m(xte.long()).argmax(-1) == yte.long()).float().mean())
                    m.train()
                    traj.append((k * EVERY, lam, acc))
                    fh.write(json.dumps(dict(p=p, op=op, wd=wd, seed=seed, alpha=a,
                                             step=k * EVERY, lam=lam, acc=acc)) + "\n")
                fh.flush()
                ratio = traj[-1][1] / lam0 if lam0 else float("nan")
                print(f"  a={a:.1f}: lam_after={lam_i:8.2f}  "
                      + " ".join(f"{st}:{lm:7.1f}" for st, lm, _ in traj[:6])
                      + f"  ... end/start={ratio:.2f}", flush=True)
                # 重置优化器状态，避免不同臂互相污染
                m.load_state_dict(base)
                opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
            del m, base
            torch.cuda.empty_cache()
    print(f"\n[recovery done] -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
