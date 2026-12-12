"""log_basis summary."""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/logbasis"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["p"], r["cond"])].append(r)

order = ["none", "log8", "log32", "rand8", "wrong8"]
print(f"{'cell':10s} " + " ".join(f"{c:>14s}" for c in order))
for p in (97, 113):
    line = f"mul_p{p:<6d} "
    for c in order:
        sub = by.get((p, c), [])
        if not sub:
            line += f"{'--':>14s}"
        else:
            g = med([r["grok99"] for r in sub])
            s = med([r["s_mean"] for r in sub if r["s_mean"] is not None])
            line += f"{g:7.0f}/{s:6.3f} " if s == s else f"{g:7.0f}/  --   "
    print(line)

print("\n(row = median grok99 / median mean|s|)")
for c in order:
    sub = [r for r in rows if r["cond"] == c]
    if sub:
        lams = [r["lam_onset"] for r in sub if r["lam_onset"]]
        print(f"{c:7s} n={len(sub):2d} grok99={med([r['grok99'] for r in sub]):.0f} "
              f"lam@onset={med(lams) if lams else float('nan'):.1f}")
