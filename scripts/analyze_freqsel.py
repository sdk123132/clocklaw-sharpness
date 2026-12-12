"""Frequency-selectivity summary: which imposed component survives?"""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/freqsel"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["p"], r["op"], r["cond"])].append(r)

print(f"{'cell':12s} {'cond':7s} {'n':>2s} {'grok99':>7s} {'mean|s|':>8s}  s_vector (seed0)")
for key in sorted(by, key=lambda k: (k[1], k[0], k[2])):
    p, op, cond = key
    sub = by[key]
    surv = [sum(abs(x) for x in r["s_final"]) / len(r["s_final"]) for r in sub]
    s0 = next((r["s_final"] for r in sub if r["seed"] == 0), sub[0]["s_final"])
    print(f"{op}_p{p:<8d} {cond:7s} {len(sub):2d} {med([r['grok99'] for r in sub]):7.0f} "
          f"{med(surv):8.3f}  {[round(x, 3) for x in s0]}")

print("\nby condition, averaged over cells:")
for cond in ("k1", "k2", "k3", "k4", "all", "random"):
    sub = [r for r in rows if r["cond"] == cond]
    if not sub:
        continue
    surv = [sum(abs(x) for x in r["s_final"]) / len(r["s_final"]) for r in sub]
    print(f"  {cond:7s} n={len(sub):2d} median|s|={med(surv):.3f} "
          f"median grok99={med([r['grok99'] for r in sub]):.0f}")
