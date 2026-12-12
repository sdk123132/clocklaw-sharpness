"""freq32 summary: does capacity rescue the true basis?"""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/freq32"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["p"], r["op"], r["cond"])].append(r)

print(f"{'cell':13s} {'cond':9s} {'n':>2s} {'grok99':>7s} {'mean|s|':>8s} {'lam@onset':>10s}")
for key in sorted(by, key=lambda k: (k[1], k[0], k[2])):
    p, op, cond = key
    sub = by[key]
    lam = med([r["lam_onset"] for r in sub])
    print(f"{op}_p{p:<9d} {cond:9s} {len(sub):2d} {med([r['grok99'] for r in sub]):7.0f} "
          f"{med([r['s_mean'] for r in sub]):8.3f} {lam:10.1f}")

print("\nby condition across cells:")
for cond in ("all8", "all32", "random8", "random32"):
    sub = [r for r in rows if r["cond"] == cond]
    if sub:
        print(f"  {cond:9s} n={len(sub):2d} median|s|={med([r['s_mean'] for r in sub]):.3f} "
              f"median grok99={med([r['grok99'] for r in sub]):.0f}")
