"""Fourier-seeding analysis: does imposing the solution basis move the onset?

Dose = initial participation ratio pr0 (achieved structure), outcome = grok99.
"""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/fourseed"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


rows = []
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    r = json.load(open(f, encoding="utf-8"))
    if r.get("recs"):
        r["pr0"] = r["recs"][0]["pr"]
        r["lam0"] = r["recs"][0]["lam"]
        rows.append(r)

print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["p"], r["op"], r["eps"])].append(r)

print(f"{'cell':14s} {'eps':>5s} {'n':>2s} {'pr0':>6s} {'lam0':>7s} {'grok99(med)':>11s}  groks")
for key in sorted(by):
    p, op, eps = key
    sub = by[key]
    g = [r["grok99"] for r in sub]
    print(f"{op}_p{p:<9d} {eps:5g} {len(sub):2d} {med([r['pr0'] for r in sub]):6.2f} "
          f"{med([r['lam0'] for r in sub]):7.1f} {med(g):11.0f}  {sorted(x if x else -1 for x in g)}")

# dose-response: onset vs pr0 across all runs (excluding eps=0 to isolate dose)
print()
for op in sorted({r["op"] for r in rows}):
    for p in sorted({r["p"] for r in rows}):
        sub = [r for r in rows if r["op"] == op and r["p"] == p]
        if not sub:
            continue
        base = med([r["grok99"] for r in sub if r["eps"] == 0])
        strong = [r["grok99"] for r in sub if r["pr0"] < 20]
        if base and strong:
            print(f"{op}_p{p}: control={base:.0f}  strong-seed median={med(strong):.0f} "
                  f"(n={len(strong)})  ratio={med(strong)/base:.2f}x")
