"""mul_probe summary: amplitude/bandwidth dose-response for the log basis."""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/mulprobe"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["p"], r["kind"], r["eps"])].append(r)

print(f"{'cell':10s} {'kind':6s} {'eps':>4s} {'n':>2s} {'grok99':>7s} {'|s|':>6s} {'kept':>5s}  runs")
for key in sorted(by):
    p, kind, eps = key
    sub = by[key]
    print(f"mul_p{p:<6d} {kind:6s} {eps:4g} {len(sub):2d} {med([r['grok99'] for r in sub]):7.0f} "
          f"{med([r['s_mean'] for r in sub]):6.3f} {med([r['s_frac_kept'] for r in sub]):5.2f}  "
          f"{[r['grok99'] for r in sub]}")

print("\ncontrol references (RESULTS_09): mul_p113 none=1200, mul_p151 none=1000, mul_p199 none=1200")
