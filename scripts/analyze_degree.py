import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/degree"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

files = sorted(glob.glob(os.path.join(D, "*.json")))
rows = [json.load(open(f, encoding="utf-8")) for f in files]
print(f"runs: {len(rows)}")
by = defaultdict(list)
for r in rows:
    by[(r["k"], r["cond"])].append(r)

print(f"{'k':>2s} {'none':>14s} {'bitbasis':>14s} {'ratio':>7s} {'s_bit':>6s}")
for k in sorted({r["k"] for r in rows}):
    a = [r["grok99"] for r in by.get((k, "none"), [])]
    b = [r["grok99"] for r in by.get((k, "bitbasis"), [])]
    s = med([r["s_mean"] for r in by.get((k, "bitbasis"), []) if r.get("s_mean")])
    ma, mb = med(a), med(b)
    ratio = (mb / ma) if (ma and mb) else None
    print(f"{k:2d} {str(a):>14s} {str(b):>14s} "
          f"{(f'{ratio:.2f}' if ratio else '--'):>7s} {(f'{s:.3f}' if s else '--'):>6s}")
