"""Clamp analysis: does onset time respond to the lambda intervention?

Reads results/clamp/*.json, reports per (cell, alpha): median grok99,
median lambda at the intervention step, and fits log T ~ log lambda_init.
"""
import glob
import json
import math
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/clamp"


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def ols(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    s2 = ss_res / max(n - 2, 1)
    se = math.sqrt(s2 / sxx)
    return dict(a=a, b=b, r2=(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"), se=se, n=n)


rows = []
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    try:
        r = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if r.get("grok99") and r.get("lam_intervene"):
        rows.append(r)

print(f"runs: {len(rows)}")
cells = sorted({(r["p"], r["op"]) for r in rows})
alphas = sorted({r["alpha"] for r in rows})

print(f"\n{'cell':12s} " + " ".join(f"a={a:<5g}" for a in alphas) + "   (median grok99 / median lam@300)")
for p, op in cells:
    line = f"{op}_p{p:<8d} "
    for a in alphas:
        sub = [r for r in rows if r["p"] == p and r["op"] == op and r["alpha"] == a]
        line += f"{med([r['grok99'] for r in sub]):6.0f}/{med([r['lam_intervene'] for r in sub]):8.1f} "
    print(line)

xs, ys = [], []
for r in rows:
    if r["grok99"] and r["lam_intervene"] and r["lam_intervene"] > 0:
        xs.append(math.log(r["lam_intervene"]))
        ys.append(math.log(r["grok99"]))
f = ols(xs, ys)
if f:
    print(f"\npooled fit log T = {f['a']:+.3f} + {f['b']:+.3f} log lam@300 "
          f"(se {f['se']:.3f}, R2={f['r2']:.3f}, n={f['n']})")
    print("prediction if lambda is causal: slope in [-1.6, -0.8]")
    print("prediction if lambda is epiphenomenal: slope CI contains 0")

for p, op in cells:
    for a in alphas:
        sub = [r for r in rows if r["p"] == p and r["op"] == op and r["alpha"] == a]
        if not sub:
            continue
        g = [r["grok99"] for r in sub if r["grok99"]]
        print(f"  {op}_p{p} a={a:g}: n={len(sub)} grok99={g} "
              f"lamOnset={[round(r['lam_onset'], 1) if r['lam_onset'] else None for r in sub]}")
