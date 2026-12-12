"""Continuous-clamp analysis: paired onset shift vs clamp factor c.

ratio r = grok99(arm) / grok99(control) on the same (cell, seed).
If lambda gates generalization, log r should fall with log c, slope ~ -1/0.87.
"""
import glob
import json
import math
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/clampc"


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
    return dict(a=a, b=b, r2=(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
                se=math.sqrt(s2 / sxx), n=n)


units = defaultdict(dict)
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    r = json.load(open(f, encoding="utf-8"))
    key = (r["p"], r["op"], r["wd"], r["seed"])
    if "c" in r:
        units[key][r["c"]] = r
    else:
        units[key]["ctl"] = r

pairs = defaultdict(list)   # c -> list of (log c, log ratio)
alphas = defaultdict(list)
print(f"{'unit':28s} {'ctl':>6s} " + " ".join(f"{'c='+str(c):>9s}" for c in (0.25, 0.5, 2.0, 4.0)))
for key in sorted(units):
    u = units[key]
    if "ctl" not in u or not u["ctl"].get("grok99"):
        continue
    t0 = u["ctl"]["grok99"]
    row = f"{key[1]}_p{key[0]}_wd{key[2]:g}_s{key[3]:<3d} {t0:6d} "
    for c in (0.25, 0.5, 2.0, 4.0):
        arm = u.get(c)
        if arm and arm.get("grok99"):
            row += f"{arm['grok99']:9d} "
            pairs[c].append((math.log(c), math.log(arm["grok99"] / t0)))
            if arm.get("alpha_median"):
                alphas[c].append(arm["alpha_median"])
        else:
            row += f"{'--':>9s} "
    print(row)

print()
xs, ys = [], []
for c in (0.25, 0.5, 2.0, 4.0):
    if pairs[c]:
        print(f"c={c:g}: n={len(pairs[c])} median ratio={math.exp(med([y for _, y in pairs[c]])):.3f} "
              f"median alpha={med(alphas[c]):.2f}")
        xs += [x for x, _ in pairs[c]]
        ys += [y for _, y in pairs[c]]
f = ols(xs, ys)
if f:
    print(f"\npooled: log(T/Tctl) = {f['a']:+.3f} + {f['b']:+.3f} log c "
          f"(se {f['se']:.3f}, R2={f['r2']:.3f}, n={f['n']})")
    print("gate prediction if lambda gates onset: slope ~ -1.15; null: CI contains 0")
