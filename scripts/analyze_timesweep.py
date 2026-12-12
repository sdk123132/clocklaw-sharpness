"""Time-sweep analysis: causal effect of an ACTUAL lambda change at a given time.

Dose is the achieved ratio lam_after/lam_before (not the nominal alpha, which
does not control the sign at early steps). Effect is grok99/ctl_grok99.

For each intervention time t: fit log(T/T_ctl) ~ log(lam_after/lam_before).
If lambda gates generalization in a late window, the slope should be ~ -1.15
at t=900/1200 and ~0 at t=300.
"""
import glob
import json
import math
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/timesweep"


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
    return dict(a=a, b=b, r2=(1 - ss_res / ss_tot) if ss_tot else float("nan"),
                se=math.sqrt(s2 / sxx), n=n)


ctl, arms = {}, []
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    r = json.load(open(f, encoding="utf-8"))
    key = (r["p"], r["op"], r["seed"])
    if r["t_int"] == 0:
        ctl[key] = r["grok99"]
    else:
        arms.append(r)

print(f"controls={len(ctl)} arms={len(arms)}")
print(f"{'unit':20s} {'ctl':>5s} {'t':>5s} {'a':>5s} {'lam_before':>10s} {'lam_after':>9s} "
      f"{'ratio':>6s} {'grok':>6s} {'T/Tctl':>7s}")
by_t = defaultdict(list)
for r in sorted(arms, key=lambda x: (x["op"], x["p"], x["seed"], x["t_int"], x["alpha"])):
    key = (r["p"], r["op"], r["seed"])
    t0 = ctl.get(key)
    lb, la = r.get("lam_before"), r.get("lam_after")
    if not (t0 and r.get("grok99") and lb and la and lb > 0 and la > 0):
        continue
    rr = la / lb
    ratio_t = r["grok99"] / t0
    by_t[r["t_int"]].append((math.log(rr), math.log(ratio_t), rr))
    print(f"{r['op']}_p{r['p']}_s{r['seed']:<4d} {t0:5d} {r['t_int']:5d} {r['alpha']:5g} "
          f"{lb:10.1f} {la:9.1f} {rr:6.2f} {r['grok99']:6d} {ratio_t:7.2f}")

print()
for t in sorted(by_t):
    xs = [x for x, _, _ in by_t[t]]
    ys = [y for _, y, _ in by_t[t]]
    f = ols(xs, ys)
    if f:
        print(f"t={t}: n={f['n']} slope={f['b']:+.3f} (se {f['se']:.3f}) R2={f['r2']:.3f}")
    else:
        print(f"t={t}: n={len(xs)} (too few)")
print("\nreference: causal gate predicts slope ~ -1.15; no effect: CI contains 0")
