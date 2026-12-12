"""Recalibration analysis v2.

Only alpha points with test_acc >= ACC_MIN are used for the exponent fit:
outside that band the network's function is destroyed by rescaling, so lambda
there is not a property of the same solution.

Prints, per run: exponent over the kept band, accuracy at each alpha.
"""
import json
import math
from collections import defaultdict

SRC = "/home/debian/clocklaw/results/recalib.jsonl"
ACC_MIN = 0.98


def ols(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return dict(a=a, b=b, r2=(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"))


runs = defaultdict(list)
for line in open(SRC, encoding="utf-8"):
    r = json.loads(line)
    if "alpha" in r:
        runs[(r["p"], r["op"], r["wd"], r["seed"])].append(r)

print(f"runs: {len(runs)}   keep-band: test_acc >= {ACC_MIN}")
print(f"{'run':26s} {'acc by alpha (0.70/0.85/1.00/1.15/1.30)':46s} {'p':>6s} {'R2':>5s} {'n':>2s}")
ps = []
for key in sorted(runs):
    p, op, wd, seed = key
    recs = sorted(runs[key], key=lambda r: r["alpha"])
    accs = " ".join(f"{r['test_acc']:.2f}" for r in recs)
    keep = [r for r in recs if r["test_acc"] >= ACC_MIN and r["lam"] > 0]
    f = ols([math.log(r["alpha"]) for r in keep], [math.log(r["lam"]) for r in keep])
    if f and len(keep) >= 3:
        ps.append(f["b"])
        print(f"{op}_p{p}_wd{wd:g}_s{seed:<6d} {accs:46s} {f['b']:+6.2f} {f['r2']:5.2f} {len(keep):2d}")
    else:
        print(f"{op}_p{p}_wd{wd:g}_s{seed:<6d} {accs:46s}   n/a (keep={len(keep)})")

if ps:
    ps.sort()
    med = ps[len(ps) // 2]
    print(f"\nwithin-network exponent p (kept band): median={med:+.2f} "
          f"range=[{min(ps):+.2f},{max(ps):+.2f}] n={len(ps)}")
    print("across-run q (lam ~ wnorm, main grid): -3.37 overall, per-cell -4.5..-5.2")
