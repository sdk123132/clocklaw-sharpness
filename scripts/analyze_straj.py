"""When do s-trajectories diverge? Early-warning analysis."""
import glob
import json
import math
import os

D = "/home/debian/clocklaw/results/straj"
CHECK = [40, 80, 120, 200, 300, 400]

runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(runs)}")
print(f"{'run':26s} {'T':>5s} " + " ".join(f"s@{c:<4d}" for c in CHECK) + "  s_end")
for r in sorted(runs, key=lambda x: (x["op"], x["p"], x["seed"])):
    traj = dict((int(k), v) for k, v in r["traj"])
    row = " ".join(f"{traj.get(c, float('nan')):7.3f}" for c in CHECK)
    tag = f"{r['op']}_p{r['p']}_s{r['seed']}"
    print(f"{tag:26s} {str(r['grok99']):>5s} {row}  {r['s_end']:.3f}")

# correlation of s at each checkpoint with log T
print("\ncorrelation with log T (n=%d):" % len(runs))
for c in CHECK + ["end"]:
    xs, ys = [], []
    for r in runs:
        if not r.get("grok99"):
            continue
        v = r["s_end"] if c == "end" else dict((int(k), v) for k, v in r["traj"]).get(c)
        if v is None:
            continue
        xs.append(v)
        ys.append(math.log(r["grok99"]))
    n = len(xs)
    if n < 4:
        continue
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx else float("nan")
    pred = [my + b * (x - mx) for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, pred))
    ss_tot = sum((y - my) ** 2 for y in ys)
    print(f"  s@{c}: slope={b:+.2f}  R2={1 - ss_res / ss_tot:.3f}  n={n}")
