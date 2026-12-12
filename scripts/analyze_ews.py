"""EWS analysis: do variance / lag-1 autocorrelation of lambda rise before onset?

For each run: detrend lambda inside sliding windows of W=10 samples (200 steps),
compute residual variance and lag-1 autocorrelation.
Compare the window just before onset with an early baseline window.
"""
import glob
import json
import math
import os

D = "/home/debian/clocklaw/results/ews"
W = 10


def stats(vals):
    n = len(vals)
    if n < 4:
        return float("nan"), float("nan")
    xs = list(range(n))
    mx, my = sum(xs) / n, sum(vals) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / sxx if sxx else 0.0
    res = [y - (my + b * (x - mx)) for x, y in zip(xs, vals)]
    var = sum(r * r for r in res) / (n - 2)
    num = sum(res[i] * res[i - 1] for i in range(1, n))
    den = sum(r * r for r in res)
    ac1 = num / den if den > 0 else float("nan")
    return var, ac1


rows = []
print(f"{'run':26s} {'T':>5s} {'var_early':>10s} {'var_pre':>9s} {'ratio':>6s} "
      f"{'ac1_early':>10s} {'ac1_pre':>8s}")
for f in sorted(glob.glob(os.path.join(D, "*.json"))):
    r = json.load(open(f, encoding="utf-8"))
    recs = r["recs"]
    T = r["grok99"]
    if not T:
        continue
    lams = [q["lam"] for q in recs]
    steps = [q["step"] for q in recs]
    i_on = next((i for i, q in enumerate(recs) if q["acc"] >= 0.99), None)
    if i_on is None or i_on < W * 2:
        continue
    early = lams[max(0, 5):5 + W]
    pre = lams[max(0, i_on - W):i_on]
    v_e, a_e = stats(early)
    v_p, a_p = stats(pre)
    ratio = v_p / v_e if v_e and v_e == v_e and v_e > 0 else float("nan")
    tag = os.path.basename(f)[:-5]
    print(f"{tag:26s} {T:5d} {v_e:10.3g} {v_p:9.3g} {ratio:6.2f} {a_e:10.2f} {a_p:8.2f}")
    rows.append(dict(tag=tag, T=T, var_e=v_e, var_p=v_p, ratio=ratio, ac_e=a_e, ac_p=a_p))

if rows:
    ratios = sorted(x["ratio"] for x in rows if x["ratio"] == x["ratio"])
    n = len(ratios)
    med = ratios[n // 2] if n % 2 else 0.5 * (ratios[n // 2 - 1] + ratios[n // 2])
    print(f"\nn={n}  median var ratio (pre/early) = {med:.2f}")
    print(f"  ratio>1 in {sum(1 for x in ratios if x > 1)}/{n} runs")
    acs = [(x["ac_e"], x["ac_p"]) for x in rows if x["ac_e"] == x["ac_e"] and x["ac_p"] == x["ac_p"]]
    if acs:
        print(f"  median ac1 early={sorted(a for a, _ in acs)[len(acs)//2]:.2f} "
              f"pre={sorted(b for _, b in acs)[len(acs)//2]:.2f}")
