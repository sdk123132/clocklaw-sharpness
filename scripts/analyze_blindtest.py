"""Blind-test analysis: check the pre-registered predictions (PREREG_04)."""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/blindtest"
PRED = json.load(open("/home/debian/clocklaw/results/predict.json", encoding="utf-8"))


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])

rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, "*.json")))]
print(f"runs: {len(rows)}\n")
by = defaultdict(list)
for r in rows:
    by[(r["op"], r["p"], r["cond"])].append(r)

cells = sorted({(r["op"], r["p"]) for r in rows})
ok_order = 0
print(f"{'cell':12s} {'none':>6s} {'rand32':>7s} {'fourier8':>9s} {'log32':>7s}   actual order / predicted")
for op, p in cells:
    vals = {}
    for c in ("none", "random32", "fourier8", "log32"):
        sub = by.get((op, p, c), [])
        vals[c] = med([r["grok99"] for r in sub]) if sub else float("nan")
    order = sorted([c for c in vals if c != "none" and vals[c] == vals[c]], key=lambda c: vals[c])
    key = f"{op}_p{p}"
    pred = PRED.get(key, {}).get("predicted_order", [])
    match = (order == pred)
    ok_order += 1 if match else 0
    print(f"{key:12s} {vals['none']:6.0f} {vals['random32']:7.0f} {vals['fourier8']:9.0f} "
          f"{vals['log32']:7.0f}   {' > '.join(order)}  {'==' if match else '!='} {' > '.join(pred)}")

print("\n--- pre-registered criteria ---")
# P1 ordering
print(f"P1  ordering matches: {ok_order}/{len(cells)}  -> {'PASS' if ok_order >= 2 else 'FAIL'}")

# P2 magnitudes
add_cells = [(op, p) for op, p in cells if op == "add"]
p2 = []
for op, p in add_cells:
    r = med([x["grok99"] for x in by.get((op, p, "random32"), [])])
    c0 = med([x["grok99"] for x in by.get((op, p, "none"), [])])
    p2.append(r / c0 if c0 == c0 else float("nan"))
mul = [(op, p) for op, p in cells if op == "mul"]
for op, p in mul:
    r = med([x["grok99"] for x in by.get((op, p, "log32"), [])])
    c0 = med([x["grok99"] for x in by.get((op, p, "none"), [])])
    p2.append(r / c0 if c0 == c0 else float("nan"))
print(f"P2  ratios (add-random32, add-random32, mul-log32) = "
      f"{['%.2f' % x for x in p2]}  -> {'PASS' if all(x < 1.0 for x in p2) else 'FAIL'}")

# P3 slow end
p3 = []
for op, p in add_cells:
    r = med([x["grok99"] for x in by.get((op, p, "log32"), [])])
    c0 = med([x["grok99"] for x in by.get((op, p, "none"), [])])
    p3.append(r / c0 if c0 == c0 else float("nan"))
print(f"P3  add-log32 ratios = {['%.2f' % x for x in p3]}  -> "
      f"{'PASS' if all(x > 1.2 for x in p3) else 'FAIL'}")

# lambda at onset spread
lams = [r["lam_onset"] for r in rows if r.get("lam_onset")]
print(f"\nlambda at onset: {min(lams):.2f} .. {max(lams):.2f}  ({max(lams)/min(lams):.0f}x)")
