"""Blind test #2 analysis (PREREG_05)."""
import glob
import json
import os
from collections import defaultdict

D = "/home/debian/clocklaw/results/blind2"
PRED = json.load(open("/home/debian/clocklaw/results/predict2.json", encoding="utf-8"))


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
    by[(r["op"], r["p"], r["nlayer"], r["cond"])].append(r)

cells = sorted({(r["op"], r["p"], r["nlayer"]) for r in rows})
ok = 0
print(f"{'cell':16s} {'none':>6s} {'rand32':>7s} {'log32':>7s} {'four8':>7s}   actual | predicted")
for op, p, L in cells:
    v = {}
    for c in ("none", "random32", "log32", "fourier8"):
        sub = by.get((op, p, L, c), [])
        v[c] = med([r["grok99"] for r in sub]) if sub else float("nan")
    order = sorted([c for c in ("random32", "log32", "fourier8") if v[c] == v[c]], key=lambda c: v[c])
    key = f"{op}_p{p}_L{L}"
    pred = PRED.get(key, {}).get("predicted_order", [])
    match = order == pred
    ok += 1 if match else 0
    print(f"{key:16s} {v['none']:6.0f} {v['random32']:7.0f} {v['log32']:7.0f} {v['fourier8']:7.0f}"
          f"   {'>'.join(s[:4] for s in order)} | {'>'.join(s[:4] for s in pred)} "
          f"{'OK' if match else 'MISMATCH'}")

print("\n--- PREREG_05 criteria ---")
print(f"P1 ordering: {ok}/{len(cells)}  -> {'PASS' if ok >= 5 else 'FAIL'}")

add_new = [(o, p, L) for (o, p, L) in cells if o == "add" and L == 1]
mul_new = [(o, p, L) for (o, p, L) in cells if o == "mul" and L == 1]
r_add = []
for o, p, L in add_new:
    c0 = med([x["grok99"] for x in by.get((o, p, L, "none"), [])])
    cr = med([x["grok99"] for x in by.get((o, p, L, "random32"), [])])
    r_add.append(cr / c0)
r_mul = []
for o, p, L in mul_new:
    c0 = med([x["grok99"] for x in by.get((o, p, L, "none"), [])])
    cl = med([x["grok99"] for x in by.get((o, p, L, "log32"), [])])
    r_mul.append(cl / c0)
print(f"P2 add-random32 ratios {['%.2f' % x for x in r_add]} (need <0.5) ; "
      f"mul-log32 {['%.2f' % x for x in r_mul]} (need <1.0) -> "
      f"{'PASS' if all(x < 0.5 for x in r_add) and all(x < 1.0 for x in r_mul) else 'FAIL'}")

l2 = [(o, p, L) for (o, p, L) in cells if L == 2]
print(f"P3 L2 cells: {['%s_p%d' % (o, p) for o, p, _ in l2]} ordering "
      f"{'PASS' if all(PRED.get(f'{o}_p{p}_L{L}', {}).get('predicted_order') for o, p, L in l2) else 'n/a'}"
      f" (see table above)")
