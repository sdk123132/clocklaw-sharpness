"""Extension-grid analysis: does gamma(wd)≈2 and q(lam~wnorm)≈-5 survive
at depth 2 and at p=151?

Groups by (p, op, nlayer). Prints pooled b, per-wd b, joint regression,
and the lam~wnorm exponent, side by side with the main-grid reference values.
"""
import glob
import json
import math
import os
from collections import defaultdict

RES = "/home/debian/clocklaw/results/clocklaw"


def ols(X, y):
    n, k = len(X), len(X[0])
    XtX = [[sum(X[i][a] * X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    Xty = [sum(X[i][a] * y[i] for i in range(n)) for a in range(k)]
    A = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        if abs(A[c][c]) < 1e-12:
            return None
        for r in range(k):
            if r != c:
                f = A[r][c] / A[c][c]
                for j in range(c, k + 1):
                    A[r][j] -= f * A[c][j]
    coef = [A[i][k] / A[i][i] for i in range(k)]
    pred = [sum(coef[j] * X[i][j] for j in range(k)) for i in range(n)]
    my = sum(y) / n
    ss_res = sum((y[i] - pred[i]) ** 2 for i in range(n))
    ss_tot = sum((v - my) ** 2 for v in y)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return coef, r2


rows = []
for d in sorted(glob.glob(os.path.join(RES, "*"))):
    if not os.path.isdir(d) or d.endswith(".lock"):
        continue
    try:
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        recs = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"), encoding="utf-8")]
    except Exception:
        continue
    if not os.path.exists(os.path.join(d, "final.json")):
        continue
    hit = None
    for r in recs:
        if r.get("test_acc", 0.0) >= 0.90 and "lambda_max" in r:
            hit = r
            break
    if not hit:
        continue
    rows.append(dict(p=cfg["p"], op=cfg["op"], nlayer=cfg.get("nlayer", 1),
                     wd=cfg["wd"], lr=cfg["lr"], seed=cfg["seed"],
                     T=hit["step"], lam=hit["lambda_max"],
                     wn=hit.get("wnorm") or 0.0))

print(f"total runs with onset: {len(rows)}")
groups = sorted({(r["p"], r["op"], r["nlayer"]) for r in rows})
print(f"\n{'cell':16s} {'n':>3s} {'b_pool':>7s} {'R2':>5s} | per-wd b")
for p, op, L in groups:
    sub = [r for r in rows if r["p"] == p and r["op"] == op and r["nlayer"] == L]
    if len(sub) < 4:
        continue
    X = [[1.0, math.log(r["T"])] for r in sub]
    y = [math.log(r["lam"]) for r in sub]
    c, r2 = ols(X, y)
    per = []
    for wd in sorted({r["wd"] for r in sub}):
        s2 = [r for r in sub if r["wd"] == wd]
        if len(s2) >= 3:
            c2, _ = ols([[1.0, math.log(r["T"])] for r in s2], [math.log(r["lam"]) for r in s2])
            per.append(f"wd{wd:g}:{c2[1]:+.2f}")
        else:
            per.append(f"wd{wd:g}:n<3")
    tag = f"{op}_p{p}" + ("" if L == 1 else f"_L{L}")
    print(f"{tag:16s} {len(sub):3d} {c[1]:7.2f} {r2:5.2f} | " + "  ".join(per))

# joint regression per architecture family
for L in sorted({r["nlayer"] for r in rows}):
    sub = [r for r in rows if r["nlayer"] == L]
    if len(sub) < 10:
        continue
    X = [[1.0, math.log(r["T"]), math.log(r["wd"])] for r in sub]
    y = [math.log(r["lam"]) for r in sub]
    c, r2 = ols(X, y)
    print(f"\n[L={L}] n={len(sub)}  beta(T)={c[1]:+.3f}  gamma(wd)={c[2]:+.3f}  R2={r2:.3f}")

    subn = [r for r in sub if r["wn"] > 0]
    if len(subn) >= 10:
        cn, r2n = ols([[1.0, math.log(r["wn"])] for r in subn],
                      [math.log(r["lam"]) for r in subn])
        print(f"      q(lam~wnorm)={cn[1]:+.2f}  R2={r2n:.3f}  n={len(subn)}")

print("\nreference (main grid, L=1): beta=+0.867 gamma=+2.000 q=-3.37")
