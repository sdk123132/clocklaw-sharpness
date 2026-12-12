"""Mechanism tests for the clock-law artifact (re-analysis of the 144 runs).

Questions:
  A. Does wd act through the weight norm?   lam_onset ~ wnorm^q  (q≈2 => curvature ~ norm^2)
  B. Marginal scaling:  lam ~ wd^g ,  T ~ wd^-p
  C. After dividing out wd^g, is there any residual time trend? (i.e. is the model sufficient)
  D. Within-cell consistency of q.
"""
import csv
import math
import os
from collections import defaultdict

CSV = "/home/debian/clocklaw/results/clocklaw_summary.csv"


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
    s2 = ss_res / max(n - k, 1)
    inv = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    B = [row[:] for row in XtX]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(B[r][c]))
        B[c], B[p] = B[p], B[c]
        inv[c], inv[p] = inv[p], inv[c]
        d = B[c][c]
        for j in range(k):
            B[c][j] /= d
            inv[c][j] /= d
        for r in range(k):
            if r != c:
                f = B[r][c]
                for j in range(k):
                    B[r][j] -= f * B[c][j]
                    inv[r][j] -= f * inv[c][j]
    se = [math.sqrt(max(inv[i][i] * s2, 1e-30)) for i in range(k)]
    return coef, r2, se


rows = []
with open(CSV, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        try:
            lam = float(r["lam_onset"]); T = float(r["T_onset"]); wn = float(r["wnorm_onset"])
            if lam > 0 and T > 0 and wn > 0:
                rows.append(dict(p=int(r["p"]), op=r["op"], wd=float(r["wd"]),
                                 lr=float(r["lr"]), seed=int(r["seed"]),
                                 lam=lam, T=T, wn=wn))
        except (ValueError, KeyError):
            continue

print(f"n = {len(rows)}")

# A. lam ~ wnorm^q
X = [[1.0, math.log(r["wn"])] for r in rows]
y = [math.log(r["lam"]) for r in rows]
c, r2, se = ols(X, y)
print(f"\n[A] log lam = {c[0]:+.3f} + q log wnorm   q = {c[1]:+.3f} (se {se[1]:.3f})  R2={r2:.3f}")
print("    (q≈2 would mean curvature scales with squared weight norm)")

# B. marginal scalings
for name, key, sign in (("lam~wd", "lam", 1), ("T~wd", "T", 1)):
    Xb = [[1.0, math.log(r["wd"])] for r in rows]
    yb = [math.log(r[key]) for r in rows]
    cb, r2b, seb = ols(Xb, yb)
    print(f"[B] log {name} exponent = {cb[1]:+.3f} (se {seb[1]:.3f})  R2={r2b:.3f}")

# C. does wd^g + T fully explain lam?  log lam = a + b logT + g logwd  (already known)
X = [[1.0, math.log(r["T"]), math.log(r["wd"])] for r in rows]
c3, r23, se3 = ols(X, y)
print(f"[C] joint: beta(T)={c3[1]:+.3f} (se {se3[1]:.3f})  gamma(wd)={c3[2]:+.3f} "
      f"(se {se3[2]:.3f})  R2={r23:.3f}")

# C2. residual time trend after removing the fitted wd^gamma
resid = [math.log(r["lam"]) - c3[2] * math.log(r["wd"]) for r in rows]
Xr = [[1.0, math.log(r["T"])] for r in rows]
cr, r2r, ser = ols(Xr, resid)
print(f"    after dividing out wd^{c3[2]:.2f}: slope in T = {cr[1]:+.3f} (se {ser[1]:.3f}), R2={r2r:.3f}")

# D. within-cell q
print("\n[D] per-cell q (log lam vs log wnorm):")
cells = sorted({(r["p"], r["op"]) for r in rows})
for p, op in cells:
    sub = [r for r in rows if r["p"] == p and r["op"] == op]
    if len(sub) < 5:
        continue
    Xc = [[1.0, math.log(r["wn"])] for r in sub]
    yc = [math.log(r["lam"]) for r in sub]
    cc, r2c, sec = ols(Xc, yc)
    print(f"  {op}_p{p:<5d} n={len(sub):2d}  q={cc[1]:+.2f} (se {sec[1]:.2f})  R2={r2c:.2f}")

# E. norm vs wd: does wd set the terminal norm?
Xn = [[1.0, math.log(r["wd"])] for r in rows]
yn = [math.log(r["wn"]) for r in rows]
cn, r2n, sen = ols(Xn, yn)
print(f"\n[E] log wnorm = {cn[0]:+.3f} + {cn[1]:+.3f} log wd (se {sen[1]:.3f})  R2={r2n:.3f}")
