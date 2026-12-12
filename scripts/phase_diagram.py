"""Aggregate phase diagram: every run we have, plotted as (lambda_onset, T_onset).

Sources
  results/clocklaw/*/metrics.jsonl   main + ext grids  (onset = first record acc>=0.90)
  results/fourseed/*.json            seeding runs      (onset from recs)
  results/freq32/*.json              capacity runs     (lam_onset stored)
  results/logbasis/*.json            log-basis runs    (lam_onset stored)
  results/gensweep/*.json            scale-up runs     (lam_onset stored)

Outputs results/phase.csv and results/phase.svg (log-log scatter, coloured by family).
"""
import glob
import json
import math
import os

ROOT = "/home/debian/clocklaw"
RES = os.path.join(ROOT, "results")
OUT_CSV = os.path.join(RES, "phase.csv")
OUT_SVG = os.path.join(RES, "phase.svg")

pts = []   # (family, label, T, lam)


def add(fam, label, T, lam):
    if T and lam and lam > 0 and T > 0:
        pts.append((fam, label, float(T), float(lam)))


# 1) main + ext grids
for d in sorted(glob.glob(os.path.join(RES, "clocklaw", "*"))):
    if not os.path.isdir(d) or d.endswith(".lock"):
        continue
    f = os.path.join(d, "metrics.jsonl")
    if not os.path.exists(f):
        continue
    T = lam = None
    for line in open(f, encoding="utf-8"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("test_acc", 0) >= 0.90 and "lambda_max" in r:
            T, lam = r["step"], r["lambda_max"]
            break
    add("grid", os.path.basename(d), T, lam)

# 2) seeding runs
for f in glob.glob(os.path.join(RES, "fourseed", "*.json")):
    r = json.load(open(f, encoding="utf-8"))
    hit = next((q for q in r.get("recs", []) if q.get("acc", 0) >= 0.90), None)
    if hit:
        add("seed", os.path.basename(f)[:-5], hit["step"], hit["lam"])

# 3) runs that store lam_onset directly
for fam, sub in (("freq32", "freq32"), ("logbasis", "logbasis"), ("gensweep", "gensweep")):
    for f in glob.glob(os.path.join(RES, sub, "*.json")):
        r = json.load(open(f, encoding="utf-8"))
        add(fam, os.path.basename(f)[:-5], r.get("grok99"), r.get("lam_onset"))

with open(OUT_CSV, "w", encoding="utf-8") as fh:
    fh.write("family,label,T_onset,lam_onset\n")
    for p in pts:
        fh.write(f"{p[0]},{p[1]},{p[2]:.0f},{p[3]:.6g}\n")

print(f"points: {len(pts)}")
fam_counts = {}
for p in pts:
    fam_counts[p[0]] = fam_counts.get(p[0], 0) + 1
print("by family:", fam_counts)
Ts = [p[2] for p in pts]
Ls = [p[3] for p in pts]
print(f"T range {min(Ts):.0f}..{max(Ts):.0f}  ({max(Ts)/min(Ts):.0f}x)")
print(f"lambda range {min(Ls):.3g}..{max(Ls):.3g}  ({max(Ls)/min(Ls):.0f}x)")

# ---- SVG (log-log) ----
W, H = 860, 620
M = 90
xmin, xmax = math.log10(min(Ts)), math.log10(max(Ts))
ymin, ymax = math.log10(min(Ls)), math.log10(max(Ls))
xmin, xmax = xmin - 0.1, xmax + 0.1
ymin, ymax = ymin - 0.15, ymax + 0.15

COLORS = {"grid": "#4C78A8", "seed": "#F58518", "freq32": "#54A24B",
          "logbasis": "#E45756", "gensweep": "#72B7B2"}


def px(t):
    return M + (math.log10(t) - xmin) / (xmax - xmin) * (W - 2 * M)


def py(l):
    return H - M - (math.log10(l) - ymin) / (ymax - ymin) * (H - 2 * M)


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
       f'viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="white"/>']
svg.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-family="sans-serif" '
           f'font-size="18">lambda_max at onset vs onset step (all runs, log-log)</text>')

for e in range(math.ceil(xmin), math.floor(xmax) + 1):
    x = px(10 ** e)
    svg.append(f'<line x1="{x}" y1="{M}" x2="{x}" y2="{H-M}" stroke="#eee"/>')
    svg.append(f'<text x="{x}" y="{H-M+22}" text-anchor="middle" font-size="12" '
               f'font-family="sans-serif">1e{e}</text>')
for e in range(math.ceil(ymin), math.floor(ymax) + 1):
    y = py(10 ** e)
    svg.append(f'<line x1="{M}" y1="{y}" x2="{W-M}" y2="{y}" stroke="#eee"/>')
    svg.append(f'<text x="{M-10}" y="{y+4}" text-anchor="end" font-size="12" '
               f'font-family="sans-serif">1e{e}</text>')

svg.append(f'<rect x="{M}" y="{M}" width="{W-2*M}" height="{H-2*M}" fill="none" stroke="#333"/>')
svg.append(f'<text x="{W/2}" y="{H-24}" text-anchor="middle" font-size="14" '
           f'font-family="sans-serif">onset step T</text>')
svg.append(f'<text x="26" y="{H/2}" text-anchor="middle" font-size="14" font-family="sans-serif" '
           f'transform="rotate(-90 26 {H/2})">lambda_max at onset</text>')

for fam, label, T, lam in pts:
    svg.append(f'<circle cx="{px(T):.1f}" cy="{py(lam):.1f}" r="3.2" fill="{COLORS.get(fam, "#888")}" '
               f'fill-opacity="0.55"><title>{label}: T={T:.0f}, lam={lam:.3g}</title></circle>')

lx = W - M - 150
for i, (fam, col) in enumerate(COLORS.items()):
    y = M + 18 + i * 20
    svg.append(f'<circle cx="{lx}" cy="{y}" r="4" fill="{col}"/>')
    svg.append(f'<text x="{lx+12}" y="{y+4}" font-size="12" font-family="sans-serif">{fam}</text>')
svg.append("</svg>")

open(OUT_SVG, "w", encoding="utf-8").write("\n".join(svg))
print("wrote", OUT_CSV, OUT_SVG)
