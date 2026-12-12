"""CLOCKLAW analysis: fit lambda_onset ~ a * T^b per cell and per (cell, wd).

Onset definition (fixed before looking at results):
  lam_onset = lambda_max at the first spectral record whose test_acc >= 0.99
  T_onset   = that record's step

Outputs:
  results/clocklaw_summary.csv
  results/clocklaw_fits.json
"""
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "clocklaw")
OUT_CSV = os.path.join(ROOT, "results", "clocklaw_summary.csv")
OUT_JSON = os.path.join(ROOT, "results", "clocklaw_fits.json")


def load_run(d):
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    recs = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"), encoding="utf-8")]
    fin_p = os.path.join(d, "final.json")
    fin = json.load(open(fin_p, encoding="utf-8")) if os.path.exists(fin_p) else None
    return cfg, recs, fin


def onset(recs):
    for r in recs:
        if r.get("test_acc", 0.0) >= 0.99 and "lambda_max" in r:
            return r["step"], r["lambda_max"], r.get("wnorm")
    return None, None, None


def fit(xs, ys):
    """least squares on log-log; returns a, b, r2"""
    n = len(xs)
    if n < 3:
        return None
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((x - mx) ** 2 for x in lx)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    b = sxy / sxx
    a_log = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ly)
    ss_res = sum((y - (a_log + b * x)) ** 2 for x, y in zip(lx, ly))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return dict(a=math.exp(a_log), b=b, r2=r2, n=n)


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(RES, "*"))):
        if not os.path.isdir(d):
            continue
        try:
            cfg, recs, fin = load_run(d)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {os.path.basename(d)}: {e}", file=sys.stderr)
            continue
        if fin is None:
            continue
        T, lam, wn = onset(recs)
        rows.append(dict(run=os.path.basename(d), p=cfg["p"], op=cfg["op"],
                         wd=cfg["wd"], lr=cfg["lr"], seed=cfg["seed"],
                         grok99=fin.get("grok99_step"), stop=fin.get("stop_step"),
                         T_onset=T, lam_onset=lam, wnorm_onset=wn,
                         wall=round(fin.get("wall_seconds", 0), 1)))
    with open(OUT_CSV, "w", encoding="utf-8") as f:
        cols = list(rows[0].keys())
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    fits = {}
    cells = sorted({(r["p"], r["op"]) for r in rows})
    for p, op in cells:
        sub = [r for r in rows if r["p"] == p and r["op"] == op and r["lam_onset"]]
        f = fit([r["T_onset"] for r in sub], [r["lam_onset"] for r in sub])
        per_wd = {}
        for wd in sorted({r["wd"] for r in sub}):
            s2 = [r for r in sub if r["wd"] == wd]
            f2 = fit([r["T_onset"] for r in s2], [r["lam_onset"] for r in s2])
            if f2:
                per_wd[str(wd)] = f2
        fits[f"{op}_p{p}"] = dict(all=f, per_wd=per_wd,
                                  n=len(sub),
                                  lam_range=[min(r["lam_onset"] for r in sub),
                                             max(r["lam_onset"] for r in sub)] if sub else None,
                                  T_range=[min(r["T_onset"] for r in sub),
                                           max(r["T_onset"] for r in sub)] if sub else None)
    json.dump(fits, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"runs analysed: {len(rows)}  -> {OUT_CSV}")
    print(f"{'cell':14s} {'n':>3s} {'a':>10s} {'b':>7s} {'R2':>6s}  lam range")
    for k, v in fits.items():
        f = v["all"]
        if f:
            print(f"{k:14s} {v['n']:3d} {f['a']:10.4g} {f['b']:7.3f} {f['r2']:6.3f}  "
                  f"{v['lam_range'][0]:.3g}..{v['lam_range'][1]:.3g}")
    print("\nper-wd exponents (H1 test):")
    for k, v in fits.items():
        if v["per_wd"]:
            s = "  ".join(f"wd={wd}:b={d['b']:.2f}(R2={d['r2']:.2f},n={d['n']})"
                          for wd, d in v["per_wd"].items())
            print(f"  {k:14s} {s}")


if __name__ == "__main__":
    main()
