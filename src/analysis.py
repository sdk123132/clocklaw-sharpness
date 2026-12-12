"""Aggregate all runs, test threshold hypotheses, and produce figures.

Families (from each run's config):
  main    : op=add, arch=transformer, init_scale=1  (phase-1 wd x lr x seed grid)
  sub/mul : other operators (arch=transformer)
  mlp     : MLP architecture baseline
  rescale : wd=0 with Omnigrok-style init rescaling (init_scale in {4, 8})
  spike   : long-horizon wd=1 lr=3e-3 runs (edge-hovering fate)
  fourier : instrumented run (Fourier metrics + embeddings + top-5 spectrum)

Outputs:
  results/summary.csv      per-run summary
  figures/fig1..fig9       figures
  docs/verdict.md          machine-generated findings (tables + rule checks)
"""
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
DOCS = os.path.join(ROOT, "docs")

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.grid": True, "grid.alpha": 0.25,
})
C_SEEDS = ["#4477AA", "#EE6677", "#228833"]
C_WD = "#0077BB"    # weight-decay threshold line
C_EOS = "#CC3311"   # 2/eta threshold line


def load_runs():
    runs = []
    for d in sorted(glob.glob(os.path.join(RES, "*"))):
        cfg_p = os.path.join(d, "config.json")
        met_p = os.path.join(d, "metrics.jsonl")
        if not (os.path.exists(cfg_p) and os.path.exists(met_p)):
            continue
        with open(cfg_p, encoding="utf-8") as f:
            cfg = json.load(f)
        recs = []
        with open(met_p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        name = os.path.basename(d)
        if name.startswith(("smoke", "probe")):
            continue
        runs.append({"cfg": cfg, "recs": recs, "name": name, "family": family(cfg)})
    return runs


def family(cfg):
    if cfg.get("fourier") or cfg.get("save_embed") or cfg.get("spec_topk"):
        return "fourier"
    if cfg.get("arch", "transformer") != "transformer":
        return "mlp"
    if cfg.get("nlayer", 1) != 1:
        return "nl2"
    if cfg.get("op", "add") != "add":
        return cfg["op"]                      # sub / mul
    if abs(cfg.get("train_frac", 0.5) - 0.5) > 1e-9:
        return f"frac{cfg['train_frac']:g}"
    if cfg.get("init_scale", 1.0) != 1.0:
        return f"rescale_a{cfg['init_scale']:g}"
    if cfg.get("steps", 0) > 30000:
        return "spike"
    if cfg["wd"] in (0.0, 1.0, 10.0):
        return "main"
    return "wd_fine"


def quantity_at(recs, step, key):
    """Value of `key` at the last record with that key and record step <= step."""
    best = None
    for r in recs:
        if r["step"] <= step and r.get(key) is not None:
            best = r[key]
    return best


def grok_step(recs, level):
    for r in recs:
        if r["test_acc"] >= level:
            return r["step"]
    return None


def summarize(runs):
    rows = []
    for run in runs:
        cfg, recs = run["cfg"], run["recs"]
        g90 = grok_step(recs, 0.90)
        g99 = grok_step(recs, 0.99)
        lam_on = quantity_at(recs, g99, "lambda_max") if g99 else None
        wnorm_on = quantity_at(recs, g99, "wnorm") if g99 else None
        lams = [r["lambda_max"] for r in recs if r.get("lambda_max") is not None]
        tail = lams[max(0, int(0.8 * len(lams))):] if lams else []
        lam_post_max = None
        if g99:
            post = [r["lambda_max"] for r in recs
                    if r["step"] >= g99 and r.get("lambda_max") is not None]
            lam_post_max = max(post) if post else None
        acc_max = max(r["test_acc"] for r in recs)
        dip_after_onset = False
        if g99:
            post = [r for r in recs if r["step"] >= g99]
            dip_after_onset = min(r["test_acc"] for r in post) < 0.9
        # loss-spike events: loss jumps above 0.2 while recent past was < 0.1
        n_spikes = 0
        recent = []
        for r in recs:
            tl = r["train_loss"]
            if recent and tl > 0.2 and min(recent) < 0.1:
                n_spikes += 1
            recent.append(tl)
            if len(recent) > 3:
                recent.pop(0)
        dip_depth = None
        if g99:
            post = [r for r in recs if r["step"] >= g99]
            dip_depth = max(r["test_acc"] for r in post) - min(
                r["test_acc"] for r in post)
        rows.append({
            "run": run["name"], "family": run["family"],
            "op": cfg.get("op", "add"), "arch": cfg.get("arch", "transformer"),
            "wd": cfg["wd"], "lr": cfg["lr"], "seed": cfg["seed"],
            "init_scale": cfg.get("init_scale", 1.0),
            "stop_step": recs[-1]["step"],
            "grok90_step": g90, "grok99_step": g99,
            "lam_onset": lam_on,
            "pred_wd": cfg["wd"], "pred_2_over_eta": 2.0 / cfg["lr"],
            "wnorm_onset": wnorm_on,
            "lam_last": lams[-1] if lams else None,
            "lam_tail": sum(tail) / len(tail) if tail else None,
            "lam_peak": max(lams) if lams else None,
            "lam_post_max": lam_post_max,
            "wnorm_last": recs[-1]["wnorm"],
            "test_acc_last": recs[-1]["test_acc"],
            "test_acc_max": acc_max,
            "transient_grok": bool(g99) and recs[-1]["test_acc"] < 0.9,
            "dip_after_onset": dip_after_onset,
            "n_spikes": n_spikes, "dip_depth": dip_depth,
            "collapse_after_cross": (lam_post_max is not None
                                     and lam_post_max > 2.0 / cfg["lr"]
                                     and recs[-1]["test_acc"] < 0.9),
        })
    return rows


def _grid_axes(nrows, ncols):
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.6 * nrows),
                             sharex=False, squeeze=False)
    return fig, axes


def fig_accuracy(runs):
    fam = [r for r in runs if r["family"] == "main"]
    wds = sorted({r["cfg"]["wd"] for r in fam})
    lrs = sorted({r["cfg"]["lr"] for r in fam})
    fig, axes = _grid_axes(len(wds), len(lrs))
    for i, wd in enumerate(wds):
        for j, lr in enumerate(lrs):
            ax = axes[i][j]
            for k, seed in enumerate(sorted({r["cfg"]["seed"] for r in fam})):
                rs = [r for r in fam if r["cfg"]["wd"] == wd
                      and r["cfg"]["lr"] == lr and r["cfg"]["seed"] == seed]
                if not rs:
                    continue
                recs = rs[0]["recs"]
                ax.plot([r["step"] for r in recs], [r["test_acc"] for r in recs],
                        color=C_SEEDS[k % 3], lw=1.2, label=f"seed {seed}")
                ax.plot([r["step"] for r in recs], [r["train_acc"] for r in recs],
                        color=C_SEEDS[k % 3], lw=0.6, alpha=0.4)
            ax.set_xscale("log")
            ax.set_title(f"wd={wd:g}, lr={lr:g}")
            ax.set_ylim(-0.03, 1.05)
            if i == len(wds) - 1:
                ax.set_xlabel("step (log)")
            if j == 0:
                ax.set_ylabel("accuracy")
    axes[0][0].legend(frameon=False, loc="lower right")
    fig.suptitle("Main grid: test accuracy (thick) vs train accuracy (thin)", y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_accuracy.png"), bbox_inches="tight")
    plt.close(fig)


def fig_lambda(runs):
    fam = [r for r in runs if r["family"] == "main"]
    wds = sorted({r["cfg"]["wd"] for r in fam})
    lrs = sorted({r["cfg"]["lr"] for r in fam})
    fig, axes = _grid_axes(len(wds), len(lrs))
    for i, wd in enumerate(wds):
        for j, lr in enumerate(lrs):
            ax = axes[i][j]
            for k, seed in enumerate(sorted({r["cfg"]["seed"] for r in fam})):
                rs = [r for r in fam if r["cfg"]["wd"] == wd
                      and r["cfg"]["lr"] == lr and r["cfg"]["seed"] == seed]
                if not rs:
                    continue
                recs = [r for r in rs[0]["recs"] if r.get("lambda_max") is not None]
                ax.plot([r["step"] for r in recs], [r["lambda_max"] for r in recs],
                        color=C_SEEDS[k % 3], lw=1.2, label=f"seed {seed}")
                g = grok_step(rs[0]["recs"], 0.99)
                if g:
                    lam = quantity_at(recs, g, "lambda_max")
                    if lam is not None:
                        ax.plot([g], [lam], marker="*", ms=9,
                                color=C_SEEDS[k % 3], mec="k", mew=0.4, zorder=5)
            ax.axhline(2.0 / lr, color=C_EOS, ls="--", lw=1.0)
            ax.text(0.99, 2.0 / lr, " 2/η", color=C_EOS,
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom")
            if wd > 0:
                ax.axhline(wd, color=C_WD, ls=":", lw=1.4)
                ax.text(0.99, wd, " wd", color=C_WD,
                        transform=ax.get_yaxis_transform(), ha="right", va="bottom")
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_title(f"wd={wd:g}, lr={lr:g}")
            if i == len(wds) - 1:
                ax.set_xlabel("step (log)")
            if j == 0:
                ax.set_ylabel(r"$\lambda_{max}$ (log)")
    axes[0][0].legend(frameon=False, loc="lower right")
    fig.suptitle("Main grid: sharpness trajectories; ★ = grokking onset (test acc ≥ 0.99)",
                 y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_lambda.png"), bbox_inches="tight")
    plt.close(fig)


def fig_onset(rows):
    fam = [r for r in rows if r["family"] == "main"]
    wds = sorted({r["wd"] for r in fam})
    fig, axes = plt.subplots(1, len(wds), figsize=(3.4 * len(wds), 3.0), squeeze=False)
    for i, wd in enumerate(wds):
        ax = axes[0][i]
        sub = [r for r in fam if r["wd"] == wd]
        lrs = sorted({r["lr"] for r in sub})
        xs, ys, spread = [], [], []
        for lr in lrs:
            lams = [r["lam_onset"] for r in sub if r["lr"] == lr and r["lam_onset"]]
            if not lams:
                continue
            xs.append(lr)
            ys.append(sum(lams) / len(lams))
            spread.append(max(lams) - min(lams))
        if xs:
            ax.errorbar(xs, ys, yerr=spread, fmt="o-", color="k", capsize=3,
                        label="onset sharpness")
        ax.axhline(wd, color=C_WD, ls=":", lw=1.6, label="wd-limited (λ=wd)")
        if lrs:
            ax.plot(lrs, [2.0 / lr for lr in lrs], "--", color=C_EOS, lw=1.4,
                    label="stability-limited (λ=2/η)")
            # empirical invariant guide: eta * lambda_onset ≈ const
            c0 = 0.07
            ax.plot(lrs, [c0 / lr for lr in lrs], "-", color="#555555", lw=1.0,
                    alpha=0.8, label=f"η·λ≈{c0} (empirical)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("learning rate (log)")
        ax.set_title(f"wd = {wd:g}")
        if i == 0:
            ax.set_ylabel(r"$\lambda_{max}$ at onset")
        ax.legend(frameon=False, loc="best")
    fig.suptitle("Main grid: which threshold pins the sharpness at grokking onset?",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_onset.png"), bbox_inches="tight")
    plt.close(fig)


def fig_wnorm(runs):
    fam = [r for r in runs if r["family"] == "main"]
    wds = sorted({r["cfg"]["wd"] for r in fam})
    lrs = sorted({r["cfg"]["lr"] for r in fam})
    fig, axes = _grid_axes(len(wds), len(lrs))
    for i, wd in enumerate(wds):
        for j, lr in enumerate(lrs):
            ax = axes[i][j]
            for k, seed in enumerate(sorted({r["cfg"]["seed"] for r in fam})):
                rs = [r for r in fam if r["cfg"]["wd"] == wd
                      and r["cfg"]["lr"] == lr and r["cfg"]["seed"] == seed]
                if not rs:
                    continue
                recs = rs[0]["recs"]
                ax.plot([r["step"] for r in recs], [r["wnorm"] for r in recs],
                        color=C_SEEDS[k % 3], lw=1.2, label=f"seed {seed}")
                g = grok_step(recs, 0.99)
                if g:
                    w = quantity_at(recs, g, "wnorm")
                    ax.plot([g], [w], marker="*", ms=9,
                            color=C_SEEDS[k % 3], mec="k", mew=0.4, zorder=5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"wd={wd:g}, lr={lr:g}")
            if i == len(wds) - 1:
                ax.set_xlabel("step (log)")
            if j == 0:
                ax.set_ylabel("weight norm (log)")
    fig.suptitle("Main grid: weight-norm trajectories; ★ = grokking onset",
                 y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_wnorm.png"), bbox_inches="tight")
    plt.close(fig)


def fig_phase(runs):
    """Sharpness-vs-weight-norm phase portrait (Omnigrok-style view), per wd."""
    fam = [r for r in runs if r["family"] == "main"]
    wds = sorted({r["cfg"]["wd"] for r in fam})
    fig, axes = plt.subplots(1, len(wds), figsize=(3.4 * len(wds), 3.0), squeeze=False)
    for i, wd in enumerate(wds):
        ax = axes[0][i]
        for lr, col in zip(sorted({r["cfg"]["lr"] for r in fam}),
                           ["#4477AA", "#EE6677", "#228833"]):
            for seed in sorted({r["cfg"]["seed"] for r in fam}):
                rs = [r for r in fam if r["cfg"]["wd"] == wd
                      and r["cfg"]["lr"] == lr and r["cfg"]["seed"] == seed]
                if not rs:
                    continue
                pts = [(r["wnorm"], r["lambda_max"]) for r in rs[0]["recs"]
                       if r.get("lambda_max") is not None]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "-", color=col, lw=0.5, alpha=0.35)
                g = grok_step(rs[0]["recs"], 0.99)
                if g:
                    w = quantity_at(rs[0]["recs"], g, "wnorm")
                    lam = quantity_at(rs[0]["recs"], g, "lambda_max")
                    if lam is not None:
                        ax.plot([w], [lam], marker="*", ms=10, color=col,
                                mec="k", mew=0.4, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("weight norm (log)")
        if i == 0:
            ax.set_ylabel(r"$\lambda_{max}$ (log)")
        ax.set_title(f"wd = {wd:g}")
    fig.suptitle("Sharpness–weight-norm phase portrait; ★ = grokking onset", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_phase.png"), bbox_inches="tight")
    plt.close(fig)


def fit_power_law(rows):
    """Onset sharpness vs grokking step: log-log OLS + Spearman rank corr."""
    pts = [(r["grok99_step"], r["lam_onset"]) for r in rows
           if r["lam_onset"] and r["grok99_step"]]
    n = len(pts)
    if n < 3:
        return None
    xs = [math.log(p[0]) for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy ** 2) / (sxx * syy) if sxx > 0 and syy > 0 else float("nan")

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    rx, ry = ranks(xs), ranks(ys)
    mrx, mry = sum(rx) / n, sum(ry) / n
    num = sum((a - mrx) * (b - mry) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mrx) ** 2 for a in rx)
                    * sum((b - mry) ** 2 for b in ry))
    rho = num / den if den > 0 else float("nan")
    return math.exp(intercept), slope, r2, n, rho


def fig_clock(rows):
    """Onset sharpness vs grokking step across ALL grokked runs."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    fam_col = {"sub": "#0077BB", "rescale_a4": "#AA3377", "rescale_a8": "#AA3377",
               "mlp": "#228833", "mul": "#EE7733", "spike": "#CC3311"}
    fam_mk = {"main": "o", "sub": "s", "rescale_a4": "D", "rescale_a8": "P",
              "mlp": "^", "mul": "v", "spike": "X"}
    seen = set()
    pts = []
    for r in rows:
        if not r["lam_onset"] or not r["grok99_step"]:
            continue
        f = r["family"]
        col = "#BBBBBB" if f == "main" else fam_col.get(f, "#888888")
        lab = None
        if f != "main" and f not in seen:
            lab = f
            seen.add(f)
        ax.plot(r["grok99_step"], r["lam_onset"], marker=fam_mk.get(f, "o"),
                color=col, ms=6, mec="k", mew=0.3, ls="none", label=lab)
        if f == "main":
            pts.append((r["grok99_step"], r["lam_onset"]))
    # clock law: computed on the wd=1 main-grid arm (the progressive-sharpening
    # regime); wd=10 transient onsets (born past the edge) obey a different rule
    fit = fit_power_law([r for r in rows if r["family"] == "main" and r["wd"] == 1.0])
    if fit:
        a, b, r2, n, _rho = fit
        xs = [500, 20000]
        ax.plot(xs, [a * x ** b for x in xs], "--", color="#555555", lw=1.2,
                label=f"wd=1 OLS: λ∝t^{b:.2f} (R²={r2:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("grokking onset step, grok99 (log)")
    ax.set_ylabel(r"$\lambda_{max}$ at onset (log)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_clock.png"), bbox_inches="tight")
    plt.close(fig)
    return fit


def fig_generality(rows):
    """Onset sharpness by family, with the 2/η line of each run's lr."""
    fams = [f for f in sorted({r["family"] for r in rows})
            if f not in ("main", "wd_fine", "fourier", "spike")]
    labels = {f: f for f in fams}
    labels.update({"sub": "sub\n(wd 0/1)", "mlp": "MLP\n(wd 0/1)",
                   "rescale_a2": "rescale α=2\n(wd=0)",
                   "rescale_a4": "rescale α=4\n(wd=0)",
                   "rescale_a8": "rescale α=8\n(wd=0)",
                   "rescale_a16": "rescale α=16\n(wd=0)",
                   "mul": "mul\n(wd 0/1)", "nl2": "2-layer\n(wd 0/1)",
                   "frac0.3": "add 30%\ndata", "frac0.7": "add 70%\ndata"})
    fig, ax = plt.subplots(figsize=(0.9 * len(fams) + 2.5, 3.4))
    for i, f in enumerate(fams):
        sub = [r for r in rows if r["family"] == f and r["lam_onset"]]
        for j, r in enumerate(sub):
            x = i + 0.25 * (j - (len(sub) - 1) / 2)
            ax.plot([x], [r["lam_onset"]], marker="o", ms=6,
                    color="#0077BB", mec="k", mew=0.4)
            eos = 2.0 / r["lr"]
            ax.plot([x - 0.32, x + 0.32], [eos, eos], color=C_EOS, lw=1.0,
                    alpha=0.8)
    handles = [
        plt.Line2D([], [], marker="o", ls="none", color="#0077BB", mec="k",
                   label="onset λmax (per run)"),
        plt.Line2D([], [], color=C_EOS, lw=1.0, label="2/η of that run"),
    ]
    ax.set_yscale("log")
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([labels[f] for f in fams], fontsize=7)
    ax.set_ylabel(r"$\lambda_{max}$ at onset (log)")
    ax.legend(handles=handles, frameon=False, fontsize=7)
    fig.title = None
    fig.suptitle("Generality: onset sharpness across tasks/architectures/protocols",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig9_generality.png"), bbox_inches="tight")
    plt.close(fig)


def fig_fourier_map(run_dir, title, fname):
    """Heatmap of embedding Fourier power (frequency x step) from snapshots."""
    import torch

    from .fourier import fourier_power
    ed = os.path.join(run_dir, "embeds")
    if not os.path.isdir(ed):
        return False
    steps, cols = [], []
    for path in sorted(glob.glob(os.path.join(ed, "embed_step*.pt"))):
        step = int(os.path.basename(path)[10:16])
        emb = torch.load(path, weights_only=True)
        nu = fourier_power(emb, 97)
        nu = nu / nu.sum()
        cols.append(nu)
        steps.append(step)
    if not cols:
        return False
    mat = torch.stack(cols, dim=1).numpy()  # [n_freq, n_steps]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="magma",
                   extent=[steps[0], steps[-1], 0.5, mat.shape[0] + 0.5])
    ax.set_xscale("log")
    ax.set_xlabel("step (log)")
    ax.set_ylabel("Fourier frequency k")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="power share")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close(fig)
    return True


def fig_fourier_dashboard():
    """Instrumented run: accuracy, Fourier concentration, and spectrum."""
    d = os.path.join(RES, "fourier_wd1_lr0.001_s0")
    met = os.path.join(d, "metrics.jsonl")
    if not os.path.exists(met):
        return
    recs = [json.loads(l) for l in open(met, encoding="utf-8") if l.strip()]
    fr = [r for r in recs if r.get("fourier_pr") is not None]
    tk = [r for r in recs if r.get("lam_top5") is not None]
    fig, axes = plt.subplots(3, 1, figsize=(6.0, 6.4), sharex=True)
    axes[0].plot([r["step"] for r in recs], [r["test_acc"] for r in recs],
                 color="#0077BB", lw=1.3)
    axes[0].plot([r["step"] for r in recs], [r["train_loss"] for r in recs],
                 color="#888888", lw=0.7, alpha=0.6)
    axes[0].set_ylabel("test acc / train loss")
    axes[0].text(0.02, 0.85, "blue: test acc; grey: train loss",
                 transform=axes[0].transAxes, fontsize=7)
    if fr:
        axes[1].plot([r["step"] for r in fr], [r["fourier_pr"] for r in fr],
                     color="#228833", lw=1.3)
        axes[1].set_yscale("log")
        axes[1].set_ylabel("Fourier participation\n(eff. #freqs, log)")
    if tk:
        for i in range(5):
            axes[2].plot([r["step"] for r in tk],
                         [r["lam_top5"][i] for r in tk], lw=1.0,
                         label=f"λ{i+1}", color=C_SEEDS[i % 3] if i < 3 else None,
                         alpha=1.0 if i == 0 else 0.7)
        axes[2].axhline(2000.0, color=C_EOS, ls="--", lw=1.0)
        axes[2].text(0.99, 2000.0, " 2/η", color=C_EOS,
                     transform=axes[2].get_yaxis_transform(), ha="right")
        axes[2].set_yscale("log")
        axes[2].set_ylabel("top-5 eigenvalues (log)")
        axes[2].legend(frameon=False, fontsize=7, ncol=5, loc="lower right")
    axes[2].set_xlabel("step (log)")
    for ax in axes:
        ax.set_xscale("log")
    # mark loss-spike steps
    spikes = []
    prev = None
    for r in recs:
        if prev is not None and prev < 0.2 <= r["train_loss"]:
            spikes.append(r["step"])
        prev = r["train_loss"]
    for s in spikes:
        for ax in axes:
            ax.axvline(s, color="#CC3311", lw=0.6, alpha=0.5)
    fig.suptitle("Instrumented run (wd=1, lr=1e-3): spikes, Fourier circuit, spectrum",
                 y=1.005)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_fourier.png"), bbox_inches="tight")
    plt.close(fig)
    fig_fourier_map(os.path.join(RES, "fourier_wd1_lr0.001_s0"),
                    "Embedding Fourier fingerprint (wd=1, lr=1e-3): "
                    "circuit = sparse frequency",
                    "fig11_fourier_map.png")
    fig_fourier_map(os.path.join(RES, "fourier_spike_wd1_lr0.003_s1"),
                    "Embedding Fourier fingerprint (wd=1, lr=3e-3, transient): "
                    "spikes dissolve and rebuild the circuit",
                    "fig12_fourier_map_spike.png")


def fig_wd_response(rows):
    """Onset sharpness and grokking success across the wd axis (fine grid)."""
    sub = [r for r in rows if r["family"] in ("main", "wd_fine")]
    wds = sorted({r["wd"] for r in sub})
    lrs = sorted({r["lr"] for r in sub})
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    colors = {3e-4: "#4477AA", 1e-3: "#EE6677", 3e-3: "#228833"}
    for lr in lrs:
        xs, ys, err = [], [], []
        frac_grok = []
        for wd in wds:
            rs = [r for r in sub if r["wd"] == wd and r["lr"] == lr]
            lams = [r["lam_onset"] for r in rs if r["lam_onset"]]
            frac_grok.append((wd, len(lams) / len(rs) if rs else 0))
            if lams:
                xs.append(wd)
                ys.append(sum(lams) / len(lams))
                err.append(max(lams) - min(lams))
        if xs:
            axes[0].errorbar(xs, ys, yerr=err, fmt="o-",
                             color=colors[lr], capsize=3,
                             label=f"lr={lr:g}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("weight decay wd (log)")
    axes[0].set_ylabel(r"mean onset $\lambda_{max}$ (log)")
    axes[0].axhline(1.0, color=C_WD, ls=":", lw=1.2)
    axes[0].text(0.02, 1.0, " λ=wd", color=C_WD, fontsize=7,
                 transform=axes[0].get_yaxis_transform())
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title("Onset sharpness vs weight decay")
    for lr in lrs:
        xs = [wd for wd in wds
              if any(r["wd"] == wd and r["lr"] == lr for r in sub)]
        ys = [len([r for r in sub if r["wd"] == wd and r["lr"] == lr
                   and r["lam_onset"]]) /
              max(1, len([r for r in sub if r["wd"] == wd and r["lr"] == lr]))
              for wd in xs]
        axes[1].plot(xs, ys, "o-", color=colors[lr], label=f"lr={lr:g}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("weight decay wd (log)")
    axes[1].set_ylabel("fraction of seeds that grok")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axhline(0.5, color="#999999", lw=0.6, ls=":")
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].set_title("Grokking success vs weight decay")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_wd_response.png"), bbox_inches="tight")
    plt.close(fig)


def verdict(rows, fit):
    lines = ["# 自动裁决摘要 (auto-generated)\n"]
    lines.append("## 主网格逐运行表\n")
    lines.append("| run | grok99 | λ@onset | pred wd | pred 2/η | λ(post-onset max) | acc_last | transient |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["family"] not in ("main", "spike"):
            continue
        lam = f"{r['lam_onset']:.1f}" if r["lam_onset"] else "—"
        lpm = f"{r['lam_post_max']:.0f}" if r["lam_post_max"] else "—"
        g = r["grok99_step"] or "no-grok"
        tr = "是" if r["transient_grok"] else "否"
        lines.append(f"| {r['run']} | {g} | {lam} | {r['pred_wd']:g} "
                     f"| {r['pred_2_over_eta']:.0f} | {lpm} "
                     f"| {r['test_acc_last']:.3f} | {tr} |")
    lines.append("\n## 逐条件汇总\n")
    fams = sorted({r["family"] for r in rows})
    for f in fams:
        sub = [r for r in rows if r["family"] == f]
        if not sub:
            continue
        grokked = [r for r in sub if r["lam_onset"]]
        lam_m = (sum(r["lam_onset"] for r in grokked) / len(grokked)) if grokked else None
        g99s = [r["grok99_step"] for r in sub if r["grok99_step"]]
        lines.append(
            f"- **{f}** ({len(sub)} runs): grokked {len(grokked)}/{len(sub)}; "
            f"onset λ mean {lam_m and round(lam_m, 1)}; grok99 steps {g99s or '—'}; "
            f"acc_last range [{min(r['test_acc_last'] for r in sub):.2f}, "
            f"{max(r['test_acc_last'] for r in sub):.2f}]")
    lines.append("\n## 法则核查 A（必要性）：最终崩解 ⟹ onset 后 λ 曾越过 2/η\n")
    lines.append("| run | 2/η | λ post-onset max | 越线? | acc_last | 命中 |")
    lines.append("|---|---|---|---|---|---|")
    hits = misses = 0
    for r in rows:
        if not r["grok99_step"] or r["lam_post_max"] is None:
            continue
        if r["test_acc_last"] >= 0.9:
            continue  # rule A concerns collapsed runs only
        eos = 2.0 / r["lr"]
        ok = r["lam_post_max"] > eos
        hits += ok
        misses += (not ok)
        lines.append(f"| {r['run']} | {eos:.0f} | {r['lam_post_max']:.0f} "
                     f"| {'是' if ok else '否'} | {r['test_acc_last']:.3f} "
                     f"| {'✓' if ok else '✗'} |")
    lines.append(f"\n崩解运行中越线（必要性）命中 {hits}，未命中 {misses}。\n")
    lines.append("\n## 法则核查 B（事件级）：onset 后 λ 越过 2/η ⟺ 出现泛化回落事件（acc<0.9）\n")
    lines.append("| run | 2/η | λ post-onset max | 越线? | 回落? | 命中 |")
    lines.append("|---|---|---|---|---|---|")
    hits = misses = 0
    for r in rows:
        if not r["grok99_step"] or r["lam_post_max"] is None:
            continue
        eos = 2.0 / r["lr"]
        crossed = r["lam_post_max"] > eos
        dip = r["dip_after_onset"]
        ok = crossed == dip
        hits += ok
        misses += (not ok)
        lines.append(f"| {r['run']} | {eos:.0f} | {r['lam_post_max']:.0f} "
                     f"| {'是' if crossed else '否'} | {'是' if dip else '否'} "
                     f"| {'✓' if ok else '✗'} |")
    lines.append(f"\n事件级命中 {hits}，未命中 {misses}（未命中案例若紧贴边界，"
                 f"归因于 200 步谱采样间隔可能漏掉瞬时越线）。\n")
    if fit:
        a, b, r2, n, rho = fit
        lines.append(f"## 时钟律（主网格 wd=1 臂，{n} 个 grokked 运行）\n")
        lines.append(f"Spearman ρ(λ_onset, grok_step) = {rho:.3f}；"
                     f"OLS: λ_onset ≈ {a:.2f} · grok_step^({b:.3f})，R² = {r2:.3f} "
                     f"（组内种子方差大，以秩相关与组均值刻画）\n")
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "verdict.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("no runs found")
        return
    rows = summarize(runs)
    with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fig_accuracy(runs)
    fig_lambda(runs)
    fig_onset(rows)
    fig_wnorm(runs)
    fig_phase(runs)
    fit = fig_clock(rows)
    fig_generality(rows)
    fig_wd_response(rows)
    fig_fourier_dashboard()
    verdict(rows, fit)
    print(f"\nwrote figures to {FIG}, summary to results/summary.csv, verdict to docs/verdict.md")


if __name__ == "__main__":
    main()
