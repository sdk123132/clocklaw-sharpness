"""CLOCKLAW grid runner: circuit complexity (p, op) vs optimization hyperparams.

Pre-registration: docs/PREREG.md

Usage:
  python scripts/run_clocklaw.py --shard 0 --nshards 6
  python scripts/run_clocklaw.py --only add_p97_wd1_lr0.001_s0   # single run
  python scripts/run_clocklaw.py --repro                          # 09 fidelity gate

Resumable: a run whose final.json exists is skipped.
"""
import argparse
import itertools
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import Config, run  # noqa: E402

CELLS = [(53, "add"), (97, "add"), (113, "add"),
         (53, "mul"), (97, "mul"), (113, "mul")]
WDS = [0.1, 0.3, 1.0, 3.0]
LRS = [1e-3, 3e-3]
SEEDS = [0, 1, 2]

# 扩展网格：检验理论（THEORY.md §4）里两个指数是否随深度/模数漂移
EXT = [
    dict(p=97, op="add", nlayer=2),
    dict(p=97, op="mul", nlayer=2),
    dict(p=113, op="add", nlayer=2),
    dict(p=151, op="add", nlayer=1),
    dict(p=151, op="mul", nlayer=1),
]
EXT_WDS = [0.3, 1.0, 3.0]
EXT_LRS = [1e-3]
EXT_SEEDS = [0, 1, 2]

OUTROOT = os.path.join("results", "clocklaw")


def name_of(p, op, wd, lr, seed, nlayer=1):
    tag = "" if nlayer == 1 else f"_L{nlayer}"
    return f"{op}_p{p}{tag}_wd{wd:g}_lr{lr:g}_s{seed}"


def build_grid(which="main"):
    grid = []
    if which == "main":
        for (p, op), wd, lr, seed in itertools.product(CELLS, WDS, LRS, SEEDS):
            grid.append(dict(p=p, op=op, wd=wd, lr=lr, seed=seed, nlayer=1,
                             name=name_of(p, op, wd, lr, seed)))
    else:
        for cell, wd, lr, seed in itertools.product(EXT, EXT_WDS, EXT_LRS, EXT_SEEDS):
            grid.append(dict(p=cell["p"], op=cell["op"], wd=wd, lr=lr, seed=seed,
                             nlayer=cell["nlayer"],
                             name=name_of(cell["p"], cell["op"], wd, lr, seed,
                                          cell["nlayer"])))
    return grid


def make_cfg(item):
    steps = 40000 if item["p"] >= 113 else 30000
    return Config(tag=item["name"], p=item["p"], op=item["op"], wd=item["wd"],
                  lr=item["lr"], seed=item["seed"], steps=steps, nlayer=item["nlayer"],
                  eval_every=100, spec_every=200, dense_until=2000,
                  early_stop_margin=2500, fourier=True,
                  out_dir=os.path.join(OUTROOT, item["name"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--grid", choices=("main", "ext"), default="main")
    args = ap.parse_args()

    if args.repro:
        # 09 fidelity gate: fourier_wd1_lr0.001_s0 -> grok90=1350, lam_onset=69.4478
        cfg = Config(tag="repro09", p=97, op="add", wd=1.0, lr=1e-3, seed=0,
                     steps=12000, eval_every=100, spec_every=200,
                     dense_until=2000, early_stop_margin=2500, fourier=True,
                     device=args.device, out_dir=os.path.join("results", "repro09"))
        final = run(cfg)
        print("REPRO", final, flush=True)
        return

    grid = build_grid(args.grid)
    if args.only:
        grid = [g for g in grid if g["name"] == args.only]
        if not grid:
            raise SystemExit(f"unknown run {args.only}")
    else:
        grid = [g for i, g in enumerate(grid) if i % args.nshards == args.shard]

    print(f"[clocklaw] shard {args.shard}/{args.nshards}: {len(grid)} runs", flush=True)
    for item in grid:
        os.makedirs(OUTROOT, exist_ok=True)
        out_dir = os.path.join(OUTROOT, item["name"])
        if os.path.exists(os.path.join(out_dir, "final.json")):
            print(f"[skip] {item['name']}", flush=True)
            continue
        lock = out_dir + ".lock"
        try:
            os.makedirs(lock)
        except FileExistsError:
            print(f"[lock] {item['name']}", flush=True)
            continue
        try:
            cfg = make_cfg(item)
            cfg.device = args.device
            print(f"[run ] {item['name']}", flush=True)
            final = run(cfg)
            print(f"[done] {item['name']}: grok99={final['grok99_step']} "
                  f"({final['wall_seconds']:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {item['name']}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        finally:
            shutil.rmtree(lock, ignore_errors=True)


if __name__ == "__main__":
    main()
