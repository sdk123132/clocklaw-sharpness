#!/usr/bin/env python3
"""Autopilot: keep the fleet alive without a human (or an agent) connected.

Called by cron every minute. Idempotent:
  1. if results/thermal/ALERT_ECC exists  -> do nothing (human must inspect)
  2. if governor heartbeat is stale / process missing -> restart governor
  3. if a grid is incomplete and no worker for it is running -> relaunch its shards
  4. never relaunch a grid whose workers are alive (uses .lock dirs anyway)

Logs to results/autopilot.log (appended).
"""
import glob
import os
import subprocess
import sys
import time

ROOT = "/home/debian/clocklaw"
PY = "/home/debian/venv1cat/bin/python"
LOG = os.path.join(ROOT, "results", "autopilot.log")
THERM = os.path.join(ROOT, "results", "thermal")
ALERT = os.path.join(THERM, "ALERT_ECC")
HB = os.path.join(THERM, "heartbeat")

MAIN_CELLS = [(53, "add"), (97, "add"), (113, "add"), (53, "mul"), (97, "mul"), (113, "mul")]
WDS = [0.1, 0.3, 1.0, 3.0]
LRS = [1e-3, 3e-3]
SEEDS = [0, 1, 2]

EXT_CELLS = [(97, "add", 2), (97, "mul", 2), (113, "add", 2), (151, "add", 1), (151, "mul", 1)]
EXT_WDS = [0.3, 1.0, 3.0]
EXT_SEEDS = [0, 1, 2]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def name_main(p, op, wd, lr, s):
    return f"{op}_p{p}_wd{wd:g}_lr{lr:g}_s{s}"


def name_ext(p, op, wd, lr, s, L):
    tag = "" if L == 1 else f"_L{L}"
    return f"{op}_p{p}{tag}_wd{wd:g}_lr{lr:g}_s{s}"


def expected():
    main = [name_main(p, op, wd, lr, s) for (p, op) in MAIN_CELLS for wd in WDS
            for lr in LRS for s in SEEDS]
    ext = [name_ext(p, op, wd, 1e-3, s, L) for (p, op, L) in EXT_CELLS
           for wd in EXT_WDS for s in EXT_SEEDS]
    return main, ext


def done_count(names):
    return sum(os.path.exists(os.path.join(ROOT, "results", "clocklaw", n, "final.json"))
               for n in names)


def running(fragment):
    out = subprocess.run(["pgrep", "-fc", fragment], capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def launch(cmd, logname):
    env = ("export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}; source /home/debian/1cat-env.sh; "
           "export PYTHONUNBUFFERED=1; export HF_HOME=/home/debian/clsc/hf; ")
    full = f"cd {ROOT} && {env} {cmd} > {os.path.join(ROOT, 'results', 'logs', logname)} 2>&1"
    subprocess.Popen(["setsid", "bash", "-c", full], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    log(f"launched {logname}")


def main():
    if os.path.exists(ALERT):
        log("ALERT_ECC present -> no relaunch (human must inspect results/thermal/ALERT_ECC)")
        return

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)

    # --- governor ---
    hb_ok = os.path.exists(HB) and (time.time() - os.path.getmtime(HB) < 180)
    gov_alive = running("thermal_governor.py") > 0
    # 心跳是唯一可信信号：cron 环境下 pgrep 名称匹配不可靠，曾导致每分钟杀掉重启
    if not hb_ok:
        subprocess.run(["pkill", "-9", "-f", "thermal_governor.py"], capture_output=True)
        subprocess.Popen(
            ["setsid", "bash", "-c",
             f"cd {ROOT} && python3 -u scripts/thermal_governor.py "
             f"--pattern 'run_clocklaw.py|scripts/recalib.py|lambda_clamp.py|clamp_cont.py' --interval 20 "
             f"--hot 50 --hot-mem 48 --cool 45 "
             f"> results/thermal/governor.out 2>&1"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True)
        log(f"governor restarted (alive={gov_alive}, heartbeat_fresh={hb_ok})")

    # --- main grid ---
    main_names, ext_names = expected()
    n_main, n_ext = done_count(main_names), done_count(ext_names)
    if n_main < len(main_names) and running("run_clocklaw.py --grid main") == 0 \
            and running("scripts/run_clocklaw.py --shard") == 0:
        for i in range(6):
            launch(f"CUDA_VISIBLE_DEVICES={i} {PY} -X utf8 scripts/run_clocklaw.py "
                   f"--grid main --shard {i} --nshards 6", f"auto_main{i}.log")
        log(f"main grid incomplete ({n_main}/{len(main_names)}) -> relaunched")

    # --- ext grid ---
    if n_ext < len(ext_names) and running("run_clocklaw.py --grid ext") == 0:
        for i in range(6):
            launch(f"CUDA_VISIBLE_DEVICES={i} {PY} -X utf8 scripts/run_clocklaw.py "
                   f"--grid ext --shard {i} --nshards 6", f"auto_ext{i}.log")
        log(f"ext grid incomplete ({n_ext}/{len(ext_names)}) -> relaunched")

    # --- recalib ---
    rj = os.path.join(ROOT, "results", "recalib.jsonl")
    n_rec = sum(1 for _ in open(rj, encoding="utf-8")) if os.path.exists(rj) else 0
    if n_rec < 90 and running("scripts/recalib.py") == 0:
        for i, gpu in enumerate((4, 5)):
            launch(f"CUDA_VISIBLE_DEVICES={gpu} {PY} -X utf8 scripts/recalib.py "
                   f"--shard {i} --nshards 2", f"auto_recalib{i}.log")
        log(f"recalib incomplete ({n_rec}/90 records) -> relaunched")

    # --- continuous clamp: DISABLED (v1/v2 instruments both broken, see RESULTS_03 §5).
    #     不自动重跑一个已知失效的实验。
    cc = os.path.join(ROOT, "results", "clampc")
    n_cc = len(glob.glob(os.path.join(cc, "*.json")))

    # --- time sweep (RESULTS_03) ---
    ts = os.path.join(ROOT, "results", "timesweep")
    n_ts = len(glob.glob(os.path.join(ts, "*.json")))
    if n_ts < 81 and running("time_sweep.py") == 0:
        for i in range(6):
            launch(f"CUDA_VISIBLE_DEVICES={i} {PY} -X utf8 scripts/time_sweep.py "
                   f"--shard {i} --nshards 6", f"auto_ts{i}.log")
        log(f"timesweep incomplete ({n_ts}/81) -> relaunched")

    log(f"status main={n_main}/{len(main_names)} ext={n_ext}/{len(ext_names)} "
        f"recalib_records={n_rec}/90 timesweep={n_ts}/81 clampc={n_cc}(disabled)")


if __name__ == "__main__":
    main()
