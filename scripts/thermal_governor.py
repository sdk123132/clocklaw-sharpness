#!/usr/bin/env python3
"""GPU thermal + ECC governor for AC922 (v3, cron-supervised).

Owner's policy (2026-11-10):
  * GPU temperature < 50 C, memory temperature < 48 C
  * ECC must stay clean

v3 additions over v2:
  * on startup: SIGCONT any stale-stopped workers (a crashed predecessor must not
    leave the fleet frozen forever)
  * heartbeat file: results/thermal/heartbeat  (mtime = last sample)
  * ECC alert file: results/thermal/ALERT_ECC  (created once; ensure_progress.py
    refuses to relaunch work while it exists)
  * exits cleanly when no workers remain

Logs: results/thermal/governor.csv, events.log, heartbeat
"""
import argparse
import csv
import os
import signal
import subprocess
import time

ROOT = "/home/debian/clocklaw"


def nvidia(query):
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip().splitlines()
    return [[p.strip() for p in line.split(",")] for line in out]


def temps():
    return [(int(r[0]), int(r[1]), int(r[2])) for r in nvidia("index,temperature.gpu,temperature.memory")]


def ecc():
    return [(int(r[0]), int(r[1]), int(r[2]))
            for r in nvidia("index,ecc.errors.uncorrected.volatile.total,"
                            "ecc.errors.corrected.volatile.total")]


def workers(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    pids, me = [], os.getpid()
    for s in out:
        pid = int(s)
        if pid == me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", "ignore")
        except OSError:
            continue
        if "thermal_governor" in cmd:
            continue
        pids.append(pid)
    return pids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="run_clocklaw.py|scripts/recalib.py")
    ap.add_argument("--interval", type=float, default=20.0)
    ap.add_argument("--hot", type=float, default=50.0)
    ap.add_argument("--hot-mem", type=float, default=48.0)
    ap.add_argument("--cool", type=float, default=45.0)
    ap.add_argument("--max-seconds", type=float, default=12 * 3600)
    args = ap.parse_args()

    logdir = os.path.join(ROOT, "results", "thermal")
    os.makedirs(logdir, exist_ok=True)
    csv_path = os.path.join(logdir, "governor.csv")
    ev_path = os.path.join(logdir, "events.log")
    hb_path = os.path.join(logdir, "heartbeat")
    alert_path = os.path.join(logdir, "ALERT_ECC")

    new_csv = not os.path.exists(csv_path)
    fcsv = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(fcsv)
    if new_csv:
        writer.writerow(["ts", "max_gpu_temp", "max_mem_temp", "workers", "stopped",
                         "ecc_unc_vol", "ecc_cor_vol", "action"])

    def event(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(ev_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    # 启动时释放上一次崩溃留下的 SIGSTOP 进程
    released = 0
    for p in workers(args.pattern):
        try:
            os.kill(p, signal.SIGCONT)
            released += 1
        except ProcessLookupError:
            pass
    event(f"governor v3 start: hot={args.hot}/{args.hot_mem} cool={args.cool} "
          f"released_stale_stops={released}")

    stopped = set()
    t0 = time.time()
    while time.time() - t0 < args.max_seconds:
        try:
            open(hb_path, "w").write(str(int(time.time())))
        except OSError:
            pass

        pids = workers(args.pattern)
        if not pids:
            event("no workers left, governor exits")
            break
        try:
            tp, ec = temps(), ecc()
        except Exception as exc:  # noqa: BLE001
            event(f"nvidia-smi failed: {exc}")
            time.sleep(args.interval)
            continue
        max_g = max(t[1] for t in tp)
        max_m = max(t[2] for t in tp)
        unc = sum(e[1] for e in ec)
        cor = sum(e[2] for e in ec)

        if unc > 0:
            for p in pids:
                try:
                    os.kill(p, signal.SIGSTOP)
                except ProcessLookupError:
                    pass
            with open(alert_path, "w", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} uncorrected_ecc={unc}\n")
            event(f"ALERT uncorrected ECC={unc} -> all paused, wrote ALERT_ECC")
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), max_g, max_m,
                             len(pids), len(pids), unc, cor, "ALERT_ECC"])
            fcsv.flush()
            break

        action = "-"
        if max_g > args.hot or max_m > args.hot_mem:
            live = [p for p in pids if p not in stopped]
            n_stop = max(1, len(live) // 2)
            for p in sorted(live)[-n_stop:]:
                try:
                    os.kill(p, signal.SIGSTOP)
                    stopped.add(p)
                except ProcessLookupError:
                    pass
            action = f"STOP {n_stop} (gpu {max_g}C mem {max_m}C)"
            event(f"hot gpu={max_g}C mem={max_m}C > {args.hot}/{args.hot_mem}: "
                  f"paused {n_stop}, running {len(pids)-len(stopped)}")
        elif max_g <= args.cool and max_m <= args.cool and stopped:
            for p in list(stopped):
                try:
                    os.kill(p, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                stopped.discard(p)
            action = "CONT"
            event(f"cool gpu={max_g}C mem={max_m}C <= {args.cool}: resumed all")

        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), max_g, max_m,
                         len(pids), len(stopped), unc, cor, action])
        fcsv.flush()
        time.sleep(args.interval)

    fcsv.close()
    event("governor stop")


if __name__ == "__main__":
    main()
