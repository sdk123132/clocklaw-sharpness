"""Probe prediction for the degree ladder (run before training)."""
import json
import os
import sys

sys.path.insert(0, "/home/debian/clocklaw/scripts")
sys.path.insert(0, "/home/debian/clocklaw")

import torch
from degree_ladder import KS, make_data, probe_acc, NBITS   # noqa: E402

OUT = "/home/debian/clocklaw/results/predict_degree.json"
n = 1 << NBITS
out = {}
print(f"{'k (XOR bits)':12s} {'probe':>6s}   prediction")
for k in KS:
    X, Y = make_data(k, "cpu")
    a = probe_acc(X, Y, n)
    pred = "accelerate" if a >= 0.7 else ("no effect" if a <= 0.55 else "unclear")
    out[k] = dict(probe=a, prediction=pred)
    print(f"{k:<12d} {a:6.3f}   {pred}")
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
print("wrote", OUT)
