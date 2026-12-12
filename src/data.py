"""Modular arithmetic datasets for grokking experiments.

Standard setup (Power et al. 2022): all pairs (a, b) in Z_p x Z_p with label
c = op(a, b) mod p, split uniformly at random into train/test.
ops: add (a+b), sub (a-b), mul (a*b).
"""
import torch


def make_dataset(p: int, device: str, op: str = "add"):
    a = torch.arange(p, device=device)
    b = torch.arange(p, device=device)
    A, B = torch.meshgrid(a, b, indexing="ij")
    if op == "add":
        C = (A + B) % p
    elif op == "sub":
        C = (A - B) % p
    elif op == "mul":
        C = (A * B) % p
    else:
        raise ValueError(f"unknown op {op}")
    X = torch.stack([A.reshape(-1), B.reshape(-1)], dim=1)  # [p*p, 2]
    Y = C.reshape(-1)                                        # [p*p]
    return X, Y


def split_dataset(X, Y, train_frac: float, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = X.shape[0]
    perm = torch.randperm(n, generator=g).to(X.device)
    n_train = int(round(n * train_frac))
    tr, te = perm[:n_train], perm[n_train:]
    return X[tr], Y[tr], X[te], Y[te]
