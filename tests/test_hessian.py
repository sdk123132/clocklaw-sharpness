"""Unit test: power-iteration lambda_max matches the dense Hessian eigenvalue.

Builds a tiny GrokTransformer (few hundred parameters), forms the full Hessian
of the mean CE loss by autograd, computes its leading eigenvalue exactly, and
compares with src.hessian.top_eigenvalue. Also checks determinism (same value
across repeated calls).
"""
import os
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GrokTransformer
from src.data import make_dataset, split_dataset
from src.hessian import top_eigenvalue, top_k_eigenvalues


def dense_lambda_max(model, x, y):
    params = [p for p in model.parameters() if p.requires_grad]
    loss = torch.nn.functional.cross_entropy(model(x.long()), y.long())
    grad = torch.autograd.grad(loss, params, create_graph=True)
    flat_grad = torch.cat([g.reshape(-1) for g in grad])
    H = torch.zeros(flat_grad.numel(), flat_grad.numel(), dtype=torch.float64)
    for i in range(flat_grad.numel()):
        row = torch.autograd.grad(flat_grad[i], params, retain_graph=(i < flat_grad.numel() - 1))
        H[i] = torch.cat([r.reshape(-1) for r in row]).detach()
    return float(torch.linalg.eigvalsh(H)[-1])


def main():
    torch.backends.mha.set_fastpath_enabled(False)  # CPU fast kernel lacks double-backward
    torch.manual_seed(0)
    p, d = 7, 8
    X, Y = make_dataset(p, "cpu")
    xtr, ytr, _, _ = split_dataset(X, Y, 0.5, 0)
    model = GrokTransformer(p, d_model=d, nhead=2, nlayer=1, d_ff=16)
    model = model.double()

    with sdpa_kernel(SDPBackend.MATH):
        lam_exact = dense_lambda_max(model, xtr, ytr)
        lam_pow, hist = top_eigenvalue(model, xtr, ytr, iters=60, tol=1e-10)

        print(f"dense  lambda_max = {lam_exact:.6f}")
        print(f"power  lambda_max = {lam_pow:.6f}   ({len(hist)} iterations)")
        rel_err = abs(lam_pow - lam_exact) / abs(lam_exact)
        print(f"relative error    = {rel_err:.2e}")
        assert rel_err < 1e-3, "power iteration deviates from dense Hessian"

        lam_pow2, _ = top_eigenvalue(model, xtr, ytr, iters=60, tol=1e-10)
        assert abs(lam_pow2 - lam_pow) < 1e-8 * max(1, abs(lam_pow)), "not deterministic"
        print("determinism check passed")

        # top-5 via Lanczos vs dense
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        loss = torch.nn.functional.cross_entropy(model(xtr.long()), ytr.long())
        grad = torch.autograd.grad(loss, params, create_graph=True)
        flat = torch.cat([g_.reshape(-1) for g_ in grad])
        H = torch.zeros(flat.numel(), flat.numel(), dtype=torch.float64)
        for i in range(flat.numel()):
            row = torch.autograd.grad(flat[i], params, retain_graph=(i < flat.numel() - 1))
            H[i] = torch.cat([r.reshape(-1) for r in row]).detach()
        exact5 = [float(v) for v in torch.linalg.eigvalsh(H).flip(0)[:5]]
        lan5 = top_k_eigenvalues(model, xtr, ytr, k=5, m=30)
        print("dense top5 :", [round(v, 6) for v in exact5])
        print("lanczos top5:", [round(v, 6) for v in lan5])
        for a, b in zip(exact5, lan5):
            assert abs(a - b) <= 1e-3 * max(1.0, abs(a)), "lanczos top-5 mismatch"
        print("PASS")


if __name__ == "__main__":
    main()
