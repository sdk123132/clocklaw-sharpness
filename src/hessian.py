"""Top-Hessian-eigenvalue (sharpness) estimation via power iteration.

The Hessian is that of the mean cross-entropy on a fixed batch (the full
training set). All eigensolver arithmetic runs in float64 on a float64 copy
of the model for numerical stability; the training model is untouched.
"""
import copy
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def _loss_fn(model_double, x, y):
    logits = model_double(x)
    return torch.nn.functional.cross_entropy(logits, y)


def top_eigenvalue(model, x, y, iters: int = 30, tol: float = 1e-4):
    """Return (lambda_max, rayleigh_history) of the train-loss Hessian.

    Power iteration: v <- H v (normalized), lambda = v^T H v / v^T v.
    """
    model_d = copy.deepcopy(model).double()
    for param in model_d.parameters():
        param.requires_grad_(True)

    x = x.long()
    y = y.long()

    g = torch.Generator(device="cpu").manual_seed(0)
    v = [torch.randn(param.shape, generator=g, dtype=torch.float64).to(param.device)
         for param in model_d.parameters()]

    def hvp(vec):
        loss = _loss_fn(model_d, x, y)
        grad = torch.autograd.grad(loss, list(model_d.parameters()),
                                   create_graph=True)
        hv = torch.autograd.grad(grad, list(model_d.parameters()),
                                 grad_outputs=vec, retain_graph=False)
        return hv

    history = []
    lam = None
    # MATH backend: fused SDPA kernels do not support double-backward (needed for HVPs)
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(iters):
            hv = hvp(v)
            sq = sum(float(t.detach().pow(2).sum()) for t in v)
            if sq == 0.0:
                return 0.0, history
            lam_new = sum(float((tv * th).detach().sum())
                          for tv, th in zip(v, hv)) / sq
            history.append(lam_new)
            norm = sum(float(th.detach().pow(2).sum()) for th in hv) ** 0.5
            if norm == 0.0:
                return 0.0, history
            v = [th / norm for th in hv]
            if lam is not None and abs(lam_new - lam) <= tol * max(1.0, abs(lam_new)):
                lam = lam_new
                break
            lam = lam_new
    return lam, history


def _make_double_model(model):
    model_d = copy.deepcopy(model).double()
    for param in model_d.parameters():
        param.requires_grad_(True)
    return model_d


def _hvp_fn(model_d, x, y):
    params = list(model_d.parameters())
    x = x.long()
    y = y.long()

    def hvp(vec):
        loss = _loss_fn(model_d, x, y)
        grad = torch.autograd.grad(loss, params, create_graph=True)
        hv = torch.autograd.grad(grad, params, grad_outputs=vec,
                                 retain_graph=False)
        return hv

    return hvp


def top_k_eigenvalues(model, x, y, k: int = 5, m: int = 30):
    """Top-k Hessian eigenvalues via Lanczos with full reorthogonalization.

    Returns a list of k Ritz values (descending). m >= k basis iterations.
    """
    import numpy as np

    model_d = _make_double_model(model)
    hvp = _hvp_fn(model_d, x, y)

    g = torch.Generator(device="cpu").manual_seed(0)
    v = [torch.randn(param.shape, generator=g, dtype=torch.float64).to(param.device)
         for param in model_d.parameters()]
    norm = sum(float(t.pow(2).sum()) for t in v) ** 0.5
    v = [t / norm for t in v]

    basis = [v]
    alpha, beta = [], []

    def dot(a, b):
        return sum(float((ta * tb).sum()) for ta, tb in zip(a, b))

    with sdpa_kernel(SDPBackend.MATH):
        for j in range(m):
            w = hvp(basis[-1])
            a_j = dot(basis[-1], w)
            alpha.append(a_j)
            w = [tw - a_j * tb for tb, tw in zip(basis[-1], w)]
            if j > 0:
                w = [tw - beta[-1] * tb for tb, tw in zip(basis[-2], w)]
            # full reorthogonalization (twice, for numerical hygiene)
            for _ in range(2):
                for vb in basis:
                    proj = dot(vb, w)
                    w = [tw - proj * tb for tb, tw in zip(vb, w)]
            b_j = sum(float(tw.pow(2).sum()) for tw in w) ** 0.5
            if b_j < 1e-10:
                break
            beta.append(b_j)
            basis.append([tw / b_j for tw in w])

    T = np.zeros((len(alpha), len(alpha)))
    for i, a in enumerate(alpha):
        T[i, i] = a
    for i, b in enumerate(beta):
        if i + 1 < len(alpha):
            T[i, i + 1] = T[i + 1, i] = b
    ritz = np.linalg.eigvalsh(T)[::-1]
    return [float(r) for r in ritz[:k]]
