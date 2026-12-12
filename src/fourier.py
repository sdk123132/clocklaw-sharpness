"""Fourier progress measures for grokking on modular arithmetic (Nanda-style).

The generalizing circuit for modular addition is known to be a trig-
decomposition: the network represents inputs in a Fourier basis. We measure
how concentrated the embedding matrix W_E [p, d] is across frequencies:

  nu_k = || W_E^T cos(2 pi k i / p) ||^2 + || W_E^T sin(2 pi k i / p) ||^2

and report the participation ratio PR = (sum nu)^2 / sum(nu^2): the
effective number of frequencies used. PR ~ 1 means a single-frequency
(sparse, generalizing) solution; PR ~ p means Fourier-spread (pre-grok).
"""
import torch


def fourier_power(embedding: torch.Tensor, p: int):
    """embedding: [p, d] -> per-frequency power nu_k for k = 1..(p-1)//2."""
    i = torch.arange(p, dtype=torch.float64, device=embedding.device)
    emb = embedding.double()
    powers = []
    for k in range(1, (p - 1) // 2 + 1):
        cos_k = torch.cos(2 * torch.pi * k * i / p)
        sin_k = torch.sin(2 * torch.pi * k * i / p)
        nu_k = float(((cos_k @ emb) ** 2).sum())
        nu_k += float(((sin_k @ emb) ** 2).sum())
        powers.append(nu_k)
    return torch.tensor(powers, dtype=torch.float64)


def fourier_metrics(embedding: torch.Tensor, p: int):
    """Return (participation_ratio, max_share, argmax_frequency)."""
    nu = fourier_power(embedding, p)
    total = float(nu.sum())
    if total <= 0:
        return None, None, None
    pr = total ** 2 / float((nu ** 2).sum())
    k_max = int(torch.argmax(nu)) + 1
    return pr, float(nu.max()) / total, k_max
