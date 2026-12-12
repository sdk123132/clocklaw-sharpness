"""Minimal transformer for modular arithmetic grokking (CPU/GPU, float32).

Architecture follows the standard grokking setup: two input tokens embedded
and positionally encoded, passed through a small pre-norm transformer, then
a LayerNorm + unembedding head producing p logits.
"""
import torch
import torch.nn as nn


class GrokTransformer(nn.Module):
    def __init__(self, p: int, d_model: int = 128, nhead: int = 4,
                 nlayer: int = 1, d_ff: int = 512, init_scale: float = 1.0):
        super().__init__()
        self.p = p
        self.emb = nn.Embedding(p, d_model)
        self.pos = nn.Embedding(2, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=0.0, activation="relu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayer)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, p, bias=False)
        if init_scale != 1.0:
            with torch.no_grad():
                for param in self.parameters():
                    param.mul_(init_scale)

    def forward(self, x):  # x: [B, 2] long
        b = x.shape[0]
        pos = torch.arange(2, device=x.device)
        h = self.emb(x) + self.pos(pos)[None, :, :]
        h = self.encoder(h)
        h = self.norm(h)
        return self.head(h.mean(dim=1))  # [B, p]


class GrokMLP(nn.Module):
    """Plain MLP baseline: embed each operand, concatenate, 2 hidden layers."""

    def __init__(self, p: int, d_model: int = 128, d_ff: int = 512,
                 init_scale: float = 1.0):
        super().__init__()
        self.p = p
        self.emb = nn.Embedding(p, d_model)
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, d_ff), nn.ReLU(),
            nn.Linear(d_ff, d_ff), nn.ReLU(),
        )
        self.head = nn.Linear(d_ff, p)
        if init_scale != 1.0:
            with torch.no_grad():
                for param in self.parameters():
                    param.mul_(init_scale)

    def forward(self, x):  # x: [B, 2] long
        h = torch.cat([self.emb(x[:, 0]), self.emb(x[:, 1])], dim=-1)
        return self.head(self.net(h))


def weight_norm(model: nn.Module) -> float:
    """L2 norm over weight matrices and embeddings (biases/LayerNorm excluded)."""
    total = 0.0
    for name, param in model.named_parameters():
        if "weight" in name and "norm" not in name and param.requires_grad:
            total += float(param.detach().double().pow(2).sum())
    return total ** 0.5
