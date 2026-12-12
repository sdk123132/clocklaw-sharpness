"""Training loop for grokking runs with sharpness tracking.

Protocol: full-batch AdamW on a modular-arithmetic task (standard grokking
setup). Every `eval_every` steps we record losses/accuracies/weight norm;
every `spec_every` steps we additionally record the top Hessian eigenvalue
of the full-batch train loss (power iteration, float64), optionally Fourier
progress measures, and optionally the embedding for offline analysis.

Outputs per run (out_dir):
  config.json   - full configuration
  metrics.jsonl - one JSON record per evaluation
  final.json    - run summary (grok steps, last records); written when done
  embeds/       - optional periodic embedding snapshots (embed_step*.pt)
"""
import json
import os
import time
from dataclasses import dataclass, asdict

import torch

from .data import make_dataset, split_dataset
from .model import GrokTransformer, GrokMLP, weight_norm
from .hessian import top_eigenvalue, top_k_eigenvalues
from .fourier import fourier_metrics


@dataclass
class Config:
    tag: str = "run"
    p: int = 97
    op: str = "add"            # add | sub | mul
    arch: str = "transformer"  # transformer | mlp
    d_model: int = 128
    nhead: int = 4
    nlayer: int = 1
    d_ff: int = 512
    train_frac: float = 0.5
    lr: float = 1e-3
    wd: float = 1.0
    steps: int = 15000
    eval_every: int = 100
    dense_until: int = 2000      # eval every 50 steps before this step
    spec_every: int = 200
    seed: int = 0
    init_scale: float = 1.0
    optimizer: str = "adamw"
    early_stop_margin: int = 2500  # stop N steps after test acc >= 0.995
    device: str = "cuda"
    out_dir: str = "results/run"
    fourier: bool = False        # track Fourier progress measures
    save_embed: bool = False     # snapshot embedding at spec evals
    spec_topk: bool = False      # record top-5 eigenvalues (Lanczos) at spec evals


def evaluate(model, x, y, chunk: int = 2048):
    model.eval()
    correct, loss_sum, n = 0, 0.0, x.shape[0]
    with torch.no_grad():
        for i in range(0, n, chunk):
            xb, yb = x[i:i + chunk].long(), y[i:i + chunk].long()
            logits = model(xb)
            loss_sum += float(torch.nn.functional.cross_entropy(
                logits, yb, reduction="sum"))
            correct += int((logits.argmax(-1) == yb).sum())
    model.train()
    return loss_sum / n, correct / n


def run(cfg: Config):
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)
    if cfg.save_embed:
        os.makedirs(os.path.join(cfg.out_dir, "embeds"), exist_ok=True)

    device = cfg.device
    torch.manual_seed(cfg.seed)
    X, Y = make_dataset(cfg.p, device, cfg.op)
    xtr, ytr, xte, yte = split_dataset(X, Y, cfg.train_frac, cfg.seed)

    if cfg.arch == "transformer":
        model = GrokTransformer(cfg.p, cfg.d_model, cfg.nhead, cfg.nlayer,
                                cfg.d_ff, cfg.init_scale)
    elif cfg.arch == "mlp":
        model = GrokMLP(cfg.p, cfg.d_model, cfg.d_ff, cfg.init_scale)
    else:
        raise ValueError(f"unknown arch {cfg.arch}")
    model = model.to(device)
    model.train()
    n_params = sum(p_.numel() for p_ in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)

    metrics_path = os.path.join(cfg.out_dir, "metrics.jsonl")
    metrics_file = open(metrics_path, "w", encoding="utf-8")
    grok90_step = grok99_step = grok995_step = None
    t0 = time.time()

    for step in range(1, cfg.steps + 1):
        logits = model(xtr.long())
        loss = torch.nn.functional.cross_entropy(logits, ytr.long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        eval_every = 50 if step <= cfg.dense_until else cfg.eval_every
        if step % eval_every == 0 or step == 1:
            tr_loss, tr_acc = evaluate(model, xtr, ytr)
            te_loss, te_acc = evaluate(model, xte, yte)
            rec = {"step": step, "train_loss": tr_loss, "train_acc": tr_acc,
                   "test_loss": te_loss, "test_acc": te_acc,
                   "wnorm": weight_norm(model)}
            if te_acc >= 0.90 and grok90_step is None:
                grok90_step = step
                rec["grok90"] = True
            if te_acc >= 0.99 and grok99_step is None:
                grok99_step = step
                rec["grok99"] = True
            if te_acc >= 0.995 and grok995_step is None:
                grok995_step = step
            if step % cfg.spec_every == 0:
                lam, _ = top_eigenvalue(model, xtr, ytr)
                rec["lambda_max"] = lam
                if cfg.spec_topk:
                    rec["lam_top5"] = top_k_eigenvalues(model, xtr, ytr, k=5, m=30)
                if cfg.fourier and hasattr(model, "emb"):
                    pr, share, k_max = fourier_metrics(model.emb.weight, cfg.p)
                    rec["fourier_pr"] = pr
                    rec["fourier_share"] = share
                    rec["fourier_kmax"] = k_max
                if cfg.save_embed and hasattr(model, "emb"):
                    torch.save(model.emb.weight.detach().cpu(),
                               os.path.join(cfg.out_dir, "embeds",
                                            f"embed_step{step:06d}.pt"))
            metrics_file.write(json.dumps(rec) + "\n")
            metrics_file.flush()

            if grok995_step is not None and step >= grok995_step + cfg.early_stop_margin:
                break

    final = {
        "config": asdict(cfg),
        "n_params": n_params,
        "stop_step": step,
        "grok90_step": grok90_step,
        "grok99_step": grok99_step,
        "grok995_step": grok995_step,
        "wall_seconds": time.time() - t0,
        "finished": True,
    }
    with open(os.path.join(cfg.out_dir, "final.json"), "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    metrics_file.close()
    return final
