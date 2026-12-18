"""The sparse parity network of the grokking setup, in PyTorch.

43 -> 200 -> 200 -> 2 with ReLU and PyTorch's default initialization; AdamW
at 0.01 with weight decay 0.1 (torch's other defaults); full batch, every
training row at every step; cross-entropy on the two logits. Never import this
module in the same process as eim.experiments.boosting (see its docstring).
"""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eim.experiments.experiment import stream_seed
from eim.experiments.mlp import _evaluate, _targets

HIDDEN = 200
LR = 0.01
WEIGHT_DECAY = 0.1
EVERY = 50


def build_parity(n_in: int, n_out: int = 2) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, n_out),
    )


def saved_points(epochs: int, min_point: int) -> np.ndarray:
    """Every EVERY epochs from 0, plus the epoch of least holdout loss."""
    return np.unique(np.r_[np.arange(0, epochs + 1, EVERY), [min_point]])


def train_parity(
    x: np.ndarray,
    y: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    epochs: int,
    seed: int,
    out_dir: Path,
) -> dict[str, list]:
    """Train for epochs full-batch steps; the history and the checkpoints
    follow eim.experiments.mlp.train_mlp: losses and holdout accuracy after
    every epoch, the state dict every EVERY epochs and at the epoch of least
    holdout loss (mlp-best.pt, its epoch in hist["best_epoch"])."""
    torch.manual_seed(stream_seed("init", seed))
    model = build_parity(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xt, yt = torch.from_numpy(np.asarray(x, np.float32)), _targets(y, "multiclass")
    xh = torch.from_numpy(np.asarray(x_holdout, np.float32))
    yh = _targets(y_holdout, "multiclass")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    hist: dict[str, list] = {
        "points": [],
        "train": [],
        "holdout": [],
        "holdout_acc": [],
    }
    for epoch in range(epochs + 1):
        if epoch > 0:
            model.train()
            loss = F.cross_entropy(model(xt), yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        hist["points"].append(epoch)
        hist["train"].append(_evaluate(model, xt, yt, "multiclass")[0])
        loss, acc = _evaluate(model, xh, yh, "multiclass")
        hist["holdout"].append(loss)
        hist["holdout_acc"].append(acc)
        if epoch % EVERY == 0:
            torch.save(model.state_dict(), out_dir / f"mlp-{epoch:05d}.pt")
        if loss < best_loss:
            best_loss, hist["best_epoch"] = loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    torch.save(best_state, out_dir / "mlp-best.pt")
    return hist
