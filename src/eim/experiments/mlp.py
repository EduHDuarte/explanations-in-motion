"""The default MLPClassifier and MLPRegressor of scikit-learn 1.9.1 in PyTorch.

One hidden layer of 100 ReLU units; Glorot uniform initialization of weights
and biases; Adam at 0.001 in scikit-learn's form; L2 with alpha = 1e-4 added
to the loss as scikit-learn does; batches of min(200, n), reshuffled each
epoch. The output is one logistic unit for two classes, a softmax for more,
and the identity for regression, trained on half the squared error, as in
scikit-learn. The declared deviation: no early stop on the training loss, the
run lasts the fixed epoch budget. Never import this module in the same
process as eim.experiments.boosting (see its docstring).
"""

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eim.experiments.experiment import stream_seed

HIDDEN = 100
ALPHA = 1e-4
BATCH = 200


def build_mlp(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_out))


def output_size(task: str, n_classes: int | None = None) -> int:
    return n_classes if task == "multiclass" else 1


def glorot_init_(model: nn.Sequential, rng: np.random.RandomState) -> None:
    """Uniform in +-sqrt(6 / (fan_in + fan_out)), the weights then the bias of
    each layer, drawn in scikit-learn's order and shape, so the same
    RandomState gives scikit-learn's initial weights (_init_coef)."""
    with torch.no_grad():
        for lin in (m for m in model if isinstance(m, nn.Linear)):
            fan_out, fan_in = lin.weight.shape
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            w = rng.uniform(-bound, bound, (fan_in, fan_out))
            b = rng.uniform(-bound, bound, fan_out)
            lin.weight.copy_(torch.from_numpy(w.T.copy()))
            lin.bias.copy_(torch.from_numpy(b))


class SklearnAdam(torch.optim.Optimizer):
    """Adam as scikit-learn's AdamOptimizer: the bias corrections go into the
    step size and epsilon is added to sqrt(v) uncorrected, unlike torch.optim.Adam,
    which adds it to the corrected sqrt(v)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})
        self.t = 0

    @torch.no_grad()
    def step(self):
        self.t += 1
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr_t = group["lr"] * np.sqrt(1 - b2**self.t) / (1 - b1**self.t)
            for p in group["params"]:
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                m, v = state["m"], state["v"]
                m.mul_(b1).add_(p.grad, alpha=1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.addcdiv_(m, v.sqrt().add_(group["eps"]), value=-lr_t)


def data_loss(out: torch.Tensor, y: torch.Tensor, task: str) -> torch.Tensor:
    """The loss reported in the curves: MSE, binary or multiclass
    cross-entropy (from the logits, without scikit-learn's clipping of the
    probabilities, which only changes the reported value, not the gradient)."""
    if task == "regression":
        return F.mse_loss(out[:, 0], y)
    if task == "binary":
        return F.binary_cross_entropy_with_logits(out[:, 0], y.to(out.dtype))
    return F.cross_entropy(out, y)


def objective(model: nn.Sequential, out, y, task: str) -> torch.Tensor:
    """scikit-learn's training loss: half the MSE for regression, plus
    0.5 * alpha * ||W||^2 / batch rows over the weights, not the biases."""
    loss = data_loss(out, y, task)
    if task == "regression":
        loss = 0.5 * loss
    l2 = sum((m.weight**2).sum() for m in model if isinstance(m, nn.Linear))
    return loss + 0.5 * ALPHA * l2 / len(y)


def train_epoch(model, opt, x, y, task: str, batches) -> float:
    """One pass over batches (index arrays); returns the mean objective over
    the epoch's rows, as scikit-learn's loss_curve_."""
    model.train()
    total = 0.0
    for idx in batches:
        idx = torch.from_numpy(np.asarray(idx))
        loss = objective(model, model(x[idx]), y[idx], task)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(x)


def shuffled_batches(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    perm = rng.permutation(n)
    size = min(BATCH, n)
    return [perm[k : k + size] for k in range(0, n, size)]


def _targets(y: np.ndarray, task: str) -> torch.Tensor:
    return torch.from_numpy(
        np.asarray(y, dtype=np.float32 if task == "regression" else np.int64)
    )


def _evaluate(model, x, y, task) -> tuple[float, float | None]:
    """The data loss and, for classification, the accuracy."""
    model.eval()
    with torch.no_grad():
        out = model(x)
        loss = float(data_loss(out, y, task))
        if task == "regression":
            return loss, None
        pred = (out[:, 0] > 0).long() if task == "binary" else out.argmax(dim=1)
        return loss, float((pred == y).double().mean())


def train_mlp(
    task: str,
    n_out: int,
    x: np.ndarray,
    y: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    epochs: int,
    seed: int,
    grid: np.ndarray | None = None,
    out_dir: Path | None = None,
) -> dict[str, list]:
    """Train for epochs epochs; the losses are measured on the whole training
    and holdout sets after each epoch, point 0 being the untrained model, with
    the holdout accuracy for classification (holdout_acc). With
    grid and out_dir, the state dict is saved at every grid epoch, and that of
    the epoch of least holdout loss (the first on a tie) as mlp-best.pt, its
    epoch in hist["best_epoch"]."""
    if grid is not None and (
        out_dir is None or not set(grid) <= set(range(epochs + 1))
    ):
        raise ValueError("a grid needs out_dir and epochs within 0..epochs")
    init = np.random.RandomState(stream_seed("init", seed) % 2**32)
    order = np.random.default_rng(stream_seed("batches", seed))
    model = build_mlp(x.shape[1], n_out)
    glorot_init_(model, init)
    opt = SklearnAdam(model.parameters())
    xt, yt = torch.from_numpy(np.asarray(x, np.float32)), _targets(y, task)
    xh, yh = (
        torch.from_numpy(np.asarray(x_holdout, np.float32)),
        _targets(y_holdout, task),
    )
    saved = set() if grid is None else {int(e) for e in grid}
    if saved:
        out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    hist: dict[str, list] = {"points": [], "train": [], "holdout": []}
    if task != "regression":
        hist["holdout_acc"] = []
    for epoch in range(epochs + 1):
        if epoch > 0:
            train_epoch(model, opt, xt, yt, task, shuffled_batches(len(x), order))
        hist["points"].append(epoch)
        hist["train"].append(_evaluate(model, xt, yt, task)[0])
        loss, acc = _evaluate(model, xh, yh, task)
        hist["holdout"].append(loss)
        if acc is not None:
            hist["holdout_acc"].append(acc)
        if epoch in saved:
            torch.save(model.state_dict(), out_dir / f"mlp-{epoch:05d}.pt")
        if saved and loss < best_loss:
            best_loss, hist["best_epoch"] = loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    if saved:
        torch.save(best_state, out_dir / "mlp-best.pt")
    return hist
