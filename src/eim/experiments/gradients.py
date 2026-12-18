"""Gradient explanation methods for torch models (captum 0.9.0).

The explained output is one value per example: the prediction for regression,
the log-odds for two classes (the single logistic output, the same quantity as
the XGBoost margin), and for more classes the centered logit of the row's true
class, z_c - mean_k z_k. The centered logit is linear in the logits, so
DeepLIFT-SHAP stays complete and TreeSHAP gives the same quantity exactly, and
adding a constant to every logit, which leaves the prediction unchanged, does
not change it. IG uses the mean of the background rows as the baseline and
DeepLIFT-SHAP the background rows themselves; saliency, Input x Gradient and
SmoothGrad take no baseline. Never import this module in the same process as
eim.experiments.boosting (see its docstring).
"""

from collections.abc import Callable

import numpy as np
import torch
from captum import attr
from torch import nn


class ExplainedOutput(nn.Module):
    """The outputs a method explains: the single output (the prediction for
    regression, the log-odds for two classes), or for more classes the
    centered logits z - mean_k z_k, of which the method takes the row's
    class (captum's target)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        return out if out.shape[1] == 1 else out - out.mean(dim=1, keepdim=True)


# IG_STEPS is captum's default n_steps. The SmoothGrad noise std is in
# standardized units (in bit units for sparse parity, whose bits stay raw).
# The noise samples go through the model SMOOTHGRAD_BATCH at a time to bound
# memory; captum's NoiseTunnel sums the batch attributions and divides by
# nt_samples, so the estimator is the same as in one batch.
IG_STEPS = 50
SMOOTHGRAD_STD = 0.1
SMOOTHGRAD_SAMPLES = 1000
SMOOTHGRAD_BATCH = 50


def _saliency(f, x, base, bg, t):
    return attr.Saliency(f).attribute(x, target=t, abs=False)


def _ig(f, x, base, bg, t):
    return attr.IntegratedGradients(f).attribute(
        x, baselines=base, target=t, n_steps=IG_STEPS
    )


def _input_x_gradient(f, x, base, bg, t):
    return attr.InputXGradient(f).attribute(x, target=t)


def _smoothgrad(f, x, base, bg, t):
    return attr.NoiseTunnel(attr.Saliency(f)).attribute(
        x,
        target=t,
        nt_type="smoothgrad",
        nt_samples=SMOOTHGRAD_SAMPLES,
        nt_samples_batch_size=SMOOTHGRAD_BATCH,
        stdevs=SMOOTHGRAD_STD,
        abs=False,
    )


def _deeplift_shap(f, x, base, bg, t):
    return attr.DeepLiftShap(f).attribute(x, baselines=bg, target=t)


METHODS: dict[str, Callable] = {
    "saliency": _saliency,
    "integrated_gradients": _ig,
    "input_x_gradient": _input_x_gradient,
    "smoothgrad": _smoothgrad,
    "deeplift_shap": _deeplift_shap,
}


# eim.experiments.experiment draws its seeds from SeedSequence(seed) children
# with keys (0,), (1,), ...; the children here have keys (3, i), never equal to
# those, so the streams are independent. eim.experiments.experiment must not
# use its child (3,).
_SPAWN_KEY = (3,)


def method_seed(name: str, seed: int) -> int:
    """The seed of method name: one child of SeedSequence(seed,
    spawn_key=_SPAWN_KEY) per method, in the order of METHODS."""
    root = np.random.SeedSequence(seed, spawn_key=_SPAWN_KEY)
    children = root.spawn(len(METHODS))
    return int(children[list(METHODS).index(name)].generate_state(1)[0])


def attribute(
    name: str,
    model: nn.Module,
    x: np.ndarray,
    background: np.ndarray,
    seed: int,
    target: np.ndarray | None = None,
) -> np.ndarray:
    """Attributions of method name for the rows of x, shape (rows, inputs).
    target is the class of each row for a multiclass model.

    The same seed gives the same draws at every training point: NoiseTunnel
    (SmoothGrad) draws with torch.normal."""
    fn = METHODS[name]
    s = method_seed(name, seed)
    torch.manual_seed(s)
    np.random.seed(s)
    model.eval()
    f = ExplainedOutput(model)
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).requires_grad_()
    bg = torch.from_numpy(np.asarray(background, dtype=np.float32))
    base = bg.mean(0, keepdim=True)
    tgt = 0 if target is None else torch.as_tensor(np.asarray(target), dtype=torch.long)
    return fn(f, xt, base, bg, tgt).detach().numpy()
