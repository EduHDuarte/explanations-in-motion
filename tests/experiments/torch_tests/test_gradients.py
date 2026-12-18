import numpy as np
import torch
from torch import nn

from eim.experiments.experiment import STREAMS, stream_seed
from eim.experiments.gradients import METHODS, ExplainedOutput, attribute, method_seed


def _model(n_out):
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, n_out))


def _x(n=6, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 4)).astype(np.float32)


def _gap(model, x, baseline):
    f = ExplainedOutput(model)
    with torch.no_grad():
        return (f(torch.from_numpy(x)) - baseline(f)).numpy()[:, 0]


def test_integrated_gradients_is_complete_against_the_background_mean(monkeypatch):
    import eim.experiments.gradients as g

    # Enough steps to make the quadrature error of the ReLU kinks small (2.5e-4
    # at 2000 steps; 7e-3 at captum's default 50 on this network).
    monkeypatch.setattr(g, "IG_STEPS", 2000)
    model, x, bg = _model(1), _x(), _x(20, seed=1)
    gap = _gap(model, x, lambda f: f(torch.from_numpy(bg.mean(0)[None])))

    phi = attribute("integrated_gradients", model, x, bg, seed=0)

    np.testing.assert_allclose(phi.sum(axis=1), gap, atol=1e-3)


def test_deeplift_shap_is_complete_against_the_mean_background_output():
    model, x, bg = _model(1), _x(), _x(20, seed=1)
    gap = _gap(model, x, lambda f: f(torch.from_numpy(bg)).mean())

    phi = attribute("deeplift_shap", model, x, bg, seed=0)

    np.testing.assert_allclose(phi.sum(axis=1), gap, atol=1e-4)


def test_smoothgrad_draws_the_same_noise_for_the_same_seed():
    model, x, bg = _model(1), _x(), _x(20, seed=1)

    torch.manual_seed(1)
    first = attribute("smoothgrad", model, x, bg, seed=0)
    torch.manual_seed(2)
    second = attribute("smoothgrad", model, x, bg, seed=0)

    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, attribute("saliency", model, x, bg, seed=0))


def test_every_random_stream_of_a_run_has_its_own_seed():
    seeds = [stream_seed(name, 0) for name in STREAMS]
    seeds += [method_seed(name, 0) for name in METHODS]

    assert len(set(seeds)) == len(seeds)


def test_deeplift_shap_is_complete_on_the_centered_logit_of_each_row_class():
    model, x, bg = _model(3), _x(), _x(20, seed=1)
    target = np.array([0, 1, 2, 2, 1, 0])
    with torch.no_grad():

        def centered(z):
            out = model(torch.from_numpy(z))
            return (out - out.mean(dim=1, keepdim=True)).numpy()

        fx = centered(x)[np.arange(6), target]
        fbg = centered(bg)[:, target].mean(axis=0)

    phi = attribute("deeplift_shap", model, x, bg, seed=0, target=target)

    np.testing.assert_allclose(phi.sum(axis=1), fx - fbg, atol=1e-4)
