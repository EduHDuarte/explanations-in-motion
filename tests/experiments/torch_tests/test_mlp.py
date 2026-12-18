import warnings

import numpy as np
import pytest
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier, MLPRegressor

from eim.experiments.mlp import SklearnAdam, build_mlp, glorot_init_, train_epoch

EPOCHS = 3
SEED = 7


def _data(task, n=450, p=5):
    # 450 rows: batches of 200, 200 and 50, so the partial batch is covered.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, p))
    score = x[:, 0] - 2 * x[:, 1] + np.sin(3 * x[:, 2])
    if task == "regression":
        return x, score
    if task == "binary":
        return x, (score > 0).astype(np.int64)
    return x, np.digitize(score, [-1.0, 1.0]).astype(np.int64)


def _sklearn(task, x, y):
    cls = MLPRegressor if task == "regression" else MLPClassifier
    model = cls(random_state=SEED, shuffle=False, max_iter=EPOCHS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(x, y)


def _torch(task, x, y):
    n_out = len(np.unique(y)) if task == "multiclass" else 1
    model = build_mlp(x.shape[1], n_out).double()
    glorot_init_(model, np.random.RandomState(SEED))
    opt = SklearnAdam(model.parameters())
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(y)
    batches = [np.arange(k, min(k + 200, len(x))) for k in range(0, len(x), 200)]
    curve = [train_epoch(model, opt, xt, yt, task, batches) for _ in range(EPOCHS)]
    return model, curve


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_mlp_matches_scikit_learn_with_the_same_initial_weights_and_batches(task):
    x, y = _data(task)
    ref = _sklearn(task, x, y)

    model, curve = _torch(task, x, y)

    np.testing.assert_allclose(curve, ref.loss_curve_, rtol=1e-10)
    linears = [m for m in model if isinstance(m, torch.nn.Linear)]
    for lin, coef, intercept in zip(linears, ref.coefs_, ref.intercepts_, strict=True):
        np.testing.assert_allclose(lin.weight.detach().numpy().T, coef, atol=1e-10)
        np.testing.assert_allclose(lin.bias.detach().numpy(), intercept, atol=1e-10)
