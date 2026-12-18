import numpy as np
import pytest
import xgboost as xgb

from eim.experiments.boosting import train_xgb, treeshap


def _data(n=400, p=4, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1]).astype(np.float32)
    return x[:300], y[:300], x[300:], y[300:]


def test_regression_loss_is_the_mse_of_the_first_t_trees(tmp_path):
    x, y, xv, yv = _data()
    hist = train_xgb(
        {"objective": "reg:squarederror"}, x, y, xv, yv, 20, tmp_path / "m"
    )
    booster = xgb.Booster(model_file=str(tmp_path / "m"))

    pred = booster.predict(xgb.DMatrix(xv), iteration_range=(0, 5))

    assert hist["points"][4] == 5
    assert hist["holdout"][4] == pytest.approx(np.mean((pred - yv) ** 2), rel=1e-4)


def test_multiclass_loss_is_the_cross_entropy_of_the_first_t_trees(tmp_path):
    x, y, xv, yv = _data()
    y, yv = np.digitize(y, [-1, 1]), np.digitize(yv, [-1, 1])
    params = {"objective": "multi:softprob", "num_class": 3}
    hist = train_xgb(params, x, y, xv, yv, 10, tmp_path / "m")
    booster = xgb.Booster(model_file=str(tmp_path / "m"))

    p = booster.predict(xgb.DMatrix(xv), iteration_range=(0, 4))

    ce = -np.mean(np.log(p[np.arange(len(yv)), yv]))
    assert hist["holdout"][3] == pytest.approx(ce, rel=1e-4)
    assert hist["holdout_acc"][3] == pytest.approx(np.mean(p.argmax(1) == yv))


def test_treeshap_of_the_first_t_trees_sums_to_their_margin(tmp_path):
    x, y, xv, yv = _data()
    y, yv = (y > 0).astype(np.int64), (yv > 0).astype(np.int64)
    train_xgb({"objective": "binary:logistic"}, x, y, xv, yv, 10, tmp_path / "m")
    booster = xgb.Booster(model_file=str(tmp_path / "m"))
    dm = xgb.DMatrix(xv)

    margin = booster.predict(dm, output_margin=True, iteration_range=(0, 4))
    bias = booster.predict(dm, pred_contribs=True, iteration_range=(0, 4))[:, -1]
    phi = treeshap(booster, xv, rounds=4)

    np.testing.assert_allclose(phi.sum(axis=1) + bias, margin, atol=1e-4)
    assert not np.allclose(phi, treeshap(booster, xv, rounds=10))
    with pytest.raises(ValueError):
        treeshap(booster, xv, rounds=0)


def test_multiclass_treeshap_sums_to_the_centered_margin_of_each_row_class(tmp_path):
    x, y, xv, yv = _data()
    y, yv = np.digitize(y, [-1, 1]), np.digitize(yv, [-1, 1])
    params = {"objective": "multi:softprob", "num_class": 3}
    train_xgb(params, x, y, xv, yv, 10, tmp_path / "m")
    booster = xgb.Booster(model_file=str(tmp_path / "m"))
    dm = xgb.DMatrix(xv)
    rows = np.arange(len(yv))

    def centered(a):
        return (a - a.mean(axis=1, keepdims=True))[rows, yv]

    margin = booster.predict(dm, output_margin=True, iteration_range=(0, 6))
    bias = booster.predict(dm, pred_contribs=True, iteration_range=(0, 6))[..., -1]
    phi = treeshap(booster, xv, rounds=6, target=yv)

    np.testing.assert_allclose(
        phi.sum(axis=1) + centered(bias), centered(margin), atol=1e-4
    )
