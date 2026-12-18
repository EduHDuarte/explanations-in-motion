import hashlib

import numpy as np

from eim.experiments.data import load, prepare


def _data(n=500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(loc=3.0, scale=2.0, size=(n, 4))
    y = (rng.random(n) < 0.3).astype(np.int64)
    return x, y


def test_standardization_uses_the_training_rows_only():
    x, y = _data()

    d = prepare(x, y, [], "binary", seed=0)

    np.testing.assert_allclose(d["x_train"].mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(d["x_train"].std(axis=0), 1.0, atol=1e-5)
    train = x[d["train_rows"]]
    expected = (x[d["holdout_rows"]] - train.mean(axis=0)) / train.std(axis=0)
    np.testing.assert_allclose(d["x_holdout"], expected, rtol=1e-5, atol=1e-5)


def test_holdout_is_a_fifth_and_stratified_for_classification():
    x, y = _data()

    d = prepare(x, y, [], "binary", seed=0)

    assert len(d["holdout_rows"]) == 100
    assert abs(d["y_holdout"].mean() - y.mean()) < 1 / 100
    assert not set(d["train_rows"]) & set(d["holdout_rows"])


def test_attributes_constant_on_the_training_rows_are_dropped():
    x, y = _data()
    x[:, 1] = 0.0
    d0 = prepare(x, y, [], "binary", seed=0)
    # Constant on the training rows only: it varies on one holdout row.
    x[d0["holdout_rows"][0], 1] = 5.0

    d = prepare(x, y, [], "binary", seed=0)

    assert d["kept"] == [0, 2, 3]
    assert d["x_train"].shape[1] == d["x_holdout"].shape[1] == 3
    assert np.all(np.isfinite(d["x_holdout"]))


def _categorical():
    x, y = _data()
    x = x.astype(object)
    # "c" appears only in the holdout of seed 0, so its column is dropped.
    x[:, 2] = np.where(np.arange(len(x)) % 3 == 0, "b", "a")
    d0 = prepare(x, y, [2], "binary", seed=0)
    x[d0["holdout_rows"][0], 2] = "c"
    return x, y


def test_categorical_columns_are_one_hot_without_standardization():
    x, y = _categorical()

    d = prepare(x, y, [2], "binary", seed=0)

    enc = d["encoder"]
    assert enc.groups == [[0], [1], [2, 3], [4]]
    np.testing.assert_array_equal(np.unique(d["x_train"][:, 2:4]), [0.0, 1.0])
    np.testing.assert_array_equal(d["x_train"][:, 2:4].sum(axis=1), 1.0)
    # The row with the level unseen in training has no active column.
    assert d["x_holdout"][0, 2:4].sum() == 0.0


def test_the_column_view_decodes_to_the_model_input():
    x, y = _categorical()

    d = prepare(x, y, [2], "binary", seed=0)

    enc = d["encoder"]
    assert d["z_train"].shape[1] == 4
    np.testing.assert_array_equal(enc.decode(d["z_train"]), d["x_train"])
    np.testing.assert_array_equal(enc.decode(d["z_holdout"]), d["x_holdout"])


def test_regression_target_is_standardized_with_the_training_rows_only():
    x, _ = _data()
    y = 5.0 + 3.0 * x[:, 0]

    d = prepare(x, y, [], "regression", seed=0)

    train = y[d["train_rows"]]
    np.testing.assert_allclose(d["y_train"].mean(), 0.0, atol=1e-5)
    np.testing.assert_allclose(d["y_train"].std(), 1.0, atol=1e-5)
    expected = (y[d["holdout_rows"]] - train.mean()) / train.std()
    np.testing.assert_allclose(d["y_holdout"], expected, rtol=1e-5, atol=1e-5)


def test_the_sparse_parity_data_are_pinned():
    # Pinned SHA-256 of x_train, y_train, x_holdout and y_holdout at seeds 0
    # and 1: the data of this scenario must not change.
    digests = {
        0: "ee46e565532f6c9636931d4494d6e3482caebd574e2588166a60a315c3a14065",
        1: "a0fc25aaf04fe0d6247cb46352d8e7037b4114bcf6952373de788ee27aeab995",
    }
    for seed, digest in digests.items():
        d = load("sparse_parity", seed)
        h = hashlib.sha256()
        for key in ("x_train", "y_train", "x_holdout", "y_holdout"):
            h.update(d[key].tobytes())

        assert h.hexdigest() == digest
        assert (d["y_train"] == d["x_train"][:, :3].sum(axis=1) % 2).all()
