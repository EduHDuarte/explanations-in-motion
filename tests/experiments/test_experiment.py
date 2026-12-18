import numpy as np

from eim.experiments.data import prepare
from eim.experiments.experiment import ExplainParams, agnostic_explanations, fix_rows

PARAMS = ExplainParams(20, 300, 300, 2)


def _numeric(n, p=12, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    return prepare(x, x[:, 0], [], "regression", seed=0)


def _categorical(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)).astype(object)
    x[:, 1] = rng.choice(["a", "b", "c"], size=n)
    return prepare(x, rng.normal(size=n), [1], "regression", seed=0)


def _linear(d, seed=1):
    w = np.random.default_rng(seed).normal(size=d["x_train"].shape[1])
    return w, lambda x: x @ w


def _block_sums(values, groups):
    return np.stack([values[:, g].sum(axis=1) for g in groups], axis=1)


def test_a_holdout_under_100_rows_is_explained_whole_and_a_larger_one_in_100():
    small = fix_rows(_numeric(150), PARAMS, seed=0)
    large = fix_rows(_numeric(1000), PARAMS, seed=0)

    assert len(small["x_explain"]) == 30
    assert len(large["x_explain"]) == 100
    assert len(np.unique(large["x_explain"][:, 0])) == 100


def test_the_same_seed_gives_the_same_sampled_explanations_at_every_point():
    # 12 attributes and 300 KernelSHAP samples, below the 4094 coalitions, so
    # KernelSHAP samples instead of enumerating.
    d = _numeric(250)
    w = np.random.default_rng(0).normal(size=12)

    def predict(x):
        return np.tanh(x @ w) + x[:, 0] * x[:, 1]

    def run(seed):
        arrays = d | fix_rows(d, PARAMS, seed=0)
        return agnostic_explanations(predict, arrays, PARAMS, seed, "regression")

    first, second, other = run(0), run(0), run(1)
    for name in ("kernel_shap", "lime", "permutation"):
        np.testing.assert_array_equal(first[name], second[name])
        assert not np.array_equal(first[name], other[name])


def test_kernel_shap_and_occlusion_treat_a_one_hot_column_as_one_block():
    d = _categorical()
    arrays = d | fix_rows(d, PARAMS, seed=0)
    w, predict = _linear(d)
    x, bg = arrays["x_explain"], arrays["background"]
    groups = d["encoder"].groups

    phi = agnostic_explanations(predict, arrays, PARAMS, 0, "regression")

    # For a linear model, the Shapley value of a block against the background
    # is the sum over its columns of w * (x - background mean).
    exact = _block_sums(w * (x - bg.mean(axis=0)), groups)
    assert phi["kernel_shap"].shape == phi["occlusion"].shape == (len(x), 3)
    np.testing.assert_allclose(phi["kernel_shap"], exact, atol=1e-6)
    np.testing.assert_allclose(phi["occlusion"], exact, atol=1e-6)


def test_multiclass_methods_explain_the_centered_logit_of_each_row_class():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 4))
    y = rng.integers(0, 3, 300)
    d = prepare(x, y, [], "multiclass", seed=0)
    arrays = d | fix_rows(d, PARAMS, seed=0)
    w = rng.normal(size=(4, 3))
    xe, bg, cls = arrays["x_explain"], arrays["background"], arrays["y_explain"]

    phi = agnostic_explanations(lambda z: z @ w, arrays, PARAMS, 0, "multiclass")

    # Linear logits: the centered logit of class c has weights w_c - mean_k w_k.
    wc = (w - w.mean(axis=1, keepdims=True))[:, cls].T
    exact = wc * (xe - bg.mean(axis=0))
    np.testing.assert_allclose(phi["kernel_shap"], exact, atol=1e-6)
    np.testing.assert_allclose(phi["occlusion"], exact, atol=1e-6)
