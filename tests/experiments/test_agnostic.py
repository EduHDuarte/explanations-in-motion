import numpy as np

from eim.experiments.agnostic import kernel_shap, lime_weights, occlusion, permutation

W = np.array([2.0, -1.0, 0.0, 0.5])


def _linear(x):
    return x @ W + 1.0


def _data(n, seed):
    return np.random.default_rng(seed).normal(size=(n, 4))


def test_occlusion_of_a_linear_model_is_weight_times_distance_to_baseline():
    x, baseline = _data(5, 0), np.full(4, 0.3)

    np.testing.assert_allclose(occlusion(_linear, x, baseline), W * (x - baseline))


def test_kernel_shap_of_a_linear_model_is_its_exact_shapley_values():
    bg, x = _data(50, 1), _data(3, 2)

    phi = kernel_shap(_linear, x, bg, n_samples=200, seed=0)

    np.testing.assert_allclose(phi, W * (x - bg.mean(axis=0)), atol=1e-6)


def test_lime_recovers_the_signed_weights_per_training_deviation():
    scale = np.array([1.0, 2.0, 1.0, 0.5])
    train, x = _data(2000, 3) * scale, _data(2, 4)

    weights = lime_weights(_linear, x, train, n_samples=4000, kernel_width=None, seed=0)

    np.testing.assert_allclose(
        weights, np.tile(W * train.std(axis=0), (2, 1)), atol=0.05
    )


def test_permutation_log_loss_matches_scikit_learn_on_the_probabilities():
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.inspection import permutation_importance

    class Logistic(ClassifierMixin, BaseEstimator):
        classes_ = np.array([0, 1])

        def fit(self, *_):
            return self

        def predict_proba(self, xx):
            p = 1 / (1 + np.exp(-_linear(xx)))
            return np.column_stack([1 - p, p])

    x = _data(300, 6)
    y = (_linear(x) + np.random.default_rng(7).normal(size=300) > 0).astype(int)

    imp = permutation(_linear, x, y, n_repeats=3, seed=0, loss="log_loss")

    ref = permutation_importance(
        Logistic(), x, y, scoring="neg_log_loss", n_repeats=3, random_state=0
    )
    np.testing.assert_allclose(imp, ref.importances_mean, rtol=1e-9)


def test_lime_gives_a_categorical_column_the_effect_of_its_level():
    rng = np.random.default_rng(5)
    train = np.column_stack([rng.normal(size=2000), rng.integers(0, 4, 2000)])

    def predict(z):
        return 0.5 * z[:, 0] + 2.0 * (z[:, 1] == 3)

    x = np.array([[0.0, 3.0]])
    weights = lime_weights(predict, x, train, 4000, None, seed=0, categorical=[1])

    # Column 1: the change from "same level (3)" to any other level.
    np.testing.assert_allclose(weights[0], [0.5 * train[:, 0].std(), 2.0], atol=0.05)


def test_permutation_multiclass_log_loss_matches_scikit_learn():
    from scipy.special import softmax
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.inspection import permutation_importance

    w = np.random.default_rng(8).normal(size=(4, 3))

    class Softmax(ClassifierMixin, BaseEstimator):
        classes_ = np.array([0, 1, 2])

        def fit(self, *_):
            return self

        def predict_proba(self, xx):
            return softmax(xx @ w, axis=1)

    x = _data(300, 9)
    y = np.random.default_rng(10).integers(0, 3, 300)

    imp = permutation(
        lambda z: z @ w, x, y, n_repeats=3, seed=0, loss="multiclass_log_loss"
    )

    ref = permutation_importance(
        Softmax(), x, y, scoring="neg_log_loss", n_repeats=3, random_state=0
    )
    np.testing.assert_allclose(imp, ref.importances_mean, rtol=1e-9)
