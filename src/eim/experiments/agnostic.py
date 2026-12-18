"""Model-agnostic explanation methods, over a numpy prediction function.

They take predict(x) -> one value per row (the prediction for regression, the
log-odds for classification), so the same code explains a torch model and an
XGBoost model without importing either. The method parameters (background,
number of samples, kernel width, repeats) are passed in.
"""

from collections.abc import Callable

import numpy as np

Predict = Callable[[np.ndarray], np.ndarray]


def occlusion(
    predict: Predict,
    x: np.ndarray,
    baseline: np.ndarray,
    groups: list[list[int]] | None = None,
) -> np.ndarray:
    """Per attribute, f(x) minus f(x with that attribute set to the baseline);
    the tabular form of occlusion, as captum.attr.FeatureAblation. With
    groups, each group of columns (a one-hot block) is set at once and gets
    one value."""
    groups = [[j] for j in range(x.shape[1])] if groups is None else groups
    fx = predict(x)
    out = np.empty((len(x), len(groups)))
    for k, g in enumerate(groups):
        xg = x.copy()
        xg[:, g] = baseline[g]
        out[:, k] = fx - predict(xg)
    return out


def kernel_shap(
    predict: Predict, x: np.ndarray, background: np.ndarray, n_samples: int, seed: int
) -> np.ndarray:
    """shap.KernelExplainer with the given background rows, identity link.

    l1_reg=False: shap's default, "num_features(10)", keeps only 10 attributes
    and sets the others to zero, which would drop 4 of the 14 of Adult.
    """
    import shap

    np.random.seed(seed)  # KernelExplainer samples coalitions with np.random
    explainer = shap.KernelExplainer(predict, background)
    return np.asarray(
        explainer.shap_values(x, nsamples=n_samples, l1_reg=False, silent=True)
    )


def lime_weights(
    predict: Predict,
    x: np.ndarray,
    train: np.ndarray,
    n_samples: int,
    kernel_width: float | None,
    seed: int,
    categorical: list[int] | None = None,
) -> np.ndarray:
    """Coefficients of LIME's local linear model per attribute
    (lime.lime_tabular.LimeTabularExplainer in regression mode, continuous
    attributes not discretized). LIME fits on attributes scaled by the training
    deviation, so a coefficient is the change per training deviation of the
    attribute. Samples are drawn around the training mean (LIME's default,
    sample_around_instance=False). The local model is LIME's default,
    Ridge(alpha=1) on the "auto" feature selection, which with num_features
    equal to the number of attributes keeps all of them. kernel_width None is
    LIME's default, 0.75 * sqrt(number of attributes). The categorical
    columns (level indices) are sampled from their training frequencies, and
    their coefficient is that of "same level as the explained row", LIME's
    treatment of categorical features. A level absent from the training rows
    is never sampled, so its coefficient rests on the explained row alone."""
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        train,
        mode="regression",
        discretize_continuous=False,
        kernel_width=kernel_width,
        categorical_features=categorical,
        random_state=seed,
    )
    p = x.shape[1]
    out = np.zeros(x.shape)
    for i, row in enumerate(x):
        exp = explainer.explain_instance(
            row, predict, num_features=p, num_samples=n_samples
        )
        # In regression mode LIME stores the fit under label 1 and its negation
        # under label 0 (lime_tabular.py, explain_instance).
        for j, w in exp.local_exp[1]:
            out[i, j] = w
    return out


def permutation(
    predict: Predict,
    x: np.ndarray,
    y: np.ndarray,
    n_repeats: int,
    seed: int,
    loss: str,
) -> np.ndarray:
    """Global importance: mean increase of the loss when one attribute is
    shuffled (sklearn.inspection.permutation_importance). loss is
    "squared_error" (regression), "log_loss" (binary cross-entropy of the
    log-odds against the 0/1 label) or "multiclass_log_loss" (cross-entropy of
    the logits against the class), the training losses of the models. The
    importance can be negative when shuffling helps by chance."""
    from scipy.special import logsumexp
    from sklearn.inspection import permutation_importance

    class _Wrapped:
        def fit(self, *_):
            return self

        def predict(self, xx):
            return predict(xx)

    def neg_squared_error(est, xx, yy):
        return -float(np.mean((est.predict(xx) - yy) ** 2))

    def neg_log_loss(est, xx, yy):
        # Binary cross-entropy on the log-odds z, log(1 + e^z) - y z, in float64:
        # through the sigmoid, large float32 margins round p to 0 or 1 and the
        # loss gets clipped.
        z = np.asarray(est.predict(xx), dtype=np.float64)
        return -float(np.mean(np.logaddexp(0.0, z) - yy * z))

    def neg_multiclass_log_loss(est, xx, yy):
        z = np.asarray(est.predict(xx), dtype=np.float64)
        picked = z[np.arange(len(z)), np.asarray(yy, dtype=int)]
        return -float(np.mean(logsumexp(z, axis=1) - picked))

    scorers = {
        "squared_error": neg_squared_error,
        "log_loss": neg_log_loss,
        "multiclass_log_loss": neg_multiclass_log_loss,
    }
    if loss not in scorers:
        raise ValueError(f"unknown loss {loss!r}")
    result = permutation_importance(
        _Wrapped(), x, y, scoring=scorers[loss], n_repeats=n_repeats, random_state=seed
    )
    return result.importances_mean
