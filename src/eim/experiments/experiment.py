"""Shared setup of a run: the random streams, the explained rows and the
model-agnostic explanations at one training point. Imports neither torch nor
xgboost, so the MLP and XGBoost runs can both use it."""

from dataclasses import dataclass

import numpy as np

from eim.experiments import agnostic

# Up to 100 holdout rows are explained; a smaller holdout is explained whole.
MAX_EXPLAINED = 100


@dataclass(frozen=True)
class ExplainParams:
    """Background rows from the training set, KernelSHAP and LIME samples,
    and permutation repeats."""

    n_background: int
    kernel_shap_samples: int
    lime_samples: int
    permutation_repeats: int


# The child of SeedSequence(seed) that each random stream of a run draws from.
# Child 3 is reserved for eim.experiments.gradients, which spawns its method
# seeds from it.
STREAMS = {
    "split": 0,
    "rows": 1,
    "permutation": 2,
    "kernel_shap": 4,
    "lime": 5,
    "init": 6,
    "batches": 7,
    "bootstrap": 8,
}


def stream_seed(name: str, seed: int) -> int:
    """The integer seed of stream name, for libraries that take an int."""
    ss = np.random.SeedSequence(seed, spawn_key=(STREAMS[name],))
    return int(ss.generate_state(1)[0])


def fix_rows(d: dict, params: ExplainParams, seed: int) -> dict[str, np.ndarray]:
    """The explained rows (up to MAX_EXPLAINED, at random from the holdout)
    and the background (at random from the training set), drawn from the
    "rows" stream, as model input x and as column view z. The same rows are
    explained at every training point."""
    rng = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(STREAMS["rows"],))
    )
    n_explain = min(MAX_EXPLAINED, len(d["x_holdout"]))
    explain = rng.choice(len(d["x_holdout"]), n_explain, replace=False)
    background = rng.choice(len(d["x_train"]), params.n_background, replace=False)
    return {
        "y_explain": d["y_holdout"][explain],
        "x_explain": d["x_holdout"][explain],
        "z_explain": d["z_holdout"][explain],
        "background": d["x_train"][background],
        "z_background": d["z_train"][background],
    }


def explained_output(out: np.ndarray, target=None) -> np.ndarray:
    """The output the methods explain, from the model's raw output: itself
    for one output, else the centered logit of class target (one class, or one
    per row); see eim.experiments.gradients."""
    out = np.asarray(out)
    if out.ndim == 1:
        return out
    if out.shape[1] == 1:
        return out[:, 0]
    centered = out - out.mean(axis=1, keepdims=True)
    if np.ndim(target) == 0:
        return centered[:, target]
    return centered[np.arange(len(out)), target]


AGNOSTIC = ("kernel_shap", "lime", "occlusion", "permutation")

LOSSES = {
    "regression": "squared_error",
    "binary": "log_loss",
    "multiclass": "multiclass_log_loss",
}


def aggregate(phi: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Sum the attributions of each group of model inputs (a one-hot block)
    along the last axis, for the gradient methods and TreeSHAP."""
    return np.stack([phi[..., g].sum(axis=-1) for g in groups], axis=-1)


def agnostic_explanations(
    predict: agnostic.Predict,
    arrays: dict,
    params: ExplainParams,
    seed: int,
    task: str,
    methods=None,
) -> dict[str, np.ndarray]:
    """The four model-agnostic methods at one training point (only those in
    methods, if given), one value per original attribute.

    predict takes the model input x and returns the raw output (logits for
    more than two classes). KernelSHAP, LIME and permutation run on the column
    view z, decoded to x inside the prediction, so a one-hot block is one
    attribute (one player for KernelSHAP; shuffled as a whole for
    permutation). Occlusion sets each block to the background mean of x, the
    baseline of IG. For more classes, KernelSHAP, LIME and occlusion explain
    the centered logit of each row's class, KernelSHAP and LIME taking the rows
    of one class at a time. The callers pass the same seed at every point, so
    KernelSHAP and LIME draw the same samples at every point and the change
    between points comes from the model. The permutation importance is
    computed on the whole holdout with the loss of the task. arrays holds a
    prepared data set (eim.experiments.data.prepare) and the rows of fix_rows.
    """
    enc = arrays["encoder"]
    z, cls = arrays["z_explain"], arrays["y_explain"]
    # One seed per sampling method: the three libraries use MT19937, and the
    # same integer would give them the same base numbers.
    ks_seed, lime_seed, perm_seed = (
        stream_seed(name, seed) for name in ("kernel_shap", "lime", "permutation")
    )
    want = set(AGNOSTIC if methods is None else methods)
    classes = np.unique(cls) if task == "multiclass" else [None]
    out = {}
    if "kernel_shap" in want:
        out["kernel_shap"] = np.empty(z.shape)
    if "lime" in want:
        out["lime"] = np.empty(z.shape)
    for c in classes if want & {"kernel_shap", "lime"} else []:
        rows = slice(None) if c is None else cls == c

        def predict_c(zz, c=c):
            return explained_output(predict(enc.decode(zz)), c)

        if "kernel_shap" in want:
            out["kernel_shap"][rows] = agnostic.kernel_shap(
                predict_c,
                z[rows],
                arrays["z_background"],
                params.kernel_shap_samples,
                ks_seed,
            )
        if "lime" in want:
            out["lime"][rows] = agnostic.lime_weights(
                predict_c,
                z[rows],
                arrays["z_train"],
                params.lime_samples,
                None,
                lime_seed,
                enc.categorical,
            )
    if "occlusion" in want:
        out["occlusion"] = agnostic.occlusion(
            lambda xx: explained_output(predict(xx), cls),
            arrays["x_explain"],
            arrays["background"].mean(axis=0),
            enc.groups,
        )
    if "permutation" in want:
        out["permutation"] = agnostic.permutation(
            lambda zz: predict(enc.decode(zz)),
            arrays["z_holdout"],
            np.asarray(arrays["y_holdout"], dtype=float),
            params.permutation_repeats,
            perm_seed,
            LOSSES[task],
        )
    return out


def stack(per_point: list[dict[str, np.ndarray]], points: np.ndarray) -> dict:
    """One array per method, indexed by training point first."""
    out = {name: np.stack([d[name] for d in per_point]) for name in per_point[0]}
    out["points"] = np.asarray(points)
    return out
