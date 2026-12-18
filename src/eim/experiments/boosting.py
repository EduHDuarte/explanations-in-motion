"""XGBoost training with per-round loss curves, and TreeSHAP by rounds.

One booster is saved; training point t is the model made of its first t trees.
Never import this module in the same process as torch: both load their own
libomp, and on macOS a process that uses both segfaults, whatever the import
order (torch 2.15.0 and xgboost 3.4.1).
"""

from pathlib import Path

import numpy as np
import xgboost as xgb

# The xgboost 3.4.1 default metric of each objective (Booster.save_config());
# rmse is squared so that the regression loss is the MSE of the MLP. The error
# metric beside it only evaluates; it does not change training.
METRICS = {
    "reg:squarederror": ("rmse", None),
    "binary:logistic": ("logloss", "error"),
    "multi:softprob": ("mlogloss", "merror"),
}


def train_xgb(
    params: dict,
    x: np.ndarray,
    y: np.ndarray,
    x_holdout: np.ndarray,
    y_holdout: np.ndarray,
    rounds: int,
    out_path: Path | None = None,
) -> dict[str, list]:
    """Train rounds boosting rounds with xgboost.train; save the booster when
    out_path is given.

    The losses come from evals_result, one per round: point t is the model of
    the first t trees, so the points start at 1, not at 0 as for the MLP.
    For classification, holdout_acc is the holdout accuracy at each point.
    """
    if "eval_metric" in params:
        raise ValueError("leave eval_metric unset: the objective default is used")
    loss_name, error_name = METRICS[params["objective"]]
    metrics = [loss_name] if error_name is None else [loss_name, error_name]
    dtrain, dhold = xgb.DMatrix(x, label=y), xgb.DMatrix(x_holdout, label=y_holdout)
    result: dict = {}
    booster = xgb.train(
        {**params, "eval_metric": metrics},
        dtrain,
        num_boost_round=rounds,
        evals=[(dtrain, "train"), (dhold, "holdout")],
        evals_result=result,
        verbose_eval=False,
    )
    hist: dict[str, list] = {"points": list(range(1, rounds + 1))}
    for split, values in result.items():
        loss = values[loss_name]
        hist[split] = [v**2 for v in loss] if loss_name == "rmse" else list(loss)
    if error_name is not None:
        hist["holdout_acc"] = [1 - e for e in result["holdout"][error_name]]
    if out_path is not None:
        booster.save_model(str(out_path))
    return hist


def treeshap(
    booster: xgb.Booster, x: np.ndarray, rounds: int, target: np.ndarray | None = None
) -> np.ndarray:
    """TreeSHAP of the first rounds trees on the margin (pred_contribs with
    iteration_range), without the bias column. For a multiclass model, the
    attributions of the centered margin of each row's class (target): the
    centered margin is linear in the class margins, so its TreeSHAP is the same
    combination of theirs. rounds = 0 would mean every tree in xgboost, so it
    is rejected, and so is a rounds beyond the trained trees."""
    if not 1 <= rounds <= booster.num_boosted_rounds():
        raise ValueError("need 1 <= rounds <= number of trained rounds")
    contrib = booster.predict(
        xgb.DMatrix(x), pred_contribs=True, iteration_range=(0, rounds)
    )[..., :-1]
    if contrib.ndim == 2:
        return contrib
    centered = contrib - contrib.mean(axis=1, keepdims=True)
    return centered[np.arange(len(x)), np.asarray(target)]
