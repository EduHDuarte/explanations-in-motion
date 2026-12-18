"""Does the growth of the permutation importance after the validation minimum
come from the growth of the output scale (more confident logits)? For each
finished run of the thesis corpus, at the minimum and at the last saved point:
the output scale on the explained rows (and on the holdout), the validation
loss and accuracy from history.json, the permutation importance with
cross-entropy recomputed (it must reproduce explanations.npz) and with accuracy.

    uv run python -m eim.experiments.logit_scale run mlp ROOT OUT [--threads 2]
    uv run python -m eim.experiments.logit_scale run xgb ROOT OUT
    uv run python -m eim.experiments.logit_scale summary OUT

The MLP and XGBoost run in separate processes (see eim.experiments.boosting).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eim.experiments.experiment import LOSSES, stream_seed
from eim.experiments.run import ORDER, _model_class, _setup

# The thesis corpus; California and sparse parity are not in it.
CORPUS = (
    "iris",
    "vehicle",
    "breast_cancer",
    "spambase",
    "synthetic",
    "adult",
    "puma32h",
)


def output_scale(out: np.ndarray, task: str) -> float:
    """RMS of the row-centered logits (multiclass) or of the log-odds (binary),
    standard deviation of the prediction (regression); out is the raw output
    (the margin for XGBoost)."""
    out = np.asarray(out, dtype=np.float64)
    if task == "regression":
        return float(out.std())
    if out.ndim == 2:
        out = out - out.mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean(out**2)))


def permutation_accuracy(predict, x, y, n_repeats: int, seed: int, task: str):
    """Permutation importance as the drop in accuracy: the same call as
    agnostic.permutation (same rows, labels, repeats and seed), another scorer."""
    from sklearn.inspection import permutation_importance

    class _Wrapped:
        def fit(self, *_):
            return self

        def predict(self, xx):
            return predict(xx)

    def accuracy(est, xx, yy):
        z = est.predict(xx)
        pred = (z > 0).astype(int) if z.ndim == 1 else z.argmax(axis=1)
        return float(np.mean(pred == yy))

    return permutation_importance(
        _Wrapped(), x, y, scoring=accuracy, n_repeats=n_repeats, random_state=seed
    ).importances_mean


def _run(dataset: str, model: str, seed: int, run_dir: Path, threads) -> dict:
    from eim.experiments.agnostic import permutation

    meta = json.loads((run_dir / "meta.json").read_text())
    hist = json.loads((run_dir / "history.json").read_text())
    expl = np.load(run_dir / "explanations.npz")
    points = [int(meta["min_point"]), int(expl["points"][-1])]
    a, params = _setup(dataset, seed)
    task = a["task"]
    m = _model_class(model, dataset).saved(a, run_dir, points[0], threads)
    enc, y = a["encoder"], np.asarray(a["y_holdout"], dtype=float)
    perm_seed = stream_seed("permutation", seed)
    row = {"dataset": dataset, "model": model, "seed": seed, "task": task}
    stored = expl["permutation"]
    for tag, p in zip(("min", "final"), points, strict=True):
        m.load(p)
        i = hist["points"].index(p)
        pred = lambda zz: m.predict(enc.decode(zz))  # noqa: E731
        ce = permutation(
            pred, a["z_holdout"], y, params.permutation_repeats, perm_seed, LOSSES[task]
        )
        want = stored[list(expl["points"]).index(p)]
        row |= {
            f"point_{tag}": p,
            f"ce_reproduction_error_{tag}": float(np.max(np.abs(ce - want))),
            f"scale_explained_{tag}": output_scale(m.predict(a["x_explain"]), task),
            f"scale_holdout_{tag}": output_scale(m.predict(a["x_holdout"]), task),
            f"val_loss_{tag}": hist["holdout"][i],
            f"train_loss_{tag}": hist["train"][i],
            f"perm_ce_norm_{tag}": float(np.linalg.norm(want)),
            f"perm_ce_norm_recomputed_{tag}": float(np.linalg.norm(ce)),
        }
        if task != "regression":
            acc = permutation_accuracy(
                pred, a["z_holdout"], y, params.permutation_repeats, perm_seed, task
            )
            row |= {
                f"val_acc_{tag}": hist["holdout_acc"][i],
                f"perm_acc_norm_{tag}": float(np.linalg.norm(acc)),
            }
    return row


def run(model: str, root: Path, out: Path, threads=None, tol: float = 1e-9) -> None:
    if model == "mlp" and threads is not None:
        import torch

        torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, mdl in ORDER:
        if mdl != model or dataset not in CORPUS:
            continue
        for run_dir in sorted((root / f"{dataset}-{mdl}").glob("seed-*")):
            seed = int(run_dir.name.split("-")[1])
            r = _run(dataset, mdl, seed, run_dir, threads)
            worst = max(
                r["ce_reproduction_error_min"], r["ce_reproduction_error_final"]
            )
            print(f"{dataset}-{mdl} seed {seed}: ce reproduction error {worst:.2e}")
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"runs-{model}.csv", index=False)
    errors = ["ce_reproduction_error_min", "ce_reproduction_error_final"]
    bad = df[(df[errors] > tol).any(axis=1)]
    if len(bad):
        raise SystemExit(
            f"cross-entropy importance does not reproduce "
            f"explanations.npz (tolerance {tol}):\n"
            f"{bad[['dataset', 'seed', *errors]]}"
        )


RATIOS = {
    "scale_explained": "scale_ratio",
    "scale_holdout": "scale_holdout_ratio",
    "perm_ce_norm": "perm_ce_ratio",
    "perm_acc_norm": "perm_acc_ratio",
    "val_loss": "val_loss_ratio",
}


def summary(out: Path) -> None:
    df = pd.concat(
        [pd.read_csv(out / f"runs-{m}.csv") for m in ("mlp", "xgb")], ignore_index=True
    )
    for col, name in RATIOS.items():
        if f"{col}_min" in df:
            df[name] = df[f"{col}_final"] / df[f"{col}_min"]
    df.to_csv(out / "runs.csv", index=False)
    cols = [c for c in RATIOS.values() if c in df]
    g = df.groupby(["dataset", "model"], sort=False)[cols]
    s = pd.concat(
        {"median": g.median(), "min": g.min(), "max": g.max(), "n": g.count()},
        axis=1,
    )
    s.columns = [f"{c}_{stat}" for stat, c in s.columns]
    s.to_csv(out / "summary.csv")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(g.agg(["median", "min", "max"]).round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("model", choices=("mlp", "xgb"))
    r.add_argument("root", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--threads", type=int, default=None)
    s = sub.add_parser("summary")
    s.add_argument("out", type=Path)
    args = p.parse_args()
    if args.cmd == "run":
        run(args.model, args.root, args.out, args.threads)
    else:
        summary(args.out)


if __name__ == "__main__":
    main()
