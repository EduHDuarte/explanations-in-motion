"""Pilot of the training budget: the loss curves of every data set and model
at seed 0, without explanations, up to a fixed ceiling, and the budget the
criterion below gives.

The budget is three times the point of least holdout loss over the run to the
ceiling, so the minimum falls in the first third. The literal reading (the
least N whose own minimum falls in its first third) is reported beside it, for
information only. A run with budget N is exactly the first N epochs or rounds
of the long run (same seed, no schedule), so both readings come from the one
curve.

    uv run python -m eim.experiments.pilot run OUT     # one process per pair
    uv run python -m eim.experiments.pilot report OUT  # figure and tables
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from eim.experiments.data import LOADERS, load

CEILING = {"mlp": 10_000, "xgb": 10_000}
SEED = 0
MODELS = ("mlp", "xgb")
OBJECTIVES = {
    "regression": "reg:squarederror",
    "binary": "binary:logistic",
    "multiclass": "multi:softprob",
}


def budget(points: np.ndarray, losses: np.ndarray, ceiling: int) -> dict:
    """The budget of one curve (holdout loss at every point up to ceiling).

    status is "ok" when three times the point of the minimum fits in the
    ceiling, "min_after_first_third" when the loss rose but the minimum is
    past the first third, and "no_rise" when the minimum is the last point;
    in the last two the budget is the ceiling. "min_at_start" (the untrained
    MLP is the best point) has no budget.
    """
    points, losses = np.asarray(points), np.asarray(losses, dtype=float)
    i = int(np.argmin(losses))
    m = int(points[i])
    if m == 0:
        status, b = "min_at_start", None
    elif i == len(losses) - 1:
        status, b = "no_rise", ceiling
    elif 3 * m > ceiling:
        status, b = "min_after_first_third", ceiling
    else:
        status, b = "ok", 3 * m
    prefix_min = np.minimum.accumulate(losses)
    first_min = np.array(
        [
            points[np.argmax(losses[: k + 1] == prefix_min[k])]
            for k in range(len(losses))
        ]
    )
    ok = np.flatnonzero((3 * first_min <= points) & (points >= 1))
    literal = int(points[ok[0]]) if len(ok) else None
    return {
        "min_point": m,
        "min_loss": float(losses[i]),
        "budget": b,
        "status": status,
        "literal_budget": literal,
    }


def _train(model: str, dataset: str, out: Path) -> None:
    """Train one pair and write history.json and meta.json; imports only the
    library of the model (torch and xgboost never share a process)."""
    out.mkdir(parents=True, exist_ok=False)
    d = load(dataset, SEED)
    start = time.time()
    if model == "mlp":
        from eim.experiments.mlp import output_size, train_mlp

        n_out = output_size(d["task"], d["n_classes"])
        hist = train_mlp(
            d["task"],
            n_out,
            d["x_train"],
            d["y_train"],
            d["x_holdout"],
            d["y_holdout"],
            CEILING["mlp"],
            SEED,
        )
        lib = {"torch": version("torch")}
    else:
        from eim.experiments.boosting import train_xgb

        params = {"objective": OBJECTIVES[d["task"]], "seed": SEED}
        if d["task"] == "multiclass":
            params["num_class"] = d["n_classes"]
        hist = train_xgb(
            params,
            d["x_train"],
            d["y_train"],
            d["x_holdout"],
            d["y_holdout"],
            CEILING["xgb"],
        )
        lib = {"xgboost": version("xgboost")}
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    meta = {
        "model": model,
        "dataset": dataset,
        "seed": SEED,
        "ceiling": CEILING[model],
        "task": d["task"],
        "n_train": len(d["y_train"]),
        "n_holdout": len(d["y_holdout"]),
        "n_features": d["x_train"].shape[1],
        "seconds": round(time.time() - start, 1),
        "commit": commit,
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scikit-learn": version("scikit-learn"),
        **lib,
    }
    # history.json last: _run takes a pair with it as finished.
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps(hist))


def _run(root: Path) -> None:
    """Every pair in turn, each in its own process; finished pairs are kept."""
    for dataset in LOADERS:
        for model in MODELS:
            out = root / f"{dataset}-{model}"
            if (out / "history.json").exists():
                continue
            print(f"{dataset} {model}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eim.experiments.pilot",
                    "train",
                    model,
                    dataset,
                    str(out),
                ],
                check=True,
            )


def reference(dataset: str) -> dict:
    """The simple reference on the same prepared data: logistic regression
    (scikit-learn defaults, max_iter raised to converge) for classification,
    least squares for regression. Holdout metric (accuracy or R^2) and loss
    (cross-entropy or MSE, as in the curves)."""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import log_loss

    d = load(dataset, SEED)
    xt, yt, xh, yh = d["x_train"], d["y_train"], d["x_holdout"], d["y_holdout"]
    if d["task"] == "regression":
        mse = float(np.mean((LinearRegression().fit(xt, yt).predict(xh) - yh) ** 2))
        return {"metric": r2(mse, yh), "loss": mse}
    model = LogisticRegression(max_iter=10_000).fit(xt, yt)
    return {
        "metric": float(model.score(xh, yh)),
        "loss": float(log_loss(yh, model.predict_proba(xh), labels=model.classes_)),
    }


def r2(mse: float, y_holdout: np.ndarray) -> float:
    return 1.0 - mse / float(np.var(y_holdout))


def performance(hist: dict, point: int, y_holdout: np.ndarray, task: str) -> dict:
    """Holdout metric (accuracy, or R^2 from the MSE) and loss at one point."""
    i = hist["points"].index(point)
    loss = hist["holdout"][i]
    metric = r2(loss, y_holdout) if task == "regression" else hist["holdout_acc"][i]
    return {"metric": metric, "loss": loss}


def _performance_table(root: Path, rows: list[dict]) -> list[str]:
    budgets = {(x["dataset"], x["model"]): x for x in rows}
    lines = [
        "Holdout metric (accuracy; R^2 for regression) and, in brackets, holdout "
        "loss, at the minimum of the holdout loss and at the end of the budget.",
        "",
        "| dataset | metric | reference | MLP at min | MLP at budget "
        "| XGB at min | XGB at budget |",
        "|---|---|---|---|---|---|---|",
    ]
    out = []
    for dataset in LOADERS:
        d = load(dataset, SEED)
        ref = reference(dataset)
        cells = [f"{ref['metric']:.3f} ({ref['loss']:.3f})"]
        entry = {"dataset": dataset, "reference": ref}
        for model in MODELS:
            hist = json.loads(
                (root / f"{dataset}-{model}" / "history.json").read_text()
            )
            b = budgets[(dataset, model)]
            for label, point in (
                ("min", b["min_point"]),
                ("budget", b["budget"] or b["min_point"]),
            ):
                perf = performance(hist, point, d["y_holdout"], d["task"])
                entry[f"{model}_{label}"] = perf
                cells.append(f"{perf['metric']:.3f} ({perf['loss']:.3f})")
        metric = "R2" if d["task"] == "regression" else "accuracy"
        lines.append(f"| {dataset} | {metric} | " + " | ".join(cells) + " |")
        out.append(entry)
    (root / "performance.json").write_text(json.dumps(out, indent=2))
    return lines


def _report(root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    fig, axes = plt.subplots(len(LOADERS), 2, figsize=(9, 2.0 * len(LOADERS)))
    for r, dataset in enumerate(LOADERS):
        for c, model in enumerate(MODELS):
            out = root / f"{dataset}-{model}"
            hist = json.loads((out / "history.json").read_text())
            meta = json.loads((out / "meta.json").read_text())
            pts = np.asarray(hist["points"])
            b = budget(pts, hist["holdout"], meta["ceiling"])
            rows.append(
                {"dataset": dataset, "model": model, **b, "seconds": meta["seconds"]}
            )
            ax = axes[r, c]
            ax.plot(pts, hist["train"], color="#2a78d6", lw=1.2, label="train")
            ax.plot(pts, hist["holdout"], color="#eb6834", lw=1.2, label="holdout")
            ax.axvline(b["min_point"], color="#52514e", lw=0.8, ls=":")
            if b["status"] == "ok":
                ax.axvline(b["budget"], color="#52514e", lw=0.8, ls="--")
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlim(pts[0], meta["ceiling"])
            lo = min(min(hist["train"]), min(hist["holdout"]))
            ax.set_ylim(max(lo, 0) * 0.9, np.percentile(hist["holdout"], 99) * 1.1)
            ax.set_title(
                f"{dataset}, {model.upper()}: min {b['min_point']}, "
                f"budget {b['budget']} ({b['status']})",
                fontsize=8,
            )
            ax.tick_params(labelsize=7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.grid(alpha=0.2, lw=0.5)
    axes[0, 0].legend(fontsize=7, frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch (MLP) / round (XGBoost), symlog", fontsize=8)
    fig.supylabel("loss (cross-entropy or MSE)", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "pilot-curves.pdf")
    fig.savefig(root / "pilot-curves.png", dpi=150)
    (root / "budgets.json").write_text(json.dumps(rows, indent=2))
    lines = [
        "| dataset | model | min point | min holdout loss | budget | status "
        "| literal budget | seconds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        lines.append(
            f"| {x['dataset']} | {x['model']} | {x['min_point']} "
            f"| {x['min_loss']:.4f} | {x['budget']} | {x['status']} "
            f"| {x['literal_budget']} | {x['seconds']} |"
        )
    (root / "budgets.md").write_text("\n".join(lines) + "\n")
    perf = _performance_table(root, rows)
    (root / "performance.md").write_text("\n".join(perf) + "\n")
    print("\n".join([*lines, "", *perf]))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("model", choices=MODELS)
    t.add_argument("dataset", choices=list(LOADERS))
    t.add_argument("out", type=Path)
    for name in ("run", "report"):
        sub.add_parser(name).add_argument("root", type=Path)
    a = p.parse_args()
    if a.cmd == "train":
        _train(a.model, a.dataset, a.out)
    elif a.cmd == "run":
        _run(a.root)
    else:
        _report(a.root)


if __name__ == "__main__":
    main()
