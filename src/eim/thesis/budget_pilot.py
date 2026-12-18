"""The training budget pilot: the loss curves of every pair and its table.

Reads the budget pilot (seed 0, losses only, up to the ceiling of 10,000 epochs
or rounds) and writes the Method chapter's figure
``figures/metodo/budget-curves.pdf`` and table ``tables/budget.tex`` under the
output directory (only the ``tabular``; the chapter adds the caption), for the
seven tabular datasets of the text.

The table's last column is the performance guard of the ten seeds, from
``guard.csv`` in the analysis tables of the runs (``<data>/analysis/full``): the
median over the seeds of the holdout score at the minimum of the validation loss
less the score of the simple reference on the same split, in points (accuracy,
or R^2 for regression).

Each panel shows the whole curve up to the ceiling, with the validation
minimum dashed and the budget, three times the minimum up to the ceiling,
dash-dotted. The vertical axis is linear from 0; its top is 1.1 times the
larger of the highest validation loss after the minimum and twice the minimum,
so the rise after the minimum stays in view and a curve without a rise still
shows its last stretch. The first points can lie above the window.

Run with ``uv run python -m eim.thesis.budget_pilot``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eim.thesis import paths, style

FIGURE = paths.FIGURES / "metodo" / "budget-curves.pdf"
TABLE = paths.TABLES / "budget.tex"

DATASETS = (
    "iris",
    "vehicle",
    "breast_cancer",
    "spambase",
    "synthetic",
    "adult",
    "puma32h",
)
DATASET_LABELS = {
    "iris": "Iris",
    "vehicle": "Vehicle",
    "breast_cancer": "Breast Cancer",
    "spambase": "Spambase",
    "synthetic": "Synthetic",
    "adult": "Adult",
    "puma32h": "Puma32H",
}
MODELS = ("mlp", "xgb")
MODEL_LABELS = {"mlp": "MLP", "xgb": "XGBoost"}
STEP_LABELS = {"mlp": "epoch", "xgb": "round"}
STATUS_LABELS = {
    "ok": "",
    "no_rise": "no rise",
    "min_after_first_third": "late minimum",
}
# The note on a budget, in the table: no rise, or a minimum after the first third
MARKS = {"ok": "", "no_rise": "$^\\dagger$", "min_after_first_third": "$^\\ddagger$"}
HEADROOM = 1.1
SEEDS = 10  # the guard is over the ten seeds of every pair
HEIGHT = 7.2  # inches: seven rows of panels and the caption on one page


def thousands(n: int) -> str:
    return f"{n:,}"


def y_upper(val: np.ndarray, min_index: int) -> float:
    """Top of the window: the rise after the minimum, or at least twice it."""
    val = np.asarray(val)
    return HEADROOM * max(float(val[min_index:].max()), 2 * float(val[min_index]))


def _budgets(root: Path) -> dict[tuple[str, str], dict]:
    return {
        (b["dataset"], b["model"]): b
        for b in json.loads((root / "budgets.json").read_text())
    }


def _history(root: Path, dataset: str, model: str) -> dict[str, np.ndarray]:
    h = json.loads((root / f"{dataset}-{model}" / "history.json").read_text())
    return {k: np.asarray(h[k]) for k in ("points", "train", "holdout")}


def _min_index(h: dict[str, np.ndarray], min_point: int) -> int:
    """Index of the recorded minimum, checked against the history itself."""
    k = int(np.argmin(h["holdout"]))
    if h["points"][k] != min_point:
        raise ValueError(
            f"budgets.json gives the minimum at {min_point}, "
            f"the history at {h['points'][k]}"
        )
    return k


def _cell(entry: dict) -> str:
    return f"{entry['metric']:.3f} ({entry['loss']:.3f})"


def guard_differences(
    analysis: Path, seeds: int = SEEDS
) -> dict[tuple[str, str], float]:
    """Median over the seeds of the score at the minimum less the reference
    score of the same seed, in points, per dataset and model, from ``guard.csv``;
    every pair must have ``seeds`` seeds.

    The model and its reference share the split of a seed, so each difference
    is paired before the median: the split changes how hard the holdout is.
    """
    path = Path(analysis) / "guard.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is absent: write it with the guard command of "
            "eim.experiments.analysis (python -m eim.experiments.analysis guard)"
        )
    paired = pd.read_csv(path).assign(
        diff=lambda d: 100 * (d["score_at_min"] - d["reference"])
    )
    groups = paired.groupby(["dataset", "model"])
    counts = groups.size()
    if (counts != seeds).any():
        short = counts[counts != seeds].to_dict()
        raise ValueError(f"the guard needs {seeds} seeds per pair: {short}")
    diff = groups["diff"].median()
    return {key: float(v) for key, v in diff.items()}


def _difference(d: float | None) -> str:
    """The guard in points, signed; a dash where it is missing."""
    if d is None:
        return "--"
    if round(d, 1) == 0:
        return "0.0"
    return f"${d:+.1f}$"


def table_rows(root: Path) -> list[dict[str, str]]:
    """One row per pair: minimum, budget, status, literal reading, performance."""
    budgets = _budgets(root)
    perf = {
        p["dataset"]: p for p in json.loads((root / "performance.json").read_text())
    }
    rows = []
    for d in DATASETS:
        for m in MODELS:
            b, p = budgets[(d, m)], perf[d]
            literal = b["literal_budget"]
            rows.append(
                {
                    "dataset": DATASET_LABELS[d],
                    "model": MODEL_LABELS[m],
                    "minimum": thousands(b["min_point"]),
                    "budget": thousands(b["budget"]),
                    "status": STATUS_LABELS[b["status"]],
                    "mark": MARKS[b["status"]],
                    "literal": "---" if literal is None else thousands(literal),
                    "at_min": _cell(p[f"{m}_min"]),
                    "at_end": _cell(p[f"{m}_budget"]),
                    "reference": _cell(p["reference"]),
                }
            )
    return rows


def write_table(
    root: Path,
    path: Path | str = TABLE,
    guard: dict[tuple[str, str], float] | None = None,
) -> Path:
    """Write the pilot table as a LaTeX ``tabular``; the chapter adds the caption.

    The last column is the guard of the ten seeds (``guard_differences``), keyed
    by dataset and model; a pair without it shows a dash.
    """
    guard = {} if guard is None else guard
    labels = {v: k for k, v in DATASET_LABELS.items()}
    models = {v: k for k, v in MODEL_LABELS.items()}
    columns = (
        "dataset",
        "model",
        "minimum",
        "budget",
        "literal",
        "at_min",
        "at_end",
        "reference",
    )
    header = (
        "dataset & model & min. & budget & literal & at min. & at budget"
        " & reference & diff."
    )
    lines = ["\\begin{tabular}{llrrrrrrr}", "\\hline", header + " \\\\", "\\hline"]
    previous = None
    for r in table_rows(root):
        # the dataset is named once, on the first of its two rows
        cells = [r[c] for c in columns]
        cells.append(_difference(guard.get((labels[r["dataset"]], models[r["model"]]))))
        cells[3] += r["mark"]
        if r["dataset"] == previous:
            cells[0] = ""
        previous = r["dataset"]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def figure(root: Path):
    """A 7 x 2 grid: one row per dataset, the MLP left and XGBoost right."""
    budgets = _budgets(root)
    fig, axes = plt.subplots(
        len(DATASETS),
        len(MODELS),
        figsize=(style.FULL_WIDTH, HEIGHT),
        layout="constrained",
    )
    tr, va = style.loss("train"), style.loss("holdout")
    for i, d in enumerate(DATASETS):
        for j, m in enumerate(MODELS):
            ax, b, h = axes[i, j], budgets[(d, m)], _history(root, d, m)
            ax.plot(h["points"], h["train"], **tr.plot_kwargs())
            ax.plot(h["points"], h["holdout"], **va.plot_kwargs())
            style.vline(ax, b["min_point"], "validation_minimum")
            style.vline(ax, b["budget"], "budget")
            style.epoch_axis(ax)
            k = _min_index(h, b["min_point"])
            ax.set_ylim(0, y_upper(h["holdout"], k))
            label = f"{DATASET_LABELS[d]}, {MODEL_LABELS[m]}"
            style.panel_label(ax, 2 * i + j, label)
            if i == len(DATASETS) - 1:
                ax.set_xlabel(STEP_LABELS[m])
            if j == 0:
                ax.set_ylabel("loss")
    handles = [
        plt.Line2D([], [], **tr.plot_kwargs()),
        plt.Line2D([], [], **va.plot_kwargs()),
        plt.Line2D([], [], **style.reference("validation_minimum").plot_kwargs()),
        plt.Line2D([], [], **style.reference("budget").plot_kwargs()),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    return fig


def build(
    root: Path | None = None,
    figures: Path | str | None = None,
    tables: Path | str | None = None,
    analysis: Path | str | None = None,
) -> tuple[Path, Path]:
    """Write the figure and the table; return their paths."""
    root = paths.pilot_runs_dir() if root is None else Path(root)
    analysis = paths.analysis_dir() if analysis is None else Path(analysis)
    # read first, so a missing guard leaves both files as they were
    guard = guard_differences(analysis)
    fig_path = FIGURE if figures is None else Path(figures) / FIGURE.name
    table_path = TABLE if tables is None else Path(tables) / TABLE.name
    with style.context("thesis"):
        style.save(figure(root), fig_path, pixels=True)
    write_table(root, table_path, guard)
    return fig_path, table_path


if __name__ == "__main__":
    for p in build():
        print(p)
