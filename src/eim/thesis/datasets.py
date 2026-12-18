"""The eight datasets, as the Datasets chapter's summary table.

Reads the ``meta.json`` of the budget pilot (the first seed) for the size of the
training split and of the holdout and for the number of model inputs, and writes
``tables/datasets.tex`` (only the ``tabular``; the chapter adds the caption).
The source, rows, original features and classes are those of ``SOURCES``; a run
that disagrees with them, or two models of one dataset that disagree, are
refused. Sparse parity is not in the pilot, so its row comes from ``SOURCES``
alone.

Run with ``uv run python -m eim.thesis.datasets``.
"""

from __future__ import annotations

import json
from pathlib import Path

from eim.thesis import paths
from eim.thesis.budget_pilot import DATASET_LABELS, DATASETS, MODELS, thousands

TABLE = paths.TABLES / "datasets.tex"

# dataset -> (source, rows, original features, classes; None for regression)
SOURCES = {
    "iris": ("scikit-learn", 150, 4, 3),
    "vehicle": ("OpenML 54", 846, 18, 4),
    "breast_cancer": ("scikit-learn", 569, 30, 2),
    "spambase": ("OpenML 44", 4601, 57, 2),
    "synthetic": ("generated", 8000, 20, 2),
    "adult": ("UCI", 32561, 14, 2),
    "puma32h": ("OpenML 308", 8192, 32, None),
}
# Its own split in halves and raw bits, one input per bit
PARITY = {"source": "generated", "train": 1000, "holdout": 1000, "bits": 43}
# The one dataset whose model inputs differ from its features (one-hot)
ONE_HOT = {"adult"}
COLUMNS = (
    "dataset",
    "source",
    "rows",
    "training",
    "holdout",
    "features",
    "inputs",
    "task",
)


def _task(classes: int | None) -> tuple[str, str]:
    """(task as the runs record it, task as the table shows it)."""
    if classes is None:
        return "regression", "regression"
    return ("binary" if classes == 2 else "multiclass"), f"{classes} classes"


def _sizes(root: Path, dataset: str) -> tuple[int, int, int]:
    """(training rows, holdout rows, model inputs), the same for both models."""
    _, rows, features, classes = SOURCES[dataset]
    seen = set()
    for model in MODELS:
        m = json.loads((Path(root) / f"{dataset}-{model}" / "meta.json").read_text())
        if m["task"] != _task(classes)[0]:
            raise ValueError(f"{dataset}: task {m['task']} is not that of SOURCES")
        seen.add((m["n_train"], m["n_holdout"], m["n_features"]))
    if len(seen) > 1:
        raise ValueError(f"{dataset}: the models disagree on the sizes {sorted(seen)}")
    train, holdout, inputs = seen.pop()
    if train + holdout != rows:
        raise ValueError(f"{dataset}: {train + holdout} rows instead of {rows}")
    if dataset not in ONE_HOT and inputs != features:
        raise ValueError(f"{dataset}: {inputs} inputs for {features} features")
    return train, holdout, inputs


def _row(label, source, train, holdout, features, inputs, classes) -> dict[str, str]:
    return {
        "dataset": label,
        "source": source,
        "rows": thousands(train + holdout),
        "training": thousands(train),
        "holdout": thousands(holdout),
        "features": str(features),
        "inputs": str(inputs),
        "task": _task(classes)[1],
    }


def table_rows(root: Path) -> list[dict[str, str]]:
    """One row per dataset, in the order of the chapter, sparse parity last."""
    rows = []
    for d in DATASETS:
        source, _, features, classes = SOURCES[d]
        train, holdout, inputs = _sizes(root, d)
        rows.append(
            _row(DATASET_LABELS[d], source, train, holdout, features, inputs, classes)
        )
    p = PARITY
    bits = p["bits"]
    rows.append(
        _row("Sparse parity", p["source"], p["train"], p["holdout"], bits, bits, 2)
    )
    return rows


def write_table(root: Path, path: Path | str = TABLE) -> Path:
    """Write the rows as a LaTeX ``tabular``; the chapter adds the caption."""
    lines = [
        "\\begin{tabular}{llrrrrrl}",
        "\\hline",
        " & ".join(COLUMNS) + " \\\\",
        "\\hline",
    ]
    lines += [" & ".join(r[c] for c in COLUMNS) + " \\\\" for r in table_rows(root)]
    lines += ["\\hline", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    print(write_table(paths.pilot_runs_dir()))
