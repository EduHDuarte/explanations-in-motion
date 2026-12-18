"""Where the stability rules of two related works date the explanation of our
series, against the minimum of the validation loss, and how far the explanation
is from the final one at that date.

    uv run python -m eim.thesis.stability_rules

Both rules are applied to the global permutation importance of every run (mean
of 5 repeats, not normalized), one vector per recorded point, and read
"consecutive epochs" as consecutive recorded points of the grid:

* Tekawade: the drift is the L2 norm of the raw difference between consecutive
  vectors; the explanation has converged when the drift stays strictly below
  twice the median of all the drifts of the run for five consecutive points,
  and the date is the first of those five points (the paper gives the date,
  epoch 2, as the start of the window).
* Dhayalkar: the change into a point is one minus the Spearman correlation
  between it and the previous point (undefined for a constant vector: the
  median skips it and a window with it does not fire); the date is the point
  at which the first of the two changes of the first window ends, a window
  being two consecutive changes whose mean is at or below the median of all the
  changes of the run.

Implementation details: the ratio of a date to the minimum uses the epoch or
round of the two points, not their index in the grid, and is undefined when the
minimum is at epoch 0; the position before, at or after the minimum compares
their indices. The angle at a date is that between the explanation there and
the final one; its noise is the quadratic mean of the noises of the two points,
each the angle between the explanation and its replicate; it is undefined where
the date is the last point. Medians are over the runs in which the rule fires.

The variants (the date at the fifth point, the rules on the dense prefix of the
grid, and the drift and the change divided by the step) go to the appendix.
Writes ``figures/resultados/stability-rules.pdf`` and
``tables/stability-rules.tex``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from eim.thesis import measures as ms
from eim.thesis import paths, results, style

FIGURE = results.FIGURES / "stability-rules.pdf"
TABLE = paths.TABLES / "stability-rules.tex"
WINDOW = 5  # Tekawade: consecutive drifts below the threshold
FACTOR = 2.0  # Tekawade: the threshold is this many medians of the drifts
# the rules of the main text, then the references and the variants
MAIN = ("tekawade", "dhayalkar")
VARIANTS = (
    "tekawade_last",
    "tekawade_dense",
    "dhayalkar_dense",
    "tekawade_rate",
    "dhayalkar_rate",
)
RULES = (*MAIN, "patience", "minimum", *VARIANTS)
RULE_LABELS = {
    "tekawade": "Tekawade",
    "dhayalkar": "Dhayalkar",
    "tekawade_last": "Tekawade, fifth of the five points",
    "tekawade_dense": "Tekawade, dense prefix",
    "dhayalkar_dense": "Dhayalkar, dense prefix",
    "tekawade_rate": "Tekawade, drift per step",
    "dhayalkar_rate": "Dhayalkar, change per step",
}
FIGURE_STYLE = {
    "tekawade": {"marker": "D", "facecolor": style.BLACK, "color": style.BLACK},
    "dhayalkar": {"marker": "v", "facecolor": style.GREY, "color": style.GREY},
    "patience": results.SERIES_STYLE["patience"],
}
FIGURE_LABELS = {
    "tekawade": "Tekawade",
    "dhayalkar": "Dhayalkar",
    "patience": "patience (model returned)",
}
OFFSETS = {"tekawade": -0.27, "dhayalkar": 0.0, "patience": 0.27}
JITTER = 0.04  # rows: the spread of the dots of one series in one row


# --- the rules --------------------------------------------------------------


def dense_length(points) -> int:
    """How many points the grid has before its first jump of the step: the
    recorded points are every epoch or round at the start."""
    gaps = np.diff(np.asarray(points))
    bad = np.flatnonzero(gaps != 1)
    return int(bad[0] + 1) if len(bad) else len(points)


def _steps(points, n: int) -> np.ndarray:
    return np.diff(np.asarray(points)[:n]).astype(float)


def tekawade(vectors, points, *, last=False, dense=None, per_step=False) -> int | None:
    """Index of the first of the five consecutive points whose drifts are below
    twice the median of the drifts, or ``None``.

    ``last`` dates the fifth of the five points instead of the first; ``dense``
    keeps only that many points of the grid, for the drifts and for the median;
    ``per_step`` divides each drift by the step of the grid."""
    n = len(vectors) if dense is None else dense
    v = np.asarray(vectors, float)[:n]
    drift = np.linalg.norm(np.diff(v, axis=0), axis=1)
    if per_step:
        drift = drift / _steps(points, n)
    if len(drift) < WINDOW:
        return None
    below = drift < FACTOR * np.median(drift)  # drift[j] enters point j + 1
    for j in range(WINDOW - 1, len(drift)):
        if below[j - WINDOW + 1 : j + 1].all():
            return j + 1 if last else j - WINDOW + 2
    return None


def changes(vectors) -> np.ndarray:
    """One minus the Spearman correlation between each point and the previous
    one; NaN where a vector is constant."""
    v = np.asarray(vectors, float)
    return np.array([1.0 - ms.spearman(v[i], v[i - 1]) for i in range(1, len(v))])


def dhayalkar(vectors, points, *, dense=None, per_step=False) -> int | None:
    """Index of the point at which the first change ends, in the first window of
    two consecutive changes whose mean is at or below the median of all the
    changes, or ``None``. A window with an undefined change does not fire and
    the median skips it."""
    n = len(vectors) if dense is None else dense
    d = changes(np.asarray(vectors, float)[:n])
    if per_step:
        d = d / _steps(points, n)
    if np.isnan(d).all():
        return None
    threshold = np.nanmedian(d)
    for j in range(len(d) - 1):  # d[j] enters point j + 1
        if (d[j] + d[j + 1]) / 2 <= threshold:
            return j + 1
    return None


def position(date: int, minimum: int) -> str:
    """Whether a date comes before, at or after the minimum, by recorded point."""
    return "before" if date < minimum else ("at" if date == minimum else "after")


# --- the distance to the final explanation ----------------------------------


def _cosine_distance(a, b) -> float:
    return 1.0 - ms.cosine(a, b)


def angle_to_final(vectors, replicate, index: int) -> tuple[float, float]:
    """The angle in degrees from the explanation at ``index`` to the last one,
    and the noise of that angle: the quadratic mean of the two noises, each the
    distance of the explanation to its replicate. Undefined at the last point,
    which is not compared with itself."""
    last = len(vectors) - 1
    if index == last:
        return float("nan"), float("nan")
    distance = _cosine_distance(vectors[index], vectors[last])
    noise = np.sqrt(
        (
            _cosine_distance(vectors[index], replicate[index]) ** 2
            + _cosine_distance(vectors[last], replicate[last]) ** 2
        )
        / 2
    )
    return (
        results.own_unit("cosine", max(distance, 0.0), 0),
        results.own_unit("cosine", max(float(noise), 0.0), 0),
    )


def _entry(index, vectors, replicate, points, tmin: int) -> dict:
    if index is None:
        return {"fires": False, "index": None, "position": None} | {
            k: np.nan for k in ("date_point", "ratio", "angle", "floor")
        }
    points = np.asarray(points)
    angle, floor = angle_to_final(vectors, replicate, index)
    ratio = points[index] / points[tmin] if points[tmin] > 0 else np.nan
    return {
        "fires": True,
        "index": int(index),
        "position": position(index, tmin),
        "date_point": int(points[index]),
        "ratio": float(ratio),
        "angle": angle,
        "floor": floor,
    }


def run_row(vectors, replicate, points, tmin: int, patience: int | None) -> dict:
    """Every rule of one run: its date as an index of the grid, and the
    position, ratio of the date to the point of the minimum and angle to the
    final explanation at that date. ``patience`` is the index of the model the
    rule returns, or ``None``."""
    dense = dense_length(points)
    index = {
        "tekawade": tekawade(vectors, points),
        "dhayalkar": dhayalkar(vectors, points),
        "patience": patience,
        "minimum": tmin,
        "tekawade_last": tekawade(vectors, points, last=True),
        "tekawade_dense": tekawade(vectors, points, dense=dense),
        "dhayalkar_dense": dhayalkar(vectors, points, dense=dense),
        "tekawade_rate": tekawade(vectors, points, per_step=True),
        "dhayalkar_rate": dhayalkar(vectors, points, per_step=True),
    }
    return {
        rule: _entry(index[rule], vectors, replicate, points, tmin) for rule in RULES
    }


def run_rows(runs: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """One row per run and rule, for the tabular datasets and the two models."""
    out = []
    keep = runs["dataset"].isin(results.DATASETS) & runs["model"].isin(results.MODELS)
    for _, run in runs[keep].iterrows():
        d = results.run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        points = e["points"].astype(int)
        vectors = e[results.METHOD].astype(float)
        replicate = np.load(d / "permutation_replicate.npz")[results.METHOD]
        tmin = results.read_point(points, run, "holdout_min")
        patience = results.read_point(points, run, "patience")
        row = run_row(vectors, replicate.astype(float), points, tmin, patience)
        for rule, entry in row.items():
            out.append(
                {
                    "dataset": run["dataset"],
                    "model": run["model"],
                    "seed": int(run["seed"]),
                    "rule": rule,
                    **entry,
                }
            )
    return pd.DataFrame(out)


# --- the summaries ----------------------------------------------------------


def _stats(group: pd.DataFrame) -> pd.Series:
    fired = group[group["fires"]]
    n = fired["position"].value_counts()
    return pd.Series(
        {
            "runs": len(group),
            "fire": len(fired),
            "before": int(n.get("before", 0)),
            "at": int(n.get("at", 0)),
            "after": int(n.get("after", 0)),
            "ratio": fired["ratio"].median(),
            "angle": fired["angle"].median(),
            "floor": fired["floor"].median(),
            "n_angle": int(fired["angle"].notna().sum()),
        }
    )


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per rule over all the runs: how many fire, how many fire before, at and
    after the minimum, and the medians over the runs that fire of the ratio of
    the date to the minimum, of the angle to the final explanation at the date
    and of the noise of that angle."""
    return rows.groupby("rule").apply(_stats, include_groups=False)


def pair_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """The same, per dataset, model and rule."""
    return rows.groupby(["dataset", "model", "rule"]).apply(
        _stats, include_groups=False
    )


# --- the table --------------------------------------------------------------


def write_table(rows: pd.DataFrame, path=TABLE) -> Path:
    """The two rules and their variants, over all the runs."""
    s = summary(rows)
    spec, rules = results._groups((1, 3, 1, 2))
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\hline",
        " & \\multicolumn{3}{c}{date against the minimum} & & "
        "\\multicolumn{2}{c}{angle to the final} \\\\",
        rules,
        "rule & before & at & after & median ratio & median & noise \\\\",
        "\\hline",
    ]
    for rule in (*MAIN, *VARIANTS):
        r = s.loc[rule]
        lines.append(
            f"{RULE_LABELS[rule]} & {int(r['before'])} & {int(r['at'])} & "
            f"{int(r['after'])} & {r['ratio']:.2f} & {r['angle']:.1f}$^\\circ$ & "
            f"{r['floor']:.1f}$^\\circ$ \\\\"
        )
        if rule == "dhayalkar":
            lines.append("\\hline")
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# --- the figure -------------------------------------------------------------


def figure(rows: pd.DataFrame) -> Figure:
    """One row per pair, one dot per seed at the date of each rule over the
    point of the validation minimum, on a log axis; the line at 1 is the
    minimum."""
    style.apply()
    pairs = results.pairs()
    fig, ax = plt.subplots(figsize=style.figsize("full", 1.0), layout="constrained")
    rng = np.random.default_rng(0)
    for y, (dataset, model) in enumerate(pairs):
        for rule, s in FIGURE_STYLE.items():
            g = rows[
                (rows["dataset"] == dataset)
                & (rows["model"] == model)
                & (rows["rule"] == rule)
                & rows["fires"]
            ]
            g = g[g["ratio"] > 0]
            ax.scatter(
                g["ratio"],
                y + OFFSETS[rule] + rng.uniform(-JITTER, JITTER, len(g)),
                s=14,
                marker=s["marker"],
                facecolors=s["facecolor"],
                edgecolors=s["color"],
                linewidths=0.6,
                label=FIGURE_LABELS[rule] if y == 0 else None,
                zorder=3,
            )
    ax.axvline(
        1.0,
        color=style.BLACK,
        linestyle=style.reference("validation_minimum").linestyle,
        linewidth=2 / 3 * matplotlib.rcParams["lines.linewidth"],
        zorder=1,
        label="validation minimum",
    )
    ax.set_xscale("log")
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([results.pair_label(*p) for p in pairs])
    ax.set_ylim(len(pairs) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("date / point of the validation minimum (log scale)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, handletextpad=0.2)
    return fig


def write_all() -> list[Path]:
    matplotlib.use("agg")
    rows = run_rows(results.load("runs"))
    fig = figure(rows)
    paths_ = [style.save(fig, FIGURE), write_table(rows)]
    plt.close(fig)
    return paths_


if __name__ == "__main__":
    for p in write_all():
        print(p)
    table = run_rows(results.load("runs"))
    pd.set_option("display.width", 200)
    print(summary(table).round(2))
