"""The figures and tables of the results chapter.

Writes ``figures/resultados/{milestone-readings,ground-truth,trajectory,
norm-ratios}.pdf`` and ``tables/results-{milestones,iris,models,parity}.tex``
plus the appendix tables ``results-readings-<reference>-<milestone>.tex``.

Reads the analysis tables ``readings.csv``, ``runs.csv`` and ``truth.csv``
(``<data>/analysis/full``) and, for what they lack (the noise floor at every
recorded point, the norm of the global vector, the validation loss, the
sparse-parity attributions), the saved runs (``<data>/runs/full``). The main
text uses permutation importance on the seven tabular datasets; sparse parity
enters only the ground-truth figure and its table.

A median is over the seeds of a (dataset, model) pair; a range is the smallest
and largest seed. No threshold is applied to an explanation: the line of a
floor is only a reading guide.

``text_numbers``, ``reading_numbers``, ``explanation_numbers`` and
``discussion_numbers`` return the figures quoted in the prose that appear in no
table or plot.

Run with ``uv run python -m eim.thesis.results``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.figure import Figure

from eim.experiments.metrics import global_vectors
from eim.thesis import measures as ms
from eim.thesis import paths, style

METHOD = "permutation"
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
    "sparse_parity": "Sparse parity",
}
MODELS = ("mlp", "xgb")
MODEL_LABELS = {"mlp": "MLP", "xgb": "XGBoost"}
MEASURES = ("spearman", "cosine", "relative_l2", "jaccard")
MILESTONES = ("holdout_min", "patience", "gl2")
MILESTONE_LABELS = {
    "holdout_min": "validation minimum",
    "patience": "patience",
    "gl2": "GL$_2$",
}
REFERENCE_LABELS = {
    "previous": "previous point",
    "final": "final explanation",
    "holdout_min": "validation minimum",
}
# A floor up to this is zero: the rounding between two exact computations
ZERO_FLOOR = 1e-12
SIGNAL_BITS = (0, 1, 2)
PARITY_BITS = 43
SYNTHETIC_INFORMATIVE = 5
SYNTHETIC_FEATURES = 20
ACCURACY = 0.9  # the accuracy at which sparse parity counts as generalized
SEEDS = 10  # the seeds of every pair; a median over fewer gives their number
TICK_HALF = 0.4  # rows: half the height of the median tick of the main figure
TICK_WIDTH = 1.6  # points: the median tick of the readings figures
TIE_SPREAD = 0.1  # rows: equal values of a series are drawn apart up to this
PANEL_GAP = 0.06  # figure width between the columns of panels, for the counts
# The space between two groups of columns in a table, wider than within a group
GROUP_GAP = "@{\\hspace{8pt}}"
PARITY_METHODS = (
    "permutation",
    "occlusion",
    "lime",
    "kernel_shap",
    "saliency",
    "integrated_gradients",
    "input_x_gradient",
    "smoothgrad",
    "deeplift_shap",
)

FIGURES = paths.FIGURES / "resultados"
TRUTH_FIGURE = FIGURES / "ground-truth.pdf"
MILESTONE_TABLE = paths.TABLES / "results-milestones.tex"
IRIS_TABLE = paths.TABLES / "results-iris.tex"
MODELS_TABLE = paths.TABLES / "results-models.tex"
PARITY_TABLE = paths.TABLES / "results-parity.tex"
IRIS_RUN = ("iris", "mlp", 0)
IRIS_K = 2  # the k of the top-k Jaccard index on Iris
READINGS_TABLE = paths.TABLES / "results-readings-{reference}-{milestone}.tex"
# Per-method label overrides of eim.thesis.style (none needed)
METHOD_LABELS: dict[str, str] = {}


# --- loading ------------------------------------------------------------------


def load(name: str, root: Path | None = None) -> pd.DataFrame:
    """One analysis table, ``readings``, ``runs`` or ``truth``."""
    root = Path(root) if root is not None else paths.analysis_dir()
    return pd.read_csv(root / f"{name}.csv")


def run_dir(dataset: str, model: str, seed: int, root: Path | None = None) -> Path:
    root = Path(root) if root is not None else paths.full_runs_dir()
    return root / f"{dataset}-{model}" / f"seed-{seed}"


def pairs() -> list[tuple[str, str]]:
    return [(d, m) for d in DATASETS for m in MODELS]


def pair_label(dataset: str, model: str) -> str:
    return f"{DATASET_LABELS[dataset]}, {MODEL_LABELS[model]}"


def body(readings: pd.DataFrame) -> pd.DataFrame:
    """The readings of the main text: permutation importance, tabular data."""
    keep = (readings["method"] == METHOD) & readings["dataset"].isin(DATASETS)
    return readings[keep]


def select(
    readings: pd.DataFrame, measure: str, reference: str, milestone: str
) -> pd.DataFrame:
    """The readings of one measure, reference and milestone. A point is not
    compared with itself: a milestone at its reference's point (the minimum at
    the last point, against the final explanation) has no reading."""
    r = readings
    keep = (
        (r["measure"] == measure)
        & (r["reference"] == reference)
        & (r["milestone"] == milestone)
        & (r["point"] != r["ref_point"])
    )
    return r[keep]


def per_seed(
    readings: pd.DataFrame,
    measure: str,
    reference: str,
    milestone: str,
    column: str,
) -> dict[tuple[str, str], np.ndarray]:
    """The value of ``column`` on every seed of each pair, NaN dropped."""
    s = select(readings, measure, reference, milestone)
    out = {}
    for d, m in pairs():
        v = s[(s["dataset"] == d) & (s["model"] == m)][column].to_numpy(float)
        out[(d, m)] = v[np.isfinite(v)]
    return out


def median_range(values) -> tuple[float, float, float, int]:
    """Median, smallest and largest of the finite values, and their count."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"),) * 3 + (0,)
    return float(np.median(v)), float(v.min()), float(v.max()), int(v.size)


# --- numbers in LaTeX ---------------------------------------------------------


def number(x: float, digits: int = 2) -> str:
    """``x`` with ``digits`` significant digits; powers of ten below 0.001;
    a dash for a missing value."""
    if not np.isfinite(x):
        return "--"
    if abs(x) <= ZERO_FLOOR:  # rounding, such as a signed zero of 1 - cos
        return "0"
    if abs(x) < 1e-3:
        mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"
    decimals = max(digits - 1 - int(np.floor(np.log10(abs(x)))), 0)
    text = f"{round(x, decimals):,.{decimals}f}"
    return text if not text.startswith("-") else f"$-${text[1:]}"


def fixed(x: float, decimals: int = 2) -> str:
    if not np.isfinite(x):
        return "--"
    text = f"{x:.{decimals}f}"
    return text if not text.startswith("-") else f"$-${text[1:]}"


def counted(text: str, n: int) -> str:
    """``text`` with its number of seeds as a subscript when fewer than all of
    them entered the median; a cell without seeds keeps its dash."""
    if n == 0 or n >= SEEDS:
        return text
    return f"{text}\\textsubscript{{{n}}}"


def _groups(widths) -> tuple[str, str]:
    """The column specification and the rules under the group titles of a
    table whose first ``widths[0]`` columns are labels and whose other groups
    have ``widths[1:]`` right-aligned columns each."""
    spec = "l" * widths[0] + GROUP_GAP.join("r" * w for w in widths[1:])
    rules, start = [], widths[0] + 1
    for w in widths[1:]:
        rules.append(f"\\cmidrule(lr){{{start}-{start + w - 1}}}")
        start += w
    return spec, "".join(rules)


# --- the change at the minimum: table -----------------------------------------


def milestone_rows(readings: pd.DataFrame, milestone: str = "holdout_min") -> list:
    """Per pair, the median distance to the final explanation at the milestone
    and the median fraction of the full change made, in each measure."""
    r = body(readings)
    dist = {m: per_seed(r, m, "final", milestone, "distance") for m in MEASURES}
    frac = {m: per_seed(r, m, "final", milestone, "fraction") for m in MEASURES}
    rows = []
    for p in pairs():
        rows.append(
            {
                "pair": p,
                "distance": {m: median_range(dist[m][p]) for m in MEASURES},
                "fraction": {m: median_range(frac[m][p]) for m in MEASURES},
            }
        )
    return rows


def _pair_cells(p: tuple[str, str], previous: str | None) -> tuple[str, str]:
    d, m = p
    return (DATASET_LABELS[d] if d != previous else ""), MODEL_LABELS[m]


# --- the change at the minimum: dot plots -------------------------------------


def _pair_axis(ax, labels: list[str], show: bool) -> None:
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels if show else [])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)


def _median_tick(
    ax,
    x: float,
    y: float,
    color: str,
    gid: str | None = None,
    half: float = 0.3,
    outlined: bool = False,
) -> None:
    """A tick at ``x`` over ``y`` ± ``half``; ``outlined`` makes it thicker and
    gives it a thin white outline above the dots, so that it stands out."""
    if np.isfinite(x):
        (line,) = ax.plot([x, x], [y - half, y + half], color=color, linewidth=1.0)
        line.set_gid(gid)
        if outlined:
            outline_tick(line)


def outline_tick(line) -> None:
    """The median tick of the readings figures: thicker than the other lines, on
    top of the dots, with a thin white outline."""
    line.set_linewidth(TICK_WIDTH)
    line.set_zorder(4)
    line.set_path_effects(
        [
            patheffects.withStroke(linewidth=TICK_WIDTH + 1.6, foreground="white"),
            patheffects.Normal(),
        ]
    )


SERIES_STYLE = {
    # previous point hollow grey, final explanation filled black
    "previous": {"marker": "o", "facecolor": "white", "color": style.GREY},
    "final": {"marker": "o", "facecolor": style.BLACK, "color": style.BLACK},
    "holdout_min": {"marker": "o", "facecolor": style.BLACK, "color": style.BLACK},
    "patience": {"marker": "^", "facecolor": "white", "color": style.DARK_GREY},
    "gl2": {"marker": "s", "facecolor": style.LIGHT_GREY, "color": style.GREY},
}


def _spread(values, y: float, spread: float = TIE_SPREAD) -> np.ndarray:
    """The height of each dot of a series: ``y``, with equal values spread
    evenly over ``y`` ± ``spread`` so that each seed shows."""
    v = np.round(np.asarray(values, dtype=float), 9)
    heights = np.full(len(v), float(y))
    for u in np.unique(v):
        same = np.flatnonzero(v == u)
        if len(same) > 1:
            heights[same] = y + np.linspace(-spread, spread, len(same))
    return heights


def _count(ax, y: float, counts, pair: tuple[str, str]) -> None:
    """The number of seeds of each series of a row, in the order of the legend,
    at the right of the axis, where a series has fewer than all of them; the
    text is named after the pair so that a test can read it back."""
    if min(counts) >= SEEDS:
        return
    text = ax.annotate(
        " | ".join(str(n) for n in counts),
        xy=(1.0, y),
        xycoords=("axes fraction", "data"),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=style.SMALL_FONT_SIZE,
        color=style.GREY,
        annotation_clip=False,
    )
    text.set_gid(f"count:{pair[0]}:{pair[1]}")


def _dots(
    ax,
    values,
    y: float,
    key: str,
    label: str | None,
    gid: str | None = None,
    median: float | None = None,
    spread: float = TIE_SPREAD,
    tick: float | None = None,
) -> None:
    """One dot per seed, equal values drawn up to ``spread`` apart, and a tick
    at ``median``, by default that of ``values``; the tick is named ``gid`` so
    that a test can read it back. With ``tick`` the tick is outlined and runs
    over ``y`` ± ``tick``."""
    s = SERIES_STYLE[key]
    ax.scatter(
        values,
        _spread(values, y, spread),
        s=9,
        marker=s["marker"],
        facecolors=s["facecolor"],
        edgecolors=s["color"],
        linewidths=0.6,
        label=label,
        zorder=3,
    )
    if median is None and len(values):
        median = float(np.median(values))
    if median is not None:
        if tick is None:
            _median_tick(ax, median, y, s["color"], gid)
        else:
            _median_tick(ax, median, y, s["color"], gid, tick, outlined=True)


def _top_legend(fig: Figure, ax, ncols: int) -> None:
    """One legend for every panel, above them, so no dot is hidden."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncols=ncols, handletextpad=0.2
    )


# --- the change at the minimum, each measure in its own unit -------------------

# The readings in the order of the main table: the order of the attributes,
# the group of the most important, the proportions and the size (not the order
# of MEASURES)
READINGS = ("spearman", "jaccard", "cosine", "relative_l2")
READING_LABELS = {
    "spearman": "$\\rho$",
    "jaccard": "top-$k$ in common",
    "cosine": "angle",
    "relative_l2": "rel.\\ L2",
}
READING_AXES = {
    "spearman": "Spearman $\\rho$",
    "jaccard": "top-$k$ attributes swapped",
    "cosine": "angle (degrees)",
    "relative_l2": "relative L2 (% of the final norm)",
}


def direction_cue(reference: str) -> str:
    """The line under each panel label of the readings figures: perfect
    agreement is at the left in all of them."""
    return f"(farther from {reference} \N{RIGHTWARDS ARROW})"


def swapped(in_common, k):
    """k minus the attributes in common: the figures draw the top-k reading this
    way so that zero is perfect agreement, as in the other readings. The tables
    keep the attributes in common."""
    return np.asarray(k, dtype=float) - np.asarray(in_common, dtype=float)


def outside_title(measure: str, outside: int, total: int, note: str = "") -> str:
    """The panel title: the question of the reading, then (on a second line, as
    both do not fit on one) the rows whose median is farther from perfect
    agreement than the median noise."""
    return (
        f"{READING_TITLES[measure]}\nabove the noise floor{note}: {outside} of {total}"
    )


# The question each reading answers, as the title of its panel
READING_TITLES = {
    "spearman": "order",
    "jaccard": "top-$k$ set",
    "cosine": "direction",
    "relative_l2": "size",
}
# The reading of two equal explanations; for the attributes in common, it is k
PERFECT = {"spearman": 1.0, "cosine": 0.0, "relative_l2": 0.0}
# The readings that grow as the two explanations get closer
HIGHER_IS_CLOSER = ("spearman", "jaccard")
# Two readings closer than this are equal: the rounding of the conversion
READING_TOLERANCE = 1e-9
READINGS_FIGURE = FIGURES / "milestone-readings.pdf"
# The mark of a pair with fewer than all seeds in the main table
SHORT_MARK = "$^{*}$"
NOISE_BAND = 0.7  # rows: the height of the band of the explainer noise


def own_unit(measure: str, distance, k: int):
    """A distance of the analysis in the measure's own unit: the Spearman
    correlation 1 - d; the attributes the two top-k sets share, 2kJ / (1 + J)
    with J = 1 - d; the angle in degrees, from the chord, which keeps small
    angles exact; the relative L2 distance as a percentage of the norm of the
    final explanation."""
    d = np.asarray(distance, dtype=float)
    if measure == "spearman":
        out = 1.0 - d
    elif measure == "jaccard":
        j = 1.0 - d
        out = 2.0 * k * j / (1.0 + j)
    elif measure == "cosine":
        # a signed zero of 1 - cos is no angle
        out = np.degrees(_angle_of(np.maximum(d, 0.0)))
    else:
        out = 100.0 * d
    return float(out) if np.ndim(out) == 0 else out


def l2_noise(a_t, b_t, a_r, b_r) -> float:
    """The noise of the relative L2 distance from point t to reference r, in
    percent of the norm of the reference like the distance itself: the
    quadratic mean of the distances between each explanation and its replicate
    (``a`` the series, ``b`` its replicate), over the norm of ``a_r``."""
    a_t, b_t, a_r, b_r = (np.asarray(x, dtype=float) for x in (a_t, b_t, a_r, b_r))
    gaps = (np.linalg.norm(a_t - b_t), np.linalg.norm(a_r - b_r))
    return float(100.0 * _quadratic_mean(*gaps) / np.linalg.norm(a_r))


def read_at(milestone: str) -> str:
    """The ``runs.csv`` column with the point at which a milestone is read: the
    validation minimum, or the model a stopping rule restores (the least
    validation loss up to where it fires)."""
    return (
        "holdout_min_point"
        if milestone == "holdout_min"
        else f"{milestone}_restored_point"
    )


def read_point(points, run, milestone: str) -> int | None:
    """Index of the recorded point at which a milestone is read: the validation
    minimum (always recorded) or the first recorded point at or after the model
    a rule restores; ``None`` if the rule does not fire within the recorded
    points."""
    points = np.asarray(points)
    at = run[read_at(milestone)]
    if not np.isfinite(at):
        return None
    i = int(np.searchsorted(points, at, side="left"))
    return i if i < len(points) else None


def recorded_within(points, run, limit: str | None) -> int:
    """How many of the recorded points a run keeps: all of them, or those at or
    before the training point in its ``limit`` column (a shorter budget)."""
    if limit is None:
        return len(points)
    return int(np.searchsorted(np.asarray(points), run[limit], side="right"))


def l2_noise_rows(
    runs: pd.DataFrame,
    root: Path | None = None,
    reference: str = "final",
    milestone: str = "holdout_min",
    method: str = METHOD,
    limit: str | None = None,
) -> pd.DataFrame:
    """Per tabular run, the noise of the relative L2 distance from a loss
    milestone to a reference (the final explanation or the previous recorded
    point), in percent of the norm of the reference like the distance.

    This differs from the analysis floor, which divides each replicate distance
    by the norm of its own point (smaller at the minimum on the MLP). No row for
    a point compared with itself, a rule that does not fire, or a run without
    the method. The replicate is in ``permutation_replicate.npz`` for
    permutation importance and ``sampling_replicate.npz`` for the methods that
    draw random numbers; a local method is read as its global vector on both
    sides. ``limit`` names a ``runs`` column with the last training point to
    keep: the series ends there and the final explanation is the last recorded
    point at or before it."""
    source = "permutation" if method == METHOD else "sampling"
    out = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        if method not in e.files:
            continue
        n = recorded_within(e["points"], run, limit)
        a = global_vectors(e[method][:n])
        t = read_point(e["points"][:n], run, milestone)
        if t is None:
            continue
        r = len(a) - 1 if reference == "final" else t - 1
        if r == t or r < 0:
            continue
        b = global_vectors(np.load(d / f"{source}_replicate.npz")[method][:n])
        out.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "seed": int(run["seed"]),
                "noise": l2_noise(a[t], b[t], a[r], b[r]),
            }
        )
    return pd.DataFrame(out, columns=["dataset", "model", "seed", "noise"])


def unit_rows(
    readings: pd.DataFrame,
    runs: pd.DataFrame,
    milestone: str = "holdout_min",
    l2_noise: pd.DataFrame | None = None,
    reference: str = "final",
) -> pd.DataFrame:
    """Per seed of each pair and measure, at the milestone against the
    reference: the reading in the measure's own unit and the explainer noise in
    the same unit. The noise is the floor of the distance (the quadratic mean
    of the distances between the explanation and its replicate at the milestone
    and at the reference), converted. The relative L2 floor is in units of each
    point's norm, so its noise comes from ``l2_noise`` (``l2_noise_rows``);
    without it that measure has no noise. A point is not compared with itself."""
    k = runs.set_index(["dataset", "model", "seed"])["jaccard_k"]
    l2 = (
        None
        if l2_noise is None
        else l2_noise.set_index(["dataset", "model", "seed"])["noise"]
    )
    r = body(readings)
    out = []
    for measure in READINGS:
        s = select(r, measure, reference, milestone)
        # a rule that does not fire has no point to read
        s = s[np.isfinite(s["point"].astype(float))]
        for _, row in s.iterrows():
            run = (row["dataset"], row["model"], int(row["seed"]))
            kk = int(k[run])
            noise = own_unit(measure, row["floor"], kk)
            if measure == "relative_l2":
                # without the noise in the final norm, no band at all
                noise = np.nan if l2 is None else float(l2[run])
            out.append(
                {
                    "dataset": row["dataset"],
                    "model": row["model"],
                    "seed": int(row["seed"]),
                    "measure": measure,
                    "k": kk,
                    "value": own_unit(measure, row["distance"], kk),
                    "noise": noise,
                }
            )
    return pd.DataFrame(out)


def unit_medians(rows: pd.DataFrame) -> pd.DataFrame:
    """Per pair and measure, the median over the seeds of the reading and of
    the noise, each taken after the conversion, the number of seeds with a
    reading and the k of the pair."""
    rows = rows.dropna(subset=["value"])
    g = rows.groupby(["dataset", "model", "measure"])
    return pd.DataFrame(
        {
            "value": g["value"].median(),
            "noise": g["noise"].median(),
            "n": g["value"].size(),
            "k": g["k"].first(),
        }
    )


def within_noise(measure: str, value: float, noise: float) -> bool:
    """Whether a reading is no farther from perfect agreement than the noise."""
    if measure in HIGHER_IS_CLOSER:
        return bool(value >= noise - READING_TOLERANCE)
    return bool(value <= noise + READING_TOLERANCE)


def noise_counts(
    rows: pd.DataFrame, quantile: float | None = None
) -> dict[str, tuple[int, int]]:
    """Per measure, the pairs whose median reading is within the explainer-noise
    band, and the pairs with both. The band is the median noise over the seeds
    or, with a ``quantile``, the stricter end of the pair's noise: that quantile
    where lower is closer, its complement where higher is closer (the 95th
    percentile of the re-run noise is the threshold of Patel 2026)."""
    med = unit_medians(rows).dropna(subset=["noise"])
    if quantile is not None:
        g = rows.dropna(subset=["value", "noise"]).groupby(
            ["dataset", "model", "measure"]
        )["noise"]
        upper, lower = g.quantile(quantile), g.quantile(1 - quantile)
        for measure in HIGHER_IS_CLOSER:
            at = lower.index.get_level_values("measure") == measure
            upper[at] = lower[at]
        med["noise"] = upper.reindex(med.index)
    out = {}
    for measure in READINGS:
        part = med[med.index.get_level_values("measure") == measure]
        inside = [
            within_noise(measure, v, n)
            for v, n in zip(part["value"], part["noise"], strict=True)
        ]
        out[measure] = (int(sum(inside)), len(part))
    return out


def drop_pair(rows: pd.DataFrame, pair: tuple[str, str]) -> pd.DataFrame:
    """The rows without the pair (dataset, model)."""
    return rows[~((rows["dataset"] == pair[0]) & (rows["model"] == pair[1]))]


def pairs_above_noise(rows: pd.DataFrame) -> dict[str, set[tuple[str, str]]]:
    """Per measure, the pairs whose median reading is beyond the band of the
    explainer noise (the complement of ``noise_counts``)."""
    med = unit_medians(rows).dropna(subset=["noise"])
    out = {}
    for measure in READINGS:
        part = med[med.index.get_level_values("measure") == measure]
        out[measure] = {
            (d, m)
            for (d, m, _), v, n in zip(
                part.index, part["value"], part["noise"], strict=True
            )
            if not within_noise(measure, v, n)
        }
    return out


def median_noise(rows: pd.DataFrame) -> dict[str, float]:
    """Per measure, the median over the pairs of the median noise."""
    med = unit_medians(rows).dropna(subset=["noise"])
    return {
        m: float(med[med.index.get_level_values("measure") == m]["noise"].median())
        for m in READINGS
    }


def seed_shares(rows: pd.DataFrame) -> dict[str, tuple[float, int, int]]:
    """Per measure, over the seeds of all pairs that have a reading and a noise,
    the share whose own reading is beyond their own noise, and the count of
    those seeds and of all of them."""
    rows = rows.dropna(subset=["value", "noise"])
    out = {}
    for measure in READINGS:
        part = rows[rows["measure"] == measure]
        beyond = sum(
            not within_noise(measure, v, n)
            for v, n in zip(part["value"], part["noise"], strict=True)
        )
        out[measure] = (beyond / len(part) if len(part) else np.nan, beyond, len(part))
    return out


def reading_cell(measure: str, value: float, k: int) -> str:
    """A reading as the main table writes it: rho with two decimals; attributes
    in common out of k; angle in degrees with one decimal; relative L2 in
    percent, with one decimal below 10%."""
    if not np.isfinite(value):
        return "--"
    if measure == "spearman":
        return fixed(value)
    if measure == "jaccard":
        shared = round(value, 1)
        text = f"{shared:.0f}" if shared == round(shared) else f"{shared:.1f}"
        return f"{text} of {k}"
    if measure == "cosine":
        return f"{value:.1f}$^\\circ$"
    # decided on the rounded value, so that 9.996 is written as 10%
    return f"{value:.0f}\\%" if round(value, 1) >= 10 else f"{value:.1f}\\%"


def median_norm_ratio(rows: pd.DataFrame, norm_ratios: pd.DataFrame) -> pd.Series:
    """Per pair, the median norm ratio (``size_rows``) over the seeds that have a
    reading in ``rows`` (``unit_rows``)."""
    read = rows.dropna(subset=["value"])
    seeds = read[["dataset", "model", "seed"]].drop_duplicates()
    return norm_ratios.merge(seeds).groupby(["dataset", "model"])["norm_ratio"].median()


def write_milestone_table(
    readings: pd.DataFrame,
    runs: pd.DataFrame,
    path=MILESTONE_TABLE,
    norm_ratios: pd.DataFrame | None = None,
    l2_noise: pd.DataFrame | None = None,
) -> Path:
    """The main table: per pair, the median over the seeds of each reading at
    the validation minimum against the final explanation. A seed whose minimum
    is the last point has no reading; its pair gets an asterisk. The last
    column is the median ``norm_ratio`` of ``size_rows`` over the seeds with a
    reading, since the relative L2 distance mixes the turn of the vector with
    its growth."""
    rows = unit_rows(readings, runs, l2_noise=l2_noise)
    med = unit_medians(rows)
    ratio = pd.Series(dtype=float)
    if norm_ratios is not None:
        ratio = median_norm_ratio(rows, norm_ratios)
    cols = " & ".join(READING_LABELS[m] for m in READINGS)
    lines = [
        "\\begin{tabular}{ll" + "r" * (len(READINGS) + 1) + "}",
        "\\hline",
        f"dataset & model & {cols} & norm ratio \\\\",
        "\\hline",
    ]
    previous = None
    for p in pairs():
        ds, mo = _pair_cells(p, previous)
        previous = p[0]
        cells, short = [], False
        for m in READINGS:
            key = (*p, m)
            if key not in med.index:
                cells.append("--")
                continue
            row = med.loc[key]
            cells.append(reading_cell(m, row["value"], int(row["k"])))
            short |= int(row["n"]) < SEEDS
        if short:
            mo += SHORT_MARK
        cells.append(fixed(ratio[p]) if p in ratio.index else "--")
        lines.append(" & ".join([ds, mo, *cells]) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def figure_readings(rows: pd.DataFrame) -> Figure:
    """The main table as dots: one panel per reading, one row per pair, one dot
    per seed with a tick at the median, and the explainer noise as a grey band
    from perfect agreement to its median over the seeds. Axes are linear so a
    band is as wide as its noise. Perfect agreement is at the left: the
    Spearman axis is inverted and the top-k panel draws ``swapped`` values, with
    each pair's k at the right end of its row. The title counts the pairs whose
    median is outside the median noise."""
    style.apply()
    med = unit_medians(rows)
    counts = noise_counts(rows)
    fig, axes = plt.subplots(
        2, 2, figsize=style.figsize("full", 1.1), layout="constrained"
    )
    labels = [pair_label(*p) for p in pairs()]
    for i, (ax, measure) in enumerate(zip(axes.flat, READINGS, strict=True)):
        s = rows[rows["measure"] == measure].dropna(subset=["value"])
        for y, p in enumerate(pairs()):
            key = (*p, measure)
            if key not in med.index:
                continue
            k = int(med.loc[key, "k"])
            perfect = 0.0 if measure == "jaccard" else PERFECT[measure]
            noise = med.loc[key, "noise"]
            median = med.loc[key, "value"]
            if measure == "jaccard":
                noise, median = (float(swapped(v, k)) for v in (noise, median))
            ax.barh(
                y,
                noise - perfect,
                left=perfect,
                height=NOISE_BAND,
                color=style.LIGHT_GREY,
                alpha=0.5,
                linewidth=0,
                zorder=1,
                label="noise floor" if (i == 0 and y == 0) else None,
                gid=f"noise:{p[0]}:{p[1]}",
            )
            values = s[(s["dataset"] == p[0]) & (s["model"] == p[1])]["value"]
            values = values.to_numpy(float)
            if measure == "jaccard":
                values = swapped(values, k)
                ax.annotate(
                    f"k = {k}",
                    xy=(1.0, y),
                    xycoords=("axes fraction", "data"),
                    xytext=(3, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=style.SMALL_FONT_SIZE,
                    color=style.GREY,
                    annotation_clip=False,
                )
            _dots(
                ax,
                values,
                y,
                "final",
                "seed" if (i == 0 and y == 0) else None,
                f"median:{p[0]}:{p[1]}",
                median,
                tick=TICK_HALF,
            )
        if measure == "jaccard":
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            # up to the most swapped dot or band, not the largest k, which no
            # seed reaches
            most = max((s["k"] - s["value"]).max(), (s["k"] - s["noise"]).max())
            ax.set_xlim(left=-0.4, right=most + 1.0 if len(s) else None)
        elif measure == "spearman":
            # perfect agreement, 1, at the left
            ax.set_xlim(1.02, ax.get_xlim()[0])
        else:
            ax.set_xlim(left=0)
        _pair_axis(ax, labels, show=i % 2 == 0)
        ax.set_xlabel(f"{READING_AXES[measure]}\n{direction_cue('the final')}")
        inside, total = counts[measure]
        style.panel_label(ax, i, outside_title(measure, total - inside, total))
    _top_legend(fig, axes.flat[0], ncols=2)
    return fig


# --- the noise floor along training -------------------------------------------


def floor_series(vectors, replicate, k: int) -> dict[str, np.ndarray]:
    """The floor of each measure at every recorded point: the distance between
    the explanation and its replicate."""
    fns = {
        "spearman": lambda a, b: 1.0 - ms.spearman(a, b),
        "cosine": lambda a, b: 1.0 - ms.cosine(a, b),
        "relative_l2": ms.relative_l2,
        "jaccard": lambda a, b: 1.0 - ms.jaccard(a, b, k),
    }
    return {
        m: np.array([f(a, b) for a, b in zip(vectors, replicate, strict=True)])
        for m, f in fns.items()
    }


def floor_rows(runs: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """The floor at the first and the last recorded point of every run."""
    out = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        vectors = np.load(d / "explanations.npz")[METHOD]
        replicate = np.load(d / "permutation_replicate.npz")[METHOD]
        floors = floor_series(vectors, replicate, int(run["jaccard_k"]))
        for m, f in floors.items():
            out.append(
                {
                    "dataset": run["dataset"],
                    "model": run["model"],
                    "seed": int(run["seed"]),
                    "measure": m,
                    "start": f[0],
                    "end": f[-1],
                }
            )
    return pd.DataFrame(out)


def zero_floor_counts(floors: pd.DataFrame, when: str = "end") -> dict[str, int]:
    """Runs whose floor is zero at the first or last recorded point, per measure."""
    return {
        m: int((floors[floors["measure"] == m][when] <= ZERO_FLOOR).sum())
        for m in MEASURES
    }


# --- the Iris run -------------------------------------------------------------


def noise_cell(measure: str, noise: float) -> str:
    """The explainer noise as the tables write it beside a reading: in the
    reading's unit, with the attributes in common without their k."""
    if measure != "jaccard" or not np.isfinite(noise):
        return reading_cell(measure, noise, 0)
    shared = round(noise, 1)
    return f"{shared:.0f}" if shared == round(shared) else f"{shared:.1f}"


def iris_rows(
    readings: pd.DataFrame, runs: pd.DataFrame, root: Path | None = None
) -> list[dict]:
    """The readings of the Iris run at each milestone against the previous point
    and the final explanation, each with the explainer noise."""
    d, m, seed = IRIS_RUN
    one = runs[(runs["dataset"] == d) & (runs["model"] == m) & (runs["seed"] == seed)]
    r = body(readings)
    r = r[(r["dataset"] == d) & (r["model"] == m) & (r["seed"] == seed)]
    rows = []
    for ref in ("previous", "final"):
        for milestone in MILESTONES:
            noise = l2_noise_rows(one, root, ref, milestone)
            u = unit_rows(r, one, milestone, noise, reference=ref)
            if u.empty:
                continue
            point = select(r, "cosine", ref, milestone)["point"].iloc[0]
            cells = {x.measure: (x.value, x.noise, int(x.k)) for x in u.itertuples()}
            rows.append(
                {
                    "reference": ref,
                    "milestone": milestone,
                    "point": int(point),
                    "cells": cells,
                }
            )
    return rows


def write_iris_table(
    readings: pd.DataFrame, runs: pd.DataFrame, path=IRIS_TABLE
) -> Path:
    """The Iris run: each reading with the explainer noise in parentheses."""
    k = IRIS_K
    cols = " & ".join(
        READING_LABELS[m].replace("top-$k$", f"top-{k}") for m in READINGS
    )
    lines = [
        "\\begin{tabular}{llr" + "r" * len(READINGS) + "}",
        "\\hline",
        f"reference & milestone & epoch & {cols} \\\\",
        "\\hline",
    ]
    previous = None
    for row in iris_rows(readings, runs):
        ref = REFERENCE_LABELS[row["reference"]]
        cells = []
        for m in READINGS:
            value, noise, kk = row["cells"][m]
            cells.append(f"{reading_cell(m, value, kk)} ({noise_cell(m, noise)})")
        lines.append(
            " & ".join(
                [
                    ref if ref != previous else "",
                    MILESTONE_LABELS[row["milestone"]],
                    f"{row['point']:,}",
                    *cells,
                ]
            )
            + " \\\\"
        )
        previous = ref
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# --- size of the vector and the loss: MLP against XGBoost ---------------------


def run_facts(runs: pd.DataFrame, root: Path | None = None) -> dict:
    """Size and length of the tabular runs, from each ``meta.json``: the most
    recorded points in a run, and the shortest, median and longest time to
    train the model and explain every recorded point (the explainer replicates
    ran separately and are not counted)."""
    rows = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        meta = json.loads((d / "meta.json").read_text())
        rows.append((run["dataset"], run["model"], meta["n_points"], meta["seconds"]))
    t = pd.DataFrame(rows, columns=["dataset", "model", "points", "seconds"])
    most, fast, slow = (
        t.loc[t["points"].idxmax()],
        t.loc[t["seconds"].idxmin()],
        t.loc[t["seconds"].idxmax()],
    )
    return {
        "most_points": (int(most["points"]), most["dataset"], most["model"]),
        "shortest": (float(fast["seconds"]), fast["dataset"], fast["model"]),
        "longest": (float(slow["seconds"]), slow["dataset"], slow["model"]),
        "median_seconds": float(t["seconds"].median()),
        "runs": len(t),
    }


def size_rows(
    runs: pd.DataFrame, root: Path | None = None, limit: str | None = None
) -> pd.DataFrame:
    """Per run: the final global-vector norm over its norm at the validation
    minimum, the final validation loss over its minimum, and the fraction of
    the budget after the minimum. ``limit`` is as in ``l2_noise_rows``."""
    out = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        n = recorded_within(e["points"], run, limit)
        points, vectors = list(e["points"][:n]), e[METHOD][:n]
        h = json.loads((d / "history.json").read_text())
        loss = dict(zip(h["points"], h["holdout"], strict=True))
        at_min = points.index(int(run["holdout_min_point"]))
        out.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "seed": int(run["seed"]),
                "norm_ratio": float(
                    np.linalg.norm(vectors[-1]) / np.linalg.norm(vectors[at_min])
                ),
                "loss_ratio": float(
                    loss[int(points[-1])] / loss[int(run["holdout_min_point"])]
                ),
                "after_min": float(run["after_min"]),
            }
        )
    return pd.DataFrame(out)


def scale_seed_rows(units: pd.DataFrame, sizes: pd.DataFrame) -> pd.DataFrame:
    """Per seed with an angle and a relative L2 distance (``unit_rows``) and a
    norm ratio r, final norm over norm at the minimum (``size_rows``): the
    relative L2 distance in percent of the final norm, the distance of a vector
    that only grew without turning, 100 |1 - 1/r|, and the distance rebuilt from
    the angle and r, 100 sqrt(1 + 1/r^2 - 2 cos(angle) / r)."""
    keys = ["dataset", "model", "seed"]
    wide = (
        units[units["measure"].isin(["cosine", "relative_l2"])]
        .dropna(subset=["value"])
        .pivot_table(index=keys, columns="measure", values="value")
        .dropna()
        .rename(columns={"cosine": "angle", "relative_l2": "l2"})
        .reset_index()
        .merge(sizes[[*keys, "norm_ratio"]], on=keys)
    )
    r = wide["norm_ratio"].to_numpy(float)
    cos = np.cos(np.radians(wide["angle"].to_numpy(float)))
    wide["rescaling"] = 100 * np.abs(1 - 1 / r)
    wide["rebuilt"] = 100 * np.sqrt(np.maximum(1 + 1 / r**2 - 2 * cos / r, 0))
    return wide


def scale_medians(seed_rows: pd.DataFrame) -> pd.DataFrame:
    """Per pair, the median over the seeds of the relative L2 distance, of the
    pure-rescaling distance and of the norm ratio, and the seed count."""
    g = seed_rows.groupby(["dataset", "model"])
    return pd.DataFrame(
        {
            "l2": g["l2"].median(),
            "rescaling": g["rescaling"].median(),
            "norm_ratio": g["norm_ratio"].median(),
            "n": g["l2"].size(),
        }
    )


def scale_rows(
    readings: pd.DataFrame, runs: pd.DataFrame, root: Path | None = None
) -> pd.DataFrame:
    """Per pair, how much of the relative L2 distance (minimum against final
    explanation) is norm growth: ``scale_medians`` of ``scale_seed_rows``."""
    units = unit_rows(readings, runs)
    return scale_medians(scale_seed_rows(units, size_rows(runs, root)))


def write_models_table(sizes: pd.DataFrame, path=MODELS_TABLE) -> Path:
    """Medians over the seeds, each with the smallest and largest seed in
    brackets on the row below, in a smaller font."""
    spec, rules = _groups((1, 2, 2, 2))
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\hline",
        " & \\multicolumn{2}{c}{budget after min.}"
        " & \\multicolumn{2}{c}{norm ratio}"
        " & \\multicolumn{2}{c}{loss ratio} \\\\",
        rules,
        "dataset & MLP & XGBoost & MLP & XGBoost & MLP & XGBoost \\\\",
        "\\hline",
    ]
    for d in DATASETS:
        medians, ranges = [], []
        for column in ("after_min", "norm_ratio", "loss_ratio"):
            for m in MODELS:
                v = sizes[(sizes["dataset"] == d) & (sizes["model"] == m)][column]
                med, lo, hi, _ = median_range(v)
                medians.append(fixed(med))
                ranges.append(f"{{\\scriptsize [{fixed(lo)}, {fixed(hi)}]}}")
        lines.append(" & ".join([DATASET_LABELS[d], *medians]) + " \\\\")
        lines.append(" & ".join(["", *ranges]) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# --- known ground truth -------------------------------------------------------


def signal_share(vectors: np.ndarray, signal=SIGNAL_BITS) -> np.ndarray:
    """Share of the absolute importance on the ``signal`` features, per point."""
    a = np.abs(np.asarray(vectors, dtype=float))
    return a[:, list(signal)].sum(axis=1) / a.sum(axis=1)


def top_is_signal(vector: np.ndarray, signal=SIGNAL_BITS) -> bool:
    """Whether the ``len(signal)`` largest absolute entries are the signal."""
    top = np.argsort(-np.abs(vector), kind="stable")[: len(signal)]
    return set(top.tolist()) == set(signal)


def generalized_index(points, accuracy_at) -> int:
    """Index of the first recorded point whose validation accuracy is at least
    ``ACCURACY``."""
    for i, p in enumerate(points):
        if accuracy_at[int(p)] >= ACCURACY:
            return i
    raise ValueError("the validation accuracy never reaches ACCURACY")


def parity_rows(root: Path | None = None, seeds=range(10)) -> pd.DataFrame:
    """Per seed and method on sparse parity: the share on the signal bits and
    whether the top three are the signal bits, at the first recorded point at
    which the validation accuracy has reached ``ACCURACY``, and at the end."""
    out = []
    for seed in seeds:
        d = run_dir("sparse_parity", "mlp", seed, root)
        e = np.load(d / "explanations.npz")
        h = json.loads((d / "history.json").read_text())
        accuracy = dict(zip(h["points"], h["holdout_acc"], strict=True))
        points = e["points"]
        i = generalized_index(points, accuracy)
        for method in PARITY_METHODS:
            v = global_vectors(e[method])
            share = signal_share(v)
            out.append(
                {
                    "seed": seed,
                    "method": method,
                    "point": int(points[i]),
                    "share": float(share[i]),
                    "top": top_is_signal(v[i]),
                    "share_end": float(share[-1]),
                }
            )
    return pd.DataFrame(out)


def write_parity_table(rows: pd.DataFrame, path=PARITY_TABLE) -> Path:
    """Per method on sparse parity: how many seeds have the signal bits on top,
    and the share on them at generalization (median [range]) and at the end."""
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\hline",
        "method & top three are signal & share & share at the end \\\\",
        "\\hline",
    ]
    for method in PARITY_METHODS:
        g = rows[rows["method"] == method]
        med, lo, hi, _ = median_range(g["share"])
        end = median_range(g["share_end"])[0]
        lines.append(
            f"{METHOD_LABELS.get(method, style.method(method).label)}"
            f" & {int(g['top'].sum())} of {len(g)}"
            f" & {fixed(med)} [{fixed(lo)}, {fixed(hi)}] & {fixed(end)} \\\\"
        )
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def truth_band(
    truth: pd.DataFrame, dataset: str, model: str, method: str = METHOD
) -> pd.DataFrame:
    """Median, smallest and largest share of a method's importance on the
    informative features over the seeds, at the points every seed recorded."""
    t = truth[
        (truth["dataset"] == dataset)
        & (truth["model"] == model)
        & (truth["method"] == method)
    ]
    wide = t.pivot_table(index="point", columns="seed", values="truth").dropna()
    return pd.DataFrame(
        {
            "median": wide.median(axis=1),
            "low": wide.min(axis=1),
            "high": wide.max(axis=1),
        }
    )


def accuracy_band(root: Path | None = None, seeds=range(10)) -> pd.DataFrame:
    """Median, smallest and largest validation accuracy of sparse parity."""
    cols = {}
    for seed in seeds:
        h = json.loads(
            (run_dir("sparse_parity", "mlp", seed, root) / "history.json").read_text()
        )
        cols[seed] = pd.Series(h["holdout_acc"], index=h["points"])
    wide = pd.DataFrame(cols).dropna()
    return pd.DataFrame(
        {
            "median": wide.median(axis=1),
            "low": wide.min(axis=1),
            "high": wide.max(axis=1),
        }
    )


TRUTH_METHODS = style.family("perturbation")


def figure_truth(truth: pd.DataFrame, accuracy: pd.DataFrame) -> Figure:
    """Share of the importance on the informative features along training for
    the perturbation and sampling methods: synthetic with the MLP, and sparse
    parity, whose validation accuracy has its own panel above, on the same
    epochs. Permutation importance and the accuracy have the seed band; the
    other methods show only their median."""
    style.apply()
    fig = plt.figure(figsize=style.figsize("full", 0.55), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 2))
    synthetic = fig.add_subplot(grid[:, 0])
    validation = fig.add_subplot(grid[0, 1])
    parity = fig.add_subplot(grid[1, 1], sharex=validation, sharey=synthetic)
    panels = (
        (synthetic, "synthetic", SYNTHETIC_INFORMATIVE / SYNTHETIC_FEATURES),
        (parity, "sparse_parity", len(SIGNAL_BITS) / PARITY_BITS),
    )
    for ax, d, chance in panels:
        for method in TRUTH_METHODS:
            band = truth_band(truth, d, "mlp", method)
            if band.empty:
                continue
            look = style.method(method)
            kwargs = look.plot_kwargs()
            kwargs["label"] = METHOD_LABELS.get(method, look.label)
            ax.plot(band.index, band["median"], **kwargs)
            if method == METHOD:
                style.spread(ax, band.index, band["low"], band["high"], look.color)
        ax.axhline(
            chance,
            color=style.LIGHT_GREY,
            linestyle=":",
            linewidth=0.8,
            label="equal share",
        )
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("epoch")
        ax.set_ylabel("share")
    style.epoch_axis(synthetic)
    validation.plot(
        accuracy.index,
        accuracy["median"],
        color=style.BLACK,
        linewidth=0.8,
        gid="accuracy",
    )
    style.spread(
        validation, accuracy.index, accuracy["low"], accuracy["high"], style.BLACK
    ).set_gid("accuracy:seeds")
    # chance accuracy on the two classes of parity
    validation.axhline(0.5, color=style.LIGHT_GREY, linestyle=":", linewidth=0.8)
    validation.set_ylim(0.4, 1.02)
    validation.set_ylabel("accuracy")
    validation.tick_params(labelbottom=False)
    # recorded every 50 epochs: a linear axis draws no line across unrecorded
    # epochs
    validation.set_xlim(0, accuracy.index.max())
    style.panel_label(synthetic, 0, "synthetic, MLP")
    style.panel_label(validation, 1, "sparse parity, validation accuracy")
    style.panel_label(parity, 2, "sparse parity, share")
    handles, labels = [], []
    for ax in (synthetic, parity):
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="outside upper center", ncols=5, handlelength=2.0)
    return fig


# --- one pair along training ---------------------------------------------------

TRAJECTORY_PAIR = ("puma32h", "mlp")
TRAJECTORY_FIGURE = FIGURES / "trajectory.pdf"
MILESTONE_STYLE = {
    "holdout_min": ("o", style.BLACK, "validation minimum"),
    "patience": ("^", style.DARK_GREY, "patience"),
    "gl2": ("s", style.GREY, "GL$_2$"),
}


def trajectory(
    dataset: str, model: str, runs: pd.DataFrame, root: Path | None = None
) -> dict:
    """Per seed, at every recorded point: the validation loss and the cosine
    distance of permutation importance to the previous point and to the final
    explanation, absolute, in floors, and as the floor of the distance (the
    quadratic mean of the floors of its two points); and the seed's
    milestones."""
    keys = ("loss", "previous", "final", "previous_abs", "final_abs")
    out = {k: {} for k in (*keys, "previous_floor", "final_floor")}
    out["milestones"] = []
    rows = runs[(runs["dataset"] == dataset) & (runs["model"] == model)]
    for _, run in rows.iterrows():
        seed = int(run["seed"])
        d = run_dir(dataset, model, seed, root)
        e = np.load(d / "explanations.npz")
        points, v = e["points"].astype(int), e[METHOD]
        rep = np.load(d / "permutation_replicate.npz")[METHOD]
        floor = floor_series(v, rep, int(run["jaccard_k"]))["cosine"]
        dist = lambda a, b: 1.0 - ms.cosine(a, b)  # noqa: E731
        prev = [np.nan] + [dist(v[t], v[t - 1]) for t in range(1, len(v))]
        # the last point compared with itself is left out
        fin = [dist(v[t], v[-1]) for t in range(len(v) - 1)] + [np.nan]
        fprev = [np.nan] + [
            np.sqrt((floor[t] ** 2 + floor[t - 1] ** 2) / 2) for t in range(1, len(v))
        ]
        ffin = [np.sqrt((floor[t] ** 2 + floor[-1] ** 2) / 2) for t in range(len(v))]
        h = json.loads((d / "history.json").read_text())
        loss = dict(zip(h["points"], h["holdout"], strict=True))
        out["loss"][seed] = pd.Series([loss[int(t)] for t in points], index=points)
        out["previous"][seed] = pd.Series(
            np.array(prev) / np.array(fprev), index=points
        )
        out["final"][seed] = pd.Series(np.array(fin) / np.array(ffin), index=points)
        out["previous_abs"][seed] = pd.Series(prev, index=points)
        out["final_abs"][seed] = pd.Series(fin, index=points)
        out["previous_floor"][seed] = pd.Series(fprev, index=points)
        out["final_floor"][seed] = pd.Series(ffin, index=points)
        for name in MILESTONES:
            point = run[read_at(name)]
            if np.isfinite(point):
                read = points[points >= point][0]
                out["milestones"].append((seed, name, int(read)))
    return out


def _band(series: dict) -> pd.DataFrame:
    wide = pd.DataFrame(series).dropna()
    return pd.DataFrame(
        {
            "median": wide.median(axis=1),
            "low": wide.min(axis=1),
            "high": wide.max(axis=1),
        }
    )


def _degrees(series: dict) -> dict:
    """Cosine distances per seed as angles in degrees, before any median."""
    return {
        seed: pd.Series(own_unit("cosine", s.to_numpy(float), 0), index=s.index)
        for seed, s in series.items()
    }


def figure_trajectory(runs: pd.DataFrame, pair=TRAJECTORY_PAIR) -> Figure:
    """One pair along training: the validation loss, and the angle of
    permutation importance to the previous point and to the final explanation,
    with the explainer noise for the same angle as a grey band below its
    median. Median over the seeds with their band; each seed's milestones as
    ticks at the top."""
    style.apply()
    t = trajectory(*pair, runs)
    fig, axes = plt.subplots(
        1, 3, figsize=style.figsize("full", 0.42), layout="constrained"
    )
    color = style.method(METHOD).color
    panels = (
        ("loss", "validation loss", None),
        ("previous", "to the previous point", "angle"),
        ("final", "to the final", "angle"),
    )
    for i, (ax, (key, title, unit)) in enumerate(zip(axes, panels, strict=True)):
        series = t["loss"] if key == "loss" else _degrees(t[f"{key}_abs"])
        band = _band(series)
        line = style.BLACK if key == "loss" else color
        ax.plot(band.index, band["median"], color=line, linewidth=1.0)
        style.spread(ax, band.index, band["low"], band["high"], line)
        ax.set_yscale("log")
        style.epoch_axis(ax)
        if unit:
            noise = _band(_degrees(t[f"{key}_floor"]))
            positive = pd.concat([band["low"], noise["median"]])
            bottom = positive[positive > 0].min() / 2
            ax.fill_between(
                noise.index,
                bottom,
                noise["median"],
                color=style.LIGHT_GREY,
                alpha=0.5,
                linewidth=0,
                zorder=0,  # behind the band of the seeds
                label="noise floor" if key == "previous" else None,
                gid=f"noise:{key}",
            )
            ax.set_ylim(bottom=bottom)
            ax.set_ylabel("angle (degrees)")
            ax.set_xlim(left=0)
        else:
            ax.set_ylabel("loss")
        # each milestone on a row of its own near the top, one tick per seed
        heights = dict(zip(MILESTONE_STYLE, (0.96, 0.90, 0.84), strict=True))
        for name, (marker, mcolor, label) in MILESTONE_STYLE.items():
            xs = [p for _, n, p in t["milestones"] if n == name]
            ax.scatter(
                xs,
                np.full(len(xs), heights[name]),
                marker=marker,
                s=12,
                facecolors="white" if name == "patience" else mcolor,
                edgecolors=mcolor,
                linewidths=0.6,
                transform=ax.get_xaxis_transform(),
                zorder=4,
                label=label if i == 0 else None,
            )
        ax.set_xlabel("epoch")
        style.panel_label(ax, i, title)
    handles, labels = axes[0].get_legend_handles_labels()
    more = axes[1].get_legend_handles_labels()
    fig.legend(handles + more[0], labels + more[1], loc="outside upper center", ncols=4)
    return fig


# --- every reading, for the appendix -------------------------------------------


def reading_rows(readings: pd.DataFrame, reference: str, milestone: str) -> list:
    """Per pair and measure: the distance absolute and in floors, the tolerance
    and (against the final explanation) the fraction of the change made, each
    as median, smallest and largest seed, and count."""
    r = body(readings)
    rows = []
    for p in pairs():
        for measure in MEASURES:
            s = select(r, measure, reference, milestone)
            s = s[(s["dataset"] == p[0]) & (s["model"] == p[1])]
            rows.append(
                {
                    "pair": p,
                    "measure": measure,
                    **{
                        c: median_range(s[c])
                        for c in ("distance", "in_floors", "tolerance", "fraction")
                    },
                }
            )
    return rows


def _bracket(measure: str, value: float) -> str:
    """An end of a reading's range in the unit of its median without the unit
    mark: attributes in common without k, angle without the degree sign,
    relative L2 without the percent."""
    if measure == "cosine":
        return f"{value:.1f}"
    if measure == "relative_l2":
        return f"{value:.0f}" if round(value, 1) >= 10 else f"{value:.1f}"
    return noise_cell(measure, value)


def write_reading_table(
    readings: pd.DataFrame,
    runs: pd.DataFrame,
    reference: str,
    milestone: str,
    l2_noise: pd.DataFrame | None = None,
    path=None,
) -> Path:
    """The appendix table: every pair in the four readings at a milestone
    against a reference: median over the seeds with the smallest and largest
    seed in brackets, the median explainer noise in the same unit, and the
    number of seeds with a reading. The pair heads its four rows."""
    path = Path(
        path or str(READINGS_TABLE).format(reference=reference, milestone=milestone)
    )
    rows = unit_rows(readings, runs, milestone, l2_noise=l2_noise, reference=reference)
    med = unit_medians(rows) if len(rows) else None
    read = rows.dropna(subset=["value"]) if len(rows) else rows
    lines = [
        "\\begin{tabular}{lrrr}",
        "\\hline",
        "measure & reading & noise & $n$ \\\\",
        "\\hline",
    ]
    for p in pairs():
        label = pair_label(*p)
        # room above each pair so its label clears the rule
        lines.append("\\addlinespace[2pt]")
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{label}}}}} \\\\")
        for m in READINGS:
            key = (*p, m)
            if med is None or key not in med.index:
                cells = ["--", "--", "0"]
            else:
                row = med.loc[key]
                v = read[
                    (read["dataset"] == p[0])
                    & (read["model"] == p[1])
                    & (read["measure"] == m)
                ]["value"]
                lo, hi = _bracket(m, v.min()), _bracket(m, v.max())
                cells = [
                    f"{reading_cell(m, row['value'], int(row['k']))} [{lo}, {hi}]",
                    noise_cell(m, row["noise"]),
                    str(int(row["n"])),
                ]
            lines.append(" & ".join([READING_LABELS[m], *cells]) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


# Appendix tables: (reference, milestone)
READING_TABLES = (
    ("final", "holdout_min"),
    ("final", "patience"),
    ("final", "gl2"),
    ("previous", "holdout_min"),
)


def spacing_jump(
    dataset: str, model: str, runs: pd.DataFrame, root: Path | None = None
) -> tuple[float, float]:
    """Median over the seeds of the ratio, after over before the end of the
    first 5% of the budget, of the spacing of the recorded points and of the
    cosine distance of permutation importance to the previous point, over three
    intervals on each side. The inserted minimum point is left out (not on the
    grid)."""
    spacing, change = [], []
    rows = runs[(runs["dataset"] == dataset) & (runs["model"] == model)]
    for _, run in rows.iterrows():
        d = run_dir(dataset, model, int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        points, v = e["points"].astype(int), e[METHOD]
        keep = points != int(run["holdout_min_point"])
        points, v = points[keep], v[keep]
        i = int(np.searchsorted(points, 0.05 * run["budget"], side="right"))
        gaps = np.diff(points)
        dist = np.array([1 - ms.cosine(v[t], v[t - 1]) for t in range(1, len(v))])
        before, after = slice(i - 4, i - 1), slice(i, i + 3)
        spacing.append(gaps[after].mean() / gaps[before].mean())
        change.append(np.median(dist[after]) / np.median(dist[before]))
    return float(np.median(spacing)), float(np.median(change))


def norm_ratio_rows(
    runs: pd.DataFrame, model: str, methods, root: Path | None = None
) -> pd.DataFrame:
    """Per tabular run of a model and method, the final global-vector norm over
    its norm at the validation minimum."""
    out = []
    for _, run in runs[
        runs["dataset"].isin(DATASETS) & (runs["model"] == model)
    ].iterrows():
        e = np.load(
            run_dir(run["dataset"], model, int(run["seed"]), root) / "explanations.npz"
        )
        i = list(e["points"]).index(int(run["holdout_min_point"]))
        for method in methods:
            if method not in e.files:
                continue
            v = global_vectors(e[method])
            out.append(
                {
                    "dataset": run["dataset"],
                    "seed": int(run["seed"]),
                    "method": method,
                    "ratio": float(np.linalg.norm(v[-1]) / np.linalg.norm(v[i])),
                }
            )
    return pd.DataFrame(out)


def norm_ratios(
    runs: pd.DataFrame, model: str, methods, root: Path | None = None
) -> pd.DataFrame:
    """``norm_ratio_rows`` as the median over the seeds, per dataset and
    method."""
    return norm_ratio_rows(runs, model, methods, root).pivot_table(
        index="dataset", columns="method", values="ratio", aggfunc="median"
    )


# The methods that explain each model, in the order of the legend
NORM_METHODS = {
    "mlp": PARITY_METHODS,
    "xgb": (METHOD, "tree_shap", "kernel_shap", "lime", "occlusion"),
}
NORMS_FIGURE = FIGURES / "norm-ratios.pdf"
NORM_ROW_SPREAD = 0.88  # rows: the methods of a dataset are drawn across this


def figure_norms(runs: pd.DataFrame, root: Path | None = None) -> Figure:
    """The global-vector norm at the end over its norm at the validation
    minimum, median over the seeds: one dot per method, one row per dataset,
    the MLP left and XGBoost right, with a line at 1. The range of a method's
    seeds is a line through its dot."""
    style.apply()
    fig, axes = plt.subplots(
        1, 2, figsize=style.figsize("full", 0.72), sharey=True, layout="constrained"
    )
    labels = [DATASET_LABELS[d] for d in DATASETS]
    handles = {}
    for i, (ax, (model, methods)) in enumerate(
        zip(axes, NORM_METHODS.items(), strict=True)
    ):
        rows = norm_ratio_rows(runs, model, methods, root)
        ax.axvline(1, color=style.LIGHT_GREY, linestyle="--", linewidth=0.8)
        offsets = np.linspace(-0.5, 0.5, len(methods)) * NORM_ROW_SPREAD
        for y, d in enumerate(DATASETS):
            for k, method in enumerate(methods):
                seeds = rows[(rows["dataset"] == d) & (rows["method"] == method)]
                if seeds.empty:
                    continue
                look = style.method(method)
                at = y + offsets[k]
                ax.plot(
                    [seeds["ratio"].min(), seeds["ratio"].max()],
                    [at, at],
                    color=look.color,
                    linewidth=0.6,
                    alpha=0.7,
                    gid=f"seeds:{model}:{d}:{method}",
                )
                kwargs = look.plot_kwargs()
                kwargs.pop("markevery")
                kwargs["label"] = METHOD_LABELS.get(method, look.label)
                (dot,) = ax.plot(
                    [seeds["ratio"].median()],
                    [at],
                    linestyle="none",
                    markersize=3.5,
                    gid=f"norm:{model}:{d}:{method}",
                    **kwargs,
                )
                handles.setdefault(method, dot)
        ax.set_yticks(range(len(DATASETS)), labels)
        ax.set_ylim(len(DATASETS) - 0.5, -0.5)
        style.panel_label(ax, i, MODEL_LABELS[model])
    fig.supxlabel("norm at the end / norm at the minimum")
    fig.get_layout_engine().set(wspace=PANEL_GAP)
    order = [m for m in style.METHODS if m in handles]
    fig.legend(
        [handles[m] for m in order],
        [handles[m].get_label() for m in order],
        loc="outside upper center",
        ncols=4,
    )
    return fig


# --- numbers about the explanations themselves --------------------------------

# Rows of the sparse-parity holdout (its 2,000 rows are split in halves)
PARITY_HOLDOUT = 1000
SERIES_NOISE_MEASURES = ("spearman", "cosine", "relative_l2")


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.full_like(v, np.nan, dtype=float)


def _unit_ranks(v: np.ndarray) -> np.ndarray:
    r = pd.Series(v).rank().to_numpy()
    return _unit(r - r.mean())


def change_noise(a_t, a_r, b_t, b_r, measure: str) -> tuple[float, float]:
    """The change from ``a_r`` to ``a_t`` in the metric of ``measure``, and its
    noise within the series: with delta_A the change in the series and delta_B
    the same change in the replicate, ||delta_A - delta_B|| / sqrt(2). The
    metric is the one in which the measure is a norm of a difference: relative
    L2 over the norm of ``a_r``; for the cosine, the chord between unit
    vectors, sqrt(2 (1 - cos)); for Spearman, the chord between centred ranks
    of norm 1, sqrt(2 (1 - rho))."""
    a_t, a_r, b_t, b_r = (np.asarray(x, dtype=float) for x in (a_t, a_r, b_t, b_r))
    if measure == "relative_l2":
        scale = float(np.linalg.norm(a_r))
        da, db = a_t - a_r, b_t - b_r
    else:
        f = {"cosine": _unit, "spearman": _unit_ranks}[measure]
        scale = 1.0
        da, db = f(a_t) - f(a_r), f(b_t) - f(b_r)
    distance = float(np.linalg.norm(da)) / scale
    noise = float(np.linalg.norm(da - db)) / (np.sqrt(2) * scale)
    return distance, noise


def series_noise_rows(runs: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """Per tabular run and measure, at the validation minimum against the
    previous point and the final explanation: the change of permutation
    importance, its noise within the series and their ratio. A minimum at the
    last point is not compared with itself."""
    out = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        a = e[METHOD]
        b = np.load(d / "permutation_replicate.npz")[METHOD]
        t = list(e["points"]).index(int(run["holdout_min_point"]))
        for reference, r in (("previous", t - 1), ("final", len(a) - 1)):
            if r == t or r < 0:
                continue
            for m in SERIES_NOISE_MEASURES:
                distance, noise = change_noise(a[t], a[r], b[t], b[r], m)
                out.append(
                    {
                        "dataset": run["dataset"],
                        "model": run["model"],
                        "seed": int(run["seed"]),
                        "measure": m,
                        "reference": reference,
                        "distance": distance,
                        "noise": noise,
                        "ratio": _detectability(distance, noise),
                    }
                )
    return pd.DataFrame(out)


DISTANCES = {
    "spearman": lambda a, b: 1.0 - ms.spearman(a, b),
    "cosine": lambda a, b: 1.0 - ms.cosine(a, b),
    "relative_l2": ms.relative_l2,
}
# Methods with a floor at every point: permutation importance and the two
# sampling methods that average over the rows
BIAS_METHODS = (METHOD, "lime", "kernel_shap")


def measure_noise(a_t, a_r, b_t, b_r, measure: str) -> float:
    """The noise of a change within the series in the measure's own unit: the
    distance a noise change alone gives, d(x + e, x), with e = (delta_A -
    delta_B) / sqrt(2), averaged over the two series' references and the two
    signs of e."""
    a_t, a_r, b_t, b_r = (np.asarray(x, dtype=float) for x in (a_t, a_r, b_t, b_r))
    e = ((a_t - a_r) - (b_t - b_r)) / np.sqrt(2)
    d = DISTANCES[measure]
    return float(np.mean([d(x + s * e, x) for x in (a_r, b_r) for s in (1, -1)]))


def metric_floor(a, b, measure: str) -> float:
    """The floor at one point in the metric of ``change_noise``: relative L2
    distance to the replicate, or the chord between the unit vectors (cosine)
    or the centred ranks of norm 1 (Spearman)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if measure == "relative_l2":
        return ms.relative_l2(a, b)
    f = {"cosine": _unit, "spearman": _unit_ranks}[measure]
    return float(np.linalg.norm(f(a) - f(b)))


def _quadratic_mean(x: float, y: float) -> float:
    return float(np.sqrt((x**2 + y**2) / 2))


def floor_bias_rows(
    runs: pd.DataFrame, methods=(METHOD,), root: Path | None = None
) -> pd.DataFrame:
    """Per tabular run, method and measure, at the validation minimum against
    the previous point and the final explanation: the floor of the distance (the
    quadratic mean of the floors of its two points) over the noise of the change
    within the series, in the metric of ``change_noise`` and in the measure.
    Replicates are as in ``l2_noise_rows``; a zero floor or noise has no
    factor."""
    out = []
    for _, run in runs[runs["dataset"].isin(DATASETS)].iterrows():
        d = run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        t = list(e["points"]).index(int(run["holdout_min_point"]))
        for method in methods:
            if method not in e.files:
                continue
            source = "permutation" if method == METHOD else "sampling"
            a = global_vectors(e[method])
            b = global_vectors(np.load(d / f"{source}_replicate.npz")[method])
            for reference, r in (("previous", t - 1), ("final", len(a) - 1)):
                if r == t or r < 0:
                    continue
                for m in SERIES_NOISE_MEASURES:
                    f = DISTANCES[m]
                    floor_measure = _quadratic_mean(f(a[t], b[t]), f(a[r], b[r]))
                    floor_metric = _quadratic_mean(
                        metric_floor(a[t], b[t], m), metric_floor(a[r], b[r], m)
                    )
                    _, noise_metric = change_noise(a[t], a[r], b[t], b[r], m)
                    noise_measure = measure_noise(a[t], a[r], b[t], b[r], m)
                    out.append(
                        {
                            "dataset": run["dataset"],
                            "model": run["model"],
                            "seed": int(run["seed"]),
                            "method": method,
                            "measure": m,
                            "reference": reference,
                            "floor_metric": floor_metric,
                            "noise_metric": noise_metric,
                            "factor_metric": _ratio(floor_metric, noise_metric),
                            "floor_measure": floor_measure,
                            "noise_measure": noise_measure,
                            "factor_measure": _ratio(floor_measure, noise_measure),
                        }
                    )
    return pd.DataFrame(out)


def _ratio(floor: float, noise: float) -> float:
    """Floor over noise: NaN without a floor or with a missing noise (constant
    or zero vector); infinite where the floor is positive and the change has no
    noise, as in a rank measure whose two series change the ranks alike."""
    if not floor > ZERO_FLOOR or np.isnan(noise):
        return np.nan
    return floor / noise if noise > 0 else np.inf


def _detectability(distance: float, noise: float) -> float:
    """Change over noise: NaN for no change and no noise, or a missing noise
    (constant or zero vector); infinite for a change without noise, as in a rank
    measure whose two series change the ranks alike."""
    if np.isnan(noise):
        return np.nan
    if noise > 0:
        return distance / noise
    return np.inf if distance > 0 else np.nan


def root_fraction(fraction):
    """The fraction of the change in the Euclidean (chord) distance, of which the
    cosine or Spearman distance is half the square: 1 - sqrt(1 - fraction)."""
    return 1.0 - np.sqrt(1.0 - np.asarray(fraction, dtype=float))


def _angle_of(distance):
    """The angle, in radians, of a cosine distance 1 - cos, from its chord."""
    return 2.0 * np.arcsin(np.sqrt(np.asarray(distance, dtype=float) / 2.0))


def angle_fraction(distance, fraction):
    """The fraction of the change in the angle, from the cosine distance at the
    milestone and the fraction in 1 - cos: the distance from the start is
    ``distance / (1 - fraction)``."""
    distance, fraction = (np.asarray(x, dtype=float) for x in (distance, fraction))
    done = fraction == 1.0  # the milestone is at the final explanation
    with np.errstate(divide="ignore", invalid="ignore"):
        start = distance / (1.0 - fraction)
        out = 1.0 - _angle_of(distance) / _angle_of(start)
    return np.where(done, 1.0, out)


def angle(a, b) -> float:
    """The angle between two vectors, in degrees, from the chord between the
    unit vectors, which keeps small angles exact."""
    chord = np.linalg.norm(_unit(np.asarray(a, float)) - _unit(np.asarray(b, float)))
    return float(np.degrees(2.0 * np.arcsin(chord / 2.0)))


def patience_rotation(
    runs: pd.DataFrame, pair=TRAJECTORY_PAIR, root: Path | None = None
) -> pd.DataFrame:
    """Per seed of a pair, at the point where patience fires (not the model it
    restores, which the readings use): the angle permutation importance turns
    from the previous recorded point, per epoch; the net angle from the
    patience point to the minimum, per epoch; their ratio; the angle to the
    final explanation; and the change from the previous point over its noise
    within the series, in the chord. No row for a seed whose patience does not
    fire or fires at the first recorded point."""
    out = []
    rows = runs[(runs["dataset"] == pair[0]) & (runs["model"] == pair[1])]
    for _, run in rows.iterrows():
        if not np.isfinite(run["patience_point"]):
            continue
        d = run_dir(*pair, int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        points, v = e["points"].astype(int), e[METHOD]
        b = np.load(d / "permutation_replicate.npz")[METHOD]
        i = int(np.searchsorted(points, run["patience_point"]))
        if not 1 <= i < len(points):
            continue
        j = list(points).index(int(run["holdout_min_point"]))
        per_epoch = angle(v[i], v[i - 1]) / (points[i] - points[i - 1])
        to_minimum = angle(v[i], v[j]) / (points[j] - points[i])
        distance, noise = change_noise(v[i], v[i - 1], b[i], b[i - 1], "cosine")
        out.append(
            {
                "seed": int(run["seed"]),
                "point": int(points[i]),
                "interval": int(points[i] - points[i - 1]),
                "per_epoch": per_epoch,
                "to_minimum_per_epoch": to_minimum,
                "over_mean_to_minimum": per_epoch / to_minimum,
                "to_final": angle(v[i], v[-1]),
                "over_noise": distance / noise if noise > 0 else np.inf,
            }
        )
    return pd.DataFrame(out)


def half_way(points, values) -> int:
    """The first point at which a series has gone half its way from its first
    to its last value, rising or falling."""
    values = np.asarray(values, dtype=float)
    middle = (values[0] + values[-1]) / 2
    past = values >= middle if values[-1] >= values[0] else values <= middle
    return int(np.asarray(points)[np.argmax(past)])


def signal_over_noise(vector, signal=SIGNAL_BITS) -> float:
    """Mean permutation importance of the signal bits over the mean absolute
    value on the noise bits."""
    v = np.asarray(vector, dtype=float)
    noise = np.delete(v, list(signal))
    return float(v[list(signal)].mean() / np.abs(noise).mean())


def parity_detection(root: Path | None = None, seeds=range(10)) -> pd.DataFrame:
    """Per seed of sparse parity: at epoch 50, the signal bits over the noise
    bits and the validation accuracy, also in standard deviations of a chance
    accuracy on the holdout; and the epochs at which the mean permutation
    importance of the signal bits (s), the validation accuracy and the fall of
    the validation loss from its peak go half way to their end value."""
    out = []
    chance_sd = np.sqrt(0.25 / PARITY_HOLDOUT)
    for seed in seeds:
        d = run_dir("sparse_parity", "mlp", seed, root)
        e = np.load(d / "explanations.npz")
        points, v = e["points"].astype(int), e[METHOD]
        h = json.loads((d / "history.json").read_text())
        epochs = np.asarray(h["points"])
        accuracy, loss = np.asarray(h["holdout_acc"]), np.asarray(h["holdout"])
        s = v[:, list(SIGNAL_BITS)].mean(axis=1)
        at50 = list(points).index(50)
        acc50 = float(accuracy[list(epochs).index(50)])
        peak = int(np.argmax(loss))
        out.append(
            {
                "seed": seed,
                "signal_over_noise_50": signal_over_noise(v[at50]),
                "accuracy_50": acc50,
                "accuracy_sd_50": (acc50 - 0.5) / chance_sd,
                "s_half": half_way(points, s),
                "accuracy_half": half_way(epochs, accuracy),
                "loss_peak": int(epochs[peak]),
                "loss_half": half_way(epochs[peak:], loss[peak:]),
            }
        )
    return pd.DataFrame(out)


def fraction_scales(readings: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Per pair, the median over the seeds of the fraction at the validation
    minimum against the final explanation, in the measure and in the root and,
    for the cosine, in the angle. A minimum at the last point is excluded."""
    s = select(body(readings), measure, "final", "holdout_min")
    s = s.dropna(subset=["fraction"]).copy()
    s["root"] = root_fraction(s["fraction"])
    columns = ["fraction", "root"]
    if measure == "cosine":
        s["angle"] = angle_fraction(s["distance"], s["fraction"])
        columns.append("angle")
    return s.groupby(["dataset", "model"])[columns].median()


def _span(values) -> tuple[float, float]:
    return float(np.min(values)), float(np.max(values))


def _median_span(values) -> tuple[float, float, float]:
    return (float(np.median(values)), *_span(values))


def explanation_numbers(readings: pd.DataFrame, runs: pd.DataFrame) -> dict:
    """Numbers about the explanations themselves, beyond what the definitions
    imply: detectability of the change at the minimum in the noise of its own
    series, the fraction in the root and in the angle, norm growth after the
    minimum, rotation on the Puma32H plateau, and early detection of the signal
    bits of sparse parity."""
    out = {}
    noise = series_noise_rows(runs)
    for reference in ("final", "previous"):
        out[f"{reference}_over_series_noise"] = {}
        for m in SERIES_NOISE_MEASURES:
            s = noise[(noise["reference"] == reference) & (noise["measure"] == m)]
            s = s.dropna(subset=["ratio"])
            pairs_ = s.groupby(["dataset", "model"])["ratio"].median()
            out[f"{reference}_over_series_noise"][m] = (
                float(s["ratio"].median()),
                *_span(pairs_),
                len(s),
            )
    bias = floor_bias_rows(runs, BIAS_METHODS)
    body_bias = bias[bias["method"] == METHOD]
    for reference in ("previous", "final"):
        out.setdefault("floor_over_series_noise", {})[reference] = {}
        for m in SERIES_NOISE_MEASURES:
            s = body_bias[
                (body_bias["reference"] == reference) & (body_bias["measure"] == m)
            ]
            entry = {}
            for unit in ("metric", "measure"):
                factor = s.dropna(subset=[f"factor_{unit}"])
                per_pair = factor.groupby(["dataset", "model"])[f"factor_{unit}"]
                entry[unit] = (
                    float(factor[f"factor_{unit}"].median()),
                    *_span(per_pair.median()),
                )
            factor = s["factor_metric"].dropna()
            entry["n"] = len(factor)
            entry["infinite"] = int(np.isinf(factor).sum())
            out["floor_over_series_noise"][reference][m] = entry
    chord = bias[(bias["reference"] == "previous") & (bias["measure"] == "cosine")]
    chord = chord.dropna(subset=["factor_metric"]).assign(
        ratio=lambda x: 1.0 / x["factor_metric"]
    )
    out["series_noise_over_floor_by_method"] = {}
    for method, g in chord.groupby("method"):
        per_pair = g.groupby(["dataset", "model"])["ratio"].median()
        out["series_noise_over_floor_by_method"][method] = (
            float(per_pair.median()),
            *_span(per_pair),
            len(per_pair),
        )
    out["fraction_scales"] = {}
    for m in ("cosine", "spearman"):
        med = fraction_scales(readings, m)
        scales = {c: _span(med[c]) for c in med.columns}
        for model in MODELS:
            part = med.xs(model, level="model")
            scales |= {f"{c}_{model}": _span(part[c]) for c in med.columns}
        if m == "cosine":
            scales["root_angle_gap"] = float((med["root"] - med["angle"]).abs().max())
        out["fraction_scales"][m] = scales
    mlp = norm_ratios(runs, "mlp", PARITY_METHODS)
    out["norm_ratio_mlp"] = {d: _span(mlp.loc[d]) for d in DATASETS}
    xgb = norm_ratios(runs, "xgb", [METHOD])[METHOD]
    out["norm_ratio_xgb_permutation"] = {d: float(xgb[d]) for d in DATASETS}
    turn = patience_rotation(runs)
    out["puma_patience_rotation"] = {"interval": _span(turn["interval"])} | {
        c: _median_span(turn[c])
        for c in ("per_epoch", "over_mean_to_minimum", "to_final", "over_noise")
    }
    parity = parity_detection()
    ratio = parity["signal_over_noise_50"]
    out["parity_signal_over_noise_50"] = (
        *_median_span(ratio),
        float(np.sort(ratio)[1]),
    )
    out["parity_accuracy_within_two_sd_50"] = int(
        (parity["accuracy_sd_50"].abs() < 2).sum()
    )
    for name, column in (("accuracy", "accuracy_half"), ("loss", "loss_half")):
        lag = parity["s_half"] - parity[column]
        out[f"parity_s_after_{name}"] = (
            float(lag.median()),
            int(lag.min()),
            int(lag.max()),
            int((lag > 0).sum()),
        )
    return out


def _rank_correlation(a, b) -> float:
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def text_numbers(readings, runs, truth, floors, sizes, parity, accuracy) -> dict:
    """Numbers quoted in the chapter that are in no table or figure."""
    b = body(readings)
    tab = runs[runs["dataset"].isin(DATASETS)]
    out = {}
    prev = {
        p: median_range(v)[0]
        for m in MEASURES
        for p, v in (
            (
                (p, m),
                per_seed(b, m, "previous", "holdout_min", "in_floors")[p],
            )
            for p in pairs()
        )
    }
    finite = {k: v for k, v in prev.items() if np.isfinite(v)}
    top = max(finite, key=finite.get)
    out["previous_max"] = (top, finite[top])
    out["previous_max_elsewhere"] = max(
        v for (p, _), v in finite.items() if p != top[0]
    )
    for m in MEASURES:
        meds = [
            median_range(v)[0]
            for v in per_seed(b, m, "final", "holdout_min", "in_floors").values()
        ]
        out[f"final_floors_{m}"] = (np.nanmin(meds), np.nanmax(meds))
    for name in ("patience_point", "gl2_point"):
        fired = tab[tab[name].notna()]
        out[f"{name}_before_min"] = (
            int((fired[name] < fired["holdout_min_point"]).sum()),
            len(fired),
        )
        out[f"{name}_not_fired"] = int(tab[name].isna().sum())
    out["after_min_median"] = float(tab["after_min"].median())
    out["after_min_range"] = (
        float(tab["after_min"].min()),
        float(tab["after_min"].max()),
    )
    out["min_at_last"] = int((tab["after_min"] == 0).sum())
    for m in ("cosine", "relative_l2"):
        s = select(b, m, "final", "holdout_min")
        out[f"tolerance_over_distance_{m}"] = float(
            np.nanmedian(s["tolerance"] / s["distance"])
        )
        s = select(b, m, "previous", "holdout_min")
        out[f"previous_tolerance_floors_{m}"] = float(
            np.nanmedian(s["tolerance"] / s["floor"])
        )
    out["zero_floor_end"] = zero_floor_counts(floors, "end")
    out["zero_floor_start"] = zero_floor_counts(floors, "start")
    syn = truth[(truth["dataset"] == "synthetic") & (truth["method"] == METHOD)]
    shares = []
    for _, run in tab[tab["dataset"] == "synthetic"].iterrows():
        t = syn[(syn["model"] == run["model"]) & (syn["seed"] == run["seed"])]
        t = t.set_index("point")["truth"]
        for name in MILESTONES:
            if np.isfinite(run[read_at(name)]):
                shares.append(t[t.index >= run[read_at(name)]].iloc[0])
    out["synthetic_share_at_milestones"] = (min(shares), max(shares))
    band = truth_band(truth, "sparse_parity", "mlp")
    for epoch in (1000, 2000):
        out[f"parity_{epoch}"] = (
            float(band.loc[epoch, "median"]),
            float(accuracy.loc[epoch, "median"]),
        )
    # sparse parity, every method at epoch 1,000
    at = truth[(truth["dataset"] == "sparse_parity") & (truth["point"] == 1000)]
    shares = at.groupby("method")["truth"].median()
    out["parity_1000_others"] = (
        float(shares.drop(METHOD).min()),
        float(shares.drop(METHOD).max()),
    )
    # the reading against the previous point follows the spacing of the points
    for pair in (("iris", "mlp"), ("vehicle", "mlp")):
        out[f"spacing_jump_{pair[0]}"] = spacing_jump(*pair, runs)
    # the distance to the final explanation follows the budget left after the
    # minimum, within each pair
    for m in ("relative_l2", "cosine"):
        s = select(b, m, "final", "holdout_min").merge(
            tab[["dataset", "model", "seed", "after_min"]],
            on=["dataset", "model", "seed"],
        )
        corr = [
            _rank_correlation(g["distance"], g["after_min"])
            for _, g in s.groupby(["dataset", "model"])
        ]
        out[f"final_vs_budget_left_{m}"] = (
            float(np.nanmedian(corr)),
            int(np.sum(np.array(corr) > 0)),
            len(corr),
        )
    # on the MLP, the relative L2 fraction is what the growth of the norm gives
    if sizes is not None:
        s = select(b, "relative_l2", "final", "holdout_min").merge(
            sizes, on=["dataset", "model", "seed"]
        )
        s = s[(s["model"] == "mlp") & s["fraction"].notna()]
        inverse = 1.0 / s["norm_ratio"]
        out["mlp_l2_fraction_vs_norm"] = (
            float(np.corrcoef(s["fraction"], inverse)[0, 1]),
            float(np.median(np.abs(s["fraction"] - inverse))),
        )
    # the previous point against the final explanation, every method
    every = readings[readings["dataset"].isin(DATASETS)]
    every = every[every["milestone"] == "holdout_min"]
    every = every[every["point"] != every["ref_point"]]  # not with itself
    wide = every.pivot_table(
        index=["dataset", "model", "seed", "method", "measure"],
        columns="reference",
        values="distance",
    ).dropna(subset=["previous", "final"])
    med = wide.groupby(level=["dataset", "model", "method", "measure"]).median()
    # the plateau of the MLP on Puma32H
    t = trajectory("puma32h", "mlp", runs)
    out["puma_plateau_epoch_20"] = (
        float(pd.DataFrame(t["previous"]).loc[20].median()),
        float(pd.DataFrame(t["final_abs"]).loc[20].median()),
    )
    puma = tab[(tab["dataset"] == "puma32h") & (tab["model"] == "mlp")]
    out["puma_gl2_on_plateau"] = int(
        (puma["gl2_point"] < puma["holdout_min_point"] / 4).sum()
    )
    # the minimum is added to the grid, so the interval ending at it is short
    shorter, late = 0, 0
    for _, run in tab.iterrows():
        e = np.load(
            run_dir(run["dataset"], run["model"], int(run["seed"])) / "explanations.npz"
        )
        points = e["points"].astype(int)
        at = int(run["holdout_min_point"])
        if at <= 0.05 * run["budget"]:
            continue
        grid = points[points != at]
        spacing = np.median(np.diff(grid[grid > 0.05 * run["budget"]]))
        i = list(points).index(at)
        late += 1
        shorter += int(at - points[i - 1] < spacing)
    out["inserted_minimum_shorter"] = (shorter, late)
    out["previous_below_final"] = (
        int((med["previous"] < med["final"]).sum()),
        int((med["previous"] == med["final"]).sum()),
        len(med),
    )
    # the guided run: the tolerance after the minimum over the distance at it,
    # with the final explanation as reference
    d, m, seed = IRIS_RUN
    out["iris_tolerance_over_distance"] = {}
    for measure in ("cosine", "relative_l2"):
        s = select(b, measure, "final", "holdout_min")
        row = s[(s["dataset"] == d) & (s["model"] == m) & (s["seed"] == seed)].iloc[0]
        out["iris_tolerance_over_distance"][measure] = float(
            row["tolerance"] / row["distance"]
        )
    # the other methods with a floor: the cosine against the previous point at
    # the minimum, in floors, median over the seeds of each pair that has one
    s = select(every, "cosine", "previous", "holdout_min")
    out["previous_cosine_floors"] = {}
    for method in ("kernel_shap", "lime"):
        meds = s[s["method"] == method].groupby(["dataset", "model"])["in_floors"]
        out["previous_cosine_floors"][method] = {
            p: float(v) for p, v in meds.median().dropna().items()
        }
    # the pairs whose median distance to the final explanation is within the
    # noise of the explainer, in each measure's own unit
    out["within_noise"] = noise_counts(
        unit_rows(readings, runs, l2_noise=l2_noise_rows(runs))
    )
    out |= explanation_numbers(readings, runs)
    return out


def spacing_jump_angle(
    dataset: str, model: str, runs: pd.DataFrame, root: Path | None = None
) -> tuple[float, float]:
    """As ``spacing_jump``, with the change read as the angle in degrees."""
    spacing, change = [], []
    rows = runs[(runs["dataset"] == dataset) & (runs["model"] == model)]
    for _, run in rows.iterrows():
        d = run_dir(dataset, model, int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        points, v = e["points"].astype(int), e[METHOD]
        keep = points != int(run["holdout_min_point"])
        points, v = points[keep], v[keep]
        i = int(np.searchsorted(points, 0.05 * run["budget"], side="right"))
        gaps = np.diff(points)
        turn = np.array([angle(v[t], v[t - 1]) for t in range(1, len(v))])
        before, after = slice(i - 4, i - 1), slice(i, i + 3)
        spacing.append(gaps[after].mean() / gaps[before].mean())
        change.append(np.median(turn[after]) / np.median(turn[before]))
    return float(np.median(spacing)), float(np.median(change))


def reading_numbers(readings: pd.DataFrame, runs: pd.DataFrame) -> dict:
    """Numbers of the results chapter, read in each measure's own unit, that are
    in no table or figure."""
    out = {}

    def rows(reference, milestone):
        noise = l2_noise_rows(runs, reference=reference, milestone=milestone)
        return unit_rows(readings, runs, milestone, noise, reference=reference)

    final, previous = rows("final", "holdout_min"), rows("previous", "holdout_min")
    out["final_within_noise"] = noise_counts(final)
    out["previous_within_noise"] = noise_counts(previous)
    med_final, med_previous = unit_medians(final), unit_medians(previous)
    for name, med in (("final", med_final), ("previous", med_previous)):
        for m in ("cosine", "relative_l2"):
            v = med.xs(m, level="measure")["value"]
            out[f"{name}_{m}_range"] = _span(v)
        out[f"{name}_outside"] = {
            m: sorted(
                p
                for p, row in med.xs(m, level="measure").iterrows()
                if not within_noise(m, row["value"], row["noise"])
            )
            for m in READINGS
        }
    # the smallest and the largest seed of each reading, against the final
    ranges = final.groupby(["dataset", "model", "measure"])["value"]
    out["final_seed_range"] = {k: (float(v.min()), float(v.max())) for k, v in ranges}
    # how far outside the band the angle is, as a multiple of the noise
    cos = med_final.xs("cosine", level="measure")
    times = (cos["value"] / cos["noise"]).round(1)
    out["final_angle_over_noise"] = {p: float(x) for p, x in times.items() if x > 1}
    # seeds outside the band of the Spearman correlation, XGBoost on Puma32H
    s = final[
        (final["dataset"] == "puma32h")
        & (final["model"] == "xgb")
        & (final["measure"] == "spearman")
    ]
    out["puma_xgb_spearman_seeds_out"] = int((s["value"] < s["noise"]).sum())
    # the MLP on Puma32H at patience, against the final explanation
    at = unit_medians(rows("final", "patience")).loc[("puma32h", "mlp")]
    out["puma_mlp_patience"] = {m: float(at.loc[m, "value"]) for m in READINGS}
    t = trajectory("puma32h", "mlp", runs)
    out["puma_mlp_epoch_20"] = tuple(
        float(np.median(own_unit("cosine", pd.DataFrame(t[k]).loc[20].to_numpy(), 0)))
        for k in ("previous_abs", "previous_floor", "final_abs")
    )
    for pair in (("iris", "mlp"), ("vehicle", "mlp")):
        out[f"spacing_jump_angle_{pair[0]}"] = spacing_jump_angle(*pair, runs)
    # the median noise of the pairs the chapter names, in the unit of each reading
    out["final_noise"] = {
        k: float(v) for k, v in med_final["noise"].items() if k[:2] in NAMED_PAIRS
    }
    out["puma_mlp_patience_noise"] = {m: float(at.loc[m, "noise"]) for m in READINGS}
    # seeds whose minimum is the last point, counted as perfect agreement
    out["final_within_noise_with_last_point"] = noise_counts(
        pd.concat([final, last_point_rows(readings, runs)])
    )
    out |= puma_rules(runs)
    out |= iris_vectors()
    return out


# The pairs whose noise the results chapter quotes
NAMED_PAIRS = (
    ("breast_cancer", "mlp"),
    ("breast_cancer", "xgb"),
    ("spambase", "mlp"),
    ("spambase", "xgb"),
    ("puma32h", "mlp"),
    ("puma32h", "xgb"),
)


def last_point_rows(readings: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Seeds whose validation minimum is the last point, as if they had a
    reading against the final explanation: perfect agreement in every measure,
    with the floor of their last point as noise."""
    k = runs.set_index(["dataset", "model", "seed"])["jaccard_k"]
    b = body(readings)
    s = b[
        (b["reference"] == "final")
        & (b["milestone"] == "holdout_min")
        & (b["point"] == b["ref_point"])
    ]
    out = []
    for _, row in s.iterrows():
        kk = int(k[(row["dataset"], row["model"], int(row["seed"]))])
        m = row["measure"]
        out.append(
            {
                "dataset": row["dataset"],
                "model": row["model"],
                "seed": int(row["seed"]),
                "measure": m,
                "k": kk,
                "value": own_unit(m, 0.0, kk),
                # the floor of the last point, over the norm of its replicate,
                # which is close to the final norm
                "noise": own_unit(m, row["floor"], kk),
            }
        )
    return pd.DataFrame(out)


def puma_rules(runs: pd.DataFrame, root: Path | None = None) -> dict:
    """The loss rules on the plateau of the MLP on Puma32H: the epochs at which
    patience and GL2 fire, the validation loss there, at the start and at the
    minimum, and the least ratio of that loss to its seed's minimum. A rule is
    on the plateau when it fires before a quarter of the epoch of the
    minimum."""
    rows = runs[(runs["dataset"] == "puma32h") & (runs["model"] == "mlp")]
    fired, losses, ratios, start, least = {"patience": [], "gl2": []}, [], [], [], []
    restored, restored_loss = [], []
    for _, run in rows.iterrows():
        d = run_dir("puma32h", "mlp", int(run["seed"]), root)
        h = json.loads((d / "history.json").read_text())
        loss = dict(zip(h["points"], h["holdout"], strict=True))
        start.append(h["holdout"][0])
        least.append(min(h["holdout"]))
        for name in fired:
            at = run[f"{name}_point"]
            if np.isfinite(at) and at < run["holdout_min_point"] / 4:
                fired[name].append(int(at))
                losses.append(loss[int(at)])
                ratios.append(loss[int(at)] / least[-1])
        back = run["patience_restored_point"]
        if np.isfinite(back) and run["patience_point"] < run["holdout_min_point"] / 4:
            restored.append(int(back))
            restored_loss.append(loss[int(back)])
            ratios.append(loss[int(back)] / least[-1])
    return {
        "puma_patience_restored_epochs": _span(restored),
        "puma_patience_restored_loss": _span(restored_loss),
        "puma_patience_epochs": _span(fired["patience"]),
        "puma_gl2_epochs": (*_span(fired["gl2"]), len(fired["gl2"])),
        "puma_rules_loss": _span(losses),
        "puma_rules_over_minimum": float(min(ratios)),
        "puma_loss_start": _span(start),
        "puma_loss_minimum": _span(least),
    }


def iris_vectors(root: Path | None = None) -> dict:
    """Permutation importance of the Iris run at the minimum and at the end, and
    the ratio of their norms."""
    d, m, seed = IRIS_RUN
    e = np.load(run_dir(d, m, seed, root) / "explanations.npz")
    runs = load("runs")
    run = runs[(runs["dataset"] == d) & (runs["model"] == m) & (runs["seed"] == seed)]
    t = list(e["points"]).index(int(run["holdout_min_point"].iloc[0]))
    v = e[METHOD]
    return {
        "iris_vector_minimum": tuple(float(x) for x in v[t]),
        "iris_vector_end": tuple(float(x) for x in v[-1]),
        "iris_norm_ratio": float(np.linalg.norm(v[-1]) / np.linalg.norm(v[t])),
    }


# --- everything ---------------------------------------------------------------


def write_all() -> list[Path]:
    matplotlib.use("agg")
    readings, runs, truth = load("readings"), load("runs"), load("truth")
    sizes, l2 = size_rows(runs), l2_noise_rows(runs)
    units = unit_rows(readings, runs, l2_noise=l2)
    written = [
        write_milestone_table(readings, runs, norm_ratios=sizes, l2_noise=l2),
        write_iris_table(readings, runs),
        write_models_table(sizes),
        write_parity_table(parity_rows()),
        *(
            write_reading_table(
                readings,
                runs,
                ref,
                m,
                l2_noise_rows(runs, reference=ref, milestone=m),
            )
            for ref, m in READING_TABLES
        ),
    ]
    for make, path in (
        (lambda: figure_readings(units), READINGS_FIGURE),
        (lambda: figure_truth(truth, accuracy_band()), TRUTH_FIGURE),
        (lambda: figure_trajectory(runs), TRAJECTORY_FIGURE),
        (lambda: figure_norms(runs), NORMS_FIGURE),
    ):
        fig = make()
        written.append(style.save(fig, path))
        plt.close(fig)
    return written


def one_end_noise_rows(
    readings: pd.DataFrame,
    runs: pd.DataFrame,
    end: str,
    root: Path | None = None,
) -> pd.DataFrame:
    """As ``unit_rows`` for the minimum against the final explanation, but with
    each seed's noise the explanation-to-replicate distance at one point only,
    the minimum (``end="minimum"``) or the final point, instead of the quadratic
    mean of the two. Relative L2 is over the norm of the final explanation."""
    rows = unit_rows(readings, runs)
    distance = {
        "spearman": lambda a, b, k: 1.0 - ms.spearman(a, b),
        "jaccard": lambda a, b, k: 1.0 - ms.jaccard(a, b, k),
        "cosine": lambda a, b, k: 1.0 - ms.cosine(a, b),
    }
    runs = runs.set_index(["dataset", "model", "seed"])
    noise, cache = [], {}
    for _, row in rows.iterrows():
        key = (row["dataset"], row["model"], int(row["seed"]))
        if key not in cache:
            d = run_dir(*key, root)
            a = np.load(d / "explanations.npz")
            b = np.load(d / "permutation_replicate.npz")[METHOD]
            t = list(a["points"]).index(int(runs.loc[key, "holdout_min_point"]))
            at = t if end == "minimum" else len(b) - 1
            cache[key] = (a[METHOD][at], b[at], a[METHOD][-1])
        x, y, final = cache[key]
        m = row["measure"]
        if m == "relative_l2":
            noise.append(100.0 * np.linalg.norm(x - y) / np.linalg.norm(final))
        else:
            noise.append(own_unit(m, distance[m](x, y, int(row["k"])), int(row["k"])))
    return rows.assign(noise=noise)


def budget_left_correlation(
    readings: pd.DataFrame, runs: pd.DataFrame, measure: str
) -> tuple[float, int, int]:
    """Rank correlation over the seeds, within each pair, between the distance
    at the minimum against the final explanation and the fraction of the budget
    after it: the median over the pairs, the pairs with a positive value, and
    the pairs."""
    s = select(body(readings), measure, "final", "holdout_min").merge(
        runs[["dataset", "model", "seed", "after_min"]],
        on=["dataset", "model", "seed"],
    )
    corr = [
        _rank_correlation(g["distance"], g["after_min"])
        for _, g in s.groupby(["dataset", "model"])
    ]
    return (
        float(np.nanmedian(corr)),
        int(np.sum(np.array(corr) > 0)),
        len(corr),
    )


def discussion_numbers(
    readings: pd.DataFrame, runs: pd.DataFrame, root: Path | None = None
) -> dict:
    """Numbers of the discussion: the pairs within the noise when it is read at
    one end only, the share of the Puma32H final explanation held by its two
    largest entries, and the rank correlation of the distance at the minimum
    with the budget left after it."""
    out = {
        "noise_at_one_end": {
            end: noise_counts(one_end_noise_rows(readings, runs, end, root))
            for end in ("minimum", "final")
        }
    }
    shares = {}
    for model in MODELS:
        absolute, squared = [], []
        for _, run in runs[
            (runs["dataset"] == "puma32h") & (runs["model"] == model)
        ].iterrows():
            d = run_dir("puma32h", model, int(run["seed"]), root)
            v = np.abs(np.load(d / "explanations.npz")[METHOD][-1])
            top = np.sort(v)[-2:]
            absolute.append(top.sum() / v.sum())
            squared.append((top**2).sum() / (v**2).sum())
        shares[model] = (float(np.median(absolute)), float(np.median(squared)))
    out["puma_top_two_share"] = shares
    out["budget_left_rank_correlation"] = {
        m: budget_left_correlation(readings, runs, m)
        for m in ("relative_l2", "cosine", "spearman", "jaccard")
    }
    return out


if __name__ == "__main__":
    for p in write_all():
        print(p)
    runs = load("runs")
    rows = unit_rows(load("readings"), runs, l2_noise=l2_noise_rows(runs))
    for measure, (inside, total) in noise_counts(rows).items():
        print(f"within the noise, {measure}: {inside} of {total} pairs")
