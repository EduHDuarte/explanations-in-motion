"""Appendix figures and tables for the nine non-permutation methods.

Writes ``figures/resultados/other-methods-{dataset}.pdf`` and
``tables/other-methods-{dataset}.tex`` for each dataset, and the numbers the
appendix quotes (``appendix_numbers``). It reads the ``readings``, ``bootstrap``
and ``runs`` tables and the saved runs (for the sampling noise) through
``results``.

Methods: on the MLP, feature ablation, LIME, KernelSHAP and the five gradient
methods; on XGBoost, feature ablation, LIME, KernelSHAP and TreeSHAP. Each
figure compares the explanation at the minimum of the validation loss with the
previous recorded point and with the final explanation: one panel per reading,
each in its own unit (``results.READINGS``), laid out like the main-text
permutation-importance figure. The relative L2 distance is a percentage of the
norm of the reference (previous point or final explanation).

Noise: LIME, KernelSHAP and SmoothGrad draw random numbers, so they have a
replicate and an explainer noise. The grey band of a series runs from perfect
agreement to the median noise over its seeds. Deterministic methods repeat
exactly and have no band. SmoothGrad's noise in the angle is at the resolution
of the single-precision attributions it is stored in, so its band is drawn but
too narrow to see.

Each seed also carries the bootstrap band of its explained rows (2.5th and
97.5th percentiles over 1,000 resamplings, from ``bootstrap.csv``). A point is
not compared with itself: a minimum at the last point has no reading, and no
band, against the final explanation.

Perfect agreement is at the left of every panel, so the Spearman axis is
inverted. The top-k panel draws the attributes swapped (k minus those in
common) with the dataset's k in its label, and omits the bootstrap bands, where
those of the seeds stack into bars. A panel title counts the rows with a noise
band whose median against the final explanation is outside the median noise.

Run with ``uv run python -m eim.thesis.other_methods``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from eim.thesis import paths, results, style

DATASETS = results.DATASETS
MODELS = results.MODELS
READINGS = results.READINGS
MILESTONE = "holdout_min"
REFERENCES = ("previous", "final")
# Methods outside the main text, per model, in the style's order
ROWS: dict[str, tuple[str, ...]] = {
    model: tuple(
        m
        for m in style.METHODS
        if m in results.NORM_METHODS[model] and m != "permutation"
    )
    for model in MODELS
}
# Methods with a replicate, hence a noise; the others are deterministic
SAMPLING = ("lime", "kernel_shap", "smoothgrad")
KEYS = ["dataset", "model", "seed", "method", "measure", "reference", "milestone"]
FIGURE = paths.FIGURES / "resultados" / "other-methods-{dataset}.pdf"
TABLE = paths.TABLES / "other-methods-{dataset}.tex"
REFERENCE_HEADS = {"previous": "prev.", "final": "final"}
NOISE_LABEL = "noise floor"
MEDIAN_LABEL = "median over the seeds"
COUNT_HEADER = "prev. | final"
COUNT_SIZE = 9  # the counts at the right of the axes, in points
# As the main readings' axes, but relative L2 is over the norm of either
# reference; on two lines, as one line is wider than its panel
AXES = results.READING_AXES | {"relative_l2": "relative L2\n(% of the reference norm)"}

GAP_FAMILY = 0.5  # rows: the space between two families of methods
GAP_MODEL = 1.0  # rows: the space between the two models
REFERENCE_OFFSET = 0.25  # rows: the previous point above, the final below
TICK_HALF = 0.2  # rows: half the height of a median tick
SEED_SPREAD = 0.15  # rows: the seeds of a series are drawn over ± this
SEED_DOT = 9  # area of a dot, in points squared, as in the main readings figure
# A little under twice REFERENCE_OFFSET, so the bands of the two series of a row
# do not touch
NOISE_HEIGHT = 0.46
# Thinner and lighter than the dots: bands of many seeds sharing an end, as at
# perfect agreement, stack into a bar
BAND_WIDTH = 0.4
BAND_ALPHA = 0.6


# --- the readings -------------------------------------------------------------


def load(root: Path | None = None) -> pd.DataFrame:
    """The readings of the nine methods on the tabular datasets, each with the
    bootstrap band of its explained rows."""
    readings = results.load("readings", root)
    bootstrap = results.load("bootstrap", root)
    methods = {m for ms in ROWS.values() for m in ms}
    keep = readings["dataset"].isin(DATASETS) & readings["method"].isin(methods)
    return readings[keep].merge(bootstrap, on=KEYS, how="left")


def l2_noise(runs: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """The noise of the relative L2 distance of every sampling method at the
    minimum, against each reference, per run (``results.l2_noise_rows``)."""
    parts = []
    for method in SAMPLING:
        for reference in REFERENCES:
            part = results.l2_noise_rows(runs, root, reference, MILESTONE, method)
            parts.append(part.assign(method=method, reference=reference))
    return pd.concat(parts, ignore_index=True)


def in_units(
    readings: pd.DataFrame, runs: pd.DataFrame, l2: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Per seed, method, reading and reference, at the minimum of the validation
    loss: the reading in its own unit, the bootstrap band of the reading and the
    noise of the explainer in the same unit. A point is not compared with
    itself, and a seed without a distance has no row. The bootstrap band is
    converted at both ends and then ordered, as the conversion of the Spearman
    correlation and of the attributes in common falls where the distance
    grows. The noise is the floor of the analysis converted, and for the
    relative L2 distance ``l2`` (``l2_noise``), in percent of the norm of the
    reference; without it the relative L2 distance has no noise. The
    deterministic methods have no noise."""
    k = runs.set_index(["dataset", "model", "seed"])["jaccard_k"]
    at = readings[
        (readings["milestone"] == MILESTONE)
        & readings["reference"].isin(REFERENCES)
        & (readings["point"] != readings["ref_point"])
        & np.isfinite(readings["distance"].to_numpy(float))
    ]
    keys = pd.MultiIndex.from_frame(at[["dataset", "model", "seed"]])
    at = at.assign(k=k.reindex(keys).to_numpy(int))
    if l2 is not None:
        l2 = l2.rename(columns={"noise": "l2_noise"})
        at = at.merge(
            l2, on=["dataset", "model", "seed", "method", "reference"], how="left"
        )
    out = []
    for measure in READINGS:
        s = at[at["measure"] == measure]
        d, k_ = s["distance"].to_numpy(float), s["k"].to_numpy(int)
        ends = [
            results.own_unit(measure, s[c].to_numpy(float), k_)
            for c in ("distance_lo", "distance_hi")
        ]
        if measure == "relative_l2":
            noise = s["l2_noise"].to_numpy(float) if l2 is not None else np.nan
        else:
            noise = results.own_unit(measure, s["floor"].to_numpy(float), k_)
        noise = np.where(s["method"].isin(SAMPLING), noise, np.nan)
        out.append(
            pd.DataFrame(
                {
                    "dataset": s["dataset"].to_numpy(),
                    "model": s["model"].to_numpy(),
                    "seed": s["seed"].to_numpy(int),
                    "method": s["method"].to_numpy(),
                    "measure": measure,
                    "reference": s["reference"].to_numpy(),
                    "k": k_,
                    "value": results.own_unit(measure, d, k_),
                    "lo": np.minimum(*ends),
                    "hi": np.maximum(*ends),
                    "noise": noise,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def series(
    units: pd.DataFrame,
    dataset: str,
    model: str,
    method: str,
    measure: str,
    reference: str,
) -> pd.DataFrame:
    """The seeds with a reading at the minimum of the validation loss, in the
    order of the seeds; a point compared with itself is left out."""
    s = units[
        (units["dataset"] == dataset)
        & (units["model"] == model)
        & (units["method"] == method)
        & (units["measure"] == measure)
        & (units["reference"] == reference)
    ]
    return s[np.isfinite(s["value"].to_numpy(float))].sort_values("seed")


def dataset_k(units: pd.DataFrame, dataset: str) -> int | None:
    """The k of the top-k sets of a dataset, one for every run of it; ``None``
    where the dataset has no reading."""
    ks = set(units[units["dataset"] == dataset]["k"])
    if len(ks) > 1:
        raise ValueError(f"{dataset} has more than one k: {sorted(ks)}")
    return int(ks.pop()) if ks else None


# --- the figure ---------------------------------------------------------------


def row_positions() -> list[tuple[str, str, float]]:
    """The height of each row, model by model and family by family, with a gap
    between two families and a larger one between the models."""
    out, y = [], 0.0
    for i, model in enumerate(MODELS):
        if i:
            y += GAP_MODEL
        previous = None
        for method in ROWS[model]:
            fam = style.method(method).family
            if previous is not None and fam != previous:
                y += GAP_FAMILY
            out.append((model, method, y))
            previous = fam
            y += 1.0
    return out


def method_label(method: str) -> str:
    """The name of a method in the figures of the thesis: the style's label,
    unless the map of the results chapter renames it, so that one map names
    the methods in every figure and table."""
    return results.METHOD_LABELS.get(method, style.method(method).label)


def row_label(model: str, method: str) -> str:
    return f"{results.MODEL_LABELS[model]}, {method_label(method)}"


def _draw_noise(ax, s: pd.DataFrame, measure: str, y: float, key: str) -> None:
    """The explainer noise of a series: a grey band from perfect agreement to
    the median noise over its seeds, behind the dots; none where the series
    has no noise. The top-k reading is drawn as the attributes swapped."""
    k = int(s["k"].iloc[0])
    if measure == "jaccard":
        perfect, noise = 0.0, float(results.swapped(s["noise"].median(), k))
    else:
        perfect, noise = results.PERFECT[measure], s["noise"].median()
    if np.isfinite(noise):
        ax.barh(
            y,
            noise - perfect,
            left=perfect,
            height=NOISE_HEIGHT,
            color=style.LIGHT_GREY,
            alpha=0.5,
            linewidth=0,
            zorder=1,
            label=NOISE_LABEL,
            gid=f"noise:{key}",
        )


def _draw_series(
    ax, s: pd.DataFrame, y: float, reference: str, key: str, measure: str
) -> None:
    look = results.SERIES_STYLE[reference]
    # each seed keeps its own height in both series of a row
    slots = np.linspace(-SEED_SPREAD, SEED_SPREAD, results.SEEDS)
    heights = y + slots[s["seed"].to_numpy(int)]
    lo, hi = s["lo"].to_numpy(float), s["hi"].to_numpy(float)
    band = np.isfinite(lo) & np.isfinite(hi)
    # not in the top-k panel, where the bands stack into grey bars
    if band.any() and measure != "jaccard":
        lines = ax.hlines(
            heights[band],
            lo[band],
            hi[band],
            color=look["color"],
            linewidth=BAND_WIDTH,
            alpha=BAND_ALPHA,
        )
        lines.set_gid(f"band:{key}")
    values = s["value"].to_numpy(float)
    if measure == "jaccard":
        values = results.swapped(values, s["k"].to_numpy(int))
    dots = ax.scatter(
        values,
        heights,
        s=SEED_DOT,
        marker=look["marker"],
        facecolors=look["facecolor"],
        edgecolors=look["color"],
        linewidths=0.7,
        zorder=3,
        label=results.REFERENCE_LABELS[reference],
    )
    dots.set_gid(f"seeds:{key}")
    median = float(np.median(values))
    (tick,) = ax.plot(
        [median, median], [y - TICK_HALF, y + TICK_HALF], color=look["color"]
    )
    results.outline_tick(tick)
    tick.set_gid(f"median:{key}")


def _count(ax, y: float, counts, gid: str) -> None:
    """The seeds of each reference, previous then final, at the right of the
    axis, where a row has fewer than all of them."""
    if min(counts) >= results.SEEDS:
        return
    text = ax.annotate(
        " | ".join(str(n) for n in counts),
        xy=(1.0, y),
        xycoords=("axes fraction", "data"),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=COUNT_SIZE,
        color=style.DARK_GREY,
        annotation_clip=False,
    )
    text.set_gid(gid)


def _count_header(ax, y: float) -> None:
    """What the counts at the right of the axis are, above the first row."""
    text = ax.annotate(
        COUNT_HEADER,
        xy=(1.0, y),
        xycoords=("axes fraction", "data"),
        xytext=(3, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=COUNT_SIZE,
        color=style.DARK_GREY,
        annotation_clip=False,
    )
    text.set_gid("count-header")


def outside_counts(units: pd.DataFrame, dataset: str, measure: str) -> tuple[int, int]:
    """The rows of a dataset against the final explanation whose median reading
    is outside the median noise, and the rows with a noise band: the median of
    the readings and that of the noise are taken per row, as ``within_noise``
    compares them."""
    outside = total = 0
    for model, method, _ in row_positions():
        s = series(units, dataset, model, method, measure, "final")
        noise = s["noise"].median() if not s.empty else np.nan
        if not np.isfinite(noise):
            continue
        total += 1
        outside += not results.within_noise(measure, s["value"].median(), noise)
    return outside, total


def figure(units: pd.DataFrame, dataset: str) -> Figure:
    """The explanation at the minimum of the validation loss, against the
    previous point and the final explanation, one dot per seed with its
    bootstrap band and a tick at the median, and the explainer noise as a grey
    band behind each series; one panel per reading, every axis linear."""
    style.apply()
    fig, axes = plt.subplots(
        2, 2, figsize=style.figsize("full", 1.55), layout="constrained"
    )
    rows = row_positions()
    k = dataset_k(units, dataset)
    for i, (ax, measure) in enumerate(zip(axes.flat, READINGS, strict=True)):
        for model, method, y in rows:
            counts = []
            for reference in REFERENCES:
                s = series(units, dataset, model, method, measure, reference)
                counts.append(len(s))
                if s.empty:
                    continue
                offset = (-1 if reference == "previous" else 1) * REFERENCE_OFFSET
                key = f"{reference}:{measure}:{model}:{method}"
                _draw_noise(ax, s, measure, y + offset, key)
                _draw_series(ax, s, y + offset, reference, key, measure)
            # counts once per row, in the right column
            if i % 2 == 1:
                _count(ax, y, counts, f"count:{measure}:{model}:{method}")
        if i % 2 == 1 and any(
            (t.get_gid() or "").startswith("count:") for t in ax.texts
        ):
            _count_header(ax, rows[0][2] - 0.75)
        if measure == "jaccard":
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            # room for the dots at zero and at k
            ax.set_xlim(left=-0.4, right=None if k is None else k + 0.5)
        elif measure == "spearman":
            # perfect agreement, 1, at the left
            ax.set_xlim(1.02, ax.get_xlim()[0])
        else:
            # a small margin keeps the dots at zero off the left spine
            ax.set_xlim(left=0)
            ax.set_xlim(left=-0.06 * ax.get_xlim()[1])
        ax.set_yticks([y for *_, y in rows])
        ax.set_yticklabels(
            [row_label(m, me) for m, me, _ in rows] if i % 2 == 0 else []
        )
        ax.set_ylim(rows[-1][2] + 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        label = AXES[measure]
        if measure == "jaccard" and k is not None:
            label += f" ($k = {k}$)"
        ax.set_xlabel(f"{label}\n{results.direction_cue('the reference')}")
        outside, total = outside_counts(units, dataset, measure)
        # three lines: the panels are narrower than in the main figure
        title = (
            f"{results.READING_TITLES[measure]}\nabove the noise floor (final):\n"
            f"{outside} of {total} rows with a band"
        )
        style.panel_label(ax, i, title)
    handles, labels = [], []
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    # legend proxy for the median tick
    (median,) = axes.flat[0].plot([], [], color=style.BLACK, label=MEDIAN_LABEL)
    results.outline_tick(median)
    handles.append(median)
    labels.append(MEDIAN_LABEL)
    wanted = [results.REFERENCE_LABELS[r] for r in REFERENCES] + [
        MEDIAN_LABEL,
        NOISE_LABEL,
    ]
    order = [labels.index(lab) for lab in wanted if lab in labels]
    fig.legend(
        [handles[j] for j in order],
        [labels[j] for j in order],
        loc="outside upper center",
        ncols=4,
        handletextpad=0.2,
    )
    fig.get_layout_engine().set(wspace=results.PANEL_GAP)
    return fig


# --- the table ----------------------------------------------------------------


def table_rows(units: pd.DataFrame, dataset: str) -> list[dict]:
    """Per method, the median over the seeds of each reading at the minimum,
    against each reference, with the smallest and largest seed and the number
    of seeds, as ``results.median_range`` gives them."""
    rows = []
    for model, method, _ in row_positions():
        row = {"model": model, "method": method}
        for measure in READINGS:
            row[measure] = {
                ref: results.median_range(
                    series(units, dataset, model, method, measure, ref)["value"]
                )
                for ref in REFERENCES
            }
        rows.append(row)
    return rows


def write_table(units: pd.DataFrame, dataset: str, path=None) -> Path:
    """The table of a dataset: one row per method, two columns per reading, the
    previous point and the final explanation. The attributes in common are
    written without their k, which the head of the column gives."""
    spec, rules = results._groups((2, *(len(REFERENCES),) * len(READINGS)))
    k = dataset_k(units, dataset)
    labels = {
        m: results.READING_LABELS[m].replace(" in common", f" ($k = {k}$)")
        for m in READINGS
    }
    heads = " & ".join(
        f"\\multicolumn{{{len(REFERENCES)}}}{{c}}{{{labels[m]}}}" for m in READINGS
    )
    refs = " & ".join(REFERENCE_HEADS[r] for r in REFERENCES)
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\hline",
        f" & & {heads} \\\\",
        rules,
        "model & method & " + " & ".join([refs] * len(READINGS)) + " \\\\",
        "\\hline",
    ]
    previous = None
    for row in table_rows(units, dataset):
        model, method = row["model"], row["method"]
        cells = [
            results.MODEL_LABELS[model] if model != previous else "",
            method_label(method),
        ]
        previous = model
        for measure in READINGS:
            for ref in REFERENCES:
                median, _, _, n = row[measure][ref]
                cells.append(results.counted(results.noise_cell(measure, median), n))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path) if path is not None else table_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def table_path(dataset: str) -> Path:
    return Path(str(TABLE).format(dataset=dataset.replace("_", "-")))


# --- the numbers of the text ----------------------------------------------------


def reference_order(medians: pd.DataFrame) -> dict[str, int]:
    """How the median distance to the previous point compares with that to the
    final explanation, over the rows with both; an equality of two zeros is
    also counted apart."""
    both = medians.dropna(subset=list(REFERENCES))
    prev, final = both["previous"], both["final"]
    equal = prev == final
    return {
        "below": int((prev < final).sum()),
        "equal": int(equal.sum()),
        "equal_zero": int((equal & (prev == 0)).sum()),
        "above": int((prev > final).sum()),
        "total": len(both),
    }


def _factor(values) -> float:
    """The largest over the smallest of the positive values, ``nan`` unless
    there are two of them."""
    v = np.asarray(values, dtype=float)
    v = v[v > 0]
    return float(v.max() / v.min()) if len(v) > 1 else float("nan")


def appendix_numbers(readings: pd.DataFrame, units: pd.DataFrame) -> dict:
    """The numbers the appendix quotes, read from the same readings as its
    figures and tables: ``readings`` for the distances, ``units`` (``in_units``)
    for the readings in their own units."""
    out = {}
    at = readings[
        (readings["milestone"] == MILESTONE)
        & readings["reference"].isin(REFERENCES)
        & (readings["point"] != readings["ref_point"])
    ]
    # order of the references, by the median distance (which has no unit)
    keys = ["dataset", "model", "method", "measure"]
    medians = at.groupby([*keys, "reference"])["distance"].median().unstack()
    out["order"] = reference_order(medians)
    both = medians.dropna(subset=list(REFERENCES))
    zero = both[(both["previous"] == both["final"]) & (both["previous"] == 0)]
    out["order_zero_measures"] = set(zero.index.get_level_values("measure"))
    out["order_above"] = set(both[both["previous"] > both["final"]].index)
    sg = medians.xs("smoothgrad", level="method").xs("cosine", level="measure")
    out["smoothgrad_cosine_smallest"] = float(sg[list(REFERENCES)].min().min())
    # deterministic methods: range of the pair medians, per reference
    group = [*keys, "reference"]
    med = units.groupby(group)["value"].median()
    det = med[~med.index.get_level_values("method").isin(SAMPLING)]
    out["deterministic"] = {
        ref: {
            m: (float(v.min()), float(v.max()))
            for m, v in det.xs(ref, level="reference").groupby(level="measure")
            if m in ("cosine", "relative_l2")
        }
        for ref in REFERENCES
    }
    # sampling methods: pairs whose median is within the median noise.
    # KernelSHAP is exact on Iris (noise zero), which counts as any other noise:
    # a pair is within it only where the reading is perfect
    out["within_noise"] = {
        method: {
            ref: results.noise_counts(
                units[(units["method"] == method) & (units["reference"] == ref)]
            )
            for ref in REFERENCES
        }
        for method in SAMPLING
    }
    iris = units[(units["dataset"] == "iris") & (units["method"] == "kernel_shap")]
    out["iris_kernel_shap_noise_max"] = float(
        readings[
            (readings["dataset"] == "iris") & (readings["method"] == "kernel_shap")
        ]["floor"].max()
    )
    out["iris_kernel_shap_within"] = {
        ref: results.noise_counts(iris[iris["reference"] == ref]) for ref in REFERENCES
    }
    # bootstrap band of a seed and spread of the seeds of a row, as factors,
    # in the angle and the relative L2 distance
    out["band_factor"], out["seed_factor"] = {}, {}
    for ref in REFERENCES:
        out["band_factor"][ref], out["seed_factor"][ref] = {}, {}
        for measure in ("cosine", "relative_l2"):
            s = units[(units["reference"] == ref) & (units["measure"] == measure)]
            ok = (s["lo"] > 0) & np.isfinite(s["hi"])
            out["band_factor"][ref][measure] = float(
                (s[ok]["hi"] / s[ok]["lo"]).median()
            )
            spread = s.groupby(keys)["value"].agg(_factor)
            out["seed_factor"][ref][measure] = float(spread.median())
    # dots outside their own band, over the bands drawn (the top-k panel has none)
    drawn = units[units["measure"] != "jaccard"]
    lo, hi, value = (drawn[c].to_numpy(float) for c in ("lo", "hi", "value"))
    below, above = value < lo, value > hi
    out["outside_band"] = {
        "dots": len(drawn),
        "with_band": int((np.isfinite(lo) & np.isfinite(hi)).sum()),
        "outside": int((below | above).sum()),
        "below": int(below.sum()),
        "above": int(above.sum()),
        "by_dataset": drawn[below | above]["dataset"].value_counts().to_dict(),
    }
    # SmoothGrad's angle has no band: its noise is about the spacing of single
    # precision, and a few distances are rounded below zero
    sg = at[
        (at["method"] == "smoothgrad")
        & (at["measure"] == "cosine")
        & (at["reference"] == "previous")
    ]
    out["smoothgrad_cosine_floor"] = float(sg["floor"].median())
    out["smoothgrad_angle_noise"] = float(
        np.median(results.own_unit("cosine", sg["floor"].to_numpy(float), 0))
    )
    cosine = at[at["measure"] == "cosine"]["distance"]
    out["negative_cosine"] = (int((cosine < 0).sum()), float(cosine.min()))
    return out


def figure_path(dataset: str) -> Path:
    """The PDF of a dataset, named with hyphens like the other figures."""
    return Path(str(FIGURE).format(dataset=dataset.replace("_", "-")))


# --- everything ---------------------------------------------------------------


def load_units() -> pd.DataFrame:
    """The readings of the nine methods in their own units, from the analysis
    tables and the saved runs."""
    runs = results.load("runs")
    return in_units(load(), runs, l2_noise(runs))


def write_all() -> list[Path]:
    matplotlib.use("agg")
    units = load_units()
    written = []
    for dataset in DATASETS:
        fig = figure(units, dataset)
        written.append(style.save(fig, figure_path(dataset)))
        plt.close(fig)
        written.append(write_table(units, dataset))
    return written


if __name__ == "__main__":
    for p in write_all():
        print(p)
