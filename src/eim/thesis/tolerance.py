"""How many pairs a reader would call stable at the minimum of the validation
loss, against the tolerance the reader sets, in each reading.

    uv run python -m eim.thesis.tolerance

A pair is stable at a tolerance when the median over its seeds of the reading
against the final explanation, with 5 permutation repeats (the main table of
``eim.thesis.results``), is no farther from perfect agreement than that
tolerance. The gray band runs from perfect agreement to the median over the
pairs of the noise of the explainer: a tolerance inside it is below what
explaining the same model again changes.

Writes ``figures/resultados/tolerance-curve.pdf``.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from eim.thesis import results, style

FIGURE = results.FIGURES / "tolerance-curve.pdf"
TOLERANCE_AXES = {
    "spearman": "tolerance in $1-\\rho$",
    "jaccard": "tolerance in the top-$k$ share swapped",
    "cosine": "tolerance in the angle (degrees)",
    "relative_l2": "tolerance in the relative L2 distance (%)",
}
X_MARGIN = 0.05  # fraction of the largest gap drawn past it


def gap(measure: str, value: float, k: int) -> float:
    """The distance of a reading from perfect agreement, zero for two equal
    explanations: 1 - rho; the share of the top-k set the other set lacks;
    the angle and the relative L2 distance as they are."""
    if measure == "spearman":
        return 1.0 - float(value)
    if measure == "jaccard":
        return (float(k) - float(value)) / float(k)
    return float(value)


def gaps(med: pd.DataFrame, measure: str, column: str = "value") -> np.ndarray:
    """The gap of ``column`` (the reading or the noise) of every pair."""
    part = med[med.index.get_level_values("measure") == measure]
    part = part.dropna(subset=[column])
    return np.array(
        [gap(measure, v, k) for v, k in zip(part[column], part["k"], strict=True)]
    )


def stable_counts(med: pd.DataFrame, measure: str, tolerances) -> np.ndarray:
    """At each tolerance, the pairs whose median reading is within it."""
    g = gaps(med, measure)
    return np.array(
        [int(np.sum(g <= t + results.READING_TOLERANCE)) for t in tolerances]
    )


def median_band(med: pd.DataFrame, measure: str) -> float:
    """The median over the pairs of the gap of the noise of the explainer."""
    return float(np.median(gaps(med, measure, "noise")))


def steps(med: pd.DataFrame, measure: str) -> tuple[np.ndarray, np.ndarray]:
    """The corners of the step curve: zero tolerance, then every gap of a pair,
    then a margin past the largest."""
    g = np.unique(np.concatenate([[0.0], np.maximum(gaps(med, measure), 0.0)]))
    x = np.concatenate([g, [g.max() * (1.0 + X_MARGIN)]])
    return x, stable_counts(med, measure, x)


def main_medians() -> pd.DataFrame:
    """The medians of the main table: at the minimum against the final
    explanation, with the noise of the relative L2 distance."""
    runs = results.load("runs")
    rows = results.unit_rows(
        results.load("readings"), runs, l2_noise=results.l2_noise_rows(runs)
    )
    return results.unit_medians(rows)


def figure(med: pd.DataFrame) -> Figure:
    """One panel per reading: the pairs stable at each tolerance, as a step
    curve, over the band of the median noise."""
    style.apply()
    total = len(results.pairs())
    fig, axes = plt.subplots(
        2, 2, figsize=style.figsize("full", 0.75), layout="constrained"
    )
    for i, (ax, measure) in enumerate(zip(axes.flat, results.READINGS, strict=True)):
        band = median_band(med, measure)
        ax.axvspan(
            0.0,
            band,
            color=style.LIGHT_GREY,
            alpha=0.5,
            linewidth=0,
            zorder=1,
            label="median noise floor" if i == 0 else None,
        )
        x, y = steps(med, measure)
        ax.step(x, y, where="post", color=style.BLACK, zorder=2)
        ax.set_xlim(0.0, x[-1])
        ax.set_ylim(0, total + 0.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
        ax.set_xlabel(TOLERANCE_AXES[measure])
        if i % 2 == 0:
            ax.set_ylabel(f"pairs stable (of {total})")
        style.panel_label(ax, i, results.READING_TITLES[measure])
    fig.legend(loc="outside upper center", ncols=1, frameon=False)
    return fig


def write_all() -> list[Path]:
    matplotlib.use("agg")
    fig = figure(main_medians())
    path = style.save(fig, FIGURE)
    plt.close(fig)
    return [path]


if __name__ == "__main__":
    for p in write_all():
        print(p)
    med = main_medians()
    for measure in results.READINGS:
        x, y = steps(med, measure)
        print(measure, "band", round(median_band(med, measure), 3))
        print("  ", [(round(a, 3), int(b)) for a, b in zip(x, y, strict=True)])
