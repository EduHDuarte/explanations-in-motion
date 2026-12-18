"""One Iris run turned into dates by thresholds, for the measures chapter.

The run is the MLP on Iris with the first seed, from the ten-seed runs. Its
permutation importance at every recorded point is compared
with the final explanation by the four measures, read in their own units as
in the results (rho, the top-2 in common, the angle and the relative L2
distance in percent), and each series is turned into a date by a threshold:
the series "settles" at the first recorded point such that it and every later
point meet the threshold, and never if the last point fails. The thresholds
were chosen for this illustration only; they are not a
rule of the study, which applies no threshold to the explanation.

Writes ``figures/medidas/iris-dates.pdf`` and the table of the dates,
``tables/iris-dates.tex`` (a bare ``tabular``; the chapter adds the caption),
under the output directory.

Run with ``uv run python -m eim.thesis.iris_dates``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from eim.thesis import measures as ms
from eim.thesis import paths, style

RUN = "iris-mlp/seed-0"
METHOD = "permutation"
K = 2  # the k of Iris
FIGURE = paths.FIGURES / "medidas" / "iris-dates.pdf"
TABLE = paths.TABLES / "iris-dates.tex"
# Size of the threshold notes: the body footnote size, not the small legend one
NOTE_SIZE = 9
# A similarity this close to 1 is 1: rounding between equal rankings or vectors
ROUNDING = 1e-12


@dataclass(frozen=True)
class Threshold:
    """A threshold on one measure; ``side`` says where the series must stay."""

    measure: str
    value: float
    side: str  # "above" or "below"


# On the measures themselves; the text and the table write each in the unit of
# its reading (a cosine of 0.99 is an angle of 8.1 degrees)
THRESHOLDS: tuple[Threshold, ...] = (
    Threshold("spearman", 1.0, "above"),
    Threshold("jaccard", 1.0, "above"),
    Threshold("cosine", 0.99, "above"),
    Threshold("cosine", 0.999, "above"),
    Threshold("relative_l2", 0.3, "below"),
    Threshold("relative_l2", 0.1, "below"),
)

MEASURES = ("spearman", "jaccard", "cosine", "relative_l2")
LABELS = {
    "spearman": "$\\rho$",
    "jaccard": "top-2 in common",
    "cosine": "angle",
    "relative_l2": "relative L2",
}
AXIS_LABELS = LABELS | {
    "cosine": "angle (degrees)",
    "relative_l2": "relative L2 (%)",
}


@dataclass(frozen=True)
class Reading:
    """The recorded points of a run and each measure against the final point."""

    points: np.ndarray
    series: dict[str, np.ndarray]
    budget: int
    min_point: int
    norm_ratio: np.ndarray  # ||a|| / ||final|| at each point


def settle_point(points, values, threshold: float, side: str) -> int | None:
    """The first point from which every value meets the threshold; None if
    the last value fails. An undefined value fails."""
    values = np.asarray(values, dtype=float)
    if side == "above":
        ok = values >= threshold - ROUNDING
    elif side == "below":
        ok = values <= threshold + ROUNDING
    else:
        raise ValueError(f"unknown side {side!r}")
    if not ok[-1]:
        return None
    failing = np.flatnonzero(~ok)
    return int(points[0 if failing.size == 0 else failing[-1] + 1])


def read_run(run_dir: Path) -> Reading:
    """The permutation importance of a run, every point against the last."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    e = np.load(run_dir / "explanations.npz")
    points, vectors = e["points"], e[METHOD]
    final = vectors[-1]
    fns = {
        "spearman": ms.spearman,
        "cosine": ms.cosine,
        "relative_l2": ms.relative_l2,
        "jaccard": lambda a, r: ms.jaccard(a, r, K),
    }
    series = {m: np.array([fns[m](v, final) for v in vectors]) for m in MEASURES}
    norm_ratio = np.linalg.norm(vectors, axis=1) / np.linalg.norm(final)
    return Reading(
        points, series, int(meta["budget"]), int(meta["min_point"]), norm_ratio
    )


def unit(measure: str, value):
    """A value of a measure in the unit of its reading: rho itself, the top-2
    in common, the angle in degrees and the relative L2 distance in percent."""
    value = np.asarray(value, dtype=float)
    if measure == "jaccard":
        return 2 * K * value / (1 + value)
    if measure == "cosine":
        return np.degrees(np.arccos(np.clip(value, -1.0, 1.0)))
    if measure == "relative_l2":
        return 100 * value
    return value


def units(reading: Reading) -> dict[str, np.ndarray]:
    """Every series in the unit of its reading. The angle is the arccosine of
    the cosine; near 0 it is coarser than the chord of the results, which
    matters only below the scale of the figure."""
    return {m: unit(m, reading.series[m]) for m in MEASURES}


def date_rows(reading: Reading) -> list[dict]:
    """One row per threshold, with the point the series settles at."""
    return [
        {
            "measure": t.measure,
            "threshold": t.value,
            "side": t.side,
            "point": settle_point(
                reading.points, reading.series[t.measure], t.value, t.side
            ),
        }
        for t in THRESHOLDS
    ]


def _threshold_text(measure: str, threshold: float) -> str:
    """A threshold in the unit of its reading, such as 8.1 degrees."""
    if measure == "spearman":
        return f"{threshold:g}"
    if measure == "jaccard":
        return f"{float(unit(measure, threshold)):.0f} of {K}"
    if measure == "cosine":
        return f"{float(unit(measure, threshold)):.1f}°"
    return f"{float(unit(measure, threshold)):.0f}%"


def _condition(row: dict) -> str:
    m, value = row["measure"], row["threshold"]
    if m == "jaccard":
        return _threshold_text(m, value)
    if m == "spearman":
        return f"$= {value:g}$"
    text = _threshold_text(m, value).replace("°", "^\\circ").replace("%", "\\%")
    return f"$\\le {text}$"


def write_table(reading: Reading, path: Path | str = TABLE) -> Path:
    lines = [
        "\\begin{tabular}{llr}",
        "\\hline",
        "reading & threshold & stabilizes at epoch \\\\",
        "\\hline",
    ]
    for r in date_rows(reading):
        point = "never" if r["point"] is None else f"{r['point']:,}"
        lines.append(f"{LABELS[r['measure']]} & {_condition(r)} & {point} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _date_note(ax, row: dict, color: str, budget: int) -> None:
    """The threshold and its date up along the dotted line: left of it, as
    style.vline writes, or right of it near the left edge, where it would be
    cut."""
    early = row["point"] < 0.15 * budget
    ax.annotate(
        f"{_threshold_text(row['measure'], row['threshold'])}: {row['point']:,}",
        xy=(row["point"], 0.03),
        xycoords=("data", "axes fraction"),
        xytext=(2 if early else -2, 0),
        textcoords="offset points",
        rotation=90,
        ha="left" if early else "right",
        va="bottom",
        color=color,
        fontsize=NOTE_SIZE,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
    )


def figure(reading: Reading) -> Figure:
    """Each reading against the final explanation, one panel each, with its
    thresholds (grey) and the epoch each threshold gives (dotted). The epoch
    axis is linear, so the dates spread over the budget as they do in time;
    the angle is on a log scale, where 8.1 and 2.6 degrees part (the last
    point, the final explanation itself, is 0 and left out)."""
    perm = style.method(METHOD)
    fig, grid = plt.subplots(2, 2, figsize=style.figsize("full", 0.62), sharex=True)
    rows = date_rows(reading)
    series = units(reading)
    for i, (ax, m) in enumerate(zip(grid.ravel(), MEASURES, strict=True)):
        y = series[m]
        x = reading.points
        if m == "cosine":
            x, y = x[:-1], y[:-1]
            ax.set_yscale("log")
        if m == "spearman":
            ax.set_ylim(0.55, 1.04)
        if m == "jaccard":
            ax.set_yticks(range(K + 1))
            ax.set_ylim(-0.15, K + 0.15)
        kwargs = perm.plot_kwargs() | {"label": None}
        ax.plot(x, y, **kwargs)
        style.vline(
            ax,
            reading.min_point,
            "validation_minimum",
            text="validation minimum" if i == 0 else None,
        )
        for r in (r for r in rows if r["measure"] == m):
            ax.axhline(
                float(unit(m, r["threshold"])), color=style.GREY, lw=0.6, ls="--"
            )
            if r["point"] is not None:
                style.vline(ax, r["point"], "settles", color=perm.color)
                _date_note(ax, r, perm.color, reading.budget)
        ax.set_xlim(0, reading.budget)
        ax.set_ylabel(AXIS_LABELS[m])
        style.panel_label(ax, i)
    for ax in grid[1]:
        ax.set_xlabel("epoch")
    return fig


def write_figure(reading: Reading, path: Path | str = FIGURE) -> Path:
    with style.context("thesis"):
        return style.save(figure(reading), path, pixels=True)


if __name__ == "__main__":
    reading = read_run(paths.full_runs_dir() / RUN)
    print(write_table(reading))
    print(write_figure(reading))
