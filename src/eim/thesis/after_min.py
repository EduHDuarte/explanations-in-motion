"""The distance of permutation importance from the explanation at the minimum
of the validation loss to each later recorded point, against the training
after the minimum in units of the epoch or round of the minimum.

    uv run python -m eim.thesis.after_min

The reading does not depend on the training budget: the explanation at the
minimum is compared with the later explanations, not with the last one, and
the axis is x = t / t_min, so x = 2 is as much training after the minimum as
reaching it took. A seed contributes the points it recorded after its
minimum, at x = point / point of the minimum; a seed whose minimum is its last
recorded point has no curve. The curve of a seed starts at x = 1 with distance
zero, is linear in x between recorded points and ends at its last point, with
no extrapolation. The median and the range over the seeds are taken on a grid
of x, only where at least ``MIN_SEEDS`` seeds still have data. Only the angle is
interpolated; Spearman's rho enters for the text.

The noise of the distance is the quadratic mean of the floors of its two points
(the floor of a point is 1 - cos between its explanation and its replicate),
read in degrees; at x = 1 the noise is that of the first later point.

Writes ``tables/results-after-min.tex`` and
``figures/resultados/after-min-angle.pdf``.
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from eim.thesis import measures as ms
from eim.thesis import paths, results, style

FIGURE = results.FIGURES / "after-min-angle.pdf"
TABLE = paths.TABLES / "results-after-min.tex"
GRID = np.round(np.arange(1.0, 3.0001, 0.05), 2)
MIN_SEEDS = 5
TABLE_X = (1.25, 1.5, 2.0)
MEASURES = ("cosine", "spearman")
# the value of each reading at the minimum itself
START = {"cosine": 0.0, "spearman": 1.0}
DISTANCES = {
    "cosine": lambda a, b: 1.0 - ms.cosine(a, b),
    "spearman": lambda a, b: 1.0 - ms.spearman(a, b),
}


def distance_noise(measure: str, floor_a: float, floor_b: float, k: int) -> float:
    """The noise of a distance in the measure's own unit: the quadratic mean of
    the floors (distances between an explanation and its replicate) of its two
    points."""
    mean = np.sqrt((floor_a**2 + floor_b**2) / 2.0)
    return results.own_unit(measure, mean, k)


def interpolate(x, y, first, grid) -> np.ndarray:
    """``y`` at the points ``x`` of one seed, with ``first`` at x = 1, on
    ``grid``: linear between recorded points and missing past the last."""
    xs = np.concatenate([[1.0], np.asarray(x, dtype=float)])
    ys = np.concatenate([[first], np.asarray(y, dtype=float)])
    out = np.interp(grid, xs, ys)
    out[np.asarray(grid) > xs[-1]] = np.nan
    return out


def seed_curve(vectors, replicate, points, i0: int, k: int) -> dict | None:
    """The distances of one run from its explanation at the recorded index
    ``i0`` (the minimum) to every later point, with their noise, against
    x = point / point of the minimum; ``None`` when no point follows."""
    points = np.asarray(points, dtype=float)
    if i0 >= len(points) - 1:
        return None
    later = range(i0 + 1, len(points))
    out = {"x": np.array([points[t] / points[i0] for t in later])}
    for m, f in DISTANCES.items():
        base = f(vectors[i0], replicate[i0])
        out[m] = np.array(
            [results.own_unit(m, f(vectors[t], vectors[i0]), k) for t in later]
        )
        out[f"{m}_noise"] = np.array(
            [distance_noise(m, base, f(vectors[t], replicate[t]), k) for t in later]
        )
    return out


def summarize(curves: list[dict], grid=GRID, min_seeds: int = MIN_SEEDS) -> dict:
    """Per measure and its noise, on ``grid``: median, smallest, largest and
    number of seeds with data; median and range are missing where fewer than
    ``min_seeds`` seeds have data."""
    out = {}
    for m in (*MEASURES, *(f"{m}_noise" for m in MEASURES)):
        base = m.removesuffix("_noise")
        rows = []
        for c in curves:
            # the noise at the minimum is that of the first later point
            first = c[m][0] if m.endswith("_noise") else START[base]
            rows.append(interpolate(c["x"], c[m], first, grid))
        arr = np.array(rows).reshape(len(curves), len(grid))
        n = np.sum(~np.isnan(arr), axis=0)
        ok = n >= min_seeds
        with np.errstate(all="ignore"):
            med = np.where(ok, np.nanmedian(arr, axis=0), np.nan)
            lo = np.where(ok, np.nanmin(arr, axis=0), np.nan)
            hi = np.where(ok, np.nanmax(arr, axis=0), np.nan)
        out[m] = (med, lo, hi, n)
    return out


def at_x(summary: dict, x: float, grid=GRID) -> dict:
    """The summary at the grid point nearest ``x``: per measure, the median,
    the median noise, the lowest and highest seed and the number of seeds."""
    j = int(np.argmin(np.abs(np.asarray(grid) - x)))
    return {
        m: (
            summary[m][0][j],
            summary[f"{m}_noise"][0][j],
            summary[m][1][j],
            int(summary[m][3][j]),
            summary[m][2][j],
        )
        for m in MEASURES
    }


def all_summaries(runs: pd.DataFrame, root: Path | None = None) -> dict:
    """The summary of every pair of the seven tabular datasets."""
    runs = runs[runs["dataset"].isin(results.DATASETS)]
    out = {}
    for p in results.pairs():
        curves = []
        for _, run in runs[
            (runs["dataset"] == p[0]) & (runs["model"] == p[1])
        ].iterrows():
            d = results.run_dir(p[0], p[1], int(run["seed"]), root)
            e = np.load(d / "explanations.npz")
            rep = np.load(d / "permutation_replicate.npz")[results.METHOD]
            points = e["points"].astype(float)
            i0 = results.read_point(points, run, "holdout_min")
            if i0 is None:
                continue
            c = seed_curve(e[results.METHOD], rep, points, i0, int(run["jaccard_k"]))
            if c is not None:
                curves.append(c)
        out[p] = summarize(curves)
    return out


def table_cell(angle: float, noise: float, n: int) -> str:
    """The median angle with its noise in parentheses, a dash under
    ``MIN_SEEDS`` seeds."""
    if n < MIN_SEEDS or not np.isfinite(angle):
        return "--"
    return f"{results.number(angle)} ({results.number(noise)})"


def write_table(summaries: dict, path=TABLE) -> Path:
    """Per pair, the median angle from the minimum with the median noise in
    parentheses at ``TABLE_X``, and the seeds with data at each."""
    xs = " & ".join(f"{x:g}" for x in TABLE_X)
    spec, rules = results._groups((2, len(TABLE_X), len(TABLE_X)))
    lines = [
        f"\\begin{{tabular}}{{{spec}}}",
        "\\hline",
        " & & \\multicolumn{3}{c}{angle (noise), degrees}"
        " & \\multicolumn{3}{c}{seeds} \\\\" + rules,
        f"dataset & model & {xs} & {xs} \\\\",
        "\\hline",
    ]
    previous = None
    for p in results.pairs():
        ds, mo = results._pair_cells(p, previous)
        previous = p[0]
        at = [at_x(summaries[p], x)["cosine"] for x in TABLE_X]
        cells = [table_cell(a[0], a[1], a[3]) for a in at]
        cells += [str(a[3]) for a in at]
        lines.append(" & ".join([ds, mo, *cells]) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def figure(summaries: dict) -> Figure:
    """One panel per pair: the median angle from the minimum against x, with
    the range over the seeds and the noise of the explainer as a grey band from
    zero to its median."""
    style.apply()
    fig, axes = plt.subplots(
        7, 2, figsize=style.figsize("full", 1.25), sharex=True, layout="constrained"
    )
    color = style.method(results.METHOD).color
    for i, (ax, p) in enumerate(zip(axes.flat, results.pairs(), strict=True)):
        med, lo, hi, _ = summaries[p]["cosine"]
        noise = summaries[p]["cosine_noise"][0]
        ax.fill_between(
            GRID,
            0.0,
            noise,
            color=style.LIGHT_GREY,
            alpha=0.5,
            linewidth=0,
            zorder=0,
            label="noise floor" if i == 0 else None,
        )
        style.spread(ax, GRID, lo, hi, color)
        ax.plot(
            GRID, med, color=color, linewidth=1.0, label="median" if i == 0 else None
        )
        ax.set_ylim(bottom=0)
        ax.set_xlim(1.0, GRID[-1])
        ax.set_title(results.pair_label(*p), loc="left", fontsize=style.SMALL_FONT_SIZE)
        if i % 2 == 0:
            ax.set_ylabel("angle (degrees)")
    for ax in axes[-1]:
        ax.set_xlabel("$t / t_{\\mathrm{min}}$ (1 = the minimum)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    spread = matplotlib.patches.Patch(
        color=color, alpha=style.SPREAD_ALPHA, linewidth=0
    )
    fig.legend(
        [*handles, spread],
        [*labels, "range over seeds"],
        loc="outside upper center",
        ncols=3,
        handletextpad=0.2,
    )
    return fig


def write_all() -> list[Path]:
    matplotlib.use("agg")
    summaries = all_summaries(results.load("runs"))
    fig = figure(summaries)
    paths_ = [style.save(fig, FIGURE), write_table(summaries)]
    plt.close(fig)
    return paths_


if __name__ == "__main__":
    for p in write_all():
        print(p)
    for pair, s in all_summaries(results.load("runs")).items():
        for x in TABLE_X:
            a = at_x(s, x)
            print(pair, x, {m: [round(float(v), 3) for v in a[m]] for m in a})
