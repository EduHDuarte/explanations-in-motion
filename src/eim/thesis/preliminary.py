"""The pilot study's figure of the loss tolerance, redrawn from its saved records.

The records of the pilot study (``<data>/preliminary/pilot``) are read and never
written. Nothing is trained or explained again: the counts are recomputed from
the per-epoch records with the pilot's own rules.

``pilot-tolerance``
    The outcome of every pilot (run, method) pair against the tolerance of the
    loss rule: how often the explanation is stable before the loss converges.

Run with ``uv run python -m eim.thesis.preliminary``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.transforms import ScaledTranslation

from eim.thesis import paths, style

# The pilot's settings: Spearman of at least 0.95 between consecutive epochs,
# held for 3 epochs; the loss converged when its 5-epoch trailing mean changes
# by less than 2% between epochs, for 3 epochs.
PILOT_THETA = 0.95
PILOT_RUN_LENGTH = 3
PILOT_WINDOW = 5
PILOT_TOLERANCE = 0.02
PILOT_TOLERANCES = (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
JACCARD_ONE = 0.999  # the top-5 set unchanged


def first_run(mask: np.ndarray, points: np.ndarray, n: int = PILOT_RUN_LENGTH):
    """Return the first point that starts ``n`` true values in a row, else None."""
    for i in range(len(mask) - n + 1):
        if mask[i : i + n].all():
            return int(points[i])
    return None


def permanent(violations: np.ndarray, points: np.ndarray, valid: np.ndarray):
    """Return the point after the last violation among ``valid`` points.

    None when nothing is valid or the last point still violates; the first
    valid point when nothing violates.
    """
    if not valid.any():
        return None
    bad = violations & valid
    if not bad.any():
        return int(points[np.argmax(valid)])
    last = int(np.flatnonzero(bad).max())
    return None if last == len(points) - 1 else int(points[last + 1])


def relative_change(loss: np.ndarray, window: int = PILOT_WINDOW) -> np.ndarray:
    """Relative change between consecutive points of the trailing mean of ``loss``."""
    mean = pd.Series(loss).rolling(window, min_periods=1).mean().to_numpy()
    change = np.full(len(mean), np.nan)
    change[1:] = np.abs(mean[:-1] - mean[1:]) / np.abs(mean[:-1])
    return change


def _pilot_runs(root: Path) -> list[Path]:
    runs = sorted(
        p.parent.parent for p in root.glob("outputs/*/analysis/stability_metrics.csv")
    )
    if not runs:
        raise FileNotFoundError(f"no pilot runs under {root / 'outputs'}")
    return runs


def pilot_pairs(root: Path | None = None) -> pd.DataFrame:
    """One row per pilot (run, method) with every epoch the readings need."""
    root = root or paths.preliminary_pilot_dir()
    rows = []
    for run in _pilot_runs(root):
        metrics = pd.read_csv(run / "metrics.csv").sort_values("epoch")
        epochs = metrics["epoch"].to_numpy()
        change = relative_change(metrics["val_loss"].to_numpy())
        converged = {
            f"converged_{t}": first_run(change < t, epochs) for t in PILOT_TOLERANCES
        }
        converged["converged_permanent"] = permanent(
            ~(change < PILOT_TOLERANCE), epochs, np.isfinite(change)
        )
        stability = pd.read_csv(run / "analysis" / "stability_metrics.csv")
        for method, g in stability.groupby("method"):
            g = g.sort_values("epoch")
            points = g["epoch"].to_numpy()
            rho = g["spearman"].to_numpy()
            rows.append(
                {
                    "run": run.name,
                    "method": method,
                    "stable": first_run(rho >= PILOT_THETA, points),
                    "stable_jaccard": first_run(
                        g["jaccard"].to_numpy() >= JACCARD_ONE, points
                    ),
                    "stable_permanent": permanent(
                        rho < PILOT_THETA, points, np.isfinite(rho)
                    ),
                    **converged,
                }
            )
    return pd.DataFrame(rows)


TOLERANCE_OUTCOMES = {
    # column: legend label, bottom to top of each bar
    "stable_first": "explanation stable first\n(number above the bar)",
    "loss_first": "loss converged first or same epoch",
    "loss_never": "loss never converged",
    "stable_never": "explanation never stable",
}


def tolerance_breakdown(
    pairs: pd.DataFrame, tolerances: tuple[float, ...] = PILOT_TOLERANCES
) -> pd.DataFrame:
    """Split every pair into one outcome per tolerance of the loss rule.

    ``stable_first`` is the count of ``tolerance_sweep``. The other three say
    why a pair is not in it: the loss converged first or at the same epoch, the
    loss never converged while the explanation did, or the explanation never
    became stable (whatever the loss did). The four add up to the pairs.
    """
    stable = pairs["stable"].astype(float)
    rows = []
    for t in tolerances:
        converged = pairs[f"converged_{t}"].astype(float)
        dated = stable.notna() & converged.notna()
        rows.append(
            {
                "tolerance": t,
                "stable_first": int((dated & (stable < converged)).sum()),
                "loss_first": int((dated & (stable >= converged)).sum()),
                "loss_never": int((stable.notna() & converged.isna()).sum()),
                "stable_never": int(stable.isna().sum()),
            }
        )
    return pd.DataFrame(rows)


_OUTCOME_STYLE = {
    # column: (face, hatch); every segment has a black edge
    "stable_first": (style.BLACK, None),
    "loss_first": (style.GREY, None),
    "loss_never": ("white", "////"),
    "stable_never": ("white", None),
}


def figure_pilot_tolerance() -> Figure:
    """The outcome of every pilot pair, against the tolerance of its loss rule.

    One stacked bar of all the pairs per tolerance: explanation stable first
    (the pilot's count, written above the bar), loss converged first or at the
    same epoch, loss never converged, explanation never stable. The bars show
    why the count rises at the smallest tolerances: there the loss never
    converges in most pairs, which do not count as stable first. The pilot's
    own tolerance is labelled on the axis. Black and grey only: it is not an
    explanation method.
    """
    breakdown = tolerance_breakdown(pilot_pairs())
    total = int(breakdown[list(TOLERANCE_OUTCOMES)].sum(axis=1).iloc[0])
    tol = breakdown["tolerance"].to_numpy()
    x = np.arange(len(tol))
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.42))
    bottom = np.zeros(len(tol))
    for column, label in TOLERANCE_OUTCOMES.items():
        face, hatch = _OUTCOME_STYLE[column]
        height = breakdown[column].to_numpy()
        ax.bar(
            x,
            height,
            width=0.6,
            bottom=bottom,
            color=face,
            hatch=hatch,
            edgecolor=style.BLACK,
            linewidth=0.6,
            label=label,
        )
        bottom = bottom + height
    # the count above each bar, in black on white: inside the black segment it
    # would be white on black and small, hard to read in print
    lift = ax.transData + ScaledTranslation(0, 2 / 72, fig.dpi_scale_trans)
    for xi, k in zip(x, breakdown["stable_first"], strict=True):
        ax.text(
            xi,
            total,
            str(k),
            ha="center",
            va="bottom",
            color="black",
            # the size of the axis labels
            fontsize=style.FONT_SIZE,
            transform=lift,
            clip_on=False,
        )
    ax.set_xticks(
        x,
        [f"{t:g}\n(pilot)" if t == PILOT_TOLERANCE else f"{t:g}" for t in tol],
    )
    ax.set_ylim(0, total)
    ax.set_xlabel("tolerance of the loss rule")
    ax.set_ylabel(f"combinations (of {total})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    return fig


def build(
    path: Path | str = paths.FIGURES / "antecedentes" / "pilot-tolerance.pdf",
) -> Path:
    """Write the figure and return its path."""
    with style.context("thesis"):
        return style.save(figure_pilot_tolerance(), path, pixels=True)


if __name__ == "__main__":
    print(build())
