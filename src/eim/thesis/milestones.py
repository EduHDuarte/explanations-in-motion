"""The loss milestones on one curve: the Background chapter's Stopping Rules figure.

Reads one run of the study (the MLP on Iris, first seed) and draws its
validation loss, with the training loss in grey, up to the budget. Three
milestones are marked, as the chapter defines them, and for each rule the
model it returns, the least validation loss up to where it fires:

- the minimum of the validation loss;
- patience of 10, scikit-learn's rule (``n_iter_no_change=10``, ``tol=1e-4``)
  applied to the validation loss: a point counts as no improvement when the
  loss is not below the least so far by more than ``tol``, and the milestone is
  the first point at which the count exceeds 10;
- GL_2, the first point where ``100 (E_va(t) / E_opt(t) - 1) > 2``, with
  ``E_opt(t)`` the least validation loss up to ``t``.

Both rules start at the first trained point (point 1; point 0 is the untrained
model), as scikit-learn's loss curve starts after the first epoch. The figure
shows only the loss and explains nothing: it is an illustration, not a result,
on a seed chosen for its plain curve, which falls, has a minimum and rises
again, with one rule firing before the minimum and the other after it.

Run with ``uv run python -m eim.thesis.milestones``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from eim.thesis import paths, style

# (dataset, model, seed) of the run drawn
EXAMPLE = ("iris", "mlp", 0)
FIGURE = paths.FIGURES / "metodo" / "milestones.pdf"
PATIENCE = 10
TOL = 1e-4
GL_ALPHA = 2.0
ASPECT = 0.5


def patience_point(points, losses, n: int = PATIENCE, tol: float = TOL):
    """First point at which scikit-learn's no-improvement count exceeds ``n``.

    A loss not below the least so far minus ``tol`` adds 1 to the count, any
    other resets it, and the least so far follows every lower loss. ``None``
    if the count never exceeds ``n``.
    """
    best, count = np.inf, 0
    for p, loss in zip(points, losses, strict=True):
        count = count + 1 if loss > best - tol else 0
        best = min(best, loss)
        if count > n:
            return int(p)
    return None


def gl_point(points, losses, alpha: float = GL_ALPHA):
    """First point at which ``100 (loss / least so far - 1)`` exceeds ``alpha``."""
    best = np.inf
    for p, loss in zip(points, losses, strict=True):
        best = min(best, loss)
        if 100.0 * (loss / best - 1.0) > alpha:
            return int(p)
    return None


def restored_point(points, losses, fired):
    """The point a rule returns when it fires at ``fired``: the least loss up to
    it, as scikit-learn's validation-based stopping restores its best weights
    and Prechelt (1998, §3) returns those of the lowest validation error so
    far. ``None`` if the rule does not fire."""
    if fired is None:
        return None
    pts, ls = np.asarray(points), np.asarray(losses, dtype=float)
    upto = pts <= fired
    return int(pts[upto][np.argmin(ls[upto])])


def milestone_points(points, losses) -> dict[str, int | None]:
    """The three milestones as points of training; ``None`` where a rule never fires.

    The minimum is over every recorded point; the rules see only the trained
    points (point 1 onwards).
    """
    pts, ls = np.asarray(points), np.asarray(losses, dtype=float)
    trained = pts >= 1
    return {
        "validation_minimum": int(pts[int(np.argmin(ls))]),
        "patience": patience_point(pts[trained], ls[trained]),
        "gl2": gl_point(pts[trained], ls[trained]),
    }


def figure(points, train, val, budget: int):
    """Both losses up to ``budget`` on an epoch axis, with the minimum and the
    point where each rule fires as lines, and the model each rule returns as
    a marker on the validation curve."""
    points, train, val = (np.asarray(a) for a in (points, train, val))
    shown = points <= budget
    ms = milestone_points(points, val)
    trained = points >= 1
    fig, ax = plt.subplots(figsize=style.figsize("full", ASPECT), layout="constrained")
    tr, va = style.loss("train"), style.loss("holdout")
    ax.plot(points[shown], train[shown], **tr.plot_kwargs())
    ax.plot(points[shown], val[shown], **va.plot_kwargs())
    width = 2 / 3 * matplotlib.rcParams["lines.linewidth"]
    handles = [
        plt.Line2D([], [], **tr.plot_kwargs()),
        plt.Line2D([], [], **va.plot_kwargs()),
    ]
    loss_at = dict(zip(points.tolist(), val.tolist(), strict=True))
    for kind, text in (
        ("validation_minimum", "minimum"),
        ("patience", "patience of 10"),
        ("gl2", "GL$_2$"),
    ):
        at = ms[kind]
        if at is None:
            continue
        style.vline(ax, at, kind)
        ref = style.reference(kind)
        label = f"{text} (epoch {at})"
        marker = MARKERS.get(kind)
        if marker is not None:
            back = restored_point(points[trained], val[trained], at)
            ax.plot([back], [loss_at[back]], linestyle="none", zorder=3, **marker)
            label = (
                f"{text}: fires at {at} and returns that model"
                if back == at
                else f"{text}: fires at {at}, returns {back}"
            )
        handles.append(
            plt.Line2D(
                [],
                [],
                color=ref.color,
                linestyle=ref.linestyle,
                linewidth=width,
                label=label,
                **(marker or {}),
            )
        )
    style.epoch_axis(ax)
    ax.set_xlim(0, budget)
    # the first point, the untrained model, leaves through the top
    low = min(train[shown].min(), val[shown].min())
    high = val[shown & trained].max()
    pad = 0.06 * (high - low)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    fig.legend(handles=handles, loc="outside upper center", ncols=2)
    return fig


# the model each rule returns, as in the trajectory figure of the results
MARKERS = {
    "patience": {
        "marker": "^",
        "markerfacecolor": "white",
        "markeredgecolor": style.BLACK,
        "markersize": 6,
    },
    "gl2": {
        "marker": "s",
        "markerfacecolor": style.LIGHT_GREY,
        "markeredgecolor": style.BLACK,
        "markersize": 5,
    },
}


def _example(root: Path | None):
    """The history (points, train, validation) and budget of the example run."""
    dataset, model, seed = EXAMPLE
    d = paths.full_runs_dir() if root is None else Path(root)
    d = d / f"{dataset}-{model}" / f"seed-{seed}"
    h = json.loads((d / "history.json").read_text())
    history = tuple(np.asarray(h[k]) for k in ("points", "train", "holdout"))
    return history, json.loads((d / "meta.json").read_text())["budget"]


def build(
    root: Path | None = None,
    figures: Path | str | None = None,
    history=None,
    budget: int | None = None,
) -> Path:
    """Write the figure and return its path.

    ``history`` (points, train, validation) and ``budget`` replace the run's.
    """
    if history is None:
        history, budget = _example(root)
    fig_path = FIGURE if figures is None else Path(figures) / FIGURE.name
    with style.context("thesis"):
        style.save(figure(*history, budget=budget), fig_path, pixels=True)
    return fig_path


if __name__ == "__main__":
    print(build())
