"""The study design as a pipeline, from the data to the reading.

Writes the Method chapter's figure ``figures/metodo/pipeline.pdf``. Each
box is a stage of the Study Design section. Sparse parity has its own boxes for
the data, the model and the training, beside the tabular datasets, and joins
them at the explanations, the comparison with references and the reading at the
loss milestones, which are the same for both. Boxes and arrows are black and
grey, never a method colour, because the colours belong to the methods.

Run with ``uv run python -m eim.thesis.pipeline``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from eim.thesis import paths, style

FIGURE = paths.FIGURES / "metodo" / "pipeline.pdf"


@dataclass(frozen=True)
class Stage:
    """One box: a bold title and a few short lines."""

    title: str
    lines: tuple[str, ...]


# Each row holds one stage, or two side by side (tabular left, sparse parity right)
ROWS: tuple[tuple[Stage, ...], ...] = (
    (
        Stage(
            "tabular datasets and models",
            (
                "7 datasets $\\times$ {MLP, XGBoost}",
                "library defaults, without tuning",
            ),
        ),
        Stage(
            "sparse parity",
            (
                "43 bits, 3 of them signal",
                "its own MLP (43, 200, 200, 2 units)",
            ),
        ),
    ),
    (
        Stage(
            "training",
            (
                "budget chosen on the first seed from the loss curves",
                "recorded: every point up to 5% of the budget,",
                "about 100 evenly spaced, the validation minimum",
            ),
        ),
        Stage(
            "training",
            (
                "6,000 epochs, from the grokking setting",
                "recorded: every 50 epochs",
                "and the validation minimum",
            ),
        ),
    ),
    (
        Stage(
            "explanations",
            (
                "at every recorded point, the same explained rows",
                "10 methods, each on the models it applies to"
                " (9 on the MLP, 5 on XGBoost)",
                "global vectors only; permutation importance in the main text",
            ),
        ),
    ),
    (
        Stage(
            "comparison with a reference",
            (
                "references: final explanation (main), previous recorded point",
                "measures: Spearman, cosine, relative L2, top-k Jaccard",
            ),
        ),
    ),
    (
        Stage(
            "reading",
            (
                "at the loss milestones: validation minimum, patience of 10, GL$_2$",
                "in the unit of each measure, beside the noise floor",
                "of a sampling method run again with other draws",
                "no convergence or stabilization rule is chosen",
            ),
        ),
    ),
)

TITLE_HEIGHT = 0.32  # inches: the title and the space around the lines
LINE_HEIGHT = 0.15
GAP = 0.2
MARGIN = 0.05  # above the first box and below the last
PAD = 0.1
EDGE = 0.02  # between the boxes and the sides of the figure
COLUMN_GAP = 0.2


def box_height(stage: Stage) -> float:
    return TITLE_HEIGHT + LINE_HEIGHT * len(stage.lines)


def _box(ax, x0: float, y1: float, w: float, h: float, stage: Stage) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x0, y1 - h),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="#F2F2F2",
            edgecolor=style.DARK_GREY,
            linewidth=1.0,
        )
    )
    ax.text(
        x0 + PAD,
        y1 - 0.08,
        stage.title,
        ha="left",
        va="top",
        fontsize=style.FONT_SIZE,
        fontweight="bold",
        color=style.BLACK,
    )
    for j, line in enumerate(stage.lines):
        ax.text(
            x0 + PAD,
            y1 - 0.27 - LINE_HEIGHT * j,
            line,
            ha="left",
            va="top",
            fontsize=style.SMALL_FONT_SIZE,
            color=style.BLACK,
        )


def _arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=10,
            color=style.DARK_GREY,
            linewidth=1.0,
            shrinkA=1,
            shrinkB=1,
        )
    )


def figure():
    """The rows of boxes joined by arrows, drawn in inches so the layout is literal."""
    heights = [max(box_height(s) for s in row) for row in ROWS]
    width = style.FULL_WIDTH
    height = sum(heights) + (len(ROWS) - 1) * GAP + 2 * MARGIN
    fig = plt.figure(figsize=(width, height), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    y1 = height - MARGIN
    previous: list[float] = []  # centres of the boxes in the row above
    for row, h in zip(ROWS, heights, strict=True):
        n = len(row)
        w = (width - 2 * EDGE - (n - 1) * COLUMN_GAP) / n
        lefts = [EDGE + k * (w + COLUMN_GAP) for k in range(n)]
        centres = [x + w / 2 for x in lefts]
        for x0, stage in zip(lefts, row, strict=True):
            _box(ax, x0, y1, w, h, stage)
        # one arrow per column; two columns meeting one box both point at it
        assert len(previous) in (0, n) or n == 1, "a row keeps or joins the columns"
        for k, xa in enumerate(previous):
            xb = centres[k] if len(previous) == n else xa
            _arrow(ax, xa, y1 + GAP, xb, y1)
        previous = centres
        y1 -= h + GAP
    return fig


def build(output_dir: Path | str | None = None) -> Path:
    """Write the figure; return its path."""
    path = FIGURE if output_dir is None else Path(output_dir) / FIGURE.name
    with style.context("thesis"):
        style.save(figure(), path, pixels=True)
    return path


if __name__ == "__main__":
    print(build())
