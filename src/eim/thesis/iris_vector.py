"""An Iris flower beside one global vector: the Introduction's running example.

Two panels. (a) A photograph of an iris with its petals and sepals labelled,
the four measurements of a row of Iris. (b) The permutation importance of the
MLP on Iris, first seed, at the minimum of its validation loss: one bar per
feature, in the order of the dataset, which is the vector the Introduction
quotes.

The photograph is "Iris petal sepal.png" by Esmu Igors, derived from a
photograph by Reinhold Möller, Wikimedia Commons, CC BY-SA 4.0, reduced to
900 px; it is read from ``assets/petal-sepal.jpg`` and drawn unchanged. It is
not a flower of the dataset (its species on Commons has changed from Iris
sibirica to Iris versicolor), so it shows only the parts of the flower.

Run with ``uv run python -m eim.thesis.iris_vector``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from eim.thesis import paths, style

RUN = "iris-mlp/seed-0"
METHOD = "permutation"
PHOTO = Path(__file__).resolve().parent / "assets" / "petal-sepal.jpg"
FIGURE = paths.FIGURES / "introducao" / "iris-vector.pdf"
FEATURES = ("sepal length", "sepal width", "petal length", "petal width")
ASPECT = 0.38


def vector_at_minimum(run_dir: Path | str) -> tuple[int, np.ndarray]:
    """The recorded point of the least validation loss and the global vector
    of permutation importance there."""
    run_dir = Path(run_dir)
    point = int(json.loads((run_dir / "meta.json").read_text())["min_point"])
    e = np.load(run_dir / "explanations.npz")
    index = list(e["points"]).index(point)
    return point, np.asarray(e[METHOD][index], dtype=float)


def _bars(
    ax,
    vector: np.ndarray,
    value_size: float | None = None,
    order: np.ndarray | None = None,
) -> None:
    """One horizontal bar per feature, labelled with its value (in the font
    size of the style, or ``value_size``); ``order`` lists the features top to
    bottom, the order of the dataset by default."""
    colour = style.method(METHOD).color
    order = np.arange(len(FEATURES)) if order is None else np.asarray(order)
    vector = np.asarray(vector)[order]
    names = [FEATURES[i] for i in order]
    y = np.arange(len(FEATURES))
    ax.barh(y, vector, color=colour, height=0.6)
    for yi, v in zip(y, vector, strict=True):
        ax.annotate(
            f"{v:.3f}",
            xy=(v, yi),
            xytext=(3, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=value_size,
        )
    ax.set_yticks(y, names)
    ax.invert_yaxis()  # the first feature on top, as in the text
    ax.set_xlim(0, 1.2 * max(vector.max(), 0))
    ax.set_xlabel("permutation importance")
    ax.spines[["top", "right"]].set_visible(False)


def figure(vector: np.ndarray, photo: Path | str = PHOTO):
    """The photograph and one bar per feature."""
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=style.figsize("full", ASPECT),
        width_ratios=(1, 1.6),
        layout="constrained",
    )
    left.imshow(mpimg.imread(photo))
    left.set_axis_off()
    style.panel_label(left, 0)

    _bars(right, vector)
    style.panel_label(right, 1)
    return fig


def build(run_dir: Path | str | None = None, path: Path | str = FIGURE) -> Path:
    """Write the thesis PDF and return its path."""
    if run_dir is None:
        run_dir = paths.full_runs_dir() / RUN
    _, vector = vector_at_minimum(run_dir)
    with style.context("thesis"):
        fig = figure(vector)
        out = style.save(fig, path, pixels=True)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(build())
