"""One visual style for every figure of the thesis.

Each explanation method keeps the same colour, marker and marker fill in every
figure, each model keeps the same line style, and the losses and reference
lines are black or grey, never a hue, so they cannot be taken for a method.
Sizes and fonts follow the ``iiufrgs`` class, so a figure included at its
natural width matches the body text.

The look is plain: no grid, thin axes without the top and right spines,
frameless legends, lower-case axis labels and panels tagged ``(a)``, ``(b)``.

Methods come in two families, and a panel of lines shows one family only.
To add, drop or rename a method, edit ``_METHODS`` only, giving it a palette
colour (``_ORANGE``, ``_BLUE``, ...) that no other method uses; a new method
needs a new palette colour that passes the colour-vision test. The import and
the tests refuse anything else.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.backends import backend_pdf
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, SymmetricalLogLocator

# --- colours ---------------------------------------------------------------

# Ten colours, one per method, so no two methods ever share a colour. The first
# six are the Okabe-Ito colours without yellow, which vanishes on white; the
# last four were found by a search that keeps every pair at least 7.5 apart
# (OKLab distance x100) under normal vision and simulated protanopia,
# deuteranopia and tritanopia, at least 2.25:1 contrast on white, and at least
# 7.5 away from black and the greys. The closest pair is still bluish green and
# reddish purple, 7.6 apart under deuteranopia (checked in
# ``tests/thesis/test_style.py``), and sky blue and orange sit near 2:1
# contrast on white, so every method also carries a marker and lines are 1.2 pt.
PALETTE: tuple[str, ...] = (
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#960000",  # dark red
    "#2D00D2",  # indigo
    "#691E87",  # plum
    "#A53CFF",  # violet
)
(
    _ORANGE,
    _SKY_BLUE,
    _GREEN,
    _BLUE,
    _VERMILLION,
    _PURPLE,
    _DARK_RED,
    _INDIGO,
    _PLUM,
    _VIOLET,
) = range(len(PALETTE))

BLACK = "#000000"
GREY = "#808080"
# One dark grey for all methods outside the ten of the thesis, named on the
# axis, never in a panel of lines
DARK_GREY = "#4D4D4D"
LIGHT_GREY = "#A6A6A6"
SPREAD_ALPHA = 0.2  # band between seeds, in the colour of its line
MARK_EVERY = 0.08  # fraction of the axes diagonal between two markers


# The marker fill tells the families apart: filled for perturbation, hollow
# for gradient.
FAMILIES: dict[str, str] = {
    "perturbation": "perturbation and sampling methods",
    "gradient": "gradient methods",
}


@dataclass(frozen=True)
class Method:
    """How one explanation method is drawn."""

    label: str
    color: str
    marker: str
    family: str

    def plot_kwargs(self) -> dict:
        face = self.color if self.family == "perturbation" else "white"
        # markevery as a fraction spaces markers by distance; dense lines stay legible
        return {
            "color": self.color,
            "marker": self.marker,
            "markerfacecolor": face,
            "markeredgecolor": self.color,
            "markevery": MARK_EVERY,
            "label": self.label,
        }


# key (as written in the saved series) -> (label, colour, marker, family).
_METHODS: tuple[tuple[str, str, int, str, str], ...] = (
    ("permutation", "Permutation", _SKY_BLUE, "o", "perturbation"),
    ("occlusion", "Feature ablation", _ORANGE, "D", "perturbation"),
    ("lime", "LIME", _PURPLE, "s", "perturbation"),
    ("kernel_shap", "KernelSHAP", _BLUE, "^", "perturbation"),
    ("tree_shap", "TreeSHAP", _GREEN, "P", "perturbation"),
    ("saliency", "Saliency", _DARK_RED, "o", "gradient"),
    ("integrated_gradients", "Integrated Gradients", _VERMILLION, "v", "gradient"),
    ("input_x_gradient", r"Input $\times$ Gradient", _PLUM, "s", "gradient"),
    ("smoothgrad", "SmoothGrad", _VIOLET, "^", "gradient"),
    ("deeplift_shap", "DeepLIFT-SHAP", _INDIGO, "D", "gradient"),
)

_slots = [c for _, _, c, _, _ in _METHODS]
if len(set(_slots)) != len(_slots):
    raise ValueError(f"two methods share a colour: {_slots}")
if {f for *_, f in _METHODS} - set(FAMILIES):
    raise ValueError("every method needs a family listed in FAMILIES")

METHODS: dict[str, Method] = {
    key: Method(label, PALETTE[c], marker, fam)
    for key, label, c, marker, fam in _METHODS
}


@dataclass(frozen=True)
class Line:
    """How a model, a loss or a reference line is drawn."""

    label: str
    linestyle: str | tuple[float, tuple[float, ...]]
    color: str = BLACK

    def plot_kwargs(self) -> dict:
        return {"color": self.color, "linestyle": self.linestyle, "label": self.label}


@dataclass(frozen=True)
class ModelLine:
    """How one model's curves are dashed; the colour is the method's."""

    label: str
    linestyle: str | tuple[float, tuple[float, ...]]

    def plot_kwargs(self, color: str) -> dict:
        return {"color": color, "linestyle": self.linestyle}


MODELS: dict[str, ModelLine] = {
    "mlp": ModelLine("MLP", "-"),
    "xgb": ModelLine("XGBoost", (0, (5.0, 2.0))),
    "mlp_parity": ModelLine("MLP (sparse parity)", (0, (5.0, 1.5, 1.5, 1.5))),
}

LOSSES: dict[str, Line] = {
    "holdout": Line("validation loss", "-", BLACK),
    # light grey and dashed, to stay apart from the black validation loss
    "train": Line("training loss", (0, (4.0, 2.0)), LIGHT_GREY),
}

# Vertical lines that mark a point of training.
REFERENCES: dict[str, Line] = {
    "validation_minimum": Line("validation minimum", "--", BLACK),
    "settles": Line("settles", ":", BLACK),
    # grey and dash-dotted, apart from the dashed minimum and dotted settling
    "budget": Line("budget", "-.", GREY),
    "zero": Line("zero", "-", BLACK),
    # milestones read side by side with the minimum: each rule has its own dashing
    "patience": Line("patience", (0, (6.0, 2.0, 1.5, 2.0, 1.5, 2.0)), BLACK),
    "gl2": Line("GL2", (0, (10.0, 4.0)), BLACK),
}


def _lookup(table: dict, key: str, kind: str):
    try:
        return table[key]
    except KeyError:
        raise KeyError(f"unknown {kind} {key!r}; known: {sorted(table)}") from None


def method(key: str) -> Method:
    return _lookup(METHODS, key, "method")


def family(name: str) -> list[str]:
    """Return the keys of the methods in family ``name``, in their fixed order."""
    _lookup(FAMILIES, name, "family")
    return [k for k, m in METHODS.items() if m.family == name]


def model(key: str) -> ModelLine:
    return _lookup(MODELS, key, "model")


def loss(key: str) -> Line:
    return _lookup(LOSSES, key, "loss")


def reference(key: str) -> Line:
    return _lookup(REFERENCES, key, "reference")


def panel_label(ax: Axes, index: int, title: str | None = None) -> None:
    """Tag ``ax`` as ``(a)``, ``(b)``, ... in its left title slot.

    With ``title``, the panel's title follows the letter in that same slot and
    the centred title is cleared, so a long title cannot run into the letter.
    """
    letter = f"({chr(ord('a') + index)})"
    if title is None:
        ax.set_title(letter, loc="left")
    else:
        ax.set_title(f"{letter} {title}", loc="left")
        ax.set_title("")


def vline(
    ax: Axes,
    x: float,
    kind: str,
    text: str | None = None,
    color: str | None = None,
) -> Line2D:
    """Mark ``x`` with a reference line; ``text`` is written up along its left.

    ``color`` replaces the reference's black when the point belongs to a
    method, such as the epoch its explanation settles.
    """
    ref = reference(kind)
    colour = color or ref.color
    width = 2 / 3 * matplotlib.rcParams["lines.linewidth"]  # thinner than the data
    line = ax.axvline(x, color=colour, linestyle=ref.linestyle, linewidth=width)
    if text:
        ax.annotate(
            text,
            xy=(x, 0.03),
            xycoords=("data", "axes fraction"),
            xytext=(-2, 0),
            textcoords="offset points",
            rotation=90,
            ha="right",
            va="bottom",
            color=colour,
            fontsize=matplotlib.rcParams["legend.fontsize"],
            # a white backing keeps the note legible where curves cross it
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    return line


def spread(ax: Axes, x, low, high, color: str) -> PolyCollection:
    """Shade the band between ``low`` and ``high``, such as the spread of seeds."""
    return ax.fill_between(
        x, low, high, color=color, alpha=SPREAD_ALPHA, linewidth=0, label="_spread"
    )


def epoch_axis(ax: Axes, axis: str = "x") -> None:
    """Make ``axis`` an epoch axis: linear up to 1, logarithmic after, epoch 0 kept.

    The linear stretch from 0 to 1 takes half a decade (``linscale=0.5``).
    Recorded points are dense early and sparse late, and the first is epoch 0,
    which a plain logarithmic axis would drop.
    """
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)(
        "symlog", linthresh=1, linscale=0.5
    )
    target.set_major_locator(SymmetricalLogLocator(base=10, linthresh=1, subs=[1.0]))
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    target.set_minor_locator(
        SymmetricalLogLocator(base=10, linthresh=1, subs=np.arange(2, 10))
    )
    # zero margin starts the axis at epoch 0; a fixed limit would stop
    # autoscaling for curves drawn after this call
    ax.margins(**{axis: 0})


# --- sizes and fonts -------------------------------------------------------

# \textwidth of the iiufrgs class (A4, english option), read from the log of a
# compiled document; TeX points are 1/72.27 in.
TEXTWIDTH_PT = 426.79135
FULL_WIDTH = TEXTWIDTH_PT / 72.27
# Two half-width figures side by side, with room for a gap between them.
HALF_WIDTH = 0.48 * FULL_WIDTH

FONT_SIZE = 10  # labels and titles, as \footnotesize
SMALL_FONT_SIZE = 8  # ticks and legends, as \scriptsize

_WIDTHS = {"full": FULL_WIDTH, "half": HALF_WIDTH}

_CONTEXTS = {
    "thesis": {
        "font": FONT_SIZE,
        "small": SMALL_FONT_SIZE,
        "line": 1.2,
        "marker": 3.5,
        "axes": 0.5,
        "title": "large",  # matplotlib's default for a figure title
    },
}


def figsize(width: str = "full", aspect: float = 0.618) -> tuple[float, float]:
    """Return ``(width, height)`` in inches for a ``width`` preset."""
    if width not in _WIDTHS:
        raise ValueError(f"width must be one of {sorted(_WIDTHS)}, not {width!r}")
    w = _WIDTHS[width]
    return (w, aspect * w)


_FONTS = Path(os.path.realpath(__file__)).parent / "fonts"


def latin_modern_dir() -> Path | None:
    """Return the directory with the vendored Latin Modern OpenType fonts."""
    path = _FONTS
    return path if (path / "lmroman10-regular.otf").is_file() else None


_LM_NAME = "Latin Modern Roman"


def _register_latin_modern() -> list[str]:
    directory = latin_modern_dir()
    if directory is None:
        return []
    known = {f.fname for f in font_manager.fontManager.ttflist}
    for name in ("regular", "italic", "bold", "bolditalic"):
        path = str(directory / f"lmroman10-{name}.otf")
        if path not in known:
            font_manager.fontManager.addfont(path)
    return [_LM_NAME]


def _font_order(items, **kwargs):
    """``sorted`` for the PDF backend, with the vendored fonts written first.

    matplotlib's PDF backend writes its fonts sorted by file path, so the bytes
    of a PDF depend on where the Latin Modern files sit relative to matplotlib's
    own Computer Modern ones (the mathtext fallback), that is, on where the
    repository and the virtual environment are installed. Sorting the vendored
    fonts first, and the rest by path as before, makes the order the same on
    every machine. Anything that is not a list of fonts is sorted as usual.
    """
    items = list(items)
    fonts = font_manager.FontPath
    if items and all(
        isinstance(i, tuple) and isinstance(i[0], tuple) and isinstance(i[0][0], fonts)
        for i in items
    ):
        root = os.path.realpath(_FONTS)

        def key(item):
            filename = str(item[0][0])
            return (not filename.startswith(root), item[0])

        return sorted(items, key=key, **kwargs)
    return sorted(items, **kwargs)


def apply(context: str = "thesis") -> None:
    """Set matplotlib's defaults to the thesis style."""
    if context not in _CONTEXTS:
        raise ValueError(f"context must be one of {sorted(_CONTEXTS)}, not {context!r}")
    size = _CONTEXTS[context]
    latin_modern = _register_latin_modern()
    # Math in the same Latin Modern as the text when it is there; symbols the
    # text font lacks fall back to Computer Modern
    math = (
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": _LM_NAME,
            "mathtext.it": f"{_LM_NAME}:italic",
            "mathtext.bf": f"{_LM_NAME}:bold",
            "mathtext.sf": _LM_NAME,
            "mathtext.cal": f"{_LM_NAME}:italic",
            "mathtext.fallback": "cm",
        }
        if latin_modern
        else {"mathtext.fontset": "cm"}
    )
    matplotlib.rcParams.update(
        {
            "font.family": ["serif"],
            # cmr10 is matplotlib's own Computer Modern, used if the fonts are missing
            "font.serif": [*latin_modern, "cmr10", "DejaVu Serif"],
            **math,
            "axes.formatter.use_mathtext": True,
            "font.size": size["font"],
            "axes.labelsize": size["font"],
            "axes.titlesize": size["font"],
            "figure.titlesize": size["title"],
            "xtick.labelsize": size["small"],
            "ytick.labelsize": size["small"],
            "legend.fontsize": size["small"],
            "legend.frameon": False,
            "lines.linewidth": size["line"],
            "lines.markersize": size["marker"],
            "axes.linewidth": size["axes"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.width": size["axes"],
            "ytick.major.width": size["axes"],
            "xtick.minor.width": 0.8 * size["axes"],
            "ytick.minor.width": 0.8 * size["axes"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.constrained_layout.use": True,
            # Type 3: glyphs drawn inside the PDF. Type 42 would put the CFF
            # outlines of the .otf files where a PDF expects TrueType ones
            "pdf.fonttype": 3,
            "savefig.format": "pdf",
        }
    )


@contextmanager
def context(name: str = "thesis") -> Iterator[None]:
    """Apply a style inside a ``with`` block and restore the previous settings."""
    with matplotlib.rc_context():
        apply(name)
        yield


def whole_pixels(fig: Figure) -> tuple[float, float]:
    """Cut the size of ``fig`` down to whole pixels at its dpi; return it in inches.

    Six figures (pilot-tolerance, iris-vector, iris-dates, budget-curves,
    milestones, pipeline) were drawn with matplotlib's macOS backend, whose
    canvas truncates the requested size to whole pixels at the figure dpi (100).
    The PDF page is then 424.8 pt wide (590 px) where the requested 5.9055 in
    (590.55 px) gives 425.197 pt, and heights are cut the same way: 2.2441 in
    becomes 2.24 in (161.28 pt, iris-vector), 3.6614 in becomes 3.66 in
    (263.52 pt, iris-dates), 2.9528 in becomes 2.95 in (212.4 pt, milestones).
    Cutting the size explicitly reproduces those pages under ``agg``.
    """
    dpi = fig.dpi
    width, height = (int(v * dpi + 1e-9) / dpi for v in fig.get_size_inches())
    fig.set_size_inches(width, height)
    return width, height


def save(fig: Figure, path: Path | str, *, pixels: bool = False) -> Path:
    """Write ``fig`` as a vector PDF with embedded fonts and close it.

    With ``pixels``, the size is first cut to whole pixels (see ``whole_pixels``).
    The PDF backend's font order is fixed only while saving (see ``_font_order``).
    """
    import matplotlib.pyplot as plt

    path = Path(path)
    if path.suffix != ".pdf":
        raise ValueError(f"figures are saved as .pdf, not {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if pixels:
        whole_pixels(fig)
    with mock.patch.object(backend_pdf, "sorted", _font_order, create=True):
        fig.savefig(path, metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)
    return path
