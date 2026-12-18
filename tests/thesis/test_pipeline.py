import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from eim.thesis import pipeline, style


def _drawn():
    """Render the figure; return it with its texts, top to bottom."""
    with style.context("thesis"):
        fig = pipeline.figure()
        fig.canvas.draw()
    texts = [t for ax in fig.axes for t in ax.texts if t.get_text()]
    # top to bottom, then left to right within a row
    texts.sort(
        key=lambda t: (-round(t.get_window_extent().y1), t.get_window_extent().x0)
    )
    return fig, texts


def test_the_stages_appear_in_order_with_sparse_parity_beside_the_tabular_data():
    fig, texts = _drawn()
    titles = [t for t in texts if t.get_fontweight() == "bold"]
    assert [t.get_text() for t in titles] == [
        "tabular datasets and models",
        "sparse parity",
        "training",
        "training",
        "explanations",
        "comparison with a reference",
        "reading",
    ]
    plt.close(fig)


def test_references_measures_and_milestones_are_named():
    fig, texts = _drawn()
    words = " ".join(t.get_text() for t in texts).lower()
    for name in (
        "previous recorded point",
        "final explanation",
        "validation minimum",
        "spearman",
        "cosine",
        "relative l2",
        "jaccard",
        "patience of 10",
        "gl$_2$",
        "noise floor",
        "sampling method",
        "9 on the mlp, 5 on xgboost",
        "every 50 epochs",
        "no convergence or stabilization rule",
    ):
        assert name in words, name
    # the minimum is a milestone, not a reference
    reference = " ".join(
        t.get_text() for t in texts if "references" in t.get_text().lower()
    ).lower()
    assert "validation minimum" not in reference
    assert "absolute value" not in words
    plt.close(fig)


def test_no_box_or_text_uses_a_method_colour():
    fig, texts = _drawn()
    method_colours = {m.color.lower() for m in style.METHODS.values()}
    used = set()
    for ax in fig.axes:
        for p in ax.patches:
            used |= {to_hex(p.get_edgecolor()), to_hex(p.get_facecolor())}
    used |= {to_hex(t.get_color()) for t in texts}
    assert not used & method_colours
    plt.close(fig)


def _boxes(fig):
    return [
        p.get_window_extent()
        for ax in fig.axes
        for p in ax.patches
        if isinstance(p, FancyBboxPatch)  # the stages, not the arrows
    ]


def test_sparse_parity_has_its_own_boxes_until_the_explanations():
    fig, _ = _drawn()
    boxes = sorted(_boxes(fig), key=lambda b: (-round(b.y1), b.x0))
    half = fig.bbox.width / 2
    # two rows of two half-width boxes, then three full-width ones
    assert [b.width < half for b in boxes] == [True] * 4 + [False] * 3
    assert boxes[0].x1 <= boxes[1].x0 and boxes[2].x1 <= boxes[3].x0
    plt.close(fig)


def test_each_column_has_its_arrows_and_both_reach_the_explanations():
    fig, _ = _drawn()
    arrows = [
        p for ax in fig.axes for p in ax.patches if isinstance(p, FancyArrowPatch)
    ]
    assert len(arrows) == 2 + 2 + 1 + 1
    boxes = sorted(_boxes(fig), key=lambda b: (-round(b.y1), b.x0))
    explanations = boxes[4]
    spans = [a.get_window_extent() for a in arrows]
    # an arrow ends a point above the box it points at
    into = [b for b in spans if abs(b.y0 - explanations.y1) < 5]
    assert len(into) == 2
    left, right = sorted((b.x0 + b.x1) / 2 for b in into)
    assert left < fig.bbox.width / 2 < right  # one from each column
    plt.close(fig)


def test_all_text_stays_inside_its_box():
    fig, texts = _drawn()
    boxes = _boxes(fig)
    for t in texts:
        box = t.get_window_extent()
        assert any(
            b.x0 <= box.x0 and box.x1 <= b.x1 and b.y0 <= box.y0 and box.y1 <= b.y1
            for b in boxes
        ), t.get_text()
    plt.close(fig)


def test_the_figure_is_at_text_width():
    fig, _ = _drawn()
    assert fig.get_size_inches()[0] == style.FULL_WIDTH
    plt.close(fig)


def test_build_writes_a_pdf_at_text_width(tmp_path):
    path = pipeline.build(tmp_path)
    assert path.name == "pipeline.pdf"
    assert path.stat().st_size > 0
    assert path.read_bytes().startswith(b"%PDF")


def test_the_budget_is_chosen_on_the_first_seed_not_on_a_numbered_seed():
    fig, texts = _drawn()
    words = " ".join(t.get_text() for t in texts)
    assert "budget chosen on the first seed" in words
    assert "seed 0" not in words
    plt.close(fig)
