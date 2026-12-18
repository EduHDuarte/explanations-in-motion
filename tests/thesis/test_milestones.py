import json

import matplotlib

matplotlib.use("agg")
import numpy as np
import pytest

from eim.thesis import milestones, paths, style

REAL = paths.pilot_runs_dir()


def test_patience_fires_at_the_eleventh_point_without_improvement():
    # the first point sets the least; the count reaches 11 at the 12th point
    losses = [1.0] * 15
    assert milestones.patience_point(range(1, 16), losses) == 12


def test_patience_counts_improvements_smaller_than_tol_as_no_improvement():
    # each point improves by 5e-5, less than tol = 1e-4
    losses = [1.0 - 5e-5 * i for i in range(20)]
    assert milestones.patience_point(range(1, 21), losses) == 12


def test_patience_resets_on_an_improvement_above_tol():
    # ten points without improvement, then a real one, then ten more: no firing
    losses = [1.0] + [1.0] * 10 + [0.5] + [0.5] * 10
    assert milestones.patience_point(range(1, 23), losses) is None


def test_patience_is_none_while_the_count_stays_at_ten():
    assert milestones.patience_point(range(1, 12), [1.0] * 11) is None


def test_gl2_needs_a_rise_strictly_above_two_percent():
    pts = [1, 2, 3, 4]
    assert milestones.gl_point(pts, [1.0, 1.0199, 1.0199, 1.0199]) is None
    assert milestones.gl_point(pts, [1.0, 1.0199, 1.0201, 1.0]) == 3


def test_gl2_compares_with_the_least_so_far_not_with_the_first():
    losses = [1.0, 0.5, 0.52, 0.511]
    assert milestones.gl_point([1, 2, 3, 4], losses) == 3


def test_the_untrained_point_is_left_out_of_both_rules():
    # point 0 is the untrained model; counted, its low loss would fire both
    points = [0, 1, 2, 3]
    losses = [0.1, 0.5, 0.4, 0.3]
    got = milestones.milestone_points(points, losses)
    assert got["patience"] is None and got["gl2"] is None


def test_milestone_points_on_a_curve_with_a_rise():
    # minimum at 2; patience fires at 13 (11 points after the minimum);
    # GL2 at 4, the first point more than 2% above 0.5
    points = list(range(0, 20))
    losses = [2.0, 1.0, 0.5, 0.505, 0.52] + [0.53] * 15
    got = milestones.milestone_points(points, losses)
    assert got == {"validation_minimum": 2, "patience": 13, "gl2": 4}


def test_a_rule_returns_the_least_loss_up_to_where_it_fires():
    points = [1, 2, 3, 4, 5]
    losses = [1.0, 0.4, 0.6, 0.5, 0.7]
    assert milestones.restored_point(points, losses, 4) == 2
    assert milestones.restored_point(points, losses, None) is None


@pytest.mark.skipif(
    not (paths.full_runs_dir()).exists(), reason="the runs are not here"
)
def test_the_example_run_fires_one_rule_before_the_minimum_and_one_after():
    dataset, model, seed = milestones.EXAMPLE
    d = paths.full_runs_dir() / f"{dataset}-{model}" / f"seed-{seed}"
    h = json.loads((d / "history.json").read_text())
    pts, val = np.asarray(h["points"]), np.asarray(h["holdout"])
    got = milestones.milestone_points(pts, val)
    assert got == {"validation_minimum": 584, "patience": 434, "gl2": 650}
    trained = pts >= 1
    back = {
        r: milestones.restored_point(pts[trained], val[trained], got[r])
        for r in ("patience", "gl2")
    }
    # patience fires where the loss still falls by less than its tolerance
    assert back == {"patience": 434, "gl2": 584}


def test_the_figure_marks_three_milestones_and_both_losses():
    points = np.arange(0, 40)
    val = np.concatenate([[2.0, 1.0, 0.5], np.linspace(0.5, 0.9, 37)])
    train = np.linspace(2.0, 0.1, 40)
    with style.context("thesis"):
        fig = milestones.figure(points, train, val, budget=30)
    ax = fig.axes[0]
    # two loss curves, three vertical lines and the two returned models
    assert len(ax.lines) == 7
    assert ax.get_xlim()[1] == pytest.approx(30, abs=1.5)
    # no text on the axes, so nothing can overlap a curve; the legend names them
    assert not ax.texts
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert any("patience" in t for t in labels)
    assert any("GL" in t for t in labels)
    kinds = ("validation_minimum", "patience", "gl2", "budget", "settles")
    assert len({str(style.reference(k).linestyle) for k in kinds}) == len(kinds)


def test_build_writes_a_pdf(tmp_path):
    points = np.arange(0, 40)
    val = np.concatenate([[2.0, 1.0, 0.5], np.linspace(0.5, 0.9, 37)])
    out = milestones.build(
        history=(points, np.linspace(2.0, 0.1, 40), val),
        budget=30,
        figures=tmp_path,
    )
    assert out.suffix == ".pdf" and out.stat().st_size > 0
