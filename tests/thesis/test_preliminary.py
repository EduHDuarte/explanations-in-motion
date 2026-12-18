"""Tests of the pilot study's tolerance figure.

The rules are tested on small hand-made series. The counts are pinned to the
values the pilot study reported, and are skipped where its saved records are not
on this machine.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eim.thesis import paths, style
from eim.thesis import preliminary as pre

needs_pilot = pytest.mark.skipif(
    not (paths.preliminary_pilot_dir() / "outputs").is_dir(),
    reason="pilot records not here",
)

# --- rules on hand-made series ---------------------------------------------


def test_first_run_needs_three_points_in_a_row():
    points = np.arange(8)
    mask = np.array([1, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert pre.first_run(mask, points) == 3
    assert pre.first_run(np.array([1, 1, 0, 1, 1], dtype=bool), np.arange(5)) is None


def test_permanent_is_the_point_after_the_last_violation():
    points = np.arange(6)
    valid = np.array([0, 1, 1, 1, 1, 1], dtype=bool)
    assert pre.permanent(np.array([0, 0, 1, 0, 0, 0], bool), points, valid) == 3
    assert pre.permanent(np.zeros(6, bool), points, valid) == 1
    assert pre.permanent(np.array([0, 0, 0, 0, 0, 1], bool), points, valid) is None
    assert pre.permanent(np.zeros(6, bool), points, np.zeros(6, bool)) is None


def test_relative_change_uses_a_trailing_mean():
    loss = np.array([4.0, 2.0, 2.0, 2.0])
    change = pre.relative_change(loss, window=2)
    assert np.isnan(change[0])
    # trailing means 4, 3, 2, 2
    np.testing.assert_allclose(change[1:], [0.25, 1 / 3, 0.0])


# --- the pilot ---------------------------------------------------------------


@needs_pilot
def test_pilot_tolerance_breakdown_splits_every_pair_into_one_outcome():
    breakdown = pre.tolerance_breakdown(pre.pilot_pairs())
    assert breakdown["tolerance"].tolist() == list(pre.PILOT_TOLERANCES)
    assert breakdown["stable_first"].tolist() == [16, 42, 52, 60, 59, 32]
    assert breakdown["loss_first"].tolist() == [0, 0, 2, 2, 3, 30]
    assert breakdown["loss_never"].tolist() == [46, 20, 8, 0, 0, 0]
    assert breakdown["stable_never"].tolist() == [4, 4, 4, 4, 4, 4]
    outcomes = breakdown[list(pre.TOLERANCE_OUTCOMES)].sum(axis=1)
    assert outcomes.eq(66).all()


def test_tolerance_breakdown_on_hand_made_pairs():
    pairs = pd.DataFrame(
        {
            "stable": [3, 5, None, 2, 4],
            "converged_0.02": [5, 5, 7, None, 1],
        }
    )
    row = pre.tolerance_breakdown(pairs, (0.02,)).iloc[0]
    # stable before converged; a tie counts with the loss; a missing loss with
    # a stable explanation is its own outcome, as is an explanation never stable
    assert (row["stable_first"], row["loss_first"]) == (1, 2)
    assert (row["loss_never"], row["stable_never"]) == (1, 1)


@needs_pilot
@needs_pilot
def test_pilot_tolerance_figure_stacks_the_outcome_of_every_pair():
    with style.context("thesis"):
        fig = pre.figure_pilot_tolerance()
    ax = fig.axes[0]
    assert tuple(ax.get_ylim()) == (0, 66)
    # one stacked bar per tolerance, one segment per outcome, bottom to top
    heights = [[bar.get_height() for bar in c] for c in ax.containers]
    assert heights == [
        [16, 42, 52, 60, 59, 32],
        [0, 0, 2, 2, 3, 30],
        [46, 20, 8, 0, 0, 0],
        [4, 4, 4, 4, 4, 4],
    ]
    tops = [bar.get_y() + bar.get_height() for bar in ax.containers[-1].patches]
    assert tops == [66] * 6
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["0.001", "0.005", "0.01", "0.02\n(pilot)", "0.05", "0.1"]
    # the count of the reading, explanation stable first, above each bar, in
    # black at the size of the axis labels, where no segment hides it
    assert [t.get_text() for t in ax.texts] == ["16", "42", "52", "60", "59", "32"]
    for text in ax.texts:
        assert text.get_position()[1] == 66
        assert text.get_color() == "black"
        assert text.get_fontsize() == style.FONT_SIZE
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [
        "explanation stable first\n(number above the bar)",
        "loss converged first or same epoch",
        "loss never converged",
        "explanation never stable",
    ]
    plt.close(fig)


@needs_pilot
def test_build_writes_the_pdf(tmp_path):
    out = pre.build(tmp_path / "pilot-tolerance.pdf")
    assert out.read_bytes().startswith(b"%PDF")
