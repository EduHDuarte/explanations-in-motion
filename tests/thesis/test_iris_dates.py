"""Tests of the Iris dates figure of the measures chapter.

The settling rule is tested on hand-made series and the reading on a small
run written to a temporary directory; the dates of the real run are pinned
and skipped where the runs are not on this machine.
"""

import json

import numpy as np
import pytest

from eim.thesis import iris_dates as idt
from eim.thesis import paths

needs_run = pytest.mark.skipif(
    not (paths.full_runs_dir() / idt.RUN / "explanations.npz").is_file(),
    reason="Iris run not here",
)

# --- the settling rule ------------------------------------------------------


def test_settles_at_the_first_point_after_which_every_point_meets_the_threshold():
    points = np.array([0, 1, 2, 5, 10])
    values = np.array([0.5, 0.995, 0.98, 0.995, 1.0])
    assert idt.settle_point(points, values, 0.99, "above") == 5
    assert idt.settle_point(points, values, 0.9, "above") == 1
    distances = np.array([0.9, 0.05, 0.2, 0.08, 0.0])
    assert idt.settle_point(points, distances, 0.1, "below") == 5
    assert idt.settle_point(points, distances, 0.3, "below") == 1


def test_a_threshold_of_one_means_equal_up_to_rounding():
    points = np.arange(4)
    values = np.array([0.8, 1.0, 1.0 - 1e-15, 1.0])
    assert idt.settle_point(points, values, 1.0, "above") == 1


def test_a_threshold_below_is_met_up_to_rounding():
    points = np.arange(3)
    assert (
        idt.settle_point(points, np.array([0.5, 0.1 + 1e-15, 0.0]), 0.1, "below") == 1
    )


def test_an_undefined_value_does_not_meet_the_threshold():
    points = np.arange(4)
    values = np.array([1.0, np.nan, 1.0, 1.0])
    assert idt.settle_point(points, values, 0.99, "above") == 2


def test_a_series_failing_at_its_last_point_never_settles():
    assert (
        idt.settle_point(np.arange(3), np.array([1.0, 1.0, 0.5]), 0.9, "above") is None
    )


# --- the reading of a run ---------------------------------------------------


@pytest.fixture
def run(tmp_path):
    points = np.array([0, 1, 2, 3, 4])
    final = np.array([0.1, 0.2, 1.0, 2.0])
    vectors = np.array(
        [
            [0.5, 0.4, 0.1, 0.0],  # other top-2, other order
            [0.1, 0.2, 2.0, 1.0],  # same top-2, order inside it swapped
            0.5 * final,
            0.95 * final,
            final,
        ]
    )
    np.savez(tmp_path / "explanations.npz", points=points, permutation=vectors)
    meta = {"dataset": "iris", "model": "mlp", "budget": 4, "min_point": 2}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path


def test_series_compare_every_point_with_the_final_explanation(run):
    reading = idt.read_run(run)
    assert list(reading.points) == [0, 1, 2, 3, 4]
    assert reading.min_point == 2 and reading.budget == 4
    s = reading.series
    assert s["jaccard"][1:].tolist() == [1, 1, 1, 1] and s["jaccard"][0] < 1
    assert s["spearman"][1] < 1 and s["spearman"][2] == pytest.approx(1)
    assert s["cosine"][2] == pytest.approx(1)
    assert s["relative_l2"][2] == pytest.approx(0.5)
    assert s["relative_l2"][3] == pytest.approx(0.05)
    assert reading.norm_ratio[2] == pytest.approx(0.5)


def test_dates_follow_each_measure_and_threshold(run):
    rows = idt.date_rows(idt.read_run(run))
    got = {(r["measure"], r["threshold"]): r["point"] for r in rows}
    assert got[("jaccard", 1.0)] == 1
    assert got[("spearman", 1.0)] == 2
    assert got[("cosine", 0.99)] == 2
    assert got[("relative_l2", 0.3)] == 3
    assert got[("relative_l2", 0.1)] == 3
    assert [(r["measure"], r["threshold"]) for r in rows] == [
        (t.measure, t.value) for t in idt.THRESHOLDS
    ]


def test_table_and_figure_are_written(run, tmp_path):
    reading = idt.read_run(run)
    text = idt.write_table(reading, tmp_path / "dates.tex").read_text()
    assert text.startswith("\\begin{tabular}")
    assert "stabilizes at epoch" in text and "settl" not in text
    assert text.count("\\\\") == 1 + len(idt.THRESHOLDS)
    # a series that fails at its last point is written as never
    worse = idt.Reading(
        reading.points,
        reading.series | {"jaccard": np.array([1.0, 1, 1, 1, 0.5])},
        reading.budget,
        reading.min_point,
        reading.norm_ratio,
    )
    assert (
        "top-2 in common & 2 of 2 & never"
        in idt.write_table(worse, tmp_path / "worse.tex").read_text()
    )
    # each threshold is written in the unit of its reading
    assert text.startswith("\\begin{tabular}{llr}\n\\hline\nreading & threshold")
    assert "$\\rho$ & $= 1$ &" in text
    assert "angle & $\\le 8.1^\\circ$ &" in text
    assert "angle & $\\le 2.6^\\circ$ &" in text
    assert "relative L2 & $\\le 30\\%$ &" in text
    assert "relative L2 & $\\le 10\\%$ &" in text
    idt.figure(worse)
    fig = idt.figure(reading)
    assert len(fig.axes) == 4
    # the panels are the readings, in the order of the chapter
    assert [ax.get_ylabel() for ax in fig.axes] == [
        "$\\rho$",
        "top-2 in common",
        "angle (degrees)",
        "relative L2 (%)",
    ]
    assert idt.write_figure(reading, tmp_path / "dates.pdf").read_bytes()[:4] == b"%PDF"


# --- the real run -----------------------------------------------------------


@needs_run
def test_the_first_seed_of_the_iris_mlp_gives_the_dates_of_the_text():
    assert [(t.measure, t.value) for t in idt.THRESHOLDS] == [
        ("spearman", 1.0),
        ("jaccard", 1.0),
        ("cosine", 0.99),
        ("cosine", 0.999),
        ("relative_l2", 0.3),
        ("relative_l2", 0.1),
    ]
    reading = idt.read_run(paths.full_runs_dir() / idt.RUN)
    assert (reading.budget, reading.min_point, len(reading.points)) == (1752, 584, 190)
    got = {(r["measure"], r["threshold"]): r["point"] for r in idt.date_rows(reading)}
    assert got == {
        ("spearman", 1.0): 121,
        ("cosine", 0.99): 188,
        ("cosine", 0.999): 1053,
        ("relative_l2", 0.3): 1136,
        ("relative_l2", 0.1): 1552,
        ("jaccard", 1.0): 0,
    }


@needs_run
def test_the_first_seed_of_the_iris_mlp_gives_the_other_numbers_of_the_text():
    reading = idt.read_run(paths.full_runs_dir() / idt.RUN)
    at = {int(p): i for i, p in enumerate(reading.points)}
    # the top-2 are petal length and petal width at every recorded epoch, ranked
    # by the signed value
    assert (reading.series["jaccard"] == 1).all()
    e = np.load(paths.full_runs_dir() / idt.RUN / "explanations.npz")
    top2 = np.argsort(-e["permutation"], axis=1)[:, :2]
    assert all(set(t) == {2, 3} for t in top2)
    # the order is final from epoch 121 on
    assert reading.series["spearman"][at[105]] < 1
    # at the minimum: the direction is nearly final, the size is not
    m = at[584]
    assert 1 - reading.series["cosine"][m] == pytest.approx(4e-4, abs=1e-4)
    assert idt.units(reading)["cosine"][m] == pytest.approx(1.5, abs=0.05)
    assert reading.series["relative_l2"][m] == pytest.approx(0.560, abs=5e-4)
    assert reading.norm_ratio[m] == pytest.approx(0.44, abs=5e-3)
    assert reading.norm_ratio[at[1552]] == pytest.approx(0.91, abs=5e-3)
    # 1 - cos rises above 0.001 again after the minimum
    after = (reading.points > 584) & (reading.points < 1053)
    assert (1 - reading.series["cosine"][after]).max() > 1e-3
