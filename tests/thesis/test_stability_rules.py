import matplotlib

matplotlib.use("agg")
import numpy as np
import pandas as pd
import pytest

from eim.thesis import paths, results
from eim.thesis import stability_rules as sr

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and RUNS.exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


def line(values):
    """Vectors of one feature whose consecutive distances are the steps."""
    return np.cumsum(np.array([0.0, *values], float))[:, None]


# a drift of 8 three times, then six drifts of 1: the median is 1, the
# threshold 2, and the drifts below it start at the drift into point 4
DRIFTS = [8, 8, 8, 1, 1, 1, 1, 1, 1]


def test_tekawade_dates_the_start_of_the_five_points_below_twice_the_median():
    v = line(DRIFTS)
    assert sr.tekawade(v, np.arange(len(v))) == 4


def test_tekawade_can_date_the_fifth_of_the_five_points():
    v = line(DRIFTS)
    assert sr.tekawade(v, np.arange(len(v)), last=True) == 8


def test_tekawade_needs_a_run_of_five_below_the_threshold():
    v = line([1, 1, 1, 1, 9, 1, 1, 1, 1, 9, 1, 1, 1, 1, 9])
    assert sr.tekawade(v, np.arange(len(v))) is None


def test_tekawade_does_not_fire_with_fewer_than_five_drifts():
    v = line([1, 1, 1, 1])
    assert sr.tekawade(v, np.arange(len(v))) is None


def test_tekawade_below_the_threshold_is_strict():
    # median 2, threshold 4: drifts of exactly 4 are not below it
    v = line([4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 1])
    assert sr.tekawade(v, np.arange(len(v))) == 6


def test_tekawade_on_the_dense_prefix_ignores_the_rest_of_the_grid():
    v = line([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 50, 50, 50])
    points = np.arange(len(v))
    assert sr.tekawade(v, points, dense=6) == 1
    assert sr.tekawade(v, points, dense=3) is None


def test_tekawade_divides_the_drift_by_the_step_when_asked():
    # the first five drifts span steps of 10, so per step they are below the
    # rest; without the division the drifts of 9 come first and the run of
    # five below the threshold starts later
    points = np.array([0, 10, 20, 30, 40, *range(50, 61)])
    v = line([9] * 5 + [1] * 10)
    assert sr.tekawade(v, points) == 6
    assert sr.tekawade(v, points, per_step=True) == 1


def test_dense_length_stops_at_the_first_jump_of_the_grid():
    assert sr.dense_length(np.array([0, 1, 2, 3, 5, 9])) == 4
    assert sr.dense_length(np.array([0, 1, 2, 3])) == 4
    assert sr.dense_length(np.array([0, 2, 3])) == 1


A, B = [1.0, 2.0, 3.0], [2.0, 1.0, 3.0]


def test_dhayalkar_dates_the_end_of_the_first_change_of_the_first_window():
    # changes into points 1 to 5: 0.5, 0.5, 0, 0, 0; the median is 0
    v = np.array([A, B, A, A, A, A])
    assert sr.dhayalkar(v, np.arange(len(v))) == 3


def test_dhayalkar_change_is_one_minus_the_spearman_correlation():
    v = np.array([A, B, [3.0, 2.0, 1.0]])
    assert sr.changes(v) == pytest.approx([0.5, 1.5])


def test_dhayalkar_skips_a_constant_vector_without_correlation():
    const = [1.0, 1.0, 1.0]
    v = np.array([const, const, A, A, A, A])
    d = sr.changes(v)
    assert np.isnan(d[:2]).all() and (d[2:] == 0).all()
    # the windows with an undefined change do not fire; the median skips them
    assert sr.dhayalkar(v, np.arange(len(v))) == 3


def test_dhayalkar_does_not_fire_when_no_change_is_defined():
    const = [1.0, 1.0, 1.0]
    v = np.array([const] * 5)
    assert sr.dhayalkar(v, np.arange(5)) is None


def test_dhayalkar_needs_two_changes():
    assert sr.dhayalkar(np.array([A, B]), np.arange(2)) is None


def test_dhayalkar_per_step_divides_the_change_by_the_step():
    # changes 0.5, 0.5 and 0 over steps of 1, 10 and 1
    v = np.array([A, B, A, A])
    points = np.array([0, 1, 11, 12])
    # per step: 0.5, 0.05, 0 -> median 0.05, window (0.5+0.05)/2 > 0.05,
    # window (0.05+0)/2 <= 0.05 ends at point 2
    assert sr.dhayalkar(v, points, per_step=True) == 2


def test_position_compares_the_date_with_the_minimum():
    assert sr.position(2, 5) == "before"
    assert sr.position(5, 5) == "at"
    assert sr.position(7, 5) == "after"


def test_the_angle_at_a_date_is_to_the_last_point_and_undefined_at_the_last():
    v = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    r = v.copy()
    angle, floor = sr.angle_to_final(v, r, 0)
    assert angle == pytest.approx(90.0)
    assert floor == pytest.approx(0.0, abs=1e-6)
    angle, floor = sr.angle_to_final(v, r, 1)
    assert angle == pytest.approx(45.0)
    angle, floor = sr.angle_to_final(v, r, 2)
    assert np.isnan(angle) and np.isnan(floor)


def test_the_floor_of_the_angle_is_the_quadratic_mean_of_the_two_floors():
    v = np.array([[1.0, 0.0], [0.0, 1.0]])
    r = np.array([[1.0, 0.1], [0.0, 1.0]])
    _, floor = sr.angle_to_final(v, r, 0)
    d = 1.0 - (1.0 / np.hypot(1.0, 0.1))
    assert floor == pytest.approx(
        results.own_unit("cosine", np.sqrt((d**2 + 0.0) / 2), 0)
    )


def test_run_row_gives_every_rule_a_date_a_position_and_a_ratio():
    v = line(DRIFTS)
    points = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]) * 2
    row = sr.run_row(v, v.copy(), points, tmin=5, patience=3)
    t = row["tekawade"]
    assert t["fires"] and t["index"] == 4 and t["position"] == "before"
    assert t["date_point"] == 8 and t["ratio"] == pytest.approx(8 / 10)
    assert row["patience"]["position"] == "before"
    assert row["minimum"]["position"] == "at"


def test_run_row_has_no_ratio_when_the_minimum_is_the_first_point():
    v = line(DRIFTS)
    row = sr.run_row(v, v.copy(), np.arange(len(v)), tmin=0, patience=None)
    assert np.isnan(row["tekawade"]["ratio"])
    assert not row["patience"]["fires"]


def _rows(entries):
    """A frame shaped as ``sr.run_rows``: (rule, position, ratio, angle, floor)."""
    return pd.DataFrame(
        [
            {
                "dataset": "a",
                "model": "mlp",
                "seed": i,
                "rule": rule,
                "fires": position is not None,
                "position": position,
                "ratio": ratio,
                "angle": angle,
                "floor": floor,
            }
            for i, (rule, position, ratio, angle, floor) in enumerate(entries)
        ]
    )


def test_summary_counts_the_positions_and_takes_medians_over_the_runs_that_fire():
    rows = _rows(
        [
            ("tekawade", "before", 0.2, 10.0, 2.0),
            ("tekawade", "before", 0.4, 20.0, 4.0),
            ("tekawade", "after", 3.0, 30.0, 6.0),
            ("tekawade", None, np.nan, np.nan, np.nan),
        ]
    )
    s = sr.summary(rows).loc["tekawade"]
    assert (s["runs"], s["fire"]) == (4, 3)
    assert (s["before"], s["at"], s["after"]) == (2, 0, 1)
    assert (s["ratio"], s["angle"], s["floor"]) == (0.4, 20.0, 4.0)


def test_the_table_lists_the_main_rules_and_the_variants(tmp_path):
    rows = _rows([(k, "before", 0.5, 10.0, 2.0) for k in sr.RULES] * 2)
    text = sr.write_table(rows, tmp_path / "t.tex").read_text()
    for label in sr.RULE_LABELS.values():
        assert label in text
    assert text.count("\\\\") >= len(sr.VARIANTS)


def test_the_figure_has_one_row_per_pair_on_a_log_axis():
    rows = _rows([("tekawade", "before", 0.5, 10.0, 2.0)])
    rows = rows.assign(dataset="iris")
    fig = sr.figure(rows)
    ax = fig.axes[0]
    assert ax.get_xscale() == "log"
    assert len(ax.get_yticks()) == len(results.pairs())


@real
def test_the_stability_rules_of_the_results_chapter():
    # each assertion is a number quoted in the thesis
    rows = sr.run_rows(results.load("runs"))
    assert rows[["dataset", "model", "seed"]].drop_duplicates().shape[0] == 140
    s = sr.summary(rows)
    t, d = s.loc["tekawade"], s.loc["dhayalkar"]
    assert (t["fire"], d["fire"]) == (140, 140)
    assert [int(t[k]) for k in ("before", "at", "after")] == [109, 2, 29]
    assert [int(d[k]) for k in ("before", "at", "after")] == [119, 1, 20]
    assert (round(t["ratio"], 2), round(d["ratio"], 2)) == (0.33, 0.30)
    assert (round(t["angle"], 1), round(d["angle"], 1)) == (14.0, 17.0)
    assert (round(t["floor"], 1), round(d["floor"], 1)) == (3.9, 4.0)
    m = s.loc["minimum"]
    assert (round(m["angle"], 2), round(m["floor"], 1)) == (5.65, 2.5)
    # the variants of the appendix
    v = s.loc[list(sr.VARIANTS)]
    assert v["fire"].tolist() == [140] * len(sr.VARIANTS)
    assert v[["before", "at", "after"]].to_numpy().tolist() == [
        [104, 1, 35],
        [129, 1, 10],
        [137, 1, 2],
        [111, 2, 27],
        [119, 1, 20],
    ]
    assert v["ratio"].round(2).tolist() == [0.52, 0.05, 0.07, 0.43, 0.34]
    assert v["angle"].round(1).tolist() == [12.4, 31.6, 33.3, 11.5, 15.1]


@real
def test_the_stability_rules_on_the_named_pairs():
    rows = sr.run_rows(results.load("runs"))
    p = sr.pair_summary(rows)
    for rule, angle in (("tekawade", 75), ("dhayalkar", 75)):
        r = p.loc[("iris", "mlp", rule)]
        assert round(r["angle"]) == angle and r["before"] == 10
    # the MLPs with a long budget fire near the start
    for d in ("iris", "vehicle", "puma32h"):
        for rule in ("tekawade", "dhayalkar"):
            r = p.loc[(d, "mlp", rule)]
            assert r["before"] == 10 and r["ratio"] <= 0.05
    # XGBoost with an early minimum fires after it
    for d, n in (("breast_cancer", (8, 7)), ("puma32h", (9, 10))):
        assert (
            p.loc[(d, "xgb", "tekawade")]["after"],
            p.loc[(d, "xgb", "dhayalkar")]["after"],
        ) == n


@real
def test_the_dates_spread_across_pairs_and_between_the_rules():
    """Median date over the seeds of a pair, in units of the minimum: from
    under 0.01 to 6.7 for the rule of Tekawade and to 4.4 for that of
    Dhayalkar; on XGBoost on Iris the two rules disagree on the side of the
    minimum."""
    rows = sr.run_rows(results.load("runs"))
    p = sr.pair_summary(rows)
    t = p.xs("tekawade", level="rule")["ratio"]
    d = p.xs("dhayalkar", level="rule")["ratio"]
    assert (len(t), len(d)) == (14, 14)
    assert t.min() < 0.01 and d.min() < 0.01
    assert (round(t.max(), 1), round(d.max(), 1)) == (6.7, 4.4)
    assert t.idxmax() == ("iris", "xgb") and d.idxmax() == ("puma32h", "xgb")
    assert p.loc[("iris", "xgb", "tekawade")]["after"] == 6
    assert p.loc[("iris", "xgb", "dhayalkar")]["before"] == 10
