import numpy as np
import pytest

from eim.thesis import after_min, paths, results

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and RUNS.exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


def _vectors(angles):
    """Unit vectors in the plane at the given angles (degrees)."""
    a = np.radians(angles)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def test_interpolation_starts_at_the_minimum_and_stops_at_the_last_point():
    grid = np.array([1.0, 1.5, 2.0, 2.5])
    y = after_min.interpolate(np.array([2.0]), np.array([10.0]), 0.0, grid)
    assert y[:3] == pytest.approx([0.0, 5.0, 10.0])
    assert np.isnan(y[3])


def test_interpolation_is_linear_between_recorded_points():
    grid = np.array([1.0, 1.5, 2.0, 3.0])
    y = after_min.interpolate(np.array([1.5, 3.0]), np.array([4.0, 8.0]), 0.0, grid)
    assert y == pytest.approx([0.0, 4.0, 5.333333333, 8.0])


def test_noise_is_the_quadratic_mean_of_the_floors_in_degrees():
    f0, ft = 1 - np.cos(np.radians(2.0)), 1 - np.cos(np.radians(4.0))
    got = after_min.distance_noise("cosine", f0, ft, 3)
    want = results.own_unit("cosine", np.sqrt((f0**2 + ft**2) / 2), 3)
    assert got == pytest.approx(want)
    assert 2.0 < got < 4.0


def test_a_seed_whose_minimum_is_the_last_point_has_no_curve():
    v = _vectors([0, 10, 20])
    assert after_min.seed_curve(v, v, np.array([0, 5, 10]), 2, 2) is None


def test_the_curve_of_a_seed_is_over_t_over_t_min():
    v = _vectors([0, 10, 20, 40])
    c = after_min.seed_curve(v, v, np.array([0, 4, 8, 16]), 1, 2)
    assert c["x"] == pytest.approx([2.0, 4.0])
    assert c["cosine"] == pytest.approx([10.0, 30.0])
    assert c["cosine_noise"] == pytest.approx([0.0, 0.0], abs=1e-3)


def test_the_noise_at_the_minimum_is_that_of_the_first_later_point():
    v = _vectors([0, 10, 20])
    rep = _vectors([1, 12, 24])
    c = after_min.seed_curve(v, rep, np.array([2, 4, 8]), 0, 2)
    grid = np.array([1.0, 1.5, 2.0])
    out = after_min.summarize([c], grid, min_seeds=1)
    noise = out["cosine_noise"][0]
    assert noise[0] == pytest.approx(c["cosine_noise"][0])
    assert noise[1] == pytest.approx(c["cosine_noise"][0])


def test_the_median_needs_at_least_five_seeds():
    grid = np.array([1.0, 2.0, 3.0])
    curves = []
    for s in range(6):
        last = 2.0 if s < 2 else 3.0  # seeds 0 and 1 stop training at x = 2
        curves.append(
            {
                "x": np.array([last]),
                "cosine": np.array([10.0 + s]),
                "cosine_noise": np.array([1.0]),
                "spearman": np.array([0.9]),
                "spearman_noise": np.array([0.95]),
            }
        )
    med, lo, hi, n = after_min.summarize(curves, grid, min_seeds=5)["cosine"]
    assert n.tolist() == [6, 6, 4]
    assert np.isnan(med[2]) and np.isnan(lo[2]) and np.isnan(hi[2])
    assert med[0] == 0.0
    # at x = 2: seeds 0 and 1 end there (10, 11); the others are halfway to x = 3
    assert (lo[1], hi[1]) == (pytest.approx(6.0), pytest.approx(11.0))


def test_table_cell_is_a_dash_under_five_seeds():
    assert after_min.table_cell(4.0, 1.0, 3) == "--"
    assert after_min.table_cell(4.0, 1.0, 7) == "4.0 (1.0)"


def test_table_writer_gives_the_cells_of_a_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "pairs", lambda: [("iris", "mlp")])
    curves = [
        {
            "x": np.array([1.25, 1.5, 2.0, 3.0]),
            "cosine": np.array([2.0, 4.0, 7.0, 10.0]),
            "cosine_noise": np.array([3.0, 3.5, 4.0, 4.5]),
            "spearman": np.array([0.9, 0.8, 0.7, 0.6]),
            "spearman_noise": np.array([0.9, 0.9, 0.9, 0.9]),
        }
        for _ in range(6)
    ]
    summaries = {("iris", "mlp"): after_min.summarize(curves)}
    text = after_min.write_table(summaries, tmp_path / "t.tex").read_text()
    row = next(ln for ln in text.splitlines() if ln.startswith("Iris"))
    cells = [c.strip(" \\") for c in row.split("&")]
    assert cells[0] == "Iris" and cells[1] == "MLP"
    assert cells[2:] == ["2.0 (3.0)", "4.0 (3.5)", "7.0 (4.0)", "6", "6", "6"]


@real
def test_the_numbers_of_the_text():
    """At x = 1.5 the angle from the minimum goes from 0.04 (XGBoost on
    Puma32H) to 9.2 degrees (MLP on Spambase), above the noise in 6 of the 14
    pairs, three of them by less than 1 degree, with at least 6 seeds in every
    pair; on Puma32H rho falls to the noise and then below it."""
    summaries = after_min.all_summaries(results.load("runs"))
    at = {p: after_min.at_x(s, 1.5) for p, s in summaries.items()}
    angles = {p: v["cosine"][0] for p, v in at.items()}
    assert min(angles, key=angles.get) == ("puma32h", "xgb")
    assert max(angles, key=angles.get) == ("spambase", "mlp")
    assert angles[("puma32h", "xgb")] == pytest.approx(0.04, abs=0.005)
    assert angles[("spambase", "mlp")] == pytest.approx(9.2, abs=0.05)
    gap = {p: v["cosine"][0] - v["cosine"][1] for p, v in at.items()}
    above = {p for p, g in gap.items() if g > 0}
    assert above == {
        ("vehicle", "mlp"),
        ("vehicle", "xgb"),
        ("spambase", "mlp"),
        ("synthetic", "mlp"),
        ("adult", "mlp"),
        ("adult", "xgb"),
    }
    assert {p for p in above if gap[p] < 1.0} == {
        ("vehicle", "xgb"),
        ("spambase", "mlp"),
        ("synthetic", "mlp"),
    }
    # the table's rounding: XGBoost on the synthetic dataset is at the noise
    sx = at[("synthetic", "xgb")]["cosine"]
    assert results.number(sx[0]) == results.number(sx[1]) == "0.97"
    assert abs(gap[("synthetic", "xgb")]) < 0.02
    # below the noise at every point of the curve
    for p in [("iris", "xgb"), ("puma32h", "mlp"), ("puma32h", "xgb")]:
        med = summaries[p]["cosine"][0]
        noise = summaries[p]["cosine_noise"][0]
        assert np.all(med[~np.isnan(med)] < noise[~np.isnan(med)])
    # it grows in most pairs: the last median is above that at 1.5
    grows = 0
    for s in summaries.values():
        med = s["cosine"][0]
        last = med[~np.isnan(med)][-1]
        grows += last > after_min.at_x(s, 1.5)["cosine"][0]
    assert grows >= 12
    assert min(v["cosine"][3] for v in at.values()) >= 6
    rho = {
        x: after_min.at_x(summaries[("puma32h", "xgb")], x)["spearman"]
        for x in (1.25, 1.5, 2.0)
    }
    assert rho[1.25][0] == pytest.approx(0.91, abs=0.005) and rho[1.25][
        1
    ] == pytest.approx(0.88, abs=0.005)
    assert rho[1.25][0] > rho[1.25][1]
    assert rho[1.5][0] == pytest.approx(0.86, abs=0.005)
    assert rho[1.5][1] == pytest.approx(0.88, abs=0.005)
    assert rho[2.0][0] == pytest.approx(0.81, abs=0.005)
    assert rho[2.0][1] == pytest.approx(0.87, abs=0.005)


@real
def test_the_curves_of_the_appendix():
    """Nine pairs end before x = 3, the shortest at 1.75."""
    summaries = after_min.all_summaries(results.load("runs"))
    ends = {}
    for p, s in summaries.items():
        ok = ~np.isnan(s["cosine"][0])
        ends[p] = after_min.GRID[ok][-1]
    assert sum(e < 3.0 - 1e-9 for e in ends.values()) == 9
    assert min(ends.values()) == pytest.approx(1.75)
    assert {p for p, e in ends.items() if e == min(ends.values())} == {
        ("breast_cancer", "mlp"),
        ("synthetic", "mlp"),
    }


@real
def test_just_after_the_minimum_the_angle_is_above_the_noise_in_two_pairs():
    """At 1.25 times the training of the minimum (the first column of the
    table), the angle from the minimum exceeds the noise of the explainer in
    only the two pairs of Adult; the MLP on the synthetic dataset is at it
    (0.83 against 0.83); at least 6 seeds remain in every pair."""
    summaries = after_min.all_summaries(results.load("runs"))
    at = {p: after_min.at_x(s, 1.25) for p, s in summaries.items()}
    assert len(at) == 14
    assert min(v["cosine"][3] for v in at.values()) >= 6
    gap = {p: v["cosine"][0] - v["cosine"][1] for p, v in at.items()}
    above = {p for p, g in gap.items() if g > 0.01}
    assert above == {("adult", "mlp"), ("adult", "xgb")}
    sm = at[("synthetic", "mlp")]["cosine"]
    assert results.number(sm[0]) == results.number(sm[1]) == "0.83"
    # "at most 5.3 degrees" in any pair
    assert max(v["cosine"][0] for v in at.values()) == pytest.approx(5.3, abs=0.05)
