"""Tests of ``eim.thesis.results``: number formatting, the reading, unit and
floor tables, the milestone and norm figures, and the numbers quoted in the
thesis. Tests marked ``real`` read the analysis tables and runs and skip when
they are absent."""

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eim.thesis import paths, results

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and RUNS.exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


def test_number_keeps_two_significant_digits():
    assert results.number(0.0203) == "0.020"
    assert results.number(81.36) == "81"
    assert results.number(1.414) == "1.4"
    assert results.number(0) == "0"
    assert results.number(float("nan")) == "--"


def test_number_writes_small_values_as_powers_of_ten():
    assert results.number(2.4e-5) == "$2.4 \\times 10^{-5}$"


def test_number_and_fixed_write_a_math_minus():
    assert results.number(-0.17) == "$-$0.17"
    assert results.fixed(-0.17) == "$-$0.17"


def test_median_range_ignores_missing_values():
    assert results.median_range([1.0, np.nan, 3.0, 2.0]) == (2.0, 1.0, 3.0, 3)
    med, _, _, n = results.median_range([np.nan])
    assert n == 0 and np.isnan(med)


def test_signal_share_uses_absolute_values():
    v = np.array([[1.0, -1.0, 0.0, 2.0]])
    assert results.signal_share(v, (0, 1)) == pytest.approx([0.5])


def test_top_is_signal_compares_the_sets():
    assert results.top_is_signal(np.array([0.3, 0.5, 0.4, 0.1]), (0, 1, 2))
    assert not results.top_is_signal(np.array([0.3, 0.5, 0.1, 0.4]), (0, 1, 2))


def test_generalized_index_takes_the_first_recorded_point_at_the_accuracy():
    accuracy = {0: 0.5, 50: 0.85, 100: 0.91, 150: 0.89}
    assert results.generalized_index([0, 50, 100, 150], accuracy) == 2
    with pytest.raises(ValueError):
        results.generalized_index([0, 50], accuracy)


def test_global_vectors_averages_absolute_local_attributions():
    local = np.array([[[1.0, -2.0], [-3.0, 2.0]]])  # one point, two rows
    assert results.global_vectors(local).tolist() == [[2.0, 2.0]]
    flat = np.array([[1.0, -2.0]])
    assert results.global_vectors(flat) is flat


def test_floor_series_is_zero_for_identical_explanations():
    v = np.array([[0.1, 0.5, 0.3, 0.2], [0.2, 0.4, 0.3, 0.1]])
    floors = results.floor_series(v, v.copy(), k=2)
    for m in results.MEASURES:
        assert floors[m] == pytest.approx([0.0, 0.0], abs=1e-12)


def _readings() -> pd.DataFrame:
    rows = []
    for seed, (dist, frac) in enumerate([(0.1, 0.9), (0.3, 0.7), (np.nan, np.nan)]):
        for measure in results.MEASURES:
            rows.append(
                {
                    "dataset": "iris",
                    "model": "mlp",
                    "seed": seed,
                    "method": "permutation",
                    "measure": measure,
                    "reference": "final",
                    "milestone": "holdout_min",
                    "distance": dist,
                    "fraction": frac,
                    "in_floors": 2 * dist,
                    "tolerance": dist,
                    "point": 5,
                    "ref_point": 9,
                }
            )
    return pd.DataFrame(rows)


def test_a_point_is_not_compared_with_itself():
    # the minimum at the last point: against the final explanation, the reading
    # is an identity, distance 0 and fraction 1, and it is left out
    base = {"dataset": "iris", "model": "mlp", "method": "permutation"}
    base |= {"measure": "cosine", "reference": "final", "milestone": "holdout_min"}
    readings = pd.DataFrame(
        [
            base | {"seed": 0, "point": 5, "ref_point": 9, "fraction": 0.8},
            base | {"seed": 1, "point": 9, "ref_point": 9, "fraction": 1.0},
        ]
    )
    kept = results.select(readings, "cosine", "final", "holdout_min")
    assert list(kept["seed"]) == [0]
    values = results.per_seed(readings, "cosine", "final", "holdout_min", "fraction")
    assert list(values[("iris", "mlp")]) == [0.8]


def test_milestone_rows_take_medians_over_the_seeds_that_have_a_value():
    rows = results.milestone_rows(_readings())
    iris = next(r for r in rows if r["pair"] == ("iris", "mlp"))
    assert iris["distance"]["cosine"][0] == pytest.approx(0.2)
    assert iris["fraction"]["cosine"][3] == 2
    other = next(r for r in rows if r["pair"] == ("adult", "xgb"))
    assert other["distance"]["cosine"][3] == 0


@real
def test_floor_series_matches_the_floor_of_the_analysis():
    # the floor of a distance to the previous point is the quadratic mean of the
    # floors of the two points
    readings = results.body(results.load("readings"))
    runs = results.load("runs")
    run = runs[(runs["dataset"] == "vehicle") & (runs["model"] == "mlp")].iloc[0]
    d = results.run_dir("vehicle", "mlp", int(run["seed"]))
    e = np.load(d / "explanations.npz")
    floors = results.floor_series(
        e["permutation"],
        np.load(d / "permutation_replicate.npz")["permutation"],
        int(run["jaccard_k"]),
    )
    points = list(e["points"])
    for measure in results.MEASURES:
        row = results.select(readings, measure, "previous", "holdout_min")
        row = row[
            (row["dataset"] == "vehicle")
            & (row["model"] == "mlp")
            & (row["seed"] == run["seed"])
        ].iloc[0]
        t, r = points.index(int(row["point"])), points.index(int(row["ref_point"]))
        f = floors[measure]
        expected = np.sqrt((f[t] ** 2 + f[r] ** 2) / 2)
        assert row["floor"] == pytest.approx(expected, rel=1e-9, abs=1e-15)


@real
def test_parity_permutation_puts_the_top_three_on_the_signal_bits():
    rows = results.parity_rows()
    perm = rows[rows["method"] == "permutation"]
    assert len(perm) == 10 and perm["top"].all()
    assert (perm["share"] > 0.9).all()


@real
def test_every_seed_of_the_tabular_pairs_has_a_size_row():
    sizes = results.size_rows(results.load("runs"))
    assert len(sizes) == 10 * len(results.pairs())
    assert (sizes["norm_ratio"] > 0).all()


def test_truth_band_keeps_only_points_every_seed_recorded():
    truth = pd.DataFrame(
        {
            "dataset": "synthetic",
            "model": "mlp",
            "method": "permutation",
            "seed": [0, 0, 1, 1, 1],
            "point": [0, 1, 0, 1, 7],
            "truth": [0.2, 0.6, 0.4, 0.8, 0.9],
        }
    )
    band = results.truth_band(truth, "synthetic", "mlp")
    assert band.index.tolist() == [0, 1]
    assert band.loc[1].tolist() == pytest.approx([0.7, 0.6, 0.8])


def test_parity_table_counts_seeds_and_names_feature_ablation(tmp_path):
    rows = pd.DataFrame(
        [
            {"seed": s, "method": m, "share": 0.5, "top": s == 0, "share_end": 0.9}
            for s in range(2)
            for m in results.PARITY_METHODS
        ]
    )
    text = results.write_parity_table(rows, tmp_path / "p.tex").read_text()
    assert "Feature ablation & 1 of 2 & 0.50 [0.50, 0.50] & 0.90" in text


def test_reading_table_gives_the_median_the_range_the_noise_and_the_seeds(tmp_path):
    readings, runs = _unit_readings(cosines=(0.04, 0.0, 0.1), floor=0.02, k=4)
    # the minimum of the third seed is at the last point: no reading
    readings.loc[readings["seed"] == 2, "point"] = 9
    path = results.write_reading_table(
        readings,
        runs,
        "final",
        "holdout_min",
        _l2(readings),
        tmp_path / "r.tex",
    )
    text = path.read_text()
    assert "measure & reading & noise & $n$ \\\\" in text
    assert "\\multicolumn{4}{l}{\\textit{Iris, MLP}}" in text
    assert "$\\rho$ & 0.98 [0.96, 1.00] & 0.98 & 2 \\\\" in text
    # the attributes in common out of k, the range without it
    assert "top-$k$ in common & 4 of 4 [3.9, 4] & 4 & 2 \\\\" in text
    assert "angle & 8.1$^\\circ$ [0.0, 16.3] & 11.5$^\\circ$ & 2 \\\\" in text
    assert "rel.\\ L2 & 2.0\\% [0.0, 4.0] & 2.0\\% & 2 \\\\" in text
    # a pair without seeds keeps its rows, with dashes
    assert "$\\rho$ & -- & -- & 0 \\\\" in text
    # a label row for each of the 14 pairs and a row for each reading
    assert text.count("\\multicolumn") == len(results.pairs())
    assert text.count("\\\\") == 1 + len(results.pairs()) * (1 + 4)


def test_reading_table_has_no_noise_for_the_l2_without_it(tmp_path):
    readings, runs = _unit_readings(cosines=(0.04, 0.04))
    path = results.write_reading_table(
        readings, runs, "final", "holdout_min", path=tmp_path / "r.tex"
    )
    assert "rel.\\ L2 & 4.0\\% [4.0, 4.0] & -- & 2" in path.read_text()


def _drawn_medians(fig) -> dict:
    """The median ticks of a milestone figure, by measure, series and pair."""
    out = {}
    for ax, measure in zip(fig.axes, results.MEASURES, strict=True):
        for line in ax.lines:
            gid = line.get_gid() or ""
            if gid.startswith("median:"):
                _, key, dataset, model = gid.split(":")
                x = float(line.get_xdata()[0])
                low, high = ax.get_xlim()
                assert low <= x <= high, gid  # drawn, not off the axis
                # on the row of its pair: the series offsets are under half a row
                row = results.pairs().index((dataset, model))
                assert round(float(np.mean(line.get_ydata()))) == row, gid
                out[(measure, key, dataset, model)] = x
    return out


def test_counted_marks_a_median_over_fewer_than_ten_seeds():
    assert results.counted("0.20", 3) == "0.20\\textsubscript{3}"
    assert results.counted("0.20", results.SEEDS) == "0.20"
    assert results.counted("--", 0) == "--"


def _floors() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": d,
                "model": m,
                "seed": seed,
                "measure": measure,
                "start": 0.1,
                "end": 0.2,
            }
            for d, m in results.pairs()
            for seed in range(2)
            for measure in results.MEASURES
        ]
    )


def _sizes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dataset": d,
                "model": m,
                "seed": seed,
                "after_min": 0.1 + 0.2 * seed,
                "norm_ratio": 1.0 + seed,
                "loss_ratio": 1.5,
            }
            for d, m in results.pairs()
            for seed in range(2)
        ]
    )


def test_models_table_gives_the_range_across_seeds(tmp_path):
    text = results.write_models_table(_sizes(), tmp_path / "m.tex").read_text()
    assert "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}" in text
    # under each median, the smallest and the largest seed
    assert "Iris & 0.20 & 0.20 & 1.50 & 1.50 & 1.50 & 1.50 \\\\" in text
    assert "{\\scriptsize [0.10, 0.30]}" in text
    assert "{\\scriptsize [1.00, 2.00]}" in text
    assert text.count("\\\\") == 2 + 2 * len(results.DATASETS)


def _drawn_counts(fig) -> dict:
    """The seed counts written at the right of the rows, by measure and pair."""
    out = {}
    for ax, measure in zip(fig.axes, results.MEASURES, strict=True):
        for t in ax.texts:
            gid = t.get_gid() or ""
            if gid.startswith("count:"):
                _, dataset, model = gid.split(":")
                out[(measure, dataset, model)] = t.get_text()
    return out


def test_equal_values_are_drawn_apart_on_their_row():
    fig, ax = plt.subplots()
    results._dots(ax, np.array([0.0, 0.0, 0.0, 1.0]), 2.0, "final", None)
    ys = ax.collections[0].get_offsets()[:, 1]
    plt.close(fig)
    assert len(set(np.round(ys[:3], 9))) == 3
    assert ys[3] == 2.0
    assert np.all(np.abs(ys - 2.0) <= results.TIE_SPREAD + 1e-12)


def test_the_appendix_has_four_reading_tables():
    assert results.READING_TABLES == (
        ("final", "holdout_min"),
        ("final", "patience"),
        ("final", "gl2"),
        ("previous", "holdout_min"),
    )


@real
def test_the_cells_of_the_milestone_table_with_fewer_than_ten_seeds():
    rows = results.milestone_rows(results.load("readings"))
    short = [
        (row["pair"], m)
        for row in rows
        for m in results.MEASURES
        if row["fraction"][m][3] < results.SEEDS
    ]
    assert len(short) == 24
    # the four minima at the last point are not compared with themselves, so
    # their pairs have nine seeds in every measure
    distance = {
        row["pair"]: row["distance"][m][3]
        for row in rows
        for m in results.MEASURES
        if row["distance"][m][3] < results.SEEDS
    }
    assert distance == {
        ("iris", "mlp"): 9,
        ("breast_cancer", "mlp"): 9,
        ("breast_cancer", "xgb"): 9,
        ("synthetic", "mlp"): 9,
    }


@real
def test_the_numbers_of_chapter_8_without_the_self_comparisons():
    readings = results.load("readings")
    rows = {r["pair"]: r for r in results.milestone_rows(readings)}
    cosine = {p: r["distance"]["cosine"][0] for p, r in rows.items()}
    top = max(cosine, key=cosine.get)
    assert top == ("breast_cancer", "mlp") and round(cosine[top], 3) == 0.035
    four = [("iris", "mlp"), ("vehicle", "mlp"), ("spambase", "mlp"), ("adult", "mlp")]
    assert min(rows[p]["fraction"]["cosine"][0] for p in four) >= 0.97
    l2 = [rows[p]["fraction"]["relative_l2"][0] for p in four]
    assert (round(min(l2), 2), round(max(l2), 2)) == (0.54, 0.64)
    iris = next(
        r
        for r in results.reading_rows(readings, "final", "holdout_min")
        if r["pair"] == ("iris", "mlp") and r["measure"] == "cosine"
    )
    assert (round(iris["in_floors"][1], 3), round(iris["in_floors"][2])) == (0.065, 92)


@pytest.fixture(scope="module")
def numbers():
    readings, runs, truth = (results.load(n) for n in ("readings", "runs", "truth"))
    return results.text_numbers(
        readings,
        runs,
        truth,
        results.floor_rows(runs),
        results.size_rows(runs),
        None,
        results.accuracy_band(),
    )


@real
def test_the_numbers_quoted_in_the_results_chapter(numbers):
    # each assertion is a number written in the thesis
    pair, value = numbers["previous_max"]
    assert pair == (("adult", "mlp"), "cosine") and round(value, 1) == 2.5
    assert round(numbers["previous_max_elsewhere"], 2) == 0.69
    assert [round(x, 2) for x in numbers["final_floors_cosine"]] == [0.32, 81.36]
    assert [round(x, 2) for x in numbers["final_floors_relative_l2"]] == [0.58, 13.64]
    assert numbers["patience_point_before_min"] == (69, 139)
    assert numbers["gl2_point_before_min"] == (40, 134)
    assert numbers["patience_point_not_fired"] == 1
    assert numbers["gl2_point_not_fired"] == 6
    assert round(numbers["after_min_median"], 2) == 0.62
    assert numbers["min_at_last"] == 4
    assert round(numbers["tolerance_over_distance_cosine"], 2) == 0.98
    assert round(numbers["tolerance_over_distance_relative_l2"], 2) == 0.98
    assert round(numbers["previous_tolerance_floors_cosine"], 2) == 0.09
    assert round(numbers["previous_tolerance_floors_relative_l2"], 2) == 0.36
    assert numbers["zero_floor_end"] == {
        "spearman": 18,
        "cosine": 0,
        "relative_l2": 0,
        "jaccard": 70,
    }
    assert numbers["zero_floor_start"]["jaccard"] == 82
    assert numbers["zero_floor_start"]["spearman"] == 28
    low, high = numbers["synthetic_share_at_milestones"]
    assert (round(low, 3), round(high, 3)) == (0.985, 0.997)
    assert [round(x, 2) for x in numbers["parity_1000"]] == [0.74, 0.60]
    assert [round(x, 2) for x in numbers["parity_2000"]] == [0.94, 0.82]


@real
def test_the_numbers_of_the_revised_results_chapter(numbers):
    others = [round(x, 2) for x in numbers["parity_1000_others"]]
    assert others == [0.08, 0.13]
    spacing, change = numbers["spacing_jump_iris"]
    assert (round(spacing, 1), round(change)) == (16.7, 233)
    spacing, change = numbers["spacing_jump_vehicle"]
    assert (round(spacing, 1), round(change, 1)) == (7.3, 12.5)
    corr, positive, pairs = numbers["final_vs_budget_left_relative_l2"]
    assert (round(corr, 2), positive, pairs) == (0.92, 14, 14)
    corr, positive, pairs = numbers["final_vs_budget_left_cosine"]
    assert (round(corr, 2), positive, pairs) == (0.74, 13, 14)
    corr, error = numbers["mlp_l2_fraction_vs_norm"]
    assert (round(corr, 2), round(error, 3)) == (0.97, 0.013)
    assert numbers["previous_below_final"] == (332, 57, 392)
    previous, final = numbers["puma_plateau_epoch_20"]
    assert (round(previous, 2), round(final, 2)) == (0.07, 0.20)
    assert numbers["puma_gl2_on_plateau"] == 7
    assert numbers["inserted_minimum_shorter"] == (50, 132)


@real
def test_the_norm_grows_on_every_method_of_the_mlp_and_on_the_others_of_xgboost():
    runs = results.load("runs")
    mlp = results.norm_ratios(runs, "mlp", results.PARITY_METHODS)
    five = mlp.drop(index=["synthetic", "puma32h"])
    assert round(five.min().min(), 2) == 1.13 and round(five.max().max(), 2) == 2.48
    xgb = results.norm_ratios(
        runs, "xgb", ["tree_shap", "kernel_shap", "lime", "occlusion"]
    ).drop(index=["puma32h"])
    assert round(xgb.min().min(), 2) == 1.12 and round(xgb.max().max(), 2) == 1.57


@real
def test_the_numbers_of_the_sentences_corrected_after_the_review(numbers):
    # the guided run: in the cosine, the tolerance after the minimum is 3.6
    # times the distance at the minimum; in the relative L2 distance, about it
    ratios = numbers["iris_tolerance_over_distance"]
    assert round(ratios["cosine"], 1) == 3.6
    assert round(ratios["relative_l2"], 2) == 1.00
    # against the previous point at the minimum, cosine, in floors
    kernel = dict(numbers["previous_cosine_floors"]["kernel_shap"])
    assert round(kernel.pop(("adult", "mlp"))) == 7238
    assert len(kernel) == 11  # on Iris, KernelSHAP is exact and has no floor
    assert (round(min(kernel.values()), 1), round(max(kernel.values()))) == (1.5, 57)
    lime = numbers["previous_cosine_floors"]["lime"]
    assert len(lime) == 14
    assert (round(min(lime.values()), 3), round(max(lime.values()))) == (0.009, 25)


@real
def test_permutation_importance_on_xgboost_against_the_other_methods():
    runs = results.load("runs")
    others = ["tree_shap", "kernel_shap", "lime", "occlusion"]
    xgb = results.norm_ratios(runs, "xgb", ["permutation", *others])
    perm, rest = xgb["permutation"], xgb[others]
    four = ["breast_cancer", "iris", "spambase", "vehicle"]

    def span(values) -> tuple[float, float]:
        return round(float(np.min(values)), 2), round(float(np.max(values)), 2)

    # on four datasets permutation importance stays near 1 while the others grow
    assert span(perm[four]) == (0.91, 1.01)
    assert span(rest.loc[four]) == (1.13, 1.36)
    # on Adult and the synthetic dataset it grows too
    assert round(perm["adult"], 2) == 1.17 and span(rest.loc["adult"]) == (1.12, 1.57)
    assert round(perm["synthetic"], 2) == 1.32
    assert span(rest.loc["synthetic"]) == (1.35, 1.43)
    # on Puma32H every method stays near 1.01
    assert span(xgb.loc["puma32h"]) == (1.01, 1.01)


def _truth_tables():
    rows = []
    for dataset, points in (("synthetic", (0, 1, 10)), ("sparse_parity", (0, 50, 100))):
        for method in results.TRUTH_METHODS:
            for seed in range(3):
                for k, point in enumerate(points):
                    rows.append((dataset, "mlp", seed, method, point, 0.1 * (k + seed)))
    truth = pd.DataFrame(
        rows, columns=["dataset", "model", "seed", "method", "point", "truth"]
    )
    accuracy = pd.DataFrame(
        {"median": [0.5, 0.6, 0.9], "low": [0.45, 0.5, 0.8], "high": [0.55, 0.7, 1.0]},
        index=[0, 50, 100],
    )
    return truth, accuracy


def test_the_accuracy_of_sparse_parity_has_its_own_panel_above_the_share():
    truth, accuracy = _truth_tables()
    fig = results.figure_truth(truth, accuracy)
    titles = {ax.get_title(loc="left"): ax for ax in fig.axes}
    assert list(titles) == [
        "(a) synthetic, MLP",
        "(b) sparse parity, validation accuracy",
        "(c) sparse parity, share",
    ]
    acc = titles["(b) sparse parity, validation accuracy"]
    share = titles["(c) sparse parity, share"]
    # the median and the band of the seeds, on the epoch axis of the share
    median = next(line for line in acc.get_lines() if line.get_gid() == "accuracy")
    assert list(median.get_ydata()) == [0.5, 0.6, 0.9]
    band = next(c for c in acc.collections if c.get_gid() == "accuracy:seeds")
    ys = band.get_paths()[0].vertices[:, 1]
    assert ys.min() == pytest.approx(0.45) and ys.max() == pytest.approx(1.0)
    assert acc.get_shared_x_axes().joined(acc, share)
    assert acc.get_position().y0 > share.get_position().y0
    # the accuracy is not drawn on the axes of shares
    for ax in (share, titles["(a) synthetic, MLP"]):
        assert all(line.get_gid() != "accuracy" for line in ax.get_lines())
    plt.close(fig)


# --- each measure in its own unit ------------------------------------------------


def test_own_unit_converts_each_distance():
    assert results.own_unit("spearman", 0.04, 4) == pytest.approx(0.96)
    cos30 = 1 - np.cos(np.radians(30))
    assert results.own_unit("cosine", cos30, 4) == pytest.approx(30.0)
    assert results.own_unit("relative_l2", 0.4, 4) == pytest.approx(40.0)
    # 3 of 4 in common: J = 3 / 5
    assert results.own_unit("jaccard", 1 - 3 / 5, 4) == pytest.approx(3.0)
    assert results.own_unit("jaccard", 0.0, 4) == pytest.approx(4.0)
    assert results.own_unit("cosine", 0.0, 4) == 0.0
    assert np.isnan(results.own_unit("spearman", np.nan, 4))
    np.testing.assert_allclose(
        results.own_unit("relative_l2", np.array([0.1, 0.2]), 2), [10.0, 20.0]
    )


def test_a_signed_zero_of_the_cosine_distance_is_no_angle():
    assert results.own_unit("cosine", -1e-17, 4) == 0.0


def _unit_readings(cosines=(0.0, 0.08), floor=0.02, k=2) -> tuple:
    """Readings of Iris with the MLP on as many seeds as ``cosines``, every
    measure at the given distance and floor, and the runs with their k."""
    rows, runs = [], []
    for seed, d in enumerate(cosines):
        runs.append({"dataset": "iris", "model": "mlp", "seed": seed, "jaccard_k": k})
        for measure in results.MEASURES:
            rows.append(
                {
                    "dataset": "iris",
                    "model": "mlp",
                    "seed": seed,
                    "method": "permutation",
                    "measure": measure,
                    "reference": "final",
                    "milestone": "holdout_min",
                    "distance": d,
                    "floor": floor,
                    "point": 5,
                    "ref_point": 9,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(runs)


def _l2(readings: pd.DataFrame) -> pd.DataFrame:
    """The L2 noise of each seed of ``_unit_readings``: its floor in percent."""
    s = readings[readings["measure"] == "relative_l2"]
    return s[["dataset", "model", "seed"]].assign(noise=100 * s["floor"].to_numpy())


def test_unit_rows_convert_each_seed_and_its_noise():
    readings, runs = _unit_readings()
    rows = results.unit_rows(readings, runs)
    assert len(rows) == 2 * len(results.READINGS)
    cos = rows[rows["measure"] == "cosine"].sort_values("seed")
    assert cos["value"].tolist() == pytest.approx(
        [0.0, results.own_unit("cosine", 0.08, 2)]
    )
    assert cos["noise"].tolist() == pytest.approx(
        [results.own_unit("cosine", 0.02, 2)] * 2
    )
    assert set(rows["k"]) == {2}


def test_unit_rows_leave_out_the_minimum_at_the_last_point():
    readings, runs = _unit_readings()
    readings.loc[readings["seed"] == 1, "point"] = 9
    rows = results.unit_rows(readings, runs)
    assert set(rows["seed"]) == {0}


def test_the_median_is_taken_after_the_conversion():
    # two seeds: the median angle is the mean of the two angles, not the angle
    # of the mean distance
    readings, runs = _unit_readings(cosines=(0.0, 0.08))
    med = results.unit_medians(results.unit_rows(readings, runs))
    angle = med.loc[("iris", "mlp", "cosine"), "value"]
    assert angle == pytest.approx(results.own_unit("cosine", 0.08, 2) / 2)
    assert angle != pytest.approx(results.own_unit("cosine", 0.04, 2))
    assert med.loc[("iris", "mlp", "cosine"), "n"] == 2


def test_within_noise_follows_the_direction_of_each_reading():
    # rho and the attributes in common are higher for closer explanations
    assert results.within_noise("spearman", 0.95, 0.9)
    assert not results.within_noise("spearman", 0.85, 0.9)
    assert results.within_noise("jaccard", 4.0, 4.0)
    assert not results.within_noise("jaccard", 3.0, 3.5)
    # the angle and the relative L2 are lower
    assert results.within_noise("cosine", 1.0, 2.0)
    assert not results.within_noise("relative_l2", 40.0, 2.0)


def test_noise_counts_count_the_pairs_whose_median_is_within_the_band():
    readings, runs = _unit_readings(cosines=(0.01, 0.01), floor=0.02)
    counts = results.noise_counts(
        results.unit_rows(readings, runs, l2_noise=_l2(readings))
    )
    assert counts["cosine"] == (1, 1)
    readings, runs = _unit_readings(cosines=(0.05, 0.05), floor=0.02)
    counts = results.noise_counts(
        results.unit_rows(readings, runs, l2_noise=_l2(readings))
    )
    assert counts["relative_l2"] == (0, 1)


def _noise_rows(noises, value, measure="cosine", pair=("iris", "mlp")) -> pd.DataFrame:
    """Unit rows of one pair and one measure: every seed at the same value, each
    with its own noise."""
    return pd.DataFrame(
        {
            "dataset": pair[0],
            "model": pair[1],
            "seed": range(len(noises)),
            "measure": measure,
            "k": 4,
            "value": value,
            "noise": noises,
        }
    )


def test_noise_counts_with_a_quantile_take_the_stricter_end_of_the_noise():
    # the distances: the median noise is 3 and the 0.95 quantile 8.8, a wider
    # band, so a value of 5 is outside the median band and inside the other
    d = _noise_rows([1.0, 2.0, 3.0, 4.0, 10.0], 5.0)
    assert results.noise_counts(d)["cosine"] == (0, 1)
    assert results.noise_counts(d, quantile=0.95)["cosine"] == (1, 1)
    # rho: the median noise is 0.5 and the 0.05 quantile 0.18, a wider band too
    r = _noise_rows([0.9, 0.7, 0.5, 0.3, 0.1], 0.3, "spearman")
    assert results.noise_counts(r)["spearman"] == (0, 1)
    assert results.noise_counts(r, quantile=0.95)["spearman"] == (1, 1)
    # the default is the median
    assert results.noise_counts(d, quantile=None) == results.noise_counts(d)


def test_seed_shares_count_the_seeds_beyond_their_own_noise():
    d = _noise_rows([1.0, 2.0, 3.0, 4.0], 2.5)  # beyond the noise of two seeds
    s = _noise_rows([0.9, 0.5, 0.2, np.nan], 0.4, "spearman")  # a seed without noise
    out = results.seed_shares(pd.concat([d, s]))
    assert out["cosine"] == (0.5, 2, 4)
    # rho 0.4 is beyond (below) the noise 0.9 and 0.5 and within 0.2
    assert out["spearman"] == (pytest.approx(2 / 3), 2, 3)
    assert set(out) == set(results.READINGS)


def _scale_units(angle: float, l2: float, noise: float = 1.0) -> pd.DataFrame:
    rows = []
    for measure, value in (("cosine", angle), ("relative_l2", l2)):
        rows.append(
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": 0,
                "measure": measure,
                "k": 2,
                "value": value,
                "noise": noise,
            }
        )
    return pd.DataFrame(rows)


def _scale_sizes(ratio: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"dataset": "iris", "model": "mlp", "seed": 0, "norm_ratio": [ratio]}
    )


def test_scale_seed_rows_rebuild_the_l2_distance_from_the_angle_and_the_norm():
    # a vector that did not turn and has half the final norm: |1 - 2| = 100%
    rows = results.scale_seed_rows(_scale_units(0.0, 100.0), _scale_sizes(0.5))
    assert rows["rescaling"].iloc[0] == pytest.approx(100.0)
    assert rows["rebuilt"].iloc[0] == pytest.approx(100.0)
    # a right angle at the same norm: sqrt(2) = 141%
    rows = results.scale_seed_rows(
        _scale_units(90.0, 100 * np.sqrt(2)), _scale_sizes(1.0)
    )
    assert rows["rescaling"].iloc[0] == pytest.approx(0.0)
    assert rows["rebuilt"].iloc[0] == pytest.approx(100 * np.sqrt(2))
    assert rows["l2"].iloc[0] == pytest.approx(100 * np.sqrt(2))


def test_scale_medians_take_the_median_over_the_seeds_with_a_reading():
    units = pd.concat(
        [
            _scale_units(0.0, 100.0).assign(seed=0),
            _scale_units(0.0, 50.0).assign(seed=1),
        ]
    )
    sizes = pd.concat([_scale_sizes(0.5), _scale_sizes(2.0).assign(seed=1)])
    out = results.scale_medians(results.scale_seed_rows(units, sizes))
    row = out.loc[("iris", "mlp")]
    assert row["l2"] == pytest.approx(75.0)
    assert row["rescaling"] == pytest.approx(75.0)  # 100 and 50
    assert row["norm_ratio"] == pytest.approx(1.25)
    assert row["n"] == 2


def test_reading_cells_write_each_unit():
    assert results.reading_cell("spearman", 0.9649, 4) == "0.96"
    assert results.reading_cell("jaccard", 3.0, 4) == "3 of 4"
    assert results.reading_cell("jaccard", 13.5, 15) == "13.5 of 15"
    assert results.reading_cell("cosine", 11.452, 4) == "11.5$^\\circ$"
    assert results.reading_cell("cosine", 0.191, 4) == "0.2$^\\circ$"
    assert results.reading_cell("relative_l2", 39.87, 4) == "40\\%"
    assert results.reading_cell("relative_l2", 1.837, 4) == "1.8\\%"
    assert results.reading_cell("relative_l2", 9.9957, 4) == "10\\%"
    assert results.reading_cell("cosine", np.nan, 4) == "--"


def test_milestone_table_reads_each_measure_in_its_own_unit(tmp_path):
    readings, runs = _unit_readings(cosines=(0.0, 0.08))
    path = results.write_milestone_table(readings, runs, tmp_path / "t.tex")
    text = path.read_text()
    assert text.count("\\\\") == 1 + len(results.pairs())
    assert "dataset & model & $\\rho$ & top-$k$ in common & angle & rel.\\ L2" in text
    assert "fraction" not in text and "floor" not in text
    # two seeds of ten: a mark on the pair, no count in the cells; a pair
    # without seeds keeps its dashes
    assert "Iris & MLP$^{*}$ & 0.96 & 2 of 2 &" in text
    assert "\\textsubscript" not in text
    assert " & XGBoost & -- & -- & -- & -- & -- \\\\" in text


def test_milestone_table_has_no_count_when_every_seed_has_a_reading(tmp_path):
    readings, runs = _unit_readings(cosines=(0.04,) * results.SEEDS)
    text = results.write_milestone_table(readings, runs, tmp_path / "t.tex")
    assert "\\textsubscript" not in text.read_text()
    assert "$^{*}$" not in text.read_text()


def _drawn(fig, prefix: str) -> dict:
    """The lines or patches of the readings figure named ``prefix:...``, by
    reading and pair, with their x data."""
    out = {}
    for ax, measure in zip(fig.axes, results.READINGS, strict=True):
        for artist in [*ax.lines, *ax.patches]:
            gid = artist.get_gid() or ""
            if gid.startswith(prefix + ":"):
                _, dataset, model = gid.split(":")
                out[(measure, dataset, model)] = artist
    return out


def test_the_readings_figure_marks_the_median_and_the_noise():
    readings, runs = _unit_readings(cosines=(0.0, 0.08), floor=0.02)
    rows = results.unit_rows(readings, runs, l2_noise=_l2(readings))
    med = results.unit_medians(rows)
    fig = results.figure_readings(rows)
    assert len(fig.axes) == 4
    medians = _drawn(fig, "median")
    bands = _drawn(fig, "noise")
    for measure in results.READINGS:
        key = ("iris", "mlp", measure)
        tick = medians[(measure, "iris", "mlp")]
        value, edge = med.loc[key, "value"], med.loc[key, "noise"]
        if measure == "jaccard":
            # drawn as the attributes swapped, k minus those in common
            value, edge = 2 - value, 2 - edge
        assert tick.get_xdata()[0] == pytest.approx(value)
        band = bands[(measure, "iris", "mlp")].get_bbox()
        # the band runs from perfect agreement to the noise
        perfect = results.PERFECT.get(measure, 0.0)
        ends = sorted((band.x0, band.x1))
        assert ends == pytest.approx(sorted((perfect, edge)))
    # one dot per seed on the row of the pair
    dots = fig.axes[2].collections[0].get_offsets()
    assert len(dots) == 2 and np.all(np.abs(dots[:, 1]) < 0.5)
    plt.close(fig)


def test_the_readings_figure_puts_perfect_agreement_at_the_left():
    readings, runs = _unit_readings(cosines=(0.0, 0.08), floor=0.02)
    rows = results.unit_rows(readings, runs, l2_noise=_l2(readings))
    fig = results.figure_readings(rows)
    rho = fig.axes[0]
    assert rho.xaxis_inverted() and rho.get_xlim()[0] == pytest.approx(1.02)
    assert rho.get_xlim()[1] < 1.0
    # every panel says which way the explanations grow apart, under its label
    for ax in fig.axes:
        lines = ax.get_xlabel().split("\n")
        assert lines[-1] == results.direction_cue("the final")
    plt.close(fig)


def test_the_readings_figure_draws_the_attributes_swapped():
    readings, runs = _unit_readings(cosines=(0.0, 0.08), floor=0.02)
    rows = results.unit_rows(readings, runs, l2_noise=_l2(readings))
    fig = results.figure_readings(rows)
    ax = fig.axes[1]
    shared = rows[rows["measure"] == "jaccard"].sort_values("seed")["value"]
    dots = ax.collections[0].get_offsets()[:, 0]
    assert dots.tolist() == pytest.approx((2 - shared).tolist())
    assert ax.get_xlabel().startswith("top-$k$ attributes swapped")
    # perfect agreement is at the left, with room for the dots at zero
    assert ax.get_xlim()[0] < 0 and not ax.xaxis_inverted()
    # the axis ends one past the most swapped dot or band, not at k
    most = max(
        (2 - shared).max(), (2 - rows[rows["measure"] == "jaccard"]["noise"]).max()
    )
    assert ax.get_xlim()[1] == pytest.approx(most + 1.0)
    # no tick at k: the only lines are the medians
    assert all((ln.get_gid() or "").startswith("median:") for ln in ax.lines)
    # the k of the pair is written at the right end of its row, in grey
    assert [t.get_text() for t in ax.texts] == ["k = 2"]
    plt.close(fig)


def test_the_panel_titles_count_the_pairs_above_the_noise_floor():
    readings, runs = _unit_readings(cosines=(0.0, 0.08), floor=0.02)
    rows = results.unit_rows(readings, runs, l2_noise=_l2(readings))
    counts = results.noise_counts(rows)
    fig = results.figure_readings(rows)
    for i, (ax, measure) in enumerate(zip(fig.axes, results.READINGS, strict=True)):
        inside, total = counts[measure]
        title = ax.get_title(loc="left")
        assert title.startswith(f"({chr(97 + i)}) {results.READING_TITLES[measure]}\n")
        assert title.endswith(f"above the noise floor: {total - inside} of {total}")
    plt.close(fig)


def test_the_median_tick_is_outlined_in_white():
    readings, runs = _unit_readings(cosines=(0.0, 0.08), floor=0.02)
    rows = results.unit_rows(readings, runs, l2_noise=_l2(readings))
    fig = results.figure_readings(rows)
    tick = _drawn(fig, "median")[("cosine", "iris", "mlp")]
    assert any(
        getattr(e, "_gc", {}).get("foreground") == "white"
        for e in tick.get_path_effects()
    )
    # taller than the spread of the dots
    y = tick.get_ydata()
    assert y[1] - y[0] > 2 * results.TIE_SPREAD
    plt.close(fig)


@real
def test_the_main_figure_counts_the_pairs_above_the_noise_band(units):
    fig = results.figure_readings(units)
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    plt.close(fig)
    outside = [int(t.split(": ")[1].split(" of ")[0]) for t in titles]
    assert outside == [5, 5, 9, 11]
    assert all(t.endswith(" of 14") for t in titles)


@real
def test_the_jaccard_k_is_a_quarter_of_the_attributes_rounded_up_at_least_two():
    from eim.thesis import measures

    runs = results.load("runs")
    runs = runs[runs["dataset"].isin(results.DATASETS)]
    for _, run in runs.iterrows():
        d = results.run_dir(run["dataset"], run["model"], int(run["seed"]))
        p = np.load(d / "explanations.npz")[results.METHOD].shape[1]
        assert run["jaccard_k"] == measures.jaccard_k(p), run["dataset"]


@pytest.fixture(scope="module")
def units():
    runs = results.load("runs")
    return results.unit_rows(
        results.load("readings"), runs, l2_noise=results.l2_noise_rows(runs)
    )


@real
def test_the_cells_of_the_main_table(units):
    med = results.unit_medians(units)

    def cells(d, m):
        return [
            results.reading_cell(
                r, med.loc[(d, m, r), "value"], med.loc[(d, m, r), "k"]
            )
            for r in results.READINGS
        ]

    assert cells("adult", "mlp") == ["0.96", "3 of 4", "11.5$^\\circ$", "40\\%"]
    assert cells("iris", "xgb") == ["1.00", "2 of 2", "1.7$^\\circ$", "9.1\\%"]
    assert cells("puma32h", "mlp") == ["0.78", "6 of 8", "0.4$^\\circ$", "1.8\\%"]
    assert cells("spambase", "mlp")[1] == "13.5 of 15"
    # the four minima at the last point have no reading: nine seeds
    short = med[med["n"] < results.SEEDS].reset_index()
    assert set(zip(short["dataset"], short["model"], strict=True)) == {
        ("iris", "mlp"),
        ("breast_cancer", "mlp"),
        ("breast_cancer", "xgb"),
        ("synthetic", "mlp"),
    }
    assert set(short["n"]) == {9}


@real
def test_the_noise_of_the_explainer_against_the_reading_of_each_seed(units):
    # the noise of a seed is its floor in the analysis, converted
    readings = results.body(results.load("readings"))
    s = results.select(readings, "spearman", "final", "holdout_min")
    row = s[(s["dataset"] == "adult") & (s["model"] == "mlp") & (s["seed"] == 0)]
    u = units[
        (units["dataset"] == "adult")
        & (units["model"] == "mlp")
        & (units["seed"] == 0)
        & (units["measure"] == "spearman")
    ]
    assert u["noise"].iloc[0] == pytest.approx(1 - row["floor"].iloc[0])


@real
def test_the_pairs_whose_median_is_within_the_noise_of_the_explainer(units):
    assert results.noise_counts(units) == {
        "spearman": (9, 14),
        "jaccard": (9, 14),
        "cosine": (5, 14),
        "relative_l2": (3, 14),
    }


@real
def test_the_pairs_above_the_95th_percentile_of_the_noise_floor(units):
    # inside the band of the 95th percentile of the noise over the seeds
    counts = results.noise_counts(units, quantile=0.95)
    assert counts == {
        "spearman": (11, 14),
        "jaccard": (12, 14),
        "cosine": (9, 14),
        "relative_l2": (5, 14),
    }
    above = {m: total - inside for m, (inside, total) in counts.items()}
    assert above == {"spearman": 3, "jaccard": 2, "cosine": 5, "relative_l2": 9}


@real
def test_the_share_of_the_seeds_beyond_their_own_noise(units):
    shares = results.seed_shares(units)
    assert {m: (k, n) for m, (_, k, n) in shares.items()} == {
        "spearman": (70, 136),
        "jaccard": (46, 136),
        "cosine": (85, 136),
        "relative_l2": (104, 136),
    }
    assert shares["spearman"][0] == pytest.approx(70 / 136)
    assert shares["relative_l2"][0] == pytest.approx(104 / 136)


@real
def test_the_l2_distance_is_the_angle_and_the_growth_of_the_norm_on_every_seed():
    runs = results.load("runs")
    rows = results.scale_seed_rows(
        results.unit_rows(results.load("readings"), runs), results.size_rows(runs)
    )
    assert len(rows) == 136  # the four minima at the last point have no reading
    assert np.allclose(rows["rebuilt"], rows["l2"], rtol=1e-6, atol=1e-6)


@real
def test_the_growth_of_the_norm_in_the_relative_l2_distance_of_each_pair():
    runs = results.load("runs")
    out = results.scale_rows(results.load("readings"), runs)
    # the relative L2 distance, that of pure rescaling and the norm ratio
    expected = {
        ("adult", "mlp"): (39.8724, 35.9201, 1.5613),
        ("adult", "xgb"): (16.6578, 14.2452, 1.1662),
        ("breast_cancer", "mlp"): (42.6956, 37.2843, 1.5945),
        ("breast_cancer", "xgb"): (26.4135, 3.6319, 1.0243),
        ("iris", "mlp"): (34.3917, 32.4356, 1.4801),
        ("iris", "xgb"): (9.0693, 8.5230, 1.0102),
        ("puma32h", "mlp"): (1.8368, 1.6409, 1.0167),
        ("puma32h", "xgb"): (0.6333, 0.5677, 1.0057),
        ("spambase", "mlp"): (45.3995, 41.4118, 1.7191),
        ("spambase", "xgb"): (24.9743, 9.4778, 0.9136),
        ("synthetic", "mlp"): (12.3580, 12.0825, 1.1374),
        ("synthetic", "xgb"): (24.3387, 24.2815, 1.3212),
        ("vehicle", "mlp"): (43.3415, 42.2860, 1.7328),
        ("vehicle", "xgb"): (23.1327, 4.6869, 0.9552),
    }
    assert set(out.index) == set(expected)
    for pair, (l2, rescaling, ratio) in expected.items():
        row = out.loc[pair]
        assert row["l2"] == pytest.approx(l2, abs=5e-5), pair
        assert row["rescaling"] == pytest.approx(rescaling, abs=5e-5), pair
        assert row["norm_ratio"] == pytest.approx(ratio, abs=5e-5), pair


def test_the_median_of_the_attributes_in_common_is_taken_after_the_conversion():
    # k = 4: 4 of 4 (d = 0) and 2 of 4 (J = 1/3, d = 2/3); the median is 3, and
    # converting the median distance 1/3 would give 2.5 + 1/2 = 3.2
    readings, runs = _unit_readings(cosines=(0.0, 2 / 3), k=4)
    med = results.unit_medians(results.unit_rows(readings, runs))
    assert med.loc[("iris", "mlp", "jaccard"), "value"] == pytest.approx(3.0)
    assert results.own_unit("jaccard", 1 / 3, 4) == pytest.approx(3.2)


def test_noise_counts_read_rho_and_the_attributes_in_common_upwards():
    # seeds of unequal distance, the median below the noise distance: within the
    # band in every reading
    readings, runs = _unit_readings(cosines=(0.0, 0.02), floor=0.05, k=4)
    counts = results.noise_counts(
        results.unit_rows(readings, runs, l2_noise=_l2(readings))
    )
    assert counts == {m: (1, 1) for m in results.READINGS}
    readings, runs = _unit_readings(cosines=(0.1, 0.3), floor=0.05, k=4)
    counts = results.noise_counts(
        results.unit_rows(readings, runs, l2_noise=_l2(readings))
    )
    assert counts == {m: (0, 1) for m in results.READINGS}


def test_noise_counts_leave_out_a_pair_without_noise():
    readings, runs = _unit_readings(floor=np.nan)
    counts = results.noise_counts(results.unit_rows(readings, runs))
    assert counts["cosine"] == (0, 0)


def test_the_l2_noise_is_a_percentage_of_the_final_norm():
    # replicates 0.1 and 0.2 away; the final vector has norm 2, the vector at
    # the minimum norm 1: the quadratic mean of 0.1 and 0.2 over 2
    a_t, b_t = np.array([1.0, 0.0]), np.array([1.0, 0.1])
    a_r, b_r = np.array([0.0, 2.0]), np.array([0.2, 2.0])
    expected = 100 * np.sqrt((0.1**2 + 0.2**2) / 2) / 2
    assert results.l2_noise(a_t, b_t, a_r, b_r) == pytest.approx(expected)


def test_unit_rows_take_the_l2_noise_when_given():
    readings, runs = _unit_readings()
    noise = pd.DataFrame(
        [{"dataset": "iris", "model": "mlp", "seed": s, "noise": 7.0} for s in (0, 1)]
    )
    rows = results.unit_rows(readings, runs, l2_noise=noise)
    assert set(rows[rows["measure"] == "relative_l2"]["noise"]) == {7.0}
    cosine = rows[rows["measure"] == "cosine"]["noise"].tolist()
    assert cosine == pytest.approx([results.own_unit("cosine", 0.02, 2)] * 2)


def test_milestone_table_gives_the_norm_ratio(tmp_path):
    readings, runs = _unit_readings(cosines=(0.04,) * results.SEEDS)
    ratios = pd.DataFrame(
        [
            {"dataset": "iris", "model": "mlp", "seed": s, "norm_ratio": 1.0 + s / 10}
            for s in range(results.SEEDS)
        ]
    )
    text = results.write_milestone_table(
        readings, runs, tmp_path / "t.tex", norm_ratios=ratios
    ).read_text()
    assert "& rel.\\ L2 & norm ratio \\\\" in text
    assert text.splitlines()[4].endswith("& 1.45 \\\\")


@real
def test_the_l2_noise_of_the_runs_against_the_floor(units):
    # the floor of the analysis divides by the norm of the replicate; the noise
    # in % of the final norm is close to it, and differs on the MLP, whose
    # norm grows after the minimum
    noise = results.l2_noise_rows(results.load("runs"))
    adult = noise[(noise["dataset"] == "adult") & (noise["model"] == "mlp")]
    assert round(float(adult["noise"].median()), 2) == 2.23
    s = results.select(
        results.body(results.load("readings")), "relative_l2", "final", "holdout_min"
    )
    floor = s[(s["dataset"] == "adult") & (s["model"] == "mlp")]["floor"]
    assert round(100 * float(floor.median()), 2) == 2.62


def test_without_the_l2_noise_the_relative_l2_has_no_band():
    readings, runs = _unit_readings()
    rows = results.unit_rows(readings, runs)
    assert rows[rows["measure"] == "relative_l2"]["noise"].isna().all()
    assert results.noise_counts(rows)["relative_l2"] == (0, 0)


def test_the_norm_ratio_takes_only_the_seeds_with_a_reading(tmp_path):
    readings, runs = _unit_readings(cosines=(0.04, 0.04))
    readings.loc[readings["seed"] == 1, "point"] = 9  # the minimum at the end
    ratios = pd.DataFrame(
        [
            {"dataset": "iris", "model": "mlp", "seed": s, "norm_ratio": r}
            for s, r in ((0, 1.2), (1, 1.0))
        ]
    )
    text = results.write_milestone_table(
        readings, runs, tmp_path / "t.tex", norm_ratios=ratios
    ).read_text()
    assert text.splitlines()[4].endswith("& 1.20 \\\\")


def _fake_run(tmp_path, points=(0, 1, 2, 3), min_point=2, patience=1.5, restored=None):
    """One Iris run on disk: the explanation at each point is (1, i), and the
    replicate is (1, i + 0.1), so every replicate distance is 0.1."""
    d = results.run_dir("iris", "mlp", 0, tmp_path)
    d.mkdir(parents=True)
    a = np.array([[1.0, float(i)] for i in range(len(points))])
    np.savez(d / "explanations.npz", points=np.array(points), permutation=a)
    np.savez(d / "permutation_replicate.npz", permutation=a + np.array([0.0, 0.1]))
    runs = pd.DataFrame(
        [
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": 0,
                "jaccard_k": 2,
                "holdout_min_point": min_point,
                "patience_point": patience,
                "patience_restored_point": patience if restored is None else restored,
                "gl2_point": np.nan,
                "gl2_restored_point": np.nan,
            }
        ]
    )
    return a, runs


def test_l2_noise_rows_divide_by_the_norm_of_the_reference(tmp_path):
    a, runs = _fake_run(tmp_path)
    final = results.l2_noise_rows(runs, tmp_path)
    assert final["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[3]))
    previous = results.l2_noise_rows(runs, tmp_path, reference="previous")
    assert previous["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[1]))


def test_l2_noise_rows_read_a_rule_at_the_first_point_at_or_after_it(tmp_path):
    # patience at 1.5 is read at point 2, whose previous point is 1
    a, runs = _fake_run(tmp_path)
    rows = results.l2_noise_rows(runs, tmp_path, "previous", "patience")
    assert rows["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[1]))
    # a rule that does not fire has no row
    assert results.l2_noise_rows(runs, tmp_path, "final", "gl2").empty


def test_a_rule_is_read_at_the_model_it_restores_not_where_it_fires(tmp_path):
    # patience fires at 3 but restores the least loss seen, at point 1
    a, runs = _fake_run(tmp_path, patience=3, restored=1)
    rows = results.l2_noise_rows(runs, tmp_path, "previous", "patience")
    assert rows["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[0]))
    assert results.read_point([0, 1, 2, 3], runs.iloc[0], "patience") == 1


def test_l2_noise_rows_do_not_compare_a_point_with_itself(tmp_path):
    _, runs = _fake_run(tmp_path, min_point=3)
    assert results.l2_noise_rows(runs, tmp_path).empty


def test_unit_rows_read_any_reference():
    readings, runs = _unit_readings()
    readings["reference"] = "previous"
    assert results.unit_rows(readings, runs).empty
    rows = results.unit_rows(readings, runs, reference="previous")
    assert len(rows) == 2 * len(results.READINGS)


def test_unit_rows_skip_a_rule_that_does_not_fire():
    readings, runs = _unit_readings()
    readings.loc[readings["seed"] == 1, ["point", "distance", "floor"]] = np.nan
    rows = results.unit_rows(readings, runs)
    assert set(rows["seed"]) == {0}


def test_noise_cells_write_the_noise_in_the_unit_of_the_reading():
    assert results.noise_cell("cosine", 6.03) == "6.0$^\\circ$"
    assert results.noise_cell("relative_l2", 8.6) == "8.6\\%"
    assert results.noise_cell("spearman", 0.9938) == "0.99"
    # the attributes in common without "of k", which the reading already gives
    assert results.noise_cell("jaccard", 5.948) == "5.9"
    assert results.noise_cell("jaccard", 2.0) == "2"


@real
def test_the_iris_table_reads_the_guided_run_in_its_own_units(tmp_path):
    readings, runs = results.load("readings"), results.load("runs")
    text = results.write_iris_table(readings, runs, tmp_path / "i.tex").read_text()
    assert "reference & milestone & epoch & $\\rho$ & top-2 in common" in text
    # two references, three milestones
    assert text.count("\\\\") == 1 + 6
    line = next(x for x in text.splitlines() if x.startswith("final"))
    assert "validation minimum & 584" in line
    assert "1.5$^\\circ$ (6.0$^\\circ$)" in line and "56\\% (8.6\\%)" in line
    assert "floor" not in text


@real
def test_the_trajectory_reads_the_angle_with_the_noise_band():
    fig = results.figure_trajectory(results.load("runs"))
    for ax in fig.axes[1:]:
        assert ax.get_ylabel() == "angle (degrees)"
    bands = [c.get_gid() for ax in fig.axes for c in ax.collections]
    assert "noise:previous" in bands and "noise:final" in bands
    plt.close(fig)


@real
def test_the_numbers_of_the_results_chapter_in_their_own_units():
    # each assertion is a number written in the thesis
    n = results.reading_numbers(results.load("readings"), results.load("runs"))
    assert n["previous_within_noise"] == {
        "spearman": (13, 14),
        "jaccard": (14, 14),
        "cosine": (13, 14),
        "relative_l2": (13, 14),
    }
    assert n["previous_outside"]["cosine"] == [("adult", "mlp")]
    low, high = n["previous_cosine_range"]
    assert (round(low, 3), round(high, 1)) == (0.008, 1.5)
    low, high = n["final_cosine_range"]
    assert (round(low, 1), round(high, 1)) == (0.2, 15.1)
    times = n["final_angle_over_noise"]
    assert len(times) == 9 and times[("adult", "mlp")] == 8.4
    assert sorted(x for x in times.values() if x >= 3) == [5.4, 8.4]
    assert sum(x <= 1.5 for x in times.values()) == 4
    assert n["puma_xgb_spearman_seeds_out"] == 9
    seeds = n["final_seed_range"]
    assert [round(x, 1) for x in seeds[("iris", "mlp", "cosine")]] == [1.5, 35.6]
    assert [round(x, 2) for x in seeds[("puma32h", "xgb", "spearman")]] == [
        0.40,
        0.91,
    ]
    p = n["puma_mlp_patience"]
    # read at the model patience restores
    assert (round(p["cosine"]), round(p["jaccard"], 1), round(p["spearman"], 2)) == (
        37,
        3.0,
        0.13,
    )
    assert round(p["relative_l2"]) == 85
    prev, noise, final = n["puma_mlp_epoch_20"]
    assert (round(prev, 2), round(noise, 1), round(final)) == (0.37, 1.4, 37)
    assert [round(x, 1) for x in n["spacing_jump_angle_iris"]] == [16.7, 15.3]
    assert [round(x, 1) for x in n["spacing_jump_angle_vehicle"]] == [7.3, 3.5]


@real
def test_the_named_pairs_and_the_loss_rules_of_the_results_chapter():
    # each assertion is a number written in the thesis
    n = results.reading_numbers(results.load("readings"), results.load("runs"))
    out = n["final_outside"]
    assert {m: len(v) for m, v in out.items()} == {
        "spearman": 5,
        "jaccard": 5,
        "cosine": 9,
        "relative_l2": 11,
    }
    assert out["spearman"] == out["jaccard"]
    every = [p for p in out["spearman"] if all(p in v for v in out.values())]
    assert every == [("adult", "mlp"), ("vehicle", "mlp"), ("vehicle", "xgb")]
    noise = n["final_noise"]
    assert round(noise[("puma32h", "xgb", "spearman")], 2) == 0.87
    assert round(noise[("puma32h", "mlp", "spearman")], 2) == 0.79
    shared = [
        noise[(d, m, "jaccard")] for d in ("breast_cancer",) for m in results.MODELS
    ]
    assert [round(x, 1) for x in shared] == [6.0, 7.0]
    shared = [noise[("spambase", m, "jaccard")] for m in results.MODELS]
    assert [round(x, 1) for x in shared] == [13.4, 13.7]
    assert n["final_within_noise_with_last_point"] == n["final_within_noise"]
    p = n["puma_mlp_patience_noise"]
    assert (round(p["cosine"], 1), round(p["relative_l2"], 1)) == (1.1, 1.3)
    assert n["puma_patience_epochs"] == (18, 23)
    # patience returns the model of the least loss so far, early on the plateau
    assert n["puma_patience_restored_epochs"] == (7, 12)
    assert [round(x, 2) for x in n["puma_patience_restored_loss"]] == [0.76, 0.88]
    assert n["puma_gl2_epochs"] == (16, 27, 7)
    assert [round(x, 2) for x in n["puma_rules_loss"]] == [0.78, 0.89]
    assert n["puma_rules_over_minimum"] > 5
    assert [round(x, 2) for x in n["puma_loss_start"]] == [1.02, 2.29]
    assert [round(x, 2) for x in n["puma_loss_minimum"]] == [0.11, 0.15]
    assert [round(x, 3) for x in n["iris_vector_minimum"]] == [
        0.315,
        0.082,
        0.830,
        1.325,
    ]
    assert [round(x, 3) for x in n["iris_vector_end"]] == [0.787, 0.139, 1.839, 3.018]
    assert round(n["iris_norm_ratio"], 1) == 2.3


def _fake_readings(distance=0.1):
    """The readings of ``_fake_run`` at its minimum against the final point."""
    return pd.DataFrame(
        [
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": 0,
                "method": "permutation",
                "measure": m,
                "reference": "final",
                "milestone": "holdout_min",
                "distance": distance,
                "floor": 0.0,
                "point": 2,
                "ref_point": 3,
            }
            for m in results.MEASURES
        ]
    )


def test_the_noise_at_one_end_is_the_replicate_distance_at_that_point(tmp_path):
    a, runs = _fake_run(tmp_path)
    readings = _fake_readings()
    for end, t in (("minimum", 2), ("final", 3)):
        rows = results.one_end_noise_rows(readings, runs, end, tmp_path)
        by = rows.set_index("measure")["noise"]
        # the L2 noise is over the norm of the final explanation
        assert by["relative_l2"] == pytest.approx(100 * 0.1 / np.linalg.norm(a[3]))
        b = a[t] + np.array([0.0, 0.1])
        cos = 1 - a[t] @ b / (np.linalg.norm(a[t]) * np.linalg.norm(b))
        assert by["cosine"] == pytest.approx(results.own_unit("cosine", cos, 2))
        assert by["spearman"] != by["spearman"] or by["spearman"] == pytest.approx(1)
    # a minimum at the last point has no reading
    last = readings.assign(point=3)
    runs = runs.assign(holdout_min_point=3)
    assert results.one_end_noise_rows(last, runs, "minimum", tmp_path).empty


def test_the_rank_correlation_with_the_budget_left_is_taken_within_each_pair():
    rows = []
    for dataset, sign in (("iris", 1), ("vehicle", -1)):
        for seed in range(4):
            rows.append(
                {
                    "dataset": dataset,
                    "model": "mlp",
                    "seed": seed,
                    "method": "permutation",
                    "measure": "cosine",
                    "reference": "final",
                    "milestone": "holdout_min",
                    "distance": sign * seed + 10,
                    "floor": 0.0,
                    "point": 2,
                    "ref_point": 3,
                }
            )
    runs = pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "model": "mlp",
                "seed": r["seed"],
                "after_min": r["seed"],
            }
            for r in rows
        ]
    )
    out = results.budget_left_correlation(pd.DataFrame(rows), runs, "cosine")
    assert out == (0.0, 1, 2)


@real
def test_the_numbers_of_the_discussion():
    readings, runs = results.load("readings"), results.load("runs")
    n = results.discussion_numbers(readings, runs)
    assert n["noise_at_one_end"]["minimum"] == {
        "spearman": (8, 14),
        "jaccard": (9, 14),
        "cosine": (3, 14),
        "relative_l2": (3, 14),
    }
    assert n["noise_at_one_end"]["final"] == {
        "spearman": (8, 14),
        "jaccard": (10, 14),
        "cosine": (5, 14),
        "relative_l2": (3, 14),
    }
    top = n["puma_top_two_share"]
    assert [round(top["mlp"][0], 3), round(top["mlp"][1], 4)] == [0.966, 0.9995]
    assert [round(x, 3) for x in top["xgb"]] == [0.992, 1.0]
    rho = {
        m: (round(v[0], 2), v[1], v[2])
        for m, v in n["budget_left_rank_correlation"].items()
    }
    assert rho == {
        "relative_l2": (0.92, 14, 14),
        "cosine": (0.74, 13, 14),
        "spearman": (0.65, 14, 14),
        "jaccard": (0.36, 10, 14),
    }


def _table_cells(path) -> dict:
    """The rows of a reading table, by pair and measure label."""
    out, pair = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("\\multicolumn"):
            pair = line.split("textit{")[1].split("}")[0]
        elif pair and line.endswith("\\\\") and " & " in line:
            cells = [c.strip() for c in line[:-2].split(" & ")]
            if cells[0] in results.READING_LABELS.values():
                out[(pair, cells[0])] = cells[1:]
    return out


@real
def test_the_reading_table_at_the_minimum_agrees_with_the_main_table(tmp_path):
    readings, runs = results.load("readings"), results.load("runs")
    noise = results.l2_noise_rows(runs)
    table = results.write_reading_table(
        readings, runs, "final", "holdout_min", noise, tmp_path / "t.tex"
    )
    cells = _table_cells(table)
    med = results.unit_medians(results.unit_rows(readings, runs, l2_noise=noise))
    assert len(cells) == len(results.pairs()) * len(results.READINGS)
    for p in results.pairs():
        for m in results.READINGS:
            row = med.loc[(*p, m)]
            reading, shown_noise, n = cells[
                (results.pair_label(*p), results.READING_LABELS[m])
            ]
            assert reading.startswith(
                results.reading_cell(m, row["value"], int(row["k"]))
            ), (p, m)
            assert shown_noise == results.noise_cell(m, row["noise"]), (p, m)
            assert n == str(int(row["n"])), (p, m)


@real
def test_the_pairs_inside_the_noise_against_the_previous_point():
    readings, runs = results.load("readings"), results.load("runs")
    noise = results.l2_noise_rows(runs, reference="previous")
    rows = results.unit_rows(
        readings, runs, "holdout_min", l2_noise=noise, reference="previous"
    )
    assert results.noise_counts(rows) == {
        "spearman": (13, 14),
        "jaccard": (14, 14),
        "cosine": (13, 14),
        "relative_l2": (13, 14),
    }


def test_the_l2_noise_of_a_sampling_method_reads_its_replicate_as_global_vectors(
    tmp_path,
):
    # LIME: local attributions of 2 rows over 2 features at 3 points; the
    # global vector is the mean absolute attribution over the rows
    run = results.run_dir("iris", "mlp", 0, tmp_path)
    run.mkdir(parents=True)
    lime = np.zeros((3, 2, 2))
    lime[:, :, 0] = [[3.0, -3.0], [3.0, -3.0], [0.0, 0.0]]  # global (3, 0)
    lime[2, :, 1] = 4.0  # at the last point: global (0, 4)
    replicate = lime.copy()
    replicate[0, :, 0] += [0.3, -0.3]  # the global vector at point 0 is 0.3 off
    np.savez(run / "explanations.npz", points=[0, 1, 2], lime=lime)
    np.savez(run / "sampling_replicate.npz", lime=replicate)
    runs = pd.DataFrame(
        [
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": 0,
                "holdout_min_point": 0,
            }
        ]
    )
    noise = results.l2_noise_rows(runs, tmp_path, "final", "holdout_min", "lime")
    # 0.3 at the minimum and 0 at the end: sqrt(0.045) over the norm 4 of the
    # final vector, in percent
    assert noise["noise"].tolist() == pytest.approx([100 * np.sqrt(0.045) / 4])
    # a run without the method has no row
    other = results.l2_noise_rows(runs, tmp_path, "final", "holdout_min", "occlusion")
    assert other.empty


@real
def test_the_size_and_length_of_the_runs_the_method_reports():
    f = results.run_facts(results.load("runs"))
    assert f["runs"] == 140
    # 190 points, on the MLP on Iris
    assert f["most_points"] == (190, "iris", "mlp")
    # 63 seconds to 34 minutes, with a median of 10 minutes
    assert f["shortest"] == (pytest.approx(62.7), "iris", "xgb")
    assert f["longest"] == (pytest.approx(2059.1), "breast_cancer", "mlp")
    assert round(f["longest"][0] / 60) == 34
    assert round(f["median_seconds"] / 60) == 10


def _unit(dataset, model, measure, value, noise):
    return {
        "dataset": dataset,
        "model": model,
        "measure": measure,
        "seed": 0,
        "value": value,
        "noise": noise,
        "k": 2,
    }


def test_pairs_above_noise_and_median_noise_without_a_pair():
    rows = pd.DataFrame(
        [
            _unit("a", "mlp", "cosine", 5.0, 1.0),
            _unit("b", "mlp", "cosine", 0.5, 1.0),
            _unit("c", "mlp", "cosine", 9.0, 3.0),
        ]
    )
    assert results.pairs_above_noise(rows)["cosine"] == {("a", "mlp"), ("c", "mlp")}
    kept = results.drop_pair(rows, ("a", "mlp"))
    assert results.pairs_above_noise(kept)["cosine"] == {("c", "mlp")}
    assert results.median_noise(rows)["cosine"] == 1.0
    assert results.median_noise(kept)["cosine"] == 2.0


@real
def test_the_counts_without_xgboost_on_vehicle_quoted_in_the_appendix():
    """Appendix C.1: keeping the pair that broke the sanity criterion changes no
    conclusion. Each line is a number written in the appendix."""
    from eim.thesis import repeats

    pair = ("vehicle", "xgb")
    runs = results.load("runs")
    units = {
        "5": results.unit_rows(
            results.load("readings"), runs, l2_noise=results.l2_noise_rows(runs)
        ),
        "50": repeats.inputs("n50")["units"],
    }

    def counts(rows):
        above = results.pairs_above_noise(rows)
        return [len(above[m]) for m in results.READINGS]

    assert results.READINGS[:2] == ("spearman", "jaccard")
    assert counts(units["5"]) == [5, 5, 9, 11]
    assert counts(results.drop_pair(units["5"], pair)) == [4, 4, 8, 10]
    assert counts(units["50"]) == [12, 8, 14, 14]
    assert counts(results.drop_pair(units["50"], pair)) == [11, 7, 13, 13]

    def noise(rows):
        n = results.median_noise(rows)
        return round(n["cosine"], 2), round(n["relative_l2"], 1)

    assert noise(units["5"]) == (3.04, 8.1)
    assert noise(results.drop_pair(units["5"], pair)) == (2.22, 5.9)
    assert noise(units["50"]) == (0.75, 2.0)
    assert noise(results.drop_pair(units["50"], pair)) == (0.42, 1.9)

    def in_all(rows):
        above = results.pairs_above_noise(rows)
        return set.intersection(*above.values())

    assert len(in_all(units["5"])) == 3
    assert len(in_all(results.drop_pair(units["5"], pair))) == 2
    assert len(in_all(units["50"])) == 8
    assert len(in_all(results.drop_pair(units["50"], pair))) == 7
    assert pair in in_all(units["5"]) and pair in in_all(units["50"])

    def ranges(rows):
        m = results.unit_medians(rows)["value"]
        out = {}
        for measure in ("cosine", "relative_l2", "spearman"):
            v = m[m.index.get_level_values("measure") == measure]
            out[measure] = (float(v.min()), float(v.max()))
        return out

    # (low, high, digits of the low, digits of the high), as written
    expected = {
        "5": {
            "cosine": (0.2, 15.1, 1, 1),
            "relative_l2": (0.6, 45, 1, 0),
            "spearman": (0.60, 1.0, 2, 2),
        },
        "50": {
            "cosine": (0.19, 14.7, 2, 1),
            "relative_l2": (0.7, 44.9, 1, 1),
            "spearman": (0.64, 1.0, 2, 2),
        },
    }
    for key, rows in units.items():
        for r in (rows, results.drop_pair(rows, pair)):
            got = ranges(r)
            assert got == ranges(rows)
            for measure, (lo, hi, dlo, dhi) in expected[key].items():
                assert round(got[measure][0], dlo) == pytest.approx(lo)
                assert round(got[measure][1], dhi) == pytest.approx(hi)
