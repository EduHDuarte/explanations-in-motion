"""The numbers of what the runs show about the explanations themselves: the
detectability of a change in the noise of its own series, the fraction in the
root and in the angle, the growth of the norm, the rotation on the plateau of
Puma32H and the detection of the signal bits of sparse parity."""

import json

import numpy as np
import pandas as pd
import pytest

from eim.thesis import measures as ms
from eim.thesis import paths, results

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and RUNS.exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


# --- the noise of a change within a series ----------------------------------


def test_the_noise_of_a_change_is_the_difference_of_the_two_changes():
    # the same change in both series: no noise
    a_r, a_t = np.array([1.0, 0.0]), np.array([2.0, 0.0])
    assert results.change_noise(a_t, a_r, a_t, a_r, "relative_l2") == (1.0, 0.0)
    # the replicate moves by 0.5 more on the second feature: the noise is
    # ||delta_A - delta_B|| / sqrt(2), over the norm of the reference
    b_t = np.array([2.0, 0.5])
    distance, noise = results.change_noise(a_t, a_r, b_t, a_r, "relative_l2")
    assert distance == 1.0 and noise == pytest.approx(0.5 / np.sqrt(2))


def test_the_cosine_change_is_the_chord_between_the_unit_vectors():
    rng = np.random.default_rng(0)
    a_t, a_r = rng.normal(size=6), rng.normal(size=6)
    distance, _ = results.change_noise(a_t, a_r, a_t, a_r, "cosine")
    assert distance == pytest.approx(np.sqrt(2 * (1 - ms.cosine(a_t, a_r))))
    # the scale of either vector does not matter
    assert results.change_noise(3 * a_t, 0.5 * a_r, a_t, a_r, "cosine")[1] == (
        pytest.approx(0.0, abs=1e-12)
    )


def test_the_cosine_noise_is_the_chord_between_the_two_ends_of_the_changes():
    # both series start at 0 degrees; the series ends at 90 and the replicate
    # at 60, so delta_A - delta_B is the chord from 60 to 90 degrees
    unit = lambda deg: np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])  # noqa: E731
    distance, noise = results.change_noise(
        unit(90), unit(0), unit(60), unit(0), "cosine"
    )
    assert distance == pytest.approx(np.sqrt(2))
    assert noise == pytest.approx(2 * np.sin(np.radians(15)) / np.sqrt(2))


def test_the_spearman_change_is_the_chord_between_the_centred_ranks():
    a_r, a_t = np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])
    distance, _ = results.change_noise(a_t, a_r, a_t, a_r, "spearman")
    # rho = -1: the chord is sqrt(2 (1 - rho)) = 2
    assert distance == pytest.approx(2.0)
    rng = np.random.default_rng(1)
    a_t, a_r = rng.normal(size=8), rng.normal(size=8)
    distance, _ = results.change_noise(a_t, a_r, a_t, a_r, "spearman")
    assert distance == pytest.approx(np.sqrt(2 * (1 - ms.spearman(a_t, a_r))))


def _write_run(root, dataset, model, seed, vectors, replicate):
    d = results.run_dir(dataset, model, seed, root)
    d.mkdir(parents=True)
    points = np.arange(len(vectors))
    np.savez(d / "explanations.npz", points=points, permutation=vectors)
    np.savez(d / "permutation_replicate.npz", points=points, permutation=replicate)


def test_the_series_noise_rows_leave_out_a_minimum_compared_with_itself(tmp_path):
    rng = np.random.default_rng(2)
    v = rng.normal(size=(4, 5))
    _write_run(tmp_path, "iris", "mlp", 0, v, v + 0.01 * rng.normal(size=v.shape))
    _write_run(tmp_path, "iris", "mlp", 1, v, v + 0.01 * rng.normal(size=v.shape))
    runs = pd.DataFrame(
        {
            "dataset": ["iris", "iris"],
            "model": ["mlp", "mlp"],
            "seed": [0, 1],
            "holdout_min_point": [1, 3],  # the second minimum is the last point
        }
    )
    rows = results.series_noise_rows(runs, tmp_path)
    final = rows[rows["reference"] == "final"]
    assert set(final["seed"]) == {0}
    assert set(final["measure"]) == {"spearman", "cosine", "relative_l2"}
    # against the previous point both seeds have a reading
    assert set(rows[rows["reference"] == "previous"]["seed"]) == {0, 1}
    row = final[final["measure"] == "relative_l2"].iloc[0]
    assert row["distance"] == pytest.approx(ms.relative_l2(v[1], v[3]))
    assert row["ratio"] == pytest.approx(row["distance"] / row["noise"])


# --- the fraction in the root and in the angle -----------------------------


def test_the_root_fraction_is_the_fraction_of_the_euclidean_distance():
    assert results.root_fraction(0.75) == pytest.approx(0.5)
    assert results.root_fraction(1.0) == 1.0
    # a minimum farther from the final than the start stays negative
    assert results.root_fraction(-0.21) == pytest.approx(-0.1)


def test_the_angle_fraction_reads_the_angle_from_the_distance_and_fraction():
    # the start at 90 degrees from the final, the minimum at 45: half the angle
    at_min = 1 - np.cos(np.pi / 4)
    fraction = 1 - at_min / 1.0
    assert results.angle_fraction(at_min, fraction) == pytest.approx(0.5)
    # the root of the same reading is a little below
    assert results.root_fraction(fraction) == pytest.approx(1 - np.sqrt(at_min))
    # a milestone at the final explanation has gone the whole angle
    assert results.angle_fraction(0.0, 1.0) == 1.0


# --- the rotation of the explanation ----------------------------------------


def test_the_angle_is_exact_for_tiny_rotations():
    theta = 1e-5  # radians
    a, b = np.array([1.0, 0.0]), np.array([np.cos(theta), np.sin(theta)])
    assert results.angle(a, b) == pytest.approx(np.degrees(theta), rel=1e-6)
    assert results.angle(a, 4 * np.array([0.0, 1.0])) == pytest.approx(90.0)


def test_the_rotation_at_patience_against_the_mean_rotation_to_the_minimum(tmp_path):
    # one degree per epoch up to epoch 3, then half a degree per epoch
    degrees = [0, 1, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5]
    rad = np.radians(degrees)
    v = np.stack([np.cos(rad), np.sin(rad)], axis=1)
    _write_run(tmp_path, "puma32h", "mlp", 0, v, v)
    runs = pd.DataFrame(
        {
            "dataset": ["puma32h"],
            "model": ["mlp"],
            "seed": [0],
            "holdout_min_point": [7],
            "patience_point": [3.0],
        }
    )
    # a seed without patience has no row
    _write_run(tmp_path, "puma32h", "mlp", 1, v, v)
    no_patience = runs.iloc[0].to_dict() | {"seed": 1, "patience_point": np.nan}
    runs = pd.concat([runs, pd.DataFrame([no_patience])], ignore_index=True)
    rotation = results.patience_rotation(runs, ("puma32h", "mlp"), tmp_path)
    assert list(rotation["seed"]) == [0]
    row = rotation.iloc[0]
    assert row["per_epoch"] == pytest.approx(1.0)
    assert row["to_minimum_per_epoch"] == pytest.approx(0.5)
    assert row["over_mean_to_minimum"] == pytest.approx(2.0)
    assert row["to_final"] == pytest.approx(3.5)


# --- sparse parity ----------------------------------------------------------


def test_half_way_is_the_first_point_past_the_middle_of_the_range():
    points = np.array([0, 50, 100, 150])
    assert results.half_way(points, np.array([0.0, 0.2, 0.6, 1.0])) == 100
    # a fall: the first point at or below the middle
    assert results.half_way(points, np.array([4.0, 3.0, 2.0, 0.0])) == 100


def test_the_signal_over_the_noise_bits(tmp_path):
    # signal bits 0, 1 and 2; the noise bits are read in absolute value
    v = np.zeros(results.PARITY_BITS)
    v[list(results.SIGNAL_BITS)] = [0.3, 0.2, 0.1]
    v[3:] = 0.01
    v[3] = -0.01
    assert results.signal_over_noise(v) == pytest.approx(20.0)


def _write_parity(root, seed, s_values, accuracy, loss):
    d = results.run_dir("sparse_parity", "mlp", seed, root)
    d.mkdir(parents=True)
    points = np.arange(0, 50 * len(s_values), 50)
    v = np.full((len(points), results.PARITY_BITS), 0.01)
    v[:, list(results.SIGNAL_BITS)] = np.asarray(s_values)[:, None]
    np.savez(d / "explanations.npz", points=points, permutation=v)
    epochs = list(range(len(accuracy)))
    (d / "history.json").write_text(
        json.dumps({"points": epochs, "holdout_acc": accuracy, "holdout": loss})
    )


def test_parity_detection_reads_epoch_50_and_the_half_way_points(tmp_path):
    # s rises to half its range at epoch 100; the accuracy at epoch 60; the
    # loss peaks at epoch 10 and falls half way by epoch 80
    s = [0.0, 0.1, 0.5, 1.0]
    accuracy = [0.5] * 60 + [0.8] * 41 + [1.0] * 50
    loss = [0.7] * 10 + [1.0] + [0.9] * 69 + [0.5] * 71
    _write_parity(tmp_path, 0, s, accuracy, loss)
    row = results.parity_detection(tmp_path, seeds=[0]).iloc[0]
    assert row["signal_over_noise_50"] == pytest.approx(10.0)
    assert row["accuracy_50"] == 0.5 and row["accuracy_sd_50"] == 0.0
    assert row["s_half"] == 100 and row["accuracy_half"] == 60
    assert row["loss_peak"] == 10 and row["loss_half"] == 80


# --- the numbers of the runs ------------------------------------------------


@pytest.fixture(scope="module")
def numbers():
    return results.explanation_numbers(results.load("readings"), results.load("runs"))


def _rounded(values, digits):
    return tuple(round(float(x), digits) for x in values)


@real
def test_at_the_minimum_the_distance_to_the_final_is_above_the_series_noise(numbers):
    # median over the tabular runs, then the smallest and largest pair median;
    # the four minima at the last point are not compared with themselves
    detect = numbers["final_over_series_noise"]
    assert _rounded(detect["cosine"][:1], 1) == (6.7,)
    assert _rounded(detect["cosine"][1:3], 1) == (2.4, 25.1)
    assert round(detect["relative_l2"][0], 1) == 9.5
    assert round(detect["spearman"][0], 1) == 1.8
    assert detect["cosine"][3] == detect["relative_l2"][3] == 136
    # in Spearman, no change and no noise leave the ratio undefined in 11 runs;
    # a change without noise is an infinite ratio, in 5
    assert detect["spearman"][3] == 125
    previous = numbers["previous_over_series_noise"]
    assert _rounded(previous["cosine"][:3], 1) == (6.2, 1.8, 18.2)
    assert round(previous["relative_l2"][0], 1) == 9.0
    assert previous["cosine"][3] == 140 and previous["spearman"][3] == 104


@real
def test_the_fraction_in_the_root_and_in_the_angle(numbers):
    scales = numbers["fraction_scales"]
    assert _rounded(scales["cosine"]["fraction"], 2) == (0.79, 1.00)
    assert _rounded(scales["cosine"]["root"], 2) == (0.54, 1.00)
    assert _rounded(scales["cosine"]["root_mlp"], 2) == (0.80, 1.00)
    assert _rounded(scales["cosine"]["root_xgb"], 2) == (0.54, 0.83)
    assert _rounded(scales["cosine"]["angle_mlp"], 2) == (0.82, 1.00)
    assert _rounded(scales["cosine"]["angle_xgb"], 2) == (0.54, 0.83)
    assert round(scales["cosine"]["root_angle_gap"], 2) == 0.02
    assert _rounded(scales["spearman"]["fraction"], 2) == (0.44, 1.00)
    assert _rounded(scales["spearman"]["root"], 2) == (0.25, 1.00)


@real
def test_after_the_minimum_the_norm_grows_by_close_factors_within_each_dataset(
    numbers,
):
    mlp = {d: _rounded(v, 2) for d, v in numbers["norm_ratio_mlp"].items()}
    assert mlp == {
        "iris": (1.39, 1.51),
        "vehicle": (1.58, 1.73),
        "breast_cancer": (1.40, 1.58),
        "spambase": (1.44, 1.72),
        "synthetic": (1.08, 1.13),
        "adult": (1.13, 2.48),
        "puma32h": (1.01, 1.04),
    }
    xgb = {d: round(v, 2) for d, v in numbers["norm_ratio_xgb_permutation"].items()}
    assert xgb == {
        "iris": 1.01,
        "vehicle": 0.96,
        "breast_cancer": 1.01,
        "spambase": 0.91,
        "synthetic": 1.32,
        "adult": 1.17,
        "puma32h": 1.01,
    }


@real
def test_on_the_plateau_of_puma32h_the_explanation_turns_fastest(numbers):
    turn = numbers["puma_patience_rotation"]
    assert turn["interval"] == (1, 1)  # every seed reads one epoch back
    assert _rounded(turn["per_epoch"], 2) == (0.34, 0.25, 0.43)
    assert _rounded(turn["over_mean_to_minimum"], 1) == (2.5, 1.9, 3.8)
    assert _rounded(turn["to_final"], 0) == (37, 36, 39)
    assert _rounded(turn["over_noise"], 1) == (2.5, 1.4, 3.5)


@real
def test_sparse_parity_detects_the_signal_bits_early_but_s_follows_the_model(
    numbers,
):
    ratio = numbers["parity_signal_over_noise_50"]
    assert _rounded(ratio[:3], 1) == (9.3, 1.5, 14.4)
    assert round(ratio[3], 2) == 4.73  # the second smallest: nine seeds above it
    assert numbers["parity_accuracy_within_two_sd_50"] == 8
    # s reaches half its range after the accuracy and after half the fall of
    # the loss, in every seed
    assert numbers["parity_s_after_accuracy"] == (427.0, 207, 866, 10)
    assert numbers["parity_s_after_loss"] == (521.5, 397, 898, 10)


# --- the bias of the floor within a series ----------------------------------


def test_the_noise_in_the_measure_is_the_distance_a_noise_change_alone_gives():
    # delta_A - delta_B = (0.5 sqrt 2, 0): the noise change is (0.5, 0), and the
    # relative L2 distance it alone gives from a reference of norm 5 is 0.1
    a_r = np.array([3.0, 4.0])
    a_t = a_r + np.array([1.0, 0.0])
    b_t = a_r + np.array([1.0 - 0.5 * np.sqrt(2), 0.0])
    assert results.measure_noise(a_t, a_r, b_t, a_r, "relative_l2") == (
        pytest.approx(0.1)
    )
    # in 1 - cos, a noise change orthogonal to the reference, small against it,
    # gives about half its squared size over the squared norm
    a_t = a_r + np.sqrt(2) * np.array([-0.04, 0.03])
    noise = results.measure_noise(a_t, a_r, a_r, a_r, "cosine")
    assert noise == pytest.approx(0.5 * (0.05 / 5) ** 2, rel=1e-3)


def test_the_floor_in_the_metric_is_the_chord_to_the_replicate():
    a, b = np.array([1.0, 0.0]), np.array([0.0, 2.0])
    assert results.metric_floor(a, b, "cosine") == pytest.approx(np.sqrt(2))
    assert results.metric_floor(a, b, "relative_l2") == pytest.approx(
        ms.relative_l2(a, b)
    )
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=7), rng.normal(size=7)
    spearman = results.metric_floor(a, b, "spearman")
    assert spearman == pytest.approx(np.sqrt(2 * (1 - ms.spearman(a, b))))


def test_the_floor_bias_rows_compare_the_floor_of_a_distance_with_its_noise(
    tmp_path,
):
    rng = np.random.default_rng(4)
    v = rng.normal(size=(5, 6)) + 3
    rep = v + 0.05 * rng.normal(size=v.shape)
    _write_run(tmp_path, "iris", "mlp", 0, v, rep)
    runs = pd.DataFrame(
        {"dataset": ["iris"], "model": ["mlp"], "seed": [0], "holdout_min_point": [2]}
    )
    rows = results.floor_bias_rows(runs, root=tmp_path)
    assert set(rows["method"]) == {"permutation"}
    row = rows[(rows["measure"] == "relative_l2") & (rows["reference"] == "final")]
    row = row.iloc[0]
    t, r = 2, 4
    floor = np.sqrt(
        (ms.relative_l2(v[t], rep[t]) ** 2 + ms.relative_l2(v[r], rep[r]) ** 2) / 2
    )
    noise = np.linalg.norm((v[t] - v[r]) - (rep[t] - rep[r])) / (
        np.sqrt(2) * np.linalg.norm(v[r])
    )
    assert row["floor_metric"] == pytest.approx(floor)
    assert row["factor_metric"] == pytest.approx(floor / noise)
    # against the previous point, the change from point 1 to point 2
    previous = rows[(rows["measure"] == "cosine") & (rows["reference"] == "previous")]
    chord = [
        np.linalg.norm(v[i] / np.linalg.norm(v[i]) - rep[i] / np.linalg.norm(rep[i]))
        for i in (1, 2)
    ]
    expected = np.sqrt((chord[0] ** 2 + chord[1] ** 2) / 2)
    assert previous.iloc[0]["floor_metric"] == pytest.approx(expected)
    # in the measure, the floor is the one the readings use
    floors = results.floor_series(v, rep, k=2)["cosine"]
    in_measure = np.sqrt((floors[1] ** 2 + floors[2] ** 2) / 2)
    assert previous.iloc[0]["floor_measure"] == pytest.approx(in_measure)


def test_a_zero_noise_under_a_floor_is_an_infinite_factor():
    assert results._detectability(0.3, 0.0) == np.inf
    assert np.isnan(results._detectability(0.0, 0.0))
    assert results._ratio(0.2, 0.0) == np.inf
    assert np.isnan(results._ratio(0.0, 0.0))
    assert results._ratio(0.2, 0.1) == pytest.approx(2.0)


def test_a_missing_noise_gives_no_factor():
    # a NaN noise (a constant or zero vector) is not a noise of zero
    assert np.isnan(results._ratio(0.2, np.nan))
    assert np.isnan(results._detectability(0.3, np.nan))


@real
def test_the_floor_overestimates_the_series_noise_by_these_factors(numbers):
    # each assertion is a number written in the thesis
    bias = numbers["floor_over_series_noise"]
    # against the previous point: about 40 in the chord and the relative L2,
    # about 1,500 in 1 - cos, where the factor enters squared
    previous = bias["previous"]
    assert round(previous["cosine"]["metric"][0]) == 39
    assert round(previous["relative_l2"]["metric"][0]) == 40
    assert round(previous["cosine"]["measure"][0]) == 1476
    assert round(previous["relative_l2"]["measure"][0]) == 40
    assert round(previous["spearman"]["metric"][0], 1) == 4.5
    assert round(previous["spearman"]["measure"][0]) == 62
    # Spearman: 121 runs with a floor, 17 of them with a zero noise
    assert (previous["spearman"]["n"], previous["spearman"]["infinite"]) == (121, 17)
    # the medians of the pairs of dataset and model, in the metric
    _, low, high = previous["cosine"]["metric"]
    assert (round(low), round(high)) == (16, 228)
    _, low, high = previous["relative_l2"]["metric"]
    assert (round(low), round(high)) == (17, 151)
    assert (previous["cosine"]["n"], previous["relative_l2"]["n"]) == (140, 140)
    final = bias["final"]
    assert round(final["cosine"]["metric"][0], 1) == 3.9
    assert round(final["relative_l2"]["metric"][0], 1) == 3.8
    assert round(final["cosine"]["measure"][0], 1) == 12.2
    assert round(final["relative_l2"]["measure"][0], 1) == 3.7
    assert round(final["spearman"]["metric"][0], 1) == 1.7
    assert round(final["spearman"]["measure"][0], 1) == 4.4
    assert (final["cosine"]["n"], final["spearman"]["n"]) == (136, 122)
    assert final["spearman"]["infinite"] == 2
    _, low, high = final["cosine"]["metric"]
    assert (round(low, 1), round(high)) == (2.4, 17)
    _, low, high = final["relative_l2"]["metric"]
    assert (round(low, 1), round(high, 1)) == (2.7, 9.0)


@real
def test_the_floor_overestimates_the_series_noise_differently_by_method(numbers):
    # noise over floor in the chord, against the previous point at the minimum:
    # the median and the range of the pair medians
    methods = numbers["series_noise_over_floor_by_method"]
    assert _rounded(methods["permutation"], 3) == (0.026, 0.005, 0.064, 14)
    assert _rounded(methods["lime"], 3) == (0.042, 0.004, 0.563, 14)
    # on Iris, KernelSHAP is exact and has no floor
    assert _rounded(methods["kernel_shap"], 3) == (0.096, 0.016, 0.399, 12)


# --- the figure of the norm ratios ------------------------------------------


def _write_norm_run(root, dataset, model, seed, growth):
    """A run whose every method grows by its own factor after point 1, the
    minimum; local methods have rows, permutation importance does not."""
    d = results.run_dir(dataset, model, seed, root)
    d.mkdir(parents=True)
    base = np.array([1.0, 2.0, 2.0])
    arrays = {"points": np.arange(3)}
    for method, g in growth.items():
        v = np.stack([base, base, g * base])
        arrays[method] = v if method == "permutation" else np.repeat(v[:, None], 2, 1)
    np.savez(d / "explanations.npz", **arrays)


def _norm_runs(tmp_path):
    rows = []
    for seed, perm in enumerate((1.2, 1.4, 1.9)):
        _write_norm_run(
            tmp_path, "iris", "mlp", seed, {"permutation": perm, "lime": 1.5}
        )
        _write_norm_run(
            tmp_path, "iris", "xgb", seed, {"permutation": 0.9, "lime": 1.1}
        )
        rows += [("iris", m, seed, 1) for m in ("mlp", "xgb")]
    return pd.DataFrame(rows, columns=["dataset", "model", "seed", "holdout_min_point"])


def _drawn(fig, prefix):
    out = {}
    for ax in fig.axes:
        for artist in [*ax.get_lines(), *ax.collections]:
            gid = artist.get_gid() or ""
            if gid.startswith(prefix):
                out[gid] = artist
    return out


def test_the_norm_figure_draws_the_median_and_the_seeds_of_each_method(tmp_path):
    import matplotlib.pyplot as plt

    runs = _norm_runs(tmp_path)
    fig = results.figure_norms(runs, tmp_path)
    dots = _drawn(fig, "norm:")
    assert dots["norm:mlp:iris:permutation"].get_xdata()[0] == pytest.approx(1.4)
    assert dots["norm:mlp:iris:lime"].get_xdata()[0] == pytest.approx(1.5)
    assert dots["norm:xgb:iris:permutation"].get_xdata()[0] == pytest.approx(0.9)
    bands = _drawn(fig, "seeds:")
    assert sorted(bands["seeds:mlp:iris:permutation"].get_xdata()) == pytest.approx(
        [1.2, 1.9]
    )
    # every method has the range of its seeds, not only permutation importance
    assert set(bands) == {g.replace("norm:", "seeds:") for g in dots}
    # one label for both panels, so that the two do not read as one axis
    assert fig.get_supxlabel() == "norm at the end / norm at the minimum"
    assert all(not ax.get_xlabel() for ax in fig.axes)
    # the two panels: the MLP and XGBoost, with a line at 1
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_title(loc="left")]
    assert titles == ["(a) MLP", "(b) XGBoost"]
    assert all(
        any(list(line.get_xdata()) == [1, 1] for line in ax.get_lines())
        for ax in fig.axes
        if ax.get_title(loc="left")
    )
    plt.close(fig)


@real
def test_the_norm_figure_draws_the_medians_of_norm_ratios():
    import matplotlib.pyplot as plt

    runs = results.load("runs")
    fig = results.figure_norms(runs)
    dots = _drawn(fig, "norm:")
    for model, methods in results.NORM_METHODS.items():
        table = results.norm_ratios(runs, model, methods)
        for dataset in results.DATASETS:
            for method in methods:
                x = dots[f"norm:{model}:{dataset}:{method}"].get_xdata()[0]
                assert x == pytest.approx(table.loc[dataset, method])
    assert len(dots) == len(results.DATASETS) * (9 + 5)
    plt.close(fig)
