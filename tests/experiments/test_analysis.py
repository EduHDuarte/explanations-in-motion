import json

import numpy as np
import pandas as pd
import pytest

import eim.experiments.explore
from eim.experiments.analysis import (
    STATS,
    attach_seed_scale,
    band,
    bootstrap_counts,
    bootstrap_stats,
    distances,
    gl_point,
    guard,
    milestone_points,
    pair_floor,
    patience_point,
    read,
    read_index,
    restored_point,
    scale_at,
    score_at_min,
    seed_scale,
    seed_scale_of_pair,
    seed_scales,
    truth_fraction,
)


def test_the_guard_reads_the_score_at_the_minimum_of_the_validation_loss():
    # the minimum is at point 2; the accuracy peaks later, at point 3
    hist = {
        "points": [0, 1, 2, 3],
        "holdout": [1.0, 0.6, 0.4, 0.5],
        "holdout_acc": [0.3, 0.7, 0.8, 0.9],
    }

    assert score_at_min(hist, 2, "multiclass", np.zeros(5)) == 0.8
    # a regression has no accuracy: R^2 of the standardized target at the minimum
    y = np.array([-1.0, 1.0, -1.0, 1.0])
    regression = {k: v for k, v in hist.items() if k != "holdout_acc"}
    assert score_at_min(regression, 2, "regression", y) == pytest.approx(0.6)


def _run(root, dataset, model, seed, task, min_point):
    d = root / f"{dataset}-{model}" / f"seed-{seed}"
    d.mkdir(parents=True)
    meta = {"dataset": dataset, "model": model, "seed": seed, "task": task}
    (d / "meta.json").write_text(json.dumps(meta | {"min_point": min_point}))
    hist = {"points": [0, 1, 2], "holdout": [1.0, 0.25, 0.5]}
    if task != "regression":
        hist["holdout_acc"] = [0.1 * seed, 0.2 + 0.1 * seed, 0.9]
    (d / "history.json").write_text(json.dumps(hist))


def test_the_guard_table_has_one_row_per_run_with_its_own_reference(
    tmp_path, monkeypatch
):
    runs = tmp_path / "runs"
    _run(runs, "iris", "mlp", 0, "multiclass", 1)
    _run(runs, "iris", "xgb", 1, "multiclass", 1)
    _run(runs, "puma32h", "mlp", 0, "regression", 1)
    _run(runs, "sparse_parity", "mlp", 0, "binary", 1)
    # a reference distinct per dataset and seed, with holdouts of distinct sizes
    y = {"iris": np.array([-1.0, 1.0, -1.0, 1.0]), "puma32h": np.array([-2.0, 2.0])}
    monkeypatch.setattr(
        eim.experiments.explore,
        "reference",
        lambda name, seed: ({"iris": 0.5, "puma32h": 0.25}[name] + seed, y[name]),
    )
    guard(runs, tmp_path / "out")
    rows = pd.read_csv(tmp_path / "out" / "guard.csv").to_dict("records")
    assert rows == [
        {
            "dataset": "iris",
            "model": "mlp",
            "seed": 0,
            "task": "multiclass",
            "score_at_min": pytest.approx(0.2),
            "reference": 0.5,
            "holdout_rows": 4,
        },
        {
            "dataset": "iris",
            "model": "xgb",
            "seed": 1,
            "task": "multiclass",
            "score_at_min": pytest.approx(0.3),
            "reference": 1.5,
            "holdout_rows": 4,
        },
        # R^2 from the holdout loss at the minimum, 1 - 0.25 / 4
        {
            "dataset": "puma32h",
            "model": "mlp",
            "seed": 0,
            "task": "regression",
            "score_at_min": pytest.approx(0.9375),
            "reference": 0.25,
            "holdout_rows": 2,
        },
    ]  # sparse parity has no reference and is left out


def test_distances_are_one_minus_the_similarities_and_relative_l2_as_is():
    a, ref = np.array([0.8, 0.6, 0.2, 0.4]), np.array([0.4, 0.3, 0.2, 0.1])
    d = distances(2)

    assert d["spearman"](a, ref) == pytest.approx(1 - 0.8)
    assert d["cosine"](a, ref) == pytest.approx(1 - 0.967, abs=5e-4)
    assert d["relative_l2"](a, ref) == pytest.approx(
        np.linalg.norm(a - ref) / 0.5477, rel=1e-3
    )
    assert d["jaccard@2"](a, ref) == pytest.approx(0.0)


def test_patience_counts_as_scikit_learn_and_fires_when_the_count_passes_n():
    # Improves to 1.0 at point 3, then a gain below tol at point 5 (counts,
    # but lowers the best), a real gain at point 8 (resets), then flat.
    losses = [2.0, 1.5, 1.0, 1.0, 0.99995, 1.0, 1.0, 0.9, *[0.95] * 12]
    points = list(range(1, len(losses) + 1))

    # Counts 1..4 at points 4-7, reset at 8, then 1, 2, ... from point 9.
    assert patience_point(points, losses, n=3) == 7
    assert patience_point(points, losses, n=4) == 13
    assert patience_point(points, losses, n=30) is None


def test_patience_gain_below_tol_counts_against_the_lowered_best():
    # Each step gains 0.5 tol: never a reset, so the count reaches n + 1.
    losses = 1.0 - 0.5e-4 * np.arange(5)

    assert patience_point(range(1, 6), losses, n=3) == 5


def test_gl2_fires_at_the_first_point_two_percent_above_the_least_so_far():
    losses = [1.0, 0.8, 0.81, 0.815, 0.817, 0.7, 0.72]

    # 0.815 / 0.8 = 1.019 at point 4 is not above; 0.817 / 0.8 = 1.021 is.
    assert gl_point(range(1, 8), losses) == 5
    assert gl_point(range(1, 4), [1.0, 0.9, 0.9]) is None


def test_a_milestone_between_saved_points_is_read_at_the_next_saved_point():
    saved = np.array([0, 1, 2, 10, 20, 30])

    assert read_index(saved, 2) == 2
    assert read_index(saved, 11) == 4
    assert read_index(saved, 31) is None


def test_the_floor_of_a_pair_is_the_quadratic_mean_of_the_two_floors():
    floor = np.array([0.3, 0.0, 0.4])

    assert pair_floor(floor, 0, 2) == pytest.approx(np.sqrt((0.09 + 0.16) / 2))


def _toy():
    # Five saved points; the vector moves away from the start and settles.
    v = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.6, 0.8, 0.1],
            [0.6, 0.8, 0.2],
            [0.6, 0.8, 0.2],
        ]
    )
    saved = np.array([0, 10, 20, 30, 40])
    return v, saved


def test_reading_gives_distance_floor_ratio_tolerance_and_fraction():
    v, saved = _toy()
    rep = v + np.array([0.0, 0.0, 0.05])  # a constant shift: the floor
    rows = read(v, saved, {"holdout_min": 2, "patience": 1, "gl2": None}, 2, rep)
    by = {(r["measure"], r["reference"], r["milestone"]): r for r in rows}
    d = distances(2)["relative_l2"]

    r = by[("relative_l2", "final", "patience")]
    assert r["point"] == 10
    assert r["distance"] == pytest.approx(d(v[1], v[4]))
    floor = np.array([d(a, b) for a, b in zip(v, rep, strict=True)])
    assert r["floor"] == pytest.approx(np.sqrt((floor[1] ** 2 + floor[4] ** 2) / 2))
    assert r["in_floors"] == pytest.approx(r["distance"] / r["floor"])
    assert r["tolerance"] == pytest.approx(max(d(v[t], v[4]) for t in (2, 3, 4)))
    assert r["fraction"] == pytest.approx(1 - d(v[1], v[4]) / d(v[0], v[4]))

    prev = by[("relative_l2", "previous", "patience")]
    assert prev["distance"] == pytest.approx(d(v[1], v[0]))
    assert prev["tolerance"] == pytest.approx(max(d(v[t], v[t - 1]) for t in (2, 3, 4)))
    assert np.isnan(prev["fraction"])

    assert by[("relative_l2", "final", "gl2")]["point"] is None
    assert np.isnan(by[("relative_l2", "final", "gl2")]["distance"])


def test_fraction_is_not_reported_when_the_whole_change_is_within_the_floor():
    v, saved = _toy()
    rep = v + 10.0  # a relative L2 floor far above any change
    rows = read(v, saved, {"holdout_min": 2, "patience": 1, "gl2": None}, 2, rep)

    final = [
        r
        for r in rows
        if r["measure"] == "relative_l2"
        and r["reference"] == "final"
        and r["point"] is not None
    ]
    assert all(np.isnan(r["fraction"]) for r in final)


def test_a_zero_floor_leaves_the_ratio_undefined_but_the_distance_reported():
    v, saved = _toy()
    rows = read(v, saved, {"holdout_min": 2, "patience": 1, "gl2": None}, 2, v.copy())
    r = next(
        r
        for r in rows
        if (r["measure"], r["reference"], r["milestone"])
        == ("cosine", "final", "patience")
    )

    assert r["distance"] > 0
    assert r["floor"] == 0
    assert np.isnan(r["in_floors"])


def test_truth_fraction_uses_absolute_values():
    v = np.array([[0.5, -0.5, 1.0], [1.0, 0.0, -1.0]])

    np.testing.assert_allclose(truth_fraction(v, [0]), [0.25, 0.5])


def test_the_seed_summary_takes_median_least_and_largest_over_existing_values():
    import pandas as pd

    from eim.experiments.analysis import summarize

    key = {"dataset": "d", "model": "mlp", "method": "permutation", "measure": "cosine"}
    key |= {"reference": "final", "milestone": "patience"}
    values = [0.1, 0.5, np.nan, 0.3]
    df = pd.DataFrame(
        [
            key
            | {
                "seed": s,
                "distance": v,
                "in_floors": 2 * v,
                "tolerance": v,
                "fraction": v,
            }
            for s, v in enumerate(values)
        ]
    )
    row = summarize(df).iloc[0]

    assert row["n_seeds"] == 4
    assert row["distance_n"] == 3
    assert row["distance_median"] == pytest.approx(0.3)
    assert row["distance_min"] == pytest.approx(0.1)
    assert row["distance_max"] == pytest.approx(0.5)
    assert row["in_floors_median"] == pytest.approx(0.6)


def _abs_diff(a, b):
    return float(abs(a[0] - b[0]))


def test_the_seed_scale_is_the_median_over_pairs_of_seeds_at_each_point():
    # Three seeds, one attribute: at point 0 the values 0, 1, 4 give the
    # pair distances 1, 4, 3 (median 3); at point 1 all equal (0).
    v = np.array([[[0.0], [5.0]], [[1.0], [5.0]], [[4.0], [5.0]]])

    np.testing.assert_allclose(seed_scale(v, _abs_diff), [3.0, 0.0])
    assert np.isnan(seed_scale(v[:1], _abs_diff)).all()


def test_the_seed_scale_is_read_at_the_nearest_common_point_the_earlier_on_a_tie():
    saved = [np.array([0, 10, 20, 30]), np.array([0, 10, 15, 30])]
    v = [np.array([[0.0], [0.0], [0.0], [0.0]]), np.array([[1.0], [2.0], [9.0], [4.0]])]

    common, scale = seed_scales(saved, v, _abs_diff)

    np.testing.assert_array_equal(common, [0, 10, 30])
    np.testing.assert_allclose(scale, [1.0, 2.0, 4.0])
    assert scale_at(common, scale, 15) == 2.0  # 10 and 30 are 5 and 15 away
    assert scale_at(common, scale, 20) == 2.0  # 10 is 10 away, 30 is 10 away
    assert scale_at(common, scale, 21) == 4.0
    assert scale_at(common, scale, 30) == 4.0


def test_the_seed_scale_of_a_pair_of_points_is_the_quadratic_mean():
    common, scale = np.array([0, 10]), np.array([0.3, 0.4])

    assert seed_scale_of_pair(common, scale, 0, 10) == pytest.approx(
        np.sqrt((0.09 + 0.16) / 2)
    )
    assert np.isnan(seed_scale_of_pair(common, scale, 0, np.nan))


def test_the_ratio_in_seed_scales_is_undefined_for_a_scale_at_or_below_zero_floor():
    import pandas as pd

    key = {"dataset": "d", "model": "m", "method": "saliency", "measure": "cosine"}
    rows = [
        key | {"point": 10, "ref_point": 0, "distance": 0.6},
        key | {"point": 10, "ref_point": 10, "distance": 0.6},
        key | {"point": np.nan, "ref_point": np.nan, "distance": np.nan},
    ]
    scales = {
        ("d", "m", "saliency", "cosine"): (np.array([0, 10]), np.array([0.3, 0.3]))
    }
    out = attach_seed_scale(pd.DataFrame(rows), scales)

    assert out["seed_scale"].iloc[0] == pytest.approx(0.3)
    assert out["in_seed_scale"].iloc[0] == pytest.approx(2.0)
    assert np.isnan(out["seed_scale"].iloc[2])

    zero = {("d", "m", "saliency", "cosine"): (np.array([0, 10]), np.array([0.0, 0.0]))}
    out = attach_seed_scale(pd.DataFrame(rows), zero)
    assert out["seed_scale"].iloc[0] == 0
    assert np.isnan(out["in_seed_scale"].iloc[0])

    other = attach_seed_scale(pd.DataFrame(rows), {})
    assert other["seed_scale"].isna().all()


_INDEX = {"holdout_min": 2, "patience": 1, "gl2": None}


def _local(seed=0, shape=(5, 8, 3)):
    return np.random.default_rng(seed).normal(size=shape)


def _main_stats(vectors, saved, replicate=None):
    rows = read(vectors, saved, _INDEX, 2, replicate)
    return np.array([[r.get(s, np.nan) for s in STATS] for r in rows])


def test_the_identity_resample_reads_as_the_main_reading():
    phi, rep = _local(0), _local(1)
    saved = np.array([0, 10, 20, 30, 40])
    counts = np.ones((1, 8), dtype=int)

    keys, got = bootstrap_stats(phi, rep, counts, saved, _INDEX, 2)
    want = _main_stats(np.abs(phi).mean(axis=1), saved, np.abs(rep).mean(axis=1))

    assert len(keys) == len(want)
    np.testing.assert_allclose(got[0], want, equal_nan=True)


def test_the_floor_is_the_full_sample_floor_in_every_resample():
    phi, rep = _local(0), _local(1)
    saved = np.array([0, 10, 20, 30, 40])
    counts = bootstrap_counts(0, 8, 5)
    full = read(np.abs(phi).mean(axis=1), saved, _INDEX, 2, np.abs(rep).mean(axis=1))
    floor = np.array([r["floor"] for r in full])

    _, got = bootstrap_stats(phi, rep, counts, saved, _INDEX, 2)
    _, dist = bootstrap_stats(phi, None, counts, saved, _INDEX, 2)
    i, j = STATS.index("distance"), STATS.index("in_floors")

    np.testing.assert_allclose(got[:, :, i], dist[:, :, i], equal_nan=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        want = dist[:, :, i] / floor
    want[:, ~(floor > 1e-12)] = np.nan
    np.testing.assert_allclose(got[:, :, j], want, equal_nan=True)


def test_the_fraction_is_withheld_when_the_full_sample_floor_covers_the_change():
    phi = _local(0)
    saved = np.array([0, 10, 20, 30, 40])
    counts = bootstrap_counts(0, 8, 4)
    rep = phi + 10.0  # a relative L2 floor far above any change

    keys, got = bootstrap_stats(phi, rep, counts, saved, _INDEX, 2)
    _, free = bootstrap_stats(phi, None, counts, saved, _INDEX, 2)
    f = STATS.index("fraction")
    cols = [
        c
        for c, (m, ref, ms) in enumerate(keys)
        if m == "relative_l2" and ref == "final" and _INDEX[ms] is not None
    ]

    assert np.isnan(got[:, cols, f]).all()
    assert np.isfinite(free[:, cols, f]).all()


def test_without_a_replicate_the_seed_scale_is_held_and_only_the_distance_moves():
    phi = _local(0)
    saved = np.array([0, 10, 20, 30, 40])
    counts = bootstrap_counts(0, 8, 4)
    keys, none = bootstrap_stats(phi, None, counts, saved, _INDEX, 2)
    scale = np.full(len(keys), 0.5)

    _, got = bootstrap_stats(phi, None, counts, saved, _INDEX, 2, scale)
    i, j = STATS.index("distance"), STATS.index("in_seed_scale")

    assert np.isnan(none[:, :, j]).all()
    np.testing.assert_allclose(got[:, :, j], got[:, :, i] / 0.5, equal_nan=True)


def test_the_band_is_the_2_5_and_97_5_percentiles_over_the_values_that_exist():
    values = np.concatenate([np.arange(101.0), [np.nan] * 5])

    assert band(values) == (pytest.approx(2.5), pytest.approx(97.5), 101)
    lo, hi, n = band(np.full(3, np.nan))
    assert np.isnan(lo) and np.isnan(hi) and n == 0


def test_the_resamples_are_reproducible_per_seed_and_each_has_as_many_rows():
    a = bootstrap_counts(3, 100, 20)

    np.testing.assert_array_equal(a, bootstrap_counts(3, 100, 20))
    assert not np.array_equal(a, bootstrap_counts(4, 100, 20))
    assert (a.sum(axis=1) == 100).all()


def test_a_rule_restores_the_least_loss_seen_up_to_where_it_fires():
    points = [1, 2, 3, 4, 5, 6]
    losses = [1.0, 0.5, 0.6, 0.4, 0.7, 0.8]
    assert restored_point(points, losses, 5) == 4
    assert restored_point(points, losses, 3) == 2
    assert restored_point(points, losses, None) is None


def test_the_milestones_keep_where_a_rule_fires_and_what_it_restores():
    # epoch 0 is the untrained model; the rules start at epoch 1
    points = list(range(0, 9))
    losses = [0.1, 1.0, 0.5, 0.6, 0.61, 0.62, 0.63, 0.3, 0.2]
    ms = milestone_points(points, losses, min_point=8)
    assert ms["patience"] is None or ms["patience_restored"] <= ms["patience"]
    assert ms["gl2"] == 3 and ms["gl2_restored"] == 2
    assert ms["holdout_min"] == 8
