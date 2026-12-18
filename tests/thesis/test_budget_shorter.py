import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eim.thesis import budget_shorter as bs
from eim.thesis import paths, results

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and RUNS.exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


def _run(tmp_path, points, losses, budget, min_point, seed=0):
    """One Iris run on disk: the explanation at the i-th recorded point is
    (1, i), its replicate (1, i + 0.1); the validation loss is recorded at
    every training point from 0 to the budget."""
    d = results.run_dir("iris", "mlp", seed, tmp_path)
    d.mkdir(parents=True, exist_ok=True)
    a = np.array([[1.0, float(i)] for i in range(len(points))])
    np.savez(d / "explanations.npz", points=np.array(points), permutation=a)
    np.savez(
        d / "permutation_replicate.npz",
        points=np.array(points),
        permutation=a + np.array([0.0, 0.1]),
    )
    hist = {"points": list(range(len(losses))), "holdout": losses}
    (d / "history.json").write_text(json.dumps(hist))
    runs = pd.DataFrame(
        [
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": seed,
                "budget": budget,
                "jaccard_k": 2,
                "holdout_min_point": min_point,
                "patience_point": np.nan,
                "gl2_point": np.nan,
                "after_min": 1 - min_point / budget,
            }
        ]
    )
    return a, runs


LOSSES = [5.0, 4.0, 3.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # points 0 to 10


def test_the_shorter_budget_is_a_rounded_share_of_the_budget():
    assert bs.shorter_budget(51, 2 / 3) == 34
    assert bs.shorter_budget(168, 2 / 3) == 112
    assert bs.shorter_budget(51, 1) == 51


def test_the_minimum_within_the_budget_is_the_least_loss_up_to_it(tmp_path):
    _run(tmp_path, range(11), LOSSES, 10, 6)
    d = results.run_dir("iris", "mlp", 0, tmp_path)
    assert bs.minimum_within(d, 10) == (6, 6)
    # the global minimum falls after the budget: the least loss within it
    assert bs.minimum_within(d, 5) == (3, 3)


def test_the_minimum_within_the_budget_is_a_recorded_point(tmp_path):
    # the least loss up to 5 is at point 3, which is not recorded; the least
    # recorded one is point 2 (loss 3.0 ties with 4, the earlier point wins)
    _run(tmp_path, (0, 2, 4, 6, 8, 10), LOSSES, 10, 6)
    d = results.run_dir("iris", "mlp", 0, tmp_path)
    assert bs.minimum_within(d, 5) == (2, 3)


def test_shortened_runs_keep_the_minimum_when_it_falls_within_the_budget(tmp_path):
    _, runs = _run(tmp_path, range(11), LOSSES, 9, 6)
    short = bs.shortened_runs(runs, tmp_path, share=1)
    assert short["budget"].tolist() == [9]
    assert short["holdout_min_point"].tolist() == [6]
    assert short["moved"].tolist() == [False]
    assert short["after_min"].tolist() == pytest.approx([1 - 6 / 9])


def test_shortened_runs_move_a_minimum_that_falls_after_the_budget(tmp_path):
    _, runs = _run(tmp_path, range(11), LOSSES, 9, 6)
    short = bs.shortened_runs(runs, tmp_path, share=2 / 3)
    assert short["budget"].tolist() == [6]
    # budget 6 holds the global minimum at 6 itself, so it does not move
    assert short["holdout_min_point"].tolist() == [6]
    short = bs.shortened_runs(runs, tmp_path, share=5 / 9)
    assert short["budget"].tolist() == [5]
    assert short["holdout_min_point"].tolist() == [3]
    assert short["moved"].tolist() == [True]
    assert short["unrecorded_min"].tolist() == [False]


def test_the_pairs_must_share_one_budget(tmp_path):
    _, a = _run(tmp_path, range(11), LOSSES, 9, 6, seed=0)
    _, b = _run(tmp_path, range(11), LOSSES, 10, 6, seed=1)
    with pytest.raises(ValueError):
        bs.shortened_runs(pd.concat([a, b]), tmp_path)


def test_the_readings_end_at_the_last_recorded_point_within_the_budget(tmp_path):
    a, runs = _run(tmp_path, (0, 2, 4, 6, 8, 10), LOSSES, 10, 2)
    short = runs.assign(budget=5, holdout_min_point=2)
    rows = bs.readings_within(short, tmp_path)
    l2 = rows[rows["measure"] == "relative_l2"].iloc[0]
    assert (l2["point"], l2["ref_point"]) == (2, 4)
    # the recorded points are indices 1 and 2: (1, 1) and (1, 2)
    assert l2["distance"] == pytest.approx(1 / np.linalg.norm(a[2]))
    # the floor: the replicate distance is 0.1 over the norm of the replicate,
    # at the minimum (index 1) and at the final point (index 2)
    gaps = [0.1 / np.linalg.norm(a[i] + [0.0, 0.1]) for i in (1, 2)]
    assert l2["floor"] == pytest.approx(np.sqrt((gaps[0] ** 2 + gaps[1] ** 2) / 2))
    assert set(rows["measure"]) == set(results.READINGS)
    assert set(rows["reference"]) == {"final"}


def test_a_minimum_at_the_last_point_within_the_budget_has_no_reading(tmp_path):
    _, runs = _run(tmp_path, range(11), LOSSES, 3, 3)
    rows = bs.readings_within(runs, tmp_path)
    assert (rows["point"] == rows["ref_point"]).all()
    assert results.select(rows, "cosine", "final", "holdout_min").empty


def test_the_noise_of_the_l2_distance_ends_at_the_budget(tmp_path):
    a, runs = _run(tmp_path, range(11), LOSSES, 9, 6)
    short = runs.assign(budget=8, holdout_min_point=6)
    noise = results.l2_noise_rows(short, tmp_path, limit="budget")
    assert noise["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[8]))
    whole = results.l2_noise_rows(short, tmp_path)
    assert whole["noise"].iloc[0] == pytest.approx(100 * 0.1 / np.linalg.norm(a[10]))


def test_the_norm_ratio_ends_at_the_budget(tmp_path):
    a, runs = _run(tmp_path, range(11), LOSSES, 9, 6)
    short = runs.assign(budget=8, holdout_min_point=6)
    sizes = results.size_rows(short, tmp_path, limit="budget")
    assert sizes["norm_ratio"].iloc[0] == pytest.approx(
        np.linalg.norm(a[8]) / np.linalg.norm(a[6])
    )


def test_the_sides_of_the_band_say_which_pairs_are_within_the_noise():
    rows = pd.DataFrame(
        [
            {
                "dataset": "iris",
                "model": "mlp",
                "seed": s,
                "measure": m,
                "k": 2,
                "value": v,
                "noise": n,
            }
            for s in (0, 1)
            for m, v, n in (("spearman", 0.9, 0.8), ("cosine", 5.0, 2.0))
        ]
    )
    sides = bs.sides(rows)
    assert sides[("iris", "mlp", "spearman")] is True
    assert sides[("iris", "mlp", "cosine")] is False


@real
def test_the_whole_budget_gives_back_the_minimum_of_every_run():
    runs = results.load("runs")
    runs = runs[runs["dataset"].isin(results.DATASETS)]
    short = bs.shortened_runs(runs, share=1)
    assert short["holdout_min_point"].tolist() == runs["holdout_min_point"].tolist()
    assert short["budget"].tolist() == runs["budget"].tolist()
    assert not short["moved"].any()


@real
def test_the_whole_budget_reproduces_the_readings_of_the_analysis():
    runs, readings = results.load("runs"), results.load("readings")
    short = bs.shortened_runs(runs, share=1)
    mine = bs.readings_within(short)
    theirs = results.select(results.body(readings), "cosine", "final", "holdout_min")
    for measure in results.READINGS:
        a = results.select(mine, measure, "final", "holdout_min")
        b = results.select(results.body(readings), measure, "final", "holdout_min")
        key = ["dataset", "model", "seed"]
        a, b = a.set_index(key).sort_index(), b.set_index(key).sort_index()
        assert a.index.equals(b.index)
        for column in ("point", "ref_point", "distance", "floor"):
            np.testing.assert_allclose(
                a[column].to_numpy(float),
                b[column].to_numpy(float),
                rtol=1e-9,
                atol=1e-12,
            )
    assert len(theirs) > 0


@real
def test_the_whole_budget_reproduces_the_main_table(tmp_path):
    path = bs.write_table(tmp_path / "t.tex", share=1)
    expected = Path(__file__).resolve().parents[1] / "expected" / "tables"
    assert path.read_text() == (expected / "results-milestones.tex").read_text()


@real
def test_the_whole_budget_reproduces_the_noise_counts_of_the_main_table():
    counts = bs.compare(share=1)
    assert counts["short_within"] == counts["full_within"]
    assert counts["full_within"] == {
        "spearman": (9, 14),
        "jaccard": (9, 14),
        "cosine": (5, 14),
        "relative_l2": (3, 14),
    }
