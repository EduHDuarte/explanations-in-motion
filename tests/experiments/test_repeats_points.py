import json

import numpy as np
import pytest

from eim.experiments.repeats import (
    RUNS,
    parse_share,
    points_within,
    previous_point,
    saved_vectors,
    whole_run_points,
)
from eim.experiments.repeats_tables import reduced_run

LOSSES = [5.0, 4.0, 3.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # points 0 to 10


def _run(tmp_path, recorded, min_point=6, budget=10):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "meta.json").write_text(
        json.dumps({"budget": budget, "min_point": min_point})
    )
    hist = {"points": list(range(11)), "holdout": LOSSES}
    (tmp_path / "history.json").write_text(json.dumps(hist))
    pts = np.array(recorded)
    a = np.stack([[1.0, float(p)] for p in pts])
    np.savez(tmp_path / "explanations.npz", points=pts, permutation=a)
    np.savez(tmp_path / "permutation_replicate.npz", points=pts, permutation=a + 0.1)
    return tmp_path


def test_the_points_of_a_share_are_the_least_loss_and_the_last_recorded_point(tmp_path):
    d = _run(tmp_path, (0, 2, 4, 6, 8, 10))
    # budget round(10 * 0.5) = 5: recorded 0, 2, 4; the loss of 2 and 4 ties at
    # 3.0 and point 2 (the earlier one) wins
    assert points_within(d, 0.5) == {"min": 2, "final": 4}
    assert points_within(d, 1) == {"min": 6, "final": 10}
    # the minimum is the last point: the seed has no reading
    assert points_within(d, 0.6) == {"min": 6, "final": 6}
    assert whole_run_points(d) == {"min": 6, "final": 10}


def test_the_share_two_thirds_is_the_float_of_the_thesis_code():
    assert parse_share("2/3") == 2 / 3
    assert parse_share("0.5") == 0.5
    assert parse_share(None) is None


def test_the_reduced_run_keeps_the_vectors_at_the_chosen_points(tmp_path):
    d = _run(tmp_path / "run", (0, 2, 4, 6, 8, 10))
    points = points_within(d, 0.5)
    reduced_run(d, saved_vectors(d, points), tmp_path / "out", points)
    z = np.load(tmp_path / "out" / "explanations.npz")
    assert z["points"].tolist() == [2, 4]
    assert z["permutation"].tolist() == [[1.0, 2.0], [1.0, 4.0]]
    r = np.load(tmp_path / "out" / "permutation_replicate.npz")
    assert r["permutation"][1].tolist() == pytest.approx([1.1, 4.1])


@pytest.mark.skipif(not RUNS.exists(), reason="needs the runs")
def test_the_whole_budget_gives_the_minimum_and_the_last_point_of_every_run():
    for d in sorted(RUNS.glob("*/seed-*"))[:40]:
        assert points_within(d, 1) == whole_run_points(d)


def test_the_previous_point_is_the_recorded_one_before_the_minimum(tmp_path):
    d = _run(tmp_path / "run", (0, 2, 4, 6, 8, 10), min_point=6)
    assert previous_point(d) == 4
    d = _run(tmp_path / "first", (6, 8, 10), min_point=6)
    with pytest.raises(ValueError):
        previous_point(d)


def test_the_reduced_run_holds_the_previous_point_with_its_vectors(tmp_path):
    d = _run(tmp_path / "run", (0, 2, 4, 6, 8, 10), min_point=6)
    points = whole_run_points(d) | {"previous": previous_point(d)}
    reduced_run(d, saved_vectors(d, points), tmp_path / "out", points)
    z = np.load(tmp_path / "out" / "explanations.npz")
    assert z["points"].tolist() == [4, 6, 10]
    assert z["permutation"][:, 1].tolist() == [4.0, 6.0, 10.0]
