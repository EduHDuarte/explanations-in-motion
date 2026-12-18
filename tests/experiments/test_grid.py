import numpy as np

from eim.experiments.grid import saved_points


def test_saved_points_are_dense_to_five_percent_then_about_a_hundred_with_the_minimum():
    pts = saved_points(budget=10_000, min_point=1234, start=0)

    assert pts[0] == 0 and pts[-1] == 10_000 and 1234 in pts
    np.testing.assert_array_equal(pts[pts <= 500], np.arange(0, 501))
    assert 99 <= len(pts[pts > 500]) <= 101
    assert np.all(np.diff(pts) > 0)


def test_a_short_budget_saves_every_point():
    np.testing.assert_array_equal(saved_points(51, 17, start=0), np.arange(0, 52))
    np.testing.assert_array_equal(saved_points(72, 24, start=1), np.arange(1, 73))
