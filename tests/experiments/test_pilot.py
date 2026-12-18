import numpy as np

from eim.experiments.pilot import budget


def test_global_budget_is_three_times_the_point_of_the_minimum():
    # MLP points start at 0; the minimum is at epoch 4.
    points = np.arange(0, 21)
    losses = np.r_[np.linspace(1.0, 0.2, 5), np.linspace(0.25, 0.9, 16)]

    b = budget(points, losses, ceiling=20)

    assert (b["min_point"], b["budget"], b["status"]) == (4, 12, "ok")


def test_literal_budget_can_stop_at_an_early_bump_and_global_does_not():
    points = np.arange(1, 31)  # XGBoost points start at 1
    losses = np.r_[
        [1.0, 0.5, 0.6, 0.7, 0.8, 0.9],
        np.linspace(0.45, 0.1, 6),
        np.linspace(0.12, 0.5, 18),
    ]

    b = budget(points, losses, ceiling=30)

    assert b["literal_budget"] == 6
    assert (b["min_point"], b["budget"]) == (12, 30)


def test_a_minimum_past_the_first_third_or_at_the_end_caps_the_budget_at_the_ceiling():
    points = np.arange(0, 31)
    rising_late = np.r_[np.linspace(1.0, 0.1, 21), np.linspace(0.2, 0.3, 10)]
    falling = np.linspace(1.0, 0.1, 31)

    late = budget(points, rising_late, ceiling=30)
    never = budget(points, falling, ceiling=30)

    assert (late["budget"], late["status"]) == (30, "min_after_first_third")
    assert (never["budget"], never["status"]) == (30, "no_rise")
    assert never["literal_budget"] is None


def test_three_times_the_minimum_equal_to_the_ceiling_still_fits():
    points = np.arange(0, 31)
    losses = np.r_[np.linspace(1.0, 0.1, 11), np.linspace(0.2, 0.5, 20)]

    assert budget(points, losses, ceiling=30)["budget"] == 30
    assert budget(points, losses, ceiling=30)["status"] == "ok"
