import numpy as np

from eim.experiments.explore import in_first_third, median_difference, rise, roughness

POINTS = np.arange(0, 6)
LOSS = np.array([1.0, 0.5, 0.4, 0.5, 0.6, 0.9])


def test_rise_is_relative_to_the_least_loss_within_the_budget():
    # least loss up to point 4 is 0.4; the loss at 4 is 0.6
    assert np.isclose(rise(POINTS, LOSS, 4), 0.5)


def test_roughness_is_the_median_step_over_the_least_loss_within_the_budget():
    # steps up to point 4: 0.5, 0.1, 0.1, 0.1 -> median 0.1; least loss 0.4
    assert np.isclose(roughness(POINTS, LOSS, 4), 0.25)


def test_first_third_counts_minima_at_or_before_a_third_of_the_ceiling():
    assert in_first_third([100, 3333, 3334, 9000], ceiling=10_000) == 2


def test_median_difference_is_not_the_median_of_the_differences():
    model, reference = [0.9, 0.6, 0.5], [0.5, 0.4, 0.9]
    assert np.isclose(median_difference(model, reference), 0.1)
    assert np.median(np.subtract(model, reference)) != 0.1  # it is 0.2
