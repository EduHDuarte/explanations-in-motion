import numpy as np
import pandas as pd
import pytest

from eim.thesis import paths, results, tolerance

ANALYSIS = paths.analysis_dir()
REAL = (ANALYSIS / "readings.csv").exists() and (ANALYSIS / "runs.csv").exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables and runs are absent")


def medians(rows):
    """A frame shaped as ``results.unit_medians``: (dataset, model, measure)
    to value, noise and k."""
    index = pd.MultiIndex.from_tuples(
        [r[:3] for r in rows], names=["dataset", "model", "measure"]
    )
    return pd.DataFrame(
        [r[3:] for r in rows], index=index, columns=["value", "noise", "k"]
    )


def test_the_gap_is_zero_at_perfect_agreement_and_grows_away_from_it():
    assert tolerance.gap("spearman", 1.0, 4) == 0.0
    assert tolerance.gap("spearman", 0.9, 4) == pytest.approx(0.1)
    assert tolerance.gap("jaccard", 8.0, 8) == 0.0
    assert tolerance.gap("jaccard", 6.0, 8) == pytest.approx(0.25)
    assert tolerance.gap("cosine", 3.5, 4) == 3.5
    assert tolerance.gap("relative_l2", 12.0, 4) == 12.0


def test_a_pair_is_stable_at_a_tolerance_equal_to_its_gap():
    med = medians(
        [
            ("a", "mlp", "cosine", 1.0, 2.0, 4),
            ("b", "mlp", "cosine", 5.0, 4.0, 4),
            ("c", "mlp", "cosine", 9.0, 1.0, 4),
            ("a", "mlp", "spearman", 0.95, 0.9, 4),
        ]
    )
    counts = tolerance.stable_counts(med, "cosine", [0.5, 1.0, 5.0, 8.9, 9.0])
    assert counts.tolist() == [0, 1, 2, 2, 3]


def test_the_band_is_the_median_over_the_pairs_of_the_gap_of_the_noise():
    med = medians(
        [
            ("a", "mlp", "jaccard", 2.0, 2.0, 2),
            ("b", "mlp", "jaccard", 4.0, 3.0, 4),
            ("c", "mlp", "jaccard", 7.0, 4.0, 8),
        ]
    )
    # gaps of the noise: 0, 0.25, 0.5
    assert tolerance.median_band(med, "jaccard") == pytest.approx(0.25)


def test_the_steps_start_at_zero_tolerance_and_end_with_every_pair():
    med = medians(
        [
            ("a", "mlp", "cosine", 0.0, 1.0, 4),
            ("b", "mlp", "cosine", 3.0, 1.0, 4),
        ]
    )
    x, y = tolerance.steps(med, "cosine")
    assert x[0] == 0.0 and y[0] == 1
    assert y[-1] == 2
    assert np.all(np.diff(y) >= 0)


@real
def test_the_counts_of_the_main_table():
    """At the minimum against the final explanation, with 5 repeats: the five
    pairs within 2 degrees, the 13 within 15 degrees, and the median band of
    the text, 3.0 degrees."""
    med = tolerance.main_medians()
    assert tolerance.stable_counts(med, "cosine", [2.0, 15.0]).tolist() == [5, 13]
    assert tolerance.stable_counts(med, "spearman", [0.05, 0.1]).tolist() == [9, 12]
    assert tolerance.median_band(med, "cosine") == pytest.approx(3.0, abs=0.05)
    assert tolerance.median_band(med, "relative_l2") == pytest.approx(8.1, abs=0.05)
    assert len(med) == 4 * len(results.pairs())
    # XGBoost on the synthetic dataset: 1.2 degrees, above its noise of 0.96
    sx = med.loc[("synthetic", "xgb", "cosine")]
    assert sx["value"] == pytest.approx(1.2, abs=0.05)
    assert sx["noise"] == pytest.approx(0.96, abs=0.005)
    assert sx["value"] - sx["noise"] > 0.0 and sx["value"] <= 2.0
