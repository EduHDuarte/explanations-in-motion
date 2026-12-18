"""Tests of the measures chapter's readings, toy example and resolution.

The measures are pinned to values worked out by hand, and the resolution
formulas to a brute force over every ranking of a few features.
"""

import itertools
import math

import numpy as np
import pytest

from eim.thesis import measures as ms

# --- the four measures ------------------------------------------------------


def test_spearman_ranks_ties_at_their_mean_and_is_undefined_for_a_constant():
    assert ms.spearman(np.array([1, 2, 3, 4]), np.array([10, 20, 30, 40])) == 1
    assert ms.spearman(np.array([4, 3, 2, 1]), np.array([1, 2, 3, 4])) == -1
    # one adjacent swap of four: 1 - 6 * 2 / (4 * 15)
    assert ms.spearman(np.array([1, 2, 4, 3]), np.array([1, 2, 3, 4])) == pytest.approx(
        0.8
    )
    assert math.isnan(ms.spearman(np.ones(4), np.arange(4.0)))


def test_cosine_ignores_a_positive_scale_and_is_undefined_for_a_zero_vector():
    a = np.array([3.0, 4.0])
    assert ms.cosine(2 * a, a) == pytest.approx(1)
    assert ms.cosine(np.array([1.0, 0]), np.array([0, 1.0])) == 0
    assert math.isnan(ms.cosine(np.zeros(2), a))


def test_relative_l2_divides_by_the_norm_of_the_reference():
    r = np.array([3.0, 4.0])
    assert ms.relative_l2(2 * r, r) == pytest.approx(1)
    assert ms.relative_l2(r, 2 * r) == pytest.approx(0.5)
    assert math.isnan(ms.relative_l2(r, np.zeros(2)))


def test_jaccard_ranks_by_signed_value_and_keeps_the_lower_index_on_ties():
    r = np.array([0.8, 0.09, 0.07, 0.04])
    assert ms.jaccard(np.array([0.8, 0.09, 0.07, 0.04]), r, 2) == 1
    assert ms.jaccard(np.array([0.8, 0.07, 0.09, 0.04]), r, 2) == pytest.approx(1 / 3)
    # three exact zeros: the top-2 of the first vector is {0, 1}
    assert ms.jaccard(np.zeros(4), np.array([0, 0, 0.5, 0.4]), 2) == 0
    with pytest.raises(ValueError):
        ms.jaccard(r, r, 5)


def test_jaccard_ranks_a_negative_entry_last():
    a = np.array([0.8, -0.5, 0.1, 0.05])
    assert ms.jaccard(a, np.array([0.8, 0.1, 0.05, -0.5]), 2) == pytest.approx(1 / 3)
    assert ms.jaccard(a, np.array([0.8, 0.0, 0.1, 0.05]), 2) == 1
    assert ms.in_common(a, np.array([0.8, 0.1, 0.05, -0.5]), 2) == 1


def test_spearman_with_a_tie_is_the_pearson_correlation_of_mean_ranks():
    # ranks (1.5, 1.5, 3, 4) against (1, 2, 3, 4): covariance 4.5 over
    # sqrt(4.5 * 5), the value scipy.stats.spearmanr gives
    a = np.array([1.0, 1.0, 2.0, 3.0])
    assert ms.spearman(a, np.arange(4.0)) == pytest.approx(4.5 / math.sqrt(22.5))


# --- the readings -----------------------------------------------------------


def test_the_angle_is_the_arccosine_of_the_cosine_in_degrees():
    a, r = np.array([1.0, 0.0]), np.array([1.0, 1.0])
    assert ms.angle(a, r) == pytest.approx(45)
    assert ms.angle(2 * r, r) == pytest.approx(0, abs=1e-6)
    # exact for a small angle, where arccos of a cosine rounded to 1 is not
    t = 1e-9
    assert ms.angle(np.array([np.cos(t), np.sin(t)]), np.array([1.0, 0.0])) == (
        pytest.approx(np.degrees(t), rel=1e-6)
    )


def test_the_features_in_common_are_the_jaccard_index_undone():
    r = np.array([0.8, 0.09, 0.07, 0.04])
    a = np.array([0.8, 0.07, 0.09, 0.04])
    assert ms.in_common(a, r, 2) == 1
    assert ms.in_common(r, r, 2) == 2
    j = ms.jaccard(a, r, 2)
    assert ms.in_common(a, r, 2) == pytest.approx(2 * 2 * j / (1 + j))


def test_the_features_in_common_match_the_jaccard_index_on_every_pair_of_sets():
    for p, k in ((4, 2), (6, 3)):
        for a in itertools.combinations(range(p), k):
            for b in itertools.combinations(range(p), k):
                va, vb = np.zeros(p), np.zeros(p)
                va[list(a)] = vb[list(b)] = 1.0
                va += 1e-3 * np.arange(p)  # no ties
                vb += 1e-3 * np.arange(p)
                assert ms.in_common(va, vb, k) == len(set(a) & set(b))


def test_a_change_of_scale_alone_is_one_minus_one_over_the_norm_ratio_away():
    r = np.array([0.3, 0.1, 0.8])
    for g in (1.48, 1.73, 0.91, 0.96, 1.02, 1.32, 0.5):
        a = r / g  # the reference is g times the vector
        assert ms.relative_l2(a, r) == pytest.approx(abs(1 - 1 / g))
    # the numbers of the text: 32% for 1.48, 100% for a doubled vector, and on
    # XGBoost at most 10% for norm ratios of 0.91 to 1.02, 24% for 1.32
    assert pytest.approx(0.32, abs=0.005) == 1 - 1 / 1.48
    assert pytest.approx(0.42, abs=0.005) == 1 - 1 / 1.73
    assert ms.relative_l2(2 * r, r) == pytest.approx(1)
    assert max(abs(1 - 1 / g) for g in (0.91, 0.96, 1.02)) == pytest.approx(
        0.099, abs=0.001
    )
    assert pytest.approx(0.24, abs=0.005) == 1 - 1 / 1.32


def test_the_cosines_of_the_text_as_angles():
    assert np.degrees(np.arccos(0.98)) == pytest.approx(11.5, abs=0.05)
    assert np.degrees(np.arccos(0.99)) == pytest.approx(8.1, abs=0.05)
    assert np.degrees(np.arccos(0.999)) == pytest.approx(2.6, abs=0.05)


# --- the toy example --------------------------------------------------------


def test_each_case_changes_one_aspect_of_the_reference():
    r = ms.REFERENCE
    cases = {c.key: c.vector for c in ms.CASES}
    assert list(cases) == ["scale", "inside", "tail", "composition", "shape"]
    assert np.allclose(cases["scale"], 2 * r)
    assert np.allclose(cases["inside"], r[[1, 0, 2, 3]])
    assert np.allclose(cases["tail"], r[[0, 1, 3, 2]])
    assert np.allclose(cases["composition"], r[[0, 2, 1, 3]])
    # the shape case keeps the order and the sum, and moves weight to x2
    shape = cases["shape"]
    assert np.all(np.diff(shape) < 0) and shape.sum() == pytest.approx(r.sum())


def test_toy_rows_give_each_reading():
    rows = {row["key"]: row for row in ms.toy_rows()}
    assert rows["scale"]["spearman"] == 1
    assert rows["scale"]["in_common"] == 2
    assert rows["scale"]["angle"] == pytest.approx(0, abs=1e-6)
    assert rows["scale"]["relative_l2"] == pytest.approx(100)
    assert "norm_ratio" not in rows["scale"]
    assert rows["inside"]["spearman"] == pytest.approx(0.8)
    assert rows["inside"]["in_common"] == 2
    assert rows["inside"]["angle"] == pytest.approx(76.7, abs=0.05)
    assert rows["inside"]["relative_l2"] == pytest.approx(124.1, abs=0.05)
    assert rows["tail"]["spearman"] == pytest.approx(0.8)
    assert rows["tail"]["angle"] == pytest.approx(3.0, abs=0.05)
    assert rows["tail"]["relative_l2"] == pytest.approx(5.2, abs=0.05)
    assert rows["composition"]["in_common"] == 1
    assert rows["composition"]["angle"] == pytest.approx(2.0, abs=0.05)
    assert rows["shape"]["spearman"] == 1
    assert rows["shape"]["in_common"] == 2
    assert rows["shape"]["angle"] == pytest.approx(5.2, abs=0.05)
    assert rows["shape"]["relative_l2"] == pytest.approx(9.1, abs=0.05)


def test_toy_table_is_a_tabular_in_the_readings(tmp_path):
    text = ms.write_toy_table(tmp_path / "toy.tex").read_text()
    assert text.startswith("\\begin{tabular}") and "\\end{tabular}" in text
    body = [line for line in text.splitlines() if line.endswith("\\\\")]
    assert len(body) == 1 + len(ms.CASES) + 1  # header, cases, reference
    assert "$\\rho$ & top-2 in common & angle & rel.\\ L2 \\\\" in text
    assert "norm ratio" not in text
    assert (
        "reference $r$ & (0.80, 0.09, 0.07, 0.04) & 1 & 2 of 2 & 0.0$^\\circ$"
        " & 0.0\\% \\\\"
    ) in text
    assert "composition & (0.80, 0.07, 0.09, 0.04) & 0.8 & 1 of 2" in text
    assert "76.7$^\\circ$ & 124\\%" in text


# --- resolution -------------------------------------------------------------


def test_k_is_a_quarter_of_the_features_rounded_up_at_least_two():
    assert [ms.jaccard_k(p) for p in (4, 8, 14, 18, 20, 30, 32, 43, 57)] == [
        2,
        2,
        4,
        5,
        5,
        8,
        8,
        11,
        15,
    ]


def test_largest_spearman_below_one_matches_a_brute_force():
    for p in (3, 4, 5, 6):
        ref = np.arange(p)
        values = {
            round(ms.spearman(np.array(perm), ref), 12)
            for perm in itertools.permutations(range(p))
        }
        below = max(v for v in values if v < 1)
        assert below == pytest.approx(ms.spearman_below_one(p))
    assert ms.spearman_below_one(4) == pytest.approx(0.8)


def test_one_swap_on_spambase_moves_the_spearman_correlation_by_six_and_a_half_e5():
    assert 1 - ms.spearman_below_one(57) == pytest.approx(6.5e-5, abs=5e-7)


def test_spearman_takes_eleven_values_with_four_features():
    ref = np.arange(4)
    values = {
        round(ms.spearman(np.array(perm), ref), 12)
        for perm in itertools.permutations(range(4))
    }
    assert sorted(values) == pytest.approx([-1 + 0.2 * i for i in range(11)])
