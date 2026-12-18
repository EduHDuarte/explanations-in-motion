import numpy as np
import pytest

from eim.experiments.metrics import (
    cosine,
    global_vectors,
    jaccard_topk,
    relative_l2,
    spearman,
)

# Toy vectors, each compared with the previous: scale x2, then ranks 3-4
# swapped.
A0 = np.array([0.40, 0.30, 0.20, 0.10])
A1 = 2 * A0
A2 = np.array([0.80, 0.60, 0.20, 0.40])


def test_measures_reproduce_the_seminar_table():
    assert spearman(A1, A0) == pytest.approx(1.0)
    assert cosine(A1, A0) == pytest.approx(1.0)
    assert relative_l2(A1, A0) == pytest.approx(1.0)
    assert spearman(A2, A1) == pytest.approx(0.8)
    assert cosine(A2, A1) == pytest.approx(0.967, abs=5e-4)
    assert relative_l2(A2, A1) == pytest.approx(0.258, abs=5e-4)
    assert jaccard_topk(A2, A1, k=2) == pytest.approx(1.0)


def test_relative_l2_divides_by_the_reference_norm():
    assert relative_l2(A0, A1) == pytest.approx(0.5)


def test_spearman_gives_ties_their_mean_rank():
    # ranks (1.5, 1.5, 3) against (1, 2, 3)
    assert spearman(np.array([1.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])) == (
        pytest.approx(np.corrcoef([1.5, 1.5, 3], [1, 2, 3])[0, 1])
    )


def test_jaccard_ranks_by_signed_value_and_breaks_ties_by_lower_index():
    a = np.array([9.0, 8.0, 1.0, 0.0])
    b = np.array([9.0, 0.0, 8.0, 1.0])
    assert jaccard_topk(a, b, k=2) == pytest.approx(1 / 3)
    z = np.array([5.0, 0.0, 0.0, 0.0])
    assert jaccard_topk(z, z[::-1], k=2) == pytest.approx(1 / 3)


def test_jaccard_ranks_a_negative_entry_last():
    a = np.array([9.0, -8.0, 1.0, 0.5])
    assert jaccard_topk(a, np.array([9.0, 1.0, 0.5, -8.0]), k=2) == pytest.approx(1 / 3)
    assert jaccard_topk(a, np.array([9.0, 0.0, 1.0, 0.5]), k=2) == 1.0


def test_global_vector_is_the_mean_absolute_value_over_rows():
    e = np.array([[[1.0, -2.0], [-3.0, 0.0]]])
    np.testing.assert_allclose(global_vectors(e), [[2.0, 1.0]])
