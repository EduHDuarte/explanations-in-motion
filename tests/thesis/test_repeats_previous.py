from pathlib import Path

import pytest

from eim.thesis import repeats_previous as previous
from eim.thesis import results

EXPECTED_TABLES = Path(__file__).resolve().parents[1] / "expected" / "tables"
REAL = (previous.root() / "n5" / "analysis" / "readings.csv").exists() and (
    EXPECTED_TABLES / "results-readings-previous-holdout_min.tex"
).exists()
real = pytest.mark.skipif(not REAL, reason="the 5-repeat readings are absent")


@real
def test_five_repeats_give_the_counts_and_the_table_of_the_previous_point(tmp_path):
    """Fed with the 5-repeat vectors, the module reproduces the counts within
    the noise band against the previous point (rho 13, top-k 14, angle 13, L2
    13 of 14) and the appendix table."""
    data = previous.inputs("n5")
    assert results.noise_counts(data["units"]) == {
        "spearman": (13, 14),
        "jaccard": (14, 14),
        "cosine": (13, 14),
        "relative_l2": (13, 14),
    }
    table = previous.write_table(data, tmp_path / "table.tex")
    want = EXPECTED_TABLES / "results-readings-previous-holdout_min.tex"
    assert table.read_text() == want.read_text()
