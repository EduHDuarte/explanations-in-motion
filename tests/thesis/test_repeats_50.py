from pathlib import Path

import pytest

from eim.thesis import repeats

EXPECTED_TABLES = Path(__file__).resolve().parents[1] / "expected" / "tables"
REAL = (repeats.root() / "n5" / "analysis" / "readings.csv").exists() and (
    EXPECTED_TABLES / "results-milestones.tex"
).exists()
real = pytest.mark.skipif(not REAL, reason="the 5-repeat readings are absent")


@real
def test_five_repeats_give_the_counts_and_the_table_of_the_main_text(tmp_path):
    """Fed with the 5-repeat vectors, the module reproduces the counts within
    the noise band of the thesis (rho 9, top-k 9, angle 5, L2 3 of 14) and the
    main table."""
    data = repeats.inputs("n5")
    assert repeats.counts(data) == {
        "spearman": (9, 14),
        "jaccard": (9, 14),
        "cosine": (5, 14),
        "relative_l2": (3, 14),
    }
    table = repeats.write_table(data, tmp_path / "table.tex")
    assert table.read_text() == (EXPECTED_TABLES / "results-milestones.tex").read_text()
