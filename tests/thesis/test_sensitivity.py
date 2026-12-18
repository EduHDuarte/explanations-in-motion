import numpy as np
import pytest

from eim.thesis import budget_shorter, paths, results, sensitivity

N5 = sensitivity.reduced_runs("n5")
N50 = sensitivity.reduced_runs("n50")
VECTORS = paths.data_dir() / "analysis" / "permutation-repeats-50-two-thirds"
real = pytest.mark.skipif(
    not (N5.exists() and N50.exists()),
    reason="the reduced runs of the shorter budget are absent",
)


def test_the_sensitivity_table_counts_the_pairs_above_the_median_band(tmp_path):
    def counts(a, b, c, d):
        return dict(
            zip(
                results.READINGS,
                [(14 - a, 14), (14 - b, 14), (14 - c, 14), (14 - d, 14)],
                strict=True,
            )
        )

    corners = {
        ("5", "3"): counts(5, 5, 9, 11),
        ("5", "2"): counts(3, 2, 3, 8),
        ("50", "3"): counts(12, 9, 14, 14),
        ("50", "2"): counts(1, 2, 3, 4),
    }
    text = sensitivity.write_sensitivity_table(corners, tmp_path / "t.tex").read_text()
    rows = text.splitlines()
    assert rows[3] == "reading & 3$\\times$ & 2$\\times$ & 3$\\times$ & 2$\\times$ \\\\"
    assert rows[5] == "$\\rho$ & 5 & 3 & 12 & 1 \\\\"
    assert rows[8] == "rel.\\ L2 & 11 & 8 & 14 & 4 \\\\"


@real
def test_five_repeats_at_the_shorter_budget_give_the_counts_of_that_corner():
    """The reduced runs with the 5 repeats of the runs, at the points of the
    shorter budget, give the counts that the recorded runs give."""
    want = {
        "spearman": (11, 14),
        "jaccard": (12, 14),
        "cosine": (11, 14),
        "relative_l2": (6, 14),
    }
    assert budget_shorter.compare(root=N5)["short_within"] == want
    assert budget_shorter.compare()["short_within"] == want


@real
def test_the_reduced_runs_end_at_the_points_of_the_shorter_budget():
    """The minimum and the last point chosen by ``eim.experiments.repeats`` are
    those that ``budget_shorter`` picks on the recorded runs."""
    runs = results.load("runs")
    recorded = budget_shorter.shortened_runs(runs)
    for root in (N5, N50):
        reduced = budget_shorter.shortened_runs(runs, root=root)
        assert (
            reduced["holdout_min_point"].tolist()
            == recorded["holdout_min_point"].tolist()
        )
        assert reduced["budget"].tolist() == recorded["budget"].tolist()
    if VECTORS.exists():
        for _, run in recorded.iterrows():
            d = results.run_dir(run["dataset"], run["model"], int(run["seed"]))
            points = np.load(d / "explanations.npz")["points"]
            z = np.load(
                VECTORS / f"{run['dataset']}-{run['model']}" / f"seed-{run['seed']}.npz"
            )
            assert int(z["min_point"]) == run["holdout_min_point"]
            assert int(z["final_point"]) == points[points <= run["budget"]][-1]
