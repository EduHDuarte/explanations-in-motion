import numpy as np
import pandas as pd
import pytest

from eim.experiments.analysis import run_rows
from eim.experiments.paths import analysis_dir
from eim.experiments.repeats import RUNS, saved_vectors
from eim.experiments.repeats_tables import reduced_run

ANALYSIS = analysis_dir() / "full" / "readings.csv"
RUN_IDS = [("iris", "xgb", 0), ("adult", "xgb", 3), ("breast_cancer", "mlp", 1)]


@pytest.mark.skipif(not ANALYSIS.exists(), reason="needs the runs and their analysis")
def test_reduced_runs_give_the_readings_of_the_whole_analysis(tmp_path):
    """The minimum against the final explanation, in the four measures, with
    the floor, is the same from the two saved points as from the whole run."""
    whole = pd.read_csv(ANALYSIS)
    keys = ["dataset", "model", "seed", "method", "measure", "reference", "milestone"]
    for dataset, model, seed in RUN_IDS:
        run_dir = RUNS / f"{dataset}-{model}" / f"seed-{seed}"
        dest = tmp_path / f"{dataset}-{model}" / f"seed-{seed}"
        reduced_run(run_dir, saved_vectors(run_dir), dest)
        got = pd.DataFrame(run_rows(dest)[0])
        want = whole[
            (whole["dataset"] == dataset)
            & (whole["model"] == model)
            & (whole["seed"] == seed)
        ]
        pick = lambda t: t[  # noqa: E731
            (t["method"] == "permutation")
            & (t["reference"] == "final")
            & (t["milestone"] == "holdout_min")
        ].set_index(keys)[["point", "ref_point", "distance", "floor"]]
        a, b = pick(got), pick(want)
        assert len(b) == 4
        np.testing.assert_allclose(
            a.loc[b.index].to_numpy(float),
            b.to_numpy(float),
            equal_nan=True,
            rtol=1e-12,
        )
