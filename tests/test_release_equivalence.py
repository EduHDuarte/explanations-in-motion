"""The compact data against the full runs, on the real files. Skipped when the
full runs (``<runs>/full``) or the compact data (``data/``) are not there."""

import json
from pathlib import Path

import numpy as np
import pytest

from eim.experiments.metrics import global_vectors
from eim.experiments.paths import repo_root, runs_dir
from eim.release import LOCAL_ARRAY_FILES, PAIRS, SEEDS

FULL = runs_dir() / "full"
COMPACT = repo_root() / "data" / "runs" / "full"
RUNS = [(p, s) for p in PAIRS for s in SEEDS]

pytestmark = pytest.mark.skipif(
    not (FULL / PAIRS[0]).is_dir() or not COMPACT.is_dir(),
    reason="needs the full runs and data/",
)


def run_dirs(pair: str, seed: int) -> tuple[Path, Path]:
    return FULL / pair / f"seed-{seed}", COMPACT / pair / f"seed-{seed}"


@pytest.mark.parametrize(("pair", "seed"), RUNS, ids=[f"{p}-{s}" for p, s in RUNS])
def test_the_compact_run_has_the_global_vectors_of_the_full_run(pair, seed):
    full, compact = run_dirs(pair, seed)
    for name in LOCAL_ARRAY_FILES:
        f, c = np.load(full / name), np.load(compact / name)
        assert c.files == f.files
        for key in f.files:
            want = global_vectors(f[key]) if f[key].ndim == 3 else f[key]
            assert c[key].dtype == want.dtype, (name, key)
            if c[key].ndim == 2:
                assert np.array_equal(global_vectors(c[key]), c[key]), (name, key)
            assert np.array_equal(c[key], want), (name, key)
    for name in ("history.json", "permutation_replicate.npz"):
        assert (full / name).read_bytes() == (compact / name).read_bytes()
    meta = json.loads((full / "meta.json").read_text())
    meta.pop("y_explain", None)  # the Puma32H archives already leave it out
    assert json.loads((compact / "meta.json").read_text()) == meta
