import json
from pathlib import Path

import pytest

from eim.thesis import datasets, paths

SIZES = {
    "iris": ("multiclass", 120, 30, 4),
    "vehicle": ("multiclass", 676, 170, 18),
    "breast_cancer": ("binary", 455, 114, 30),
    "spambase": ("binary", 3680, 921, 57),
    "synthetic": ("binary", 6400, 1600, 20),
    "adult": ("binary", 26048, 6513, 108),
    "puma32h": ("regression", 6553, 1639, 32),
}


def _write(root, dataset, model, task, n_train, n_holdout, n_features):
    d = root / f"{dataset}-{model}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": model,
        "dataset": dataset,
        "seed": 0,
        "task": task,
        "n_train": n_train,
        "n_holdout": n_holdout,
        "n_features": n_features,
    }
    (d / "meta.json").write_text(json.dumps(meta))


@pytest.fixture
def runs(tmp_path):
    for dataset, sizes in SIZES.items():
        for model in ("mlp", "xgb"):
            _write(tmp_path, dataset, model, *sizes)
    return tmp_path


def test_one_row_per_dataset_in_the_chapter_order_with_sparse_parity_last(runs):
    rows = datasets.table_rows(runs)
    assert [r["dataset"] for r in rows] == [
        "Iris",
        "Vehicle",
        "Breast Cancer",
        "Spambase",
        "Synthetic",
        "Adult",
        "Puma32H",
        "Sparse parity",
    ]


def test_sizes_come_from_the_runs_and_rows_are_their_sum(runs):
    adult = datasets.table_rows(runs)[5]
    assert adult == {
        "dataset": "Adult",
        "source": "UCI",
        "rows": "32,561",
        "training": "26,048",
        "holdout": "6,513",
        "features": "14",
        "inputs": "108",
        "task": "2 classes",
    }


def test_task_shows_the_number_of_classes_or_regression(runs):
    tasks = {r["dataset"]: r["task"] for r in datasets.table_rows(runs)}
    assert tasks["Iris"] == "3 classes"
    assert tasks["Vehicle"] == "4 classes"
    assert tasks["Puma32H"] == "regression"
    assert tasks["Breast Cancer"] == tasks["Sparse parity"] == "2 classes"


def test_sources_are_those_of_the_chapter(runs):
    sources = {r["dataset"]: r["source"] for r in datasets.table_rows(runs)}
    assert sources == {
        "Iris": "scikit-learn",
        "Vehicle": "OpenML 54",
        "Breast Cancer": "scikit-learn",
        "Spambase": "OpenML 44",
        "Synthetic": "generated",
        "Adult": "UCI",
        "Puma32H": "OpenML 308",
        "Sparse parity": "generated",
    }


def test_sparse_parity_keeps_its_own_split_and_raw_bits(runs):
    parity = datasets.table_rows(runs)[-1]
    assert (parity["rows"], parity["training"], parity["holdout"]) == (
        "2,000",
        "1,000",
        "1,000",
    )
    assert parity["features"] == parity["inputs"] == "43"


def test_the_two_models_of_a_dataset_must_agree(runs):
    _write(runs, "vehicle", "xgb", "multiclass", 677, 169, 18)
    with pytest.raises(ValueError, match="vehicle"):
        datasets.table_rows(runs)


def test_a_task_other_than_the_text_is_refused(runs):
    for model in ("mlp", "xgb"):
        _write(runs, "iris", model, "binary", 120, 30, 4)
    with pytest.raises(ValueError, match="iris"):
        datasets.table_rows(runs)


def test_inputs_other_than_the_features_are_refused_outside_adult(runs):
    for model in ("mlp", "xgb"):
        _write(runs, "spambase", model, "binary", 3680, 921, 56)
    with pytest.raises(ValueError, match="spambase"):
        datasets.table_rows(runs)


def test_rows_other_than_the_dataset_size_are_refused(runs):
    for model in ("mlp", "xgb"):
        _write(runs, "iris", model, "multiclass", 100, 25, 4)
    with pytest.raises(ValueError, match="iris"):
        datasets.table_rows(runs)


def test_write_table_has_a_header_and_one_line_per_dataset(runs, tmp_path):
    text = datasets.write_table(runs, tmp_path / "datasets.tex").read_text()
    assert text.startswith("\\begin{tabular}")
    assert "\nAdult & UCI & 32,561 & 26,048 & 6,513 & 14 & 108 & 2 classes \\\\" in text
    assert text.count("\\\\") == 1 + 8


REAL = paths.pilot_runs_dir()


@pytest.mark.skipif(not REAL.exists(), reason="the runs are not on this machine")
def test_the_real_runs_give_the_sizes_of_the_text():
    rows = {r["dataset"]: r for r in datasets.table_rows(REAL)}
    assert rows["Adult"]["inputs"] == "108"
    assert (rows["Vehicle"]["training"], rows["Vehicle"]["holdout"]) == ("676", "170")
    assert rows["Spambase"]["rows"] == "4,601"
    assert rows["Puma32H"]["rows"] == "8,192"
    assert "California Housing" not in rows


@pytest.mark.skipif(not REAL.exists(), reason="the runs are not on this machine")
def test_the_committed_table_is_the_one_the_runs_give(tmp_path):
    fresh = datasets.write_table(REAL, tmp_path / "datasets.tex").read_text()
    expected = Path(__file__).resolve().parents[1] / "expected" / "tables"
    assert (expected / "datasets.tex").read_text() == fresh
