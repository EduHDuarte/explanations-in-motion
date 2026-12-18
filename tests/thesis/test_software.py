import json

import pytest

from eim.thesis import paths, software

VERSIONS = {
    "python": "3.12.13",
    "numpy": "2.5.4",
    "scikit-learn": "1.9.1",
    "shap": "0.54.1",
}


def _write(root, pair, seed, extra):
    d = root / pair / f"seed-{seed}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(
        json.dumps({"model": pair.split("-")[1], **VERSIONS, **extra})
    )


@pytest.fixture
def runs(tmp_path):
    for seed in (0, 1):
        _write(tmp_path, "iris-mlp", seed, {"torch": "2.15.0", "captum": "0.9.0"})
        _write(tmp_path, "iris-xgb", seed, {"xgboost": "3.4.1"})
    return tmp_path


def test_versions_are_gathered_from_every_run_in_the_fixed_order(runs):
    assert software.versions(runs) == [
        ("Python", "3.12.13"),
        ("NumPy", "2.5.4"),
        ("scikit-learn", "1.9.1"),
        ("PyTorch", "2.15.0"),
        ("xgboost", "3.4.1"),
        ("Captum", "0.9.0"),
        ("SHAP", "0.54.1"),
    ]


def test_a_partial_run_beside_the_finished_ones_is_ignored(runs):
    _write(runs, "iris-mlp", "1.partial-123", {"torch": "2.13.0", "captum": "0.9.0"})
    assert ("PyTorch", "2.15.0") in software.versions(runs)


def test_two_versions_of_one_library_are_refused(runs):
    _write(runs, "wine-mlp", 0, {"torch": "2.13.0", "captum": "0.9.0"})
    with pytest.raises(ValueError, match="torch"):
        software.versions(runs)


def test_write_table_has_one_row_per_library(runs, tmp_path):
    text = software.write_table(runs, tmp_path / "software.tex").read_text()
    assert text.startswith("\\begin{tabular}")
    assert "\nPyTorch & 2.15.0 & " in text
    assert text.count("\\\\") == 1 + 7


REAL = paths.full_runs_dir()


@pytest.mark.skipif(not REAL.exists(), reason="the runs are not on this machine")
def test_the_real_runs_use_the_versions_of_the_text():
    got = dict(software.versions(REAL))
    assert got["PyTorch"] == "2.15.0" and got["xgboost"] == "3.4.1"
    assert got["scikit-learn"] == "1.9.1" and got["LIME"] == "0.2.0.1"


def test_scikit_learn_is_the_reference_of_the_mlp_not_its_trainer():
    # PyTorch trains the MLP; scikit-learn only gives the default it reproduces.
    use = software.LIBRARIES["scikit-learn"][1]
    assert "default MLP" not in use and "equivalence test" in use
