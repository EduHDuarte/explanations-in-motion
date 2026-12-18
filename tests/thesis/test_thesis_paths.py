from pathlib import Path

from eim.experiments.paths import repo_root
from eim.thesis import paths


def test_data_defaults_to_the_data_folder_of_the_repository(monkeypatch):
    monkeypatch.delenv("EIM_DATA", raising=False)
    assert paths.data_dir() == repo_root() / "data"
    assert paths.full_runs_dir() == repo_root() / "data" / "runs" / "full"
    assert paths.pilot_runs_dir() == repo_root() / "data" / "runs" / "pilot"
    assert paths.analysis_dir() == repo_root() / "data" / "analysis" / "full"
    assert paths.preliminary_pilot_dir() == (
        repo_root() / "data" / "preliminary" / "pilot"
    )


def test_data_reads_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("EIM_DATA", str(tmp_path))
    assert paths.data_dir() == tmp_path
    assert paths.full_runs_dir() == tmp_path / "runs" / "full"
    assert paths.repeats_root() == tmp_path / "analysis" / (
        "permutation-repeats-50-readings"
    )
    assert paths.repeats_root("previous").name == (
        "permutation-repeats-50-previous-readings"
    )
    assert paths.repeats_root("two-thirds").name == (
        "permutation-repeats-50-two-thirds-readings"
    )


def test_an_empty_variable_is_the_same_as_none(monkeypatch):
    monkeypatch.setenv("EIM_DATA", "")
    monkeypatch.setenv("EIM_OUTPUT", "")
    assert paths.data_dir() == repo_root() / "data"
    assert paths.output_dir() == repo_root() / "outputs"


def test_the_output_has_the_layout_of_the_thesis_sources(monkeypatch, tmp_path):
    monkeypatch.setenv("EIM_OUTPUT", str(tmp_path / "o"))
    assert paths.figures_dir() == tmp_path / "o" / "figures"
    assert paths.tables_dir() == tmp_path / "o" / "tables"
    assert isinstance(paths.FIGURES, Path) and paths.FIGURES.name == "figures"
    assert paths.TABLES.name == "tables"
