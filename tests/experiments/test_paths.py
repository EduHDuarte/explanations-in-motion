from pathlib import Path

from eim.experiments import paths


def test_defaults_are_inside_the_repository(monkeypatch):
    for var in ("EIM_RUNS", "EIM_ANALYSIS", "EIM_CACHE"):
        monkeypatch.delenv(var, raising=False)
    root = paths.repo_root()
    assert (root / "pyproject.toml").is_file()
    assert paths.runs_dir() == root / "runs"
    assert paths.analysis_dir() == root / "runs" / "analysis"
    assert paths.cache_dir() == Path.home() / ".cache" / "explanations-in-motion"


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("EIM_RUNS", str(tmp_path / "r"))
    monkeypatch.setenv("EIM_ANALYSIS", str(tmp_path / "a"))
    monkeypatch.setenv("EIM_CACHE", str(tmp_path / "c"))
    assert paths.runs_dir() == tmp_path / "r"
    assert paths.analysis_dir() == tmp_path / "a"
    assert paths.cache_dir() == tmp_path / "c"


def test_analysis_follows_a_runs_override(monkeypatch, tmp_path):
    monkeypatch.delenv("EIM_ANALYSIS", raising=False)
    monkeypatch.setenv("EIM_RUNS", str(tmp_path / "r"))
    assert paths.analysis_dir() == tmp_path / "r" / "analysis"
