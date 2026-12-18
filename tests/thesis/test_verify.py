import os
import subprocess
import sys

import pytest

from eim.thesis import artifacts, paths, verify

needs_data = pytest.mark.skipif(
    not (paths.analysis_dir() / "readings.csv").is_file(),
    reason="the data are absent",
)


def test_the_manifest_has_the_47_artifacts_of_the_thesis():
    assert len(artifacts.FIGURES) == 20
    assert len(artifacts.TABLES) == 27
    assert len(set(artifacts.ALL)) == 47


def test_every_artifact_has_an_expected_file():
    missing = [a for a in artifacts.ALL if not (verify.expected_dir() / a).is_file()]
    assert missing == []


def _write(root, names, text="a"):
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_there_is_no_tolerance_for_a_changed_file(tmp_path):
    out, want = tmp_path / "out", tmp_path / "want"
    _write(want, artifacts.ALL)
    _write(out, artifacts.ALL)
    assert {r[1] for r in verify.verify(out, want)} == {"identical"}
    (out / artifacts.FIGURES[0]).write_text("b")
    results = verify.verify(out, want)
    assert (artifacts.FIGURES[0], "DIFFERENT", "bytes differ") in results


def test_extra_files_in_either_folder_are_reported(tmp_path):
    out, want = tmp_path / "out", tmp_path / "want"
    _write(want, [*artifacts.ALL, "tables/old.tex"])
    _write(out, [*artifacts.ALL, "figures/new.pdf"])
    extra = {r[0]: r[2] for r in verify.verify(out, want) if r[1] == "EXTRA"}
    assert set(extra) == {"tables/old.tex", "figures/new.pdf"}
    assert "tests/expected" in extra["tables/old.tex"]


def test_the_expected_folder_has_only_the_manifest():
    results = verify.verify(paths.output_dir() / "nowhere", verify.expected_dir())
    assert [r for r in results if r[1] == "EXTRA"] == []


def test_main_fails_on_an_extra_file(tmp_path, monkeypatch):
    out, want = tmp_path / "out", tmp_path / "want"
    _write(want, artifacts.ALL)
    _write(out, [*artifacts.ALL, "stray.txt"])
    monkeypatch.setattr(verify, "expected_dir", lambda: want)
    monkeypatch.setattr(paths, "output_dir", lambda: out)
    assert verify.main() == 1
    (out / "stray.txt").unlink()
    assert verify.main() == 0


def test_a_missing_output_is_different(tmp_path):
    results = verify.verify(tmp_path, verify.expected_dir())
    assert {status for _, status, _ in results} == {"DIFFERENT"}


def test_the_generated_outputs_match_the_expected_ones():
    if not all((paths.output_dir() / a).is_file() for a in artifacts.ALL):
        pytest.skip("run `just reproduce` first")
    bad = [r for r in verify.verify() if r[1] != "identical"]
    assert bad == []


@needs_data
def test_reproducing_into_a_new_folder_gives_the_expected_artifacts(tmp_path):
    env = {**os.environ, "EIM_OUTPUT": str(tmp_path)}
    run = subprocess.run(
        [sys.executable, "-m", "eim.thesis"], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    results = verify.verify(tmp_path)
    assert [r for r in results if r[1] != "identical"] == []
    assert len(results) == verify.EXPECTED_COUNT
