import json

import numpy as np

from eim import smoke


def _run(path, history, arrays):
    path.mkdir(parents=True)
    (path / "history.json").write_text(json.dumps(history))
    np.savez(path / "explanations.npz", **arrays)


def test_a_full_run_matches_its_compact_copy(tmp_path):
    local = np.arange(24, dtype=np.float32).reshape(2, 3, 4) - 5
    perm = np.ones((2, 4))
    _run(tmp_path / "new", {"train": [1.0]}, {"lime": local, "permutation": perm})
    _run(
        tmp_path / "saved",
        {"train": [1.0]},
        {"lime": np.abs(local).mean(axis=1), "permutation": perm},
    )
    lines, ok = smoke.compare(tmp_path / "new", tmp_path / "saved")
    assert ok
    assert any("lime" in line and "identical" in line for line in lines)


def test_a_changed_value_or_history_is_reported(tmp_path):
    perm = np.ones((2, 4))
    _run(tmp_path / "new", {"train": [1.0]}, {"permutation": perm + 1e-9})
    _run(tmp_path / "saved", {"train": [2.0]}, {"permutation": perm})
    lines, ok = smoke.compare(tmp_path / "new", tmp_path / "saved")
    assert not ok
    assert any("history.json" in line and "DIFFERENT" in line for line in lines)
    assert any("permutation" in line and "DIFFERENT" in line for line in lines)


def test_a_dtype_change_is_reported(tmp_path):
    perm = np.ones((2, 4))
    _run(tmp_path / "new", {}, {"permutation": perm.astype(np.float32)})
    _run(tmp_path / "saved", {}, {"permutation": perm})
    _, ok = smoke.compare(tmp_path / "new", tmp_path / "saved")
    assert not ok


def test_a_missing_method_is_reported(tmp_path):
    perm = np.ones((2, 4))
    _run(tmp_path / "new", {}, {"permutation": perm})
    _run(tmp_path / "saved", {}, {"permutation": perm, "lime": perm})
    lines, ok = smoke.compare(tmp_path / "new", tmp_path / "saved")
    assert not ok
    assert any("lime" in line and "missing" in line for line in lines)
