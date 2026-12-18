"""Train one cheap pair from scratch and compare it with the saved run.

    uv run python -m eim.smoke                 # Iris, MLP and XGBoost, first seed
    uv run python -m eim.smoke --compare NEW SAVED

Each pair is trained with ``eim.experiments.run one`` into a temporary
directory (one process per model, because torch and xgboost never share a
process) and compared with its compact copy in ``data/runs/full``: the training
history must be the same, and every method's global vector (the mean |phi| over
the explained rows, for a local method) must be the same array with the same
dtype. On the machine that produced the thesis runs (macOS on Apple silicon,
the versions pinned in uv.lock) the two Iris runs are identical bit for bit.
Other platforms or library builds may differ by floating-point rounding; the
report then gives the largest absolute difference per method.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from eim.experiments.metrics import global_vectors
from eim.thesis import paths

PAIRS = (("mlp", "iris"), ("xgb", "iris"))
SEED = 0


def compare(new: Path, saved: Path) -> tuple[list[str], bool]:
    """Compare a run with a saved (full or compact) run of the same pair.

    Returns one line per item and whether everything is identical."""
    lines, ok = [], True
    same = json.loads((new / "history.json").read_text()) == json.loads(
        (saved / "history.json").read_text()
    )
    ok &= same
    lines.append(f"history.json: {'identical' if same else 'DIFFERENT'}")
    a, b = np.load(new / "explanations.npz"), np.load(saved / "explanations.npz")
    for key in sorted(set(a.files) | set(b.files)):
        if key not in a.files or key not in b.files:
            ok = False
            lines.append(
                f"{key}: missing in the {'new' if key in b.files else 'saved'} run"
            )
            continue
        x, y = global_vectors(a[key]) if a[key].ndim >= 2 else a[key], b[key]
        if y.ndim >= 2:
            y = global_vectors(y)
        if x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y):
            lines.append(f"{key}: identical")
            continue
        ok = False
        if x.shape != y.shape:
            detail = f"shape {x.shape} against {y.shape}"
        else:
            diff = np.max(np.abs(x.astype(float) - y.astype(float)))
            detail = f"dtype {x.dtype} against {y.dtype}, largest difference {diff:.3g}"
        lines.append(f"{key}: DIFFERENT ({detail})")
    return lines, ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("NEW", "SAVED"))
    args = parser.parse_args()
    if args.compare:
        lines, ok = compare(*args.compare)
        print("\n".join(lines))
        sys.exit(0 if ok else 1)
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for model, dataset in PAIRS:
            name = f"{dataset}-{model}"
            new = Path(tmp) / name / f"seed-{SEED}"
            print(f"training {name}, seed {SEED} ...", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eim.experiments.run",
                    "one",
                    model,
                    dataset,
                    str(SEED),
                    str(new),
                ],
                check=True,
            )
            lines, ok = compare(new, paths.full_runs_dir() / name / f"seed-{SEED}")
            all_ok &= ok
            print("\n".join(f"  {name} {line}" for line in lines))
    print("smoke: identical" if all_ok else "smoke: DIFFERENT")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
