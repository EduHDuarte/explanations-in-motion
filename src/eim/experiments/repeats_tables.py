"""The readings of the permutation importance at the minimum and at the end,
from the 5-repeat vectors of the runs or the 50-repeat ones of
eim.experiments.repeats.

    uv run python -m eim.experiments.repeats_tables OUT_ROOT
    uv run python -m eim.experiments.repeats_tables OUT_ROOT --share 2/3 --source ROOT
    uv run python -m eim.experiments.repeats_tables OUT_ROOT --previous-source ROOT

For each finished body run it writes a reduced run (meta.json and history.json
copied; explanations.npz and permutation_replicate.npz holding only the
permutation importance at the minimum and at the last point) under
OUT_ROOT/{n5,n50}/runs, and runs eim.experiments.analysis.run_rows on it, so
the readings come from the same code as the whole analysis. The tables
(readings.csv, runs.csv) go to OUT_ROOT/{n5,n50}/analysis. The 5-repeat set is
built from the saved runs and must give the readings of the whole analysis at
the minimum against the final explanation
(tests/experiments/test_repeats_tables.py).

With --share the reduced runs hold the two points of the runs trained for that
share of the budget (eim.experiments.repeats.points_within), the 50-repeat
vectors come from --source (written by ``eim.experiments.repeats all
--share``), and only the reduced runs are written. With --previous-source the
reduced runs also hold the recorded point before the minimum, with the vectors
of ``eim.experiments.repeats all --previous`` (50 repeats) or the run's own (5
repeats). The runs themselves are never written.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from eim.experiments.analysis import run_rows
from eim.experiments.repeats import (
    BODY_DATASETS,
    OUT,
    RUNS,
    parse_share,
    points_within,
    previous_point,
    saved_vectors,
    whole_run_points,
)
from eim.experiments.run import ORDER

KINDS = ("n5", "n50")
VECTORS = ("main_min", "main_final", "rep_min", "rep_final")


def reduced_run(
    run_dir: Path, vectors: dict, dest: Path, points: dict[str, int] | None = None
) -> None:
    """Write the reduced run of run_dir with the four vectors of ``vectors``
    (main_min, main_final, rep_min, rep_final), at the minimum and the last
    point of the run or at the ``points`` given ("min" and "final", and
    "previous" for the recorded point before the minimum, with its vectors)."""
    dest.mkdir(parents=True)
    for name in ("meta.json", "history.json"):
        shutil.copy(run_dir / name, dest / name)
    if points is None:
        recorded = np.load(run_dir / "explanations.npz")["points"]
        min_point = json.loads((dest / "meta.json").read_text())["min_point"]
        points = {"min": int(min_point), "final": int(recorded[-1])}
    min_point, last = points["min"], points["final"]
    # a run whose minimum is the last point has one point
    kept = np.array(sorted({min_point, last} | set(points.values())))
    label = {min_point: "min", last: "final"}
    for name, series in (
        ("explanations.npz", "main"),
        ("permutation_replicate.npz", "rep"),
    ):
        rows = [vectors[f"{series}_{label.get(int(p), 'previous')}"] for p in kept]
        np.savez(dest / name, permutation=np.stack(rows), points=kept)


def build(
    kind: str,
    out_root: Path,
    source: Path = OUT,
    runs: Path = RUNS,
    share: float | None = None,
    previous: Path | None = None,
) -> Path:
    """Reduced runs and the readings tables of kind ("n5" or "n50"); with
    ``share``, only the reduced runs, at the points of that share of the
    budget. With ``previous``, the root of the 50-repeat vectors before the
    minimum, the reduced runs hold that point too."""
    root = out_root / kind
    if (root / "runs").exists():
        raise FileExistsError(f"{root / 'runs'} already exists")
    readings, rows = [], []
    for dataset, model in ORDER:
        if dataset not in BODY_DATASETS:
            continue
        for seed in range(10):
            run_dir = runs / f"{dataset}-{model}" / f"seed-{seed}"
            points = None if share is None else points_within(run_dir, share)
            if previous is not None:
                points = whole_run_points(run_dir) | {
                    "previous": previous_point(run_dir)
                }
            if kind == "n5":
                vectors = saved_vectors(run_dir, points)
            else:
                z = np.load(source / f"{dataset}-{model}" / f"seed-{seed}.npz")
                vectors = {k: z[k] for k in VECTORS}
                if previous is not None:
                    zp = np.load(previous / f"{dataset}-{model}" / f"seed-{seed}.npz")
                    vectors |= {k: zp[k] for k in ("main_previous", "rep_previous")}
            dest = root / "runs" / f"{dataset}-{model}" / f"seed-{seed}"
            reduced_run(run_dir, vectors, dest, points)
            if share is not None:
                continue
            r, run, _ = run_rows(dest)
            readings += r
            rows.append(run)
    if share is not None:
        return root
    tables = root / "analysis"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(readings).to_csv(tables / "readings.csv", index=False)
    pd.DataFrame(rows).to_csv(tables / "runs.csv", index=False)
    return root


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out_root", type=Path)
    p.add_argument("--share", default=None, help='share of the budget, as "2/3"')
    p.add_argument("--source", type=Path, default=OUT, help="the 50-repeat vectors")
    p.add_argument("--previous-source", type=Path, default=None)
    args = p.parse_args()
    for kind in KINDS:
        root = build(
            kind,
            args.out_root,
            args.source,
            share=parse_share(args.share),
            previous=args.previous_source,
        )
        print(root)


if __name__ == "__main__":
    main()
