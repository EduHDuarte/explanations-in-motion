"""The permutation importance of the finished runs again with more repeats.

    uv run python -m eim.experiments.repeats one MODEL DATASET SEED OUT.npz
        [--threads N]
    uv run python -m eim.experiments.repeats all OUT_ROOT --workers 4 --threads 2
    uv run python -m eim.experiments.repeats all OUT_ROOT --share 2/3 --source OLD_ROOT
    uv run python -m eim.experiments.repeats all OUT_ROOT --previous

For one run, at the point of least holdout loss and at the last point, it
computes the permutation importance (same loss, rows and labels as the run)
with 50 repeats, in two series: the seed of the "permutation" stream and the
seed of the replicate (seed + REPLICATE_SEED_OFFSET). Before that, with the
run's own 5 repeats, it recomputes both series and requires the vectors saved
in explanations.npz and permutation_replicate.npz, exactly; a run that does not
reproduce them writes nothing. The runs themselves are never written.

With --share, the two points are instead those of a run trained for that share
of its budget: the budget is round(budget * share), the last point is the last
recorded one at or before it, and the minimum is the recorded point of least
holdout loss within it (the earlier on a tie). A vector at a point already
computed in --source (the minimum or the last point of the whole run) is copied
from there; the others are computed, after the same 5-repeat check.

With --previous, the only point is the recorded one just before the minimum of
the whole run (the reference of the reading "against the previous point"); the
vectors are written as main_previous and rep_previous.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from eim.experiments.data import DATASETS
from eim.experiments.experiment import agnostic_explanations
from eim.experiments.paths import analysis_dir, runs_dir
from eim.experiments.run import (
    BUDGETS,
    MODELS,
    ORDER,
    REPLICATE_SEED_OFFSET,
    _model_class,
    _setup,
)

RUNS = runs_dir() / "full"
OUT = analysis_dir() / "permutation-repeats-50"
REPEATS = 50
BODY_DATASETS = (
    "iris",
    "vehicle",
    "breast_cancer",
    "spambase",
    "synthetic",
    "adult",
    "puma32h",
)


def _commit() -> str:
    here = Path(__file__).resolve().parent
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=here
    ).stdout.strip()


def whole_run_points(run_dir: Path) -> dict[str, int]:
    """The minimum of the run and its last point."""
    meta = json.loads((run_dir / "meta.json").read_text())
    last = int(np.load(run_dir / "explanations.npz")["points"][-1])
    return {"min": int(meta["min_point"]), "final": last}


def previous_point(run_dir: Path) -> int:
    """The recorded point just before the minimum of the run."""
    recorded = np.load(run_dir / "explanations.npz")["points"]
    at = int(np.searchsorted(recorded, whole_run_points(run_dir)["min"]))
    if at == 0:
        raise ValueError(f"{run_dir}: the minimum is the first recorded point")
    return int(recorded[at - 1])


def points_within(run_dir: Path, share: float) -> dict[str, int]:
    """The minimum and the last point of the run trained for ``share`` of its
    budget: the budget is round(budget * share), the last point is the last
    recorded one within it and the minimum the recorded point of least finite
    holdout loss within it, the earlier one on a tie."""
    meta = json.loads((run_dir / "meta.json").read_text())
    recorded = np.load(run_dir / "explanations.npz")["points"]
    kept = recorded[recorded <= round(meta["budget"] * share)]
    h = json.loads((run_dir / "history.json").read_text())
    loss = dict(zip(h["points"], h["holdout"], strict=True))
    losses = np.array([loss[int(p)] for p in kept], dtype=float)
    ok = np.isfinite(losses)
    return {"min": int(kept[ok][np.argmin(losses[ok])]), "final": int(kept[-1])}


def permutation_vectors(
    model: str,
    dataset: str,
    seed: int,
    run_dir: Path,
    n_repeats: int,
    threads: int | None = None,
    points: dict[str, int] | None = None,
    skip: tuple[str, ...] = (),
) -> dict[str, np.ndarray]:
    """Permutation importance at two points, in the two series, from the
    finished run in run_dir. Keys: main_min, main_final, rep_min, rep_final.
    ``points`` maps a label ("min" and "final" by default, the minimum and the
    last point of the run) to its point; the keys in ``skip`` are not
    computed."""
    meta = json.loads((run_dir / "meta.json").read_text())
    if (meta["seed"], meta["dataset"], meta["model"]) != (seed, dataset, model):
        raise ValueError(f"{run_dir} is not {dataset} {model} seed {seed}")
    points = points or whole_run_points(run_dir)
    a, params = _setup(dataset, seed)
    params = replace(params, permutation_repeats=n_repeats)
    m = _model_class(model, dataset).saved(a, run_dir, int(meta["min_point"]), threads)
    out, done = {}, {}
    for series, s in (("main", seed), ("rep", seed + REPLICATE_SEED_OFFSET)):
        for label in points:
            key = f"{series}_{label}"
            if key in skip:
                continue
            point = points[label]
            if (series, point) not in done:
                m.load(point)
                e = agnostic_explanations(
                    m.predict, a, params, s, a["task"], ("permutation",)
                )
                done[(series, point)] = e["permutation"]
            out[key] = done[(series, point)]
    return out


def saved_vectors(
    run_dir: Path, points: dict[str, int] | None = None
) -> dict[str, np.ndarray]:
    """The same four vectors as the run saved them (5 repeats), at the minimum
    and the last point or at the ``points`` given."""
    points = points or whole_run_points(run_dir)
    main = np.load(run_dir / "explanations.npz")
    rep = np.load(run_dir / "permutation_replicate.npz")
    at = {int(p): i for i, p in enumerate(main["points"])}
    out = {}
    for series, f in (("main", main), ("rep", rep)):
        for label, point in points.items():
            out[f"{series}_{label}"] = f["permutation"][at[int(point)]]
    return out


def _reusable(source: Path | None, points: dict[str, int], whole: dict[str, int]):
    """The vectors of ``source`` (the 50-repeat file of the whole run) at the
    points that coincide with the minimum or the last point of the whole run,
    keyed as the output."""
    if source is None or not source.exists():
        return {}
    z = np.load(source)
    out = {}
    for label, point in points.items():
        for kind in ("min", "final"):
            if point == whole[kind]:
                for series in ("main", "rep"):
                    out[f"{series}_{label}"] = z[f"{series}_{kind}"]
                break
    return out


def one(
    model: str,
    dataset: str,
    seed: int,
    out: Path,
    threads: int | None = None,
    share: float | None = None,
    source: Path | None = None,
    previous: bool = False,
) -> None:
    """Check the 5-repeat reproduction, then write the 50-repeat vectors. With
    ``share``, at the points of the run trained for that share of its budget,
    copying what ``source`` (the file of the whole run) already holds. With
    ``previous``, only at the recorded point before the minimum."""
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    run_dir = RUNS / f"{dataset}-{model}" / f"seed-{seed}"
    whole = whole_run_points(run_dir)
    points = whole if share is None else points_within(run_dir, share)
    if previous:
        points = {"previous": previous_point(run_dir)}
    reused = _reusable(source, points, whole) if share is not None else {}
    start = time.time()
    saved = saved_vectors(run_dir, points)
    again = permutation_vectors(
        model, dataset, seed, run_dir, 5, threads, points, tuple(reused)
    )
    bad = [k for k in again if not np.array_equal(saved[k], again[k])]
    if bad:
        raise RuntimeError(f"{dataset}-{model} seed {seed}: 5 repeats differ in {bad}")
    check_seconds = time.time() - start
    start = time.time()
    v = permutation_vectors(
        model, dataset, seed, run_dir, REPEATS, threads, points, tuple(reused)
    )
    v |= reused
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.npz")
    np.savez(
        tmp,
        **v,
        n_repeats=REPEATS,
        reproduced_5=True,
        **{f"{label}_point": point for label, point in points.items()},
        reused=np.array(sorted(reused)),
        seconds=round(time.time() - start, 1),
        check_seconds=round(check_seconds, 1),
        commit=_commit(),
    )
    tmp.rename(out)


def run_all(
    out_root: Path,
    workers: int,
    threads: int,
    share: str | None = None,
    source: Path | None = None,
    previous: bool = False,
) -> None:
    """Every body run, each in its own process (torch and xgboost never share
    one), workers at a time, the longest pairs first; finished files are kept."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = [
        (dataset, model, seed)
        for dataset, model in ORDER
        if dataset in BODY_DATASETS
        for seed in range(10)
        if not (out_root / f"{dataset}-{model}" / f"seed-{seed}.npz").exists()
    ]
    env = os.environ | {
        v: str(threads)
        for v in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    }

    def work(job):
        dataset, model, seed = job
        target = out_root / f"{dataset}-{model}" / f"seed-{seed}.npz"
        cmd = [
            sys.executable,
            "-m",
            "eim.experiments.repeats",
            "one",
            model,
            dataset,
            str(seed),
        ]
        cmd += [str(target), "--threads", str(threads)]
        if previous:
            cmd += ["--previous"]
        if share:
            old = source / f"{dataset}-{model}" / f"seed-{seed}.npz"
            cmd += ["--share", share, "--source", str(old)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        status = "done" if r.returncode == 0 else "FAILED\n" + r.stderr[-2000:]
        print(f"{status} {dataset}-{model} seed {seed}", flush=True)
        return job, r.returncode

    with ThreadPoolExecutor(workers) as pool:
        failed = [j for j, code in pool.map(work, jobs) if code != 0]
    print(f"{len(jobs) - len(failed)} of {len(jobs)} runs finished", flush=True)
    for job in failed:
        print("failed:", *job, flush=True)


def parse_share(text: str | None) -> float | None:
    """A share written as "2/3" or "0.5"; "2/3" is the float 2 / 3, as in the
    thesis figures."""
    if text is None:
        return None
    a, _, b = text.partition("/")
    return float(a) / float(b) if b else float(a)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("model", choices=MODELS)
    o.add_argument("dataset", choices=list(DATASETS))
    o.add_argument("seed", type=int)
    o.add_argument("out", type=Path)
    o.add_argument("--threads", type=int, default=None)
    o.add_argument("--share", default=None, help='share of the budget, as "2/3"')
    o.add_argument("--previous", action="store_true", help="the point before the min")
    o.add_argument("--source", type=Path, default=None, help="50-repeat file to reuse")
    al = sub.add_parser("all")
    al.add_argument("out_root", type=Path, nargs="?", default=OUT)
    al.add_argument("--workers", type=int, default=4)
    al.add_argument("--threads", type=int, default=2)
    al.add_argument("--share", default=None, help='share of the budget, as "2/3"')
    al.add_argument("--previous", action="store_true", help="the point before the min")
    al.add_argument("--source", type=Path, default=OUT, help="root to reuse from")
    args = p.parse_args()
    if args.cmd == "one":
        if (args.dataset, args.model) not in BUDGETS:
            raise SystemExit("unknown pair")
        share = parse_share(args.share)
        one(
            args.model,
            args.dataset,
            args.seed,
            args.out,
            args.threads,
            share,
            args.source,
            args.previous,
        )
    else:
        run_all(
            args.out_root,
            args.workers,
            args.threads,
            args.share,
            args.source,
            args.previous,
        )


if __name__ == "__main__":
    main()
