"""The runs: train one pair at one seed to its budget, explain every saved
point with the ten methods, and measure the noise floor of the sampling
methods at the last point.

    uv run python -m eim.experiments.run one MODEL DATASET SEED OUT
    uv run python -m eim.experiments.run all ROOT --seeds 0 9 --workers 4
        --threads 2
    uv run python -m eim.experiments.run replicate KIND ROOT [--seed 0]
    uv run python -m eim.experiments.run cost    # time estimate, nothing saved

Each run writes history.json (the loss at every epoch or round),
explanations.npz (one array per method, saved points first, one value per
original attribute), noise.npz (the sampling methods at the last point again,
with another seed) and meta.json. The replicate command adds a second series
of the sampling methods at every saved point, with another seed (KIND is
permutation or sampling). The MLP and XGBoost runs import only their own
library: torch and xgboost never share a process (see eim.experiments.boosting).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from eim.experiments.data import DATASETS, load
from eim.experiments.experiment import (
    ExplainParams,
    aggregate,
    agnostic_explanations,
    fix_rows,
    stack,
)
from eim.experiments.grid import saved_points
from eim.experiments.metrics import jaccard_k

MODELS = ("mlp", "xgb")

# Budgets from the pilot at seed 0 (eim.experiments.pilot): three times the
# point of least holdout loss, or the ceiling of 10,000 when the minimum fell
# past its first third (california MLP).
BUDGETS = {
    ("iris", "mlp"): 1752,
    ("iris", "xgb"): 867,
    ("vehicle", "mlp"): 768,
    ("vehicle", "xgb"): 72,
    ("breast_cancer", "mlp"): 228,
    ("breast_cancer", "xgb"): 399,
    ("spambase", "mlp"): 120,
    ("spambase", "xgb"): 138,
    ("synthetic", "mlp"): 126,
    ("synthetic", "xgb"): 90,
    ("adult", "mlp"): 51,
    ("adult", "xgb"): 168,
    ("puma32h", "mlp"): 903,
    ("puma32h", "xgb"): 192,
    ("california", "mlp"): 10_000,
    ("california", "xgb"): 369,
    # Not from the pilot: the grokking setup.
    ("sparse_parity", "mlp"): 6000,
}

OBJECTIVES = {
    "regression": "reg:squarederror",
    "binary": "binary:logistic",
    "multiclass": "multi:softprob",
}

# The methods that draw random numbers, explained again at the last point
# with another seed for the noise floor; the others are deterministic.
SAMPLING = ("kernel_shap", "lime", "permutation", "smoothgrad")
NOISE_SEED_OFFSET = 10_000


def explain_params(n_attributes: int) -> ExplainParams:
    """The settings of the runs: 50 background rows, 2p + 2048
    KernelSHAP samples (p original attributes), 5000 LIME samples and 5
    permutation repeats."""
    return ExplainParams(50, 2 * n_attributes + 2048, 5000, 5)


def _setup(dataset: str, seed: int) -> tuple[dict, ExplainParams]:
    d = load(dataset, seed)
    params = explain_params(d["z_train"].shape[1])
    return d | fix_rows(d, params, seed), params


class _MLP:
    """Train and explain the MLP (torch only)."""

    def __init__(self, a: dict, budget: int, seed: int, out: Path, threads=None):
        import torch

        from eim.experiments.mlp import output_size, train_mlp

        self.torch, self.a = torch, a
        n_out = output_size(a["task"], a["n_classes"])
        self.ckpt = out / "checkpoints"
        grid = saved_points(budget, 0, 0)
        self.hist = train_mlp(
            a["task"],
            n_out,
            a["x_train"],
            a["y_train"],
            a["x_holdout"],
            a["y_holdout"],
            budget,
            seed,
            grid=grid,
            out_dir=self.ckpt,
        )
        self.min_point = self.hist["best_epoch"]
        self.points = saved_points(budget, self.min_point, 0)
        self.model = self._build(a)

    @staticmethod
    def _build(a: dict):
        from eim.experiments.mlp import build_mlp, output_size

        return build_mlp(a["x_train"].shape[1], output_size(a["task"], a["n_classes"]))

    @classmethod
    def saved(cls, a: dict, run_dir: Path, min_point: int, threads=None) -> "_MLP":
        """The MLP of a finished run, read from its checkpoints."""
        import torch

        if threads is not None:
            torch.set_num_threads(threads)
        m = cls.__new__(cls)
        m.torch, m.a, m.ckpt, m.min_point = torch, a, run_dir / "checkpoints", min_point
        m.model = cls._build(a)
        return m

    def load(self, point: int) -> None:
        name = "mlp-best.pt" if point == self.min_point else f"mlp-{point:05d}.pt"
        self.model.load_state_dict(self.torch.load(self.ckpt / name))
        self.model.eval()

    def predict(self, x: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(np.asarray(x, np.float32)))
        return out.numpy()[:, 0] if out.shape[1] == 1 else out.numpy()

    def model_specific(self, seed: int, methods=None) -> dict[str, np.ndarray]:
        from eim.experiments import gradients

        a = self.a
        target = a["y_explain"] if a["task"] == "multiclass" else None
        names = [n for n in gradients.METHODS if methods is None or n in methods]
        return {
            name: aggregate(
                gradients.attribute(
                    name, self.model, a["x_explain"], a["background"], seed, target
                ),
                a["encoder"].groups,
            )
            for name in names
        }


class _ParityMLP(_MLP):
    """Train and explain the sparse parity network (torch only), saved every
    50 epochs plus the epoch of least holdout loss."""

    def __init__(self, a: dict, budget: int, seed: int, out: Path, threads=None):
        import torch

        from eim.experiments.parity import saved_points as parity_points
        from eim.experiments.parity import train_parity

        self.torch, self.a = torch, a
        self.ckpt = out / "checkpoints"
        self.hist = train_parity(
            a["x_train"],
            a["y_train"],
            a["x_holdout"],
            a["y_holdout"],
            budget,
            seed,
            self.ckpt,
        )
        self.min_point = self.hist["best_epoch"]
        self.points = parity_points(budget, self.min_point)
        self.model = self._build(a)

    @staticmethod
    def _build(a: dict):
        from eim.experiments.parity import build_parity

        return build_parity(a["x_train"].shape[1], a["n_classes"])


def _model_class(model: str, dataset: str):
    if model == "xgb":
        return _XGB
    return _ParityMLP if dataset == "sparse_parity" else _MLP


class _XGB:
    """Train and explain XGBoost (xgboost only)."""

    def __init__(self, a: dict, budget: int, seed: int, out: Path, threads=None):
        import xgboost as xgb

        from eim.experiments.boosting import train_xgb

        self.xgb, self.a = xgb, a
        params = {"objective": OBJECTIVES[a["task"]], "seed": seed}
        if threads is not None:
            params["nthread"] = threads
        if a["task"] == "multiclass":
            params["num_class"] = a["n_classes"]
        out.mkdir(parents=True, exist_ok=True)
        self.hist = train_xgb(
            params,
            a["x_train"],
            a["y_train"],
            a["x_holdout"],
            a["y_holdout"],
            budget,
            out / "model.json",
        )
        self.booster = xgb.Booster(model_file=str(out / "model.json"))
        if threads is not None:
            self.booster.set_param({"nthread": threads})
        best = int(np.argmin(self.hist["holdout"]))
        self.min_point = self.hist["points"][best]
        self.points = saved_points(budget, self.min_point, 1)
        self.rounds = None

    @classmethod
    def saved(cls, a: dict, run_dir: Path, min_point: int, threads=None) -> "_XGB":
        """The booster of a finished run, read from its model.json."""
        import xgboost as xgb

        m = cls.__new__(cls)
        m.xgb, m.a, m.min_point, m.rounds = xgb, a, min_point, None
        m.booster = xgb.Booster(model_file=str(run_dir / "model.json"))
        if threads is not None:
            m.booster.set_param({"nthread": threads})
        return m

    def load(self, point: int) -> None:
        self.rounds = int(point)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.booster.predict(
            self.xgb.DMatrix(x), output_margin=True, iteration_range=(0, self.rounds)
        )

    def model_specific(self, seed: int, methods=None) -> dict[str, np.ndarray]:
        from eim.experiments.boosting import treeshap

        if methods is not None and "tree_shap" not in methods:
            return {}
        a = self.a
        target = a["y_explain"] if a["task"] == "multiclass" else None
        phi = treeshap(self.booster, a["x_explain"], self.rounds, target)
        return {"tree_shap": aggregate(phi, a["encoder"].groups)}


def _explain(m, a: dict, params: ExplainParams, seed: int, methods=None) -> dict:
    return m.model_specific(seed, methods) | agnostic_explanations(
        m.predict, a, params, seed, a["task"], methods
    )


def _commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()


def run_one(
    model: str, dataset: str, seed: int, final: Path, threads: int | None = None
) -> None:
    """Write the run into final.partial and rename it to final at the end, so
    an interrupted run never looks finished; a partial left by one is moved
    aside, not deleted."""
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    out = final.with_name(final.name + ".partial")
    if out.exists():
        out.rename(out.with_name(f"{out.name}-{int(time.time())}"))
    if threads is not None and model == "mlp":
        import torch

        torch.set_num_threads(threads)
    start = time.time()
    a, params = _setup(dataset, seed)
    budget = BUDGETS[(dataset, model)]
    m = _model_class(model, dataset)(a, budget, seed, out, threads)
    per_point = []
    for p in m.points:
        m.load(int(p))
        per_point.append(_explain(m, a, params, seed))
    m.load(int(m.points[-1]))
    noise = _explain(m, a, params, seed + NOISE_SEED_OFFSET, SAMPLING)
    noise = {k: v for k, v in noise.items() if k in SAMPLING}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "explanations.npz", **stack(per_point, m.points))
    np.savez(out / "noise.npz", **noise)
    meta = {
        "model": model,
        "dataset": dataset,
        "seed": seed,
        "task": a["task"],
        "budget": budget,
        "min_point": int(m.min_point),
        "n_points": len(m.points),
        "names": a["names"],
        "jaccard_k": jaccard_k(len(a["names"])),
        "y_explain": np.asarray(a["y_explain"]).tolist(),
        "explain_params": params.__dict__,
        "threads": threads,
        "noise_seed": seed + NOISE_SEED_OFFSET,
        "seconds": round(time.time() - start, 1),
        "commit": _commit(),
        "python": platform.python_version(),
        **{lib: version(lib) for lib in ("numpy", "scikit-learn", "shap", "lime")},
        **(
            {"torch": version("torch"), "captum": version("captum")}
            if model == "mlp"
            else {"xgboost": version("xgboost")}
        ),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps(m.hist))
    out.rename(final)


# Minutes per seed measured at seed 0 with 2 threads (the cost command), to
# start the longest runs first.
ORDER = sorted(
    BUDGETS,
    key=lambda k: (
        -{
            ("spambase", "xgb"): 27,
            ("spambase", "mlp"): 20,
            ("vehicle", "mlp"): 17,
            ("puma32h", "xgb"): 16,
            ("vehicle", "xgb"): 15,
            ("puma32h", "mlp"): 13,
            ("california", "mlp"): 15,
            ("adult", "xgb"): 8,
            ("breast_cancer", "xgb"): 13,
            ("breast_cancer", "mlp"): 6,
            ("synthetic", "mlp"): 5,
            ("sparse_parity", "mlp"): 26,
        }.get(k, 2)
    ),
)


def run_all(
    root: Path,
    seeds: range,
    workers: int,
    threads: int,
    heavy_threads: int | None = None,
) -> None:
    """Every pair and seed, each in its own process, workers at a time with
    threads threads each, the longest first; finished runs are kept, and a
    failed run does not stop the others. The longest pair (first in ORDER)
    gets heavy_threads when given. The thread count does not change the
    results."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = [
        (dataset, model, seed)
        for seed in seeds
        for dataset, model in ORDER
        if not (root / f"{dataset}-{model}" / f"seed-{seed}").exists()
    ]
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # Fill the download caches here, so parallel children never fetch at once:
    # on a failed download, fetch_openml deletes the cached file another child
    # may be reading (scikit-learn 1.9.1, _openml.py).
    for dataset in sorted({d for d, _, _ in jobs}):
        load(dataset, 0)

    def one(job):
        dataset, model, seed = job
        out = root / f"{dataset}-{model}" / f"seed-{seed}"
        name = f"{dataset}-{model}-seed-{seed}"
        t = heavy_threads if heavy_threads and (dataset, model) == ORDER[0] else threads
        print(f"start {name} ({t} threads)", flush=True)
        # The BLAS and OpenMP pools of numpy, scikit-learn, shap and lime get
        # the same thread count as torch and xgboost.
        env = os.environ | {
            var: str(t)
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
        cmd = [sys.executable, "-m", "eim.experiments.run", "one", model, dataset]
        cmd += [str(seed), str(out), "--threads", str(t)]
        try:
            with open(logs / f"{name}.log", "w") as log:
                code = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, check=False, env=env
                ).returncode
        except OSError as e:
            print(f"{name}: {e}", flush=True)
            code = -1
        print(f"{'done' if code == 0 else 'FAILED'} {name}", flush=True)
        return job, code

    pool = ThreadPoolExecutor(workers)
    try:
        failed = [job for job, code in pool.map(one, jobs) if code != 0]
    except KeyboardInterrupt:
        # Runs not started yet are cancelled; the running children got the
        # signal too.
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    print(f"{len(jobs) - len(failed)} of {len(jobs)} runs finished", flush=True)
    for job in failed:
        print("failed:", *job, flush=True)


REPLICATE_SEED_OFFSET = 20_000


# The replicate series: the methods drawn again at every saved point, and the
# file they go to. The permutation one is the body's floor; the sampling one is
# a check of whether the floor at the last point stands for the whole run.
REPLICATES = {
    "permutation": (("permutation",), "permutation_replicate.npz"),
    "sampling": (("kernel_shap", "lime", "smoothgrad"), "sampling_replicate.npz"),
}


def replicate(
    kind: str,
    model: str,
    dataset: str,
    seed: int,
    run_dir: Path,
    threads: int | None = None,
) -> None:
    """A second series of the methods of REPLICATES[kind] (those the model has)
    for a finished run, at every saved point, with another seed for their draws
    (the same at every point). Beside the first series, it tells whether the
    change between points is the model's or depends on what was drawn."""
    methods, name = REPLICATES[kind]
    out = run_dir / name
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    meta = json.loads((run_dir / "meta.json").read_text())
    if meta["seed"] != seed or meta["dataset"] != dataset or meta["model"] != model:
        raise ValueError(f"{run_dir} is not {dataset} {model} seed {seed}")
    points = np.load(run_dir / "explanations.npz")["points"]
    a, params = _setup(dataset, seed)
    m = _model_class(model, dataset).saved(a, run_dir, meta["min_point"], threads)
    rep_seed = seed + REPLICATE_SEED_OFFSET
    per_point = []
    for p in points:
        m.load(int(p))
        e = _explain(m, a, params, rep_seed, methods)
        per_point.append({k: e[k] for k in methods if k in e})
    # Written aside and renamed, so an interrupted run leaves no file that
    # looks finished.
    tmp = run_dir / name.replace(".npz", ".partial.npz")
    np.savez(tmp, **stack(per_point, points), seed=rep_seed)
    tmp.rename(out)


def replicate_all(
    kind: str,
    root: Path,
    seed: int,
    workers: int,
    threads: int,
    exclude: tuple[str, ...] = (),
) -> None:
    """replicate(kind) for every finished run of seed but the pairs in exclude
    ("dataset-model"), workers at a time, each in its own process."""
    from concurrent.futures import ThreadPoolExecutor

    jobs = [
        (dataset, model)
        for dataset, model in ORDER
        if f"{dataset}-{model}" not in exclude
        and (root / f"{dataset}-{model}" / f"seed-{seed}" / "meta.json").exists()
        and not (
            root / f"{dataset}-{model}" / f"seed-{seed}" / REPLICATES[kind][1]
        ).exists()
    ]

    def one(job):
        dataset, model = job
        run_dir = root / f"{dataset}-{model}" / f"seed-{seed}"
        env = os.environ | {
            var: str(threads)
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
        cmd = [
            sys.executable,
            "-m",
            "eim.experiments.run",
            "replicate-one",
            kind,
            model,
        ]
        cmd += [dataset, str(seed), str(run_dir), "--threads", str(threads)]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        status = "done" if r.returncode == 0 else "FAILED\n" + r.stderr[-2000:]
        print(f"{status} {dataset}-{model}", flush=True)
        return job, r.returncode

    with ThreadPoolExecutor(workers) as pool:
        failed = [job for job, code in pool.map(one, jobs) if code != 0]
    print(f"{len(jobs) - len(failed)} of {len(jobs)} replicates finished", flush=True)
    for job in failed:
        print("failed:", *job, flush=True)


def cost_one(model: str, dataset: str, out: Path) -> dict:
    """Seconds to train to the budget and to explain one point (the mean of
    the first and the last saved points), at seed 0; nothing is kept."""
    a, params = _setup(dataset, 0)
    budget = BUDGETS[(dataset, model)]
    t0 = time.time()
    m = _model_class(model, dataset)(a, budget, 0, out)
    train = time.time() - t0
    times = []
    for p in (m.points[0], m.points[-1]):
        m.load(int(p))
        t0 = time.time()
        _explain(m, a, params, 0)
        times.append(time.time() - t0)
    return {
        "train": train,
        "per_point": float(np.mean(times)),
        "n_points": len(m.points),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one")
    one.add_argument("model", choices=MODELS)
    one.add_argument("dataset", choices=list(DATASETS))
    one.add_argument("seed", type=int)
    one.add_argument("out", type=Path)
    one.add_argument("--threads", type=int, default=None)
    al = sub.add_parser("all")
    al.add_argument("root", type=Path)
    al.add_argument("--seeds", type=int, nargs=2, default=(0, 9))
    al.add_argument("--workers", type=int, default=4)
    al.add_argument("--threads", type=int, default=2)
    al.add_argument("--heavy-threads", type=int, default=None)
    c = sub.add_parser("cost-one")
    c.add_argument("model", choices=MODELS)
    c.add_argument("dataset", choices=list(DATASETS))
    sub.add_parser("cost")
    ro = sub.add_parser("replicate-one")
    ro.add_argument("kind", choices=list(REPLICATES))
    ro.add_argument("model", choices=MODELS)
    ro.add_argument("dataset", choices=list(DATASETS))
    ro.add_argument("seed", type=int)
    ro.add_argument("run_dir", type=Path)
    ro.add_argument("--threads", type=int, default=None)
    ra = sub.add_parser("replicate")
    ra.add_argument("kind", choices=list(REPLICATES))
    ra.add_argument("root", type=Path)
    ra.add_argument("--seed", type=int, default=0)
    ra.add_argument("--workers", type=int, default=4)
    ra.add_argument("--threads", type=int, default=2)
    ra.add_argument(
        "--exclude", nargs="*", default=[], choices=[f"{d}-{m}" for d, m in BUDGETS]
    )
    args = p.parse_args()
    if args.cmd == "one":
        run_one(args.model, args.dataset, args.seed, args.out, args.threads)
    elif args.cmd == "all":
        run_all(
            args.root,
            range(args.seeds[0], args.seeds[1] + 1),
            args.workers,
            args.threads,
            args.heavy_threads,
        )
    elif args.cmd == "replicate-one":
        replicate(
            args.kind, args.model, args.dataset, args.seed, args.run_dir, args.threads
        )
    elif args.cmd == "replicate":
        replicate_all(
            args.kind,
            args.root,
            args.seed,
            args.workers,
            args.threads,
            tuple(args.exclude),
        )
    elif args.cmd == "cost-one":
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(cost_one(args.model, args.dataset, Path(tmp))))
    else:
        for dataset, model in BUDGETS:
            r = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eim.experiments.run",
                    "cost-one",
                    model,
                    dataset,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            c = json.loads(r.stdout.strip().splitlines()[-1])
            total = c["train"] + c["per_point"] * (c["n_points"] + 1)
            print(
                f"{dataset:14s} {model}: train {c['train']:7.1f} s, "
                f"{c['per_point']:6.2f} s/point x {c['n_points']:4d} points "
                f"-> {total / 60:7.1f} min per seed",
                flush=True,
            )


if __name__ == "__main__":
    main()
