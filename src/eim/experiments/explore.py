"""Loss-only exploration of candidate data sets, with the protocol of the pilot.

Each (candidate set, model) pair trains to the ceiling at a seed, with the
losses only and no explanations. The report gives the numbers used to choose
the sets: whether the minimum of the holdout loss falls in the first third of
the ceiling, how rough the curve is, and how the model compares with a simple
reference. Histories go to <root>/<set>-<model>/seed-<n>/, one process per pair
(torch and xgboost never share a process, see eim.experiments.boosting).

    uv run python -m eim.experiments.explore train MODEL SET SEED OUT_ROOT
    uv run python -m eim.experiments.explore run ROOT
        --names vehicle spambase --seeds 0 9
    uv run python -m eim.experiments.explore report --roots DIR... --out DIR
"""

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

from eim.experiments.data import LOADERS, _openml, prepare
from eim.experiments.data import load as load_prepared
from eim.experiments.pilot import MODELS, OBJECTIVES, budget

CEILING = 10_000
THREADS = 2

# OpenML data_id and task of every candidate, pinned by id.
CANDIDATES = {
    "blood": (1464, "binary"),  # blood-transfusion-service-center
    "banknote": (1462, "binary"),  # banknote-authentication
    "pima": (37, "binary"),  # diabetes
    "ionosphere": (59, "binary"),
    "sonar": (40, "binary"),
    "spambase": (44, "binary"),
    "credit_g": (31, "binary"),  # credit-g
    "phoneme": (1489, "binary"),
    "vehicle": (54, "multiclass"),
    "segment": (36, "multiclass"),
    "wine_quality": (40691, "multiclass"),  # wine-quality-red
    "abalone": (183, "regression"),
    "house_16H": (574, "regression"),
    "cpu_act": (197, "regression"),
    "kin8nm": (189, "regression"),
    "elevators": (216, "regression"),
    "pol": (201, "regression"),
    "puma32H": (308, "regression"),
    "ailerons": (296, "regression"),
    "bank32nh": (558, "regression"),
    "space_ga": (507, "regression"),
    "wine_quality_all": (287, "regression"),
    "concrete": (44959, "regression"),
    "energy": (43918, "regression"),
    "bike_sharing": (42712, "regression"),
    "sulfur": (23515, "regression"),
    "delta_elevators": (198, "regression"),
}
# Sets dropped because most seeds had no holdout-loss minimum early enough to
# leave a stretch after it; the report still reads their runs from the roots.
REPLACED = ("wine", "digits", "california")


def load(name: str, seed: int) -> dict:
    """A candidate prepared for one seed, plus the raw attribute count and the
    row count. A name outside CANDIDATES is loaded by eim.experiments.data."""
    if name not in CANDIDATES:
        d = load_prepared(name, seed)
        d["n_attr"], d["n_rows"] = (
            len(d["names"]),
            len(d["y_train"]) + len(d["y_holdout"]),
        )
        return d
    data_id, task = CANDIDATES[name]
    x, y, _, categorical = _openml(data_id, numeric_target=task == "regression")
    d = prepare(x, y, categorical, task, seed)
    d["task"] = task
    d["n_classes"] = None if task == "regression" else int(y.max() + 1)
    d["n_attr"], d["n_rows"] = x.shape[1], len(y)
    return d


def pair_dir(root: Path, name: str, model: str, seed: int) -> Path:
    return root / f"{name}-{model}" / f"seed-{seed}"


def train(model: str, name: str, seed: int, out: Path, threads: int = THREADS):
    """Train one pair to the ceiling and write meta.json and history.json (last,
    so a finished pair is the one that has it)."""
    out.mkdir(parents=True, exist_ok=True)
    d = load(name, seed)
    start = time.time()
    if model == "mlp":
        import torch

        from eim.experiments.mlp import output_size, train_mlp

        torch.set_num_threads(threads)
        hist = train_mlp(
            d["task"],
            output_size(d["task"], d["n_classes"]),
            d["x_train"],
            d["y_train"],
            d["x_holdout"],
            d["y_holdout"],
            CEILING,
            seed,
        )
    else:
        from eim.experiments.boosting import train_xgb

        params = {"objective": OBJECTIVES[d["task"]], "seed": seed, "nthread": threads}
        if d["task"] == "multiclass":
            params["num_class"] = d["n_classes"]
        hist = train_xgb(
            params,
            d["x_train"],
            d["y_train"],
            d["x_holdout"],
            d["y_holdout"],
            CEILING,
        )
    meta = {
        "model": model,
        "dataset": name,
        "seed": seed,
        "task": d["task"],
        "n_rows": d["n_rows"],
        "n_attr": d["n_attr"],
        "n_inputs": d["x_train"].shape[1],
        "ceiling": CEILING,
        "seconds": round(time.time() - start, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "history.json").write_text(json.dumps(hist))


def run(root: Path, jobs: list[tuple[str, str, int]], workers: int, threads: int):
    """Train the (model, set, seed) jobs without a history.json yet, workers at
    a time, each in its own process with threads threads."""
    todo = [
        j
        for j in jobs
        if not (pair_dir(root, j[1], j[0], j[2]) / "history.json").exists()
    ]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}

    def go(job):
        model, name, seed = job
        cmd = [
            sys.executable,
            "-m",
            "eim.experiments.explore",
            "train",
            model,
            name,
            str(seed),
        ]
        cmd += [str(root), "--threads", str(threads)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        status = "ok" if r.returncode == 0 else "FAIL\n" + r.stderr[-800:]
        print(name, model, seed, status, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, todo))


def rise(points, holdout, at: int) -> float:
    """(loss at point `at` - least loss up to it) / least loss up to it."""
    points, holdout = np.asarray(points), np.asarray(holdout, dtype=float)
    k = int(np.flatnonzero(points == at)[0])
    least = holdout[: k + 1].min()
    return float((holdout[k] - least) / least)


def roughness(points, holdout, at: int) -> float:
    """Median |change of the holdout loss| between consecutive points up to
    point `at`, divided by the least loss up to it."""
    points, holdout = np.asarray(points), np.asarray(holdout, dtype=float)
    k = int(np.flatnonzero(points == at)[0])
    part = holdout[: k + 1]
    return float(np.median(np.abs(np.diff(part))) / part.min())


def in_first_third(min_points, ceiling: int = CEILING) -> int:
    """How many seeds have the minimum within the first third of the ceiling."""
    return int(sum(m <= ceiling / 3 for m in min_points))


def median_difference(model_metric, reference_metric) -> float:
    """Difference of the medians over seeds (not the median of the differences),
    positive when the model is above the reference."""
    return float(np.median(model_metric) - np.median(reference_metric))


def history(roots: list[Path], name: str, model: str, seed: int) -> dict | None:
    """The first history to the ceiling found in the roots: <set>-<model>/seed-<n>
    or, for seed 0 only, <set>-<model> itself."""
    for root in roots:
        base = root / f"{name}-{model}"
        for path in (base / f"seed-{seed}", base if seed == 0 else None):
            if path is not None and (path / "history.json").exists():
                h = json.loads((path / "history.json").read_text())
                if h["points"][-1] == CEILING:
                    return h
    return None


@cache
def reference(name: str, seed: int) -> tuple[float, np.ndarray] | None:
    """Accuracy (classification) or R^2 (regression) of the simple reference on
    the holdout, and the holdout targets; None for a set without a loader."""
    from sklearn.linear_model import LinearRegression, LogisticRegression

    if name not in CANDIDATES and name not in LOADERS:
        return None
    d = load(name, seed)
    xt, yt, xh, yh = d["x_train"], d["y_train"], d["x_holdout"], d["y_holdout"]
    if d["task"] == "regression":
        mse = float(np.mean((LinearRegression().fit(xt, yt).predict(xh) - yh) ** 2))
        return 1 - mse / float(np.var(yh)), yh
    return float(LogisticRegression(max_iter=10_000).fit(xt, yt).score(xh, yh)), yh


def _measures(roots, name, model, seeds):
    """Per seed: minimum point, status, budget, and (with the seed-0 budget)
    rise, roughness and the metric at the minimum within that budget."""
    h0 = history(roots, name, model, 0)
    b0 = budget(h0["points"], h0["holdout"], CEILING) if h0 else None
    rows = []
    for s in seeds:
        h = history(roots, name, model, s)
        if h is None:
            continue
        pts, ho = np.asarray(h["points"]), np.asarray(h["holdout"])
        b = budget(pts, ho, CEILING)
        row = {
            "seed": s,
            "min": b["min_point"],
            "status": b["status"],
            "budget": b["budget"],
        }
        if b0 and b0["budget"]:
            k = int(np.flatnonzero(pts == b0["budget"])[0])
            j = int(np.argmin(ho[: k + 1]))
            row["rise"] = rise(pts, ho, b0["budget"])
            row["rough"] = roughness(pts, ho, b0["budget"])
            ref = reference(name, s)
            if ref is not None:
                row["ref"] = ref[0]
                row["metric"] = (
                    h["holdout_acc"][j]
                    if "holdout_acc" in h
                    else 1 - ho[j] / float(np.var(ref[1]))
                )
        rows.append(row)
    return b0, rows


def _pct(x):
    return f"{100 * x:.1f} %"


def _span(v, f=_pct):
    return f"{f(np.median(v))} ({f(min(v))} to {f(max(v))})"


def report(roots: list[Path], out: Path, names: list[str], seeds: list[int]):
    out.mkdir(parents=True, exist_ok=True)
    summary = [
        "| set | model | seeds | minimum (median, range) | in first third "
        "| status and budget (seed 0) | rise at budget (median, range) "
        "| roughness (median) | model - reference (points) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    per_seed = [
        "| set | model | seed | minimum | status | budget "
        "| rise at the seed-0 budget | roughness |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for model in MODELS:
            b0, rows = _measures(roots, name, model, seeds)
            if not rows:
                continue
            mins = [r["min"] for r in rows]
            cells = [
                name,
                model,
                str(len(rows)),
                f"{int(np.median(mins))} ({min(mins)} to {max(mins)})",
                f"{in_first_third(mins)}/{len(rows)}",
                f"{b0['status']}, {b0['budget']}" if b0 else "no seed 0",
            ]
            with_rise = [r for r in rows if "rise" in r]
            cells.append(_span([r["rise"] for r in with_rise]) if with_rise else "")
            cells.append(
                _pct(np.median([r["rough"] for r in with_rise])) if with_rise else ""
            )
            with_ref = [r for r in rows if "ref" in r]
            diff = median_difference(
                [r["metric"] for r in with_ref], [r["ref"] for r in with_ref]
            )
            cells.append(f"{100 * diff:+.1f}" if with_ref else "")
            summary.append("| " + " | ".join(cells) + " |")
            for r in rows:
                rise_s = _pct(r["rise"]) if "rise" in r else ""
                rough_s = _pct(r["rough"]) if "rough" in r else ""
                per_seed.append(
                    f"| {name} | {model} | {r['seed']} | {r['min']} | {r['status']} "
                    f"| {r['budget']} | {rise_s} | {rough_s} |"
                )
    text = "\n".join(summary)
    (out / "summary.md").write_text(text + "\n")
    (out / "per-seed.md").write_text("\n".join(per_seed) + "\n")
    print(text)
    _figure_seed0(roots, out, names)
    _figure_seeds(roots, out, names, seeds)


def _style(ax, pts):
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(pts[0], CEILING)
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.2, lw=0.5)


def _figure_seed0(roots, out, names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [(n, m) for n in names for m in MODELS if history(roots, n, m, 0)]
    if not pairs:
        return
    ncol = 4
    nrow = -(-len(pairs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.2 * nrow), squeeze=False)
    for ax, (n, m) in zip(axes.flat, pairs, strict=False):
        h = history(roots, n, m, 0)
        pts = np.asarray(h["points"])
        b = budget(pts, h["holdout"], CEILING)
        ax.plot(pts, h["train"], color="#2a78d6", lw=1)
        ax.plot(pts, h["holdout"], color="#eb6834", lw=1)
        ax.axvline(b["min_point"], color="#52514e", lw=0.8, ls=":")
        if b["status"] == "ok":
            ax.axvline(b["budget"], color="#52514e", lw=0.8, ls="--")
        low = min(min(h["train"]), min(h["holdout"]))
        ax.set_ylim(max(low, 0) * 0.9, np.percentile(h["holdout"], 99) * 1.1)
        ax.set_title(
            f"{n} {m.upper()}: minimum {b['min_point']}, {b['status']}", fontsize=7
        )
        _style(ax, pts)
    for ax in axes.flat[len(pairs) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "curves-seed0.png", dpi=100)


def _figure_seeds(roots, out, names, seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        n for n in names if all(history(roots, n, m, s) for m in MODELS for s in seeds)
    ]
    if not names:
        return
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 3 * len(names)), squeeze=False)
    cmap = plt.get_cmap("viridis")
    for r, n in enumerate(names):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            b0 = budget(
                history(roots, n, m, 0)["points"],
                history(roots, n, m, 0)["holdout"],
                CEILING,
            )["budget"]
            lows, mins = [], []
            for s in seeds:
                h = history(roots, n, m, s)
                pts, ho = np.asarray(h["points"]), np.asarray(h["holdout"])
                i = int(np.argmin(ho))
                lows.append(ho[i])
                mins.append(int(pts[i]))
                color = cmap(s / max(max(seeds), 1))
                ax.plot(pts, ho, color=color, lw=0.8, alpha=0.85)
                ax.plot(pts[i], ho[i], "o", color=color, ms=4, mec="k", mew=0.4)
            ax.axvline(CEILING / 3, color="#52514e", lw=0.8, ls="--")
            if b0:
                ax.axvline(b0, color="#eb6834", lw=0.8, ls=":")
            ax.set_ylim(min(lows) * 0.9, np.median(lows) * 3)
            ax.set_title(
                f"{n}, {m.upper()}: minimum in first third in "
                f"{in_first_third(mins)}/{len(seeds)}; seed-0 budget {b0}",
                fontsize=8,
            )
            _style(ax, pts)
    fig.suptitle(
        "Holdout loss to the ceiling; dot = minimum, dashed = 1/3 of the ceiling, "
        "dotted = seed-0 budget",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "curves-seeds.png", dpi=90)


def main() -> None:
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("model", choices=MODELS)
    t.add_argument("name", choices=list(CANDIDATES))
    t.add_argument("seed", type=int)
    t.add_argument("root", type=Path)
    t.add_argument("--threads", type=int, default=THREADS)
    r = sub.add_parser("run")
    r.add_argument("root", type=Path)
    r.add_argument(
        "--names", nargs="+", default=list(CANDIDATES), choices=list(CANDIDATES)
    )
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    r.add_argument(
        "--seeds", nargs=2, type=int, default=[0, 0], metavar=("FIRST", "LAST")
    )
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--threads", type=int, default=THREADS)
    q = sub.add_parser("report")
    q.add_argument("--roots", nargs="+", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--names", nargs="+", default=[*CANDIDATES, *REPLACED])
    q.add_argument(
        "--seeds", nargs=2, type=int, default=[0, 9], metavar=("FIRST", "LAST")
    )
    a = p.parse_args()
    if a.cmd == "train":
        train(
            a.model,
            a.name,
            a.seed,
            pair_dir(a.root, a.name, a.model, a.seed),
            a.threads,
        )
    elif a.cmd == "run":
        jobs = [
            (m, n, s)
            for s in range(a.seeds[0], a.seeds[1] + 1)
            for n in a.names
            for m in a.models
        ]
        run(a.root, jobs, a.workers, a.threads)
    else:
        report(a.roots, a.out, a.names, list(range(a.seeds[0], a.seeds[1] + 1)))


if __name__ == "__main__":
    main()
