"""Readings of the finished runs: magnitudes of change, no verdict.

A distance is reported beside the noise floor that serves as its unit, never
against a cut-off: no threshold turns the distance into a verdict such as
"stabilized".

For each measure, reference and loss milestone: the distance of the
explanation at the milestone to its reference, in absolute value and in units
of the method's noise floor; the tolerance a stabilization rule would need
after the milestone; and, against the final explanation, the fraction of the
change completed at the milestone. Every distance is 0 for equal vectors:
1 - Spearman, 1 - cosine, relative L2 and 1 - top-k Jaccard.

    uv run python -m eim.experiments.analysis table ROOT OUT [--workers 4]
    uv run python -m eim.experiments.analysis bootstrap ROOT OUT [--resamples 1000]
    uv run python -m eim.experiments.analysis guard ROOT OUT

table writes readings.csv, runs.csv, truth.csv and summary.csv; bootstrap
(after table) writes bootstrap.csv; guard writes guard.csv.
"""

import itertools
import json
import time
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

from eim.experiments.experiment import STREAMS
from eim.experiments.metrics import REFERENCES, global_vectors, measures

PATIENCE = 10
TOL = 1e-4
GL_ALPHA = 2.0
MILESTONES = ("holdout_min", "patience", "gl2")
# A floor below this is float rounding between two exact computations (the
# enumerated KernelSHAP of Iris and California gives about 1e-16), so zero.
ZERO_FLOOR = 1e-12

# The second series of each sampling method; the other methods have no floor.
REPLICATE_FILES = {
    "permutation": "permutation_replicate.npz",
    "kernel_shap": "sampling_replicate.npz",
    "lime": "sampling_replicate.npz",
    "smoothgrad": "sampling_replicate.npz",
}


def distances(k: int) -> dict:
    """The four measures as distances, the Jaccard one at k."""
    out = {}
    for name, fn in measures(k).items():
        if name == "relative_l2":
            out[name] = fn
        else:
            out[name] = lambda a, ref, fn=fn: 1.0 - fn(a, ref)
    return out


def patience_point(points, losses, n: int = PATIENCE, tol: float = TOL):
    """First point at which scikit-learn's no-improvement count passes n
    (MLPClassifier._update_no_improvement_count, 1.9.1): a loss not below the
    least so far minus tol adds 1, any other resets the count, and the least
    so far follows every lower loss. None if it never passes n."""
    best, count = np.inf, 0
    for p, loss in zip(points, losses, strict=True):
        count = count + 1 if loss > best - tol else 0
        best = min(best, loss)
        if count > n:
            return int(p)
    return None


def gl_point(points, losses, alpha: float = GL_ALPHA):
    """First point at which the generalization loss of Prechelt (1998, §3),
    100 (loss / least so far - 1), passes alpha. None if it never does."""
    best = np.inf
    for p, loss in zip(points, losses, strict=True):
        best = min(best, loss)
        if 100.0 * (loss / best - 1.0) > alpha:
            return int(p)
    return None


def restored_point(points, losses, fired):
    """The point a stopping rule returns when it fires at fired: the least
    loss seen up to it, as scikit-learn's validation-based stopping restores
    its best weights (MLPClassifier._fit_stochastic, 1.9.1) and as Prechelt
    (1998, §3) returns the weights of the lowest validation error so far.
    None if the rule does not fire."""
    if fired is None:
        return None
    pts, ls = np.asarray(points), np.asarray(losses, dtype=float)
    upto = pts <= fired
    return int(pts[upto][np.argmin(ls[upto])])


def milestone_points(points, losses, min_point: int) -> dict:
    """The three milestones as training points, with the point each rule
    fires and the point it restores. The rules start at the first trained
    point (the MLP's point 0 is the untrained model), as scikit-learn's loss
    curve starts after the first epoch; the minimum is the run's own saved
    minimum."""
    pts, ls = np.asarray(points), np.asarray(losses, dtype=float)
    trained = pts >= 1
    out = {"holdout_min": int(min_point)}
    for name, rule in (("patience", patience_point), ("gl2", gl_point)):
        fired = rule(pts[trained], ls[trained])
        out[name] = fired
        out[f"{name}_restored"] = restored_point(pts[trained], ls[trained], fired)
    return out


# The milestones at which an explanation is read, and the point each is read
# at: a rule is read at the model it restores, not where it fires.
READ_AT = {
    "holdout_min": "holdout_min",
    "patience": "patience_restored",
    "gl2": "gl2_restored",
}


def read_index(saved: np.ndarray, point: int):
    """Index of the first saved point at or after point; None past the last."""
    i = int(np.searchsorted(saved, point, side="left"))
    return i if i < len(saved) else None


def pair_floor(floor: np.ndarray, t: int, r: int) -> float:
    """The floor of the distance between points t and r: the quadratic mean of
    the floors of the two points, the scale of a distance whose two ends both
    carry the method's noise."""
    return float(np.sqrt((floor[t] ** 2 + floor[r] ** 2) / 2))


def seed_scale(vectors: np.ndarray, d) -> np.ndarray:
    """The seed scale at every point: the median, over the pairs of seeds, of
    the distance between the global vectors of the two seeds. vectors is
    (seeds, points, attributes); NaN with fewer than 2 seeds."""
    pairs = list(itertools.combinations(range(len(vectors)), 2))
    if not pairs:
        return np.full(vectors.shape[1], np.nan)
    return np.array(
        [
            np.median([d(vectors[i][t], vectors[j][t]) for i, j in pairs])
            for t in range(vectors.shape[1])
        ]
    )


def seed_scales(saved: list, vectors: list, d) -> tuple[np.ndarray, np.ndarray]:
    """The seed scale at the points saved in every seed. saved and vectors
    hold, per seed, its saved points and global vectors."""
    common = reduce(np.intersect1d, saved)
    stack = np.array(
        [v[np.searchsorted(s, common)] for s, v in zip(saved, vectors, strict=True)]
    )
    return common, seed_scale(stack, d)


def scale_at(common: np.ndarray, scale: np.ndarray, point: float) -> float:
    """The seed scale at a point: at the nearest common point, the earlier one
    on a tie (a seed's own minimum is not saved in the others)."""
    if np.isnan(point):
        return float("nan")
    return float(scale[int(np.argmin(np.abs(common - point)))])


def seed_scale_of_pair(common, scale, t: float, r: float) -> float:
    """The seed scale of the distance between points t and r: the quadratic
    mean of the scales at the two points, as for the floor."""
    st, sr = scale_at(common, scale, t), scale_at(common, scale, r)
    return float(np.sqrt((st**2 + sr**2) / 2))


def _ratio(d: float, floor: float) -> float:
    return d / floor if floor > ZERO_FLOOR else float("nan")


def _max(x: np.ndarray) -> float:
    """The largest value; NaN for no value or if any is NaN."""
    return float(x.max()) if len(x) else float("nan")


def read(
    vectors: np.ndarray,
    saved: np.ndarray,
    milestone_index: dict,
    k: int,
    replicate: np.ndarray | None = None,
    floors: dict | None = None,
) -> list[dict]:
    """The readings of one method in one run. vectors and replicate are the
    global vectors (points, attributes) of the series and of its replicate at
    the saved points; milestone_index maps each milestone to its saved index
    (None when it does not fire within the budget). Without a replicate, the
    floor and the ratio are NaN. The tolerance is NaN for a milestone at the
    last point (no point after it) or if a distance after it is NaN. floors
    (measure name to the floor at every point) replaces the one computed from
    the replicate, to hold a floor from another sample."""
    n, last, hmin = len(vectors), len(vectors) - 1, milestone_index["holdout_min"]
    rows = []
    for name, d in distances(k).items():
        if floors is not None:
            floor = floors[name]
        elif replicate is None:
            floor = None
        else:
            floor = np.array([d(a, b) for a, b in zip(vectors, replicate, strict=True)])
        refs = {"previous": lambda t: t - 1, "final": lambda t: last}
        refs["holdout_min"] = lambda t: hmin
        dist = {
            ref: np.array(
                [
                    d(vectors[t], vectors[refs[ref](t)])
                    if refs[ref](t) >= 0
                    else np.nan
                    for t in range(n)
                ]
            )
            for ref in REFERENCES
        }
        whole = dist["final"][0]
        whole_floor = np.nan if floor is None else pair_floor(floor, 0, last)
        for ms in MILESTONES:
            m = milestone_index[ms]
            for ref in REFERENCES:
                row = {"measure": name, "reference": ref, "milestone": ms}
                nan = float("nan")
                if m is None or (ref == "previous" and m == 0):
                    rows.append(
                        row
                        | {
                            "point": None if m is None else int(saved[m]),
                            "ref_point": nan,
                            "distance": nan,
                            "floor": nan,
                            "in_floors": nan,
                            "tolerance": nan,
                            "fraction": nan,
                        }
                    )
                    continue
                r = refs[ref](m)
                fl = nan if floor is None else pair_floor(floor, m, r)
                fraction = nan
                above = floor is None or whole > max(whole_floor, ZERO_FLOOR)
                if ref == "final" and whole > 0 and above:
                    fraction = 1.0 - dist["final"][m] / whole
                rows.append(
                    row
                    | {
                        "point": int(saved[m]),
                        "ref_point": int(saved[r]),
                        "distance": float(dist[ref][m]),
                        "floor": fl,
                        "in_floors": _ratio(dist[ref][m], fl),
                        "tolerance": _max(dist[ref][m + 1 :]),
                        "fraction": fraction,
                    }
                )
    return rows


def truth_fraction(vectors: np.ndarray, informative) -> np.ndarray:
    """Per point, the share of sum |v| on the informative attributes."""
    a = np.abs(vectors)
    return a[:, informative].sum(axis=1) / a.sum(axis=1)


def _milestone_index(saved: np.ndarray, meta: dict, hist: dict) -> tuple:
    """The milestones as points and as saved indices; the minimum must be a
    saved point."""
    points = milestone_points(hist["points"], hist["holdout"], meta["min_point"])
    index = {
        ms: None if points[at] is None else read_index(saved, points[at])
        for ms, at in READ_AT.items()
    }
    i = index["holdout_min"]
    if i is None or saved[i] != meta["min_point"]:
        raise ValueError(f"the minimum {meta['min_point']} is not a saved point")
    return points, index


def _replicate(run_dir: Path, method: str, saved: np.ndarray):
    name = REPLICATE_FILES.get(method)
    if name is None or not (run_dir / name).exists():
        return None
    rep = np.load(run_dir / name)
    if not np.array_equal(rep["points"], saved):
        raise ValueError(f"{run_dir / name} has other points than the run")
    return rep[method]


def read_run(run_dir: Path, method: str, rows: np.ndarray | None = None) -> list:
    """The readings of method in a finished run, from its files. rows picks
    explained rows of a local method (for the bootstrap); a global method
    (permutation) is taken as it is."""
    meta = json.loads((run_dir / "meta.json").read_text())
    hist = json.loads((run_dir / "history.json").read_text())
    e = np.load(run_dir / "explanations.npz")
    saved = e["points"]

    def vectors(x):
        return global_vectors(x if rows is None or x.ndim == 2 else x[:, rows])

    rep = _replicate(run_dir, method, saved)
    _, index = _milestone_index(saved, meta, hist)
    replicate = None if rep is None else vectors(rep)
    return read(vectors(e[method]), saved, index, meta["jaccard_k"], replicate)


# The attributes that carry the label (the first columns of the data set).
INFORMATIVE = {
    "synthetic": [f"f{i:02d}" for i in range(5)],
    "sparse_parity": [f"f{i:02d}" for i in range(3)],
}
STATS = ("distance", "in_floors", "in_seed_scale", "tolerance", "fraction")


def run_rows(run_dir: Path) -> tuple[list[dict], dict, list[dict]]:
    """Every method of one finished run: its readings, one row of the run
    (milestone points and the share of the budget after the minimum) and,
    for a data set with known truth, the truth fraction at every saved
    point."""
    meta = json.loads((run_dir / "meta.json").read_text())
    hist = json.loads((run_dir / "history.json").read_text())
    e = np.load(run_dir / "explanations.npz")
    saved = e["points"]
    points, index = _milestone_index(saved, meta, hist)
    key = {"dataset": meta["dataset"], "model": meta["model"], "seed": meta["seed"]}
    run = key | {
        "budget": meta["budget"],
        "n_points": len(saved),
        "jaccard_k": meta["jaccard_k"],
        "missing_replicates": sorted(
            {f for m, f in REPLICATE_FILES.items() if m in e.files}
            - {f.name for f in run_dir.glob("*_replicate.npz")}
        ),
        **{f"{ms}_point": p for ms, p in points.items()},
        "after_min": 1.0 - meta["min_point"] / meta["budget"],
    }
    methods = [m for m in e.files if m != "points"]
    readings, truth = [], []
    informative = INFORMATIVE.get(meta["dataset"])
    for method in methods:
        vectors = global_vectors(e[method])
        rep = _replicate(run_dir, method, saved)
        replicate = None if rep is None else global_vectors(rep)
        for r in read(vectors, saved, index, meta["jaccard_k"], replicate):
            measure = "jaccard" if r["measure"].startswith("jaccard") else r["measure"]
            readings.append(
                key
                | {"method": method, "floor_known": rep is not None}
                | r
                | {"measure": measure}
            )
        if informative is not None:
            cols = [meta["names"].index(n) for n in informative]
            for p, f in zip(saved, truth_fraction(vectors, cols), strict=True):
                truth.append(key | {"method": method, "point": int(p), "truth": f})
    return readings, run, truth


def finished_runs(root: Path) -> list[Path]:
    """The finished runs under root (<pair>/seed-<n> with meta.json); the
    .partial directories of runs in progress are left out."""
    return sorted(
        d
        for d in root.glob("*/seed-*")
        if d.name.removeprefix("seed-").isdigit() and (d / "meta.json").exists()
    )


# Sparse parity has its own network and schedule and no simple reference
NO_GUARD = ("sparse_parity",)


def score_at_min(hist: dict, min_point: int, task: str, y_holdout) -> float:
    """The holdout score at the minimum of the validation loss: the accuracy or,
    on a regression, R^2 of the standardized target from the holdout mean
    squared error, as the reference's is computed
    (eim.experiments.explore.reference)."""
    j = hist["points"].index(min_point)
    if task == "regression":
        return float(1.0 - hist["holdout"][j] / np.var(y_holdout))
    return float(hist["holdout_acc"][j])


def guard(root: Path, out: Path) -> None:
    """guard.csv in out: for every finished run, the holdout score at the
    minimum of the validation loss, the score of the simple reference trained
    on the same split of the same seed, and the number of holdout rows, which
    the guard compares. The model is much below the reference when its median
    over the seeds is more than 2 points (and more than 2 holdout rows) lower:
    the difference of the medians, not the median of the differences."""
    from eim.experiments.explore import reference

    rows = []
    for d in finished_runs(root):
        meta = json.loads((d / "meta.json").read_text())
        if meta["dataset"] in NO_GUARD:
            continue
        hist = json.loads((d / "history.json").read_text())
        ref, y_holdout = reference(meta["dataset"], meta["seed"])
        rows.append(
            {
                "dataset": meta["dataset"],
                "model": meta["model"],
                "seed": meta["seed"],
                "task": meta["task"],
                "score_at_min": score_at_min(
                    hist, meta["min_point"], meta["task"], y_holdout
                ),
                "reference": ref,
                "holdout_rows": len(y_holdout),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "guard.csv", index=False)
    print(f"{len(rows)} runs -> {out / 'guard.csv'}")


def _measure_key(name: str) -> str:
    return "jaccard" if name.startswith("jaccard") else name


def pair_scales(dirs: list[Path]) -> dict:
    """The seed scales of the methods without a replicate in one pair (the
    finished runs of its seeds): {(dataset, model, method, measure):
    (common points, scale)}."""
    metas = [json.loads((d / "meta.json").read_text()) for d in dirs]
    key = (metas[0]["dataset"], metas[0]["model"])
    ks = {m["jaccard_k"] for m in metas}
    if len(ks) != 1:
        raise ValueError(f"{key} has more than one jaccard_k: {sorted(ks)}")
    (k,) = ks
    files = [np.load(d / "explanations.npz") for d in dirs]
    methods = [m for m in files[0].files if m != "points" and m not in REPLICATE_FILES]
    saved = [f["points"] for f in files]
    out = {}
    for method in methods:
        vectors = [global_vectors(f[method]) for f in files]
        for name, d in distances(k).items():
            out[(*key, method, _measure_key(name))] = seed_scales(saved, vectors, d)
    return out


def attach_seed_scale(readings: pd.DataFrame, scales: dict) -> pd.DataFrame:
    """Adds seed_scale (of the distance between point and ref_point) and its
    ratio in_seed_scale; NaN for a method with no scales (a replicate)."""
    scale = np.full(len(readings), np.nan)
    keys = ["dataset", "model", "method", "measure"]
    for key, idx in readings.groupby(keys, sort=False).indices.items():
        if key not in scales:
            continue
        common, s = scales[key]
        t, r = readings["point"].to_numpy(float), readings["ref_point"].to_numpy(float)
        scale[idx] = [seed_scale_of_pair(common, s, t[i], r[i]) for i in idx]
    out = readings.assign(seed_scale=scale)
    out["in_seed_scale"] = [
        _ratio(d, s) for d, s in zip(out["distance"], scale, strict=True)
    ]
    return out


def summarize(readings: pd.DataFrame) -> pd.DataFrame:
    """Across seeds, for every pair, method, measure, reference and
    milestone: the median, least and largest of each reading, over the seeds
    where it exists, and how many seeds have it."""
    keys = ["dataset", "model", "method", "measure", "reference", "milestone"]
    g = readings.groupby(keys, sort=False)
    out = g.size().rename("n_seeds").to_frame()
    for col in (c for c in STATS if c in readings):
        out[f"{col}_n"] = g[col].count()
        out[f"{col}_median"] = g[col].median()
        out[f"{col}_min"] = g[col].min()
        out[f"{col}_max"] = g[col].max()
    return out.reset_index()


def table(root: Path, out: Path, workers: int = 4) -> None:
    """readings.csv, runs.csv, truth.csv and summary.csv of every finished
    run under root, written to out."""
    from concurrent.futures import ProcessPoolExecutor

    dirs = finished_runs(root)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_rows, dirs))
        groups = {}
        for d in dirs:
            groups.setdefault(d.parent, []).append(d)
        scales = {}
        for res in pool.map(pair_scales, groups.values()):
            scales |= res
    readings = pd.DataFrame([r for res in results for r in res[0]])
    readings = attach_seed_scale(readings, scales)
    out.mkdir(parents=True, exist_ok=True)
    readings.to_csv(out / "readings.csv", index=False)
    pd.DataFrame([res[1] for res in results]).to_csv(out / "runs.csv", index=False)
    pd.DataFrame([t for res in results for t in res[2]]).to_csv(
        out / "truth.csv", index=False
    )
    summarize(readings).to_csv(out / "summary.csv", index=False)
    print(f"{len(dirs)} runs, {len(readings)} readings -> {out}")
    missing = [res[1] for res in results if res[1]["missing_replicates"]]
    for r in missing:
        print(
            f"no floor yet: {r['dataset']}-{r['model']} seed {r['seed']}:",
            ", ".join(r["missing_replicates"]),
        )


def bootstrap_counts(seed: int, n_rows: int, resamples: int) -> np.ndarray:
    """(resamples, n_rows): how many times each explained row enters each
    resample (n_rows draws with replacement), from the run's "bootstrap"
    stream. Every method of a run explains the same rows, so all share these."""
    rng = np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(STREAMS["bootstrap"],))
    )
    draws = rng.integers(0, n_rows, (resamples, n_rows))
    return np.stack([np.bincount(d, minlength=n_rows) for d in draws])


def resampled_vectors(phi: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The global vectors (resamples, points, attributes) of the resampled
    rows: mean |phi| with multiplicity, as counts @ |phi| / rows."""
    points, rows, attrs = phi.shape
    flat = np.abs(phi).transpose(1, 0, 2).reshape(rows, points * attrs)
    return (counts @ flat / rows).reshape(len(counts), points, attrs)


def bootstrap_stats(
    phi: np.ndarray,
    replicate: np.ndarray | None,
    counts: np.ndarray,
    saved: np.ndarray,
    index: dict,
    k: int,
    scale: np.ndarray | None = None,
) -> tuple[list[tuple], np.ndarray]:
    """The whole reading of a local method at every resample: the keys
    (measure, reference, milestone) and an array (resamples, keys, STATS).
    Only the distances come from the resampled rows. The floor (from the
    full-sample series and replicate, both (points, rows, attributes)) and,
    without a replicate, scale (per key, from the full sample) stay at their
    full-sample values, so in_floors and in_seed_scale are the resampled
    distance over them; the fraction rule also uses the full-sample floor."""
    vec = resampled_vectors(phi, counts)
    floors = None
    if replicate is not None:
        full, rep = global_vectors(phi), global_vectors(replicate)
        floors = {
            name: np.array([d(a, b) for a, b in zip(full, rep, strict=True)])
            for name, d in distances(k).items()
        }
    out, keys = [], None
    for b in range(len(counts)):
        rows = read(vec[b], saved, index, k, None, floors)
        keys = [
            (_measure_key(r["measure"]), r["reference"], r["milestone"]) for r in rows
        ]
        stats = np.array([[r.get(s, np.nan) for s in STATS] for r in rows])
        if scale is not None and replicate is None:
            stats[:, STATS.index("in_seed_scale")] = [
                _ratio(d, s) for d, s in zip(stats[:, 0], scale, strict=True)
            ]
        out.append(stats)
    return keys, np.stack(out)


def band(values: np.ndarray) -> tuple[float, float, int]:
    """The 2.5 and 97.5 percentiles of the values that exist (not NaN), and
    how many exist; NaN bounds for none."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), len(v)


def bootstrap_run(args: tuple) -> tuple[list[dict], dict]:
    """The bands of every local method of one finished run: its rows and the
    seconds each method took. args is (run_dir, resamples, scales), scales
    mapping (method, measure, reference, milestone) to the seed scale of the
    main table."""
    run_dir, resamples, scales = args
    meta = json.loads((run_dir / "meta.json").read_text())
    hist = json.loads((run_dir / "history.json").read_text())
    e = np.load(run_dir / "explanations.npz")
    saved = e["points"]
    _, index = _milestone_index(saved, meta, hist)
    key = {"dataset": meta["dataset"], "model": meta["model"], "seed": meta["seed"]}
    rows, seconds, counts = [], {}, None
    for method in (m for m in e.files if m != "points" and e[m].ndim == 3):
        t0 = time.perf_counter()
        phi = e[method]
        if counts is None:
            counts = bootstrap_counts(meta["seed"], phi.shape[1], resamples)
        rep = _replicate(run_dir, method, saved)
        if rep is None:
            # the scale is looked up per key, so read the keys from one reading
            keys, _ = bootstrap_stats(
                phi, None, counts[:1], saved, index, meta["jaccard_k"]
            )
            scale = np.array([scales.get((method, *k), np.nan) for k in keys])
        else:
            scale = None
        keys, stats = bootstrap_stats(
            phi, rep, counts, saved, index, meta["jaccard_k"], scale
        )
        for i, (measure, ref, ms) in enumerate(keys):
            row = key | {"method": method, "measure": measure, "reference": ref}
            row["milestone"] = ms
            for j, stat in enumerate(STATS):
                lo, hi, n = band(stats[:, i, j])
                row |= {f"{stat}_lo": lo, f"{stat}_hi": hi, f"{stat}_n": n}
            rows.append(row)
        seconds[method] = time.perf_counter() - t0
    return rows, seconds


def bootstrap(
    root: Path,
    out: Path,
    resamples: int = 1000,
    workers: int = 4,
    pairs: list[str] | None = None,
    seeds: tuple[int, int] | None = None,
    table_csv: Path | None = None,
) -> None:
    """bootstrap.csv in out: for every run, local method, measure, reference
    and milestone, the band of each reading over the resamples of the
    explained rows. The seed scale is read from the main table's readings.csv
    (out/readings.csv unless table_csv is given), so `table` runs first."""
    from concurrent.futures import ProcessPoolExecutor

    table_csv = table_csv or out / "readings.csv"
    if not table_csv.exists():
        raise FileNotFoundError(f"{table_csv} is missing: run `table` first")
    dirs = finished_runs(root)
    if pairs is not None:
        dirs = [d for d in dirs if d.parent.name in pairs]
    if seeds is not None:
        lo, hi = seeds
        dirs = [d for d in dirs if lo <= int(d.name.removeprefix("seed-")) <= hi]
    cols = ["dataset", "model", "seed", "method", "measure", "reference", "milestone"]
    main = pd.read_csv(table_csv, usecols=[*cols, "seed_scale"])
    by_run = {}
    for r in main.itertuples(index=False):
        by_run.setdefault((r.dataset, r.model, r.seed), {})[
            (r.method, r.measure, r.reference, r.milestone)
        ] = r.seed_scale
    jobs = []
    for d in dirs:
        m = json.loads((d / "meta.json").read_text())
        jobs.append(
            (d, resamples, by_run.get((m["dataset"], m["model"], m["seed"]), {}))
        )
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for (d, _, _), (run_rows_, seconds) in zip(
            jobs, pool.map(bootstrap_run, jobs), strict=True
        ):
            rows += run_rows_
            per = ", ".join(f"{m} {s:.1f}s" for m, s in seconds.items())
            print(f"{d.parent.name}/{d.name}: {per}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "bootstrap.csv", index=False)
    print(
        f"{len(dirs)} runs, {len(rows)} rows, {resamples} resamples, "
        f"{time.perf_counter() - t0:.0f}s -> {out}"
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("root", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("bootstrap")
    b.add_argument("root", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--resamples", type=int, default=1000)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--pairs", nargs="+")
    b.add_argument("--seeds", nargs=2, type=int, metavar=("FIRST", "LAST"))
    b.add_argument("--table", type=Path, help="readings.csv; default OUT/readings.csv")
    g = sub.add_parser("guard")
    g.add_argument("root", type=Path)
    g.add_argument("out", type=Path)
    a = p.parse_args()
    if a.cmd == "table":
        table(a.root, a.out, a.workers)
    elif a.cmd == "guard":
        guard(a.root, a.out)
    else:
        bootstrap(a.root, a.out, a.resamples, a.workers, a.pairs, a.seeds, a.table)


if __name__ == "__main__":
    main()
