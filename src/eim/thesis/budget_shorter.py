"""The main table of the results with a shorter training budget.

The distance between the explanation at the minimum of the validation loss and
the final explanation follows the budget left after the minimum, so the table
could measure the budget more than the explanation. This module reads the same
table with every pair trained for a share of its budget (by default two thirds),
simulated on the recorded runs, with no new training:

* the budget of a pair is ``round(budget * share)``, the same for its seeds;
* the final explanation is the last recorded point at or before it;
* the minimum is the recorded point of least validation loss within it (the
  global minimum when that falls within it);
* a seed whose minimum falls on the last point has no reading, as in the main
  table.

The readings, the noise band, the counts and the table are those of
``eim.thesis.results``, which this module only feeds with the shortened series:
``write_milestone_table``, ``unit_rows``, ``noise_counts`` and
``l2_noise_rows``. With ``share=1`` the table is the main one, which a test
checks.

Writes ``tables/results-budget-two-thirds.tex``. Run with
``uv run python -m eim.thesis.budget_shorter``, which also prints the numbers
the text quotes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eim.thesis import paths, results

TABLE = paths.TABLES / "results-budget-two-thirds.tex"
SHARE = 2 / 3
KEY = ["dataset", "model", "seed"]


def shorter_budget(budget: int, share: float = SHARE) -> int:
    """The shorter budget, in training points: ``round(budget * share)``."""
    return round(budget * share)


def _first_least(points, losses) -> int:
    """The point of least finite loss, the earlier one on a tie."""
    losses = np.asarray(losses, dtype=float)
    ok = np.isfinite(losses)
    points = np.asarray(points)[ok]
    return int(points[np.argmin(losses[ok])])


def minimum_within(run_directory: Path, budget: int) -> tuple[int, int]:
    """The minimum of the validation loss within a budget of a run: the least
    loss over the recorded points up to the budget, and, to tell whether that
    choice mattered, the least loss over every training point up to it. The
    two are equal when the global minimum falls within the budget, which the
    run records."""
    d = Path(run_directory)
    saved = np.load(d / "explanations.npz")["points"]
    h = json.loads((d / "history.json").read_text())
    points = np.asarray(h["points"])
    losses = np.asarray(h["holdout"], dtype=float)
    loss = dict(zip(points.tolist(), losses.tolist(), strict=True))
    kept = saved[saved <= budget]
    recorded = _first_least(kept, [loss[int(p)] for p in kept])
    within = points <= budget
    return recorded, _first_least(points[within], losses[within])


def shortened_runs(
    runs: pd.DataFrame, root: Path | None = None, share: float = SHARE
) -> pd.DataFrame:
    """The tabular runs with the shorter budget and the minimum within it
    (``budget``, ``holdout_min_point``, ``after_min``), the original ones kept
    as ``full_budget`` and ``full_min_point``. ``moved`` marks a minimum that
    is not the original one, and ``unrecorded_min`` one whose least loss over
    all the training points was not recorded. The rules of the loss that this
    study does not read here are left empty. The seeds of a pair must share
    one budget."""
    runs = runs[runs["dataset"].isin(results.DATASETS)].copy()
    if (runs.groupby(["dataset", "model"])["budget"].nunique() > 1).any():
        raise ValueError("the seeds of a pair do not share one budget")
    new_budget, new_min, unrecorded = [], [], []
    for _, run in runs.iterrows():
        d = results.run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        budget = shorter_budget(int(run["budget"]), share)
        recorded, epoch = minimum_within(d, budget)
        new_budget.append(budget)
        new_min.append(recorded)
        unrecorded.append(recorded != epoch)
    runs["full_budget"], runs["full_min_point"] = (
        runs["budget"],
        runs["holdout_min_point"],
    )
    runs["budget"], runs["holdout_min_point"] = new_budget, new_min
    runs["after_min"] = 1.0 - runs["holdout_min_point"] / runs["budget"]
    runs["moved"] = runs["holdout_min_point"] != runs["full_min_point"]
    runs["unrecorded_min"] = unrecorded
    for name in (
        "patience_point",
        "gl2_point",
        "patience_restored_point",
        "gl2_restored_point",
    ):
        runs[name] = np.nan
    return runs.reset_index(drop=True)


def readings_within(runs: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """The readings of the minimum against the final explanation, in the form of
    the analysis table (``readings.csv``), on the series that ends at each run's
    ``budget``: per run and measure, the distance between the two points and
    the floor, the quadratic mean of the replicate distances at the two. The
    distance of a point to another is the replicate distance of
    ``results.floor_series`` with the other point as the replicate."""
    out = []
    for _, run in runs.iterrows():
        d = results.run_dir(run["dataset"], run["model"], int(run["seed"]), root)
        e = np.load(d / "explanations.npz")
        n = results.recorded_within(e["points"], run, "budget")
        points = e["points"][:n]
        v = results.global_vectors(e[results.METHOD][:n])
        rep_file = np.load(d / "permutation_replicate.npz")
        rep = results.global_vectors(rep_file[results.METHOD][:n])
        t = results.read_point(points, run, "holdout_min")
        if t is None:
            continue
        last, k = n - 1, int(run["jaccard_k"])
        both = [t, last]
        floor = results.floor_series(v[both], rep[both], k)
        dist = results.floor_series(v[[t]], v[[last]], k)
        for measure in results.READINGS:
            out.append(
                {
                    "dataset": run["dataset"],
                    "model": run["model"],
                    "seed": int(run["seed"]),
                    "method": results.METHOD,
                    "measure": measure,
                    "reference": "final",
                    "milestone": "holdout_min",
                    "point": int(points[t]),
                    "ref_point": int(points[last]),
                    "distance": float(dist[measure][0]),
                    "floor": results._quadratic_mean(*floor[measure]),
                }
            )
    return pd.DataFrame(out)


def sides(rows: pd.DataFrame) -> dict[tuple[str, str, str], bool]:
    """Per pair and measure, whether the median reading is within the band of the
    noise (``within_noise`` on the medians of ``unit_medians``)."""
    med = results.unit_medians(rows).dropna(subset=["noise"])
    return {
        key: results.within_noise(key[2], r["value"], r["noise"])
        for key, r in med.iterrows()
    }


def _full(runs, readings):
    sizes, l2 = results.size_rows(runs), results.l2_noise_rows(runs)
    units = results.unit_rows(readings, runs, l2_noise=l2)
    return units, sizes


def _short(runs, root, share):
    short = shortened_runs(runs, root, share)
    readings = readings_within(short, root)
    l2 = results.l2_noise_rows(short, root, limit="budget")
    units = results.unit_rows(readings, short, l2_noise=l2)
    sizes = results.size_rows(short, root, limit="budget")
    return short, readings, l2, units, sizes


def write_table(
    path=TABLE,
    share: float = SHARE,
    runs: pd.DataFrame | None = None,
    root: Path | None = None,
) -> Path:
    """The main table of the results on the shorter budget, in its format."""
    runs = results.load("runs") if runs is None else runs
    short, readings, l2, _, sizes = _short(runs, root, share)
    return results.write_milestone_table(
        readings, short, path, norm_ratios=sizes, l2_noise=l2
    )


def _angle_outside(rows: pd.DataFrame) -> tuple[float, float, int]:
    """The smallest and largest median angle among the pairs outside the band of
    the noise, and the number of those pairs."""
    med = results.unit_medians(rows).dropna(subset=["noise"])
    angles = med[med.index.get_level_values("measure") == "cosine"]
    out = angles[angles["value"] > angles["noise"] + results.READING_TOLERANCE]
    return float(out["value"].min()), float(out["value"].max()), len(out)


def compare(
    share: float = SHARE, runs: pd.DataFrame | None = None, root: Path | None = None
) -> dict:
    """The numbers of the comparison between the full budget and the shorter one:
    the pairs within the noise per measure (with the band of the median noise
    and with the stricter one of the 95th percentile), the pairs that change
    side, the angles outside the band, the norm ratios of the MLP, and the
    seeds whose minimum moved, was not a recorded minimum, or has no reading."""
    runs = results.load("runs") if runs is None else runs
    readings = results.load("readings")
    full_units, full_sizes = _full(
        runs[runs["dataset"].isin(results.DATASETS)], readings
    )
    short, _, _, units, sizes = _short(runs, root, share)
    ratios = {
        label: results.median_norm_ratio(u, s)
        for label, u, s in (("full", full_units, full_sizes), ("short", units, sizes))
    }
    before, after = sides(full_units), sides(units)
    changed = [
        (key, before[key], after[key]) for key in before if before[key] != after[key]
    ]

    def without_reading(u):
        read = u.dropna(subset=["value"])[KEY].drop_duplicates()
        return len(short) - len(read)

    full_read = full_units.dropna(subset=["value"])[KEY].drop_duplicates()
    return {
        "budgets": {
            (d, m): (int(g["full_budget"].iloc[0]), int(g["budget"].iloc[0]))
            for (d, m), g in short.groupby(["dataset", "model"])
        },
        "full_within": results.noise_counts(full_units),
        "short_within": results.noise_counts(units),
        "full_strict": results.noise_counts(full_units, 0.95),
        "short_strict": results.noise_counts(units, 0.95),
        "changed_side": changed,
        "full_angle_outside": _angle_outside(full_units),
        "short_angle_outside": _angle_outside(units),
        "norm_ratio": {
            pair: (float(ratios["full"][pair]), float(ratios["short"][pair]))
            for pair in ratios["full"].index
            if pair[1] == "mlp"
        },
        "runs": len(short),
        "moved": int(short["moved"].sum()),
        "moved_by_pair": short[short["moved"]]
        .groupby(["dataset", "model"])
        .size()
        .to_dict(),
        "unrecorded_min": int(short["unrecorded_min"].sum()),
        "full_without_reading": len(short) - len(full_read),
        "short_without_reading": without_reading(units),
        "without_reading_by_pair": _missing_by_pair(short, units),
    }


def _missing_by_pair(short: pd.DataFrame, units: pd.DataFrame) -> dict:
    read = units.dropna(subset=["value"])[KEY].drop_duplicates()
    gone = short.merge(read, on=KEY, how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    return gone.groupby(["dataset", "model"]).size().to_dict()


def write_all() -> list[Path]:
    return [write_table()]


if __name__ == "__main__":
    for p in write_all():
        print(p)
    for key, value in compare().items():
        print(key, value)
