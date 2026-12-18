"""The reading of the minimum against the previous recorded point, with more
repeats of the permutation importance.

    uv run python -m eim.thesis.repeats_previous

It reads the reduced runs and readings tables that
``eim.experiments.repeats_tables`` writes with ``--previous-source`` (the
minimum, the previous recorded point and the last one), for the 5 repeats of the
runs (``n5``) and for 50 (``n50``). The readings, noise band, table and counts
come from ``eim.thesis.results`` and the comparison between repeats from
``eim.thesis.repeats``; only the reference differs.

Writes ``tables/results-repeats-50-previous.tex``.
"""

from pathlib import Path

from eim.thesis import budget_shorter, paths, repeats, results

TABLE = paths.TABLES / "results-repeats-50-previous.tex"
REFERENCE, MILESTONE = "previous", "holdout_min"


def root() -> Path:
    return paths.repeats_root("previous")


def inputs(kind: str, base: Path | None = None) -> dict:
    """The readings, runs, L2 noise and per-seed unit rows of kind ("n5" or
    "n50"), against the previous recorded point."""
    base = (base if base is not None else root()) / kind
    readings = results.load("readings", base / "analysis")
    runs = results.load("runs", base / "analysis")
    l2 = results.l2_noise_rows(runs, base / "runs", reference=REFERENCE)
    return {
        "readings": readings,
        "runs": runs,
        "l2": l2,
        "units": results.unit_rows(
            readings, runs, MILESTONE, l2_noise=l2, reference=REFERENCE
        ),
    }


def write_table(data: dict, path=TABLE) -> Path:
    return results.write_reading_table(
        data["readings"],
        data["runs"],
        REFERENCE,
        MILESTONE,
        data["l2"],
        path,
    )


def above(counts: dict[str, tuple[int, int]]) -> dict[str, int]:
    """Per measure, the pairs above the band: those with a band, less those within."""
    return {m: total - inside for m, (inside, total) in counts.items()}


if __name__ == "__main__":
    few, many = inputs("n5"), inputs("n50")
    print(write_table(many))
    result = repeats.compare(few, many)
    print(repeats.report(result))
    for n, data in (("5", few), ("50", many)):
        print(f"{n} repeats, above the median band:", above(repeats.counts(data)))
        print(f"{n} repeats, above the 95th percentile band:")
        print(above(results.noise_counts(data["units"], 0.95)))
        print(f"{n} repeats, angle outside (min, max, n):")
        print(budget_shorter._angle_outside(data["units"]))
