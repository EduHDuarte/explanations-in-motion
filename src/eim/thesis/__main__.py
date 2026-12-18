"""Write the 47 figures and tables of the thesis into the output directory.

    uv run python -m eim.thesis

Reads ``EIM_DATA`` (default ``<repo>/data``) and writes ``EIM_OUTPUT`` (default
``<repo>/outputs``): ``figures/<chapter>/*.pdf`` and ``tables/*.tex``.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

from eim.thesis import artifacts, paths


def _pilot_tolerance() -> list[Path]:
    from eim.thesis import preliminary

    return [preliminary.build()]


def _iris_vector() -> list[Path]:
    from eim.thesis import iris_vector

    return [iris_vector.build()]


def _iris_dates() -> list[Path]:
    from eim.thesis import iris_dates

    reading = iris_dates.read_run(paths.full_runs_dir() / iris_dates.RUN)
    return [iris_dates.write_figure(reading), iris_dates.write_table(reading)]


def _budget_pilot() -> list[Path]:
    from eim.thesis import budget_pilot

    return list(budget_pilot.build())


def _milestones() -> list[Path]:
    from eim.thesis import milestones

    return [milestones.build()]


def _pipeline() -> list[Path]:
    from eim.thesis import pipeline

    return [pipeline.build()]


def _after_min() -> list[Path]:
    from eim.thesis import after_min

    return after_min.write_all()


def _results() -> list[Path]:
    from eim.thesis import results

    return results.write_all()


def _stability_rules() -> list[Path]:
    from eim.thesis import stability_rules

    return stability_rules.write_all()


def _tolerance() -> list[Path]:
    from eim.thesis import tolerance

    return tolerance.write_all()


def _other_methods() -> list[Path]:
    from eim.thesis import other_methods

    return other_methods.write_all()


def _measures() -> list[Path]:
    from eim.thesis import measures

    return [measures.write_toy_table()]


def _datasets() -> list[Path]:
    from eim.thesis import datasets

    return [datasets.write_table(paths.pilot_runs_dir())]


def _software() -> list[Path]:
    from eim.thesis import software

    return [software.write_table(paths.full_runs_dir())]


def _budget_shorter() -> list[Path]:
    from eim.thesis import budget_shorter

    return budget_shorter.write_all()


def _repeats() -> list[Path]:
    from eim.thesis import repeats

    return [repeats.write_table(repeats.inputs("n50"))]


def _repeats_previous() -> list[Path]:
    from eim.thesis import repeats_previous

    return [repeats_previous.write_table(repeats_previous.inputs("n50"))]


def _sensitivity() -> list[Path]:
    from eim.thesis import sensitivity

    return sensitivity.write_all()


STEPS: tuple[Callable[[], list[Path]], ...] = (
    _pilot_tolerance,
    _iris_vector,
    _iris_dates,
    _budget_pilot,
    _milestones,
    _pipeline,
    _after_min,
    _results,
    _stability_rules,
    _tolerance,
    _other_methods,
    _measures,
    _datasets,
    _software,
    _budget_shorter,
    _repeats,
    _repeats_previous,
    _sensitivity,
)


def main() -> int:
    out = paths.output_dir().resolve()
    written: list[Path] = []
    start = time.perf_counter()
    for step in STEPS:
        t0 = time.perf_counter()
        made = [Path(p) for p in step()]
        written += made
        print(
            f"{step.__name__.lstrip('_'):<18} {len(made):>2} files  "
            f"{time.perf_counter() - t0:6.1f} s",
            flush=True,
        )
    relative = sorted(str(p.resolve().relative_to(out)) for p in written)
    if relative != sorted(artifacts.ALL):
        extra = sorted(set(relative) - set(artifacts.ALL))
        missing = sorted(set(artifacts.ALL) - set(relative))
        print(f"unexpected artifacts: {extra}; missing: {missing}", file=sys.stderr)
        return 1
    print(f"{len(relative)} artifacts in {out} ({time.perf_counter() - start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
