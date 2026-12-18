"""The fourth corner of the sensitivity of the main table, and the four corners
together: permutation repeats (5 or 50) by training budget (the current one or
two thirds of it).

    uv run python -m eim.thesis.sensitivity

The corner of 50 repeats with two thirds of the budget is the table of
``eim.thesis.budget_shorter`` read from reduced runs that hold the 50-repeat
vectors at the minimum and the final point of the shorter budget (written by
``eim.experiments.repeats_tables --share 2/3``). The other three corners are
the main table, ``eim.thesis.budget_shorter`` on the recorded runs and
``eim.thesis.repeats``. Readings, noise band and counts are those of
``eim.thesis.results``.

Writes ``tables/results-repeats-50-two-thirds.tex`` and
``tables/results-sensitivity.tex``.
"""

from pathlib import Path

import pandas as pd

from eim.thesis import budget_shorter, paths, repeats, results

CORNER_TABLE = paths.TABLES / "results-repeats-50-two-thirds.tex"
SENSITIVITY_TABLE = paths.TABLES / "results-sensitivity.tex"
# columns of the sensitivity table: (repeats, budget label)
CORNERS = (("5", "3"), ("5", "2"), ("50", "3"), ("50", "2"))


def root() -> Path:
    return paths.repeats_root("two-thirds")


def reduced_runs(kind: str, base: Path | None = None) -> Path:
    """The reduced runs of ``kind`` ("n5" or "n50") at the shorter budget."""
    return (base if base is not None else root()) / kind / "runs"


def runs_table() -> pd.DataFrame:
    return results.load("runs")


def write_corner_table(path=CORNER_TABLE, base: Path | None = None) -> Path:
    """The main table with 50 repeats and two thirds of the budget."""
    return budget_shorter.write_table(
        path, runs=runs_table(), root=reduced_runs("n50", base)
    )


def corner_numbers(kind: str = "n50", base: Path | None = None) -> dict:
    """The numbers of ``budget_shorter.compare`` with the reduced runs of kind."""
    return budget_shorter.compare(runs=runs_table(), root=reduced_runs(kind, base))


def within(base: Path | None = None) -> dict[tuple[str, str], dict]:
    """Per corner, the pairs within the band of the median noise, per measure."""
    five = budget_shorter.compare(runs=runs_table())
    return {
        ("5", "3"): five["full_within"],
        ("5", "2"): five["short_within"],
        ("50", "3"): repeats.counts(repeats.inputs("n50")),
        ("50", "2"): corner_numbers("n50", base)["short_within"],
    }


def above(counts: dict[str, tuple[int, int]]) -> dict[str, int]:
    """Per measure, the pairs above the band: those with a band, less those within."""
    return {m: total - inside for m, (inside, total) in counts.items()}


def write_sensitivity_table(
    corners: dict[tuple[str, str], dict], path=SENSITIVITY_TABLE
) -> Path:
    """Per reading and corner, the number of pairs above the median noise band."""
    cols = {c: above(corners[c]) for c in CORNERS}
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\hline",
        " & \\multicolumn{2}{c}{5 repeats} & \\multicolumn{2}{c}{50 repeats} \\\\",
        "reading & 3$\\times$ & 2$\\times$ & 3$\\times$ & 2$\\times$ \\\\",
        "\\hline",
    ]
    for measure in results.READINGS:
        cells = " & ".join(str(cols[c][measure]) for c in CORNERS)
        lines.append(f"{results.READING_LABELS[measure]} & {cells} \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    Path(path).write_text("\n".join(lines))
    return Path(path)


def write_all(base: Path | None = None) -> list[Path]:
    return [
        write_corner_table(base=base),
        write_sensitivity_table(within(base)),
    ]


if __name__ == "__main__":
    for p in write_all():
        print(p)
    n50 = corner_numbers("n50")
    for key in (
        "short_within",
        "short_strict",
        "short_angle_outside",
        "norm_ratio",
        "short_without_reading",
        "without_reading_by_pair",
        "moved",
        "unrecorded_min",
        "changed_side",
    ):
        print(key, n50[key])
    print("corners, within the median band:", within())
