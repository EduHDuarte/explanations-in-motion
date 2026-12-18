"""The main table and the counts within the noise band with more repeats of the
permutation importance.

    uv run python -m eim.thesis.repeats

It reads the reduced runs and readings tables that
``eim.experiments.repeats_tables`` writes, for the 5 repeats of the runs
(``n5``) and for 50 (``n50``), and feeds them to ``eim.thesis.results``: the
table, readings, noise band and counts are those of the main table. Only the
repeats differ.

Writes ``tables/results-repeats-50.tex``.
"""

from pathlib import Path

import pandas as pd

from eim.thesis import paths, results

TABLE = paths.TABLES / "results-repeats-50.tex"
# the number of attributes of a perfect pair, for a width counted from agreement
PERFECT_WIDTH = {"spearman": 1.0, "cosine": 0.0, "relative_l2": 0.0}


def root() -> Path:
    return paths.repeats_root()


def inputs(kind: str, base: Path | None = None) -> dict:
    """The readings, runs, norm ratios, L2 noise and per-seed unit rows of kind
    ("n5" or "n50")."""
    base = (base if base is not None else root()) / kind
    readings = results.load("readings", base / "analysis")
    runs = results.load("runs", base / "analysis")
    sizes = results.size_rows(runs, base / "runs")
    l2 = results.l2_noise_rows(runs, base / "runs")
    return {
        "readings": readings,
        "runs": runs,
        "sizes": sizes,
        "l2": l2,
        "units": results.unit_rows(readings, runs, l2_noise=l2),
    }


def write_table(data: dict, path=TABLE) -> Path:
    return results.write_milestone_table(
        data["readings"],
        data["runs"],
        path=path,
        norm_ratios=data["sizes"],
        l2_noise=data["l2"],
    )


def counts(data: dict) -> dict[str, tuple[int, int]]:
    return results.noise_counts(data["units"])


def band_width(units: pd.DataFrame) -> pd.DataFrame:
    """Per pair and measure, the median band and its width: the distance of the
    band from perfect agreement, in the unit of the measure (1 - rho; the k
    attributes minus those in common; degrees; percent)."""
    med = results.unit_medians(units).dropna(subset=["noise"])
    perfect = [
        med.loc[i, "k"] if m == "jaccard" else PERFECT_WIDTH[m]
        for i, m in zip(med.index, med.index.get_level_values("measure"), strict=True)
    ]
    med["width"] = (med["noise"] - perfect).abs()
    return med


def compare(few: dict, many: dict) -> dict:
    """The counts, the bands and the pairs that changed side of the band
    between the ``few`` and ``many`` repeats."""
    a, b = band_width(few["units"]), band_width(many["units"])
    both = a.add_suffix("_5").join(b.add_suffix("_50"), how="inner")
    # a band of width zero (the same top-k set in both explanations) has no ratio
    both["ratio"] = both["width_5"] / both["width_50"].where(both["width_50"] > 0)
    inside = {}
    for tag, med in (("5", a), ("50", b)):
        inside[tag] = pd.Series(
            [
                results.within_noise(m, v, n)
                for m, v, n in zip(
                    med.index.get_level_values("measure"),
                    med["value"],
                    med["noise"],
                    strict=True,
                )
            ],
            index=med.index,
        )
    side = pd.DataFrame({"inside_5": inside["5"], "inside_50": inside["50"]}).dropna()
    changed = side[side["inside_5"] != side["inside_50"]]
    return {
        "counts": {"5": counts(few), "50": counts(many)},
        "strict": {
            "5": results.noise_counts(few["units"], 0.95),
            "50": results.noise_counts(many["units"], 0.95),
        },
        "bands": both,
        "changed": changed.join(both[["value_5", "noise_5", "value_50", "noise_50"]]),
    }


def report(result: dict) -> str:
    """The counts, the band widths and the pairs that changed side, as text."""
    out = []
    for measure in results.READINGS:
        c5, c50 = (result["counts"][n][measure] for n in ("5", "50"))
        out.append(
            f"within the noise, {measure}: 5 repeats {c5[0]} of {c5[1]}, "
            f"50 repeats {c50[0]} of {c50[1]}"
        )
    bands = result["bands"]
    for measure in results.READINGS:
        part = bands[bands.index.get_level_values("measure") == measure]
        w5, w50 = part["width_5"].median(), part["width_50"].median()
        out.append(
            f"band width, {measure}: median over pairs {w5:.4g} (5) and {w50:.4g} "
            f"(50), ratio of the medians {w5 / w50 if w50 > 0 else float('nan'):.2f}; "
            f"pair ratios: median {part['ratio'].median():.2f}, range "
            f"{part['ratio'].min():.2f} to {part['ratio'].max():.2f}, "
            f"{int(part['ratio'].isna().sum())} pairs with width 0 at 50"
        )
    for n, q in (("5", result["strict"]["5"]), ("50", result["strict"]["50"])):
        out.append(f"95th percentile band, {n} repeats: {q}")
    out.append(result["changed"].to_string())
    return "\n".join(out)


if __name__ == "__main__":
    few, many = inputs("n5"), inputs("n50")
    print(write_table(many))
    print(report(compare(few, many)))
