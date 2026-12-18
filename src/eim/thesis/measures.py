"""The toy example and the resolution of the measures chapter.

The four measures copy the study's implementation in
``eim.experiments.metrics`` (whose Spearman calls scipy and gives the same
values): Spearman with ties at their mean rank, cosine,
relative L2 with the norm of the reference in the denominator, and the Jaccard
index of the k entries largest in absolute value, ties keeping the lower index.
Each is read in its own unit, as in the results: rho itself, the features the
two top-k sets have in common, the angle in degrees and the relative L2
distance in percent.

The toy example is one reference vector over four features and five
variants, each changing one aspect of it. It is built to show the
definitions; it is not data. Writes ``tables/measures-toy.tex``, a bare
``tabular``; the chapter adds the caption. The resolution functions back the
numbers the chapter gives for Iris and Spambase.

Run with ``uv run python -m eim.thesis.measures``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eim.thesis import paths

TOY_TABLE = paths.TABLES / "measures-toy.tex"

# --- the four measures ------------------------------------------------------


def spearman(a: np.ndarray, ref: np.ndarray) -> float:
    """Spearman rank correlation, ties at their mean rank; NaN for a constant
    vector."""
    a, ref = np.asarray(a, float), np.asarray(ref, float)
    if np.ptp(a) == 0 or np.ptp(ref) == 0:
        return float("nan")
    ra = pd.Series(a).rank().to_numpy()
    rr = pd.Series(ref).rank().to_numpy()
    return float(np.corrcoef(ra, rr)[0, 1])


def cosine(a: np.ndarray, ref: np.ndarray) -> float:
    """Cosine similarity; NaN for a zero vector."""
    na, nr = np.linalg.norm(a), np.linalg.norm(ref)
    return float("nan") if na == 0 or nr == 0 else float(a @ ref / (na * nr))


def relative_l2(a: np.ndarray, ref: np.ndarray) -> float:
    """||a - ref|| / ||ref||; NaN for a zero reference."""
    nr = np.linalg.norm(ref)
    return float("nan") if nr == 0 else float(np.linalg.norm(a - ref) / nr)


def jaccard(a: np.ndarray, ref: np.ndarray, k: int) -> float:
    """Jaccard index of the sets of the k largest entries by signed value, so a
    negative entry ranks below every non-negative one, ties keeping the lower
    index (stable argsort)."""
    if not 1 <= k <= len(a):
        raise ValueError("need 1 <= k <= number of features")
    top_a = set(np.argsort(-a, kind="stable")[:k].tolist())
    top_r = set(np.argsort(-ref, kind="stable")[:k].tolist())
    return len(top_a & top_r) / len(top_a | top_r)


# --- the readings -----------------------------------------------------------


def angle(a: np.ndarray, ref: np.ndarray) -> float:
    """The angle between the vectors in degrees, from the chord between the
    vectors scaled to unit norm, which keeps small angles exact."""
    a, ref = np.asarray(a, float), np.asarray(ref, float)
    chord = np.linalg.norm(a / np.linalg.norm(a) - ref / np.linalg.norm(ref))
    return float(np.degrees(2.0 * np.arcsin(chord / 2.0)))


def in_common(a: np.ndarray, ref: np.ndarray, k: int) -> int:
    """The features the two top-k sets share: j, where the Jaccard index is
    j / (2k - j)."""
    j = jaccard(a, ref, k)
    return round(2 * k * j / (1 + j))


# --- the toy example --------------------------------------------------------

FEATURES = ("x1", "x2", "x3", "x4")
REFERENCE = np.array([0.80, 0.09, 0.07, 0.04])
TOY_K = 2


@dataclass(frozen=True)
class Case:
    """One variant of the reference and the change it makes."""

    key: str
    label: str
    vector: np.ndarray


CASES: tuple[Case, ...] = (
    Case("scale", "scale, $2r$", 2 * REFERENCE),
    Case(
        "inside",
        "order inside the top-2",
        REFERENCE[[1, 0, 2, 3]],
    ),
    Case("tail", "order in the tail", REFERENCE[[0, 1, 3, 2]]),
    Case(
        "composition",
        "composition",
        REFERENCE[[0, 2, 1, 3]],
    ),
    # the same order and sum, with weight moved from x3 and x4 to x2
    Case("shape", "shape", np.array([0.80, 0.15, 0.04, 0.01])),
)


def _reading(vector: np.ndarray) -> dict:
    return {
        "spearman": spearman(vector, REFERENCE),
        "in_common": in_common(vector, REFERENCE, TOY_K),
        "angle": angle(vector, REFERENCE),
        "relative_l2": 100 * relative_l2(vector, REFERENCE),
    }


def toy_rows() -> list[dict]:
    """Each case compared with the reference in the four readings."""
    return [
        {"key": c.key, "label": c.label, "vector": c.vector} | _reading(c.vector)
        for c in CASES
    ]


def _rho(x: float) -> str:
    """rho with one decimal, or 1 when it is exactly that."""
    return "1" if round(x, 12) == 1 else f"{x:.1f}"


def _percent(x: float) -> str:
    """As the results write it: no decimal from 10% on."""
    return f"{x:.0f}\\%" if round(x, 1) >= 10 else f"{x:.1f}\\%"


def _vector(v: np.ndarray) -> str:
    return "(" + ", ".join(f"{x:.2f}" for x in v) + ")"


def write_toy_table(path: Path | str = TOY_TABLE) -> Path:
    """The toy example as a LaTeX ``tabular``, the reference first."""
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\hline",
        "vector & values & $\\rho$ & top-2 in common & angle & rel.\\ L2 \\\\",
        "\\hline",
    ]
    reference = {"label": "reference $r$", "vector": REFERENCE} | _reading(REFERENCE)
    for r in [reference, *toy_rows()]:
        cells = (
            r["label"],
            _vector(r["vector"]),
            _rho(r["spearman"]),
            f"{r['in_common']} of {TOY_K}",
            f"{r['angle']:.1f}$^\\circ$",
            _percent(r["relative_l2"]),
        )
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# --- resolution -------------------------------------------------------------


def jaccard_k(p: int) -> int:
    """A quarter of the features, rounded up, at least 2."""
    return max(2, math.ceil(0.25 * p))


def spearman_below_one(p: int) -> float:
    """The largest Spearman correlation below 1 between rankings of p features
    without ties: one swap of neighbours, 1 - 6 * 2 / (p (p^2 - 1))."""
    return 1 - 12 / (p * (p * p - 1))


if __name__ == "__main__":
    print(write_toy_table())
