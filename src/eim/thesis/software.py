"""The software versions of the runs, as the Method chapter's table.

Reads the ``meta.json`` of every run and writes ``tables/software.tex`` under
the output directory (only the ``tabular``; the chapter adds the caption). A
library recorded with two versions across runs is refused, since the text gives
one version per library.

Run with ``uv run python -m eim.thesis.software``.
"""

from __future__ import annotations

import json
from pathlib import Path

from eim.thesis import paths

TABLE = paths.TABLES / "software.tex"

# meta.json key -> (name in the text, what it is used for)
LIBRARIES = {
    "python": ("Python", "language"),
    "numpy": ("NumPy", "arrays and random draws"),
    "scikit-learn": (
        "scikit-learn",
        "equivalence test, permutation importance, reference models",
    ),
    "torch": ("PyTorch", "MLP training"),
    "xgboost": ("xgboost", "XGBoost and TreeSHAP"),
    "captum": ("Captum", "gradient methods"),
    "shap": ("SHAP", "KernelSHAP"),
    "lime": ("LIME", "LIME"),
}


def versions(root: Path) -> list[tuple[str, str]]:
    """One (name, version) per library recorded in any run, in a fixed order."""
    seen: dict[str, set[str]] = {}
    for meta in sorted(Path(root).glob("*/seed-*/meta.json")):
        if not meta.parent.name.removeprefix("seed-").isdigit():
            continue  # a partial run left beside the finished one
        m = json.loads(meta.read_text())
        for key in LIBRARIES:
            if key in m:
                seen.setdefault(key, set()).add(m[key])
    rows = []
    for key, (name, _) in LIBRARIES.items():
        if key not in seen:
            continue
        if len(seen[key]) > 1:
            raise ValueError(f"{key} has several versions: {sorted(seen[key])}")
        rows.append((name, seen[key].pop()))
    return rows


def write_table(root: Path, path: Path | str = TABLE) -> Path:
    """Write the versions as a LaTeX ``tabular``; the chapter adds the caption."""
    use = {name: u for name, u in LIBRARIES.values()}
    lines = [
        "\\begin{tabular}{lll}",
        "\\hline",
        "library & version & use \\\\",
        "\\hline",
    ]
    lines += [f"{n} & {v} & {use[n]} \\\\" for n, v in versions(root)]
    lines += ["\\hline", "\\end{tabular}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    print(write_table(paths.full_runs_dir()))
