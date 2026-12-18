"""Where the thesis generators read their data and write the figures and tables.

    EIM_DATA    the data directory (default: <repo>/data)
    EIM_OUTPUT  the output directory (default: <repo>/outputs, git-ignored)

Figures go to ``<output>/figures/<chapter folder>/*.pdf`` and tables to
``<output>/tables/*.tex``, the same sub-paths as the thesis sources.
"""

import os
from pathlib import Path

from eim.experiments.paths import repo_root


def data_dir() -> Path:
    """The data directory (``EIM_DATA``, else ``<repo>/data``)."""
    return Path(os.environ.get("EIM_DATA") or repo_root() / "data").expanduser()


def output_dir() -> Path:
    """The output directory (``EIM_OUTPUT``, else ``<repo>/outputs``)."""
    return Path(os.environ.get("EIM_OUTPUT") or repo_root() / "outputs").expanduser()


def full_runs_dir() -> Path:
    """The ten-seed runs: ``<data>/runs/full/<dataset>-<model>/seed-<n>``."""
    return data_dir() / "runs" / "full"


def pilot_runs_dir() -> Path:
    """The budget pilot (seed 0): ``<data>/runs/pilot``."""
    return data_dir() / "runs" / "pilot"


def analysis_dir() -> Path:
    """The analysis tables of the full runs: ``<data>/analysis/full``."""
    return data_dir() / "analysis" / "full"


def repeats_root(kind: str = "") -> Path:
    """Readings tables rebuilt from the 50-repeat permutation importance.

    ``kind`` is ``""`` (final points), ``"previous"`` or ``"two-thirds"``.
    """
    name = "permutation-repeats-50" + (f"-{kind}" if kind else "") + "-readings"
    return data_dir() / "analysis" / name


def preliminary_pilot_dir() -> Path:
    """The records of the pilot study: ``<data>/preliminary/pilot``."""
    return data_dir() / "preliminary" / "pilot"


def figures_dir() -> Path:
    return output_dir() / "figures"


def tables_dir() -> Path:
    return output_dir() / "tables"


# Fixed when the package is imported; set EIM_OUTPUT before that.
FIGURES = figures_dir()
TABLES = tables_dir()
