"""Where the experiments read and write: runs, analysis tables and the dataset
cache. The defaults are relative to the repository root, so a clone works as it
is; environment variables override them.

    EIM_RUNS      the directory of the runs (default: <repo>/runs, git-ignored)
    EIM_ANALYSIS  the directory of the analysis tables (default: <runs>/analysis)
    EIM_CACHE     the cache of the downloaded datasets
                  (default: ~/.cache/explanations-in-motion)
"""

import os
from pathlib import Path


def repo_root() -> Path:
    """The directory with pyproject.toml, found upwards from this file. In an
    installed copy that is not a clone, the current directory stands in."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path.cwd()


def runs_dir() -> Path:
    return Path(os.environ.get("EIM_RUNS") or repo_root() / "runs")


def analysis_dir() -> Path:
    return Path(os.environ.get("EIM_ANALYSIS") or runs_dir() / "analysis")


def cache_dir() -> Path:
    return Path(
        os.environ.get("EIM_CACHE") or Path.home() / ".cache" / "explanations-in-motion"
    )
