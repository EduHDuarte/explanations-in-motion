"""Compare the generated artifacts with the committed ones in ``tests/expected``.

    uv run python -m eim.thesis.verify

One line per artifact, in two kinds:

``identical``
    The bytes are the same. All 47 artifacts are, with the data of the original
    runs: there is no tolerance and no raster comparison, so any change in a
    table or a figure, however small, is reported.
``DIFFERENT``
    Anything else, including a missing output or a missing expected file.

Files that are in the output folder or in ``tests/expected`` but not in the
manifest (``eim.thesis.artifacts``) are reported as ``EXTRA``. Any ``DIFFERENT``
or ``EXTRA`` line, or a number of artifacts other than 47, makes the exit status 1.

Six figures (pilot-tolerance, iris-vector, iris-dates, budget-curves,
milestones, pipeline) have pages 424.8 pt wide, because matplotlib's macOS
backend cuts the figure size to whole pixels; ``style.whole_pixels`` does the
same explicitly, so they are byte-identical under ``agg`` too.
"""

from __future__ import annotations

import sys
from pathlib import Path

from eim.experiments.paths import repo_root
from eim.thesis import artifacts, paths

EXPECTED_COUNT = 47


def expected_dir() -> Path:
    return repo_root() / "tests" / "expected"


def _extra(folder: Path, side: str) -> list[tuple]:
    """Files under ``folder`` that the manifest does not list."""
    if not folder.is_dir():
        return []
    listed = set(artifacts.ALL)
    found = (p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    return [
        (name, "EXTRA", f"in {side}, not in the manifest")
        for name in sorted(found)
        if name not in listed
    ]


def verify(output: Path | None = None, expected: Path | None = None) -> list[tuple]:
    """Return ``(artifact, status, detail)`` for every artifact, then extra files."""
    output = paths.output_dir() if output is None else Path(output)
    expected = expected_dir() if expected is None else Path(expected)
    results = []
    for name in artifacts.ALL:
        got, want = output / name, expected / name
        if not got.is_file():
            results.append((name, "DIFFERENT", "not generated"))
        elif not want.is_file():
            results.append((name, "DIFFERENT", "no expected file"))
        elif got.read_bytes() == want.read_bytes():
            results.append((name, "identical", ""))
        else:
            results.append((name, "DIFFERENT", "bytes differ"))
    return (
        results
        + _extra(output, "the output folder")
        + _extra(expected, "tests/expected")
    )


def main() -> int:
    results = verify()
    for name, status, detail in results:
        print(f"{status:<9} {name}" + (f"  ({detail})" if detail else ""))
    identical = sum(status == "identical" for _, status, _ in results)
    different = sum(status == "DIFFERENT" for _, status, _ in results)
    extra = sum(status == "EXTRA" for _, status, _ in results)
    print(
        f"{identical} identical, {different} different, {extra} extra of "
        f"{len(artifacts.ALL)} artifacts"
    )
    ok = identical == EXPECTED_COUNT == len(artifacts.ALL) and not different + extra
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
