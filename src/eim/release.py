"""Build, check, pack and unpack the data released with the thesis.

    uv run python -m eim.release compact SRC DEST   # build data/ from the full runs
    uv run python -m eim.release verify DATA        # check DATA/MANIFEST.sha256
    uv run python -m eim.release compare SAVED REBUILT [--ignore F]
    uv run python -m eim.release pack SRC OUT [--force]     # the release archives
    uv run python -m eim.release unpack ARCHIVES [--force]  # extract into runs/

SRC has the layout

    runs/full/<dataset>-<model>/seed-<n>/   the full runs
    runs/pilot/                             the budget pilot
    analysis/full/                          readings.csv, runs.csv, ...
    analysis/permutation-repeats-50{,-previous,-two-thirds}[-readings]/
    preliminary/pilot/outputs/              the records of the pilot study

A compact run has the layout and keys of a full run, but every local array
(points, rows, attributes) in ``explanations.npz`` and ``sampling_replicate.npz``
is replaced by its global vector, the mean of |phi| over the rows, in the dtype
of the array. ``noise.npz``, the checkpoints, ``model.json`` and the logs are
left out, and ``y_explain`` is removed from ``meta.json``. Code that reads runs
through ``eim.experiments.metrics.global_vectors`` reads either kind unchanged.

Puma32H is not redistributable. Its archives keep the trained models, but every
local array is replaced by its global vector and ``y_explain`` is removed: the
local arrays of the MLP (saliency and input x gradient) would give back the
explained rows.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tarfile
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from eim.experiments.metrics import global_vectors
from eim.experiments.paths import runs_dir

TABULAR = (
    "iris",
    "vehicle",
    "breast_cancer",
    "spambase",
    "synthetic",
    "adult",
    "puma32h",
)
PAIRS = (
    *(f"{d}-{m}" for d in TABULAR for m in ("mlp", "xgb")),
    "sparse_parity-mlp",
)
PILOT_PAIRS = PAIRS[:-1]
SEEDS = tuple(range(10))
PUMA32H = ("puma32h-mlp", "puma32h-xgb")

MANIFEST = "MANIFEST.sha256"
SUMS = "SHA256SUMS"
RUN_FILES = (
    "history.json",
    "meta.json",
    "explanations.npz",
    "sampling_replicate.npz",
    "permutation_replicate.npz",
)
LOCAL_ARRAY_FILES = ("explanations.npz", "sampling_replicate.npz")
ANALYSIS_FULL = (
    "readings.csv",
    "runs.csv",
    "truth.csv",
    "guard.csv",
    "bootstrap.csv",
    "summary.csv",
)
REPEATS = (
    "permutation-repeats-50",
    "permutation-repeats-50-previous",
    "permutation-repeats-50-two-thirds",
)
REDUCED = tuple(f"{name}-readings" for name in REPEATS)
# the tables of a reduced-readings directory that the thesis generators read
REDUCED_TABLES = ("readings.csv", "runs.csv")
PILOT_FILES = ("budgets.json", "performance.json")
PILOT_PAIR_FILES = ("history.json", "meta.json")
LOGIT_SCALE = "logit-scale"
# data sets whose rows may be missing from a rebuilt table: no run of them is in data/
ALLOWED_MISSING = frozenset({"california"})
# the files of a Puma32H run that a release archive takes; nothing else is copied
PUMA_FILES = (
    "history.json",
    "meta.json",
    "explanations.npz",
    "sampling_replicate.npz",
    "permutation_replicate.npz",
    "noise.npz",
    "model.json",
)
GITHUB_RELEASES = "https://github.com/EduHDuarte/explanations-in-motion/releases"


class ReleaseError(ValueError):
    """A problem with the data or the archives that the user has to fix."""


_DIGEST = re.compile(r"[0-9a-f]{64}")


def safe_relative(name: str) -> bool:
    """True for a relative path with no ``..`` and no empty or absolute part."""
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts


def parse_checksums(text: str, source: Path, plain_names: bool = False) -> dict:
    """The ``digest  name`` lines of a checksum file as a dict. Blank lines are
    skipped; a malformed line, or a name that leaves the directory (or, with
    ``plain_names``, has a directory part), is an error that names the line."""
    out = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, name = line.partition("  ")
        where = f"{source}, line {number}"
        if not sep or not _DIGEST.fullmatch(digest) or not name:
            raise ReleaseError(f"{where}: not 'DIGEST  NAME': {line!r}")
        if not safe_relative(name) or (plain_names and "/" in name):
            raise ReleaseError(f"{where}: unsafe name {name!r}")
        out[name] = digest
    return out


# ---------------------------------------------------------------- transforms


def meta_without_targets(raw: bytes) -> bytes:
    """meta.json without ``y_explain``, written as the runs write it (indent 2,
    no final newline)."""
    meta = json.loads(raw)
    meta.pop("y_explain", None)
    return json.dumps(meta, indent=2).encode()


def _rewrite_npz(raw: bytes, ndim: int, reduce: Callable) -> bytes:
    """The npz in ``raw`` with every array of ``ndim`` dimensions replaced by
    ``reduce(array)``; the other arrays are kept. Written compressed."""
    z = np.load(io.BytesIO(raw))
    out = {k: reduce(z[k]) if z[k].ndim == ndim else z[k] for k in z.files}
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **out)
    return buffer.getvalue()


def compact_local(raw: bytes) -> bytes:
    """A local-arrays npz (explanations, sampling replicate): every
    (points, rows, attributes) array as its global vector, in its own dtype."""
    return _rewrite_npz(raw, 3, global_vectors)


def compact_noise(raw: bytes) -> bytes:
    """noise.npz holds (rows, attributes) arrays: their global vector."""
    return _rewrite_npz(raw, 2, lambda x: np.abs(x).mean(axis=0))


def strip_meta(name: str, raw: bytes) -> bytes:
    return meta_without_targets(raw) if name == "meta.json" else raw


def check_global_only(name: str, raw: bytes, n_features: int) -> None:
    """Raise unless every array of the npz in ``raw`` is a global vector, so no
    row of a data set is in it: 0-D arrays, ``points`` (1-D), arrays of shape
    ``(n_features,)`` and, when there are ``points``, ``(len(points), n_features)``.
    A whitelist: any other shape (a row axis, a longer or an unknown axis) fails."""
    z = np.load(io.BytesIO(raw))
    n_points = len(z["points"]) if "points" in z.files else None
    for key in z.files:
        shape = z[key].shape
        if (key == "points" and len(shape) == 1) or shape == ():
            continue
        if shape == (n_features,) or (
            len(shape) == 2 and shape == (n_points, n_features)
        ):
            continue
        raise ValueError(
            f"{name}: array {key!r} of shape {shape} is not a global vector "
            f"({n_features} features, {n_points} points): it may have a row axis"
        )


# ---------------------------------------------------------------- file walking


def files_under(root: Path) -> Iterable[Path]:
    """Every file below root, sorted. Symbolic links to directories are not
    followed (and so are not listed); ``root`` itself may be one."""
    found = []
    for here, dirs, names in os.walk(root, followlinks=False):
        dirs.sort()
        found += [Path(here) / n for n in sorted(names)]
    return sorted(found)


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def copy_file(src: Path, dest: Path, transform: Callable | None = None) -> None:
    data = src.read_bytes()
    write(dest, transform(src.name, data) if transform else data)


def copy_tree(src: Path, dest: Path, transform: Callable | None = None) -> None:
    """Copy a tree; ``transform(name, bytes)`` rewrites the content of a file."""
    if not src.is_dir():
        raise FileNotFoundError(src)
    for f in files_under(src):
        copy_file(f, dest / f.relative_to(src), transform)


# ---------------------------------------------------------------- compact


def compact_run(run: Path, dest: Path) -> None:
    for name in RUN_FILES:
        src = run / name
        if not src.is_file():
            raise FileNotFoundError(src)
        if name in LOCAL_ARRAY_FILES:
            write(dest / name, compact_local(src.read_bytes()))
        elif name == "meta.json":
            write(dest / name, meta_without_targets(src.read_bytes()))
        else:
            write(dest / name, src.read_bytes())


def analysis_root(src: Path) -> Path:
    """The analysis tables of a source tree: ``src/analysis`` (the layout of the
    archives) or, if that is absent, ``src/runs/analysis`` (where the experiment
    recipes write them, so that ``src`` can be the repository itself)."""
    return (
        src / "analysis" if (src / "analysis").is_dir() else src / "runs" / "analysis"
    )


def compact(
    src: Path,
    dest: Path,
    pairs: Iterable[str] = PAIRS,
    seeds: Iterable[int] = SEEDS,
    pilot_pairs: Iterable[str] = PILOT_PAIRS,
    preliminary: Path | None = None,
) -> None:
    """Build the compact data directory ``dest`` from the source tree ``src``.

    ``preliminary`` is the folder of the pilot study records (default
    ``src/preliminary/pilot``); this repository does not produce them, so after
    a new training run point it at the copy in ``data/preliminary/pilot``."""
    src, dest = Path(src), Path(dest)
    preliminary = Path(preliminary) if preliminary else src / "preliminary" / "pilot"
    if not (preliminary / "outputs").is_dir():
        raise FileNotFoundError(
            f"no pilot study records in {preliminary}; pass --preliminary "
            "(for example the copy in data/preliminary/pilot)"
        )
    analysis = analysis_root(src)
    if dest.exists():
        raise FileExistsError(dest)
    for pair in pairs:
        for seed in seeds:
            out = dest / "runs" / "full" / pair / f"seed-{seed}"
            compact_run(src / "runs" / "full" / pair / f"seed-{seed}", out)
            if pair in PUMA32H:
                check_puma_run(out)
    pilot = src / "runs" / "pilot"
    for name in PILOT_FILES:
        copy_file(pilot / name, dest / "runs" / "pilot" / name)
    for pair in pilot_pairs:
        for name in PILOT_PAIR_FILES:
            copy_file(
                pilot / pair / name, dest / "runs" / "pilot" / pair / name, strip_meta
            )
    for name in ANALYSIS_FULL:
        copy_file(analysis / "full" / name, dest / "analysis" / "full" / name)
    for name in REPEATS:
        copy_tree(analysis / name, dest / "analysis" / name)
    for name in REDUCED:
        root = analysis / name
        for kind in ("n5", "n50"):
            copy_tree(
                root / kind / "runs",
                dest / "analysis" / name / kind / "runs",
                strip_meta,
            )
            for table in REDUCED_TABLES:
                if (root / kind / "analysis" / table).is_file():
                    copy_file(
                        root / kind / "analysis" / table,
                        dest / "analysis" / name / kind / "analysis" / table,
                    )
    copy_preliminary(preliminary, dest / "preliminary" / "pilot")
    write_manifest(dest)


def copy_preliminary(src: Path, dest: Path) -> None:
    """The two files per run that ``figure_pilot_tolerance`` reads: the glob
    ``outputs/*/analysis/stability_metrics.csv`` and the metrics.csv beside it."""
    for stability in sorted((src / "outputs").glob("*/analysis/stability_metrics.csv")):
        run = stability.parent.parent
        out = dest / "outputs" / run.name
        copy_file(run / "metrics.csv", out / "metrics.csv")
        copy_file(stability, out / "analysis" / "stability_metrics.csv")


# ---------------------------------------------------------------- manifest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_lines(data: Path) -> list[str]:
    rel = sorted(
        f.relative_to(data).as_posix() for f in files_under(data) if f.name != MANIFEST
    )
    return [f"{sha256(data / r)}  {r}" for r in rel]


def write_manifest(data: Path) -> None:
    (data / MANIFEST).write_text("\n".join(manifest_lines(data)) + "\n")


def verify(data: Path) -> list[str]:
    """The problems found when ``data`` is checked against its manifest: files
    that are missing, that differ or that the manifest does not list."""
    data = Path(data)
    manifest = data / MANIFEST
    if not manifest.is_file():
        raise ReleaseError(f"{manifest} not found")
    listed = parse_checksums(manifest.read_text(), manifest)
    problems = []
    for name, digest in listed.items():
        f = data / name
        if not f.is_file():
            problems.append(f"{name}: missing")
        elif sha256(f) != digest:
            problems.append(f"{name}: differs from the manifest")
    for f in files_under(data):
        name = f.relative_to(data).as_posix()
        if name != MANIFEST and name not in listed:
            problems.append(f"{name}: not in the manifest")
    return problems


# ---------------------------------------------------------------- compare

SORT_KEYS = (
    "dataset",
    "model",
    "seed",
    "method",
    "measure",
    "reference",
    "milestone",
    "point",
)


def compare_tables(
    saved: Path, rebuilt: Path, allowed_missing: Iterable[str] = ALLOWED_MISSING
) -> tuple[str, list[str]]:
    """Compare a saved CSV with the one rebuilt from the compact data. Returns
    ("text", notes) when they are the same text once the saved rows of the data
    sets in ``allowed_missing`` that the rebuilt table does not have are dropped
    (a note says which), ("values", notes) when every value is
    equal and only the order of the rows or all-empty columns of the saved file
    differ, and ("differs", problems) otherwise, with each column that differs and
    by how much. A data set missing from the rebuilt table that is not in
    ``allowed_missing`` is a difference."""
    a, b = pd.read_csv(saved), pd.read_csv(rebuilt)
    notes = []
    if "dataset" in a and "dataset" in b:
        dropped = sorted(set(a["dataset"]) - set(b["dataset"]))
        unexpected = [d for d in dropped if d not in set(allowed_missing)]
        if unexpected:
            return "differs", [
                f"rows of {', '.join(unexpected)} are in the saved table and not in "
                "the rebuilt one"
            ]
        if dropped:
            a = a[~a["dataset"].isin(dropped)]
            notes.append(f"saved rows of {', '.join(dropped)} ignored (no runs)")
    want = Path(rebuilt).read_text().splitlines()
    have = Path(saved).read_text().splitlines()
    if "dataset" in b:  # dataset is the first column of the tables that have it
        present = set(b["dataset"])
        have = [have[0]] + [x for x in have[1:] if x.split(",", 1)[0] in present]
    if want == have:
        return "text", notes
    keys = [k for k in SORT_KEYS if k in a and k in b]
    a = a.sort_values(keys, kind="stable").reset_index(drop=True)
    b = b.sort_values(keys, kind="stable").reset_index(drop=True)
    problems = []
    if len(a) != len(b):
        return "differs", [*notes, f"{len(a)} saved rows against {len(b)} rebuilt"]
    for col in a.columns:
        if col not in b:
            if a[col].notna().any():
                problems.append(f"{col}: only in the saved table, not empty")
            else:
                notes.append(f"{col}: only in the saved table, all empty")
    for col in b.columns:
        if col not in a:
            problems.append(f"{col}: only in the rebuilt table")
            continue
        x, y = a[col], b[col]
        if x.dtype.kind in "fi" and y.dtype.kind in "fi":
            x, y = x.to_numpy(float), y.to_numpy(float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if not same.all():
                both = ~(np.isnan(x) | np.isnan(y))
                gap = np.abs(x[both] - y[both]).max() if both.any() else float("nan")
                problems.append(
                    f"{col}: {int((~same).sum())} values differ, largest gap {gap:.3g}"
                )
        elif not x.equals(y):
            problems.append(f"{col}: {int((x != y).sum())} values differ")
    if problems:
        return "differs", [*notes, *problems]
    return "values", [*notes, "same values; the order of the rows differs"]


@dataclass
class Finding:
    """The result of comparing one file: ``status`` is "text" or "values" (the
    same), "ignored", or "differs", "not rebuilt", "not saved" (not the same)."""

    name: str
    status: str
    notes: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.status not in ("text", "values", "ignored")

    def __str__(self) -> str:
        return f"{self.name}: {self.status}" + "".join(f"; {n}" for n in self.notes)


def compare_trees(
    saved: Path, rebuilt: Path, ignore: Iterable[str] = ()
) -> list[Finding]:
    """Compare the files of ``saved`` and ``rebuilt``: CSV files with
    ``compare_tables``, the others byte by byte. One finding per file on either
    side; a file in only one tree fails, except the saved files named in
    ``ignore`` (not rebuilt on purpose), which are reported as ignored."""
    saved, rebuilt, ignore = Path(saved), Path(rebuilt), set(ignore)
    on_saved = {f.relative_to(saved).as_posix() for f in files_under(saved)}
    on_rebuilt = {f.relative_to(rebuilt).as_posix() for f in files_under(rebuilt)}
    found = []
    for name in sorted(on_saved | on_rebuilt):
        if name not in on_rebuilt:
            if name in ignore or Path(name).name in ignore:
                found.append(Finding(name, "ignored", ["not rebuilt on purpose"]))
            else:
                found.append(Finding(name, "not rebuilt", ["in the saved tree only"]))
        elif name not in on_saved:
            found.append(Finding(name, "not saved", ["in the rebuilt tree only"]))
        elif name.endswith(".csv"):
            status, notes = compare_tables(saved / name, rebuilt / name)
            found.append(Finding(name, status, notes))
        elif (saved / name).read_bytes() == (rebuilt / name).read_bytes():
            found.append(Finding(name, "text"))
        else:
            found.append(Finding(name, "differs"))
    return found


# ---------------------------------------------------------------- pack


class Archive:
    """A reproducible .tar.gz: members in the order added, fixed owner and times.
    Use it through ``archive(path)``."""

    def __init__(self, tar: tarfile.TarFile):
        self.tar = tar

    def add_bytes(self, arcname: str, data: bytes) -> None:
        info = tarfile.TarInfo(arcname)
        info.size = len(data)
        info.mode = 0o644
        self.tar.addfile(info, io.BytesIO(data))

    def add_file(self, arcname: str, path: Path, transform: Callable | None = None):
        if transform is None:
            info = tarfile.TarInfo(arcname)
            info.size = path.stat().st_size
            info.mode = 0o644
            with path.open("rb") as f:
                self.tar.addfile(info, f)
        else:
            self.add_bytes(arcname, transform(path.name, path.read_bytes()))

    def add_tree(self, arcroot: str, root: Path, transform: Callable | None = None):
        if not root.is_dir():
            raise FileNotFoundError(root)
        for f in files_under(root):
            self.add_file(f"{arcroot}/{f.relative_to(root).as_posix()}", f, transform)


@contextmanager
def archive(path: Path):
    """Write ``path`` through a temporary name and rename it when the archive is
    complete, so a failure leaves no truncated archive under the final name."""
    part = path.with_name(path.name + ".part")
    try:
        with (
            open(part, "wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, compresslevel=6) as zipped,
            tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            yield Archive(tar)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(path)


def puma_transform(name: str, raw: bytes) -> bytes:
    """The files of a Puma32H run: global vectors only, no targets."""
    if name in LOCAL_ARRAY_FILES:
        return compact_local(raw)
    if name == "noise.npz":
        return compact_noise(raw)
    return strip_meta(name, raw)


def is_puma_file(rel: str) -> bool:
    """The files of a Puma32H run that an archive takes (see ``PUMA_FILES``)."""
    parts = rel.split("/")
    if len(parts) == 1:
        return rel in PUMA_FILES
    return len(parts) == 2 and parts[0] == "checkpoints" and rel.endswith(".pt")


def add_puma_run(a: Archive, arcroot: str, run: Path) -> None:
    """The listed files of a Puma32H run, the arrays as global vectors; every
    array written is checked to hold no row axis before it goes in."""
    n_features = len(json.loads((run / "meta.json").read_bytes())["names"])
    for f in files_under(run):
        rel = f.relative_to(run).as_posix()
        if not is_puma_file(rel):
            continue
        if rel.endswith((".npz", "meta.json")):
            data = puma_transform(f.name, f.read_bytes())
            if rel.endswith(".npz"):
                check_global_only(rel, data, n_features)
            a.add_bytes(f"{arcroot}/{rel}", data)
        else:
            a.add_file(f"{arcroot}/{rel}", f)


def check_puma_run(run: Path) -> None:
    """Raise unless every npz of a Puma32H run holds global vectors only."""
    n_features = len(json.loads((run / "meta.json").read_bytes())["names"])
    for f in files_under(run):
        if f.suffix == ".npz":
            check_global_only(str(f), f.read_bytes(), n_features)


def pack_pair(src: Path, out: Path, pair: str) -> str:
    """Write the archive of one pair; returns its file name."""
    name = f"{pair}.tar.gz"
    root = src / "runs" / "full" / pair
    with archive(out / name) as a:
        if pair in PUMA32H:
            if not root.is_dir():
                raise FileNotFoundError(root)
            for run in sorted(p for p in root.iterdir() if p.is_dir()):
                add_puma_run(a, f"full/{pair}/{run.name}", run)
        else:
            a.add_tree(f"full/{pair}", root)
    return name


def pack(
    src: Path,
    out: Path,
    pairs: Iterable[str] = PAIRS,
    logit_scale: Path | None = None,
    force: bool = False,
) -> list[str]:
    """Write the release archives of the source tree ``src`` into ``out``, with
    SHA256SUMS and README.txt for the archives written in this call. Existing
    files of those names are an error unless ``force``. Returns the archives."""
    src, out = Path(src), Path(out)
    pairs = list(pairs)
    targets = [f"{p}.tar.gz" for p in pairs] + ["pilot.tar.gz", "analysis.tar.gz"]
    if not force:
        exists = [n for n in (*targets, SUMS, "README.txt") if (out / n).exists()]
        if exists:
            raise FileExistsError(
                f"{out} already has {', '.join(exists)}; use --force to overwrite"
            )
    out.mkdir(parents=True, exist_ok=True)
    written = [pack_pair(src, out, pair) for pair in pairs]
    with archive(out / "pilot.tar.gz") as a:
        a.add_tree("pilot", src / "runs" / "pilot", strip_meta)
    written.append("pilot.tar.gz")
    with archive(out / "analysis.tar.gz") as a:
        for name in ANALYSIS_FULL:
            a.add_file(f"analysis/full/{name}", analysis_root(src) / "full" / name)
        for name in REPEATS:
            a.add_tree(f"analysis/{name}", analysis_root(src) / name)
        for name in REDUCED:
            a.add_tree(f"analysis/{name}", analysis_root(src) / name, strip_meta)
        logit = logit_scale or analysis_root(src) / LOGIT_SCALE
        a.add_tree(f"analysis/{LOGIT_SCALE}", Path(logit))
    written.append("analysis.tar.gz")
    names = sorted(written)
    (out / SUMS).write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names))
    (out / "README.txt").write_text(readme(names))
    return names


def readme(archives: list[str]) -> str:
    listing = "\n".join(f"  {a}" for a in archives)
    return f"""Explanations in motion: archives of the saved runs

Code: https://github.com/EduHDuarte/explanations-in-motion
Releases: {GITHUB_RELEASES}
License of the data: CC BY 4.0.

One archive per pair of data set and model, with everything the study saved per
seed (history, meta, explanations, noise floors, replicates, checkpoints/ and
model.json), plus the pilot and the analysis tables:

{listing}

  <dataset>-<model>.tar.gz   full/<dataset>-<model>/seed-<n>/...
  pilot.tar.gz               pilot/...      (the budget pilot, seed 0)
  analysis.tar.gz            analysis/full, analysis/permutation-repeats-50*
                             and analysis/logit-scale (tables and 50-repeat vectors)

Left out: the California pair (the thesis does not use it; analysis/full still
has its rows) and the logs of the runs.

Every path starts below the runs directory of the repository, so the archives
unpack into runs/ and the commands of eim.experiments read them without options:

  uv run python -m eim.release unpack DIRECTORY_WITH_THESE_FILES

which checks SHA256SUMS first. By hand: sha256sum -c SHA256SUMS, then
tar -xzf each archive inside runs/.

Puma32H (puma32h-mlp.tar.gz, puma32h-xgb.tar.gz) holds global vectors only: the
data set is not redistributed. Every local array in explanations.npz,
sampling_replicate.npz and noise.npz is replaced by its global vector (the mean
of |phi| over the explained rows; for noise.npz, over its rows) and y_explain is
removed from meta.json, because the local arrays of the MLP would give back the
explained rows and the targets are data. The trained models (checkpoints/*.pt,
model.json) are kept; no other file of a Puma32H run is. Every other pair keeps
its local arrays, and the meta.json of those runs keeps y_explain.
"""


# ---------------------------------------------------------------- unpack


def read_sums(archives: Path) -> dict[str, str]:
    sums = archives / SUMS
    if not sums.is_file():
        raise ReleaseError(f"{sums} not found")
    return parse_checksums(sums.read_text(), sums, plain_names=True)


def check_members(name: str, tar: tarfile.TarFile) -> list[str]:
    """The files of an archive, after checking that every member is a regular
    file or a directory with a relative path that stays below the destination."""
    files = []
    for m in tar.getmembers():
        if not (m.isfile() or m.isdir()):
            raise ReleaseError(
                f"{name}: unsafe member {m.name!r}: it is a link or a device"
            )
        if not safe_relative(m.name):
            raise ReleaseError(f"{name}: unsafe member name {m.name!r}")
        if m.isfile():
            files.append(m.name)
    return files


def unpack(archives: Path, dest: Path | None = None, force: bool = False) -> list[str]:
    """Verify SHA256SUMS, then extract every archive into the runs directory
    ``dest`` (default: the one of eim.experiments.paths). The archives of the
    sums that are not in the directory are skipped with a warning, so a pair can
    be unpacked alone, but at least one must be there; an archive that is not in
    the sums, or does not match them, an unsafe member, or (without ``force``) a
    file that already exists in ``dest`` stops everything before anything is
    extracted. Returns the archives extracted."""
    archives = Path(archives)
    dest = Path(dest) if dest else runs_dir()
    sums = read_sums(archives)
    found = sorted(p.name for p in archives.glob("*.tar.gz"))
    for name in found:
        if name not in sums:
            raise ReleaseError(f"{name} is not listed in {SUMS}")
    for name in sorted(set(sums) - set(found)):
        print(
            f"warning: {name} is listed in {SUMS} but is not in {archives}",
            file=sys.stderr,
        )
    if not found:
        listed = ", ".join(sorted(sums)) or "none"
        raise ReleaseError(
            f"no archive of {SUMS} found in {archives} (listed: {listed})"
        )
    for name in found:
        if sha256(archives / name) != sums[name]:
            raise ReleaseError(f"{name} does not match {SUMS}")
    members = {}
    for name in found:
        with tarfile.open(archives / name) as tar:
            members[name] = check_members(name, tar)
    if not force:
        clash = sorted(
            m for files in members.values() for m in files if (dest / m).exists()
        )
        if clash:
            more = f" and {len(clash) - 3} more" if len(clash) > 3 else ""
            raise FileExistsError(
                f"{dest} already has {', '.join(clash[:3])}{more}; "
                "use --force to overwrite"
            )
    dest.mkdir(parents=True, exist_ok=True)
    for name in found:
        with tarfile.open(archives / name) as tar:
            tar.extractall(dest, filter="data")
    return found


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compact", help="build the versioned data/ directory")
    c.add_argument("src", type=Path)
    c.add_argument("dest", type=Path)
    c.add_argument(
        "--preliminary",
        type=Path,
        help="the pilot study records (default: SRC/preliminary/pilot)",
    )
    v = sub.add_parser("verify", help="check a data/ directory against its manifest")
    v.add_argument("data", type=Path)
    m = sub.add_parser("compare", help="compare rebuilt tables with the saved ones")
    m.add_argument("saved", type=Path)
    m.add_argument("rebuilt", type=Path)
    m.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="NAME",
        help="a saved file that is not rebuilt on purpose (repeatable)",
    )
    k = sub.add_parser("pack", help="write the release archives")
    k.add_argument("src", type=Path)
    k.add_argument("out", type=Path)
    k.add_argument("--logit-scale", type=Path, default=None)
    k.add_argument("--force", action="store_true", help="overwrite existing files")
    u = sub.add_parser("unpack", help="verify and extract the release archives")
    u.add_argument("archives", type=Path)
    u.add_argument(
        "--dest", type=Path, default=None, help="default: the runs directory"
    )
    u.add_argument("--force", action="store_true", help="overwrite existing files")
    args = p.parse_args(argv)
    try:
        run_command(args)
    except (ValueError, OSError) as error:  # ReleaseError, FileExistsError, ...
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


def run_command(args: argparse.Namespace) -> None:
    if args.command == "compact":
        compact(args.src, args.dest, preliminary=args.preliminary)
        print(f"wrote {args.dest}")
    elif args.command == "verify":
        problems = verify(args.data)
        print("\n".join(problems) or f"{args.data}: all files match the manifest")
        raise SystemExit(1 if problems else 0)
    elif args.command == "compare":
        found = compare_trees(args.saved, args.rebuilt, args.ignore)
        failed = [f for f in found if f.failed]
        for f in found:
            if f.failed or f.notes:
                print(f)
        print(
            f"{len(found)} files compared, {len(failed)} not the same "
            f"({args.rebuilt} against {args.saved})"
        )
        raise SystemExit(1 if failed else 0)
    elif args.command == "pack":
        names = pack(args.src, args.out, logit_scale=args.logit_scale, force=args.force)
        print(f"wrote {len(names)} archives to {args.out}")
    else:
        for name in unpack(args.archives, args.dest, args.force):
            print(f"extracted {name}")


if __name__ == "__main__":
    main()
