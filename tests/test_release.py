import hashlib
import io
import json
import shutil
import tarfile

import numpy as np
import pytest

from eim import release
from eim.experiments.metrics import global_vectors

PAIRS = ("alpha-mlp", "puma32h-mlp", "puma32h-xgb")
SEEDS = (0, 1)
PILOT_PAIRS = ("alpha-mlp",)
PUMA32H = ("puma32h-mlp", "puma32h-xgb")
REDUCED = (
    "permutation-repeats-50-readings",
    "permutation-repeats-50-previous-readings",
    "permutation-repeats-50-two-thirds-readings",
)
REPEATS = (
    "permutation-repeats-50",
    "permutation-repeats-50-previous",
    "permutation-repeats-50-two-thirds",
)


def write_run(run, seed):
    run.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    meta = {
        "model": "mlp",
        "seed": seed,
        "y_explain": [1.0, 2.0, 3.0],
        "names": ["a", "b", "c"],
        "n_points": 4,
        "python": "3.12",
    }
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    (run / "history.json").write_text(json.dumps({"points": [0, 1], "holdout": [1, 2]}))
    np.savez(
        run / "explanations.npz",
        points=np.arange(4),
        saliency=rng.normal(size=(4, 5, 3)).astype(np.float32),
        lime=rng.normal(size=(4, 5, 3)),
        permutation=rng.normal(size=(4, 3)),
    )
    np.savez(
        run / "sampling_replicate.npz",
        points=np.arange(4),
        seed=np.array(20000),
        lime=rng.normal(size=(4, 5, 3)),
    )
    np.savez(
        run / "permutation_replicate.npz",
        points=np.arange(4),
        seed=np.array(20000),
        permutation=rng.normal(size=(4, 3)),
    )
    np.savez(
        run / "noise.npz",
        lime=rng.normal(size=(5, 3)),
        permutation=rng.normal(size=3),
    )
    (run / "model.json").write_text("{}")
    (run / "checkpoints").mkdir()
    (run / "checkpoints" / "mlp-0.pt").write_bytes(b"weights")


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src"
    for pair in PAIRS:
        for seed in SEEDS:
            run = src / "runs" / "full" / pair / f"seed-{seed}"
            write_run(run, seed)
            if pair.startswith("puma32h"):  # files a Puma32H archive must not take
                (run / "rows.csv").write_text("x1,x2,y\n1,2,3\n")
                (run / "notes.txt").write_text("the rows")
    (src / "runs" / "full" / "logs").mkdir()
    (src / "runs" / "full" / "run.log").write_text("log")
    pilot = src / "runs" / "pilot"
    for pair in PILOT_PAIRS:
        (pilot / pair).mkdir(parents=True)
        (pilot / pair / "history.json").write_text("{}")
        (pilot / pair / "meta.json").write_text(json.dumps({"y_explain": [1], "a": 1}))
        (pilot / pair / "other.txt").write_text("x")
    for name in ("budgets.json", "performance.json", "pilot-curves.pdf"):
        (pilot / name).write_text("{}")
    full = src / "analysis" / "full"
    full.mkdir(parents=True)
    for name in ("readings", "runs", "truth", "guard", "bootstrap", "summary"):
        (full / f"{name}.csv").write_text("a,b\n1,2\n")
    (full / "figures-firing").mkdir()
    (full / "figures-firing" / "f.png").write_bytes(b"png")
    for name in REPEATS:
        (src / "analysis" / name / "alpha-mlp").mkdir(parents=True)
        (src / "analysis" / name / "alpha-mlp" / "seed-0.npz").write_bytes(b"npz")
    for name in REDUCED:
        for kind in ("n5", "n50"):
            root = src / "analysis" / name / kind
            if "two-thirds" not in name:
                (root / "analysis").mkdir(parents=True)
                for table in ("readings", "runs", "truth", "summary"):
                    (root / "analysis" / f"{table}.csv").write_text("a\n1\n")
            write_run(root / "runs" / "alpha-mlp" / "seed-0", 0)
    pre = src / "preliminary" / "pilot" / "outputs"
    for run in ("iris_mlp_full", "no_analysis"):
        (pre / run / "analysis").mkdir(parents=True)
        (pre / run / "metrics.csv").write_text("epoch,val_loss\n0,1\n")
        (pre / run / "run_report.pdf").write_bytes(b"pdf")
    (pre / "iris_mlp_full" / "analysis" / "stability_metrics.csv").write_text("m\n1\n")
    (pre / "iris_mlp_full" / "analysis" / "stability_ice.png").write_bytes(b"png")
    (pre / "summary.csv").write_text("x\n")
    return src


def build(source, tmp_path):
    dest = tmp_path / "data"
    release.compact(source, dest, pairs=PAIRS, seeds=SEEDS, pilot_pairs=PILOT_PAIRS)
    return dest


def test_compact_run_has_the_global_vectors_in_the_native_dtype(source, tmp_path):
    dest = build(source, tmp_path)
    for pair in PAIRS:
        for seed in SEEDS:
            name = f"{pair}/seed-{seed}"
            for npz in ("explanations.npz", "sampling_replicate.npz"):
                full = np.load(source / "runs" / "full" / name / npz)
                compact = np.load(dest / "runs" / "full" / name / npz)
                assert set(compact.files) == set(full.files)
                for key in full.files:
                    want = (
                        global_vectors(full[key]) if full[key].ndim == 3 else full[key]
                    )
                    assert compact[key].dtype == want.dtype
                    assert np.array_equal(compact[key], want)
            assert (
                np.load(dest / "runs" / "full" / name / "explanations.npz")[
                    "saliency"
                ].dtype
                == np.float32
            )


def test_a_compact_run_is_read_by_global_vectors_unchanged(source, tmp_path):
    dest = build(source, tmp_path)
    name = "alpha-mlp/seed-0"
    full = np.load(source / "runs" / "full" / name / "explanations.npz")
    compact = np.load(dest / "runs" / "full" / name / "explanations.npz")
    for key in ("saliency", "lime", "permutation"):
        assert np.array_equal(global_vectors(compact[key]), global_vectors(full[key]))


def test_compact_keeps_only_the_listed_files_and_strips_y_explain(source, tmp_path):
    dest = build(source, tmp_path)
    run = dest / "runs" / "full" / "alpha-mlp" / "seed-1"
    assert sorted(p.name for p in run.iterdir()) == [
        "explanations.npz",
        "history.json",
        "meta.json",
        "permutation_replicate.npz",
        "sampling_replicate.npz",
    ]
    meta = json.loads((run / "meta.json").read_text())
    assert "y_explain" not in meta
    assert meta["python"] == "3.12"
    source_run = source / "runs" / "full" / "alpha-mlp" / "seed-1"
    assert (run / "history.json").read_bytes() == (
        source_run / "history.json"
    ).read_bytes()
    assert (run / "permutation_replicate.npz").read_bytes() == (
        source_run / "permutation_replicate.npz"
    ).read_bytes()
    assert sorted(p.name for p in (dest / "runs" / "full").iterdir()) == sorted(PAIRS)


def test_compact_copies_the_pilot_analysis_and_preliminary_files(source, tmp_path):
    dest = build(source, tmp_path)
    pilot = dest / "runs" / "pilot"
    assert sorted(p.name for p in pilot.iterdir()) == [
        "alpha-mlp",
        "budgets.json",
        "performance.json",
    ]
    assert sorted(p.name for p in (pilot / "alpha-mlp").iterdir()) == [
        "history.json",
        "meta.json",
    ]
    assert "y_explain" not in json.loads(
        (pilot / "alpha-mlp" / "meta.json").read_text()
    )
    assert sorted(p.name for p in (dest / "analysis" / "full").iterdir()) == sorted(
        f"{n}.csv"
        for n in ("bootstrap", "guard", "readings", "runs", "summary", "truth")
    )
    for name in REPEATS:
        assert (dest / "analysis" / name / "alpha-mlp" / "seed-0.npz").is_file()
    for name in REDUCED:
        n50 = dest / "analysis" / name / "n50"
        meta = json.loads(
            (n50 / "runs" / "alpha-mlp" / "seed-0" / "meta.json").read_text()
        )
        assert "y_explain" not in meta
        tables = n50 / "analysis"
        if "two-thirds" in name:
            assert not tables.exists()
        else:
            assert sorted(p.name for p in tables.iterdir()) == [
                "readings.csv",
                "runs.csv",
            ]
    out = dest / "preliminary" / "pilot" / "outputs"
    found = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert found == [
        "iris_mlp_full/analysis/stability_metrics.csv",
        "iris_mlp_full/metrics.csv",
    ]


def test_manifest_lists_every_file_and_verify_catches_changes(source, tmp_path):
    dest = build(source, tmp_path)
    lines = (dest / "MANIFEST.sha256").read_text().splitlines()
    paths = [line.split("  ", 1)[1] for line in lines]
    assert paths == sorted(paths)
    assert "MANIFEST.sha256" not in paths
    on_disk = sorted(
        str(p.relative_to(dest))
        for p in dest.rglob("*")
        if p.is_file() and p.name != "MANIFEST.sha256"
    )
    assert paths == on_disk
    first = dest / paths[0]
    assert lines[0].split("  ")[0] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert release.verify(dest) == []
    first.write_bytes(first.read_bytes() + b"x")
    (dest / "extra.txt").write_text("extra")
    problems = release.verify(dest)
    assert any(paths[0] in p and "differs" in p for p in problems)
    assert any("extra.txt" in p and "not in the manifest" in p for p in problems)
    first.unlink()
    assert any(paths[0] in p and "missing" in p for p in release.verify(dest))


def test_compact_refuses_an_existing_destination(source, tmp_path):
    dest = build(source, tmp_path)
    with pytest.raises(FileExistsError):
        release.compact(source, dest, pairs=PAIRS, seeds=SEEDS, pilot_pairs=PILOT_PAIRS)


def members(path):
    with tarfile.open(path) as tar:
        return sorted(m.name for m in tar.getmembers() if m.isfile())


@pytest.fixture
def archives(source, tmp_path):
    out = tmp_path / "release"
    logit = tmp_path / "logit-scale"
    logit.mkdir()
    (logit / "summary.csv").write_text("a\n1\n")
    release.pack(source, out, pairs=PAIRS, logit_scale=logit)
    return out


def test_pack_writes_one_archive_per_pair_with_everything(archives):
    assert sorted(p.name for p in archives.iterdir()) == [
        "README.txt",
        "SHA256SUMS",
        "alpha-mlp.tar.gz",
        "analysis.tar.gz",
        "pilot.tar.gz",
        "puma32h-mlp.tar.gz",
        "puma32h-xgb.tar.gz",
    ]
    names = members(archives / "alpha-mlp.tar.gz")
    run = "full/alpha-mlp/seed-0"
    for f in (
        "explanations.npz",
        "noise.npz",
        "model.json",
        "checkpoints/mlp-0.pt",
        "history.json",
        "meta.json",
        "permutation_replicate.npz",
        "sampling_replicate.npz",
    ):
        assert f"{run}/{f}" in names
    assert not any("logs" in n or n.endswith(".log") for n in names)
    with tarfile.open(archives / "alpha-mlp.tar.gz") as tar:
        z = np.load(tar.extractfile(f"{run}/explanations.npz"))
        assert z["lime"].shape == (4, 5, 3)
        meta = json.loads(tar.extractfile(f"{run}/meta.json").read())
        assert "y_explain" in meta
    assert any(
        n.startswith("analysis/logit-scale/")
        for n in members(archives / "analysis.tar.gz")
    )
    assert "pilot/budgets.json" in members(archives / "pilot.tar.gz")
    assert "pilot/pilot-curves.pdf" in members(archives / "pilot.tar.gz")
    assert not any("figures-firing" in n for n in members(archives / "analysis.tar.gz"))


@pytest.mark.parametrize("pair", PUMA32H)
def test_pack_puma32h_keeps_only_global_vectors_and_no_targets(archives, source, pair):
    for seed in SEEDS:
        run = f"full/{pair}/seed-{seed}"
        src = source / "runs" / "full" / pair / f"seed-{seed}"
        with tarfile.open(archives / f"{pair}.tar.gz") as tar:
            for name in ("explanations.npz", "sampling_replicate.npz", "noise.npz"):
                got = np.load(tar.extractfile(f"{run}/{name}"))
                want = np.load(src / name)
                assert set(got.files) == set(want.files)
                for key in got.files:  # the keys of the archive, not of the source
                    x = want[key]
                    if name == "noise.npz" and x.ndim == 2:
                        x = np.abs(x).mean(axis=0)
                    elif x.ndim == 3:
                        x = global_vectors(x)
                    assert got[key].shape == x.shape
                    assert got[key].dtype == x.dtype
                    assert np.array_equal(got[key], x)
                    assert got[key].ndim < 3
                    if key != "points":
                        assert got[key].shape[-1:] in ((), (3,))
            meta = json.loads(tar.extractfile(f"{run}/meta.json").read())
            assert "y_explain" not in meta
            assert f"{run}/model.json" in tar.getnames()
            assert f"{run}/checkpoints/mlp-0.pt" in tar.getnames()


def test_pack_puma32h_takes_only_the_listed_files(archives):
    got = members(archives / "puma32h-mlp.tar.gz")
    assert sorted(set(n.rsplit("/", 1)[-1] for n in got)) == [
        "explanations.npz",
        "history.json",
        "meta.json",
        "mlp-0.pt",
        "model.json",
        "noise.npz",
        "permutation_replicate.npz",
        "sampling_replicate.npz",
    ]
    assert len(got) == 8 * len(SEEDS)


def puma_npz(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def test_the_puma32h_guard_accepts_global_vectors_only():
    ok = puma_npz(points=np.arange(4), lime=np.zeros((4, 3)), seed=np.array(1))
    release.check_global_only("explanations.npz", ok, n_features=3)
    release.check_global_only("noise.npz", puma_npz(lime=np.zeros(3)), n_features=3)


@pytest.mark.parametrize(
    "arrays",
    [
        {"points": np.arange(4), "lime": np.zeros((4, 5, 3))},  # a row axis
        {"points": np.arange(4), "lime": np.zeros((4, 5))},  # not the features
        {"points": np.arange(4), "lime": np.zeros((5, 3))},  # not the points
        {"lime": np.zeros((5, 3))},  # 2-D with no points to tell
        {"points": np.arange(4), "lime": np.zeros(5)},  # 1-D of the rows
    ],
)
def test_the_puma32h_guard_raises_on_anything_with_a_row_axis(arrays):
    with pytest.raises(ValueError, match="lime"):
        release.check_global_only("explanations.npz", puma_npz(**arrays), n_features=3)


def test_pack_refuses_to_write_a_puma32h_archive_whose_transform_leaks(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr(release, "puma_transform", lambda name, raw: raw)
    with pytest.raises(ValueError, match="row"):
        release.pack(
            source, tmp_path / "out", pairs=("puma32h-mlp",), logit_scale=source
        )
    assert not (tmp_path / "out" / "puma32h-mlp.tar.gz").exists()


def test_pack_strips_the_targets_from_the_reduced_runs_of_the_analysis(archives):
    with tarfile.open(archives / "analysis.tar.gz") as tar:
        names = [
            n for n in tar.getnames() if n.endswith("meta.json") and "readings" in n
        ]
        assert names
        for n in names:
            assert "y_explain" not in json.loads(tar.extractfile(n).read())


def test_sha256sums_match_the_archives(archives):
    for line in (archives / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert hashlib.sha256((archives / name).read_bytes()).hexdigest() == digest
    assert "alpha-mlp.tar.gz" in (archives / "SHA256SUMS").read_text()
    assert "tar.gz" in (archives / "README.txt").read_text()


def test_pack_is_reproducible(source, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    logit = tmp_path / "logit"
    logit.mkdir()
    (logit / "summary.csv").write_text("a\n")
    for out in (a, b):
        release.pack(source, out, pairs=PAIRS, logit_scale=logit)
    assert (a / "SHA256SUMS").read_bytes() == (b / "SHA256SUMS").read_bytes()


def test_unpack_extracts_into_runs_and_checks_the_sums(archives, tmp_path):
    runs = tmp_path / "runs"
    release.unpack(archives, runs)
    assert (runs / "full" / "alpha-mlp" / "seed-0" / "explanations.npz").is_file()
    assert (runs / "full" / "puma32h-xgb" / "seed-1" / "meta.json").is_file()
    assert (runs / "pilot" / "budgets.json").is_file()
    assert (runs / "analysis" / "full" / "readings.csv").is_file()
    assert (runs / "analysis" / "logit-scale" / "summary.csv").is_file()


def test_unpack_refuses_a_corrupted_archive(archives, tmp_path):
    victim = archives / "pilot.tar.gz"
    victim.write_bytes(victim.read_bytes() + b"\0")
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match=r"pilot\.tar\.gz"):
        release.unpack(archives, runs)
    assert not runs.exists()


def test_unpack_refuses_an_archive_missing_from_the_sums(archives, tmp_path):
    (archives / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        release.unpack(archives, tmp_path / "runs")


def test_compare_tables_tells_text_values_and_differences(tmp_path):
    saved = tmp_path / "saved.csv"
    saved.write_text("dataset,seed,x,e\nb,0,1.5,\na,0,2.5,\ncalifornia,0,9,\n")
    same = tmp_path / "same.csv"
    same.write_text("dataset,seed,x,e\nb,0,1.5,\na,0,2.5,\n")
    assert release.compare_tables(saved, same)[0] == "text"
    order = tmp_path / "order.csv"
    order.write_text("dataset,seed,x\na,0,2.5\nb,0,1.5\n")
    status, notes = release.compare_tables(saved, order)
    assert status == "values"
    assert any("e: only in the saved table, all empty" in n for n in notes)
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("dataset,seed,x\na,0,2.5\nb,0,1.75\n")
    status, notes = release.compare_tables(saved, wrong)
    assert status == "differs"
    assert any("x: 1 values differ, largest gap 0.25" in n for n in notes)


def test_unpack_skips_the_archives_that_are_not_in_the_directory(archives, tmp_path):
    (archives / "alpha-mlp.tar.gz").unlink()
    runs = tmp_path / "runs"
    assert "alpha-mlp.tar.gz" not in release.unpack(archives, runs)
    assert not (runs / "full" / "alpha-mlp").exists()
    assert (runs / "full" / "puma32h-xgb").is_dir()


# ---------------------------------------------------------------- unpack, safety


def make_release(directory, archives):
    """A directory with one .tar.gz per name in ``archives`` (a list of
    (member name, bytes) pairs, or of TarInfo, bytes) and a matching SHA256SUMS."""
    directory.mkdir(parents=True, exist_ok=True)
    sums = ""
    for name, members_ in archives.items():
        path = directory / name
        with tarfile.open(path, "w:gz") as tar:
            for member, data in members_:
                info = member if isinstance(member, tarfile.TarInfo) else None
                info = info or tarfile.TarInfo(member)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        sums += f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"
    (directory / "SHA256SUMS").write_text(sums)
    return directory


@pytest.mark.parametrize("bad", ["../evil.txt", "/tmp/evil-eim.txt", "full/../../e"])
def test_unpack_rejects_members_that_leave_the_destination(tmp_path, bad):
    rel = make_release(
        tmp_path / "rel", {"a.tar.gz": [("full/ok.txt", b"ok"), (bad, b"x")]}
    )
    runs = tmp_path / "runs"
    with pytest.raises(ValueError, match="unsafe"):
        release.unpack(rel, runs)
    assert not (tmp_path / "evil.txt").exists()
    assert not (runs / "full" / "ok.txt").exists()  # nothing was extracted


def test_unpack_rejects_links(tmp_path):
    link = tarfile.TarInfo("full/link")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    rel = make_release(tmp_path / "rel", {"a.tar.gz": [(link, b"")]})
    with pytest.raises(ValueError, match=r"unsafe.*link"):
        release.unpack(rel, tmp_path / "runs")


def test_unpack_refuses_to_overwrite_unless_forced(archives, tmp_path):
    runs = tmp_path / "runs"
    release.unpack(archives, runs)
    target = runs / "full" / "alpha-mlp" / "seed-0" / "meta.json"
    target.write_text("edited")
    with pytest.raises(FileExistsError, match="already has"):
        release.unpack(archives, runs)
    assert target.read_text() == "edited"
    release.unpack(archives, runs, force=True)
    assert target.read_text() != "edited"


def test_unpack_with_none_of_the_listed_archives_fails_and_names_them(tmp_path, capsys):
    rel = make_release(tmp_path / "rel", {"a.tar.gz": [("x", b"1")]})
    (rel / "a.tar.gz").unlink()
    with pytest.raises(ValueError, match=r"no archive.*a\.tar\.gz"):
        release.unpack(rel, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_unpack_warns_for_each_listed_archive_that_is_absent(
    archives, tmp_path, capsys
):
    (archives / "alpha-mlp.tar.gz").unlink()
    (archives / "pilot.tar.gz").unlink()
    release.unpack(archives, tmp_path / "runs")
    err = capsys.readouterr().err
    assert "alpha-mlp.tar.gz" in err
    assert "pilot.tar.gz" in err
    assert "analysis.tar.gz" not in err


def test_the_sums_skip_blank_lines_and_reject_malformed_ones(tmp_path):
    rel = make_release(tmp_path / "rel", {"a.tar.gz": [("x", b"1")]})
    good = (rel / "SHA256SUMS").read_text()
    (rel / "SHA256SUMS").write_text("\n" + good + "\n\n")
    assert release.unpack(rel, tmp_path / "runs") == ["a.tar.gz"]
    for bad in ("garbage\n", good + "nothex  b.tar.gz\n", "ab" * 32 + " one-space\n"):
        (rel / "SHA256SUMS").write_text(bad)
        with pytest.raises(ValueError, match=r"SHA256SUMS.*line [12]"):
            release.unpack(rel, tmp_path / "runs2")


def test_the_sums_name_plain_files(tmp_path):
    rel = make_release(tmp_path / "rel", {"a.tar.gz": [("x", b"1")]})
    (rel / "SHA256SUMS").write_text("ab" * 32 + "  ../a.tar.gz\n")
    with pytest.raises(ValueError, match="line 1"):
        release.unpack(rel, tmp_path / "runs")


# ---------------------------------------------------------------- pack, safety


def test_pack_refuses_to_overwrite_unless_forced(source, tmp_path):
    out = tmp_path / "out"
    release.pack(source, out, pairs=("alpha-mlp",), logit_scale=source)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match=r"alpha-mlp\.tar\.gz"):
        release.pack(source, out, pairs=("alpha-mlp",), logit_scale=source)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    release.pack(source, out, pairs=("alpha-mlp",), logit_scale=source, force=True)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_pack_lists_in_the_sums_only_the_archives_written_in_the_call(source, tmp_path):
    out = tmp_path / "out"
    release.pack(source, out, pairs=("alpha-mlp",), logit_scale=source)
    stray = out / "stray.tar.gz"
    stray.write_bytes(b"not from this call")
    release.pack(source, out, pairs=("puma32h-mlp",), logit_scale=source, force=True)
    names = [x.split("  ")[1] for x in (out / "SHA256SUMS").read_text().splitlines()]
    assert names == ["analysis.tar.gz", "pilot.tar.gz", "puma32h-mlp.tar.gz"]
    assert "stray.tar.gz" not in (out / "README.txt").read_text()


def test_a_failed_pack_leaves_no_truncated_archive(source, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        release.pack(
            source, out, pairs=("alpha-mlp", "missing-mlp"), logit_scale=source
        )
    assert not [p for p in out.iterdir() if "missing" in p.name]
    assert not [p for p in out.iterdir() if p.name.endswith(".part")]
    assert not (out / "SHA256SUMS").exists()
    for p in out.glob("*.tar.gz"):  # what is there is complete
        with tarfile.open(p) as tar:
            tar.getmembers()


def test_the_readme_says_what_is_left_out_and_what_puma32h_holds(archives):
    text = (archives / "README.txt").read_text()
    assert "California" in text
    assert "logs" in text
    assert "global vectors only" in text


# ---------------------------------------------------------------- verify, compare


def test_verify_needs_the_manifest(tmp_path):
    (tmp_path / "d").mkdir()
    with pytest.raises(ValueError, match=r"MANIFEST\.sha256"):
        release.verify(tmp_path / "d")


@pytest.mark.parametrize("bad", ["../x", "/etc/passwd", "a/../../x"])
def test_verify_rejects_manifest_entries_that_leave_the_directory(tmp_path, bad):
    data = tmp_path / "d"
    data.mkdir()
    (data / "MANIFEST.sha256").write_text(f"{'ab' * 32}  {bad}\n")
    with pytest.raises(ValueError, match="line 1"):
        release.verify(data)


def test_verify_skips_blank_lines_and_rejects_malformed_ones(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "f.txt").write_text("f")
    digest = hashlib.sha256(b"f").hexdigest()
    (data / "MANIFEST.sha256").write_text(f"\n{digest}  f.txt\n\n")
    assert release.verify(data) == []
    (data / "MANIFEST.sha256").write_text(f"{digest}  f.txt\nbroken\n")
    with pytest.raises(ValueError, match="line 2"):
        release.verify(data)


def test_files_under_does_not_follow_directory_links(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("s")
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.txt").write_text("a")
    (root / "link").symlink_to(outside, target_is_directory=True)
    assert [p.name for p in release.files_under(root)] == ["a.txt"]


def csv_tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def run_compare(saved, rebuilt, *extra, capsys):
    with pytest.raises(SystemExit) as stop:
        release.main(["compare", str(saved), str(rebuilt), *extra])
    return stop.value.code, capsys.readouterr().out


def test_compare_prints_the_rows_it_left_out(tmp_path, capsys):
    saved = csv_tree(
        tmp_path / "saved", {"readings.csv": "dataset,x\nadult,1\ncalifornia,2\n"}
    )
    rebuilt = csv_tree(tmp_path / "rebuilt", {"readings.csv": "dataset,x\nadult,1\n"})
    code, out = run_compare(saved, rebuilt, capsys=capsys)
    assert code == 0
    assert "readings.csv" in out
    assert "california" in out


def test_compare_fails_when_a_data_set_other_than_california_is_missing(
    tmp_path, capsys
):
    saved = csv_tree(
        tmp_path / "saved", {"readings.csv": "dataset,x\nadult,1\niris,2\n"}
    )
    rebuilt = csv_tree(tmp_path / "rebuilt", {"readings.csv": "dataset,x\nadult,1\n"})
    code, out = run_compare(saved, rebuilt, capsys=capsys)
    assert code == 1
    assert "iris" in out
    assert release.compare_tables(saved / "readings.csv", rebuilt / "readings.csv")[
        0
    ] == ("differs")


def test_compare_fails_for_a_file_missing_on_either_side(tmp_path, capsys):
    saved = csv_tree(
        tmp_path / "saved", {"a.csv": "x\n1\n", "only_saved.csv": "x\n1\n"}
    )
    rebuilt = csv_tree(tmp_path / "rebuilt", {"a.csv": "x\n1\n"})
    code, out = run_compare(saved, rebuilt, capsys=capsys)
    assert code == 1
    assert "only_saved.csv" in out
    code, out = run_compare(saved, rebuilt, "--ignore", "only_saved.csv", capsys=capsys)
    assert code == 0
    assert "only_saved.csv" in out  # an ignored file is still named
    csv_tree(rebuilt, {"extra.csv": "x\n1\n"})
    code, out = run_compare(saved, rebuilt, "--ignore", "only_saved.csv", capsys=capsys)
    assert code == 1
    assert "extra.csv" in out


def test_compare_exits_zero_for_the_same_values_in_another_order(tmp_path, capsys):
    saved = csv_tree(tmp_path / "saved", {"a.csv": "dataset,seed,x\na,0,2\nb,0,1\n"})
    rebuilt = csv_tree(
        tmp_path / "rebuilt", {"a.csv": "dataset,seed,x\nb,0,1\na,0,2\n"}
    )
    code, out = run_compare(saved, rebuilt, capsys=capsys)
    assert code == 0
    assert "order of the rows" in out


def test_compare_exits_one_for_a_changed_file_whatever_its_wording(tmp_path, capsys):
    saved = csv_tree(tmp_path / "saved", {"a.json": "1", "b.csv": "x\n1\n"})
    rebuilt = csv_tree(tmp_path / "rebuilt", {"a.json": "2", "b.csv": "x\n1\n"})
    assert run_compare(saved, rebuilt, capsys=capsys)[0] == 1
    csv_tree(rebuilt, {"a.json": "1", "b.csv": "x\n2\n"})
    assert run_compare(saved, rebuilt, capsys=capsys)[0] == 1


def as_repository_layout(source, tmp_path):
    """The source tree as the experiment recipes write it: the analysis tables
    under runs/analysis, and the pilot study records elsewhere."""
    repo = tmp_path / "repo"
    shutil.copytree(source / "runs", repo / "runs")
    shutil.copytree(source / "analysis", repo / "runs" / "analysis")
    shutil.copytree(source / "preliminary", tmp_path / "records")
    return repo


def test_compact_and_pack_read_the_analysis_under_runs_as_the_recipes_write_it(
    source, tmp_path
):
    repo = as_repository_layout(source, tmp_path)
    expected = build(source, tmp_path)
    dest = tmp_path / "data-from-repo"
    release.compact(
        repo,
        dest,
        pairs=PAIRS,
        seeds=SEEDS,
        pilot_pairs=PILOT_PAIRS,
        preliminary=tmp_path / "records" / "pilot",
    )
    manifest = "MANIFEST.sha256"
    assert (dest / manifest).read_text() == (expected / manifest).read_text()
    logit = tmp_path / "logit-scale"
    logit.mkdir()
    (logit / "summary.csv").write_text("a\n1\n")
    written = release.pack(repo, tmp_path / "out", pairs=PAIRS, logit_scale=logit)
    assert "analysis.tar.gz" in written


def test_compact_names_the_missing_pilot_study_records(source, tmp_path):
    repo = as_repository_layout(source, tmp_path)
    with pytest.raises(FileNotFoundError, match="--preliminary"):
        release.compact(
            repo,
            tmp_path / "d",
            pairs=PAIRS,
            seeds=SEEDS,
            pilot_pairs=PILOT_PAIRS,
            preliminary=tmp_path / "nowhere",
        )
