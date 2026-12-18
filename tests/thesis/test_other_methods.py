import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eim.thesis import other_methods as om
from eim.thesis import paths, results

ANALYSIS = paths.analysis_dir()
RUNS = paths.full_runs_dir()
REAL = (ANALYSIS / "readings.csv").exists() and (ANALYSIS / "bootstrap.csv").exists()
real = pytest.mark.skipif(not REAL, reason="the analysis tables are absent")
real_runs = pytest.mark.skipif(not RUNS.exists(), reason="the runs are absent")


def _row(method, measure, reference, seed=0, **values) -> dict:
    row = {
        "dataset": "iris",
        "model": "xgb" if method == "tree_shap" else "mlp",
        "seed": seed,
        "method": method,
        "measure": measure,
        "reference": reference,
        "milestone": "holdout_min",
        "point": 5,
        "ref_point": 4 if reference == "previous" else 9,
        "distance": 0.1,
        "floor": 0.05,
        "distance_lo": np.nan,
        "distance_hi": np.nan,
    }
    return row | values


def _runs(k=2) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"dataset": "iris", "model": m, "seed": s, "jaccard_k": k}
            for m in om.MODELS
            for s in range(results.SEEDS)
        ]
    )


def _units(rows, l2=None) -> pd.DataFrame:
    return om.in_units(pd.DataFrame(rows), _runs(), l2)


def test_the_rows_are_the_nine_methods_outside_the_main_text():
    assert om.ROWS["mlp"] == (
        "occlusion",
        "lime",
        "kernel_shap",
        "saliency",
        "integrated_gradients",
        "input_x_gradient",
        "smoothgrad",
        "deeplift_shap",
    )
    assert om.ROWS["xgb"] == ("occlusion", "lime", "kernel_shap", "tree_shap")
    every = {m for methods in om.ROWS.values() for m in methods}
    assert len(every) == 9 and results.METHOD not in every


def test_the_methods_are_named_by_the_map_of_the_results_chapter(monkeypatch):
    assert om.method_label("occlusion") == "Feature ablation"
    assert om.method_label("lime") == "LIME"
    # a new name in the map renames the method in the figures and tables
    monkeypatch.setitem(results.METHOD_LABELS, "input_x_gradient", "Renamed")
    assert om.row_label("mlp", "input_x_gradient") == "MLP, Renamed"


def test_each_reading_is_in_its_own_unit():
    rows = [
        _row("lime", m, "final", distance=d)
        for m, d in (
            ("spearman", 0.1),
            ("jaccard", 1 / 3),
            ("cosine", 0.08),
            ("relative_l2", 0.25),
        )
    ]
    u = _units(rows).set_index("measure")
    assert u.loc["spearman", "value"] == pytest.approx(0.9)
    # k = 2, J = 2/3: 2kJ / (1 + J) = 1.6 attributes in common
    assert u.loc["jaccard", "value"] == pytest.approx(1.6)
    assert u.loc["cosine", "value"] == pytest.approx(
        results.own_unit("cosine", 0.08, 2)
    )
    assert u.loc["relative_l2", "value"] == pytest.approx(25.0)
    assert set(u["k"]) == {2}


def test_the_k_is_that_of_each_run():
    u = om.in_units(
        pd.DataFrame([_row("lime", "jaccard", "final", distance=0.0)]), _runs(k=5)
    )
    assert u["value"].tolist() == [5.0]
    assert u["k"].tolist() == [5]


def test_the_bootstrap_band_is_ordered_after_the_conversion():
    # rho and the attributes in common fall as the distance grows: the low end
    # of the band in the distance is the high end of the reading
    rows = [
        _row(
            "lime",
            m,
            "final",
            distance=0.2,
            distance_lo=0.1,
            distance_hi=0.4,
        )
        for m in ("spearman", "relative_l2", "cosine")
    ]
    u = _units(rows).set_index("measure")
    assert u.loc["spearman", ["lo", "value", "hi"]].tolist() == pytest.approx(
        [0.6, 0.8, 0.9]
    )
    assert u.loc["relative_l2", ["lo", "value", "hi"]].tolist() == pytest.approx(
        [10.0, 20.0, 40.0]
    )
    lo, hi = (results.own_unit("cosine", d, 2) for d in (0.1, 0.4))
    assert u.loc["cosine", ["lo", "hi"]].tolist() == pytest.approx([lo, hi])
    # a seed without a band has none
    bare = _units([_row("lime", "spearman", "final")])
    assert bare[["lo", "hi"]].isna().all(axis=None)


def test_a_sampling_method_has_the_floor_converted_as_its_noise():
    rows = [
        _row("lime", "spearman", "final", floor=0.05),
        _row("lime", "jaccard", "final", floor=1 / 3),
        _row("lime", "cosine", "final", floor=0.02),
    ]
    u = _units(rows).set_index("measure")
    assert u.loc["spearman", "noise"] == pytest.approx(0.95)
    assert u.loc["jaccard", "noise"] == pytest.approx(1.6)
    assert u.loc["cosine", "noise"] == pytest.approx(
        results.own_unit("cosine", 0.02, 2)
    )


def test_the_relative_l2_noise_comes_from_the_replicate_when_given():
    row = _row("lime", "relative_l2", "final", floor=0.5)
    key = {"dataset": "iris", "model": "mlp", "method": "lime", "reference": "final"}
    l2 = pd.DataFrame([{**key, "seed": 0, "noise": 7.0}])
    assert _units([row], l2)["noise"].tolist() == [7.0]
    # not the floor, which is over the norm of each point, and not at all
    # without the replicate
    assert _units([row])["noise"].isna().all()


def test_a_deterministic_method_has_no_noise():
    rows = [
        _row(m, "cosine", "final", floor=0.0)
        for m in ("saliency", "occlusion", "tree_shap")
    ]
    assert _units(rows)["noise"].isna().all()


def test_smoothgrad_has_a_noise_in_the_angle_like_the_other_readings():
    rows = [_row("smoothgrad", m, "final") for m in ("cosine", "spearman")]
    u = _units(rows).set_index("measure")
    assert u.loc["cosine", "noise"] == pytest.approx(
        results.own_unit("cosine", 0.05, 2)
    )
    assert u.loc["spearman", "noise"] == pytest.approx(0.95)


def test_a_point_is_not_compared_with_itself():
    # the minimum at the last point, against the final explanation
    rows = [
        _row("lime", "cosine", "final", seed=0),
        _row("lime", "cosine", "final", seed=1, point=9),
    ]
    u = _units(rows)
    s = om.series(u, "iris", "mlp", "lime", "cosine", "final")
    assert s["seed"].tolist() == [0]


def test_a_seed_without_a_distance_has_no_reading():
    rows = [
        _row("lime", "jaccard", "final", seed=0, distance=np.nan),
        _row("lime", "jaccard", "final", seed=1),
    ]
    s = om.series(_units(rows), "iris", "mlp", "lime", "jaccard", "final")
    assert s["seed"].tolist() == [1]


def test_a_band_goes_with_its_dot():
    # the seed at its own reference has neither a dot nor a band
    rows = [
        _row("lime", "cosine", "final", seed=0, distance_lo=0.05, distance_hi=0.2),
        _row("lime", "cosine", "final", seed=1, point=9, distance_lo=0.0),
    ]
    fig = om.figure(_units(rows), "iris")
    drawn = _drawn(fig)
    plt.close(fig)
    lo, hi = (results.own_unit("cosine", d, 2) for d in (0.05, 0.2))
    assert drawn["final:cosine:mlp:lime"]["band"] == [pytest.approx((lo, hi))]


def test_a_seed_keeps_its_height_in_both_series():
    # seed 2 alone against the previous point, seeds 0 to 2 against the final
    rows = [_row("lime", "cosine", "previous", seed=2)] + [
        _row("lime", "cosine", "final", seed=s) for s in range(3)
    ]
    fig = om.figure(_units(rows), "iris")
    heights = {
        c.get_gid(): c.get_offsets()[:, 1]
        for ax in fig.axes
        for c in ax.collections
        if (c.get_gid() or "").startswith("seeds:")
    }
    plt.close(fig)
    previous = heights["seeds:previous:cosine:mlp:lime"]
    final = heights["seeds:final:cosine:mlp:lime"]
    gap = 2 * om.REFERENCE_OFFSET
    assert previous[0] + gap == pytest.approx(final[2])


def test_the_families_and_the_models_are_set_apart():
    rows = om.row_positions()
    y = {(m, method): pos for m, method, pos in rows}
    step = y[("mlp", "lime")] - y[("mlp", "occlusion")]
    # a family ends at KernelSHAP and the gradient methods begin after a gap
    assert y[("mlp", "saliency")] - y[("mlp", "kernel_shap")] > step
    assert y[("xgb", "occlusion")] - y[("mlp", "deeplift_shap")] > step
    assert [r[:2] for r in rows] == [
        (m, method) for m in om.MODELS for method in om.ROWS[m]
    ]


def _drawn(fig) -> dict:
    """What the figure draws for each series, read back by name."""
    out = {}
    for ax in fig.axes:
        for artist in [*ax.collections, *ax.get_lines(), *ax.patches]:
            gid = artist.get_gid() or ""
            kind, _, key = gid.partition(":")
            if kind == "seeds":
                out.setdefault(key, {})["x"] = artist.get_offsets()[:, 0].tolist()
            elif kind == "band":
                segs = artist.get_segments()
                out.setdefault(key, {})["band"] = [(s[0][0], s[1][0]) for s in segs]
            elif kind == "median":
                out.setdefault(key, {})["median"] = float(artist.get_xdata()[0])
            elif kind == "noise":
                out.setdefault(key, {})["noise"] = (
                    artist.get_x(),
                    artist.get_x() + artist.get_width(),
                    artist.get_y() + artist.get_height() / 2,
                    artist.get_height(),
                )
    return out


def test_the_figure_draws_each_seed_its_band_and_the_median():
    rows = [
        _row(
            "lime",
            "relative_l2",
            "previous",
            seed=s,
            distance=v,
            distance_lo=v / 2,
            distance_hi=v * 2,
        )
        for s, v in enumerate([0.01, 0.04, 0.02])
    ]
    fig = om.figure(_units(rows), "iris")
    drawn = _drawn(fig)
    plt.close(fig)
    key = "previous:relative_l2:mlp:lime"
    assert drawn[key]["x"] == pytest.approx([1.0, 4.0, 2.0])
    assert np.array(drawn[key]["band"]) == pytest.approx(
        np.array([(0.5, 2.0), (2.0, 8.0), (1.0, 4.0)])
    )
    assert drawn[key]["median"] == pytest.approx(2.0)


def test_the_noise_band_runs_from_perfect_agreement_to_the_median_noise():
    rows = [
        _row("lime", "spearman", "previous", seed=s, floor=f)
        for s, f in enumerate([0.1, 0.3, 0.2])
    ] + [_row("lime", "jaccard", "final", seed=s, floor=1 / 3) for s in range(3)]
    rows += [
        _row("saliency", "spearman", "final"),
        _row("smoothgrad", "cosine", "final"),
    ]
    fig = om.figure(_units(rows), "iris")
    drawn = _drawn(fig)
    plt.close(fig)
    # rho, from 1 down to the median of 1 - floor
    x0, x1, _, height = drawn["previous:spearman:mlp:lime"]["noise"]
    assert (x0, x1) == pytest.approx((1.0, 0.8))
    # at the row of its series, a little under the space between the two
    assert height < 2 * om.REFERENCE_OFFSET
    # the attributes swapped, from zero up to k minus those in common
    x0, x1, *_ = drawn["final:jaccard:mlp:lime"]["noise"]
    assert (x0, x1) == pytest.approx((0.0, 0.4))
    # no band for a deterministic method
    assert "final:spearman:mlp:saliency" in drawn
    assert "noise" not in drawn["final:spearman:mlp:saliency"]
    # SmoothGrad has one in the angle too, from zero to its noise
    x0, x1, *_ = drawn["final:cosine:mlp:smoothgrad"]["noise"]
    assert (x0, x1) == pytest.approx((0.0, results.own_unit("cosine", 0.05, 2)))


def test_the_bands_of_the_two_series_of_a_row_do_not_overlap():
    rows = [_row("lime", "cosine", r) for r in om.REFERENCES]
    fig = om.figure(_units(rows), "iris")
    drawn = _drawn(fig)
    plt.close(fig)
    (_, _, y0, h0), (_, _, y1, h1) = (
        drawn[f"{r}:cosine:mlp:lime"]["noise"] for r in om.REFERENCES
    )
    assert y1 - y0 == pytest.approx(2 * om.REFERENCE_OFFSET)
    assert (y1 - h1 / 2) - (y0 + h0 / 2) > 0


def test_the_panels_are_the_four_readings_in_linear_axes():
    rows = [_row("lime", "jaccard", r) for r in om.REFERENCES]
    fig = om.figure(_units(rows), "iris")
    axes = fig.axes[:4]
    cue = results.direction_cue("the reference")
    labels = [ax.get_xlabel() for ax in axes]
    expected = [
        f"{results.READING_AXES[m]}\n{cue}" for m in ("spearman", "jaccard", "cosine")
    ] + [f"relative L2\n(% of the reference norm)\n{cue}"]
    # the k of the dataset is in the label of the top-k panel
    expected[1] = expected[1].replace("swapped", "swapped ($k = 2$)")
    assert labels == expected
    assert all(ax.get_xscale() == "linear" for ax in axes)
    # perfect agreement at the left of every panel
    assert axes[0].xaxis_inverted() and axes[0].get_xlim()[0] == pytest.approx(1.02)
    assert axes[1].get_xlim()[1] == pytest.approx(2.5)  # k = 2
    assert axes[1].get_xlim()[0] < 0
    # a small margin keeps the dots at zero off the left spine
    assert axes[2].get_xlim()[0] < 0 and axes[3].get_xlim()[0] < 0
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend == [
        "previous point",
        "final explanation",
        "median over the seeds",
        "noise floor",
    ]
    plt.close(fig)


def test_the_top_k_panel_draws_the_attributes_swapped_without_bootstrap_bands():
    rows = [
        _row(
            "lime",
            m,
            "final",
            seed=s,
            distance=0.5,
            floor=1 / 3,
            distance_lo=0.25,
            distance_hi=0.75,
        )
        for m in ("jaccard", "cosine")
        for s in range(3)
    ]
    fig = om.figure(_units(rows), "iris")
    drawn = _drawn(fig)
    k_panel = fig.axes[1]
    label = k_panel.get_xlabel()
    plt.close(fig)
    key = "final:jaccard:mlp:lime"
    # k minus the attributes in common
    swapped = 2 - results.own_unit("jaccard", 0.5, 2)
    assert drawn[key]["x"] == pytest.approx([swapped] * 3)
    assert drawn[key]["median"] == pytest.approx(swapped)
    assert "band" not in drawn[key]
    assert "band" in drawn["final:cosine:mlp:lime"]  # the other panels keep them
    assert "$k = 2$" in label  # the k of the dataset is in the x label


def test_the_panel_titles_count_the_final_series_above_the_noise_floor():
    # LIME on both models: one inside its noise, one outside; SmoothGrad has a
    # band in the angle too; the deterministic method has none and is not counted
    rows = [
        _row("lime", "cosine", "final", distance=0.01, floor=0.05),
        _row("lime", "cosine", "final", distance=0.5, floor=0.05) | {"model": "xgb"},
        _row("smoothgrad", "cosine", "final", distance=0.5, floor=0.05),
        _row("saliency", "cosine", "final", distance=0.5, floor=0.0),
        _row("lime", "cosine", "previous", distance=0.5, floor=0.05),
    ]
    fig = om.figure(_units(rows), "iris")
    title = fig.axes[2].get_title(loc="left")
    plt.close(fig)
    assert title == (
        "(c) direction\nabove the noise floor (final):\n2 of 3 rows with a band"
    )


def test_the_figure_counts_the_seeds_of_short_rows():
    rows = [_row("lime", "relative_l2", "previous", seed=s) for s in range(3)] + [
        _row("lime", measure, reference, seed=s)
        for measure, reference in (
            ("relative_l2", "final"),
            ("cosine", "previous"),
            ("cosine", "final"),
        )
        for s in range(results.SEEDS)
    ]
    fig = om.figure(_units(rows), "iris")
    counts = {
        t.get_gid(): t.get_text()
        for ax in fig.axes
        for t in ax.texts
        if (t.get_gid() or "").startswith("count:")
    }
    plt.close(fig)
    # the counts are drawn once, in the right column, which has their header
    assert counts["count:relative_l2:mlp:lime"] == "3 | 10"
    # a row with no seed at all says so, rather than staying blank
    assert counts["count:relative_l2:mlp:saliency"] == "0 | 0"
    assert not any(g.startswith("count:cosine") for g in counts)
    headers = [
        t.get_text()
        for ax in fig.axes
        for t in ax.texts
        if (t.get_gid() or "").startswith("count-header")
    ]
    assert headers and all(h == "prev. | final" for h in headers)


def test_a_dataset_has_one_k():
    u = _units([_row("lime", "cosine", "final")])
    assert om.dataset_k(u, "iris") == 2
    assert om.dataset_k(u, "adult") is None
    two = pd.concat([u, u.assign(k=3)])
    with pytest.raises(ValueError):
        om.dataset_k(two, "iris")


def test_the_table_gives_the_median_reading_of_every_seed_with_one():
    rows = [
        _row("lime", "relative_l2", "previous", seed=s, distance=d)
        for s, d in enumerate([0.0, 0.02, 0.04])
    ] + [
        _row("lime", "jaccard", "final", seed=0, distance=0.5),
        _row("lime", "jaccard", "final", seed=1, distance=0.0, point=9),
    ]
    rows_by = {
        (r["model"], r["method"]): r for r in om.table_rows(_units(rows), "iris")
    }
    lime = rows_by[("mlp", "lime")]
    assert lime["relative_l2"]["previous"][0] == pytest.approx(2.0)
    assert lime["relative_l2"]["previous"][3] == 3
    assert lime["jaccard"]["final"][3] == 1  # the seed at its own reference is out
    assert rows_by[("xgb", "tree_shap")]["cosine"]["final"][3] == 0


def test_the_table_has_a_row_per_method_and_two_columns_per_reading(tmp_path):
    rows = [
        _row("lime", "cosine", "previous", seed=s, distance=0.001) for s in range(3)
    ] + [
        _row("lime", "jaccard", r, seed=s, distance=1 / 3)
        for r in om.REFERENCES
        for s in range(results.SEEDS)
    ]
    rows += [_row("lime", "spearman", "final", seed=s) for s in range(results.SEEDS)]
    rows += [_row("lime", "relative_l2", "final", seed=s) for s in range(results.SEEDS)]
    path = om.write_table(_units(rows), "iris", tmp_path / "t.tex")
    text = path.read_text()
    lines = [line for line in text.splitlines() if line.endswith("\\\\")]
    head, body = lines[:2], lines[2:]
    # the top-k reading says its k once, in the head, and the cells are bare
    assert "top-$k$ ($k = 2$)" in head[0]
    assert head[0].count("\\multicolumn{2}{c}") == len(results.READINGS)
    assert len(body) == sum(len(m) for m in om.ROWS.values())
    lime = next(line for line in body if "LIME" in line)
    assert lime.startswith(" & LIME")  # the model is named on its first row only
    cells = [c.strip() for c in lime[:-2].split("&")]
    assert len(cells) == 2 + 2 * len(results.READINGS)
    # rho, top-k (previous, final), angle, relative L2
    assert cells[2:4] == ["--", "0.90"]
    assert cells[4:6] == ["1.6", "1.6"]
    assert cells[6] == "2.6$^\\circ$\\textsubscript{3}"
    assert cells[7] == "--"
    assert cells[9] == "10\\%"
    assert "of 2" not in text


def test_the_order_of_the_references_counts_equal_zeros_apart():
    meds = pd.DataFrame(
        {"previous": [0.1, 0.0, 0.3, 0.2], "final": [0.2, 0.0, 0.3, 0.1]},
        index=pd.MultiIndex.from_tuples(
            [("iris", "mlp", "lime", m) for m in results.MEASURES]
        ),
    )
    assert om.reference_order(meds) == {
        "below": 1,
        "equal": 2,
        "equal_zero": 1,
        "above": 1,
        "total": 4,
    }


@real
def test_the_methods_with_a_noise_are_those_with_a_replicate():
    r = pd.read_csv(ANALYSIS / "readings.csv")
    known = r[r["method"] != results.METHOD].groupby("method")["floor_known"].agg(set)
    assert {m for m, v in known.items() if v == {True}} == set(om.SAMPLING)
    assert {m for m, v in known.items() if v == {False}} == (
        {m for methods in om.ROWS.values() for m in methods} - set(om.SAMPLING)
    )


@pytest.fixture(scope="module")
def units():
    runs = results.load("runs")
    r = om.load()
    return r, om.in_units(r, runs, om.l2_noise(runs))


@real
@real_runs
def test_the_figures_draw_the_readings_and_the_bootstrap_of_the_analysis(units):
    # read straight from the tables, converted with the unit of each reading
    r = pd.read_csv(ANALYSIS / "readings.csv")
    b = pd.read_csv(ANALYSIS / "bootstrap.csv")
    runs = pd.read_csv(ANALYSIS / "runs.csv")
    m = r.merge(b, on=om.KEYS).merge(
        runs[["dataset", "model", "seed", "jaccard_k"]],
        on=["dataset", "model", "seed"],
    )
    m = m[(m["milestone"] == "holdout_min") & (m["point"] != m["ref_point"])]
    for dataset in om.DATASETS:
        fig = om.figure(units[1], dataset)
        drawn = _drawn(fig)
        plt.close(fig)
        expected = set()
        for (model, method, measure, reference), g in m[
            (m["dataset"] == dataset) & m["reference"].isin(om.REFERENCES)
        ].groupby(["model", "method", "measure", "reference"]):
            g = g[np.isfinite(g["distance"])].sort_values("seed")
            if g.empty or method == results.METHOD:
                continue
            key = f"{reference}:{measure}:{model}:{method}"
            expected.add(key)
            k = g["jaccard_k"].to_numpy(int)
            x = results.own_unit(measure, g["distance"].to_numpy(float), k)
            if measure == "jaccard":
                x = k - x  # drawn as the attributes swapped
            assert drawn[key]["x"] == pytest.approx(x), key
            assert drawn[key]["median"] == pytest.approx(np.median(x)), key
            if measure == "jaccard":
                # the bootstrap bands stack into bars, and are not drawn
                assert "band" not in drawn[key], key
                continue
            ends = np.column_stack(
                [
                    results.own_unit(measure, g[c].to_numpy(float), k)
                    for c in ("distance_lo", "distance_hi")
                ]
            )
            ends.sort(axis=1)
            assert np.asarray(drawn[key]["band"], float) == pytest.approx(ends), key
        assert {k for k, v in drawn.items() if "x" in v} == expected, dataset


@real
@real_runs
def test_every_dataset_has_one_k(units):
    ks = {d: om.dataset_k(units[1], d) for d in om.DATASETS}
    assert ks == {
        "iris": 2,
        "vehicle": 5,
        "breast_cancer": 8,
        "spambase": 15,
        "synthetic": 5,
        "adult": 4,
        "puma32h": 8,
    }


@real
@real_runs
def test_the_noise_of_a_sampling_method_is_read_from_its_replicate(units):
    u = units[1]
    # every sampling method and reading has a noise, the deterministic
    # methods none
    has = u.groupby(["method", "measure"])["noise"].agg(lambda x: x.notna().all())
    none = u.groupby(["method", "measure"])["noise"].agg(lambda x: x.isna().all())
    for (method, measure), ok in has.items():
        if method in om.SAMPLING:
            assert ok, (method, measure)
        else:
            assert none[(method, measure)], (method, measure)
    # the relative L2 noise of LIME on Iris and the MLP, from the replicate
    runs = results.load("runs")
    noise = results.l2_noise_rows(runs, reference="final", method="lime")
    mine = u[
        (u["method"] == "lime")
        & (u["measure"] == "relative_l2")
        & (u["reference"] == "final")
    ]
    merged = mine.merge(noise, on=["dataset", "model", "seed"], suffixes=("", "_l2"))
    assert len(merged) == len(mine)
    assert merged["noise"].to_numpy() == pytest.approx(merged["noise_l2"].to_numpy())


@real
@real_runs
def test_the_l2_noise_of_permutation_importance_is_unchanged_by_the_method_argument():
    runs = results.load("runs")
    one = runs[(runs["dataset"] == "iris") & (runs["seed"] < 2)]
    a = results.l2_noise_rows(one)
    b = results.l2_noise_rows(one, method=results.METHOD)
    assert a.equals(b)
    assert len(a) == 4


@real
@real_runs
def test_the_numbers_of_the_appendix_text(units):
    n = om.appendix_numbers(*units)
    # the order of the two references, from the medians of the distance
    assert n["order"] == {
        "below": 285,
        "equal": 48,
        "equal_zero": 46,
        "above": 3,
        "total": 336,
    }
    assert n["order_zero_measures"] == {"spearman", "jaccard"}
    assert n["order_above"] == {
        ("puma32h", "mlp", "lime", "cosine"),
        ("puma32h", "mlp", "lime", "spearman"),
        ("synthetic", "mlp", "lime", "spearman"),
    }
    # the six deterministic methods: the range of the pair medians
    det = n["deterministic"]
    assert det["previous"]["cosine"] == pytest.approx((0.0639, 2.453), abs=5e-4)
    assert det["previous"]["relative_l2"] == pytest.approx((0.3825, 5.061), abs=5e-4)
    assert det["final"]["cosine"] == pytest.approx((2.063, 13.26), abs=5e-3)
    assert det["final"]["relative_l2"] == pytest.approx((3.950, 59.78), abs=5e-3)
    # the sampling methods: the pairs whose median is within the median noise
    w = n["within_noise"]
    assert w["lime"]["previous"] == {
        "spearman": (9, 14),
        "jaccard": (13, 14),
        "cosine": (4, 14),
        "relative_l2": (2, 14),
    }
    assert w["lime"]["final"] == {
        "spearman": (3, 14),
        "jaccard": (7, 14),
        "cosine": (1, 14),
        "relative_l2": (1, 14),
    }
    assert w["kernel_shap"]["previous"] == {
        "spearman": (7, 14),
        "jaccard": (13, 14),
        "cosine": (0, 14),
        "relative_l2": (0, 14),
    }
    assert w["kernel_shap"]["final"] == {
        "spearman": (1, 14),
        "jaccard": (7, 14),
        "cosine": (0, 14),
        "relative_l2": (0, 14),
    }
    # SmoothGrad: the seven MLP pairs; its noise in the angle is drawn too, and
    # no pair is within it
    assert w["smoothgrad"]["previous"] == {
        "spearman": (2, 7),
        "jaccard": (6, 7),
        "cosine": (0, 7),
        "relative_l2": (0, 7),
    }
    assert w["smoothgrad"]["final"] == {
        "spearman": (1, 7),
        "jaccard": (4, 7),
        "cosine": (0, 7),
        "relative_l2": (0, 7),
    }
    # KernelSHAP is exact on Iris, its floor at rounding (zero in the
    # readings): the two Iris pairs have a noise of zero and are counted with
    # the others, within it only where the two explanations agree perfectly
    assert n["iris_kernel_shap_noise_max"] <= results.ZERO_FLOOR
    iris = n["iris_kernel_shap_within"]
    assert iris["previous"] == {
        "spearman": (2, 2),
        "jaccard": (2, 2),
        "cosine": (0, 2),
        "relative_l2": (0, 2),
    }
    assert iris["final"]["spearman"] == (1, 2)
    # the bootstrap band of a seed (high end over low end) against the spread
    # of the seeds of a row (largest over smallest)
    assert n["band_factor"]["previous"]["cosine"] == pytest.approx(1.48, abs=0.005)
    assert n["band_factor"]["previous"]["relative_l2"] == pytest.approx(1.26, abs=0.005)
    assert n["band_factor"]["final"]["cosine"] == pytest.approx(1.32, abs=0.005)
    assert n["band_factor"]["final"]["relative_l2"] == pytest.approx(1.12, abs=0.005)
    assert n["seed_factor"]["previous"]["cosine"] == pytest.approx(3.33, abs=0.005)
    assert n["seed_factor"]["previous"]["relative_l2"] == pytest.approx(3.76, abs=0.005)
    assert n["seed_factor"]["final"]["cosine"] == pytest.approx(5.11, abs=0.005)
    assert n["seed_factor"]["final"]["relative_l2"] == pytest.approx(4.78, abs=0.005)
    # the dots outside their own band, over the bands that are drawn (the top-k
    # panel has none)
    assert n["outside_band"] == {
        "dots": 4956,
        "with_band": 4956,
        "outside": 71,
        "below": 65,
        "above": 6,
        "by_dataset": {
            "puma32h": 54,
            "iris": 9,
            "vehicle": 3,
            "spambase": 3,
            "synthetic": 2,
        },
    }
    # SmoothGrad in the angle: its noise, 1 - cos about 9.4e-8, is one or two
    # steps of single precision just below one, and its band is invisible
    assert n["smoothgrad_cosine_floor"] == pytest.approx(9.4e-8, rel=0.01)
    assert n["smoothgrad_angle_noise"] == pytest.approx(0.0249, rel=0.01)
    spacing = 2.0**-24
    assert 1 < n["smoothgrad_cosine_floor"] / spacing < 2
    # its distances themselves are many steps, and three are rounded below zero
    assert n["smoothgrad_cosine_smallest"] == pytest.approx(1.4e-6, rel=0.05)
    assert n["smoothgrad_cosine_smallest"] / spacing > 20
    assert n["negative_cosine"][0] == 3
    assert n["negative_cosine"][1] == pytest.approx(-1.2e-7, rel=0.01)


@real
def test_the_order_of_the_references_is_that_of_the_analysis():
    # recomputed straight from the readings, without the module's own loading
    r = pd.read_csv(ANALYSIS / "readings.csv")
    r = r[(r["milestone"] == "holdout_min") & (r["point"] != r["ref_point"])]
    r = r[r["dataset"].isin(om.DATASETS) & r["reference"].isin(om.REFERENCES)]
    r = r[r["method"] != results.METHOD]
    med = r.groupby(["dataset", "model", "method", "measure", "reference"])[
        "distance"
    ].median()
    wide = med.unstack("reference")
    assert len(wide) == 336
    prev, final = wide["previous"], wide["final"]
    assert (prev < final).sum() == 285
    assert (prev == final).sum() == 48
    assert ((prev == final) & (prev == 0)).sum() == 46
    assert (prev > final).sum() == 3


@real
def test_the_gradient_methods_and_treeshap_are_stored_in_single_precision():
    if not RUNS.exists():
        pytest.skip("the runs are absent")
    single = {"saliency", "integrated_gradients", "input_x_gradient"}
    single |= {"smoothgrad", "deeplift_shap", "tree_shap"}
    for dataset in om.DATASETS:
        for model in om.MODELS:
            e = np.load(results.run_dir(dataset, model, 0) / "explanations.npz")
            for method in om.ROWS[model]:
                expected = np.float32 if method in single else np.float64
                assert e[method].dtype == expected, (dataset, model, method)
            if model == "mlp":
                rep = np.load(
                    results.run_dir(dataset, model, 0) / "sampling_replicate.npz"
                )
                assert rep["smoothgrad"].dtype == np.float32
