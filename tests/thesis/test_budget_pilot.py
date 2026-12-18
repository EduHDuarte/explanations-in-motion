import json

import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from eim.thesis import budget_pilot, paths, style

# A fall to a minimum at point 3, then a rise to 0.5
VAL = np.array([1.0, 0.4, 0.3, 0.2, 0.35, 0.5])


def test_upper_limit_shows_the_rise_after_the_minimum():
    assert budget_pilot.y_upper(VAL, 3) == pytest.approx(1.1 * 0.5)


def test_upper_limit_is_at_least_twice_the_minimum():
    # no rise after the minimum: the window still shows twice the minimum
    flat = np.array([1.0, 0.5, 0.25, 0.2])
    assert budget_pilot.y_upper(flat, 3) == pytest.approx(1.1 * 0.4)


# A validation curve with its minimum at point 3, indexed by point
VALS = [1.0, 0.5, 0.3, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
STATUSES = ("ok", "no_rise", "min_after_first_third")


def _perf(i: int, model: str, kind: str) -> dict:
    # distinct per dataset, model and column, so a swapped key shows
    offset = {"mlp": 0.0, "xgb": 0.5}[model] + {"min": 0.0, "budget": 0.2}[kind]
    return {"metric": 0.1 + 0.01 * i + offset, "loss": 0.001 * (i + 1) + offset}


def _write_pilot(root):
    budgets, performance = [], []
    for i, dataset in enumerate(budget_pilot.DATASETS):
        entry = {
            "dataset": dataset,
            "reference": {"metric": 0.05 + 0.01 * i, "loss": 0.9 + 0.01 * i},
        }
        for model in ("mlp", "xgb"):
            pts = list(range(0 if model == "mlp" else 1, 11))
            d = root / f"{dataset}-{model}"
            d.mkdir(parents=True)
            val = [VALS[p] for p in pts]
            (d / "history.json").write_text(
                json.dumps(
                    {"points": pts, "train": [v * 0.8 for v in val], "holdout": val}
                )
            )
            status = STATUSES[i % 3] if model == "mlp" else "ok"
            budgets.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "min_point": 3,
                    "min_loss": 0.2,
                    "budget": 9 + 1000 * i,
                    "status": status,
                    "literal_budget": None if status == "no_rise" else 7 + i,
                    "seconds": 1.0,
                }
            )
            entry[f"{model}_min"] = _perf(i, model, "min")
            entry[f"{model}_budget"] = _perf(i, model, "budget")
        performance.append(entry)
    (root / "budgets.json").write_text(json.dumps(budgets))
    (root / "performance.json").write_text(json.dumps(performance))


@pytest.fixture
def pilot(tmp_path):
    _write_pilot(tmp_path)
    return tmp_path


def test_table_has_one_row_per_pair_in_dataset_order(pilot):
    rows = budget_pilot.table_rows(pilot)
    assert [(r["dataset"], r["model"]) for r in rows] == [
        (budget_pilot.DATASET_LABELS[d], m)
        for d in budget_pilot.DATASETS
        for m in ("MLP", "XGBoost")
    ]


def test_every_row_takes_its_own_dataset_and_model(pilot):
    for k, r in enumerate(budget_pilot.table_rows(pilot)):
        i, model = divmod(k, 2)
        m = ("mlp", "xgb")[model]
        for key, kind in (("at_min", "min"), ("at_end", "budget")):
            p = _perf(i, m, kind)
            assert r[key] == f"{p['metric']:.3f} ({p['loss']:.3f})"
        assert r["reference"] == f"{0.05 + 0.01 * i:.3f} ({0.9 + 0.01 * i:.3f})"
        assert r["budget"] == budget_pilot.thousands(9 + 1000 * i)


def test_status_marks_and_missing_literal_reading(pilot):
    rows = budget_pilot.table_rows(pilot)
    ok, no_rise, late = rows[0], rows[2], rows[4]  # the MLP of the first three datasets
    assert (ok["status"], ok["mark"], ok["literal"]) == ("", "", "7")
    assert (no_rise["status"], no_rise["mark"], no_rise["literal"]) == (
        "no rise",
        "$^\\dagger$",
        "---",
    )
    assert (late["status"], late["mark"]) == ("late minimum", "$^\\ddagger$")


def _write_guard(path, rows):
    keys = ("dataset", "model", "seed", "task", "score_at_min", "reference")
    lines = [",".join(keys)] + [",".join(map(str, r)) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def test_the_guard_is_the_median_of_the_paired_differences_in_points(tmp_path):
    # differences +20, -15, -15 points: their median is -15; the difference of
    # the medians (0.80 and 0.85) would be -5.0
    model, reference = (0.9, 0.8, 0.7), (0.7, 0.95, 0.85)
    _write_guard(
        tmp_path / "guard.csv",
        [
            ("iris", "mlp", s, "multiclass", m, r)
            for s, (m, r) in enumerate(zip(model, reference, strict=True))
        ],
    )
    diff = budget_pilot.guard_differences(tmp_path, seeds=3)
    assert diff == {("iris", "mlp"): pytest.approx(-15.0)}


def test_a_pair_short_of_seeds_is_refused(tmp_path):
    # not read as a median of fewer seeds
    rows = [("iris", "mlp", s, "multiclass", 0.9, 0.8) for s in range(3)]
    _write_guard(tmp_path / "guard.csv", rows[:2])
    with pytest.raises(ValueError, match="3 seeds"):
        budget_pilot.guard_differences(tmp_path, seeds=3)


def test_a_missing_guard_says_how_to_write_it_and_writes_nothing(pilot, tmp_path):
    with pytest.raises(FileNotFoundError, match="guard command"):
        budget_pilot.build(pilot, tmp_path / "fig", tmp_path / "tab", tmp_path)
    assert not (tmp_path / "fig").exists() and not (tmp_path / "tab").exists()


def test_the_table_gives_the_guard_of_the_ten_seeds_last(pilot, tmp_path):
    guard = {
        ("iris", "mlp"): 0.0,
        ("iris", "xgb"): -3.33,
        ("vehicle", "mlp"): 6.84,
        ("vehicle", "xgb"): -0.88,
    }
    text = budget_pilot.write_table(pilot, tmp_path / "t.tex", guard).read_text()
    assert "\\begin{tabular}{llrrrrrrr}" in text
    assert "& reference & diff. \\\\" in text
    lines = text.splitlines()
    iris_mlp, iris_xgb, vehicle_mlp, vehicle_xgb = lines[4:8]
    assert iris_mlp.startswith("Iris & MLP")
    assert iris_mlp.endswith(" & 0.0 \\\\")  # no sign on a zero
    assert iris_xgb.endswith(" & $-3.3$ \\\\")
    assert vehicle_mlp.startswith("Vehicle & MLP")
    assert vehicle_mlp.endswith(" & $+6.8$ \\\\")
    assert vehicle_xgb.endswith(" & $-0.9$ \\\\")
    # a pair without the guard keeps a dash
    assert lines[-4].startswith("Puma32H & MLP")
    assert lines[-4].endswith(" & -- \\\\")


ANALYSIS = paths.analysis_dir()
needs_guard = pytest.mark.skipif(
    not (ANALYSIS / "guard.csv").exists(), reason="the guard table is absent"
)


def _check(diff, expected):
    for dataset, (mlp, xgb) in expected.items():
        assert round(diff[(dataset, "mlp")], 1) == pytest.approx(mlp), dataset
        assert round(diff[(dataset, "xgb")], 1) == pytest.approx(xgb), dataset


@needs_guard
def test_the_guard_of_the_runs_is_the_median_of_the_paired_differences():
    # the values of the runs, seed by seed against the reference on the same split
    expected = {
        "iris": (0.0, 0.0),
        "vehicle": (5.9, -2.4),
        "breast_cancer": (0.0, -0.9),
        "spambase": (2.2, 3.0),
        "synthetic": (5.7, 6.6),
        "adult": (0.6, 2.2),
        "puma32h": (66.5, 71.8),
    }
    _check(budget_pilot.guard_differences(ANALYSIS), expected)


def test_write_table_is_a_tabular_with_marks_and_short_names(pilot, tmp_path):
    text = budget_pilot.write_table(pilot, tmp_path / "pilot.tex").read_text()
    assert text.startswith("\\begin{tabular}")
    assert text.rstrip().endswith("\\end{tabular}")
    assert text.count("\\\\") == 1 + 14  # header and one row per pair
    assert "\nVehicle & MLP & 3 & 1,009$^\\dagger$ & --- &" in text
    assert "\nBreast Cancer & MLP & 3 & 2,009$^\\ddagger$ &" in text
    assert "\nPuma32H & MLP" in text
    assert "California" not in text and "appendix" not in text
    assert "\n & XGBoost" in text  # dataset named once


def test_a_minimum_that_disagrees_with_the_history_is_refused(pilot):
    budgets = json.loads((pilot / "budgets.json").read_text())
    budgets[0]["min_point"] = 5
    (pilot / "budgets.json").write_text(json.dumps(budgets))
    with style.context("thesis"), pytest.raises(ValueError, match="minimum"):
        budget_pilot.figure(pilot)
    plt.close("all")


def test_figure_has_one_panel_per_pair_with_loss_curves_marks_and_window(pilot):
    with style.context("thesis"):
        fig = budget_pilot.figure(pilot)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert len(axes) == 14
    assert not any("California" in ax.get_title(loc="left") for ax in axes)
    first = axes[0]
    assert first.get_title(loc="left") == "(a) Iris, MLP"
    assert axes[1].get_title(loc="left") == "(b) Iris, XGBoost"
    assert axes[-1].get_title(loc="left") == "(n) Puma32H, XGBoost"
    xs = sorted(
        line.get_xdata()[0] for line in first.get_lines() if len(line.get_xdata()) == 2
    )
    assert xs == [3, 9]  # the validation minimum and the budget
    curves = [line for line in first.get_lines() if len(line.get_xdata()) > 2]
    assert [list(c.get_ydata()) for c in curves][1] == VALS  # the validation curve
    assert first.get_ylim() == pytest.approx(
        (0, budget_pilot.y_upper(np.array(VALS), 3))
    )
    plt.close(fig)


def test_build_writes_the_pdf_and_the_table(pilot, tmp_path):
    seeds = range(budget_pilot.SEEDS)
    _write_guard(
        tmp_path / "guard.csv",
        [("iris", "mlp", s, "multiclass", 0.9, 0.8) for s in seeds],
    )
    fig_path, table_path = budget_pilot.build(
        pilot, tmp_path / "fig", tmp_path / "tab", tmp_path
    )
    assert fig_path.suffix == ".pdf" and fig_path.stat().st_size > 0
    assert table_path.suffix == ".tex" and table_path.stat().st_size > 0
    assert "\nIris & MLP" in table_path.read_text()
    assert table_path.read_text().splitlines()[4].endswith(" & $+10.0$ \\\\")


REAL = paths.pilot_runs_dir()


@pytest.mark.skipif(
    not (REAL / "budgets.json").exists(), reason="the pilot is not on this machine"
)
def test_the_real_pilot_gives_the_budgets_of_the_text():
    rows = {(r["dataset"], r["model"]): r for r in budget_pilot.table_rows(REAL)}
    assert rows[("Iris", "MLP")]["budget"] == "1,752"
    assert rows[("Adult", "MLP")]["budget"] == "51"
    assert rows[("Puma32H", "MLP")]["budget"] == "903"
    assert rows[("Puma32H", "XGBoost")]["budget"] == "192"
    assert rows[("Vehicle", "MLP")]["budget"] == "768"
    assert rows[("Spambase", "MLP")]["budget"] == "120"
    assert rows[("Vehicle", "XGBoost")]["budget"] == "72"
    assert rows[("Spambase", "XGBoost")]["budget"] == "138"
