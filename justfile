# Where the experiments write; the same defaults and overrides as eim.experiments.paths.
runs := env("EIM_RUNS", "runs")
analysis_root := env("EIM_ANALYSIS", runs / "analysis")
full := runs / "full"
tables := analysis_root / "full"

# List the recipes.
default:
    @just --list

# Format the code and apply safe lint fixes.
[group('development')]
fmt:
    uv run ruff format
    uv run ruff check --fix

# Run the tests in three sessions: torch and xgboost never share a process.
[group('development')]
test:
    uv run pytest -q tests --ignore=tests/experiments/torch_tests --ignore=tests/experiments/xgb_tests
    uv run pytest -q tests/experiments/torch_tests
    uv run pytest -q tests/experiments/xgb_tests

# Run the tests, then check formatting and lint without changing files.
[group('development')]
check: test
    uv run ruff format --check
    uv run ruff check

# Write the 47 figures and tables into outputs/ (EIM_DATA and EIM_OUTPUT override the folders).
[group('level 1: figures and tables')]
reproduce:
    uv run python -m eim.thesis

# Compare outputs/ with tests/expected, byte for byte; extra files fail too.
[group('level 1: figures and tables')]
verify:
    uv run python -m eim.thesis.verify

# Check data/ against its manifest.
[group('level 2: data and archives')]
verify-data:
    uv run python -m eim.release verify data

# Rebuild readings.csv, runs.csv, truth.csv and summary.csv from data/runs/full and compare with data/analysis/full.
[group('level 2: data and archives')]
verify-analysis *args:
    #!/usr/bin/env bash
    set -euo pipefail
    out=$(mktemp -d)
    uv run python -m eim.experiments.analysis table data/runs/full "$out/full" {{args}}
    uv run python -m eim.release compare data/analysis/full "$out/full" \
        --ignore guard.csv --ignore bootstrap.csv

# Rebuild the reduced-run readings of the 50-repeat permutation importance from data/ and compare.
[group('level 2: data and archives')]
verify-repeats:
    #!/usr/bin/env bash
    set -euo pipefail
    export EIM_RUNS=data/runs EIM_ANALYSIS=data/analysis
    out=$(mktemp -d)
    uv run python -m eim.experiments.repeats_tables "$out/permutation-repeats-50-readings"
    uv run python -m eim.experiments.repeats_tables "$out/permutation-repeats-50-previous-readings" \
        --previous-source data/analysis/permutation-repeats-50-previous
    uv run python -m eim.experiments.repeats_tables "$out/permutation-repeats-50-two-thirds-readings" \
        --share 2/3 --source data/analysis/permutation-repeats-50-two-thirds
    for d in "$out"/*; do uv run python -m eim.release compare "data/analysis/$(basename "$d")" "$d"; done

# Extract the downloaded release archives into runs/, after checking SHA256SUMS.
[group('level 2: data and archives')]
unpack archives:
    uv run python -m eim.release unpack {{archives}}

# Write the release archives into OUT, outside git (SRC has runs/ and analysis/).
[group('level 2: data and archives')]
release src out *args:
    uv run python -m eim.release pack {{src}} {{out}} {{args}}

# Train Iris with both models at the first seed and compare with data/ (about 2 minutes).
[group('level 3: training and analysis')]
smoke:
    uv run python -m eim.smoke

# Estimate the time of every pair; nothing is saved.
[group('level 3: training and analysis')]
cost:
    uv run python -m eim.experiments.run cost

# Pilot: train every pair at seed 0 to the ceiling.
[group('level 3: training and analysis')]
train-pilot *args:
    uv run python -m eim.experiments.pilot run {{runs}}/pilot {{args}}

# Pilot: write the budget and performance tables and the figure.
[group('level 3: training and analysis')]
pilot-report:
    uv run python -m eim.experiments.pilot report {{runs}}/pilot

# Candidate datasets: `just explore run ROOT ...` or `just explore report ...`.
[group('level 3: training and analysis')]
explore *args:
    uv run python -m eim.experiments.explore {{args}}

# Train and explain every pair, seeds 0 to 9 (--seeds A B, --workers, --threads).
[group('level 3: training and analysis')]
train *args:
    uv run python -m eim.experiments.run all {{full}} {{args}}

# Noise floors: `just replicate permutation --seed 1` or `sampling --seed 0`.
[group('level 3: training and analysis')]
replicate kind *args:
    uv run python -m eim.experiments.run replicate {{kind}} {{full}} {{args}}

# Readings table (args go to it) and performance guard of the runs.
[group('level 3: training and analysis')]
analysis *args:
    uv run python -m eim.experiments.analysis table {{full}} {{tables}} {{args}}
    uv run python -m eim.experiments.analysis guard {{full}} {{tables}}

# Bootstrap bands of the local methods; run `just analysis` first.
[group('level 3: training and analysis')]
bootstrap *args:
    uv run python -m eim.experiments.analysis bootstrap {{full}} {{tables}} {{args}}

# Permutation importance with 50 repeats, then the readings tables from it.
[group('level 3: training and analysis')]
repeats *args:
    uv run python -m eim.experiments.repeats all {{analysis_root}}/permutation-repeats-50 {{args}}
    uv run python -m eim.experiments.repeats_tables {{analysis_root}}/permutation-repeats

# Readings tables of the permutation repeats only (--share, --source, --previous-source).
[group('level 3: training and analysis')]
repeats-tables *args:
    uv run python -m eim.experiments.repeats_tables {{analysis_root}}/permutation-repeats {{args}}

# Growth of the output scale after the minimum (MLP and XGBoost in separate processes).
[group('level 3: training and analysis')]
logit-scale:
    uv run python -m eim.experiments.logit_scale run mlp {{full}} {{analysis_root}}/logit-scale
    uv run python -m eim.experiments.logit_scale run xgb {{full}} {{analysis_root}}/logit-scale
    uv run python -m eim.experiments.logit_scale summary {{analysis_root}}/logit-scale
