# Reproducing the study

Run everything from the repository root after `uv sync`. Runs go to `runs/` (`EIM_RUNS`), analysis tables to `runs/analysis` (`EIM_ANALYSIS`), and the recipes use `runs/full` and `runs/analysis/full`. Times are from an Apple M4 Pro with 12 cores and 24 GB.

## Figures and tables

```
just reproduce   # reads data/ (or EIM_DATA), writes 47 files into outputs/; about 15 seconds
just verify      # compares outputs/ with tests/expected/, byte for byte
```

The generators read `data/`, not `runs/`. To draw the figures from your own runs, build a `data/` from them (the compact data step below) and point `EIM_DATA` to it. New runs will not match the thesis files byte for byte, so `just verify` will report `DIFFERENT`.

## Checks on `data/`

```
just verify-data       # data/ against its manifest; 1 second
just verify-analysis   # rebuilds readings.csv, runs.csv, truth.csv and summary.csv from data/runs/full; 30 seconds
just verify-repeats    # rebuilds the reduced-run tables of the 50-repeat permutation importance; 20 seconds
```

Each exits 1 if a rebuilt file differs from the saved one. `bootstrap.csv` and `guard.csv` are not rebuilt: the first needs local attributions and the second the raw datasets.

`just smoke` retrains Iris with both models at the first seed (about 2 minutes) and compares the histories and the global vectors with `data/runs/full`. It prints `smoke: identical`.

## The full runs

Download every asset of one [release](https://github.com/EduHDuarte/explanations-in-motion/releases) (the archives and `SHA256SUMS`) into one directory. A subset of the pair archives also works: `unpack` skips the ones missing from the directory.

```
just unpack ARCHIVES                 # checks SHA256SUMS, extracts into runs/; 15 seconds
EIM_ANALYSIS=rebuilt just analysis   # about 25 seconds
uv run python -m eim.release compare runs/analysis/full rebuilt/full --ignore bootstrap.csv
```

`unpack` puts the saved tables in `runs/analysis/full`, so `EIM_ANALYSIS` sends the rebuilt ones elsewhere for the comparison. The saved tables also have rows for California, whose runs are not published; `compare` leaves them out and says so. `just bootstrap` needs the local arrays and cannot be rerun for Puma32H.

## Training from scratch

`just train` is estimated at 16 hours in one process (the runs I saved recorded about 27 hours of training time in total, at two threads each). `--workers W` runs W pairs at once, longest first. `just cost` estimates the time of each pair without saving anything.

The steps below run in order. The first seven download Vehicle, Spambase and Puma32H from OpenML and Adult from UCI on first use ([datasets.md](datasets.md)); the table steps, the compact data and the figures do not need the network.

**1. Budget pilot** (a few minutes). Trains every pair at seed 0 up to 10,000 epochs or rounds, losses only, then writes the budget and performance tables and the figure. The budget of a pair is three times its point of least holdout loss. The budgets used in the thesis are fixed in `eim.experiments.run.BUDGETS`, so this step can be skipped.

```
just train-pilot
just pilot-report
```

**2. Runs** (hours). Trains each pair at each seed to its budget and explains every saved point with all methods. A finished run is never overwritten and an interrupted one stays in `<dir>.partial`, so the command can be repeated. It also trains the two California pairs, which the thesis does not use. The files a run writes are in [files.md](files.md).

```
just train               # seeds 0 to 9, 4 workers, 2 threads each by default
```

Use `--seeds A B` for a subset, or `uv run python -m eim.experiments.run one MODEL DATASET SEED OUT` for a single run.

**3. Replicates.** The noise floor of a method is the distance between two explanations of the same model that differ only in the random draws. This computes the second series, one seed at a time:

```
for s in 0 1 2 3 4 5 6 7 8 9; do
  just replicate permutation --seed $s
  just replicate sampling --seed $s
done
```

**4. Analysis.**

```
just analysis    # readings.csv, runs.csv, truth.csv, summary.csv, guard.csv
just bootstrap   # bootstrap.csv; several hours
```

**5. Permutation importance with 50 repeats** (under an hour).

```
just repeats
```

It recomputes the permutation importance at the minimum and at the last point for the 14 tabular pairs, after checking that it reproduces the saved 5-repeat vectors exactly, and then builds the reduced-run tables.

**6. Reduced-run tables.** The thesis also reads the permutation importance at the point before the minimum and for a run trained for two thirds of its budget. These need two more series and three tables:

```
uv run python -m eim.experiments.repeats all runs/analysis/permutation-repeats-50-previous --previous
uv run python -m eim.experiments.repeats all runs/analysis/permutation-repeats-50-two-thirds --share 2/3 --source runs/analysis/permutation-repeats-50

uv run python -m eim.experiments.repeats_tables runs/analysis/permutation-repeats-50-readings
uv run python -m eim.experiments.repeats_tables runs/analysis/permutation-repeats-50-previous-readings \
    --previous-source runs/analysis/permutation-repeats-50-previous
uv run python -m eim.experiments.repeats_tables runs/analysis/permutation-repeats-50-two-thirds-readings \
    --share 2/3 --source runs/analysis/permutation-repeats-50-two-thirds
```

The directory names are those of `data/analysis`, which the generators read. `just repeats` writes its tables to `permutation-repeats` instead, so it does not overwrite the `-readings` directories of a release archive.

**7. Logit scale.** Tests whether the growth of the permutation importance after the minimum follows the growth of the output scale. It runs the MLP and XGBoost in separate processes and writes `runs/analysis/logit-scale/`.

```
just logit-scale
```

**8. Compact data.** `eim.release compact SRC DEST` builds `data/` from a tree laid out as

```
SRC/runs/full/<pair>/seed-<n>/
SRC/runs/pilot/
SRC/analysis/full/
SRC/analysis/permutation-repeats-50{,-previous,-two-thirds}[-readings]/
SRC/preliminary/pilot/outputs/
```

The analysis tables may also be under `SRC/runs/analysis`, where the recipes write them, so after training the repository itself can be `SRC`. The records of the pilot study in `preliminary/` are not produced here; the copy in `data/` serves.

```
uv run python -m eim.release compact . /tmp/new-data --preliminary data/preliminary/pilot
```

Applied to the original source tree, this rebuilds `data/` with an identical `MANIFEST.sha256`. `just release SRC OUT` packs the release archives from the same layout.

**9. Figures.** Run `just reproduce` with `EIM_DATA=/tmp/new-data`.
