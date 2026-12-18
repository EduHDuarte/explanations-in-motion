# Files

## Modules

`src/eim/experiments/` trains the models, explains them along the training and reads the result. Modules with a command line run as `uv run python -m eim.experiments.<module>` and answer `--help`.

| Module | What it does |
|---|---|
| `data` | The datasets and their preprocessing: 20% holdout drawn by the seed, numeric columns standardized with the training statistics, Adult one-hot encoded; sparse parity (43 bits, 3 of them signal) is generated |
| `mlp` | scikit-learn's default `MLPClassifier`/`MLPRegressor` (1.9.1) in PyTorch, one hidden layer of 100 units, without early stopping, so the run lasts a fixed budget |
| `boosting` | XGBoost training with the per-round loss, and TreeSHAP; training point `t` is the model made of the first `t` trees |
| `parity` | The network for sparse parity: 43-200-200-2, AdamW, 6,000 epochs |
| `agnostic` | KernelSHAP, LIME, occlusion and permutation importance, which need only a prediction function |
| `gradients` | The captum methods for torch models: saliency, integrated gradients, input x gradient, SmoothGrad, DeepLIFT-SHAP |
| `experiment` | What every run shares: the random streams (one per purpose, children of `SeedSequence(seed)`), the explained rows (up to 100 holdout rows) and the explanation parameters |
| `grid` | Which training points are explained: all up to 5% of the budget, about 100 evenly spaced after that, and the point of least holdout loss |
| `metrics` | The four distances and the three references, applied to the global vector of a method |
| `pilot` | Budget pilot (`just train-pilot`, `just pilot-report`) |
| `explore` | Loss-only screening of candidate OpenML datasets; the study's datasets came from it |
| `run` | Trains and explains every pair (`all`, `one`), the noise-floor replicates (`replicate`), the time estimate (`cost`) |
| `analysis` | `table` (readings), `guard` (holdout performance against a simple reference) and `bootstrap` (percentile bands over the explained rows) |
| `repeats`, `repeats_tables` | Permutation importance with 50 repeats and the readings tables built from it |
| `logit_scale` | Permutation importance recomputed with cross-entropy and with accuracy, with the output scale |
| `paths` | Where things are read and written |

`src/eim/thesis/` has the generators of the figures and tables ([artifacts.md](artifacts.md)), `eim.release` builds and checks `data/` and the release archives, and `eim.smoke` is the Iris check.

torch and xgboost each load their own `libomp`, and on macOS a process that uses both crashes. `mlp`, `gradients` and `parity` are therefore never imported in a process that imports `boosting`. Commands that handle both models start one subprocess per pair, and `just test` runs three pytest sessions (shared modules, `torch_tests`, `xgb_tests`) that should not be merged.

## Paths

| What | Default | Override |
|---|---|---|
| runs | `runs/` (git-ignored) | `EIM_RUNS` |
| analysis tables | `<runs>/analysis` | `EIM_ANALYSIS` |
| compact data read by the generators | `data/` | `EIM_DATA` |
| Adult download | `~/.cache/explanations-in-motion` | `EIM_CACHE` |

The variables are read when a module is imported, and a relative path is resolved against the current directory, so run from the repository root. Under `runs/` are `pilot/`, `full/<dataset>-<model>/seed-<n>/` and `analysis/{full,permutation-repeats-50,permutation-repeats,logit-scale}/`. The release archives unpack into this layout.

## A run

`runs/full/<dataset>-<model>/seed-<n>/` holds, for `P` saved points, `R` explained rows (at most 100) and `A` original attributes (a one-hot block counts as one):

| File | Content |
|---|---|
| `history.json` | Parallel lists with one entry per epoch or round up to the budget: `points`, `train` and `holdout` (loss), `holdout_acc` for classification, `best_epoch` for the MLP |
| `meta.json` | `model`, `dataset`, `seed`, `task`, `budget`, `min_point` (least holdout loss), `n_points`, `names`, `jaccard_k`, `y_explain`, `explain_params`, `threads`, `noise_seed`, `seconds`, `commit`, library versions |
| `explanations.npz` | `points` `(P,)` and one array per method. Local methods have shape `(P, R, A)`: `saliency`, `integrated_gradients`, `input_x_gradient`, `smoothgrad`, `deeplift_shap` (MLP), `tree_shap` (XGBoost), `kernel_shap`, `lime`, `occlusion` (both). `permutation` is global, `(P, A)`. Gradient methods and TreeSHAP are float32, the rest float64 |
| `noise.npz` | The sampling methods again at the last point, with seed `seed + 10000` |
| `permutation_replicate.npz`, `sampling_replicate.npz` | The replicated methods (shapes as above), `points`, and `seed` (`seed + 20000`) |
| `checkpoints/mlp-<epoch>.pt`, `mlp-best.pt` | MLP state at each saved epoch and at the epoch of least holdout loss |
| `model.json` | The XGBoost booster |

For a multiclass dataset the attribution is of the centered logit of each row's true class, so there is no class axis. The MLP's `points` start at 0 (the untrained model) and XGBoost's at 1. The `commit` field names a commit of the development repository, which is not published, so the hash does not resolve here; a run trained with this repository records its own commit.

The 50-repeat files, `permutation-repeats-50*/<pair>/seed-<n>.npz`, hold `main_min`, `main_final`, `rep_min`, `rep_final` (each `(A,)`; the run's own seed and the replicate's), `n_repeats`, `reproduced_5`, `min_point`, `seconds`, `check_seconds` and `commit`. The `-previous` series has `main_previous`, `rep_previous` and `previous_point` instead, and the `-two-thirds` series (`--share 2/3`) is keyed like the first.

## `data/`

`data/` is what the figures, tables and checks need, about 90 MB in git; `data/MANIFEST.sha256` lists the hash of every other file. The complete saved runs are 3.3 GB and are published as release archives.

```
data/runs/full/<pair>/seed-<n>/                   150 compact runs
data/runs/pilot/                                  budget pilot (seed 0)
data/analysis/full/                               readings, runs, truth, summary, guard, bootstrap
data/analysis/permutation-repeats-50{,-previous,-two-thirds}/
data/analysis/permutation-repeats-50{,-previous,-two-thirds}-readings/
data/preliminary/pilot/outputs/                   the ten runs of the pilot study that its figure reads
```

The pairs are the two models on the seven tabular datasets plus `sparse_parity-mlp`. California, which I screened and dropped, has rows in `analysis/full` only.

A compact run has the files and keys of a full run, except that:

- every local array, shape `(P, R, A)`, is replaced by its global vector `np.abs(x).mean(axis=1)`, shape `(P, A)`, in the same dtype;
- the other arrays are kept as they are;
- `noise.npz`, `checkpoints/` and `model.json` are dropped;
- `y_explain` is removed from `meta.json`.

`eim.experiments.metrics.global_vectors` passes a 2-D array through and averages a 3-D one, so the analysis and the generators read compact and full runs alike. `tests/test_release_equivalence.py` checks, when the full runs are present, that the compact vectors equal those of the full runs bit for bit.

In `analysis/full`, `readings.csv` has one row per run, method, measure, reference and milestone, with the distance, the distance in noise floors, the tolerance needed and the fraction of the change completed. `runs.csv` has the points of the milestones, `truth.csv` the share of importance in the informative attributes of the synthetic set and sparse parity, and `guard.csv` the holdout score at the minimum against a simple reference. `bootstrap.csv` has 2.5 and 97.5 percentiles over 1,000 resamples of the explained rows. An empty value means the quantity is undefined, for instance a milestone that did not fire within the budget or a method without a noise floor.

In the `-readings` directories, `n5/` and `n50/` each hold reduced runs (`permutation` and `points` at two points, three in the `-previous` set) and, except for the two-thirds set, `analysis/readings.csv` and `runs.csv`. `just verify-repeats` rebuilds them. The two-thirds set is byte for byte identical. In the other two, the reduced runs are identical and the tables have the same values, but the saved ones sort the pairs alphabetically and carry two extra empty columns (`seed_scale`, `in_seed_scale`); the generators do not depend on either.

## Puma32H

Puma32H is not redistributed. In a full MLP run, `x = input_x_gradient / saliency` gives back the explained rows, and `meta.json` has their targets. The two Puma32H archives therefore hold every local array as its global vector (including those of `noise.npz`) and no `y_explain`. The trained models stay.

## Release archives

`just release SRC OUT` writes, outside git, one `.tar.gz` per pair (15), `pilot.tar.gz`, `analysis.tar.gz` (the analysis tables, the 50-repeat directories and `logit-scale`), `SHA256SUMS` and a `README.txt`. California and the logs are left out. The archives total about 2 GB, and the largest, `sparse_parity-mlp`, is about 520 MB. They are written without timestamps, so the same input gives the same bytes.

`just unpack ARCHIVES` checks `SHA256SUMS` and extracts into `runs/`. It refuses to extract anything if an archive is missing from the sums or does not match, if a member is a link or has an absolute path or `..`, or if a file already exists (unless `--force`). By hand: `sha256sum -c SHA256SUMS`, then `tar -xzf FILE -C runs` for each archive.

`eim.release` also has `compact`, `verify` and `compare SAVED REBUILT`. `compare` exits 1 if a file differs or is in only one tree; `--ignore NAME` skips a saved file that is not rebuilt.
