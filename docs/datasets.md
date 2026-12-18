# Datasets

Sizes are those of the thesis table "Datasets" (`tests/expected/tables/datasets.tex`); loaders are in `src/eim/experiments/data.py`. Sources and licenses follow the thesis appendix "Dataset Details". Both models run on each tabular dataset; sparse parity has its own network and only the MLP.

| Dataset | Source | Rows (train / holdout) | Inputs | Task | License |
|---|---|---|---|---|---|
| Iris | scikit-learn `load_iris` (Fisher's copy; differs from the UCI copy in two rows) | 150 (120 / 30) | 4 | 3 classes | CC BY 4.0 (UCI) |
| Vehicle | OpenML 54, `fetch_openml(data_id=54)` | 846 (676 / 170) | 18 | 4 classes | OpenML "Public"; CC BY 4.0 (UCI) |
| Breast Cancer | scikit-learn `load_breast_cancer` | 569 (455 / 114) | 30 | 2 classes | CC BY 4.0 (UCI) |
| Spambase | OpenML 44, `fetch_openml(data_id=44)` | 4,601 (3,680 / 921) | 57 | 2 classes | OpenML "Public"; CC BY 4.0 (UCI) |
| Synthetic | `sklearn.datasets.make_classification`; `random_state` is the run's seed, so the data change with the seed; the first 5 of 20 columns are informative | 8,000 (6,400 / 1,600) | 20 | 2 classes | generated |
| Adult | `adult.data` from [UCI](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data); the test file is not used; categorical columns one-hot encoded | 32,561 (26,048 / 6,513) | 14 attributes, 108 inputs (107 on two of the ten seeds) | 2 classes | CC BY 4.0 (UCI) |
| Puma32H | OpenML 308, `fetch_openml(data_id=308)`; DELVE robot-arm simulations | 8,192 (6,553 / 1,639) | 32 | regression | see below |
| Sparse parity | generated from the seed: 2,000 rows of 43 random bits, the label is the parity of 3 of them; split in halves | 2,000 (1,000 / 1,000) | 43 | 2 classes | generated |

I chose the seven tabular datasets so that the validation loss has a minimum before the end of the training budget.

## Puma32H

OpenML lists the license as "Public", but its description gives the source as unknown and names no license or citation. The DELVE description links a copyright page that permits use, copying, modification and distribution for non-commercial purposes only, and speaks of software and its documentation, not explicitly of data. I use Puma32H for non-commercial research and do not redistribute it, so `data/` and the release archives hold no rows of it. The two Puma32H archives keep the trained models and only the global vectors of the explanations ([files.md](files.md#puma32h)).

## Downloads

Vehicle, Spambase and Puma32H come through `fetch_openml` and are cached in scikit-learn's data home (`~/scikit_learn_data`). Adult is downloaded with `urllib` into `~/.cache/explanations-in-motion` (`EIM_CACHE`). Iris, Breast Cancer, Synthetic and sparse parity need no download. Reading `data/` never needs the network; training, `just analysis` (for the guard), the 50-repeat step and the logit scale need it on first use.

The code also has a loader for California Housing (20,640 rows, 8 attributes), which the thesis does not use, and `explore` lists candidate datasets I screened and dropped. Their licenses are not covered here.
