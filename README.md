# Explanations in motion

Code and data for my undergraduate thesis at UFRGS (2026), *Evaluating the
Evolution of Post-hoc Interpretability Explanations During the Training Process
of Machine Learning Models*, advised by Prof. Bruno Iochins Grisci.

The thesis asks whether a model's explanation stops changing before its
validation loss does. I train an MLP and XGBoost on seven tabular datasets
(10 seeds each) and compare the permutation importance at the minimum of the
validation loss with the final one. The answer depends on what "stopped" means:
against the explainer's own noise, it hasn't (all 14 dataset–model pairs, with
50 permutation repeats); within a tolerance of a few degrees, it has in some
pairs (5 of 14 within 2°).

## Reproducing the figures and tables

You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

    uv sync
    just reproduce   # writes the thesis figures and tables to outputs/
    just verify      # checks them against the thesis files, byte for byte

This takes about 15 seconds and trains nothing. It reads `data/`, a compact
copy of the saved runs (training histories and global attribution vectors).

## Going further

- `just smoke` retrains Iris with both models (about 2 minutes) and checks that
  the result matches the saved runs.
- The full runs (local attributions and checkpoints, about 2 GB) are attached
  to the [releases](https://github.com/EduHDuarte/explanations-in-motion/releases);
  `just unpack <dir>` puts them in place.
- `just train` reruns the whole study (about 16 hours in one process).

[docs/reproduce.md](docs/reproduce.md) goes through every step. Everything was
run on macOS (Apple silicon) with the versions pinned in `uv.lock`; elsewhere,
floating-point differences may break the byte-for-byte check.

A few things worth knowing: Puma32H is not redistributed (its archives keep only
global vectors), and torch and xgboost run in separate processes because their
libomp builds clash on macOS.

## License

Code under MIT; data under CC BY 4.0. The Iris photograph and the figure that
uses it are CC BY-SA 4.0; the Latin Modern fonts are under the GUST Font License.

## Citation

See [CITATION.cff](CITATION.cff).
