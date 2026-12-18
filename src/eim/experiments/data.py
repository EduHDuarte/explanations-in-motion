"""The data sets (seven tabular ones, California housing, sparse parity) and
their preprocessing.

Every loader returns (x, y, names, categorical, task). prepare is the same for
all tabular sets: a 20 % holdout (stratified for classification); numeric
columns and the regression target standardized with the training mean and
deviation; categorical columns one-hot encoded; columns constant on the
training rows dropped. Besides the model input x, each set keeps a column view
z with one column per original attribute, so that explanations can treat a
one-hot block as one attribute. Sparse parity has its own split
(prepare_parity).
"""

import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

from eim.experiments.experiment import stream_seed
from eim.experiments.paths import cache_dir

HOLDOUT = 0.2
CACHE = cache_dir()

ADULT_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
# Column names and order of adult.names in the UCI repository.
ADULT_NAMES = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]
ADULT_CATEGORICAL = [1, 3, 5, 6, 7, 8, 9, 13]


def _sklearn(loader: Callable, task: str, seed: int):
    data = loader()
    return data.data, data.target, list(data.feature_names), [], task


def load_iris(seed: int):
    return _sklearn(datasets.load_iris, "multiclass", seed)


def load_breast_cancer(seed: int):
    return _sklearn(datasets.load_breast_cancer, "binary", seed)


def _openml(data_id: int, numeric_target: bool = False):
    """An OpenML data set, its labels coded 0..k-1 in sorted order (or its
    numeric target as is). Returns x, y, the attribute names and the indices of
    the categorical attributes; x is float64 unless there are categorical ones,
    and then an object array with their values as strings. The pandas parser of
    scikit-learn fails on some OpenML ARFF files (blood-transfusion,
    scikit-learn 1.9.1), so the liac-arff parser is used for all."""
    data = datasets.fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    frame = data.data
    categorical = [
        j for j, c in enumerate(frame.columns) if str(frame[c].dtype) == "category"
    ]
    if categorical:
        x = np.empty(frame.shape, dtype=object)
        for j, c in enumerate(frame.columns):
            x[:, j] = (
                frame[c].astype(str).to_numpy()
                if j in categorical
                else frame[c].to_numpy(dtype=np.float64)
            )
    else:
        x = frame.to_numpy(dtype=np.float64)
    if numeric_target:
        y = data.target.to_numpy(dtype=np.float64)
    else:
        y = np.unique(data.target.astype(str), return_inverse=True)[1]
    return x, y, list(frame.columns), categorical


def load_vehicle(seed: int):
    """Statlog (Vehicle Silhouettes) from OpenML (id 54): 846 rows, 18 numeric
    attributes, 4 classes."""
    x, y, names, categorical = _openml(54)
    return x, y, names, categorical, "multiclass"


def load_spambase(seed: int):
    """Spambase from OpenML (id 44): 4,601 rows, 57 numeric attributes; the
    target is 1 for spam."""
    x, y, names, categorical = _openml(44)
    return x, y, names, categorical, "binary"


def load_synthetic(seed: int):
    """make_classification with 5 informative attributes in the first columns
    (shuffle=False); every argument is stated because an unstated default can
    change between versions. The run seed is the random_state, so the data
    change with the seed."""
    x, y = datasets.make_classification(
        n_samples=8000,
        n_features=20,
        n_informative=5,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        flip_y=0.01,
        class_sep=1.0,
        hypercube=True,
        shift=0.0,
        scale=1.0,
        weights=None,
        shuffle=False,
        random_state=seed,
    )
    return x, y, [f"f{i:02d}" for i in range(20)], [], "binary"


def load_adult(seed: int, cache: Path = CACHE):
    """adult.data of the UCI repository (32,561 rows), downloaded once into
    cache; the target is 1 for ">50K"."""
    path = cache / "adult.data"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        # Written aside and renamed, so a parallel run never reads half a file.
        tmp = path.with_name(f"adult.data.{os.getpid()}")
        with urllib.request.urlopen(ADULT_URL, timeout=60) as r:
            tmp.write_bytes(r.read())
        os.replace(tmp, path)
    rows = [
        [v.strip() for v in line.split(",")]
        for line in path.read_text().splitlines()
        if line
    ]
    data = np.array(rows, dtype=object)
    y = (data[:, 14] == ">50K").astype(np.int64)
    return data[:, :14], y, list(ADULT_NAMES), ADULT_CATEGORICAL, "binary"


def load_puma32h(seed: int):
    """puma32H from OpenML (id 308): 8,192 rows, 32 numeric attributes, the
    angular acceleration of a link of a simulated Puma 560 robot arm (DELVE),
    standardized in prepare."""
    x, y, names, categorical = _openml(308, numeric_target=True)
    return x, y, names, categorical, "regression"


def load_california(seed: int):
    """fetch_california_housing: 20,640 rows, 8 numeric attributes, the target
    in units of 100,000 dollars (standardized in prepare)."""
    data = datasets.fetch_california_housing()
    return data.data, data.target, list(data.feature_names), [], "regression"


# Sparse parity as in the grokking setup; its data seed is 1000 times the run
# seed.
PARITY_ROWS = 2000
PARITY_SIGNAL = 3
PARITY_NOISE = 40
PARITY_SEED_STRIDE = 1000


def load_sparse_parity(seed: int):
    """2,000 rows of 43 random bits, labelled by the parity of the first 3 (the
    signal bits), so no single bit is correlated with the label. The task is
    multiclass because the network has two softmax outputs."""
    n_bits = PARITY_SIGNAL + PARITY_NOISE
    bits = np.random.default_rng(PARITY_SEED_STRIDE * seed).integers(
        0, 2, size=(PARITY_ROWS, n_bits)
    )
    y = bits[:, :PARITY_SIGNAL].sum(axis=1) % 2
    return bits, y, [f"f{i:02d}" for i in range(n_bits)], [], "multiclass"


def prepare_parity(x: np.ndarray, y: np.ndarray, seed: int) -> dict:
    """Half the rows held out, stratified, with the data seed. The bits stay
    0/1, not standardized: the grokking was seen on raw bits, and standardizing
    would change the input scale and, with the weight decay, could change the
    dynamics."""
    train_rows, holdout_rows = train_test_split(
        np.arange(len(y)),
        test_size=0.5,
        stratify=y,
        random_state=PARITY_SEED_STRIDE * seed,
    )
    xs, ys = x.astype(np.float32), y.astype(np.int64)
    n = x.shape[1]
    return {
        "x_train": xs[train_rows],
        "y_train": ys[train_rows],
        "x_holdout": xs[holdout_rows],
        "y_holdout": ys[holdout_rows],
        "z_train": xs[train_rows].astype(np.float64),
        "z_holdout": xs[holdout_rows].astype(np.float64),
        "encoder": Encoder(n, [[j] for j in range(n)], {}),
        "train_rows": train_rows,
        "holdout_rows": holdout_rows,
        "kept": list(range(n)),
    }


LOADERS = {
    "iris": load_iris,
    "vehicle": load_vehicle,
    "breast_cancer": load_breast_cancer,
    "spambase": load_spambase,
    "synthetic": load_synthetic,
    "adult": load_adult,
    "puma32h": load_puma32h,
    "california": load_california,
}

# Every data set a run takes.
DATASETS = (*LOADERS, "sparse_parity")


@dataclass(frozen=True)
class Encoder:
    """Maps the column view z, one column per original attribute (the value of
    a numeric one, the level index of a categorical one), to the model input x,
    where each categorical attribute is a block of one-hot columns."""

    n_inputs: int
    groups: list[list[int]]  # per z column, its x columns
    levels: dict[int, np.ndarray]  # per categorical z column: level -> x column

    @property
    def categorical(self) -> list[int]:
        return sorted(self.levels)

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z)
        x = np.zeros((len(z), self.n_inputs), dtype=np.float32)
        for j, g in enumerate(self.groups):
            if j in self.levels:
                cols = self.levels[j][z[:, j].astype(int)]
                rows = np.flatnonzero(cols >= 0)
                x[rows, cols[rows]] = 1.0
            else:
                x[:, g[0]] = z[:, j]
        return x


def prepare(
    x: np.ndarray, y: np.ndarray, categorical: list[int], task: str, seed: int
) -> dict:
    """Split; standardize the numeric attributes with the training rows only;
    one-hot encode the categorical ones, every level kept and 0/1 columns not
    standardized, with the levels taken from all rows; and drop the columns
    constant on the training rows (a level absent from them, too). A regression
    target is standardized with the training rows. Returns the model input x
    (float32), the column view z and the encoder from z to x."""
    rows = np.arange(len(y))
    train_rows, holdout_rows = train_test_split(
        rows,
        test_size=HOLDOUT,
        stratify=None if task == "regression" else y,
        random_state=stream_seed("split", seed) % 2**32,
    )
    blocks, z_cols, groups, levels, kept = [], [], [], {}, []
    n_inputs = 0
    for j in range(x.shape[1]):
        if j in categorical:
            order = {v: i for i, v in enumerate(sorted(set(x[:, j])))}
            idx = np.array([order[v] for v in x[:, j]])
            one_hot = (idx[:, None] == np.arange(len(order))).astype(np.float64)
            present = one_hot[train_rows].std(axis=0) > 0
            if not present.any():
                continue
            k = int(present.sum())
            level_col = np.full(len(order), -1)
            level_col[present] = n_inputs + np.arange(k)
            levels[len(groups)] = level_col
            blocks.append(one_hot[:, present])
            z_cols.append(idx.astype(np.float64))
        else:
            v = x[:, j].astype(np.float64)
            sd = v[train_rows].std()
            if not sd > 0:
                continue
            k = 1
            v = (v - v[train_rows].mean()) / sd
            blocks.append(v[:, None])
            z_cols.append(v)
        groups.append(list(range(n_inputs, n_inputs + k)))
        n_inputs += k
        kept.append(j)
    xs = np.hstack(blocks).astype(np.float32)
    z = np.column_stack(z_cols)
    if task == "regression":
        y_mean, y_sd = y[train_rows].mean(), y[train_rows].std()
        ys = ((y - y_mean) / y_sd).astype(np.float32)
    else:
        ys = y.astype(np.int64)
    return {
        "x_train": xs[train_rows],
        "y_train": ys[train_rows],
        "x_holdout": xs[holdout_rows],
        "y_holdout": ys[holdout_rows],
        "z_train": z[train_rows],
        "z_holdout": z[holdout_rows],
        "encoder": Encoder(n_inputs, groups, levels),
        "train_rows": train_rows,
        "holdout_rows": holdout_rows,
        "kept": kept,
    }


def load(name: str, seed: int) -> dict:
    """A data set prepared for one run seed, with its names, task and number
    of classes."""
    if name == "sparse_parity":
        x, y, names, categorical, task = load_sparse_parity(seed)
        d = prepare_parity(x, y, seed)
    else:
        x, y, names, categorical, task = LOADERS[name](seed)
        d = prepare(x, y, categorical, task, seed)
    d["names"] = [names[j] for j in d["kept"]]
    d["task"] = task
    d["n_classes"] = None if task == "regression" else len(np.unique(y))
    return d
