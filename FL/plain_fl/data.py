"""UCI Default of Credit Card Clients: loading, preprocessing and client partitioning.

Preprocessing (same in all methods):
  * drop the ID column, 23 features (SEX, EDUCATION, MARRIAGE kept as numeric)
  * stratified 24,000 / 6,000 train/test split, seed 42
  * standardize with the training mean / std, clip to [-5, 5]
  * append a constant 1 column for the bias  ->  d = 24
"""
import os

import numpy as np

import config

# pandas / sklearn are imported inside the functions that need them, so client processes
# (which only read the preprocessed cache) stay small.


def _load_raw():
    import pandas as pd
    # header=1: the first row of the UCI sheet is a group header (X1..X23, Y)
    df = pd.read_excel(config.XLS_PATH, header=1)
    df = df.drop(columns=["ID"])
    y = df.pop("default payment next month").to_numpy(dtype=np.int64)
    X = df.to_numpy(dtype=np.float64)
    assert X.shape == (30000, 23), X.shape
    return X, y


def prepare(force=False):
    """Build (once) and cache the preprocessed train/test arrays."""
    if os.path.exists(config.CACHE_PATH) and not force:
        return
    from sklearn.model_selection import train_test_split
    X, y = _load_raw()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SPLIT_SEED)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = np.clip((Xtr - mu) / sd, -config.CLIP_RANGE, config.CLIP_RANGE)
    Xte = np.clip((Xte - mu) / sd, -config.CLIP_RANGE, config.CLIP_RANGE)
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    np.savez(config.CACHE_PATH, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, mu=mu, sd=sd)


def load():
    prepare()
    z = np.load(config.CACHE_PATH)
    return z["Xtr"], z["ytr"], z["Xte"], z["yte"]


def split_indices(y, n_clients, seed=config.PARTITION_SEED):
    """N equal, stratified, IID parts of the given label vector (row indices)."""
    from sklearn.model_selection import StratifiedKFold
    skf =StratifiedKFold(n_splits=n_clients, shuffle=True, random_state=seed)
    return [np.sort(test_idx) for _, test_idx in skf.split(np.zeros(len(y)), y)]


def holdout_split(Xtr, ytr):
    """Validation hold-out inside the training set, used only by tune.py."""
    from sklearn.model_selection import train_test_split
    idx =np.arange(len(ytr))
    fit_idx, val_idx = train_test_split(
        idx, test_size=0.2, stratify=ytr, random_state=config.SPLIT_SEED)
    return np.sort(fit_idx), np.sort(val_idx)


def client_partition(n_clients, client_id):
    """Return (X_i, y_i) of client `client_id` (0-based) for a run with n_clients."""
    Xtr, ytr, _, _ = load()
    parts = split_indices(ytr, n_clients)
    idx = parts[client_id]
    return Xtr[idx], ytr[idx]


if __name__ == "__main__":
    prepare(force=True)
    Xtr, ytr, Xte, yte = load()
    print("train", Xtr.shape, "defaults", int(ytr.sum()))
    print("test ", Xte.shape, "defaults", int(yte.sum()))
    for n in config.CLIENT_COUNTS:
        parts = split_indices(ytr, n)
        sizes = [len(p) for p in parts]
        pos = [int(ytr[p].sum()) for p in parts]
        print(f"N={n:2d} rows/client={sizes[0]} (min {min(sizes)}, max {max(sizes)}) "
              f"defaults/client~{np.mean(pos):.0f}")
