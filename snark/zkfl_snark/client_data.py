"""Client-side data access without pandas / sklearn (keeps each client process small).

The launcher writes every client's quantized partition once to a .npz file; batches are
selected with the same seeded generator as plain FL (fl_core.batch_indices).
"""
import numpy as np


def batch_indices(n_i, batch, seed, client, rnd, step):
    """Identical to fl_core.batch_indices: keyed by (seed, client, round, step)."""
    rng = np.random.default_rng([seed, client, rnd, step])
    return rng.choice(n_i, size=batch, replace=False)


def batches_for(Xq, y, p, seed, client, rnd):
    """The J batches of one client in one round, as plain int lists for the circuit."""
    out = []
    for j in range(p["J"]):
        b = batch_indices(len(y), p["BATCH"], seed, client, rnd, j)
        out.append((Xq[b].tolist(), [int(v) for v in y[b]]))
    return out


def write_partitions(path, n_clients):
    import plainfl  # noqa: F401
    import data
    import fixedpoint as fp
    Xtr, ytr, _, _ = data.load()
    arrays = {}
    for i, idx in enumerate(data.split_indices(ytr, n_clients)):
        arrays[f"X{i}"] = fp.to_fp(Xtr[idx])
        arrays[f"y{i}"] = ytr[idx].astype(np.int64)
    np.savez(path, **arrays)


def load_partition(path, client):
    z = np.load(path)
    return z[f"X{client}"], z[f"y{client}"]
