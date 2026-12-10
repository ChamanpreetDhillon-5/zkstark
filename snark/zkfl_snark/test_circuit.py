"""C_train must reproduce plain-FL local training bit for bit, and reject a wrong output."""
import time

import numpy as np

import plainfl  # noqa: F401
import config
import data
import fixedpoint as fp
import fl_core
from circuit import build, setup_system
from client_data import batches_for
from r1cs import Builder


def main():
    p = config.load_params()
    t = time.perf_counter()
    cs = setup_system()
    nv = len(cs.vals)
    print(f"setup structure: {cs.n_constraints} constraints, {nv} variables "
          f"({cs.n_public} public), {time.perf_counter() - t:.2f} s")

    Xtr, ytr, _, _ = data.load()
    parts = data.split_indices(ytr, 20)
    rng = np.random.default_rng(0)
    for trial in range(3):
        i = int(rng.integers(20))
        rnd = int(rng.integers(10))
        Xq = fp.to_fp(Xtr[parts[i]])
        y = ytr[parts[i]]
        w = rng.integers(-40000, 40000, size=config.D).astype(np.int64)
        expect = fl_core.local_train(w, Xq, y, p, 0, i, rnd)
        cs = Builder("prove")
        t = time.perf_counter()
        out = build(cs, w.tolist(), expect.tolist(), len(y), fp.eta_fp(p, rnd),
                    batches_for(Xq, y, p, 0, i, rnd))
        assert out == expect.tolist(), "circuit output differs from fl_core"
        assert cs.n_constraints == setup_system().n_constraints and len(cs.vals) == nv
        print(f"client {i} round {rnd}: circuit == fl_core.local_train  "
              f"(witness {time.perf_counter() - t:.2f} s)")

    bad = expect.copy()
    bad[0] += 1
    try:
        build(Builder("prove"), w.tolist(), bad.tolist(), len(y), fp.eta_fp(p, rnd),
              batches_for(Xq, y, p, 0, i, rnd))
        raise SystemExit("ERROR: wrong output accepted")
    except AssertionError as e:
        print("wrong w_i(t+1) rejected:", str(e)[:60])


if __name__ == "__main__":
    main()
