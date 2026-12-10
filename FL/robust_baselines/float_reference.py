"""Floating-point references for the fixed-point protocol (N = 50, all honest, 10 seeds).

The verified model is the fixed-point training of plain FL (cubic sigmoid, floor rescaling). To show
what this arithmetic costs, the same training is repeated in floating point:
  centralized    logistic regression on all training rows (scikit-learn, L2 penalty C = 1e4)
  float_exact    FedAvg with the same split, batches, J, B, learning-rate schedule, clip and stopping
                 rule, in float64 with the exact logistic sigmoid
  float_cubic    the same with the cubic sigmoid of the protocol
  fixed (ref)    the fixed-point training of plain FL = zk-STARK FL (from fl_core)

    python float_reference.py      ->  results/float_reference.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import json  # noqa: E402

import numpy as np  # noqa: E402

import run_robust as rr  # noqa: E402  (puts FL/plain_fl on sys.path)
import config  # noqa: E402
import data  # noqa: E402
import fl_core  # noqa: E402

OUT = os.path.join(HERE, "results", "float_reference.json")


def cubic(z):
    """The cubic sigmoid of the protocol, in floating point."""
    return config.SIG_C0 + config.SIG_C1 * z - config.SIG_C3 * z ** 3


def local_train_float(w, X, y, p, seed, client, rnd, sig):
    """fl_core.local_train in float64: same batches, schedule and max-norm clip."""
    eta = config.eta_at(p, rnd)
    w = w.copy()
    for j in range(p["J"]):
        b = fl_core.batch_indices(len(y), p["BATCH"], seed, client, rnd, j)
        Xb, yb = X[b], y[b]
        g = Xb.T @ (sig(Xb @ w) - yb) / p["BATCH"]
        gi = np.abs(g).max()
        c = 1.0 if gi <= p["TAU"] else p["TAU"] / gi
        w = w - eta * c * g
    return w


def run_float(seed, sig):
    p = config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, rr.N)
    sizes = np.array([len(q) for q in parts], dtype=float)
    w = np.zeros(Xtr.shape[1])
    for t in range(p["T_MAX"]):
        W = np.array([local_train_float(w, Xtr[q], ytr[q], p, seed, c, t, sig) for c, q in enumerate(parts)])
        w_new = (sizes[:, None] * W).sum(0) / sizes.sum()
        delta = float(np.linalg.norm(w_new - w))
        w = w_new
        if delta <= p["EPS"]:
            break
    return dict(fl_core.evaluate(w, Xte, yte), rounds=t + 1, converged=delta <= p["EPS"])


def main():
    data.prepare()
    Xtr, ytr, Xte, yte = data.load()
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e4, max_iter=5000, fit_intercept=False).fit(Xtr, ytr)
    out = {"centralized": fl_core.evaluate(lr.coef_[0], Xte, yte)}
    exact = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))  # noqa: E731
    for name, sig in (("float_exact", exact), ("float_cubic", cubic)):
        rs = [run_float(s, sig) for s in rr.SEEDS]
        out[name] = {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))]
                     for k in ("auc", "f1", "acc", "rounds")}
        out[name]["converged"] = sum(bool(r["converged"]) for r in rs)
    robust = json.load(open(os.path.join(HERE, "results", "robust_summary.json")))
    out["fixed_point_protocol"] = robust["honest_seed"]
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
