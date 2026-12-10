"""How much does an update leak about the rows it was trained on? (leakage of zk-STARK FL, Section on
zero knowledge: the proofs hide the rows, the update itself is visible to the server.)

The attacker is the server. For client i in round t it knows w(t), the update w_i(t+1), the public
batch positions S_i(t), the learning rate and the clip bound; it does not know the rows. It searches
for rows (x, y) whose clipped fixed-point training reproduces the update (gradient matching, as in
Zhu et al.'s DLG), here with L-BFGS-B on the J = 2 steps of the protocol in floating point.

  B = 1, J = 1    the single-row update of logistic regression gives the row exactly:
                  Delta w = -eta c (sigma(<w, x>) - y) x, and the bias feature is 1, so x = Delta w / Delta w_bias
  B = 32, J = 2   the setting of the paper: 64 unknown rows of 23 features against 24 observed numbers

Reported for every (client, round): the relative residual of the reconstruction, the row similarity
(mean over the true rows of the best cosine similarity with a reconstructed row, features only) for
the reconstruction and for a baseline of 64 rows drawn from the test set (what the attacker knows a
priori), and the error of the inferred number of label-1 rows.

    python gradient_inversion.py      ->  results/gradient_inversion.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import json  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import run_robust as rr  # noqa: E402  (puts FL/plain_fl on sys.path)
import config  # noqa: E402
import data  # noqa: E402
import fl_core  # noqa: E402

OUT = os.path.join(HERE, "results", "gradient_inversion.json")
CLIENTS = [0, 7, 19, 33, 46]
ROUNDS = [0, 6]
RESTARTS = 3
SEED = 0


def cubic(z):
    return config.SIG_C0 + config.SIG_C1 * z - config.SIG_C3 * z ** 3


def float_update(w0, X, y, eta, tau, J, B):
    """The J clipped steps of local training in floating point (bias column included in X)."""
    w = w0.copy()
    for j in range(J):
        Xb, yb = X[j * B:(j + 1) * B], y[j * B:(j + 1) * B]
        g = Xb.T @ (cubic(Xb @ w) - yb) / B
        gi = np.abs(g).max()
        w = w - eta * (1.0 if gi <= tau else tau / gi) * g
    return w - w0


def row_similarity(X_true, X_rec):
    """Mean over the true rows of the best cosine similarity with any reconstructed row (features only)."""
    a = X_true[:, :-1] / np.linalg.norm(X_true[:, :-1], axis=1, keepdims=True).clip(1e-12)
    b = X_rec[:, :-1] / np.linalg.norm(X_rec[:, :-1], axis=1, keepdims=True).clip(1e-12)
    return float((a @ b.T).max(axis=1).mean())


def reconstruct(w0, dw, n_rows, eta, tau, J, B, rng):
    """Gradient matching: rows in [-5, 5]^23 (bias 1) and labels in [0, 1] whose update matches dw."""
    d = len(w0) - 1
    scale = np.linalg.norm(dw) + 1e-12

    def unpack(v):
        X = np.hstack([v[:n_rows * d].reshape(n_rows, d), np.ones((n_rows, 1))])
        return X, v[n_rows * d:]

    def loss(v):
        X, y = unpack(v)
        return float(np.sum((float_update(w0, X, y, eta, tau, J, B) - dw) ** 2)) / scale ** 2

    bounds = [(-5, 5)] * (n_rows * d) + [(0, 1)] * n_rows
    best = None
    for _ in range(RESTARTS):
        v0 = np.concatenate([np.clip(rng.normal(0, 1, n_rows * d), -5, 5), np.full(n_rows, 0.5)])
        r = minimize(loss, v0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        if best is None or r.fun < best.fun:
            best = r
    X, y = unpack(best.x)
    return X, y, float(np.sqrt(best.fun))


def global_models(cdata, params):
    """w(t) of the honest plain-FL run (= zk-STARK FL), seed SEED, for every round."""
    sizes = [len(y) for _, y in cdata]
    w, out = fl_core.init_model(), []
    for t in range(params["T_MAX"]):
        out.append(w)
        W = [fl_core.local_train(w, Xq, y, params, SEED, c, t) for c, (Xq, y) in enumerate(cdata)]
        w_new = fl_core.aggregate(W, sizes)
        if fl_core.l2_delta(w_new, w) <= params["EPS"]:
            break
        w = w_new
    return out


def main():
    params = config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, rr.N)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    ws = global_models(cdata, params)
    rng = np.random.default_rng(2026)
    tau, J, B = params["TAU"], params["J"], params["BATCH"]
    out = {"single_row": [], "protocol": []}
    for c in CLIENTS:
        Xq, y = cdata[c]
        Xr = fl_core.dequant(Xq)
        for t in ROUNDS:
            w0q = ws[t]
            w0, eta = fl_core.dequant(w0q), config.eta_at(params, t)
            # B = 1, J = 1: one row, recovered exactly from the update
            p1 = dict(params, J=1, BATCH=1)
            dw1 = fl_core.dequant(fl_core.local_train(w0q, Xq, y, p1, SEED, c, t)) - w0
            row = fl_core.batch_indices(len(y), 1, SEED, c, t, 0)[0]
            x_rec = dw1 / dw1[-1]
            out["single_row"].append({"client": c, "round": t,
                                      "max_abs_error": float(np.abs(x_rec - Xr[row]).max())})
            # B = 32, J = 2: the protocol setting
            idx = [int(r) for j in range(J) for r in fl_core.batch_indices(len(y), B, SEED, c, t, j)]
            dw = fl_core.dequant(fl_core.local_train(w0q, Xq, y, params, SEED, c, t)) - w0
            X_rec, y_rec, res = reconstruct(w0, dw, J * B, eta, tau, J, B, rng)
            prior = Xte[rng.choice(len(Xte), J * B, replace=False)]
            out["protocol"].append({"client": c, "round": t, "relative_residual": res,
                                    "row_similarity": row_similarity(Xr[idx], X_rec),
                                    "row_similarity_prior": row_similarity(Xr[idx], prior),
                                    "label1_true": int(y[idx].sum()), "label1_inferred": float(y_rec.sum())})
            print(out["protocol"][-1], flush=True)
    p = out["protocol"]
    out["summary"] = {
        "single_row_max_abs_error": max(r["max_abs_error"] for r in out["single_row"]),
        "relative_residual": float(np.mean([r["relative_residual"] for r in p])),
        "row_similarity": float(np.mean([r["row_similarity"] for r in p])),
        "row_similarity_prior": float(np.mean([r["row_similarity_prior"] for r in p])),
        "label1_abs_error": float(np.mean([abs(r["label1_inferred"] - r["label1_true"]) for r in p])),
        "label1_true_mean": float(np.mean([r["label1_true"] for r in p])),
        "cases": len(p)}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
