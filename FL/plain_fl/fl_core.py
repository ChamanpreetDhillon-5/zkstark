"""Plain FedAvg (Simple Federated Learning baseline): Algorithms 1-3.

All arithmetic is fixed point with f = 2^16 (the same arithmetic as the SNARK / STARK
circuits); weights are int64 fixed-point values.
"""
import numpy as np

import config
import fixedpoint as fp


# --------------------------------------------------------------------------- batches
def batch_indices(n_i, batch, seed, client, rnd, step):
    """Seeded batch selection keyed by (seed, client, round, step); outside any circuit."""
    rng = np.random.default_rng([seed, client, rnd, step])
    return rng.choice(n_i, size=batch, replace=False)


# --------------------------------------------------------------------------- Algorithm 1
def init_model(d=config.D):
    return np.zeros(d, dtype=np.int64)


def prepare_client_data(X):
    """Clients quantize their features once."""
    return fp.to_fp(X)


# --------------------------------------------------------------------------- Algorithm 2
def local_train(w, Xq, y, p, seed, client, rnd):
    """J clipped SGD steps in fixed point.

    z     = floor(<w, x> / f)
    err   = sigma_poly(z) - y*f
    g     = floor(sum_b err_b * x_b / (f * B))          (mean gradient over the batch)
    c     = f                     if ||g||_inf <= tau*f
          = floor(tau*f * f / ||g||_inf)   otherwise    (c = min(1, tau/||g||_inf))
    s     = floor(eta_t*f * c / f)                      (eta_t * c), eta_t = eta_0 * gamma^rnd
    w    <- w - floor(s * g / f)
    """
    S = fp.SCALE
    eta_q, tau_q = fp.eta_fp(p, rnd), fp.const(p["TAU"])
    batch = p["BATCH"]
    w = w.copy()
    for j in range(p["J"]):
        b = batch_indices(len(y), batch, seed, client, rnd, j)
        Xb, yb = Xq[b], y[b]
        z = (Xb @ w) >> fp.FB
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * batch)
        ginf = int(np.abs(g).max())
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w = w - ((s * g) >> fp.FB)
    return w


# --------------------------------------------------------------------------- Algorithm 3
def aggregate(w_locals, sizes):
    """FedAvg weighted by n_i: floor(sum n_i w_i / N_total)."""
    n_total = int(sum(sizes))
    acc = np.zeros_like(w_locals[0])
    for w_i, n_i in zip(w_locals, sizes):
        acc += int(n_i) * w_i
    return acc // n_total


def dequant(w):
    return fp.from_fp(w)


def l2_delta(w_new, w_old):
    """delta = ||w(t+1) - w(t)||_2 on the de-quantized model."""
    return float(np.linalg.norm(dequant(w_new) - dequant(w_old)))


# --------------------------------------------------------------------------- evaluation
def evaluate(w_real, X, y):
    """Test metrics of a real-valued model; probabilities use the exact logistic sigmoid."""
    from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
    z = X @ w_real
    prob = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
    pred = (prob >= 0.5).astype(np.int64)
    return {
        "auc": float(roc_auc_score(y, z)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "acc": float(accuracy_score(y, pred)),
        "loss": float(log_loss(y, np.clip(prob, 1e-12, 1 - 1e-12), labels=[0, 1])),
    }


# --------------------------------------------------------------------------- sequential simulation
def simulate(parts, sizes, p, seed, X_eval, y_eval, eps=None, t_max=None):
    """Single-process run of Algorithm 4 (same math as the multi-process run).

    parts: list of (X_i, y_i) with X_i already quantized.
    eps=0 runs all t_max rounds (used to read off several eps values from one trajectory).
    """
    eps = p["EPS"] if eps is None else eps
    t_max = p["T_MAX"] if t_max is None else t_max
    w = init_model()
    history = []
    for t in range(t_max):
        locals_ = [local_train(w, Xc, yc, p, seed, i, t) for i, (Xc, yc) in enumerate(parts)]
        w_new = aggregate(locals_, sizes)
        delta = l2_delta(w_new, w)
        w = w_new
        rec = {"round": t + 1, "delta": delta}
        rec.update(evaluate(dequant(w), X_eval, y_eval))
        history.append(rec)
        if delta <= eps:
            break
    return w, history
