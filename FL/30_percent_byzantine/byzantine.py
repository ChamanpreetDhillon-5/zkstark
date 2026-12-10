"""Byzantine clients shared by the plain-FL and zk-SNARK runs (30% of the N clients).

The same clients and the same attacks are used in both protocols, so the two runs differ only
in whether the server can detect them. Five attacks, assigned in turn to the chosen clients:

  data attacks  (the client trains honestly, but on changed data; in zk-SNARK FL it can still
                 build a valid proof for its own data, only the registered commitments catch it)
    label_flip    every label y -> 1 - y
    substitution  rows replaced by another client's rows
    noise         Gaussian noise (sd 0.5) on every feature except the bias
  model attacks (the client trains honestly, then sends a different model; in zk-SNARK FL the
                 proof is for the honest model, so it does not verify for the sent one)
    sign_flip     w + SCALE * (w_honest - w) with SCALE = -5  (reversed, boosted update)
    random        random weights, N(0, 1) per coordinate

All arrays are fixed point (int64, f = 2^16), as in FL/plain_fl.
"""
import numpy as np

FRACTION = 0.30
DATA_ATTACKS = ("label_flip", "substitution", "noise")
MODEL_ATTACKS = ("sign_flip", "random")
ATTACKS = DATA_ATTACKS + MODEL_ATTACKS
DESCRIPTION = {
    "label_flip": "data: all labels y -> 1 - y",
    "substitution": "data: rows replaced by another client's rows",
    "noise": "data: Gaussian noise (sd 0.5) on all features",
    "sign_flip": "model: sends w - 5 (w_honest - w)",
    "random": "model: sends random weights N(0, 1)",
}
NOISE_SD = 0.5
SIGN_SCALE = -5
FB = 16
SCALE = 1 << FB
CLIP = 5 * SCALE


def assign(n_clients, seed, fraction=FRACTION):
    """{client: attack} for round(fraction * N) clients chosen by the seed."""
    k = int(round(fraction * n_clients))
    rng = np.random.default_rng([seed, 3030])
    chosen = sorted(int(c) for c in rng.choice(n_clients, size=k, replace=False))
    return {c: ATTACKS[i % len(ATTACKS)] for i, c in enumerate(chosen)}


def partner(c, n_clients):
    """Client whose rows the substitution attacker uses."""
    return (c + n_clients // 2) % n_clients


def manipulate_data(attack, Xq, y, c, other=None):
    """Data the attacker actually trains on (same number of rows as registered)."""
    if attack == "label_flip":
        return Xq, 1 - y
    if attack == "substitution":
        Xo, yo = other
        r = np.arange(len(y)) % len(yo)
        return Xo[r].copy(), yo[r].copy()
    if attack == "noise":
        bias = np.all(Xq == SCALE, axis=0)
        rng = np.random.default_rng([c, 777])
        Xn = Xq + np.rint(rng.normal(0, NOISE_SD, Xq.shape) * SCALE).astype(np.int64)
        Xn[:, bias] = Xq[:, bias]
        return np.clip(Xn, -CLIP, CLIP), y
    return Xq, y


def poison_model(attack, w, w_honest, seed, c, rnd):
    """Model the attacker sends instead of its honest local model."""
    if attack == "sign_flip":
        return w + SIGN_SCALE * (w_honest - w)
    if attack == "random":
        rng = np.random.default_rng([seed, c, rnd, 999])
        return np.rint(rng.normal(0, 1, len(w)) * SCALE).astype(np.int64)
    return w_honest


def detection(byz, n_clients, rounds_rejected):
    """Confusion counts over all rounds. rounds_rejected: list of sets of rejected clients."""
    tp = fp = fn = tn = 0
    for rej in rounds_rejected:
        for c in range(n_clients):
            bad, r = c in byz, c in rej
            tp += bad and r
            fn += bad and not r
            fp += (not bad) and r
            tn += (not bad) and not r
    det = lambda a, b: a / (a + b) if a + b else 0.0          # noqa: E731
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "detection_rate": det(tp, fn), "false_positive_rate": det(fp, tn),
            "precision": det(tp, fp), "accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
