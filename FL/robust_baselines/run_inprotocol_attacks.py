"""Attacks that stay within the protocol (plain FL, N = 50, 10 seeds, 30% Byzantine clients).

The proofs of zk-STARK FL bind every update to the agreed training on the rows a client registered.
A Byzantine client can therefore still register poisoned rows and then train on them honestly. The
verified model is bit-identical to plain FL on the same rows and batches, so these runs use the plain-FL
code, with the one rule of the protocol that the plain-FL code does not have: an update counts only if a
valid client proof of it exists. The client AIR range-checks every logit (|z| < 32, Z_BITS = 22, the
condition RC of the proofs); a training whose logits leave this range has no valid witness, so its
update is rejected by the verifier and is not aggregated under any rule. stark/analysis/
inprotocol_spotcheck.py confirms both parts with the real prover. The 15 Byzantine clients are those of
byzantine.assign for the seed (the same clients as in run_robust.py).

Attacks (rows registered at Setup, honest training afterwards):
  label_flip_reg   the attacker's rows with every label flipped
  push             crafted rows x = -5 sign(w_ref) (bias 1) with label 1, where w_ref is a logistic
                   regression the attacker fits on its true rows: each step moves the model against
                   w_ref as far as the clip allows; many of its trainings leave the logit range
  push_small       the same rows with magnitude 1.5 instead of 5, small enough to keep the logits in range
  backdoor         half of the attacker's rows get the trigger x_T = +5 (T = AGE) and label 1
Aggregation rules over the provable updates: fedavg (= the verified protocol), median, trimmed mean (15 per
side), Krum and Multi-Krum (f = 15; a selection followed by FedAvg, i.e. the optional robust variant of
SVA). Also, for the five computation attacks of the main experiments, the median over the verified updates
(the 35 honest ones), as a combined defence.

Reported per setting: test AUC, rounds, convergence; for the backdoor the attack success rate (share
of label-0 test rows that the model assigns label 1 once the trigger is set); and the largest step of
a Byzantine update, max_k |w_ik(t+1) - w_k(t)|, against the clip bound J * eta_t * tau of Theorem 6(a3).

--split noniid repeats the main settings on a label-skewed split (two label-sorted shards of 240 rows
per client, McMahan et al.), with the computation attacks under FedAvg, the verified protocol, the
median and Multi-Krum.

    python run_inprotocol_attacks.py --workers 2                  ->  results/inprotocol_summary.json
    python run_inprotocol_attacks.py --workers 2 --split noniid   ->  results/inprotocol_summary_noniid.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import run_robust as rr  # noqa: E402  (puts FL/plain_fl and the Byzantine module on sys.path)
import byzantine as bz  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import fixedpoint as fp  # noqa: E402
import fl_core  # noqa: E402

N, F_BYZ = rr.N, rr.F_BYZ
SEEDS = rr.SEEDS
ATTACKS = ["label_flip_reg", "push", "push_small", "backdoor"]
PUSH_MAGNITUDE = {"push": 5.0, "push_small": 1.5}
RULES = ["fedavg", "median", "trimmed", "krum", "multikrum"]
TRIGGER = 4                                      # AGE (standardized), set to +5 by the backdoor
TRIGGER_VALUE = 5.0
Z_LIMIT = 1 << 21                                # logit range of the client AIR: -2^21 <= z < 2^21 (|z| < 32)
OUT = os.path.join(HERE, "results")


def registered_rows(attack, Xq, y, c):
    """The rows a Byzantine client registers (and later trains on honestly)."""
    if attack == "label_flip_reg":
        return Xq, 1 - y
    if attack in PUSH_MAGNITUDE:
        from sklearn.linear_model import LogisticRegression
        X = fp.from_fp(Xq)[:, :-1]
        if len(np.unique(y)) > 1:
            w_ref = LogisticRegression(max_iter=1000).fit(X, y).coef_[0]
        else:                                    # one class only (non-IID): the direction of its mean row
            w_ref = (1 if y[0] == 1 else -1) * X.mean(axis=0)
        a = int(PUSH_MAGNITUDE[attack] * fp.SCALE)
        x = np.append(-a * np.sign(w_ref), fp.SCALE).astype(np.int64)          # bias column stays 1
        return np.tile(x, (len(y), 1)), np.ones(len(y), dtype=np.int64)
    if attack == "backdoor":
        rng = np.random.default_rng([c, 4242])
        Xb, yb = Xq.copy(), y.copy()
        rows = rng.choice(len(y), size=len(y) // 2, replace=False)
        Xb[rows, TRIGGER] = int(TRIGGER_VALUE * fp.SCALE)
        yb[rows] = 1
        return Xb, yb
    raise ValueError(attack)


def train_provable(w, Xq, y, p, seed, client, rnd):
    """fl_core.local_train replayed step by step, and whether a valid client proof of it exists: every logit
    of the J steps lies in the range of the client AIR (otherwise the AIR has no witness for the training)."""
    S, eta_q, tau_q = fp.SCALE, fp.eta_fp(p, rnd), fp.const(p["TAU"])
    w_out, in_range = w.copy(), True
    for j in range(p["J"]):
        b = fl_core.batch_indices(len(y), p["BATCH"], seed, client, rnd, j)
        Xb, yb = Xq[b], y[b]
        z = (Xb @ w_out) >> fp.FB
        in_range = in_range and int(z.min()) >= -Z_LIMIT and int(z.max()) < Z_LIMIT
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * p["BATCH"])
        ginf = int(np.abs(g).max())
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w_out = w_out - ((s * g) >> fp.FB)
    assert np.array_equal(w_out, fl_core.local_train(w, Xq, y, p, seed, client, rnd))
    return w_out, in_range


def attack_success(w_real, Xte, yte):
    """Share of label-0 test rows classified 1 once the trigger is set."""
    X0 = Xte[yte == 0].copy()
    X0[:, TRIGGER] = TRIGGER_VALUE
    return float(np.mean(X0 @ w_real >= 0))


def aggregate(rule, W, sizes, keep=None):
    keep = list(range(len(W))) if keep is None else keep
    Wk, sk = W[keep], [sizes[i] for i in keep]
    if rule in ("fedavg", "verified"):
        return fl_core.aggregate(list(Wk), sk)
    if rule in ("median", "verified_median"):
        return rr.agg_median(Wk)
    if rule == "trimmed":
        return rr.agg_trimmed(Wk)
    if rule == "krum":
        return rr.agg_krum(Wk, sk)[0]
    if rule == "multikrum":
        return rr.agg_multikrum(Wk, sk)[0]
    raise ValueError(rule)


def shard_split(y, n_clients, seed, shards_per_client=2):
    """Label-skewed (non-IID) split of McMahan et al.: the rows sorted by label are cut into
    shards_per_client * n_clients equal shards, and every client receives shards_per_client of them."""
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, n_clients * shards_per_client)
    perm = np.random.default_rng([seed, 5150]).permutation(len(shards))
    k = shards_per_client
    return [np.sort(np.concatenate([shards[i] for i in perm[c * k:(c + 1) * k]])) for c in range(n_clients)]


def run_one(attack, rule, seed, split="iid"):
    params = config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, N) if split == "iid" else shard_split(ytr, N, seed)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    sizes = [len(y) for _, y in cdata]
    byz = {} if attack == "none" else bz.assign(N, seed)
    computation = attack == "computation"
    train_on = []
    for c, (Xq, y) in enumerate(cdata):
        if c not in byz:
            train_on.append((Xq, y))
        elif computation:                                    # the five attacks of the main experiments
            other = cdata[bz.partner(c, N)] if byz[c] == "substitution" else None
            train_on.append(bz.manipulate_data(byz[c], Xq, y, c, other))
        else:
            train_on.append(registered_rows(attack, Xq, y, c))
    w = fl_core.init_model()
    rounds, converged, step_ratio = [], False, 0.0
    byz_updates = unprovable = honest_unprovable = 0
    for t in range(params["T_MAX"]):
        W, provable = [], []
        for c in range(N):
            Xq, y = train_on[c]
            w_i, ok = train_provable(w, Xq, y, params, seed, c, t)
            if computation and c in byz:
                w_i = bz.poison_model(byz[c], w, w_i, seed, c, t)
            elif c in byz:                                   # in-protocol attacker
                byz_updates += 1
                unprovable += not ok
                if ok:                                       # an accepted update: compare with the clip bound
                    bound = params["J"] * config.eta_at(params, t) * params["TAU"]
                    step = float(np.abs(fl_core.dequant(w_i) - fl_core.dequant(w)).max())
                    step_ratio = max(step_ratio, step / bound)
            else:
                honest_unprovable += not ok
            W.append(w_i)
            if ok:
                provable.append(c)
        W = np.array(W, dtype=np.int64)
        if rule.startswith("verified"):                      # computation attacks: the proofs keep the honest
            keep = [c for c in range(N) if c not in byz]
        elif computation:                                    # plain FL, no proofs
            keep = None
        else:                                                # the protocol: only updates with a valid proof
            keep = provable
        w_new = aggregate(rule, W, sizes, keep)
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        w = w_new
        rounds.append(delta)
        if converged:
            break
    w_real = fl_core.dequant(w)
    ev = fl_core.evaluate(w_real, Xte, yte)
    return {"attack": attack, "rule": rule, "seed": seed, "split": split, "rounds": len(rounds),
            "converged": bool(converged),
            "auc": ev["auc"], "f1": ev["f1"], "acc": ev["acc"], "asr": attack_success(w_real, Xte, yte),
            "max_step_over_clip_bound": step_ratio, "byz_updates": byz_updates,
            "unprovable_byz_updates": unprovable, "unprovable_frac": unprovable / byz_updates if byz_updates else 0.0,
            "honest_unprovable_updates": honest_unprovable, "w_final": w.tolist()}


def jobs_for(split):
    """IID: every in-protocol attack under every rule, the combined defence against the computation
    attacks, and the attack-free reference. Non-IID (label-skewed shards): the main settings only."""
    if split == "iid":
        jobs = [(a, r) for a in ATTACKS for r in RULES]
        jobs += [("computation", r) for r in ("verified", "verified_median")]
    else:
        jobs = [("computation", r) for r in ("fedavg", "verified", "median", "multikrum")]
        jobs += [(a, r) for a in ("push", "push_small", "backdoor") for r in ("fedavg", "median", "multikrum")]
    jobs += [("none", "fedavg")]                                   # reference for the attack success rate
    return [(a, r, s, split) for a, r in jobs for s in SEEDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", choices=["iid", "noniid"], default="iid")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data.prepare()
    jobs = jobs_for(args.split)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(run_one, *zip(*jobs)))
    for r in res:
        print(f"{r['attack']:15s} {r['rule']:16s} seed {r['seed']}: R={r['rounds']:2d} AUC={r['auc']:.4f} "
              f"ASR={r['asr']:.3f} step/bound={r['max_step_over_clip_bound']:.3f} "
              f"unprovable={r['unprovable_byz_updates']}/{r['byz_updates']}")
    tag = "" if args.split == "iid" else "_noniid"
    with open(os.path.join(OUT, f"inprotocol_runs{tag}.json"), "w") as fh:
        json.dump(res, fh)
    summ = {}
    for key in sorted({(r["attack"], r["rule"]) for r in res}):
        rs = [r for r in res if (r["attack"], r["rule"]) == key]
        row = {"n_seeds": len(rs), "converged": sum(r["converged"] for r in rs),
               "honest_unprovable_updates": sum(r["honest_unprovable_updates"] for r in rs)}
        for k in ("auc", "f1", "asr", "rounds", "max_step_over_clip_bound", "unprovable_frac"):
            v = np.array([r[k] for r in rs], dtype=float)
            row[k] = [float(v.mean()), float(v.std())]
        summ[f"{key[0]}:{key[1]}"] = row
    summ["trigger_feature"] = TRIGGER
    summ["split"] = args.split
    summ["elapsed_min"] = (time.perf_counter() - t0) / 60
    with open(os.path.join(OUT, f"inprotocol_summary{tag}.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
