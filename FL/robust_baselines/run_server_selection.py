"""Subset selection by a malicious server, and clip activity of honest training (plain FL, N = 50).

zk-STARK FL proves that the global model is the FedAvg of the accepted set A, and every update in A is a
proven one, but the server chooses A among the verified updates; CVG requires only A to be non-empty. This
script measures how far a server can move the model by this choice alone. All 50 clients are honest, so
every update has a valid proof; the verified model over a set A is bit-identical to the plain-FL FedAvg
over A, so these runs use the plain-FL code.

Adversary: in every round, the server chooses A greedily to minimize the test AUC of the new model,
subject to a quorum |A| >= q_min: it starts from the empty set and repeatedly adds the update whose
inclusion yields the lowest test AUC. Using the test set gives the server more knowledge than it would
have in practice, so the results bound what such a greedy server can achieve. q_min = 1 is the rule of the
evaluated protocol (A non-empty); q_min = 50 is the honest server.

Also reported, for the honest server: the share of local steps in which the max-norm clip is active
(||g||_inf > tau), with the training of fl_core.local_train (checked to give the same weights).

Splits: IID (the split of all experiments) and label-skewed (two label-sorted shards of 240 rows per
client, as in run_inprotocol_attacks.py). Seeds 0..9.

    python run_server_selection.py --workers 4   ->  results/server_selection_summary.json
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
from scipy.stats import rankdata  # noqa: E402

import run_robust as rr  # noqa: E402  (puts FL/plain_fl on sys.path)
import run_inprotocol_attacks as ia  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import fixedpoint as fp  # noqa: E402
import fl_core  # noqa: E402

N = rr.N
SEEDS = rr.SEEDS
QUORUMS = [50, 25, 10, 1]
SPLITS = ["iid", "noniid"]
OUT = os.path.join(HERE, "results")


def auc(scores, y):
    """Area under the ROC curve (Mann-Whitney statistic, ties averaged), as roc_auc_score."""
    r = rankdata(scores)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def train_counting_clip(w, Xq, y, p, seed, client, rnd):
    """fl_core.local_train, also returning the number of local steps whose clip is active."""
    S = fp.SCALE
    eta_q, tau_q = fp.eta_fp(p, rnd), fp.const(p["TAU"])
    batch = p["BATCH"]
    w = w.copy()
    active = 0
    for j in range(p["J"]):
        b = fl_core.batch_indices(len(y), batch, seed, client, rnd, j)
        Xb, yb = Xq[b], y[b]
        z = (Xb @ w) >> fp.FB
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * batch)
        ginf = int(np.abs(g).max())
        active += ginf > tau_q
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w = w - ((s * g) >> fp.FB)
    return w, active


def select_greedy(W, sizes, q_min, Xte, yte):
    """Greedy choice of A, |A| = q_min, that minimizes the test AUC of FedAvg over A."""
    chosen, rest = [], list(range(len(W)))
    while len(chosen) < q_min:
        best, best_auc = None, None
        for c in rest:
            cand = chosen + [c]
            w = fl_core.aggregate([W[i] for i in cand], [sizes[i] for i in cand])
            a = auc(Xte @ fl_core.dequant(w), yte)
            if best_auc is None or a < best_auc:
                best, best_auc = c, a
        chosen.append(best)
        rest.remove(best)
    return chosen


def run_one(split, q_min, seed):
    params = config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, N) if split == "iid" else ia.shard_split(ytr, N, seed)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    sizes = [len(y) for _, y in cdata]
    w = fl_core.init_model()
    rounds, converged, steps, active = [], False, 0, 0
    label1_share = []
    for t in range(params["T_MAX"]):
        W = []
        for c, (Xq, y) in enumerate(cdata):
            w_i, a = train_counting_clip(w, Xq, y, params, seed, c, t)
            if c == 0:
                assert np.array_equal(w_i, fl_core.local_train(w, Xq, y, params, seed, c, t))
            W.append(w_i)
            steps += params["J"]
            active += a
        A = list(range(N)) if q_min >= N else select_greedy(W, sizes, q_min, Xte, yte)
        label1_share.append(float(np.mean([cdata[i][1].mean() for i in A])))
        w_new = fl_core.aggregate([W[i] for i in A], [sizes[i] for i in A])
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        w = w_new
        rec = {"round": t + 1, "delta": delta, "size_A": len(A)}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        if converged:
            break
    f = rounds[-1]
    return {"split": split, "q_min": q_min, "seed": seed, "rounds": len(rounds), "converged": bool(converged),
            "auc": f["auc"], "f1": f["f1"], "acc": f["acc"], "clip_active_share": active / steps,
            "label1_share_of_A": float(np.mean(label1_share)), "w_final": w.tolist(), "per_round": rounds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data.prepare()
    jobs = [(sp, q, sd) for sp in SPLITS for q in QUORUMS for sd in SEEDS]
    t0 = time.perf_counter()
    res = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(run_one, *zip(*jobs)):
            res.append(r)
            print(f"{r['split']:6s} q_min={r['q_min']:2d} seed {r['seed']}: R={r['rounds']:2d} "
                  f"conv={r['converged']!s:5s} AUC={r['auc']:.4f} clip active {r['clip_active_share']:.1%}",
                  flush=True)
    with open(os.path.join(OUT, "server_selection_runs.json"), "w") as fh:
        json.dump(res, fh)
    summ = {}
    for sp in SPLITS:
        for q in QUORUMS:
            rs = [r for r in res if r["split"] == sp and r["q_min"] == q]
            row = {"n_seeds": len(rs), "converged": sum(r["converged"] for r in rs)}
            for k in ("auc", "f1", "rounds", "label1_share_of_A"):
                v = np.array([r[k] for r in rs], dtype=float)
                row[k] = [float(v.mean()), float(v.std())]
            if q >= N:
                v = np.array([r["clip_active_share"] for r in rs])
                row["clip_active_share"] = [float(v.mean()), float(v.min()), float(v.max())]
            summ[f"{sp}:q{q}"] = row
    ref_path = os.path.join(rr.ROOT, "FL", "50_clients", "results", "plain_N50_seed0.json")
    if os.path.exists(ref_path):
        with open(ref_path) as fh:
            ref = json.load(fh)
        r0 = next(r for r in res if r["split"] == "iid" and r["q_min"] == N and r["seed"] == 0)
        summ["check_iid_q50_seed0_equals_plain_fl"] = r0["w_final"] == ref["w_final"]
    summ["elapsed_min"] = (time.perf_counter() - t0) / 60
    with open(os.path.join(OUT, "server_selection_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
