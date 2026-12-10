"""Offline check of the range condition RC of the completeness proofs (plain FL, N = 50, seeds 0..9).

RC: every logit <w, x> an honest client computes stays below 32 in magnitude (2^(f+21) in fixed point);
the client AIR needs it. Per round we take the largest |<w, x>| over every row of every honest client
(not only the batch rows), for the global model w(t) and for each honest local update w_i(t+1), so the
value bounds every logit of local training. Settings (same split, training and attacks as the runs):

  honest          all 50 clients honest, FedAvg
  byz30:verified  30% Byzantine, FedAvg over the 35 honest clients (what zk-STARK FL aggregates)
  byz30:fedavg    30% Byzantine, no defence: the Byzantine updates steer the global model, the worst
                  case for RC among the attacks of the runs

    python logit_range.py      ->  results/logit_range.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "FL", "plain_fl"))
sys.path.insert(0, os.path.join(ROOT, "FL", "30_percent_byzantine"))

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import byzantine as bz  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import fixedpoint as fp  # noqa: E402
import fl_core  # noqa: E402

N = 50
SEEDS = list(range(10))
SETTINGS = ["honest", "byz30:verified", "byz30:fedavg"]
RC_LIMIT = 32.0
OUT = os.path.join(HERE, "results", "logit_range.json")


def max_logit(w, Xs):
    return max(float(np.abs(X @ w).max()) for X in Xs) / fp.SCALE ** 2


def run_one(setting, seed):
    params = config.load_params()
    Xtr, ytr, _, _ = data.load()
    parts = data.split_indices(ytr, N)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    sizes = [len(y) for _, y in cdata]
    byz = {} if setting == "honest" else bz.assign(N, seed)
    honest = [c for c in range(N) if c not in byz]
    Xh = [cdata[c][0] for c in honest]
    train_on = []
    for c, (Xq, y) in enumerate(cdata):
        att = byz.get(c)
        other = cdata[bz.partner(c, N)] if att == "substitution" else None
        train_on.append(bz.manipulate_data(att, Xq, y, c, other))
    w = fl_core.init_model()
    per_round = []
    for t in range(params["T_MAX"]):
        W = [bz.poison_model(byz.get(c), w, fl_core.local_train(w, *train_on[c], params, seed, c, t), seed, c, t)
             for c in range(N)]
        m = max([max_logit(w, Xh)] + [max_logit(W[c], [cdata[c][0]]) for c in honest])
        per_round.append(m)
        keep = honest if setting == "byz30:verified" else list(range(N))
        w_new = fl_core.aggregate([W[c] for c in keep], [sizes[c] for c in keep])
        delta = fl_core.l2_delta(w_new, w)
        w = w_new
        if delta <= params["EPS"]:
            break
    return {"setting": setting, "seed": seed, "rounds": len(per_round), "max_logit": max(per_round),
            "per_round": per_round}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    data.prepare()
    jobs = [(s, sd) for s in SETTINGS for sd in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(run_one, *zip(*jobs)))
    summ = {}
    for s in SETTINGS:
        v = [r["max_logit"] for r in res if r["setting"] == s]
        summ[s] = {"max_logit": max(v), "mean_over_seeds": float(np.mean(v)), "margin": RC_LIMIT / max(v)}
        print(f"{s:15s} largest |logit| {max(v):.2f} (mean over seeds {np.mean(v):.2f}), "
              f"RC margin {RC_LIMIT / max(v):.1f}x", flush=True)
    with open(OUT, "w") as fh:
        json.dump({"rc_limit": RC_LIMIT, "summary": summ, "runs": res}, fh)


if __name__ == "__main__":
    main()
