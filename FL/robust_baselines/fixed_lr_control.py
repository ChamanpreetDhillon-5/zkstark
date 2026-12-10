"""Learning-rate control for the convergence claim (plain FL, N = 50, all clients honest).

The protocol decays the learning rate (eta_t = eta_0 * gamma^t, gamma = 0.8) and stops when
delta = ||w(t+1) - w(t)||_2 <= eps. A decaying step size shrinks delta by itself, so the stop could
come from the schedule rather than from the model. Three settings, seeds 0..9 (same data split,
fixed-point training and seeded batches as plain FL, zk-SNARK FL and zk-STARK FL):

  decay        the protocol: gamma = 0.8, stop rule                       (seed 0 = the reported runs)
  decay_full   gamma = 0.8, no stop rule, all T_max = 30 rounds           (is anything lost by stopping?)
  fixed        gamma = 1 (constant eta_0), stop rule, at most T_max rounds (does delta fall without decay?)

The zk-STARK model is bit-identical to plain FL, so these runs stand for all three methods.

    python fixed_lr_control.py      ->  results/fixed_lr_control.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "FL", "plain_fl"))

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import config  # noqa: E402
import data  # noqa: E402
import fl_core  # noqa: E402

N = 50
SEEDS = list(range(10))
SETTINGS = {"decay": dict(stop=True), "decay_full": dict(stop=False), "fixed": dict(stop=True, DECAY=1.0)}
OUT = os.path.join(HERE, "results", "fixed_lr_control.json")


def run_one(setting, seed):
    opts = dict(SETTINGS[setting])
    stop = opts.pop("stop")
    params = dict(config.load_params(), **opts)
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, N)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    sizes = [len(y) for _, y in cdata]
    w = fl_core.init_model()
    rounds, stop_round = [], None
    for t in range(params["T_MAX"]):
        W = [fl_core.local_train(w, Xq, y, params, seed, c, t) for c, (Xq, y) in enumerate(cdata)]
        w_new = fl_core.aggregate(W, sizes)
        delta = fl_core.l2_delta(w_new, w)
        w = w_new
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        if stop_round is None and delta <= params["EPS"]:
            stop_round = t + 1
            if stop:
                break
    f = rounds[-1]
    return {"setting": setting, "seed": seed, "rounds": len(rounds), "stop_round": stop_round,
            "converged": stop_round is not None, "auc": f["auc"], "f1": f["f1"], "w_final": w.tolist(),
            "per_round": rounds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    data.prepare()
    jobs = [(s, sd) for s in SETTINGS for sd in SEEDS]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        res = list(pool.map(run_one, *zip(*jobs)))
    for r in res:
        print(f"{r['setting']:11s} seed {r['seed']}: rounds {r['rounds']:2d}, delta <= eps at "
              f"{r['stop_round']}, AUC {r['auc']:.4f}, F1 {r['f1']:.4f}", flush=True)
    summ = {}
    for s in SETTINGS:
        rs = [r for r in res if r["setting"] == s]
        row = {"n_seeds": len(rs), "converged": sum(r["converged"] for r in rs)}
        for k in ("auc", "f1", "rounds"):
            v = np.array([r[k] for r in rs], dtype=float)
            row[k] = [float(v.mean()), float(v.std())]
        stops = [r["stop_round"] for r in rs if r["stop_round"] is not None]
        row["stop_round"] = [float(np.mean(stops)), float(np.std(stops))] if stops else None
        summ[s] = row
    # AUC lost by stopping: decay (stopped) against decay_full (30 rounds), same seed
    gain = [next(r for r in res if r["setting"] == "decay_full" and r["seed"] == sd)["auc"]
            - next(r for r in res if r["setting"] == "decay" and r["seed"] == sd)["auc"] for sd in SEEDS]
    summ["auc_gain_after_stop"] = [float(np.mean(gain)), float(np.max(gain))]
    ref_path = os.path.join(ROOT, "FL", "50_clients", "results", "plain_N50_seed0.json")
    if os.path.exists(ref_path):
        with open(ref_path) as fh:
            ref = json.load(fh)
        r0 = next(r for r in res if r["setting"] == "decay" and r["seed"] == 0)
        summ["check_seed0_equals_plain_fl"] = r0["w_final"] == ref["w_final"]
    summ["elapsed_min"] = (time.perf_counter() - t0) / 60
    with open(OUT, "w") as fh:
        json.dump({"summary": summ, "runs": res}, fh)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
