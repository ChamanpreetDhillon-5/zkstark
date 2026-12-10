"""Robust-aggregation baselines and seed variance (plain FL, N = 50).

Same data split, fixed-point training, learning-rate schedule, stopping rule and Byzantine clients
(FL/30_percent_byzantine/byzantine.py) as plain FL, zk-SNARK FL and zk-STARK FL. Single process.

Settings, for seeds 0..9 (the seed fixes the batches and which 15 clients are Byzantine):
  honest_seed   all 50 honest, FedAvg, seeded batches
                (= the zk-STARK FL (seed) model: the STARK model is bit-identical to plain FL)
  honest_prf    all 50 honest, FedAvg, batches derived as in zk-STARK FL (derived indices):
                fresh 128-bit salts and C_i, fresh beacon beta per seed
                (= the zk-STARK FL (derived indices) model for that beacon)
  30% Byzantine, seeded batches, with the server aggregation rule
    fedavg        no defence
    median        coordinate-wise median            (Yin et al., ICML 2018)
    trimmed       coordinate-wise trimmed mean, 15 trimmed per side (beta = 0.3)
    krum          Krum, f = 15                      (Blanchard et al., NeurIPS 2017)
    multikrum     Multi-Krum, f = 15, m = n - f = 35
    verified      FedAvg over the updates whose proof verifies; zk-STARK FL rejected exactly the
                  15 Byzantine clients in every round of the N = 50 runs (seed and derived indices),
                  so this is FedAvg over the 35 honest clients

    python run_robust.py                 # all settings, 10 seeds
    python run_robust.py --skip-prf      # without the derived-index runs (they hash in pure Python)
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
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import byzantine as bz  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import fixedpoint as fp  # noqa: E402
import fl_core  # noqa: E402

N = 50
SEEDS = list(range(10))
F_BYZ = 15
RULES = ["fedavg", "median", "trimmed", "krum", "multikrum", "verified"]
OUT = os.path.join(HERE, "results")


# --------------------------------------------------------------------------- aggregation rules
def agg_median(W):
    return np.floor(np.median(W, axis=0)).astype(np.int64)


def agg_trimmed(W, k=F_BYZ):
    s = np.sort(W, axis=0)
    return np.floor(s[k:len(W) - k].mean(axis=0)).astype(np.int64)


def krum_scores(W, f=F_BYZ):
    Wr = W.astype(np.float64) / fp.SCALE
    d2 = ((Wr[:, None, :] - Wr[None, :, :]) ** 2).sum(-1)
    m = len(W) - f - 2
    return np.array([np.sort(np.delete(d2[i], i))[:m].sum() for i in range(len(W))])


def agg_krum(W, sizes):
    i = int(np.argmin(krum_scores(W)))
    return W[i].copy(), [i]


def agg_multikrum(W, sizes, f=F_BYZ):
    sel = [int(i) for i in np.argsort(krum_scores(W))[:len(W) - f]]
    return fl_core.aggregate([W[i] for i in sel], [sizes[i] for i in sel]), sel


# --------------------------------------------------------------------------- one run
def run_one(setting, seed):
    params = config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, N)
    cdata = [(fl_core.prepare_client_data(Xtr[p]), ytr[p]) for p in parts]
    sizes = [len(y) for _, y in cdata]
    byz = {} if setting.startswith("honest") else bz.assign(N, seed)
    train_on = []
    for c, (Xq, y) in enumerate(cdata):
        att = byz.get(c)
        other = cdata[bz.partner(c, N)] if att == "substitution" else None
        train_on.append(bz.manipulate_data(att, Xq, y, c, other))
    rule = setting.split(":")[1] if ":" in setting else "fedavg"

    idx_fn = None
    if setting == "honest_prf":
        idx_fn = prf_indexer(cdata, params)

    w = fl_core.init_model()
    rounds, converged, sel_stats = [], False, {"byz_selected": 0, "honest_excluded": 0, "selected": 0}
    for t in range(params["T_MAX"]):
        W = []
        for c in range(N):
            Xq, y = train_on[c]
            if idx_fn is None:
                w_i = fl_core.local_train(w, Xq, y, params, seed, c, t)
            else:
                w_i = local_train_idx(w, Xq, y, params, t, idx_fn(c, w, t))
            W.append(bz.poison_model(byz.get(c), w, w_i, seed, c, t))
        W = np.array(W, dtype=np.int64)
        sel = None
        if rule == "fedavg":
            w_new = fl_core.aggregate(list(W), sizes)
        elif rule == "verified":
            keep = [c for c in range(N) if c not in byz]
            w_new = fl_core.aggregate([W[c] for c in keep], [sizes[c] for c in keep])
        elif rule == "median":
            w_new = agg_median(W)
        elif rule == "trimmed":
            w_new = agg_trimmed(W)
        elif rule == "krum":
            w_new, sel = agg_krum(W, sizes)
        elif rule == "multikrum":
            w_new, sel = agg_multikrum(W, sizes)
        if sel is not None:
            sel_stats["selected"] += len(sel)
            sel_stats["byz_selected"] += sum(1 for i in sel if i in byz)
            sel_stats["honest_excluded"] += sum(1 for c in range(N) if c not in byz and c not in sel)
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        w = w_new
        rec = {"round": t + 1, "delta": delta}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        if converged:
            break
    f = rounds[-1]
    out = {"setting": setting, "seed": seed, "rounds": len(rounds), "converged": bool(converged),
           "auc": f["auc"], "f1": f["f1"], "acc": f["acc"], "loss": f["loss"],
           "byzantine": {str(c): a for c, a in byz.items()}, "w_final": w.tolist(),
           "per_round": rounds}
    if sel_stats["selected"]:
        nr = len(rounds)
        out["byz_selected_frac"] = sel_stats["byz_selected"] / (nr * len(byz))
        out["honest_excluded_frac"] = sel_stats["honest_excluded"] / (nr * (N - len(byz)))
    return out


def local_train_idx(w, Xq, y, p, rnd, idx):
    """fl_core.local_train on given batch rows (identical to stark/prf/pure_python_v2/run_stark.py)."""
    S = fp.SCALE
    eta_q, tau_q = fp.eta_fp(p, rnd), fp.const(p["TAU"])
    batch = p["BATCH"]
    w = w.copy()
    for j in range(p["J"]):
        b = np.array(idx[j * batch:(j + 1) * batch])
        Xb, yb = Xq[b], y[b]
        z = (Xb @ w) >> fp.FB
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * batch)
        ginf = int(np.abs(g).max())
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w = w - ((s * g) >> fp.FB)
    return w


def prf_indexer(cdata, params):
    """Registration (fresh salts, C_i), beacon, and S_{j,b} = H(C_i, r(t), j, ctr) mod n_i."""
    sys.path.insert(0, os.path.join(ROOT, "stark", "prf", "pure_python_v2"))
    import gl
    import poseidon as ps
    import prf
    import air_client as ac
    rng = gl.SecureRng()
    roots = []
    for Xq, y in cdata:
        salts = gl.rand(ac.SALT * len(y), rng)
        rows = [[int(v) % gl.P for v in x] + [int(yv)] + salts[ac.SALT * m:ac.SALT * (m + 1)]
                for m, (x, yv) in enumerate(zip(Xq.tolist(), y.tolist()))]
        roots.append(ps.Tree(ps.hash_rows(rows), ac.DEPTH).root)
    beacon = prf.new_beacon()
    cache = {}

    def idx(c, w, t):
        key = (t, w.tobytes())
        if key not in cache:
            cache.clear()
            cache[key] = prf.round_rand([int(v) for v in w], t, beacon)
        return prf.batch_rows(roots[c], cache[key], len(cdata[c][1]), params["J"], params["BATCH"])
    return idx


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-prf", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    data.prepare()
    settings = ["honest_seed"] + ([] if args.skip_prf else ["honest_prf"]) + [f"byz30:{r}" for r in RULES]
    jobs = [(s, sd) for s in settings for sd in SEEDS]
    t0 = time.perf_counter()
    res = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(run_one, *zip(*jobs)):
            res.append(r)
            print(f"{r['setting']:16s} seed {r['seed']}: R={r['rounds']:2d} conv={r['converged']!s:5s} "
                  f"AUC={r['auc']:.4f} F1={r['f1']:.4f}"
                  + (f"  byz selected {r['byz_selected_frac']:.0%}, honest excluded {r['honest_excluded_frac']:.0%}"
                     if "byz_selected_frac" in r else ""), flush=True)
    with open(os.path.join(OUT, "robust_runs.json"), "w") as fh:
        json.dump(res, fh)
    # summary: mean +- std over seeds
    summ = {}
    for s in settings:
        rs = [r for r in res if r["setting"] == s]
        row = {"n_seeds": len(rs)}
        for k in ("auc", "f1", "acc", "rounds"):
            v = np.array([r[k] for r in rs], dtype=float)
            row[k] = [float(v.mean()), float(v.std())]
        row["converged"] = sum(r["converged"] for r in rs)
        for k in ("byz_selected_frac", "honest_excluded_frac"):
            if k in rs[0]:
                row[k] = float(np.mean([r[k] for r in rs]))
        summ[s] = row
    # check: honest_seed seed 0 must equal the plain-FL / STARK (seed) model
    ref_path = os.path.join(ROOT, "FL", "50_clients", "results", "plain_N50_seed0.json")
    if os.path.exists(ref_path):
        with open(ref_path) as fh:
            ref = json.load(fh)
        r0 = next(r for r in res if r["setting"] == "honest_seed" and r["seed"] == 0)
        summ["check_seed0_equals_plain_fl"] = r0["w_final"] == ref["w_final"]
    ref_b = os.path.join(ROOT, "FL", "30_percent_byzantine", "results", "honest_only_N50_seed0.json")
    if os.path.exists(ref_b):
        with open(ref_b) as fh:
            ref = json.load(fh)
        r0 = next(r for r in res if r["setting"] == "byz30:verified" and r["seed"] == 0)
        summ["check_verified_seed0_equals_honest_only"] = r0["w_final"] == ref["w_final"]
    summ["elapsed_min"] = (time.perf_counter() - t0) / 60
    with open(os.path.join(OUT, "robust_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
