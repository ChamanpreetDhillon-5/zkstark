"""Tune eta_0 over {0.05, 0.1, 0.5} and eps over {1e-2, 1e-3, 1e-4} in plain FL, then freeze them.

The learning rate decays per round, eta_t = eta_0 * gamma^t, with gamma = config.DECAY fixed.

Tuning uses a 20% stratified validation hold-out from the TRAINING set (the test set is
never used here). It runs fixed-point FL with N = 10 over seeds 0-2. Eps does not change
the trajectory, only where it stops, so each eta_0 is run once for T_max rounds and every
eps is read off that trajectory.

Selection: only (eta_0, eps) pairs where every seed converges (delta <= eps) before T_max
are eligible; among them the highest mean validation AUC at the stopping round wins, and
ties (within 1e-3) go to fewer rounds. Writes frozen_params.json, which
config.load_params() then uses everywhere.
"""
import json

import numpy as np

import config
import data
import fl_core

N_TUNE = 10


def main():
    Xtr, ytr, _, _ = data.load()
    fit_idx, val_idx = data.holdout_split(Xtr, ytr)
    Xf, yf, Xv, yv = Xtr[fit_idx], ytr[fit_idx], Xtr[val_idx], ytr[val_idx]
    parts_idx = data.split_indices(yf, N_TUNE)
    parts = [(fl_core.prepare_client_data(Xf[ix]), yf[ix]) for ix in parts_idx]
    sizes = [len(ix) for ix in parts_idx]
    base = dict(config.load_params(), DECAY=config.DECAY)

    rows = []
    for eta in config.ETA_GRID:
        p = dict(base, ETA=eta, B_BOUND=base["J"] * eta * base["TAU"])
        hists = [fl_core.simulate(parts, sizes, p, s, Xv, yv, eps=0.0)[1]
                 for s in config.SEEDS]
        for eps in config.EPS_GRID:
            aucs, rs, conv = [], [], 0
            for h in hists:
                stop = next((r for r in h if r["delta"] <= eps), None)
                conv += stop is not None
                stop = stop or h[-1]
                aucs.append(stop["auc"])
                rs.append(stop["round"])
            rows.append({"eta": eta, "eps": eps, "val_auc": float(np.mean(aucs)),
                         "val_auc_std": float(np.std(aucs)), "rounds": float(np.mean(rs)),
                         "converged": conv, "seeds": len(hists)})

    print(f"gamma = {config.DECAY}")
    print(f"{'eta_0':>6} {'eps':>8} {'val AUC':>16} {'rounds':>7} {'converged':>10}")
    for r in rows:
        print(f"{r['eta']:>6} {r['eps']:>8.0e} {r['val_auc']:.4f} ± {r['val_auc_std']:.4f} "
              f"{r['rounds']:>7.1f} {r['converged']:>6}/{r['seeds']}")

    eligible = [r for r in rows if r["converged"] == r["seeds"]]
    if not eligible:
        print(f"\nwarning: no (eta_0, eps) converged on every seed before T_max = {config.T_MAX}")
        eligible = rows
    best_auc = max(r["val_auc"] for r in eligible)
    cands = [r for r in eligible if r["val_auc"] >= best_auc - 1e-3]
    best = min(cands, key=lambda r: (r["rounds"], -r["val_auc"]))
    print(f"\nfrozen: eta_0={best['eta']}  gamma={config.DECAY}  eps={best['eps']:.0e}")
    with open(config.FROZEN_PATH, "w") as fh:
        json.dump({"ETA": best["eta"], "DECAY": config.DECAY, "EPS": best["eps"]}, fh, indent=1)
    with open(config.FROZEN_PATH.replace(".json", "_grid.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
