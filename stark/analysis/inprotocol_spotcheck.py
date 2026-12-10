"""Spot check of the attacks within the protocol with the real zk-STARK prover (seeded engine, v4).

FL/robust_baselines/run_inprotocol_attacks.py evaluates registered poisoned rows with the plain-FL code,
because the verified model equals plain FL on the same rows and batches. This script checks that claim
with the real protocol: for one Byzantine client per attack (label_flip_reg, push, backdoor; the clients
of byzantine.assign for seed 0) and one honest control client it runs

    Setup  (register the poisoned rows: salted Poseidon Merkle root C_i),
    CTPG   (round 1: honest training on the registered rows and the client proof),
    SVA    (the server's verification against the public statement),

and compares the outcome with the rule that run_inprotocol_attacks.py applies to the plain-FL code: a valid
proof exists exactly when every logit of the training lies in the range of the client AIR
(train_provable). Expected: a proof is produced and verifies exactly for the provable trainings (the push
rows leave the range in round 1, so the prover finds no witness), every accepted update is bit-identical to
plain FL, and every accepted step stays within the clip bound J * eta_t * tau of Theorem 6(a3).

    python inprotocol_spotcheck.py --workers 2      (FRI queries from ZKFL_FRI_QUERIES, default 148)
Results: analysis/results/inprotocol_spotcheck.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("ZKFL_FRI_QUERIES", "148")         # the reported setting; inherited by the workers

HERE = os.path.dirname(os.path.abspath(__file__))
STARK = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(STARK, ".."))
sys.path.insert(0, os.path.join(STARK, "pure_python_v2"))
sys.path.append(os.path.join(ROOT, "FL", "robust_baselines"))

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import pathsetup  # noqa: E402,F401
import config  # noqa: E402
import data  # noqa: E402
import fl_core  # noqa: E402
import run_stark as rs  # noqa: E402
import stark  # noqa: E402
import run_inprotocol_attacks as ia  # noqa: E402
import byzantine as bz  # noqa: E402

N_CLIENTS, SEED, ROUND = 50, 0, 0
WORK = os.path.join(HERE, "work", "inprotocol")
OUT = os.path.join(HERE, "results", "inprotocol_spotcheck.json")


def chosen_clients():
    """One Byzantine client of seed 0 per in-protocol attack, and the first honest client."""
    byz = sorted(bz.assign(N_CLIENTS, SEED))
    honest = min(c for c in range(N_CLIENTS) if c not in byz)
    return [(c, a) for c, a in zip(byz, ia.ATTACKS)] + [(honest, "none")]


def write_poisoned_partitions(path, clients):
    """The rows each chosen client registers: poisoned for an attacker, its true rows otherwise."""
    Xtr, ytr, _, _ = data.load()
    parts = data.split_indices(ytr, N_CLIENTS)
    arrays = {}
    for c, attack in clients:
        Xq, y = fl_core.prepare_client_data(Xtr[parts[c]]), ytr[parts[c]].astype(np.int64)
        if attack != "none":
            Xq, y = ia.registered_rows(attack, Xq, y, c)
        arrays[f"X{c}"], arrays[f"y{c}"] = np.asarray(Xq, dtype=np.int64), np.asarray(y, dtype=np.int64)
    np.savez(path, **arrays)


def check_client(c, attack, part_path, sdir):
    """Setup, CTPG (round 1) and the server's verification for one client, against plain FL."""
    import air_client as ac
    from client_data import load_partition
    params = config.load_params()
    _, payload, _, _ = rs.client_register(c, part_path, sdir)
    cid, root, n_i = rs.parse_registration(payload)
    store = {cid: {"root": root, "n": n_i}}
    w = fl_core.init_model()
    X, y = load_partition(part_path, c)
    w_plain, provable = ia.train_provable(w, X, y, params, SEED, c, ROUND)     # the plain-FL code and its rule
    out = {"client": c, "attack": attack, "rows": int(n_i), "provable_by_range_rule": bool(provable)}
    try:
        _, msg, meta = rs.client_round(c, w.tobytes(), ROUND, SEED, params, part_path, sdir)
    except AssertionError as e:          # a range check of the witness builder: the AIR has no witness
        out.update({"accepted": False, "proof": "no witness (" + str(e) + ")", "identical_to_plain_fl": None,
                    "as_expected": not provable})
        return out
    w_i, rho, proof = rs.unpack_msg(msg, config.D)
    t0 = time.perf_counter()
    ok, why = rs.server_verify(store, w, ac.commit_update(w_i, rho), proof, params, SEED, c, ROUND)
    verify_s = time.perf_counter() - t0
    bound = params["J"] * config.eta_at(params, ROUND) * params["TAU"]
    step = float(np.abs(fl_core.dequant(w_i) - fl_core.dequant(w)).max())
    same = bool(np.array_equal(w_i, w_plain))
    out.update({"accepted": bool(ok), "proof": why, "identical_to_plain_fl": same,
                "max_step_over_clip_bound": step / bound, "prove_s": meta["prove_s"], "verify_s": verify_s,
                "proof_kb": len(proof) / 1024,
                "as_expected": bool(ok) == provable and same and step / bound <= 1})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    clients = chosen_clients()
    part_path, sdir = os.path.join(WORK, "partitions_poisoned.npz"), os.path.join(WORK, "secrets")
    os.makedirs(sdir, exist_ok=True)
    write_poisoned_partitions(part_path, clients)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(check_client, [c for c, _ in clients], [a for _, a in clients],
                            [part_path] * len(clients), [sdir] * len(clients)))
    for r in res:
        print(f"client {r['client']:2d} {r['attack']:15s} provable (range rule) {r['provable_by_range_rule']}  "
              f"accepted {r['accepted']}  identical to plain FL {r['identical_to_plain_fl']}  "
              f"as expected {r['as_expected']}  ({r['proof']})", flush=True)
    ok = all(r["as_expected"] for r in res)
    out = {"engine": "seed", "version": rs.VERSION, "queries": stark.QUERIES, "seed": SEED, "round": ROUND + 1,
           "clients": res, "all_as_expected": ok, "wall_min": (time.perf_counter() - t0) / 60}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("ALL AS EXPECTED" if ok else "SOMETHING UNEXPECTED", "->", OUT)


if __name__ == "__main__":
    main()
