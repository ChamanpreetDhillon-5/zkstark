"""zk-STARK FL with derived batch indices and 30% Byzantine clients (N = 50) -- PURE-PYTHON
ENGINE, protocol v4 with committed updates (stark/prf/pure_python_v2: Plonky2 Poseidon, 256-bit digests,
128-bit salts, 55 FRI queries by default (--queries 148: proven 100 bits), os.urandom randomness,
public beacon beta; see run_stark.py).

Same run as stark/pure_python_v2/run_stark_byz.py with one change, CTPG step 4: the batch
indices are S_{j,b} = H(C_i, r(t), j, ctr) mod n_i with r(t) = H(w(t), t, beta) (prf.py) instead
of a seeded sampler; no seed is used. Only the clients change: the 15 Byzantine clients and
their attacks are the ones of the plain-FL, zk-SNARK and seeded zk-STARK runs
(FL/30_percent_byzantine/byzantine.py; BYZ_ASSIGNMENT = 0 picks the same clients and the same
attack noise). That number only simulates the adversary; the protocol itself uses no seed.

  data attacks  (label_flip, substitution, noise): the client trains on changed data and builds
                a real STARK proof for it, using a Merkle tree over the changed rows (the best
                it can do without the registered rows). The server verifies against the root
                the client registered in Setup, so the proof must fail.
  model attacks (sign_flip, random): the client trains and proves honestly, then sends a
                different model with that proof and the salt of its commitment. The server
                verifies against the commitment of the model it received, so the proof must fail.

The server aggregates only the accepted clients and proves that aggregation (pi_a); every
client, Byzantine or not, runs CVG (pi_a, registry check, own leaf, audit of --audit leaves, by
default all others). Excluded clients find they are not included.

    python run_stark_byz.py --clients 50 --workers 7
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
STARK_DIR = HERE                                                # the pure-Python STARK engine
BYZ_DIR = os.path.join(ROOT, "FL", "30_percent_byzantine")      # byzantine.py, shared with FL and SNARK
for _p in (STARK_DIR, BYZ_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse
import json
import multiprocessing as mp
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import pathsetup  # noqa: F401  (plain-FL and SNARK helper modules)
import byzantine as bz
import config
import fixedpoint as fp
import run_stark as rs

WORK = os.path.join(HERE, "30_percent_byzantine", "work")
RESULTS = os.path.join(HERE, "30_percent_byzantine", "results")
LOG = print
BYZ_ASSIGNMENT = 0          # same Byzantine clients / attack noise as the other 30% Byzantine runs


# --------------------------------------------------------------------------- client side
def client_cvg_only(c, pkg):
    return c, rs.run_cvg(c, pkg), rs.peak_rss_bytes()


def client_round(c, w_bytes, rnd, params, part_path, sdir, beacon, cvg_pkg=None, attack=None, n_clients=None):
    """CVG on the previous aggregation, then CTPG for round rnd (rs.client_round + the attack)."""
    import air_client as ac
    import gl
    import stark
    from client_data import load_partition
    cvg = rs.run_cvg(c, cvg_pkg) if cvg_pkg is not None else None
    w = np.frombuffer(w_bytes, dtype=np.int64).copy()
    X, y = load_partition(part_path, c)
    salts = rs.load_salts(sdir, c)
    reg_root = rs.data_tree(X, y, salts).root      # the registered C_i (public)
    if attack in bz.DATA_ATTACKS:
        other = load_partition(part_path, bz.partner(c, n_clients)) if attack == "substitution" else None
        X, y = bz.manipulate_data(attack, X, y, c, other)
    rng = rs.new_rng()
    tree = rs.data_tree(X, y, salts)               # data attack: tree over the changed rows
    t0 = time.perf_counter()
    idx = rs.batch_rows(reg_root, w, rnd, len(y), params, beacon)   # rows the server will expect
    w_i = rs.local_train(w, X, y, params, rnd, idx)
    t1 = time.perf_counter()
    eta, tau = fp.eta_fp(params, rnd), fp.const(params["TAU"])
    failed = None
    st = {}
    rho = gl.rand(ac.SALT, rng)
    try:
        air = ac.ClientAIR(params["J"], params["BATCH"])
        air.set_public(w, ac.commit_update(w_i, rho), tree.root, len(y), eta, tau, rnd, c, beacon)
        air.pub["idx"], air._pcoef = idx, None     # a data attacker keeps the rows of C_i
        Xl, yl = rs.as_lists(X, y)
        trace, w_out = air.build_trace(w, [Xl[r] for r in idx], [yl[r] for r in idx], [salts[r] for r in idx],
                                       [tree.path(r) for r in idx], eta, tau, rng, rho)
        assert w_out == w_i.tolist()
        t2 = time.perf_counter()
        proof = stark.prove(air, trace, rng, st)
    except Exception as e:                         # only possible for a cheating client
        if attack is None:
            raise
        failed = f"{type(e).__name__}: {e}"[:200]
        t2 = time.perf_counter()
        proof = os.urandom(1271722)                # it can only send something that is not a proof
    t3 = time.perf_counter()
    w_send = bz.poison_model(attack, w, w_i, BYZ_ASSIGNMENT, c, rnd) if attack in bz.MODEL_ATTACKS else w_i
    msg = rs.pack_msg(w_send, rho, proof)
    st.setdefault("commit_s", 0.0)
    st.setdefault("compose_s", 0.0)
    st.setdefault("fri_s", 0.0)
    st.setdefault("open_s", 0.0)
    return c, msg, {"train_s": t1 - t0, "witness_s": t2 - t1, "prove_s": t3 - t1, "stark": st,
                    "peak_rss": rs.peak_rss_bytes(), "cvg": cvg, "attack": attack, "prove_failed": failed}


# --------------------------------------------------------------------------- protocol
def run(n_clients, workers, byz, params=None, audit_k=rs.AUDIT_K):
    import random
    import air_client as ac
    import data
    import fl_core
    from client_data import write_partitions
    params = params or config.load_params()
    audit_rng = random.SystemRandom()
    os.makedirs(WORK, exist_ok=True)
    part_path = os.path.join(WORK, f"partitions_N{n_clients}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, n_clients)
    sdir = os.path.join(WORK, f"client_secrets_N{n_clients}")
    os.makedirs(sdir, exist_ok=True)
    audit_dir = os.path.join(WORK, f"audit_proofs_N{n_clients}")              # proofs of A the server serves
    _, _, Xte, yte = data.load()
    d = config.D
    honest = [c for c in range(n_clients) if c not in byz]

    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1)
    ckpt = os.path.join(WORK, f"checkpoint_byz{len(byz)}_N{n_clients}.pkl")
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        store, reg, w, rounds, pkg = st["store"], st["reg"], st["w"], st["rounds"], st["pkg"]
        beacon = st["beacon"]
        client_peak = st["client_peak"]
        converged = bool(rounds) and rounds[-1]["converged"]
        LOG(f"  resumed from checkpoint after round {len(rounds)}", flush=True)
    else:
        store, reg = rs.register_all(pool, n_clients, part_path, sdir)    # Setup: every client honest here
        beacon = rs.prf.new_beacon()                    # published after every C_i is registered
        w = fl_core.init_model()
        rounds, converged, pkg = [], False, None
        client_peak = {c: 0 for c in range(n_clients)}
    LOG(f"  registration: {n_clients} clients, {sum(s['n'] for s in store.values())} rows, "
        f"{np.mean(reg['commit_s']):.2f} s/client (Merkle root of salted rows), "
        f"{np.mean(reg['bytes']):.0f} B sent per client", flush=True)

    def save_ckpt():
        with open(ckpt + ".tmp", "wb") as fh:
            pickle.dump({"store": store, "reg": reg, "w": w, "rounds": rounds, "pkg": pkg, "beacon": beacon,
                         "client_peak": client_peak}, fh)
        os.replace(ckpt + ".tmp", ckpt)

    def record_cvg(results):
        prev = rounds[-1]
        cs = sorted(results)
        prev["cvg_s"] = [results[c]["cvg_s"] for c in cs]
        prev["audit_s"] = [results[c]["audit_s"] for c in cs]
        prev["audit_checked"] = sum(results[c]["audit_checked"] for c in cs)
        prev["audit_ok"] = all(results[c]["audit_ok"] for c in cs)
        prev["cvg_accept"] = all(results[c]["accept"] for c in cs)
        prev["cvg_accept_count"] = sum(results[c]["accept"] for c in cs)
        prev["cvg_included"] = [c for c in cs if results[c]["inclusion"]]
        prev["cvg_inclusion"] = all(results[c]["inclusion"] for c in cs if c not in byz)
        prev["cvg_byz_included"] = [c for c in prev["cvg_included"] if c in byz]
        prev["round_parallel_s"] = prev["round_parallel_pre_cvg_s"] + max(prev["cvg_s"])

    def cvg_packages():
        """Per-client CVG packages of the last aggregation (with the audited leaves); records the bytes."""
        files = rs.serve_proofs(pkg, audit_dir)
        cpk = {c: rs.cvg_package(pkg, c, audit_k, audit_rng, files) for c in range(n_clients)}
        rounds[-1]["down_bytes_per_client"] = [rs.cvg_bytes(pkg, cpk[c]) for c in range(n_clients)]
        return cpk

    save_ckpt()
    for t in range(len(rounds), params["T_MAX"]):
        if converged:
            break
        round_start = time.perf_counter()
        w_bytes = w.astype(np.int64).tobytes()
        cpk = cvg_packages() if pkg is not None else {}
        futs = [pool.submit(client_round, c, w_bytes, t, params, part_path, sdir, beacon, cpk.get(c), byz.get(c),
                            n_clients)
                for c in range(n_clients)]
        accepted, verify_each, reasons, meta, up, proof_len = [], {}, [], {}, {}, {}
        for f in as_completed(futs):
            c, msg, m = f.result()
            meta[c] = m
            client_peak[c] = max(client_peak[c], m["peak_rss"])
            up[c] = len(msg)
            w_i, rho, proof = rs.unpack_msg(msg, d)
            proof_len[c] = len(proof)
            tv = time.perf_counter()
            ok, why = rs.server_verify(store, w, ac.commit_update(w_i, rho), proof, params, c, t, beacon)
            verify_each[c] = time.perf_counter() - tv
            if ok:
                accepted.append((c, w_i, store[c]["n"], proof, rho))
            else:
                reasons.append((c, why))
        if pkg is not None:
            record_cvg({c: meta[c]["cvg"] for c in meta})
        if not accepted:
            raise RuntimeError(f"round {t + 1}: no proof accepted {reasons}")
        acc_set = {a[0] for a in accepted}
        rej_set = {c for c, _ in reasons}
        t_agg = time.perf_counter()
        w_new, pkg, agg_prove_s, agg_st = rs.server_aggregate(accepted, t, rs.registry_of(store), w, params, beacon)
        ref = fl_core.aggregate([a[1] for a in sorted(accepted, key=lambda r: r[0])],
                                [a[2] for a in sorted(accepted, key=lambda r: r[0])])
        assert np.array_equal(ref, w_new), "aggregation trace != FedAvg"
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        agg_s = time.perf_counter() - t_agg - agg_prove_s
        round_s = time.perf_counter() - round_start
        w = w_new
        cl = [meta[c] for c in range(n_clients)]
        hp = [meta[c] for c in honest]
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta,
               "converged": bool(converged), "accepted": len(accepted), "accepted_clients": sorted(acc_set),
               "rejected": sorted(reasons),
               "byz_rejected": len(rej_set & set(byz)), "honest_rejected": len(rej_set - set(byz)),
               "byz_prove_failed": {str(c): meta[c]["prove_failed"] for c in byz if meta[c]["prove_failed"]},
               "client_train_s": [m["train_s"] for m in cl],
               "client_witness_s": [m["witness_s"] for m in cl],
               "client_prove_s": [m["prove_s"] for m in cl],
               "client_commit_s": [m["stark"]["commit_s"] for m in cl],
               "client_compose_s": [m["stark"]["compose_s"] for m in cl],
               "client_fri_s": [m["stark"]["fri_s"] + m["stark"]["open_s"] for m in cl],
               "honest_prove_s": [m["prove_s"] for m in hp],
               "verify_s": float(sum(verify_each.values())),
               "verify_each_s": [verify_each[c] for c in range(n_clients)],
               "agg_s": agg_s, "agg_prove_s": agg_prove_s, "agg_proof_bytes": len(pkg["proof"]),
               "round_s": round_s,
               "round_parallel_pre_cvg_s": max(m["train_s"] + m["prove_s"] for m in cl)
               + sum(verify_each.values()) + agg_prove_s + agg_s,
               "up_bytes_per_client": [up[c] for c in range(n_clients)],
               "proof_bytes": proof_len[honest[0]],
               "down_bytes_per_client": []}                                 # set with the CVG packages
        rec["round_parallel_s"] = rec["round_parallel_pre_cvg_s"]
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        LOG(f"  round {t + 1:2d}: prove {np.mean(rec['client_prove_s']):5.1f} s/client, "
            f"verify {rec['verify_s']:5.1f} s ({len(accepted)}/{n_clients} ok, Byzantine rejected "
            f"{rec['byz_rejected']}/{len(byz)}, honest rejected {rec['honest_rejected']}), "
            f"aggregation proof {agg_prove_s:4.1f} s, round {round_s:6.1f} s, delta {delta:.4f}, "
            f"AUC {rec['auc']:.4f}", flush=True)
        save_ckpt()
    if "cvg_s" not in rounds[-1]:
        cpk = cvg_packages()
        futs = [pool.submit(client_cvg_only, c, cpk[c]) for c in range(n_clients)]
        res = {}
        for f in as_completed(futs):
            c, r, rss = f.result()
            res[c] = r
            client_peak[c] = max(client_peak[c], rss)
        record_cvg(res)
        save_ckpt()
    total_s = sum(r["round_s"] for r in rounds)
    pool.shutdown()
    shutil.rmtree(sdir, ignore_errors=True)
    shutil.rmtree(audit_dir, ignore_errors=True)
    os.remove(ckpt)
    all_verified = all(r["honest_rejected"] == 0 for r in rounds)
    res = {"rounds": rounds, "w_final": w.tolist(), "total_s": total_s,
           "client_peak_rss": [client_peak[c] for c in range(n_clients)],
           "server_peak_rss": rs.peak_rss_bytes(), "converged": bool(converged),
           "all_verified": bool(all_verified), "registration": reg, "workers": workers,
           "beacon": beacon, "audit_k": audit_k}
    out = rs.summarize(res, n_clients, params)
    out["method"] = "stark_prf_py_byz30"
    s = out["summary"]
    det = bz.detection(byz, n_clients, [{c for c, _ in r["rejected"]} for r in rounds])
    out["byzantine"] = {str(c): a for c, a in byz.items()}
    out["detection"] = det
    per_attack = {}
    for c, a in byz.items():
        p = per_attack.setdefault(a, {"clients": [], "rejected": 0, "submitted": 0, "checks": {},
                                      "prove_failed": 0})
        p["clients"].append(c)
        for r in rounds:
            p["submitted"] += 1
            why = dict(r["rejected"]).get(c)
            if why is not None:
                p["rejected"] += 1
                p["checks"][why] = p["checks"].get(why, 0) + 1
            p["prove_failed"] += str(c) in r["byz_prove_failed"]
    out["per_attack"] = per_attack
    s.update({"byzantine_clients": len(byz), "byzantine_fraction": len(byz) / n_clients,
              "byzantine_rejected": det["tp"], "byzantine_aggregated": det["fn"],
              "honest_rejected": det["fp"], "honest_accepted": det["tn"],
              "honest_all_verified": det["fp"] == 0, "byzantine_all_rejected": det["fn"] == 0,
              "detection_rate": det["detection_rate"], "false_positive_rate": det["false_positive_rate"],
              "honest_prove_s": float(np.mean([v for r in rounds for v in r["honest_prove_s"]])),
              "cvg_accept_all_clients": all(r["cvg_accept_count"] == n_clients for r in rounds),
              "cvg_byz_never_included": all(not r["cvg_byz_included"] for r in rounds),
              "proofs_accepted": sum(r["accepted"] for r in rounds)})
    return out


def save(result, out_dir=RESULTS):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"stark_prf_py_byz30_N{result['N']}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, default=50)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--byzantine", type=float, default=bz.FRACTION)
    ap.add_argument("--queries", type=int, default=None,
                    help="FRI queries (default 55 = 37 proven bits; 148 = 100 proven bits, 512-row traces)")
    ap.add_argument("--audit", type=rs.audit_selection, default=rs.AUDIT_K,
                    help="leaves of A each client audits in CVG: 'all' (default, every other leaf) or a number")
    ap.add_argument("--max-rounds", type=int, default=None, help="integration test only")
    ap.add_argument("--out", default=None, help="results folder (default: 30_percent_byzantine/results[_s<queries>])")
    args = ap.parse_args()
    out = rs.use_queries(args.queries, RESULTS)
    args.out = args.out or out
    params = config.load_params()
    if args.max_rounds:
        params["T_MAX"] = args.max_rounds
    byz = bz.assign(args.clients, BYZ_ASSIGNMENT, args.byzantine)
    LOG(f"=== zk-STARK FL {rs.VERSION} (pure Python, derived batch indices, no seed)  N={args.clients}  "
        f"workers={args.workers}  FRI queries={os.environ.get('ZKFL_FRI_QUERIES', '55')}  audit={args.audit or 'all'}  "
        f"Byzantine={sorted(byz.items())} ===", flush=True)
    res = run(args.clients, args.workers, byz, params, args.audit)
    path = save(res, args.out)
    s = res["summary"]
    LOG(f"[stark-prf-py-byz] N={res['N']} R={s['rounds']} AUC={s['auc']:.4f} F1={s['f1']:.4f} "
        f"Byzantine rejected {s['byzantine_rejected']}/{s['byzantine_rejected'] + s['byzantine_aggregated']}, "
        f"honest rejected {s['honest_rejected']}, prove={s['prove_s']:.1f} s, round={s['round_s']:.1f} s "
        f"(one machine per client: {s['round_parallel_s']:.1f} s) ->  {path}", flush=True)


if __name__ == "__main__":
    main()
