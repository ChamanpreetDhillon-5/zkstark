"""ZKFL-SNARK with private data commitments (updated document: Algorithms 1, 1b, 2, 3, 4).

  * Algorithm 1  : trusted setup of C_train + Pedersen-opening gadget (cached in snark/keys_commit)
  * Algorithm 1b : every client commits to each of its rows (Baby Jubjub Pedersen, secret
                   blindings kept by the client); the server checks and stores the commitments
                   and fixes n_i = number of rows
  * Algorithm 2  : each round every client trains on the rows at the public batch indices,
                   builds the witness and proves; it sends (w_i(t+1), proof) only
  * Algorithm 3  : the server verifies every proof against the commitments from its own store,
                   aggregates the accepted updates (FedAvg) and applies the L2 stopping rule

All clients are honest. Every client round runs in its own fresh process (the client's
prover); at most --workers of them run at the same time because the machine cannot hold 50
provers in RAM at once. The proving key is memory-mapped and shared read-only. The server
(this process) verifies each proof as soon as it arrives.

    python run_snark_commit.py --clients 50 --seed 0 1 2 --workers 8
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import plainfl  # noqa: F401
import config
import fixedpoint as fp
from client_data import batch_indices
from run_snark import KEYS_DIR, RESULTS_DIR, local_train, peak_rss_bytes

SNARK_DIR = os.path.dirname(KEYS_DIR)
CKEYS = os.path.join(SNARK_DIR, "keys_commit")
BYZ_DIR = os.path.abspath(os.path.join(SNARK_DIR, "..", "FL", "30_percent_byzantine"))
if BYZ_DIR not in sys.path:
    sys.path.insert(0, BYZ_DIR)                   # byzantine.py, shared with the plain-FL run
PK_MAP = os.path.join(CKEYS, "pk_map")
LOG = print


# --------------------------------------------------------------------------- keys
def ensure_keys():
    import zksnark
    from demo_data_tamper import ensure_setup_commit
    pk, vk, tables, st = ensure_setup_commit()
    if not os.path.exists(PK_MAP + ".bin"):
        zksnark.save_key_mmap(pk, PK_MAP)
    del pk
    return vk, tables, st


def load_tables():
    import pedersen
    with open(os.path.join(CKEYS, "generators.json")) as fh:
        return pedersen.make_tables([tuple(p) for p in json.load(fh)])


def secret_path(sdir, c):
    return os.path.join(sdir, f"client{c}.pkl")


# --------------------------------------------------------------------------- client side
def client_register(c, part_path, sdir):
    """Algorithm 1b, client part: commit to every row, keep the blindings private."""
    import babyjub as bj
    import pedersen
    from client_data import load_partition
    t0 = time.perf_counter()
    X, y = load_partition(part_path, c)
    tables = load_tables()
    rhos = [bj.random_scalar() for _ in range(len(y))]
    com = pedersen.commit_dataset(tables, X, y, rhos)
    with open(secret_path(sdir, c), "wb") as fh:                 # stays on the client
        pickle.dump(rhos, fh)
    payload = b"".join(u.to_bytes(32, "big") + v.to_bytes(32, "big") for u, v in com)
    return c, payload, time.perf_counter() - t0, peak_rss_bytes()


def client_round(c, w_bytes, rnd, seed, params, part_path, sdir, attack=None, n_clients=None):
    """Algorithm 2 for client c in round rnd: train, witness, prove. Returns (w_i, proof).

    attack (Byzantine client, FL/30_percent_byzantine/byzantine.py):
      data attack  -> trains and proves honestly on the changed data (its own commitments)
      model attack -> proves its honest training, then sends a different model with that proof
    """
    import pedersen
    import zksnark
    from circuit import build
    from client_data import batches_for, load_partition
    from r1cs import Builder
    w = np.frombuffer(w_bytes, dtype=np.int64).copy()
    X, y = load_partition(part_path, c)
    if attack is not None:
        import byzantine as bz
        other = load_partition(part_path, bz.partner(c, n_clients)) if attack == "substitution" else None
        X, y = bz.manipulate_data(attack, X, y, c, other)
    with open(secret_path(sdir, c), "rb") as fh:
        rhos = pickle.load(fh)
    tables = load_tables()
    pk = zksnark.load_key_mmap(PK_MAP)
    t0 = time.perf_counter()
    w_i = local_train(w, X, y, params, seed, c, rnd)                          # lines 1-8
    t1 = time.perf_counter()
    idx = [int(r) for j in range(params["J"])
           for r in batch_indices(len(y), params["BATCH"], seed, c, rnd, j)]
    own_C = [pedersen.commit_row(tables, X[r].tolist(), int(y[r]), rhos[r]) for r in idx]
    failed = None
    try:
        cs = Builder("prove")                                                # lines 9-10
        out = build(cs, w.tolist(), w_i.tolist(), len(y), fp.eta_fp(params, rnd),
                    batches_for(X, y, params, seed, c, rnd),
                    commit={"tables": tables, "C": own_C, "rho": [rhos[r] for r in idx]})
        assert out == w_i.tolist()
        t2 = time.perf_counter()
        proof = zksnark.prove(pk, cs)                                        # lines 11-19
        del cs
    except Exception as e:                       # only possible for a cheating client
        if attack is None:
            raise
        failed = f"{type(e).__name__}: {e}"[:200]
        t2 = time.perf_counter()
        proof = os.urandom(640)                  # it can only send something that is not a proof
    t3 = time.perf_counter()
    w_send = w_i
    if attack is not None:
        w_send = bz.poison_model(attack, w, w_i, seed, c, rnd)
    msg = w_send.astype(np.int64).tobytes() + proof                          # line 20
    return c, msg, {"train_s": t1 - t0, "witness_s": t2 - t1, "prove_s": t3 - t1,
                    "peak_rss": peak_rss_bytes(), "attack": attack, "prove_failed": failed}


# --------------------------------------------------------------------------- server side
def register_all(pool, n_clients, part_path, sdir):
    import babyjub as bj
    store, stats = {}, {"commit_s": [], "check_s": 0.0, "bytes": [], "peak_rss": []}
    t0 = time.perf_counter()
    futs = [pool.submit(client_register, c, part_path, sdir) for c in range(n_clients)]
    for f in as_completed(futs):
        c, payload, cs, rss = f.result()
        tc = time.perf_counter()
        pts = [(int.from_bytes(payload[i:i + 32], "big"), int.from_bytes(payload[i + 32:i + 64], "big"))
               for i in range(0, len(payload), 64)]
        if not all(bj.in_subgroup(p) for p in pts):                        # line 9
            raise RuntimeError(f"client {c}: invalid commitment")
        stats["check_s"] += time.perf_counter() - tc
        store[c] = pts                                                     # line 10: n_i = |com_i|
        stats["commit_s"].append(cs)
        stats["bytes"].append(len(payload))
        stats["peak_rss"].append(rss)
    stats["wall_s"] = time.perf_counter() - t0
    return store, stats


def run(n_clients, seed, workers, params=None, byz=None):
    """byz: {client: attack} (None = all honest)."""
    import data
    import fl_core
    import zksnark
    from client_data import write_partitions
    params = params or config.load_params()
    byz = byz or {}
    vk, _tables, setup = ensure_keys()
    part_path = os.path.join(KEYS_DIR, f"partitions_N{n_clients}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, n_clients)
    sdir = os.path.join(CKEYS, f"client_secrets_N{n_clients}")
    os.makedirs(sdir, exist_ok=True)
    _, _, Xte, yte = data.load()
    d = config.D

    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1)
    tag = f"_byz{len(byz)}" if byz else ""
    ckpt = os.path.join(CKEYS, f"checkpoint_N{n_clients}_seed{seed}{tag}.pkl")
    if os.path.exists(ckpt):                          # resume after an interruption
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        store, reg, w, rounds = st["store"], st["reg"], st["w"], st["rounds"]
        client_peak, all_verified = st["client_peak"], st["all_verified"]
        converged = bool(rounds) and rounds[-1]["converged"]
        LOG(f"  resumed from checkpoint after round {len(rounds)}", flush=True)
    else:
        store, reg = register_all(pool, n_clients, part_path, sdir)
        w = fl_core.init_model()
        rounds, converged, all_verified = [], False, True
        client_peak = {c: 0 for c in range(n_clients)}
    sizes = {c: len(store[c]) for c in store}
    LOG(f"  registration: {n_clients} clients, {sum(sizes.values())} rows, "
        f"{np.mean(reg['commit_s']):.1f} s/client to commit, server check {reg['check_s']:.0f} s", flush=True)

    def save_ckpt():
        with open(ckpt + ".tmp", "wb") as fh:
            pickle.dump({"store": store, "reg": reg, "w": w, "rounds": rounds, "client_peak": client_peak,
                         "all_verified": all_verified}, fh)
        os.replace(ckpt + ".tmp", ckpt)

    save_ckpt()
    run_start = time.perf_counter()
    for t in range(len(rounds), params["T_MAX"]):
        if converged:
            break
        round_start = time.perf_counter()
        eta_q = fp.eta_fp(params, t)
        w_bytes = w.astype(np.int64).tobytes()
        futs = [pool.submit(client_round, c, w_bytes, t, seed, params, part_path, sdir, byz.get(c), n_clients)
                for c in range(n_clients)]                                 # broadcast w(t)
        accepted, w_acc, n_acc, verify_each, reasons, meta, up = [], [], [], [], [], {}, []
        for f in as_completed(futs):                                       # Algorithm 3
            c, msg, m = f.result()
            meta[c] = m
            client_peak[c] = max(client_peak[c], m["peak_rss"])
            up.append(len(msg))
            w_i = np.frombuffer(msg[:d * 8], dtype=np.int64).copy()
            proof = msg[d * 8:]
            idx = [int(r) for j in range(params["J"])
                   for r in batch_indices(sizes[c], params["BATCH"], seed, c, t, j)]
            public = (w.tolist() + w_i.tolist() + [sizes[c], eta_q]
                      + [v for r in idx for v in store[c][r]])             # line 3: server's own store
            tv = time.perf_counter()
            ok, why = zksnark.verify(vk, public, proof)                   # lines 4-5
            verify_each.append(time.perf_counter() - tv)
            if ok:
                accepted.append(c)
                w_acc.append(w_i)
                n_acc.append(sizes[c])
            else:
                reasons.append((c, why))
        if not accepted:
            raise RuntimeError(f"round {t + 1}: no proof accepted {reasons}")
        all_verified &= len(accepted) == n_clients - len(byz)
        order = np.argsort(accepted)                                       # aggregate in client order
        t_agg = time.perf_counter()
        w_new = fl_core.aggregate([w_acc[k] for k in order], [n_acc[k] for k in order])
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        agg_s = time.perf_counter() - t_agg
        round_s = time.perf_counter() - round_start
        w = w_new
        cl = [meta[c] for c in range(n_clients)]
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta,
               "converged": bool(converged), "accepted": len(accepted), "rejected": sorted(reasons),
               "accepted_clients": sorted(accepted),
               "prove_failed": {c: meta[c]["prove_failed"] for c in meta if meta[c].get("prove_failed")},
               "client_train_s": [m["train_s"] for m in cl],
               "client_witness_s": [m["witness_s"] for m in cl],
               "client_prove_s": [m["prove_s"] for m in cl],
               "verify_s": float(sum(verify_each)), "verify_each_s": verify_each, "agg_s": agg_s,
               "round_s": round_s,
               # one machine per client: all prove in parallel, then the server verifies all
               "round_parallel_s": max(m["train_s"] + m["prove_s"] for m in cl) + sum(verify_each) + agg_s,
               "up_bytes_per_client": up, "proof_bytes": up[0] - d * 8,
               "down_bytes_per_client": 16 + d * 8}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        rej = {c for c, _ in reasons}
        byz_note = (f", Byzantine rejected {len(rej & set(byz))}/{len(byz)}, honest rejected {len(rej - set(byz))}"
                    if byz else "")
        LOG(f"  round {t + 1:2d}: prove {np.mean(rec['client_prove_s']):5.1f} s/client, "
            f"verify {rec['verify_s']:5.1f} s ({len(accepted)}/{n_clients} ok{byz_note}), "
            f"round {round_s:6.1f} s, delta {delta:.4f}, AUC {rec['auc']:.4f}", flush=True)
        save_ckpt()
    total_s = time.perf_counter() - run_start
    pool.shutdown()
    shutil.rmtree(sdir, ignore_errors=True)                                # simulated client secrets
    os.remove(ckpt)
    res = {"rounds": rounds, "w_final": w.tolist(), "total_s": total_s,
           "client_peak_rss": [client_peak[c] for c in range(n_clients)],
           "server_peak_rss": peak_rss_bytes(), "converged": bool(converged),
           "all_verified": bool(all_verified), "registration": reg, "workers": workers}
    out = summarize(res, n_clients, seed, params, setup)
    if byz:
        import byzantine as bz
        det = bz.detection(byz, n_clients, [{c for c, _ in r["rejected"]} for r in rounds])
        s = out["summary"]
        out["byzantine"] = {str(c): a for c, a in byz.items()}
        out["detection"] = det
        per_attack = {}
        for c, a in byz.items():
            d = per_attack.setdefault(a, {"clients": [], "rejected": 0, "submitted": 0, "checks": {}})
            d["clients"].append(c)
            for r in rounds:
                d["submitted"] += 1
                for cc, why in r["rejected"]:
                    if cc == c:
                        d["rejected"] += 1
                        d["checks"][why] = d["checks"].get(why, 0) + 1
        out["per_attack"] = per_attack
        s.update({"byzantine_clients": len(byz), "byzantine_fraction": len(byz) / n_clients,
                  "proofs_accepted": sum(r["accepted"] for r in rounds),
                  "byzantine_aggregated": det["fn"], "honest_rejected": det["fp"],
                  "detection_rate": det["detection_rate"], "false_positive_rate": det["false_positive_rate"],
                  "honest_all_verified": det["fp"] == 0, "byzantine_all_rejected": det["fn"] == 0})
    return out


def summarize(res, n_clients, seed, params, setup):
    from run_snark import summarize as base
    out = base(res, n_clients, seed, params, setup)
    rounds, reg, s = res["rounds"], res["registration"], out["summary"]
    s["round_parallel_s"] = float(np.mean([r["round_parallel_s"] for r in rounds]))
    s["total_parallel_min"] = float(sum(r["round_parallel_s"] for r in rounds) / 60.0)
    s["workers"] = res["workers"]
    s["data_commitments"] = True
    s["register_commit_s"] = float(np.mean(reg["commit_s"]))
    s["register_check_s"] = float(reg["check_s"])
    s["register_kb_per_client"] = float(np.mean(reg["bytes"]) / 1024)
    s["public_inputs"] = setup["public"]
    out["registration"] = {k: v for k, v in reg.items() if k != "peak_rss"}
    return out


def save(result, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"snark_N{result['N']}_seed{result['seed']}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    return path


# --------------------------------------------------------------------------- probe
def probe(n_clients):
    """Time and peak RAM of one client's prover (decides --workers)."""
    from client_data import write_partitions
    ensure_keys()
    part_path = os.path.join(KEYS_DIR, f"partitions_N{n_clients}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, n_clients)
    sdir = os.path.join(CKEYS, "probe")
    os.makedirs(sdir, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=ctx, max_tasks_per_child=1) as pool:
        _, payload, cs, rss0 = pool.submit(client_register, 0, part_path, sdir).result()
        w = np.zeros(config.D, dtype=np.int64).tobytes()
        _, msg, m = pool.submit(client_round, 0, w, 0, 0, config.load_params(), part_path, sdir).result()
    shutil.rmtree(sdir, ignore_errors=True)
    print(f"register: {cs:.1f} s, {len(payload) / 1024:.1f} KB, peak {rss0 / 2**20:.0f} MB")
    print(f"round: train {m['train_s']:.3f} s, witness {m['witness_s']:.1f} s, prove {m['prove_s']:.1f} s, "
          f"peak RAM {m['peak_rss'] / 2**20:.0f} MB, message {len(msg)} B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, default=50)
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--byzantine", type=float, default=0.0, help="fraction of Byzantine clients, e.g. 0.3")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.probe:
        probe(args.clients)
        return
    out_dir = args.out or os.path.join(SNARK_DIR, f"{round(args.byzantine * 100)}_percent_byzantine")
    for seed in args.seed:
        byz = None
        if args.byzantine > 0:
            import byzantine as bz
            byz = bz.assign(args.clients, seed, args.byzantine)
        LOG(f"=== zk-SNARK FL with data commitments  N={args.clients}  seed={seed}  "
            f"workers={args.workers}  Byzantine={sorted(byz.items()) if byz else 'none'} ===", flush=True)
        res = run(args.clients, seed, args.workers, byz=byz)
        path = save(res, out_dir)
        s = res["summary"]
        LOG(f"[snark] N={res['N']} seed={seed} R={s['rounds']} AUC={s['auc']:.4f} F1={s['f1']:.4f} "
            f"prove={s['prove_s']:.1f} s verify/round={s['verify_s']:.1f} s round={s['round_s']:.1f} s "
            f"(one machine per client: {s['round_parallel_s']:.1f} s) all verified={s['all_verified']} "
            f"->  {path}", flush=True)


if __name__ == "__main__":
    main()
