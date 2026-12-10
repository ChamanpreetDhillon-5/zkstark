"""ZKFL-SNARK protocol (Algorithm 4): N client processes prove their local training in
parallel, a separate server process verifies every proof, aggregates the accepted updates
(FedAvg) and applies the L2 convergence rule.

Same data split, batches, fixed-point arithmetic, learning-rate schedule and stopping rule as
the plain FL baseline (FL/plain_fl), so the final model must be identical to plain FL.

    python run_snark.py --clients 20 --seed 0
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import psutil

import plainfl  # noqa: F401
import config
import fixedpoint as fp
from client_data import batch_indices

HERE = os.path.dirname(os.path.abspath(__file__))
SNARK_DIR = os.path.dirname(HERE)
RESULTS_DIR = os.path.join(SNARK_DIR, "results")
KEYS_DIR = os.path.join(SNARK_DIR, "keys")
PK_PATH = os.path.join(KEYS_DIR, "pk.pkl")
VK_PATH = os.path.join(KEYS_DIR, "vk.pkl")
SETUP_PATH = os.path.join(KEYS_DIR, "setup_stats.json")

HDR = np.dtype(np.int64)
WDT = np.int64
FLAG_CONTINUE, FLAG_STOP = 0, 1


def peak_rss_bytes():
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return int(mi.peak_wset)
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


# --------------------------------------------------------------------------- Algorithm 1 (one-time)
def ensure_setup(force=False):
    """Trusted setup for C_train; cached because the circuit does not change between runs."""
    import zksnark
    from circuit import setup_system
    if os.path.exists(PK_PATH) and os.path.exists(VK_PATH) and not force:
        with open(SETUP_PATH) as fh:
            return json.load(fh)
    os.makedirs(KEYS_DIR, exist_ok=True)
    print("trusted setup (Algorithm 1) ...", flush=True)
    t = time.perf_counter()
    cs = setup_system()
    pk, vk, stats = zksnark.keygen(cs)
    stats["setup_s"] = time.perf_counter() - t
    stats["pk_file_mb"] = stats["pk_mb"]
    zksnark.save_key(pk, PK_PATH)
    zksnark.save_key(vk, VK_PATH)
    p = config.load_params()
    stats["params"] = {k: p[k] for k in ("J", "BATCH", "TAU", "FRAC_BITS")}
    with open(SETUP_PATH, "w") as fh:
        json.dump(stats, fh, indent=1)
    print(f"setup done in {stats['setup_s']:.0f} s: {stats['constraints']} constraints, "
          f"pk {stats['pk_mb']:.1f} MB, vk {stats['vk_kb']:.1f} KB", flush=True)
    return stats


def local_train(w, Xq, y, p, seed, client, rnd):
    """Same as fl_core.local_train (numpy, fixed point); fl_core is not imported here to keep
    client processes free of sklearn. The circuit output is asserted equal to this result."""
    S = fp.SCALE
    eta_q, tau_q = fp.eta_fp(p, rnd), fp.const(p["TAU"])
    batch = p["BATCH"]
    w = w.copy()
    for j in range(p["J"]):
        b = batch_indices(len(y), batch, seed, client, rnd, j)
        Xb, yb = Xq[b], y[b]
        z = (Xb @ w) >> fp.FB
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * batch)
        ginf = int(np.abs(g).max())
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w = w - ((s * g) >> fp.FB)
    return w


# --------------------------------------------------------------------------- Algorithm 2 (client)
def client_main(conn, client_id, seed, params, part_path):
    import zksnark
    from circuit import build
    from client_data import batches_for, load_partition
    from r1cs import Builder
    pk = zksnark.load_key(PK_PATH)
    Xq, y = load_partition(part_path, client_id)
    n_i = len(y)
    conn.send({"ready": client_id})
    while True:
        msg = conn.recv_bytes()
        rnd, flag = np.frombuffer(msg[:16], dtype=HDR)
        if flag == FLAG_STOP:
            break
        rnd = int(rnd)
        w = np.frombuffer(msg[16:], dtype=WDT).copy()
        t0 = time.perf_counter()
        w_i = local_train(w, Xq, y, params, seed, client_id, rnd)          # lines 1-8
        t1 = time.perf_counter()
        cs = Builder("prove")                                             # lines 9-10: P, W
        out = build(cs, w.tolist(), w_i.tolist(), n_i, fp.eta_fp(params, rnd),
                    batches_for(Xq, y, params, seed, client_id, rnd))
        assert out == w_i.tolist()
        t2 = time.perf_counter()
        proof = zksnark.prove(pk, cs)                                     # lines 11-19
        t3 = time.perf_counter()
        del cs
        conn.send_bytes(w_i.astype(WDT).tobytes() + np.int64(n_i).tobytes() + proof)   # line 20
        conn.send({"train_s": t1 - t0, "witness_s": t2 - t1, "prove_s": t3 - t1})
    conn.send({"peak_rss": peak_rss_bytes()})
    conn.close()


# --------------------------------------------------------------------------- Algorithm 3 (server)
def server_main(conns, n_clients, seed, params, result_q):
    import data
    import fl_core
    import zksnark
    _, _, Xte, yte = data.load()
    vk = zksnark.load_key(VK_PATH)
    d = config.D
    for c in conns:
        c.recv()

    w = fl_core.init_model()
    rounds = []
    converged = False
    all_verified = True

    def broadcast(rnd, flag, w_vec):
        payload = np.array([rnd, flag], dtype=HDR).tobytes() + w_vec.astype(WDT).tobytes()
        for c in conns:
            c.send_bytes(payload)
        return len(payload)

    run_start = round_start = time.perf_counter()
    down_bytes = broadcast(0, FLAG_CONTINUE, w)
    for t in range(params["T_MAX"]):
        msgs, meta = [], []
        for c in conns:
            msgs.append(c.recv_bytes())
            meta.append(c.recv())
        eta_q = fp.eta_fp(params, t)
        accepted, w_acc, n_acc, verify_each, reasons = [], [], [], [], []
        t_ver = time.perf_counter()
        for i, msg in enumerate(msgs):
            w_i = np.frombuffer(msg[:d * 8], dtype=WDT).copy()
            n_i = int(np.frombuffer(msg[d * 8:d * 8 + 8], dtype=np.int64)[0])
            proof = msg[d * 8 + 8:]
            public = w.tolist() + w_i.tolist() + [n_i, eta_q]               # line 3
            tv = time.perf_counter()
            ok, why = zksnark.verify(vk, public, proof)                    # lines 4-5
            verify_each.append(time.perf_counter() - tv)
            if ok:                                                         # line 6
                accepted.append(i)
                w_acc.append(w_i)
                n_acc.append(n_i)
            else:
                reasons.append((i, why))
        verify_s = time.perf_counter() - t_ver
        if not accepted:                                                   # line 8
            raise RuntimeError(f"round {t + 1}: no proof accepted {reasons}")
        all_verified &= len(accepted) == n_clients

        t_agg = time.perf_counter()
        w_new = fl_core.aggregate(w_acc, n_acc)                            # lines 9-10
        delta = fl_core.l2_delta(w_new, w)                                 # line 11
        converged = delta <= params["EPS"]
        agg_s = time.perf_counter() - t_agg

        last = converged or t == params["T_MAX"] - 1
        bcast = broadcast(t + 1, FLAG_STOP if last else FLAG_CONTINUE, w_new)   # line 12
        now = time.perf_counter()
        round_s = now - round_start
        round_start = now
        w = w_new
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta,
               "converged": bool(converged), "accepted": len(accepted), "rejected": reasons,
               "client_train_s": [m["train_s"] for m in meta],
               "client_witness_s": [m["witness_s"] for m in meta],
               "client_prove_s": [m["prove_s"] for m in meta],
               "verify_s": verify_s, "verify_each_s": verify_each, "agg_s": agg_s,
               "round_s": round_s, "up_bytes_per_client": [len(m) for m in msgs],
               "proof_bytes": len(msgs[0]) - d * 8 - 8, "down_bytes_per_client": down_bytes}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        print(f"  round {t + 1:2d}: prove {np.mean(rec['client_prove_s']):5.1f} s/client, "
              f"verify {verify_s:5.1f} s ({len(accepted)}/{n_clients} ok), "
              f"round {round_s:5.1f} s, delta {delta:.4f}, AUC {rec['auc']:.4f}", flush=True)
        down_bytes = bcast
        if last:
            break
    total_s = time.perf_counter() - run_start
    client_peaks = [c.recv()["peak_rss"] for c in conns]
    result_q.put({"rounds": rounds, "w_final": w.tolist(), "total_s": total_s,
                  "client_peak_rss": client_peaks, "server_peak_rss": peak_rss_bytes(),
                  "converged": bool(converged), "all_verified": bool(all_verified)})


# --------------------------------------------------------------------------- Algorithm 4 (launcher)
def run(n_clients, seed, params=None):
    from client_data import write_partitions
    params = params or config.load_params()
    setup = ensure_setup()
    part_path = os.path.join(KEYS_DIR, f"partitions_N{n_clients}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, n_clients)
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(n_clients)]
    result_q = ctx.Queue()
    clients = [ctx.Process(target=client_main, args=(pipes[i][1], i, seed, params, part_path))
               for i in range(n_clients)]
    server = ctx.Process(target=server_main,
                         args=([p[0] for p in pipes], n_clients, seed, params, result_q))
    for p in clients:
        p.start()
    server.start()
    res = result_q.get()
    server.join()
    for p in clients:
        p.join()
    return summarize(res, n_clients, seed, params, setup)


def summarize(res, n_clients, seed, params, setup):
    rounds = res["rounds"]
    final = rounds[-1]
    gb = 1024 ** 3
    up = [b for r in rounds for b in r["up_bytes_per_client"]]
    train = [s for r in rounds for s in r["client_train_s"]]
    prove = [s for r in rounds for s in r["client_prove_s"]]
    overhead = [(a + b) / a for r in rounds for a, b in zip(r["client_train_s"], r["client_prove_s"])]
    summary = {
        "rounds": len(rounds),
        "converged": res["converged"],
        "all_verified": res["all_verified"],
        "auc": final["auc"], "f1": final["f1"], "acc": final["acc"], "loss": final["loss"],
        "train_s": float(np.mean(train)),
        "prove_s": float(np.mean(prove)),
        "witness_s": float(np.mean([s for r in rounds for s in r["client_witness_s"]])),
        "verify_s": float(np.mean([r["verify_s"] for r in rounds])),
        "verify_per_proof_s": float(np.mean([s for r in rounds for s in r["verify_each_s"]])),
        "agg_s": float(np.mean([r["agg_s"] for r in rounds])),
        "round_s": float(np.mean([r["round_s"] for r in rounds])),
        "total_min": float(sum(r["round_s"] for r in rounds) / 60.0),
        "proving_overhead": float(np.mean(overhead)),
        "proof_kb": rounds[0]["proof_bytes"] / 1024.0,
        "comm_client_kb": float(np.mean(up) / 1024.0),
        "comm_total_mb": float(np.mean([sum(r["up_bytes_per_client"]) for r in rounds]) / 1024 ** 2),
        "peak_ram_client_gb": max(res["client_peak_rss"]) / gb,
        "peak_ram_all_gb": (sum(res["client_peak_rss"]) + res["server_peak_rss"]) / gb,
        "proofs_total": len(rounds) * n_clients,
        "constraints": setup["constraints"], "domain": setup["domain"],
        "setup_s": setup["setup_s"], "pk_mb": setup["pk_mb"], "vk_kb": setup["vk_kb"],
    }
    return {"method": "snark", "N": n_clients, "seed": seed, "params": params,
            "summary": summary, "rounds": rounds, "w_final": res["w_final"]}


def save(result, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"snark_N{result['N']}_seed{result['seed']}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, default=20)
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--setup-only", action="store_true")
    args = ap.parse_args()
    if args.setup_only:
        ensure_setup(force=True)
        return
    for seed in args.seed:
        print(f"=== zk-SNARK FL  N={args.clients}  seed={seed} ===", flush=True)
        res = run(args.clients, seed)
        path = save(res)
        s = res["summary"]
        print(f"[snark] N={res['N']} seed={seed} R={s['rounds']} AUC={s['auc']:.4f} F1={s['f1']:.4f} "
              f"prove={s['prove_s']:.1f} s verify/round={s['verify_s']:.1f} s round={s['round_s']:.1f} s "
              f"all verified={s['all_verified']}  ->  {path}", flush=True)


if __name__ == "__main__":
    main()
