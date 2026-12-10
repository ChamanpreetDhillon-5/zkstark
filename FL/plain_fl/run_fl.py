"""Plain FL protocol (Algorithm 4) with N client processes and a separate server process.

Each client is its own process (one thread), the server is another process, and they talk
over pipes with raw byte payloads so the communication size is the real serialized size.

Usage:
    python run_fl.py --clients 10 --seed 0
"""
import os

# one thread per process (must be set before numpy is imported; inherited by children)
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

import config
import data
import fl_core

HDR = np.dtype(np.int64)
WDT = np.int64                                  # fixed-point weights
FLAG_CONTINUE, FLAG_STOP = 0, 1


def peak_rss_bytes():
    """Peak resident memory of the current process."""
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):            # Windows
        return int(mi.peak_wset)
    import resource                          # Linux / macOS
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


# --------------------------------------------------------------------------- client process
def client_main(conn, client_id, idx, seed, params):
    Xtr, ytr, _, _ = data.load()                     # numpy cache only (no pandas / sklearn)
    X, y = Xtr[idx], ytr[idx]
    del Xtr, ytr
    Xc = fl_core.prepare_client_data(X)
    n_i = len(y)
    conn.send({"ready": client_id, "n_i": n_i})
    while True:
        msg = conn.recv_bytes()
        rnd, flag = np.frombuffer(msg[:16], dtype=HDR)
        if flag == FLAG_STOP:
            break
        w = np.frombuffer(msg[16:], dtype=WDT).copy()
        t0 = time.perf_counter()
        w_i = fl_core.local_train(w, Xc, y, params, seed, client_id, int(rnd))
        train_s = time.perf_counter() - t0
        conn.send_bytes(w_i.astype(WDT).tobytes() + np.int64(n_i).tobytes())   # (w_i(t+1), n_i)
        conn.send({"train_s": train_s})
    conn.send({"peak_rss": peak_rss_bytes()})
    conn.close()


# --------------------------------------------------------------------------- server process
def server_main(conns, n_clients, seed, params, result_q):
    Xtr, ytr, Xte, yte = data.load()
    d = config.D
    for c in conns:
        c.recv()                                    # wait until every client is ready

    w = fl_core.init_model()                        # Algorithm 1
    rounds = []
    converged = False

    def broadcast(rnd, flag, w_vec):
        payload = np.array([rnd, flag], dtype=HDR).tobytes() + w_vec.astype(WDT).tobytes()
        for c in conns:
            c.send_bytes(payload)
        return len(payload)

    run_start = time.perf_counter()
    round_start = time.perf_counter()
    down_bytes = broadcast(0, FLAG_CONTINUE, w)     # broadcast w(0)
    for t in range(params["T_MAX"]):
        w_locals, sizes, up_bytes, train_s = [], [], [], []
        for c in conns:
            msg = c.recv_bytes()
            up_bytes.append(len(msg))
            w_locals.append(np.frombuffer(msg[:d * 8], dtype=WDT).copy())
            sizes.append(int(np.frombuffer(msg[d * 8:], dtype=np.int64)[0]))
            train_s.append(c.recv()["train_s"])

        t_agg = time.perf_counter()                 # Algorithm 3
        w_new = fl_core.aggregate(w_locals, sizes)
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        agg_s = time.perf_counter() - t_agg

        last = converged or t == params["T_MAX"] - 1
        # broadcast w(t+1) and the converged flag (doubles as the start of round t+1)
        bcast_bytes = broadcast(t + 1, FLAG_STOP if last else FLAG_CONTINUE, w_new)
        now = time.perf_counter()
        round_s = now - round_start
        round_start = now

        w = w_new
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta,
               "converged": bool(converged),
               "client_train_s": train_s, "agg_s": agg_s, "verify_s": 0.0, "prove_s": None,
               "round_s": round_s, "up_bytes_per_client": up_bytes,
               "down_bytes_per_client": down_bytes}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))   # outside the timers
        rounds.append(rec)
        down_bytes = bcast_bytes
        if last:
            break
    total_s = time.perf_counter() - run_start

    client_peaks = [c.recv()["peak_rss"] for c in conns]
    result_q.put({"rounds": rounds, "w_final": w.tolist(), "total_s": total_s,
                  "client_peak_rss": client_peaks, "server_peak_rss": peak_rss_bytes(),
                  "converged": bool(converged), "sizes": sizes})


# --------------------------------------------------------------------------- launcher
def run(n_clients, seed, params=None):
    params = params or config.load_params()
    data.prepare()
    _, ytr, _, _ = data.load()
    parts = data.split_indices(ytr, n_clients)       # one stratified IID split per N
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(n_clients)]
    result_q = ctx.Queue()
    clients = [ctx.Process(target=client_main, args=(pipes[i][1], i, parts[i], seed, params))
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
    return summarize(res, n_clients, seed, params)


def summarize(res, n_clients, seed, params):
    rounds = res["rounds"]
    final = rounds[-1]
    gb = 1024 ** 3
    up = [b for r in rounds for b in r["up_bytes_per_client"]]
    train = [s for r in rounds for s in r["client_train_s"]]
    summary = {
        "rounds": len(rounds),
        "converged": res["converged"],
        "auc": final["auc"], "f1": final["f1"], "acc": final["acc"], "loss": final["loss"],
        "train_s": float(np.mean(train)),                      # per client per round
        "prove_s": None,
        "verify_s": 0.0,
        "agg_s": float(np.mean([r["agg_s"] for r in rounds])),
        "round_s": float(np.mean([r["round_s"] for r in rounds])),
        "total_min": float(sum(r["round_s"] for r in rounds) / 60.0),
        "proving_overhead": 1.0,
        "proof_kb": 0.0,
        "comm_client_kb": float(np.mean(up) / 1024.0),         # model + n_i (+ proof)
        "comm_total_mb": float(np.mean([sum(r["up_bytes_per_client"]) for r in rounds]) / 1024 ** 2),
        "peak_ram_client_gb": max(res["client_peak_rss"]) / gb,
        "peak_ram_all_gb": (sum(res["client_peak_rss"]) + res["server_peak_rss"]) / gb,
    }
    return {"method": "plain", "N": n_clients, "seed": seed, "params": params, "summary": summary,
            "rounds": rounds, "w_final": res["w_final"], "sizes": res["sizes"]}


def save(result, out_dir=config.RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{result['method']}_N{result['N']}_seed{result['seed']}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = run(args.clients, args.seed)
    path = save(res)
    s = res["summary"]
    print(f"[{res['method']}] N={res['N']} seed={res['seed']} R={s['rounds']} "
          f"AUC={s['auc']:.4f} F1={s['f1']:.4f} acc={s['acc']:.4f} "
          f"round={s['round_s'] * 1000:.1f} ms  ->  {path}")


if __name__ == "__main__":
    main()
