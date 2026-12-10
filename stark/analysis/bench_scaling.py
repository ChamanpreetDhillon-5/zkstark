"""Scaling of the zk-STARK FL proofs (engine v3, derived batch indices; the seeded engine has the
same AIR and prover). One proof per configuration, at most --workers proofs at once, so times compare
with the runs. Every record carries the engine version ("engine").

Client proof (CTPG), varying one parameter from the run setting (J = 2, B = 32, d = 24):
  samples per round J*B : 64, 128 (J = 4 or B = 64), 256, 512   (trace rows N = 256 .. 1024)
  model dimension d     : 24, 48, 96   (extra features = copies of the UCI features, other rows)
Aggregation proof (SVA): |A| = 16, 32, 64, 128 clients.

The AIR code is not changed: the benchmark only sets the trace length N (power of two with
J*B + 1 + 2*s <= N for s FRI queries) and, for d > 24, the module constants of the leaf length.

    python bench_scaling.py --workers 7                  # s = 55, plus one client proof at s = 110
    python bench_scaling.py --workers 7 --queries 148    # the reported setting, s = 148
Results: analysis/results/scaling.json (s = 55) or scaling_s<queries>.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.abspath(os.path.join(HERE, "..", "prf", "pure_python_v2"))
sys.path.insert(0, ENGINE)

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402

import pathsetup  # noqa: E402,F401
import config  # noqa: E402
import fixedpoint as fp  # noqa: E402
import gl  # noqa: E402

OUT = os.path.join(HERE, "results")
WORK = os.path.join(HERE, "work", "scaling")

CLIENT_CFGS = [  # (J, B, d)
    (2, 32, 24), (4, 32, 24), (2, 64, 24), (4, 64, 24), (8, 64, 24), (2, 32, 48), (2, 32, 96),
]
EXTRA_55 = [(2, 32, 24, 110)]  # with s = 55 only: the run setting with twice the queries
AGG_CFGS = [16, 32, 64, 128]


def client_job(J, B, d, queries):
    import psutil
    import stark
    stark.QUERIES = queries
    import poseidon as ps
    import air_client as ac
    import prf
    import run_stark as rs
    from client_data import load_partition
    part = os.path.join(WORK, "partitions_N50.npz")
    X0, y = load_partition(part, 0)
    if d != ac.D_FEAT:                                     # extra features: copies of the UCI ones
        ac.D_FEAT, ac.LEAF_LEN, ac.UPDATE_LEN = d, d + 1 + ac.SALT, d + ac.SALT
        ac.LEAF_PERMS = -(-ac.LEAF_LEN // ps.RATE)          # also holds the update sponge (d + 2 elements)
        feats = X0[:, :-1]
        reps = [np.roll(feats, 37 * i, axis=0) for i in range((d - 1) // feats.shape[1] + 1)]
        X0 = np.hstack([np.hstack(reps)[:, :d - 1], X0[:, -1:]])
    params = dict(config.load_params(), J=J, BATCH=B)
    rng = rs.new_rng()
    r = gl.rand(ac.SALT * len(y), rng)
    salts = [r[ac.SALT * m:ac.SALT * (m + 1)] for m in range(len(y))]
    tree = rs.data_tree(X0, y, salts)
    beacon = prf.new_beacon()
    w = np.zeros(d, dtype=np.int64)
    idx = rs.batch_rows(tree.root, w, 0, len(y), params, beacon)
    w_i = rs.local_train(w, X0, y, params, 0, idx)
    eta, tau = fp.eta_fp(params, 0), fp.const(params["TAU"])
    Xl, yl = rs.as_lists(X0, y)
    rho = gl.rand(ac.SALT, rng)
    c_i = ac.commit_update(w_i, rho)
    t0 = time.perf_counter()
    air = ac.ClientAIR(J, B, d)                            # trace length from stark.trace_len
    air.set_public(w, c_i, tree.root, len(y), eta, tau, 0, 0, beacon)
    trace, w_out = air.build_trace(w, [Xl[q] for q in idx], [yl[q] for q in idx], [salts[q] for q in idx],
                                   [tree.path(q) for q in idx], eta, tau, rng, rho)
    assert w_out == w_i.tolist()
    st = {}
    proof = stark.prove(air, trace, rng, st)
    prove_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    air2 = ac.ClientAIR(J, B, d)
    air2.set_public(w, c_i, tree.root, len(y), eta, tau, 0, 0, beacon)
    ok, why = stark.verify(air2, proof)
    verify_s = time.perf_counter() - t1
    mi = psutil.Process().memory_info()
    return {"kind": "client", "engine": rs.VERSION, "J": J, "B": B, "d": d, "queries": queries, "samples": J * B,
            "trace_rows": air.N,
            "columns": air.layout.ncols(), "constraints": air.n_constraints, "prove_s": prove_s,
            "commit_s": st.get("commit_s"), "compose_s": st.get("compose_s"), "fri_s": st.get("fri_s"),
            "verify_s": verify_s, "proof_kb": len(proof) / 1024, "accepted": ok, "reason": why,
            "peak_ram_mb": getattr(mi, "peak_wset", mi.rss) / 2 ** 20}


def air_n_bits():
    import air_agg as aa
    return aa.AggAIR().n_bits


def agg_job(nA):
    import psutil
    import stark
    import air_agg as aa
    import run_stark as rs
    if nA > 1 << aa.AGG_DEPTH:
        aa.AGG_DEPTH = (nA - 1).bit_length()
    rng = rs.new_rng()
    g = np.random.default_rng(nA)
    n_i = min(480, ((1 << air_n_bits()) - 1) // nA)              # N = sum n_i must fit the AIR range
    clients = [(c, [int(v) for v in g.integers(-2 ** 18, 2 ** 18, config.D)], n_i,
                aa.proof_hash(bytes([c % 256]) * 8), [int(v) for v in g.integers(0, 2 ** 62, 2)]) for c in range(nA)]
    air = aa.AggAIR()
    t0 = time.perf_counter()
    trace, w_new, tree, _ = air.build(clients, rng, 0)
    proof = stark.prove(air, trace, rng)
    prove_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    air2 = aa.AggAIR()
    air2.set_public(w_new, tree.root, [c[0] for c in clients], [c[2] for c in clients], 0)
    ok, why = stark.verify(air2, proof)
    mi = psutil.Process().memory_info()
    return {"kind": "agg", "engine": rs.VERSION, "queries": stark.QUERIES, "clients": nA, "rows_per_client": n_i,
            "trace_rows": air.N, "columns": air.layout.ncols(),
            "constraints": air.n_constraints, "prove_s": prove_s, "verify_s": time.perf_counter() - t1,
            "proof_kb": len(proof) / 1024, "accepted": ok, "reason": why,
            "peak_ram_mb": getattr(mi, "peak_wset", mi.rss) / 2 ** 20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--queries", type=int, default=55)
    args = ap.parse_args()
    os.environ["ZKFL_FRI_QUERIES"] = str(args.queries)                 # read by stark.py in the workers
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    from client_data import write_partitions
    part = os.path.join(WORK, "partitions_N50.npz")
    if not os.path.exists(part):
        write_partitions(part, 50)
    ctx = mp.get_context("spawn")
    cfgs = [c + (args.queries,) for c in CLIENT_CFGS] + (EXTRA_55 if args.queries == 55 else [])
    out = os.path.join(OUT, "scaling.json" if args.queries == 55 else f"scaling_s{args.queries}.json")
    res = json.load(open(out)) if os.path.exists(out) else []           # resume: keep finished configurations
    have = {(r["J"], r["B"], r["d"], r["queries"]) for r in res if r["kind"] == "client"}
    have_a = {r["clients"] for r in res if r["kind"] == "agg"}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        futs = {pool.submit(client_job, *c): c for c in sorted(cfgs, key=lambda c: -c[0] * c[1] * c[2] * c[3])
                if c not in have}
        futs.update({pool.submit(agg_job, n): n for n in AGG_CFGS if n not in have_a})
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:                                       # record and go on with the others
                print(f"FAILED {futs[f]}: {e!r}", flush=True)
                continue
            res.append(r)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            with open(out, "w") as fh:
                json.dump(res, fh, indent=1)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
