"""Cost of proven 100-bit FRI soundness with plain ALI (the prototype's ALI).

Proven query bound with plain ALI: ((1 + rho) / 2)^s = (5/8)^s at rate rho = 1/4, i.e. 0.678 bits per
query, so 100 bits need s = 148 queries (55 queries give about 37 bits). Zero knowledge needs the 2s
opened points to stay inside the random rows of the trace, so s = 148 needs 512-row traces for both
the client proof (64 batch rows) and the aggregation proof (50 clients).

Only the parameters change (stark.QUERIES and the trace length N); the AIR code, the prover and the
verifier are the ones of the runs. Five jobs run at the same time, so the s = 55 baselines are
measured under the same load as the s = 110 and s = 148 jobs:

    client proof, run setting (J = 2, B = 32, d = 24):  s = 55 (256 rows), 110 (512), 148 (512)
    aggregation proof, 50 clients, 480 rows each:      s = 55 (256 rows), 148 (512)

    python bench_proven100.py      ->  analysis/results/proven100.json
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import bench_scaling as bs  # noqa: E402  (puts the v2 engine on sys.path)

OUT = os.path.join(HERE, "results", "proven100.json")
CLIENT = [(2, 32, 24, 55), (2, 32, 24, 110), (2, 32, 24, 148)]
AGG = [(50, 55), (50, 148)]


def proven_bits(s, rho=0.25):
    return s * math.log2(2 / (1 + rho))


def agg_job(nA, queries):
    import numpy as np
    import psutil
    import stark
    stark.QUERIES = queries
    import air_agg as aa
    import config
    import run_stark as rs
    n_i = min(480, ((1 << aa.AggAIR().n_bits) - 1) // nA)            # N = sum n_i must fit the AIR range
    g = np.random.default_rng(nA)
    clients = [(c, [int(v) for v in g.integers(-2 ** 18, 2 ** 18, config.D)], n_i,
                aa.proof_hash(bytes([c % 256]) * 8), [int(v) for v in g.integers(0, 2 ** 62, 2)]) for c in range(nA)]
    rng = rs.new_rng()
    air = aa.AggAIR()                                                 # trace length from stark.trace_len
    t0 = time.perf_counter()
    trace, w_new, tree, _ = air.build(clients, rng, 0)
    proof = stark.prove(air, trace, rng)
    prove_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    air2 = aa.AggAIR()
    air2.set_public(w_new, tree.root, [c[0] for c in clients], [c[2] for c in clients], 0)
    ok, why = stark.verify(air2, proof)
    mi = psutil.Process().memory_info()
    return {"kind": "agg", "engine": rs.VERSION, "clients": nA, "rows_per_client": n_i, "queries": queries,
            "trace_rows": air.N,
            "columns": air.layout.ncols(), "constraints": air.n_constraints, "prove_s": prove_s,
            "verify_s": time.perf_counter() - t1, "proof_kb": len(proof) / 1024, "accepted": ok, "reason": why,
            "peak_ram_mb": getattr(mi, "peak_wset", mi.rss) / 2 ** 20}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(bs.WORK, exist_ok=True)
    part = os.path.join(bs.WORK, "partitions_N50.npz")
    if not os.path.exists(part):
        from client_data import write_partitions
        write_partitions(part, 50)
    ctx = mp.get_context("spawn")
    res = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(len(CLIENT) + len(AGG), mp_context=ctx, max_tasks_per_child=1) as pool:
        futs = {pool.submit(bs.client_job, *c): c for c in CLIENT}
        futs.update({pool.submit(agg_job, *a): a for a in AGG})
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:                                       # record and go on with the others
                print(f"FAILED {futs[f]}: {e!r}", flush=True)
                continue
            r["proven_bits_plain_ali"] = proven_bits(r["queries"])
            r["concurrent_jobs"] = len(CLIENT) + len(AGG)
            res.append(r)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
            with open(OUT, "w") as fh:
                json.dump(res, fh, indent=1)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
