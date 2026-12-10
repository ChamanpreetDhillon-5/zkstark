"""zk-STARK FL with derived batch indices (stark/stark_algo.docx): Setup, CTPG, SVA, CVG with
N = 50 honest clients -- PURE-PYTHON ENGINE, protocol v4 (stark/prf/pure_python_v2).

Security parameters (v2): standard Plonky2 Poseidon (width 12) and 4-element (256-bit) digests for
C_i, R_A and the AIR Merkle paths; 128-bit salts; H(pi) as 256 bits; 55 FRI queries by default
(--queries 148: proven 100 bits); salts and zero-knowledge masking from os.urandom; and a public
random beacon beta (256 bits) fixed after registration and included in the round randomness
r(t) = H(w(t), t, beta).
v3: domain-separated hashing, the id and size lists in the statement of pi_a, no broadcast of updates.
v4: committed updates. The statement of pi_i holds c_i = Poseidon(w_i(t+1), rho_i) instead of the
update, the leaves of R_A hold c_i, and pi_a recomputes c_i from the updates it aggregates; so CVG
can verify the client proof of every leaf of A (--audit all, the default) without seeing an update.

CTPG step 4: the batch indices are S_{j,b} <- H(C_i, r(t), j, ctr) mod n_i (prf.py) instead of a
seeded sampler. The client trains on those rows and the verifier recomputes them from public
values. No seed is used.

numpy is used only by the FL code shared with plain
FL and SNARK FL (data split, local training, FedAvg check, AUC) and for statistics, as in the
SNARK run; every STARK computation (registration tree, witness, prover, verifier, aggregation
proof, CVG) is pure Python, so the timings compare with the pure-Python zk-SNARK.

  Setup : every client quantizes its data, draws a secret salt per row and registers the
          Poseidon Merkle root C_i of its rows (id_i, C_i, n_i); salts and data stay local.
          After all registrations the server publishes the beacon beta
  CTPG  : each round every client trains J steps on its rows at the derived batch indices, draws a
          fresh salt rho_i, commits c_i = Poseidon(w_i(t+1), rho_i) and proves the training with a
          zk-STARK (air_client.py) whose statement holds c_i; sends (w_i(t+1), rho_i, pi_i) to the server
  SVA   : the server checks the opening of c_i, verifies every pi_i, aggregates the accepted updates
          (FedAvg) and proves the aggregation with a zk-STARK (air_agg.py): broadcasts w(t+1), pi_a, R_A
          and the id and size lists of A, and sends each client its path P_i; the updates stay with
          the server
  CVG   : at the start of its next task every client verifies pi_a, checks the id and size lists
          against the registry and its own leaf, and audits --audit leaves of A (default: all others):
          it asks the server for their leaf (id_j, c_j, n_j, H(pi_j)), proof and path and verifies the
          client proof against c_j, without learning the update
  Stop  : delta = ||w(t+1) - w(t)||_2 <= eps (real-valued weights) or T_max rounds

Same data split, fixed-point arithmetic, learning-rate schedule and stopping rule as before.
Every client task runs in its own fresh process; at most --workers at once. A checkpoint after
every round makes the run resumable.

    python run_stark.py --clients 50 --workers 7
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import multiprocessing as mp
import pickle
import random
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import pathsetup  # noqa: F401
import config
import fixedpoint as fp
import prf

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "all_honest", "work")
RESULTS = os.path.join(HERE, "all_honest", "results")
LOG = print
ENGINE = "pure Python (lists of ints; no numpy)"
VERSION = "v4"          # v3 (domain separation, id/size lists in pi_a, CVG audit) + committed updates
AUDIT_K = None          # leaves of A that every client audits in CVG (--audit); None = every other leaf


def new_rng():
    """Cryptographic randomness (os.urandom) for salts and zero-knowledge masking."""
    import gl
    return gl.SecureRng()


def registration_payload(c, root, n):
    import poseidon as ps
    return c.to_bytes(8, "little") + ps.to_bytes(root) + n.to_bytes(8, "little")


def parse_registration(payload):
    """(id_i, C_i, n_i) as sent in Setup: 8 + 32 + 8 bytes."""
    import poseidon as ps
    return (int.from_bytes(payload[:8], "little"), ps.from_bytes(payload[8:40]),
            int.from_bytes(payload[40:48], "little"))


def w_bytes_of(w):
    return struct.pack(f"<{len(w)}q", *[int(v) for v in w])


def pack_msg(w_i, rho, proof):
    """CTPG step 26: (w_i(t+1), rho_i, pi_i) to the server; 8 bytes per weight and per salt element."""
    return w_bytes_of(w_i) + struct.pack("<2Q", *[int(v) for v in rho]) + proof


def unpack_msg(msg, d):
    w_i = np.frombuffer(msg[:8 * d], dtype=np.int64).copy()
    rho = list(struct.unpack("<2Q", msg[8 * d:8 * d + 16]))
    return w_i, rho, msg[8 * d + 16:]


def audit_selection(k):
    """--audit: 'all' (every other leaf of A) or a number of leaves."""
    return None if str(k).lower() == "all" else int(k)


def peak_rss_bytes():
    import psutil
    mi = psutil.Process().memory_info()
    return int(getattr(mi, "peak_wset", mi.rss))


def batch_rows(root, w, t, n_i, params, beacon):
    """CTPG steps 2 and 4: r(t) = H(w(t), t, beta), S_{j,b} = H(C_i, r(t), j, ctr) mod n_i."""
    return prf.batch_rows(root, prf.round_rand(w, t, beacon), n_i, params["J"], params["BATCH"])


def local_train(w, Xq, y, p, rnd, idx):
    """fl_core.local_train (fixed point, same arithmetic) on the given batch rows: step j uses
    idx[j*B:(j+1)*B]. The STARK trace output is asserted equal to this result."""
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


def secret_path(sdir, c):
    return os.path.join(sdir, f"client{c}.pkl")


def load_salts(sdir, c):
    with open(secret_path(sdir, c), "rb") as fh:
        return pickle.load(fh)


def as_lists(X, y):
    """Shared-FL numpy rows -> Python ints (the STARK side works on Python ints only)."""
    return [[int(v) for v in r] for r in X.tolist()], [int(v) for v in y.tolist()]


def data_tree(X, y, salts):
    import air_client as ac
    import gl
    import poseidon as ps
    Xl, yl = as_lists(X, y)
    rows = [[v % gl.P for v in x] + [yv % gl.P] + [int(v) for v in s] for x, yv, s in zip(Xl, yl, salts)]
    return ps.Tree(ps.hash_rows(rows), ac.DEPTH)


# --------------------------------------------------------------------------- client side
def client_register(c, part_path, sdir):
    """Setup step 10: quantized data (already), secret 128-bit salts, Merkle root C_i."""
    import air_client as ac
    import gl
    from client_data import load_partition
    t0 = time.perf_counter()
    X, y = load_partition(part_path, c)
    r = gl.rand(ac.SALT * len(y), new_rng())
    salts = [r[ac.SALT * m:ac.SALT * (m + 1)] for m in range(len(y))]
    tree = data_tree(X, y, salts)
    with open(secret_path(sdir, c), "wb") as fh:                   # stays on the client
        pickle.dump(salts, fh)
    payload = registration_payload(c, tree.root, len(y))
    return c, payload, time.perf_counter() - t0, peak_rss_bytes()


def load_proof(ref):
    """A proof the server serves for the audit: the bytes, or the file the simulation keeps them in."""
    if isinstance(ref, str):
        with open(ref, "rb") as fh:
            return fh.read()
    return ref


def audit_leaves(pkg):
    """CVG audit: for every audited leaf (position, (id, c_j, n_j, H(pi_j)), pi_j, path) the server sent,
    check that the leaf is the one of the statement at that position and lies under R_A, that H(pi_j)
    is the digest of pi_j, and that pi_j verifies against x_j (built from public data and c_j, as in
    SVA). The leaf holds the commitment c_j, not the update. A missing or failing leaf is evidence
    against the server. Returns (ok, reason, checked)."""
    import air_agg as aa
    import poseidon as ps
    for pos, leaf, ref, path in pkg["audit"]:
        cid, c_j, n_j, hpi = leaf
        proof = load_proof(ref)
        if int(cid) not in pkg["registry"]:
            return False, f"leaf {pos} has the unregistered id {cid}", len(pkg["audit"])
        if proof is None:
            return False, f"server did not deliver the proof of leaf {pos}", len(pkg["audit"])
        if int(pkg["ids"][pos]) != int(cid) or int(pkg["sizes"][pos]) != int(n_j):
            return False, f"leaf {pos} differs from the statement of pi_a", len(pkg["audit"])
        if aa.proof_hash(proof) != list(hpi) or not ps.verify_path(ps.hash_elems(aa.leaf_elems(*leaf)), pos,
                                                                 path, pkg["root"]):
            return False, f"leaf {pos} not under R_A", len(pkg["audit"])
        ok, why = server_verify(pkg["registry"], np.array(pkg["w_prev"], dtype=np.int64), c_j, proof,
                                pkg["params"], int(cid), pkg["t"], pkg["beacon"])
        if not ok:
            return False, f"proof of leaf {pos} (client {cid}) rejected: {why}", len(pkg["audit"])
    return True, "ok", len(pkg["audit"])


def run_cvg(c, pkg):
    """CVG: verify pi_a, the registry check of the id and size lists, the own leaf (a client the server
    excluded is not in the lists and finds inclusion False; a listed client must find its own leaf) and
    the audit of the other leaves."""
    import air_agg as aa
    t0 = time.perf_counter()
    res = aa.cvg_check(pkg["w"], pkg["root"], pkg["ids"], pkg["sizes"], pkg["t"], pkg["proof"],
                       pkg["leaf"], pkg["pos"], pkg["path"], {i: r["n"] for i, r in pkg["registry"].items()}, c)
    t1 = time.perf_counter()
    a_ok, a_why, a_n = audit_leaves(pkg)
    res.update({"audit_ok": a_ok, "audit_reason": a_why, "audit_checked": a_n, "audit_s": time.perf_counter() - t1,
                "cvg_s": time.perf_counter() - t0})
    if not a_ok:
        res.update(accept=False, reason=a_why)
    if not res["accept"]:
        raise RuntimeError(f"client {c}: CVG rejected the aggregation ({res['reason']})")
    return res


def serve_proofs(pkg, folder):
    """The server keeps the client proofs of A for the audit. The simulation stores them as files, which
    the client processes read when they audit, so that no proof travels through the process pool."""
    os.makedirs(folder, exist_ok=True)
    files = []
    for k, pr in enumerate(pkg["proofs"]):
        f = os.path.join(folder, f"leaf{k}.bin")
        with open(f, "wb") as fh:
            fh.write(pr)
        files.append(f)
    return files


def cvg_package(pkg, c, k, rng, files=None):
    """What client c receives for CVG: the broadcast of SVA, its own path and, for the audit, the leaves at
    k positions of A chosen at random after A is fixed (the client's choice; drawn here with fresh
    randomness on its behalf; k = None: every other leaf) together with their proofs and paths. The own
    leaf is the one the client knows from its CTPG; with the honest server simulated here it equals the
    server's leaf at that position."""
    import air_agg as aa
    own = pkg["pos_of"].get(c)
    others = [p for p in range(len(pkg["ids"])) if p != own]
    picks = others if k is None else sorted(rng.sample(others, min(k, len(others))))
    out = {key: pkg[key] for key in ("w", "root", "ids", "sizes", "t", "proof", "registry", "w_prev", "params",
                                     "beacon")}
    out.update(leaf=aa.leaf_elems(*pkg["leaves"][own]) if own is not None else None, pos=own,
               path=pkg["paths"][own] if own is not None else None,
               audit=[(p, pkg["leaves"][p], files[p] if files else pkg["proofs"][p], pkg["paths"][p])
                      for p in picks])
    return out


def cvg_bytes(pkg, cpkg):
    """Bytes client c downloads for CVG: broadcast (w(t+1), pi_a, R_A, id and size lists, t), its path,
    and the audited leaves (id, c_j, n_j, H(pi_j)) with their proofs and paths."""
    nA, d = len(pkg["ids"]), len(pkg["w"])
    path_b = 32 * len(pkg["paths"][0])
    leaf_b = 8 * 2 + 32 + 32
    return (8 * d + len(pkg["proof"]) + 32 + 16 * nA + 8 + path_b
            + sum(len(pkg["proofs"][p]) + leaf_b + path_b for p, _, _, _ in cpkg["audit"]))


def client_cvg_only(c, pkg):
    res = run_cvg(c, pkg)
    return c, res, peak_rss_bytes()


def client_round(c, w_bytes, rnd, params, part_path, sdir, beacon, cvg_pkg=None):
    """CVG on the previous aggregation (if any), then CTPG for round rnd."""
    import air_client as ac
    import gl
    import stark
    from client_data import load_partition
    cvg = run_cvg(c, cvg_pkg) if cvg_pkg is not None else None
    w = np.frombuffer(w_bytes, dtype=np.int64).copy()
    X, y = load_partition(part_path, c)
    salts = load_salts(sdir, c)
    rng = new_rng()
    tree = data_tree(X, y, salts)
    t0 = time.perf_counter()
    idx = batch_rows(tree.root, w, rnd, len(y), params, beacon)              # CTPG steps 2, 4
    w_i = local_train(w, X, y, params, rnd, idx)                              # CTPG steps 1-6 (plain)
    t1 = time.perf_counter()
    eta, tau = fp.eta_fp(params, rnd), fp.const(params["TAU"])
    Xl, yl = as_lists(X, y)
    rho = gl.rand(ac.SALT, rng)                                               # salt of the update commitment
    air = ac.ClientAIR(params["J"], params["BATCH"])
    air.set_public(w, ac.commit_update(w_i, rho), tree.root, len(y), eta, tau, rnd, c, beacon)
    assert air.pub["idx"] == idx
    trace, w_out = air.build_trace(w, [Xl[r] for r in idx], [yl[r] for r in idx], [salts[r] for r in idx],
                                   [tree.path(r) for r in idx], eta, tau, rng, rho)
    assert w_out == w_i.tolist()
    t2 = time.perf_counter()
    st = {}
    proof = stark.prove(air, trace, rng, st)                                  # CTPG steps 7-25
    t3 = time.perf_counter()
    msg = pack_msg(w_i, rho, proof)                                           # CTPG step 26
    return c, msg, {"train_s": t1 - t0, "witness_s": t2 - t1, "prove_s": t3 - t1, "stark": st,
                    "peak_rss": peak_rss_bytes(), "cvg": cvg}


# --------------------------------------------------------------------------- server side
def register_all(pool, n_clients, part_path, sdir):
    import air_agg as aa
    store, stats = {}, {"commit_s": [], "bytes": [], "peak_rss": []}
    t0 = time.perf_counter()
    futs = [pool.submit(client_register, c, part_path, sdir) for c in range(n_clients)]
    for f in as_completed(futs):
        c, payload, cs, rss = f.result()
        cid, root, n_i = parse_registration(payload)
        if not 1 <= n_i <= aa.N_I_MAX:                                       # Setup: bound on the declared size
            raise ValueError(f"client {cid}: n_i = {n_i} outside [1, {aa.N_I_MAX}], registration refused")
        store[cid] = {"root": root, "n": n_i}
        stats["commit_s"].append(cs)
        stats["bytes"].append(len(payload))
        stats["peak_rss"].append(rss)
    stats["wall_s"] = time.perf_counter() - t0
    return store, stats


def server_verify(store, w, c_i, proof, params, c, t, beacon):
    """SVA step 4 (and the CVG audit): pi_i against x_i with the commitment c_i (in SVA computed by the
    server from the received (w_i(t+1), rho_i), in the audit taken from the leaf); the batch indices
    are recomputed from the registered C_i and r(t)."""
    import air_client as ac
    import stark
    air = ac.ClientAIR(params["J"], params["BATCH"])
    air.set_public(w, c_i, store[c]["root"], store[c]["n"], fp.eta_fp(params, t), fp.const(params["TAU"]), t, c,
                   beacon)
    return stark.verify(air, proof)


def registry_of(store):
    """The public registration list {id: (C_i, n_i)} of Setup."""
    return {c: {"root": s["root"], "n": s["n"]} for c, s in store.items()}


def server_aggregate(accepted, t, registry, w_prev, params, beacon):
    """SVA steps 5-22: FedAvg of the accepted updates (c, w_i, n_i, pi_i, rho_i) and its proof pi_a. The
    package holds the broadcast of step 22 (w(t+1), pi_a, R_A, the id and size lists, t), every
    client's path and, kept by the server for the CVG audit, the leaves (id, c_i, n_i, H(pi_i)) and
    proofs of A. `registry` ({id: (C_i, n_i)}), w(t), the parameters and the beacon are public; they
    are carried so that the client processes have them."""
    import air_agg as aa
    import stark
    rng = new_rng()
    acc = sorted(accepted, key=lambda r: r[0])
    clients = [(c, w_i.tolist(), n_i, aa.proof_hash(proof), rho) for c, w_i, n_i, proof, rho in acc]
    air = aa.AggAIR()
    t0 = time.perf_counter()
    trace, w_new, tree, leaves = air.build(clients, rng, t)
    st = {}
    proof_a = stark.prove(air, trace, rng, st)
    prove_s = time.perf_counter() - t0
    pkg = {"w": w_new, "root": tree.root, "ids": [c[0] for c in clients], "sizes": [c[2] for c in clients],
           "t": t, "proof": proof_a, "registry": dict(registry), "w_prev": [int(v) for v in w_prev],
           "params": params, "beacon": beacon,
           "leaves": leaves, "proofs": [a[3] for a in acc],
           "paths": [tree.path(k) for k in range(len(clients))],
           "pos_of": {c[0]: k for k, c in enumerate(clients)}}
    return np.array(w_new, dtype=np.int64), pkg, prove_s, st


def run(n_clients, workers, params=None, audit_k=AUDIT_K):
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

    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1)
    ckpt = os.path.join(WORK, f"checkpoint_N{n_clients}.pkl")
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            st = pickle.load(fh)
        store, reg, w, rounds, pkg = st["store"], st["reg"], st["w"], st["rounds"], st["pkg"]
        beacon = st["beacon"]
        client_peak, all_verified = st["client_peak"], st["all_verified"]
        converged = bool(rounds) and rounds[-1]["converged"]
        LOG(f"  resumed from checkpoint after round {len(rounds)}", flush=True)
    else:
        store, reg = register_all(pool, n_clients, part_path, sdir)
        beacon = prf.new_beacon()                       # published after every C_i is registered
        w = fl_core.init_model()
        rounds, converged, all_verified, pkg = [], False, True, None
        client_peak = {c: 0 for c in range(n_clients)}
    LOG(f"  registration: {n_clients} clients, {sum(s['n'] for s in store.values())} rows, "
        f"{np.mean(reg['commit_s']):.2f} s/client (Merkle root of salted rows), "
        f"{np.mean(reg['bytes']):.0f} B sent per client", flush=True)

    def save_ckpt():
        with open(ckpt + ".tmp", "wb") as fh:
            pickle.dump({"store": store, "reg": reg, "w": w, "rounds": rounds, "pkg": pkg, "beacon": beacon,
                         "client_peak": client_peak, "all_verified": all_verified}, fh)
        os.replace(ckpt + ".tmp", ckpt)

    def record_cvg(results):
        prev = rounds[-1]
        cs = sorted(results)
        prev["cvg_s"] = [results[c]["cvg_s"] for c in cs]
        prev["audit_s"] = [results[c]["audit_s"] for c in cs]
        prev["audit_checked"] = sum(results[c]["audit_checked"] for c in cs)
        prev["audit_ok"] = all(results[c]["audit_ok"] for c in cs)
        prev["cvg_inclusion"] = all(results[c]["inclusion"] for c in cs)
        prev["cvg_accept"] = all(results[c]["accept"] for c in cs)
        prev["round_parallel_s"] = prev["round_parallel_pre_cvg_s"] + max(prev["cvg_s"])

    def cvg_packages():
        """Per-client CVG packages of the last aggregation (with the audited leaves); records the bytes."""
        files = serve_proofs(pkg, audit_dir)
        cpk = {c: cvg_package(pkg, c, audit_k, audit_rng, files) for c in range(n_clients)}
        rounds[-1]["down_bytes_per_client"] = [cvg_bytes(pkg, cpk[c]) for c in range(n_clients)]
        return cpk

    save_ckpt()
    for t in range(len(rounds), params["T_MAX"]):
        if converged:
            break
        round_start = time.perf_counter()
        w_bytes = w.astype(np.int64).tobytes()
        cpk = cvg_packages() if pkg is not None else {}
        futs = [pool.submit(client_round, c, w_bytes, t, params, part_path, sdir, beacon, cpk.get(c))
                for c in range(n_clients)]                                  # broadcast w(t) (+ CVG package)
        accepted, verify_each, reasons, meta, up, proof_len = [], [], [], {}, [], []
        for f in as_completed(futs):                                        # SVA steps 1-4
            c, msg, m = f.result()
            meta[c] = m
            client_peak[c] = max(client_peak[c], m["peak_rss"])
            up.append(len(msg))
            w_i, rho, proof = unpack_msg(msg, d)
            proof_len.append(len(proof))
            tv = time.perf_counter()
            ok, why = server_verify(store, w, ac.commit_update(w_i, rho), proof, params, c, t, beacon)
            verify_each.append(time.perf_counter() - tv)
            if ok:
                accepted.append((c, w_i, store[c]["n"], proof, rho))
            else:
                reasons.append((c, why))
        if pkg is not None:
            record_cvg({c: meta[c]["cvg"] for c in meta})
        if not accepted:
            raise RuntimeError(f"round {t + 1}: no proof accepted {reasons}")
        all_verified &= len(accepted) == n_clients
        t_agg = time.perf_counter()
        w_new, pkg, agg_prove_s, agg_st = server_aggregate(accepted, t, registry_of(store), w, params,
                                                           beacon)              # SVA steps 5-22
        ref = fl_core.aggregate([a[1] for a in sorted(accepted, key=lambda r: r[0])],
                                [a[2] for a in sorted(accepted, key=lambda r: r[0])])
        assert np.array_equal(ref, w_new), "aggregation trace != FedAvg"
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        agg_s = time.perf_counter() - t_agg - agg_prove_s
        round_s = time.perf_counter() - round_start
        w = w_new
        cl = [meta[c] for c in range(n_clients)]
        rec = {"round": t + 1, "eta": config.eta_at(params, t), "delta": delta,
               "converged": bool(converged), "accepted": len(accepted), "rejected": sorted(reasons),
               "client_train_s": [m["train_s"] for m in cl],
               "client_witness_s": [m["witness_s"] for m in cl],
               "client_prove_s": [m["prove_s"] for m in cl],
               "client_commit_s": [m["stark"]["commit_s"] for m in cl],
               "client_compose_s": [m["stark"]["compose_s"] for m in cl],
               "client_fri_s": [m["stark"]["fri_s"] + m["stark"]["open_s"] for m in cl],
               "verify_s": float(sum(verify_each)), "verify_each_s": verify_each,
               "agg_s": agg_s, "agg_prove_s": agg_prove_s, "agg_proof_bytes": len(pkg["proof"]),
               "round_s": round_s,
               # one machine per client: all prove in parallel, the server verifies all and proves
               # the aggregation, then all clients run CVG in parallel (added when measured)
               "round_parallel_pre_cvg_s": max(m["train_s"] + m["prove_s"] for m in cl)
               + sum(verify_each) + agg_prove_s + agg_s,
               "up_bytes_per_client": up, "proof_bytes": proof_len[0],
               "down_bytes_per_client": []}                                 # set with the CVG packages
        rec["round_parallel_s"] = rec["round_parallel_pre_cvg_s"]
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        LOG(f"  round {t + 1:2d}: prove {np.mean(rec['client_prove_s']):5.1f} s/client, "
            f"verify {rec['verify_s']:5.1f} s ({len(accepted)}/{n_clients} ok), "
            f"aggregation proof {agg_prove_s:4.1f} s, round {round_s:6.1f} s, delta {delta:.4f}, "
            f"AUC {rec['auc']:.4f}", flush=True)
        save_ckpt()
    if "cvg_s" not in rounds[-1]:                                          # CVG of the final aggregation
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
    shutil.rmtree(sdir, ignore_errors=True)                                # simulated client secrets
    shutil.rmtree(audit_dir, ignore_errors=True)
    os.remove(ckpt)
    res = {"rounds": rounds, "w_final": w.tolist(), "total_s": total_s,
           "client_peak_rss": [client_peak[c] for c in range(n_clients)],
           "server_peak_rss": peak_rss_bytes(), "converged": bool(converged),
           "all_verified": bool(all_verified), "registration": reg, "workers": workers,
           "beacon": beacon, "audit_k": audit_k}
    return summarize(res, n_clients, params)


def summarize(res, n_clients, params):
    import air_agg as aa
    import air_client as ac
    import stark
    rounds, reg = res["rounds"], res["registration"]
    final = rounds[-1]
    gb = 1024 ** 3
    up = [b for r in rounds for b in r["up_bytes_per_client"]]
    prove = [s for r in rounds for s in r["client_prove_s"]]
    train = [s for r in rounds for s in r["client_train_s"]]
    air, agg = ac.ClientAIR(params["J"], params["BATCH"]), aa.AggAIR()
    summary = {
        "rounds": len(rounds), "converged": res["converged"], "all_verified": res["all_verified"],
        "auc": final["auc"], "f1": final["f1"], "acc": final["acc"], "loss": final["loss"],
        "train_s": float(np.mean(train)), "prove_s": float(np.mean(prove)),
        "witness_s": float(np.mean([s for r in rounds for s in r["client_witness_s"]])),
        "commit_s": float(np.mean([s for r in rounds for s in r["client_commit_s"]])),
        "compose_s": float(np.mean([s for r in rounds for s in r["client_compose_s"]])),
        "fri_s": float(np.mean([s for r in rounds for s in r["client_fri_s"]])),
        "verify_s": float(np.mean([r["verify_s"] for r in rounds])),
        "verify_per_proof_s": float(np.mean([s for r in rounds for s in r["verify_each_s"]])),
        "agg_s": float(np.mean([r["agg_s"] for r in rounds])),
        "agg_prove_s": float(np.mean([r["agg_prove_s"] for r in rounds])),
        "agg_proof_kb": float(np.mean([r["agg_proof_bytes"] for r in rounds]) / 1024),
        "cvg_s": float(np.mean([s for r in rounds for s in r["cvg_s"]])),
        "cvg_all_accepted": all(r["cvg_accept"] for r in rounds),
        "cvg_all_included": all(r["cvg_inclusion"] for r in rounds),
        "audit_k": "all" if res["audit_k"] is None else res["audit_k"],
        "audit_s": float(np.mean([s for r in rounds for s in r["audit_s"]])),
        "audit_leaves_checked": sum(r["audit_checked"] for r in rounds),
        "audit_leaves_per_client": sum(r["audit_checked"] for r in rounds) / (n_clients * len(rounds)),
        "audit_all_ok": all(r["audit_ok"] for r in rounds),
        "round_s": float(np.mean([r["round_s"] for r in rounds])),
        "total_min": float(res["total_s"] / 60.0),
        "round_parallel_s": float(np.mean([r["round_parallel_s"] for r in rounds])),
        "total_parallel_min": float(sum(r["round_parallel_s"] for r in rounds) / 60.0),
        "proving_overhead": float(np.mean([(a + b) / a for a, b in zip(train, prove)])),
        "proof_kb": rounds[0]["proof_bytes"] / 1024.0,
        "comm_client_kb": float(np.mean(up) / 1024.0),
        "down_client_kb": float(np.mean([b for r in rounds for b in r["down_bytes_per_client"]]) / 1024.0),
        "comm_total_mb": float(np.mean([sum(r["up_bytes_per_client"]) for r in rounds]) / 1024 ** 2),
        "peak_ram_client_gb": max(res["client_peak_rss"]) / gb,
        "peak_ram_all_gb": (sum(res["client_peak_rss"]) + res["server_peak_rss"]) / gb,
        "server_peak_ram_gb": res["server_peak_rss"] / gb,
        "proofs_total": len(rounds) * n_clients,
        "register_commit_s": float(np.mean(reg["commit_s"])),
        "register_bytes_per_client": float(np.mean(reg["bytes"])),
        "workers": res["workers"],
        "trusted_setup": False, "setup_s": 0.0,
        "trace_rows": air.N, "columns": air.layout.ncols(), "constraints": air.n_constraints,
        "agg_columns": agg.layout.ncols(), "agg_constraints": agg.n_constraints,
        "blowup": stark.BLOWUP, "queries": stark.QUERIES, "degree_bound": air.D,
        "field": "Goldilocks p = 2^64 - 2^32 + 1 (challenges in F_p2)",
        "hash": "Poseidon, Plonky2 Goldilocks instance (width 12, x^7, 8 full + 22 partial rounds)",
        "digest_bits": 256, "salt_bits": 128, "randomness": "os.urandom",
        "update_commitment": "c_i = Poseidon(w_i(t+1), rho_i), 128-bit rho_i",
        "fri_conjectured_bits": 2 * stark.QUERIES,
        "fri_proven_bits_plain_ali": stark.proven_bits(),
        "agg_trace_rows": agg.N,
    }
    summary["engine"] = ENGINE
    summary["version"] = VERSION
    summary["beacon_bits"] = 64 * prf.BEACON_LEN
    return {"method": "stark_prf_python", "N": n_clients,
            "batch_indices": "H(C_i, r(t), j, ctr) mod n_i, r(t) = H(w(t), t, beta), no seed",
            "beacon": [int(v) for v in res["beacon"]], "params": params, "summary": summary,
            "rounds": rounds, "w_final": res["w_final"],
            "registration": {k: v for k, v in reg.items() if k != "peak_rss"}}


def save(result, out_dir=RESULTS):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"stark_prf_py_N{result['N']}.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1)
    return path


def probe(n_clients, parallel=1):
    """Time and peak RAM of client tasks, `parallel` at once (decides --workers)."""
    from client_data import write_partitions
    os.makedirs(WORK, exist_ok=True)
    part_path = os.path.join(WORK, f"partitions_N{n_clients}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, n_clients)
    sdir = os.path.join(WORK, "probe")
    os.makedirs(sdir, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(parallel, mp_context=ctx, max_tasks_per_child=1) as pool:
        regs = [pool.submit(client_register, c, part_path, sdir) for c in range(parallel)]
        _, payload, cs, rss0 = regs[0].result()
        [r.result() for r in regs]
        w = np.zeros(config.D, dtype=np.int64).tobytes()
        t0 = time.perf_counter()
        outs = [f.result() for f in [pool.submit(client_round, c, w, 0, config.load_params(), part_path, sdir, prf.new_beacon())
                                     for c in range(parallel)]]
        wall = time.perf_counter() - t0
    shutil.rmtree(sdir, ignore_errors=True)
    m = outs[0][2]
    print(f"register: {cs:.2f} s, {len(payload)} B, peak {rss0 / 2**20:.0f} MB")
    print(f"round ({parallel} at once, wall {wall:.1f} s): train {m['train_s'] * 1e3:.1f} ms, "
          f"witness {m['witness_s']:.2f} s, prove {np.mean([o[2]['prove_s'] for o in outs]):.1f} s "
          f"(commit {np.mean([o[2]['stark']['commit_s'] for o in outs]):.1f}, "
          f"compose {np.mean([o[2]['stark']['compose_s'] for o in outs]):.1f}), "
          f"peak RAM {max(o[2]['peak_rss'] for o in outs) / 2**20:.0f} MB, message {len(outs[0][1]) / 1024:.0f} KB")


def use_queries(queries, results):
    """Select the FRI query count s for this process and its workers (before `stark` is imported) and
    return the results folder: `results` for the default s = 55, `results_s<s>` otherwise."""
    import sys
    if queries is None:
        return results
    assert "stark" not in sys.modules, "--queries must be applied before the engine is imported"
    os.environ["ZKFL_FRI_QUERIES"] = str(queries)
    return results if queries == 55 else f"{results}_s{queries}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, default=50)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--queries", type=int, default=None,
                    help="FRI queries (default 55 = 37 proven bits; 148 = 100 proven bits, 512-row traces)")
    ap.add_argument("--audit", type=audit_selection, default=AUDIT_K,
                    help="leaves of A each client audits in CVG: 'all' (default, every other leaf) or a number")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--parallel", type=int, default=1, help="probe: client tasks at once")
    ap.add_argument("--max-rounds", type=int, default=None, help="integration test only")
    ap.add_argument("--out", default=None, help="results folder (default: all_honest/results[_s<queries>])")
    args = ap.parse_args()
    out = use_queries(args.queries, RESULTS)
    args.out = args.out or out
    if args.probe:
        probe(args.clients, args.parallel)
        return
    params = config.load_params()
    if args.max_rounds:
        params["T_MAX"] = args.max_rounds
    LOG(f"=== zk-STARK FL {VERSION} (pure Python, derived batch indices, no seed)  N={args.clients}  "
        f"workers={args.workers}  FRI queries={os.environ.get('ZKFL_FRI_QUERIES', '55')}  "
        f"audit={args.audit or 'all'}  all clients honest ===", flush=True)
    res = run(args.clients, args.workers, params, args.audit)
    path = save(res, args.out)
    s = res["summary"]
    LOG(f"[stark-prf-py] N={res['N']} R={s['rounds']} AUC={s['auc']:.4f} F1={s['f1']:.4f} "
        f"prove={s['prove_s']:.1f} s verify/round={s['verify_s']:.1f} s round={s['round_s']:.1f} s "
        f"(one machine per client: {s['round_parallel_s']:.1f} s) all verified={s['all_verified']} "
        f"->  {path}", flush=True)

if __name__ == "__main__":
    main()
