"""Soundness audit of the zk-STARK FL verifier (protocol v4), beyond the five Byzantine attacks.

    python audit_soundness.py --engine prf      # stark/prf/pure_python_v2 (derived batch indices)
    python audit_soundness.py --engine seed     # stark/pure_python_v2      (seeded batches)

Both engines share stark.py, air_agg.py, poseidon.py, gl.py and the constraints of
air_client.py (only set_public differs), and every part runs on both.

  A  proof tampering      one honest client proof (round 0) and one aggregation proof; every
                          proof field changed at random positions (+1 on a field element, or a bit
                          flip in a hash), plus random single-bit flips anywhere in the proof bytes.
                          Every changed proof must be rejected.
  B  public inputs        the honest proof checked against changed public inputs (each w(t)
                          coordinate, every element of the update commitment c_i, the commitment of
                          another update or of the same update with another salt, every C_i
                          element, n_i, eta, tau, t, client id, seed / every beacon element; for
                          pi_a: each w(t+1) coordinate, R_A, the id and size lists, t). Every one
                          must be rejected.
  C  cheating provers     the honest witness with one value changed in the way a
                          cheating client would change it (other feature value, flipped label,
                          other weights, wrong gradient, clip factor, update, prediction, a forged
                          Merkle sibling, a registered row other than the derived index, another
                          salt of the update commitment), then a full proof by the real prover;
                          each must be rejected. Control: a change in a zero-knowledge masking row
                          must still be accepted.
  D  aggregation server   a malicious server changes A and proves the aggregation honestly over it:
                          a new id, a duplicated id, a wrong size (all rejected by the CVG registry
                          check of the id and size lists of pi_a), a registered client's leaf
                          without a valid proof, another update under a client's own proof (both
                          rejected by the CVG audit of that leaf), the checking client's own leaf
                          replaced (rejected by its own-leaf check), and a leaf weight |w| = W_MAX
                          (no valid aggregation trace exists).
Results: analysis/results/audit_<engine>.json. The number of FRI queries comes from the environment
variable ZKFL_FRI_QUERIES (default 55); for another value the results go to audit_<engine>_s<queries>.json.
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
STARK = os.path.abspath(os.path.join(HERE, ".."))
ENGINES = {"prf": os.path.join(STARK, "prf", "pure_python_v2"), "seed": os.path.join(STARK, "pure_python_v2")}


def _engine_from_argv():
    e = "prf"
    if "--engine" in sys.argv:
        e = sys.argv[sys.argv.index("--engine") + 1]
    return e


ENGINE = os.environ.get("AUDIT_ENGINE") or _engine_from_argv()
os.environ["AUDIT_ENGINE"] = ENGINE                       # inherited by spawned workers
sys.path.insert(0, ENGINES[ENGINE])
sys.path.insert(1, HERE)

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import pathsetup  # noqa: E402,F401
import config  # noqa: E402
import fixedpoint as fp  # noqa: E402
import fl_core  # noqa: E402
import gl  # noqa: E402
import stark  # noqa: E402
import air_client as ac  # noqa: E402
import air_agg as aa  # noqa: E402
import run_stark as rs  # noqa: E402
from client_data import write_partitions, load_partition  # noqa: E402

N_CLIENTS = 50
WORK = os.path.join(HERE, "work", ENGINE)
OUT = os.path.join(HERE, "results")
SEED = 0
P = gl.P


# --------------------------------------------------------------------------- setup helpers
def part_path():
    p = os.path.join(WORK, f"partitions_N{N_CLIENTS}.npz")
    if not os.path.exists(p):
        os.makedirs(WORK, exist_ok=True)
        write_partitions(p, N_CLIENTS)
    return p


def sdir():
    d = os.path.join(WORK, "secrets")
    os.makedirs(d, exist_ok=True)
    return d


def honest_client(c, beacon):
    """Registration + one honest round-0 proof. Returns (store entry, w, w_i, rho_i, proof)."""
    params = config.load_params()
    _, payload, _, _ = rs.client_register(c, part_path(), sdir())
    cid, root, n_i = rs.parse_registration(payload)
    w = fl_core.init_model()
    if ENGINE == "prf":
        _, msg, _ = rs.client_round(c, w.tobytes(), 0, params, part_path(), sdir(), beacon)
    else:
        _, msg, _ = rs.client_round(c, w.tobytes(), 0, SEED, params, part_path(), sdir())
    w_i, rho, proof = rs.unpack_msg(msg, config.D)
    return {"root": root, "n": n_i}, w, w_i, rho, proof


def client_air(w0, c_i, root, n_i, t, c, rnd_key, params):
    air = ac.ClientAIR(params["J"], params["BATCH"])
    eta, tau = fp.eta_fp(params, t), fp.const(params["TAU"])
    if ENGINE == "prf":
        air.set_public(w0, c_i, root, n_i, eta, tau, t, c, rnd_key)
    else:
        idx = rs.batch_rows(n_i, params, rnd_key, c, t)
        air.set_public(w0, c_i, root, n_i, eta, tau, t, c, rnd_key, idx)
    return air


# --------------------------------------------------------------------------- A: proof tampering
def tamper_variants(proof, n_targeted, n_bitflips, rng):
    d = stark.unpack_proof(proof)
    out = []
    for name, kind in stark._FIELDS:
        for _ in range(n_targeted):
            e = dict(d)
            if kind == "B":
                b = bytearray(d[name])
                if not b:
                    continue
                i = rng.randrange(len(b))
                b[i] ^= 1 << rng.randrange(8)
                e[name] = bytes(b)
            else:
                shape, val = d[name]
                flat, shp = stark._flatten(val)
                i = rng.randrange(len(flat))
                flat = list(flat)
                flat[i] = (flat[i] + 1) % P
                e[name] = stark._reshape(flat, shape)
            ee = {k: (v[1] if isinstance(v, tuple) else v) for k, v in e.items()}
            out.append((f"field {name}", stark.pack_proof(ee)))
    for _ in range(n_bitflips):
        b = bytearray(proof)
        i = rng.randrange(len(b))
        b[i] ^= 1 << rng.randrange(8)
        out.append(("bit flip anywhere", bytes(b)))
    return out


def verify_client_job(args):
    label, proof, pubargs = args
    params = config.load_params()
    air = client_air(*pubargs, params)
    ok, why = stark.verify(air, proof)
    return label, ok, why


def verify_agg_job(args):
    label, proof, pubargs = args
    air = aa.AggAIR()
    air.set_public(*pubargs)
    ok, why = stark.verify(air, proof)
    return label, ok, why


def summarize(results, expect_accept=False):
    bad = [r for r in results if r[1] != expect_accept]
    by = Counter(r[0] for r in results)
    reasons = Counter(r[2].split(" (")[0] for r in results)
    return {"tested": len(results), "unexpected": len(bad), "unexpected_cases": [r[:2] for r in bad][:20],
            "by_kind": dict(by), "reasons": dict(reasons)}


# --------------------------------------------------------------------------- C: cheating provers
CHEATS = [
    # (label, column, row, k, how)
    ("other feature value (x)", "x", 5, 3, "+1"),
    ("flipped label (y)", "y", 7, 0, "flip"),
    ("other weights mid-step (w)", "w", 10, 0, "+1"),
    ("wrong gradient accumulation (acc)", "acc", 20, 2, "+1"),
    ("wrong gradient division (g)", "g", 31, 0, "+1"),
    ("wrong clip factor (c)", "c", 31, 0, "-1"),
    ("wrong update (u)", "u", 63, 5, "+1"),
    ("wrong prediction (z)", "z", 0, 0, "+1"),
    ("forged Merkle sibling (sib)", "sib", 3, 0, "+1"),
    ("registered row other than S", None, 12, 0, "swap"),
    ("other salt of the update commitment (rho)", "salt", 64, 0, "+1"),
    ("CONTROL: masking row 200 changed (must ACCEPT)", "w", 200, 0, "+1"),
]


def train_on_rows(w, X, y, params, rnd, rows):
    """fl_core.local_train (same fixed-point arithmetic) on explicitly given batch rows: step j uses
    rows[j*B:(j+1)*B]. Used for a cheating client that trains on rows other than S_i(t)."""
    S = fp.SCALE
    eta_q, tau_q = fp.eta_fp(params, rnd), fp.const(params["TAU"])
    batch = params["BATCH"]
    w = w.copy()
    for j in range(params["J"]):
        b = np.array(rows[j * batch:(j + 1) * batch])
        Xb, yb = X[b], y[b]
        z = (Xb @ w) >> fp.FB
        err = fp.sigmoid_poly(z) - yb * S
        g = (Xb.T @ err) // (S * batch)
        ginf = int(np.abs(g).max())
        c = S if ginf <= tau_q else (tau_q * S) // ginf
        s = (eta_q * c) >> fp.FB
        w = w - ((s * g) >> fp.FB)
    return w


def cheat_job(i, beacon):
    label, col, row, k, how = CHEATS[i]
    params = config.load_params()
    c = 0
    X, y = load_partition(part_path(), c)
    salts = rs.load_salts(sdir(), c)
    tree = rs.data_tree(X, y, salts)
    w = fl_core.init_model()
    eta, tau = fp.eta_fp(params, 0), fp.const(params["TAU"])
    Xl, yl = rs.as_lists(X, y)
    air = ac.ClientAIR(params["J"], params["BATCH"])
    rng = rs.new_rng()
    rho = gl.rand(ac.SALT, rng)
    if ENGINE == "prf":
        idx = rs.batch_rows(tree.root, w, 0, len(y), params, beacon)
        w_i = rs.local_train(w, X, y, params, 0, idx)
        air.set_public(w, ac.commit_update(w_i, rho), tree.root, len(y), eta, tau, 0, c, beacon)
    else:
        idx = rs.batch_rows(len(y), params, SEED, c, 0)
        w_i = fl_core.local_train(w, X, y, params, SEED, c, 0)
        air.set_public(w, ac.commit_update(w_i, rho), tree.root, len(y), eta, tau, 0, c, SEED, idx)
    use = list(idx)
    if how == "swap":                                     # a real registered row, valid path, wrong position
        other = next(r for r in range(len(y)) if r not in idx)
        use[row] = other
        saved = air.pub["idx"]
        air.pub["idx"] = use
        # the cheating client commits to the update it actually computes on these rows
        air.pub["c"] = [int(v) % P for v in ac.commit_update(train_on_rows(w, X, y, params, 0, use), rho)]
    trace, w_out = air.build_trace(w, [Xl[r] for r in use], [yl[r] for r in use], [salts[r] for r in use],
                                   [tree.path(r) for r in use], eta, tau, rng, rho)
    if how == "swap":
        air.pub["idx"], air._pcoef = saved, None
    else:
        g, base, cnt = air.layout.cols(col)
        cells = trace[g][base + k]
        cells[row] = (1 - cells[row]) % P if how == "flip" else (cells[row] + (1 if how == "+1" else -1)) % P
    t0 = time.perf_counter()
    violated, total = stark.check_trace(air, trace)
    proof = stark.prove(air, trace, rng)
    ok, why = stark.verify(air, proof)
    return {"cheat": label, "violated_constraints": len(violated), "accepted": ok, "reason": why,
            "expected": "accept" if label.startswith("CONTROL") else "reject",
            "as_expected": ok == label.startswith("CONTROL"), "prove_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- D: malicious aggregator
BYZ_ID = 3          # a registered client whose update the server includes without a valid proof


def aggregator_attack(honest, registry, proofs, beacon):
    """honest: list of (id, w_i, n_i, hpi, rho_i) with valid proofs `proofs` {id: pi}; registry: the public
    list {id: (C_i, n_i)}, which also registers BYZ_ID. The server adds or changes leaves and proves the
    aggregation honestly over its own set A; CVG must reject every attack: the registry check catches
    leaves that contradict the registry, the audit of every other leaf catches a leaf whose proof does
    not verify against its commitment, and the own-leaf check catches a replaced leaf of the checking
    client (client 0). The server serves a client's real proof for every leaf that names its digest."""
    rng = rs.new_rng()
    params = config.load_params()
    fake_w = [100 * fp.SCALE] * config.D
    fake_rho = [11, 12]
    fake_pi = os.urandom(4096)
    c0, c1 = honest[0], honest[1]
    n1 = c1[2]
    cases = {"new id 999": [(999, fake_w, n1, aa.proof_hash(fake_pi), fake_rho)],
             "duplicate id of client 1": [(c1[0], fake_w, n1, aa.proof_hash(fake_pi), fake_rho)],
             "wrong size of client 1": "resize",
             "registered client without a valid proof": [(BYZ_ID, fake_w, registry[BYZ_ID]["n"],
                                                          aa.proof_hash(fake_pi), fake_rho)],
             "other update under the proof of client 1": "swap1",
             "leaf of the checking client replaced": "swap0",
             "honest set (no attack)": []}
    reg_n = {i: r["n"] for i, r in registry.items()}
    own_leaf = aa.leaf_elems(c0[0], ac.commit_update(c0[1], c0[4]), c0[2], c0[3])    # client 0 knows its leaf
    out = {}
    for name, extra in cases.items():
        if extra == "resize":
            A = [(c, w, n + 1, h, r) if c == c1[0] else (c, w, n, h, r) for c, w, n, h, r in honest]
        elif extra in ("swap0", "swap1"):
            v = c0 if extra == "swap0" else c1
            A = [(c, fake_w, n, h, r) if c == v[0] else (c, w, n, h, r) for c, w, n, h, r in honest]
        else:
            A = sorted(honest + extra, key=lambda r: r[0])                  # stable: honest leaf first
        air = aa.AggAIR()
        trace, w_new, tree, leaves = air.build(A, rng, 0)
        proof_a = stark.prove(air, trace, rng)
        ids, sizes = [a[0] for a in A], [a[2] for a in A]
        pos = next(k for k, a in enumerate(A) if a[0] == c0[0])             # the checking client: client 0
        cvg = aa.cvg_check(w_new, tree.root, ids, sizes, 0, proof_a, own_leaf, pos, tree.path(pos), reg_n, c0[0])
        # audit of every other leaf (CVG with --audit all; a client that samples k of them reaches each with
        # probability k/(|A|-1))
        caught = []
        for p, leaf in enumerate(leaves):
            if p == pos:
                continue
            real = proofs.get(leaf[0])
            pi = real if real is not None and aa.proof_hash(real) == list(leaf[3]) else fake_pi
            pkg = {"audit": [(p, leaf, pi, tree.path(p))], "ids": ids, "sizes": sizes, "root": tree.root,
                   "registry": registry, "w_prev": [int(v) for v in fl_core.init_model()], "params": params,
                   "t": 0, "seed": SEED, "beacon": beacon}
            if not rs.audit_leaves(pkg)[0]:
                caught.append(p)
        out[name] = {"pi_a_verifies": cvg["pi_a_ok"], "own_inclusion": cvg["inclusion"],
                     "own_leaf_ok": cvg["own_leaf_ok"],
                     "registry_check": cvg["registry"] == "ok", "registry_reason": cvg["registry"],
                     "cvg_accepts_without_audit": cvg["accept"], "leaves": len(A),
                     "audit_detects_at_positions": caught,
                     "rejected": (not cvg["accept"]) or bool(caught)}
    # the weight bound is part of pi_a: a leaf with |w| >= W_MAX admits no valid trace
    big = [(c0[0], [aa.W_MAX] + list(c0[1][1:]), c0[2], c0[3], c0[4])] + honest[1:]
    try:
        air = aa.AggAIR()
        trace, _, _, _ = air.build(big, rng, 0)
        violated, _ = stark.check_trace(air, trace)
        out["leaf weight |w| = W_MAX"] = {"violated_constraints": len(violated), "rejected": len(violated) > 0}
    except (AssertionError, ValueError) as e:
        out["leaf weight |w| = W_MAX"] = {"build_error": str(e)[:80], "rejected": True}
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=list(ENGINES), default="prf")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--targeted", type=int, default=12)
    ap.add_argument("--bitflips", type=int, default=150)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ctx = mp.get_context("spawn")
    params = config.load_params()
    rng = random.Random(2026)
    beacon = None
    if ENGINE == "prf":
        import prf
        beacon = prf.new_beacon()
    key = beacon if ENGINE == "prf" else SEED
    t_all = time.perf_counter()
    part_path(), sdir()                                   # create once, before the workers start
    res = {"engine": ENGINE, "version": rs.VERSION, "queries": stark.QUERIES, "blowup": stark.BLOWUP}
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        # honest proofs of clients 0, 1, 2 (also used for the aggregation proof)
        hon = list(pool.map(honest_client, [0, 1, 2], [beacon] * 3))
        store0, w, w_i, rho, proof = hon[0]
        base = (w.tolist(), ac.commit_update(w_i, rho), store0["root"], store0["n"], 0, 0, key)
        ok, why = verify_client_job(("honest", proof, base))[1:]
        res["honest_client_proof"] = {"accepted": ok, "reason": why, "bytes": len(proof)}
        print("honest client proof:", ok, why, flush=True)

        # A: tampering, client proof
        jobs = [(lab, pf, base) for lab, pf in tamper_variants(proof, args.targeted, args.bitflips, rng)]
        res["A_client_tampering"] = summarize(list(pool.map(verify_client_job, jobs, chunksize=4)))
        print("A client:", res["A_client_tampering"]["tested"], "tested,",
              res["A_client_tampering"]["unexpected"], "accepted", flush=True)

        # B: public inputs, client proof
        jobs = []
        for k in range(config.D):
            v = list(base[0]); v[k] += 1
            jobs.append((f"w(t)[{k}]", proof, (v,) + base[1:]))
            u = w_i.tolist(); u[k] += 1                                    # another update, same salt
            jobs.append((f"commitment of w_i(t+1)[{k}] + 1", proof, (base[0], ac.commit_update(u, rho)) + base[2:]))
        for k in range(4):
            v = list(base[1]); v[k] = (v[k] + 1) % P
            jobs.append((f"c_i[{k}]", proof, (base[0], v) + base[2:]))
        jobs.append(("same update, other salt", proof,
                     (base[0], ac.commit_update(w_i, [rho[0] + 1, rho[1]])) + base[2:]))
        for k in range(4):
            r = list(base[2]); r[k] = (r[k] + 1) % P
            jobs.append((f"C_i[{k}]", proof, base[:2] + (r,) + base[3:]))
        jobs.append(("n_i", proof, base[:3] + (base[3] - 1,) + base[4:]))
        jobs.append(("t", proof, base[:4] + (1,) + base[5:]))
        jobs.append(("client id", proof, base[:5] + (1,) + base[6:]))
        if ENGINE == "prf":
            for k in range(4):
                b = list(beacon); b[k] = (b[k] + 1) % P
                jobs.append((f"beacon[{k}]", proof, base[:6] + (b,)))
        else:
            jobs.append(("seed", proof, base[:6] + (1,)))
        pub = list(pool.map(verify_client_job, jobs))
        # eta, tau through the parameters
        for name, mod in (("eta", {"ETA": params["ETA"] * 1.01}), ("tau", {"TAU": params["TAU"] * 1.01})):
            p2 = dict(params, **mod)
            air = client_air(*base, p2)
            pub.append((name,) + stark.verify(air, proof))
        res["B_client_public_inputs"] = summarize(pub)
        print("B client:", res["B_client_public_inputs"]["tested"], "tested,",
              res["B_client_public_inputs"]["unexpected"], "accepted", flush=True)

        # aggregation proof over the three honest clients
        A = [(c, h[2].tolist(), h[0]["n"], aa.proof_hash(h[4]), h[3]) for c, h in enumerate(hon)]
        air = aa.AggAIR()
        arng = rs.new_rng()
        trace, w_new, tree, _ = air.build(A, arng, 0)
        proof_a = stark.prove(air, trace, arng)
        ids, sizes = [a[0] for a in A], [a[2] for a in A]
        abase = (w_new, tree.root, ids, sizes, 0)
        res["honest_agg_proof"] = {"accepted": verify_agg_job(("h", proof_a, abase))[1], "bytes": len(proof_a)}
        jobs = [(lab, pf, abase) for lab, pf in tamper_variants(proof_a, args.targeted, args.bitflips, rng)]
        res["A_agg_tampering"] = summarize(list(pool.map(verify_agg_job, jobs, chunksize=4)))
        jobs = []
        for k in range(config.D):
            v = list(w_new); v[k] += 1
            jobs.append((f"w(t+1)[{k}]", proof_a, (v,) + abase[1:]))
        for k in range(4):
            r = list(tree.root); r[k] = (r[k] + 1) % P
            jobs.append((f"R_A[{k}]", proof_a, (w_new, r) + abase[2:]))
        for k in range(len(ids)):
            v = list(ids); v[k] += 10
            jobs.append((f"ids[{k}]", proof_a, (w_new, tree.root, v, sizes, 0)))
            v = list(sizes); v[k] += 1
            jobs.append((f"sizes[{k}]", proof_a, (w_new, tree.root, ids, v, 0)))
        jobs.append(("t", proof_a, abase[:4] + (1,)))
        res["B_agg_public_inputs"] = summarize(list(pool.map(verify_agg_job, jobs)))
        print("A/B agg:", res["A_agg_tampering"]["unexpected"], res["B_agg_public_inputs"]["unexpected"],
              "accepted", flush=True)

        if True:
            # C: cheating provers (full proofs)
            res["C_cheating_provers"] = list(pool.map(cheat_job, range(len(CHEATS)), [beacon] * len(CHEATS)))
            for r in res["C_cheating_provers"]:
                print(f"C {r['cheat']:48s} violated {r['violated_constraints']:3d}  "
                      f"{'accept' if r['accepted'] else 'reject'} ({r['reason']})  "
                      f"{'OK' if r['as_expected'] else 'UNEXPECTED'}", flush=True)
            # D: malicious aggregator (registry with the three honest clients and BYZ_ID)
            registry = {c: h[0] for c, h in enumerate(hon)}
            registry[BYZ_ID] = {"root": [0] * 4, "n": hon[0][0]["n"]}
            res["D_aggregator"] = aggregator_attack(A, registry, {c: h[4] for c, h in enumerate(hon)}, beacon)
            for k, v in res["D_aggregator"].items():
                print("D", k, v, flush=True)

    res["elapsed_min"] = (time.perf_counter() - t_all) / 60
    ok = (res["honest_client_proof"]["accepted"] and res["honest_agg_proof"]["accepted"]
          and res["A_client_tampering"]["unexpected"] == 0 and res["B_client_public_inputs"]["unexpected"] == 0
          and res["A_agg_tampering"]["unexpected"] == 0 and res["B_agg_public_inputs"]["unexpected"] == 0)
    ok = ok and all(r["as_expected"] for r in res["C_cheating_provers"])
    ok = ok and all(v["rejected"] != (k == "honest set (no attack)") for k, v in res["D_aggregator"].items())
    res["all_as_expected"] = bool(ok)
    name = f"audit_{ENGINE}.json" if stark.QUERIES == 55 else f"audit_{ENGINE}_s{stark.QUERIES}.json"
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("ALL AS EXPECTED" if ok else "SOMETHING UNEXPECTED", f"({res['elapsed_min']:.1f} min)")


if __name__ == "__main__":
    main()
