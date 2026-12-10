"""Data-manipulation demo: a client that changes its data after registration is rejected.

Protocol of the updated document (Algorithm 1b + constraint (iv)):
  1. trusted setup of C_train with the Pedersen-opening gadget (keys in snark/keys_commit);
  2. every client commits to each of its rows once (Baby Jubjub Pedersen, random blinding);
     the server stores the commitments and n_i;
  3. in round t each client trains on the rows at the public batch indices and proves it;
     the server verifies with the commitments from its own store.

Five clients of the N-client split (real UCI data):
  honest | label flipping | one feature of one row changed by 1 LSB | data replaced by another
  client's rows | noise added to all features.
Each manipulating client trains honestly on its manipulated data and builds a valid proof for
it, so only the data binding can catch it. For contrast, the same manipulated updates are also
proved with the old circuit (no commitments).

    python demo_data_tamper.py                 # N = 20, seed 0, round t = 1
"""
import argparse
import json
import os
import time

import numpy as np

import plainfl  # noqa: F401
import config
import fixedpoint as fp
import babyjub as bj
import pedersen
import zksnark
from circuit import build, setup_system_commit
from client_data import batch_indices, batches_for, load_partition, write_partitions
from r1cs import Builder
from run_snark import KEYS_DIR, PK_PATH, RESULTS_DIR, VK_PATH, local_train

SNARK_DIR = os.path.dirname(KEYS_DIR)
CKEYS = os.path.join(SNARK_DIR, "keys_commit")
OUT = os.path.join(RESULTS_DIR, "data_tamper")


# --------------------------------------------------------------------------- setup (Algorithm 1)
def ensure_setup_commit():
    paths = {k: os.path.join(CKEYS, f) for k, f in
             (("pk", "pk.pkl"), ("vk", "vk.pkl"), ("H", "generators.json"), ("st", "setup_stats.json"))}
    if all(os.path.exists(p) for p in paths.values()):
        with open(paths["H"]) as fh:
            H = [tuple(p) for p in json.load(fh)]
        with open(paths["st"]) as fh:
            st = json.load(fh)
        return zksnark.load_key(paths["pk"]), zksnark.load_key(paths["vk"]), pedersen.make_tables(H), st
    os.makedirs(CKEYS, exist_ok=True)
    print("trusted setup with data commitments ...", flush=True)
    t = time.perf_counter()
    H = pedersen.sample_generators(config.D)            # discrete logs discarded inside
    tables = pedersen.make_tables(H)
    cs = setup_system_commit(tables)
    pk, vk, st = zksnark.keygen(cs)
    del cs
    st["setup_s"] = time.perf_counter() - t
    zksnark.save_key(pk, paths["pk"])
    zksnark.save_key(vk, paths["vk"])
    with open(paths["H"], "w") as fh:
        json.dump([list(p) for p in H], fh)
    with open(paths["st"], "w") as fh:
        json.dump(st, fh, indent=1)
    print(f"setup done in {st['setup_s']:.0f} s: {st['constraints']} constraints, domain {st['domain']}, "
          f"pk {st['pk_mb']:.0f} MB", flush=True)
    return pk, vk, tables, st


# --------------------------------------------------------------------------- manipulations
def scenarios(parts, bias_col, p, seed, rnd):
    first_row = lambda c: int(batch_indices(len(parts[c][1]), p["BATCH"], seed, c, rnd, 0)[0])

    def honest(X, y, c):
        return X, y

    def label_flip(X, y, c):
        return X, 1 - y

    def one_lsb(X, y, c):
        X = X.copy()
        X[first_row(c), 3] += 1                           # 1/65536 in one feature of one used row
        return X, y

    def substitute(X, y, c):
        Xo, yo = parts[(c + 10) % len(parts)]
        n = len(y)
        return Xo[:n].copy(), yo[:n].copy()

    def noise(X, y, c):
        rng = np.random.default_rng(123 + c)
        Xn = X + np.rint(rng.normal(0, 0.1, X.shape) * fp.SCALE).astype(np.int64)
        Xn[:, bias_col] = X[:, bias_col]
        return np.clip(Xn, -5 * fp.SCALE, 5 * fp.SCALE), y

    return [(0, "Honest client", "data unchanged", honest),
            (1, "Label flipping", "all labels y -> 1 - y", label_flip),
            (2, "Tiny edit", "one feature of one batch row +1 LSB (2^-16)", one_lsb),
            (3, "Data substitution", "rows replaced by another client's rows", substitute),
            (4, "Noise poisoning", "Gaussian noise (sd 0.1) on all features", noise)]


def changed_rows(X, y, Xm, ym, idx):
    return int(np.sum(np.any(X[idx] != Xm[idx], axis=1) | (y[idx] != ym[idx])))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clients", "-N", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()
    p = config.load_params()
    N, seed, rnd = args.clients, args.seed, args.round
    os.makedirs(OUT, exist_ok=True)
    bj.check_params()

    pk_c, vk_c, tables, st = ensure_setup_commit()
    pk_o, vk_o = zksnark.load_key(PK_PATH), zksnark.load_key(VK_PATH)

    part_path = os.path.join(KEYS_DIR, f"partitions_N{N}.npz")
    if not os.path.exists(part_path):
        write_partitions(part_path, N)
    parts = [load_partition(part_path, c) for c in range(N)]
    bias_col = int(np.flatnonzero(np.all(parts[0][0] == fp.SCALE, axis=0))[0])
    cases = scenarios(parts, bias_col, p, seed, rnd)

    # ---- Algorithm 1b: registration of the (original) data of the demo clients
    rhos, store, reg = {}, {}, {}
    for c, *_ in cases:
        X, y = parts[c]
        t = time.perf_counter()
        rhos[c] = [bj.random_scalar() for _ in range(len(y))]      # client-side secrets
        com = pedersen.commit_dataset(tables, X, y, rhos[c])
        t1 = time.perf_counter()
        assert all(bj.in_subgroup(C) for C in com)                  # server-side check
        store[c] = com
        reg[c] = {"n_i": len(y), "commit_s": t1 - t, "check_s": time.perf_counter() - t1,
                  "bytes": 32 * len(y)}
        print(f"client {c}: registered {len(y)} rows ({reg[c]['commit_s']:.1f} s to commit, "
              f"{reg[c]['bytes'] / 1024:.1f} KB)", flush=True)

    # ---- global model w(t): the honest FedAvg trajectory of all N clients up to round t
    w = np.zeros(config.D, dtype=np.int64)
    for t in range(rnd):
        locs = [local_train(w, X, y, p, seed, c, t) for c, (X, y) in enumerate(parts)]
        sizes = [len(y) for _, y in parts]
        w = sum(int(n) * wl for wl, n in zip(locs, sizes)) // sum(sizes)
    eta_q = fp.eta_fp(p, rnd)

    rows = []
    for c, name, what, fn in cases:
        X, y = parts[c]
        Xm, ym = fn(X, y, c)                                        # manipulation after registration
        idx = np.concatenate([batch_indices(len(y), p["BATCH"], seed, c, rnd, j) for j in range(p["J"])])
        n_i = reg[c]["n_i"]
        print(f"\n[{name}] client {c}: {what}", flush=True)

        # client: honest training + proof on whatever data it holds now (Algorithm 2)
        w_i = local_train(w, Xm, ym, p, seed, c, rnd)
        batches = batches_for(Xm, ym, p, seed, c, rnd)
        own_C = [pedersen.commit_row(tables, Xm[r].tolist(), int(ym[r]), rhos[c][r]) for r in idx]
        t0 = time.perf_counter()
        cs = Builder("prove")
        out = build(cs, w.tolist(), w_i.tolist(), n_i, eta_q, batches,
                    commit={"tables": tables, "C": own_C, "rho": [rhos[c][r] for r in idx]})
        assert out == w_i.tolist()
        proof = zksnark.prove(pk_c, cs)
        prove_s = time.perf_counter() - t0
        del cs

        # server: public input with the commitments from its own store (Algorithm 3)
        base = w.tolist() + w_i.tolist() + [n_i, eta_q]
        reg_C = [store[c][r] for r in idx]
        tv = time.perf_counter()
        ok, why = zksnark.verify(vk_c, base + [v for pt in reg_C for v in pt], proof)
        verify_s = time.perf_counter() - tv
        ok_own, _ = zksnark.verify(vk_c, base + [v for pt in own_C for v in pt], proof)

        # contrast: the old circuit without commitments
        t0 = time.perf_counter()
        cs = Builder("prove")
        build(cs, w.tolist(), w_i.tolist(), n_i, eta_q, batches)
        proof_o = zksnark.prove(pk_o, cs)
        prove_o_s = time.perf_counter() - t0
        del cs
        ok_old, _ = zksnark.verify(vk_o, base, proof_o)

        diff_model = float(np.linalg.norm(fp.from_fp(w_i) - fp.from_fp(local_train(w, X, y, p, seed, c, rnd))))
        rows.append({"client": c, "scenario": name, "manipulation": what,
                     "rows_changed_total": int(np.sum(np.any(X != Xm, axis=1) | (y != ym))),
                     "rows_changed_in_batch": changed_rows(X, y, Xm, ym, idx),
                     "update_shift_l2": diff_model,
                     "old_snark_accepted": bool(ok_old),
                     "new_proof_valid_for_own_data": bool(ok_own),
                     "new_snark_accepted": bool(ok), "failed_check": why,
                     "prove_new_s": prove_s, "prove_old_s": prove_o_s, "verify_new_s": verify_s})
        r = rows[-1]
        print(f"  changed rows in this round's batch: {r['rows_changed_in_batch']}/{len(idx)}, "
              f"update shift {diff_model:.2e}", flush=True)
        print(f"  old SNARK (no data binding): {'ACCEPTED' if ok_old else 'rejected'}", flush=True)
        print(f"  new SNARK (data commitments): {'ACCEPTED' if ok else 'REJECTED (' + why + ')'}"
              f"   [prove {prove_s:.0f} s, verify {verify_s:.1f} s]", flush=True)

    expect = [c == 0 for c, *_ in cases]
    passed = [r["new_snark_accepted"] == e for r, e in zip(rows, expect)]
    result = {"N": N, "seed": seed, "round": rnd, "setup": st, "registration": reg,
              "public_inputs_new": 2 * config.D + 2 + 2 * len(idx), "public_inputs_old": 2 * config.D + 2,
              "cases": rows, "all_as_expected": all(passed)}
    with open(os.path.join(OUT, "data_tamper_results.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    write_table(result)
    print(f"\nall cases as expected: {all(passed)}  ->  {OUT}")


def write_table(res):
    yes = lambda b: "Accepted" if b else "**Rejected**"
    lines = ["# Data-manipulation demo (zk-SNARK with Pedersen data commitments)", "",
             f"N = {res['N']} clients, seed {res['seed']}, round t = {res['round']} "
             f"(UCI credit data, J = 2, B = 32). Clients 0-4 registered their real data, then 1-4 changed it.", "",
             "| Client | Scenario | Manipulation | Changed rows in batch | Old SNARK (no binding) | "
             "New SNARK (with commitments) | Failed check |",
             "|---|---|---|---|---|---|---|"]
    for r in res["cases"]:
        lines.append(f"| {r['client']} | {r['scenario']} | {r['manipulation']} | {r['rows_changed_in_batch']}/64 | "
                     f"{yes(r['old_snark_accepted'])} | {yes(r['new_snark_accepted'])} | {r['failed_check'] or '-'} |")
    st = res["setup"]
    c = res["cases"]
    lines += ["", "## Cost", "",
              "| | Old circuit | New circuit (with commitments) |", "|---|---|---|",
              f"| Constraints | 25,952 | {st['constraints']:,} |",
              f"| Public inputs | {res['public_inputs_old']} | {res['public_inputs_new']} |",
              f"| Proving time / proof | {np.mean([r['prove_old_s'] for r in c]):.1f} s | "
              f"{np.mean([r['prove_new_s'] for r in c]):.1f} s |",
              f"| Verification / proof | ~2.1 s | {np.mean([r['verify_new_s'] for r in c]):.1f} s |",
              "| Proof size | 640 B | 640 B |",
              f"| Proving key | 16.8 MB | {st['pk_mb']:.0f} MB |",
              f"| Registration (once / client) | - | {np.mean([v['bytes'] for v in res['registration'].values()]) / 1024:.1f} KB, "
              f"{np.mean([v['commit_s'] for v in res['registration'].values()]):.1f} s |"]
    with open(os.path.join(OUT, "data_tamper_table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
