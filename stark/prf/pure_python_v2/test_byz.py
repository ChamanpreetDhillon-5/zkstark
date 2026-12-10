"""One round for one client of every attack plus two honest clients (pure-Python engine, protocol
v4, derived batch indices): honest proofs must be accepted and every Byzantine one rejected; then
the aggregation proof of the honest clients must pass CVG, including the audit of every other leaf,
for all of them (excluded ones see inclusion = False). Also checks the batch indices: B distinct
rows per step, in range, and different when w(t), t, beta or C_i change; that a proof made for one
beacon is rejected under another; and that it is rejected under the commitment of the same update
with another salt."""
import multiprocessing as mp
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import run_stark_byz as rb
import air_client as ac
import byzantine as bz
import config
import fl_core
import prf
import run_stark as rs
from client_data import write_partitions

N = 50


def prf_indices_ok():
    w = [int(v) for v in fl_core.init_model()]
    root, n, beta = [123456789, 5, 6, 7], 480, prf.new_beacon()
    base = prf.batch_rows(root, prf.round_rand(w, 0, beta), n, 2, 32)
    steps = [base[:32], base[32:]]
    ok = all(len(set(s)) == 32 and all(0 <= v < n for v in s) for s in steps)
    ok &= base != prf.batch_rows(root, prf.round_rand([v + 1 for v in w], 0, beta), n, 2, 32)   # w(t)
    ok &= base != prf.batch_rows(root, prf.round_rand(w, 1, beta), n, 2, 32)                    # t
    ok &= base != prf.batch_rows(root, prf.round_rand(w, 0, prf.new_beacon()), n, 2, 32)        # beta
    ok &= base != prf.batch_rows([root[0] + 1] + root[1:], prf.round_rand(w, 0, beta), n, 2, 32)  # C_i
    print(f"batch indices: 2 x 32 distinct rows in range, change with w(t), t, beta, C_i: {ok}")
    return ok


def main():
    params = config.load_params()
    ok_all = prf_indices_ok()
    byz = bz.assign(N, rb.BYZ_ASSIGNMENT)
    pick = {}
    for c, a in byz.items():
        pick.setdefault(a, c)
    clients = [0, 1] + sorted(pick.values())
    os.makedirs(rb.WORK, exist_ok=True)
    part = os.path.join(rb.WORK, f"partitions_N{N}.npz")
    if not os.path.exists(part):
        write_partitions(part, N)
    sdir = os.path.join(rb.WORK, "test_secrets")
    os.makedirs(sdir, exist_ok=True)
    ctx = mp.get_context("spawn")
    w = fl_core.init_model()
    beacon = prf.new_beacon()
    t0 = time.perf_counter()
    workers = int(os.environ.get("TEST_WORKERS", len(clients)))
    with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        store = {}
        for _, payload, _, _ in [f.result() for f in [pool.submit(rs.client_register, c, part, sdir) for c in clients]]:
            c, root, n_i = rs.parse_registration(payload)
            store[c] = {"root": root, "n": n_i}
        outs = [f.result() for f in [pool.submit(rb.client_round, c, w.tobytes(), 0, params, part, sdir,
                                                 beacon, None, byz.get(c), N) for c in clients]]
        accepted = []
        for c, msg, m in outs:
            w_i, rho, proof = rs.unpack_msg(msg, config.D)
            c_i = ac.commit_update(w_i, rho)
            ok, why = rs.server_verify(store, w, c_i, proof, params, c, 0, beacon)
            expect = c not in byz
            ok_all &= ok == expect
            print(f"client {c:2d} {byz.get(c, 'honest'):12s} prove {m['prove_s']:6.1f} s "
                  f"prove_failed={m['prove_failed']!s:5s} "
                  f"verify={'accept' if ok else 'reject'} ({why})  {'OK' if ok == expect else 'WRONG'}")
            if ok:
                accepted.append((c, w_i, store[c]["n"], proof, rho))
                if c == 0:                                   # same proof, different beacon
                    ok2, why2 = rs.server_verify(store, w, c_i, proof, params, c, 0, prf.new_beacon())
                    ok_all &= not ok2
                    print(f"client  0 proof checked under another beacon: {'accept' if ok2 else 'reject'} "
                          f"({why2})  {'WRONG' if ok2 else 'OK'}")
                    c2 = ac.commit_update(w_i, [rho[0] + 1, rho[1]])   # same update, other salt
                    ok3, why3 = rs.server_verify(store, w, c2, proof, params, c, 0, beacon)
                    ok_all &= not ok3
                    print(f"client  0 proof checked under another commitment: {'accept' if ok3 else 'reject'} "
                          f"({why3})  {'WRONG' if ok3 else 'OK'}")
        _, pkg, _, _ = rs.server_aggregate(accepted, 0, rs.registry_of(store), w, params, beacon)
        rng = random.SystemRandom()
        cpk = {c: rs.cvg_package(pkg, c, rs.AUDIT_K, rng) for c in clients}
        for c, r, _ in [f.result() for f in [pool.submit(rb.client_cvg_only, c, cpk[c]) for c in clients]]:
            exp_incl = c not in byz
            exp_audit = len(accepted) - 1 if exp_incl else len(accepted)
            ok_all &= r["accept"] and r["inclusion"] == exp_incl and r["audit_ok"] and r["audit_checked"] == exp_audit
            print(f"CVG client {c:2d}: accept={r['accept']} inclusion={r['inclusion']} "
                  f"audit={r['audit_checked']} leaves ok={r['audit_ok']}")
    shutil.rmtree(sdir, ignore_errors=True)
    print(f"{'ALL OK' if ok_all else 'FAILED'}  ({time.perf_counter() - t0:.0f} s)")
    assert ok_all


if __name__ == "__main__":
    main()
