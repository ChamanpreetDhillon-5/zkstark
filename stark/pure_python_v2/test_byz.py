"""One round for one client of every attack plus two honest clients: honest proofs must be
accepted and every Byzantine one rejected, and an honest proof must be rejected under the commitment
of the same update with another salt; then the aggregation proof of the honest clients must pass CVG,
including the audit of every other leaf, for all of them (excluded ones see inclusion = False)."""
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
import run_stark as rs
from client_data import write_partitions

N, SEED = 50, 0


def main():
    params = config.load_params()
    byz = bz.assign(N, SEED)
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
    t0 = time.perf_counter()
    workers = int(os.environ.get("TEST_WORKERS", len(clients)))
    with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        store = {}
        for _, payload, _, _ in [f.result() for f in [pool.submit(rs.client_register, c, part, sdir) for c in clients]]:
            c, root, n_i = rs.parse_registration(payload)
            store[c] = {"root": root, "n": n_i}
        outs = [f.result() for f in [pool.submit(rb.client_round, c, w.tobytes(), 0, SEED, params, part, sdir,
                                                 None, byz.get(c), N) for c in clients]]
        accepted, ok_all = [], True
        for c, msg, m in outs:
            w_i, rho, proof = rs.unpack_msg(msg, config.D)
            ok, why = rs.server_verify(store, w, ac.commit_update(w_i, rho), proof, params, SEED, c, 0)
            expect = c not in byz
            ok_all &= ok == expect
            print(f"client {c:2d} {byz.get(c, 'honest'):12s} prove_failed={m['prove_failed']!s:5s} "
                  f"verify={'accept' if ok else 'reject'} ({why})  {'OK' if ok == expect else 'WRONG'}")
            if ok:
                accepted.append((c, w_i, store[c]["n"], proof, rho))
                if c == 0:                                   # same update, other salt: other commitment
                    c2 = ac.commit_update(w_i, [rho[0] + 1, rho[1]])
                    ok2, why2 = rs.server_verify(store, w, c2, proof, params, SEED, c, 0)
                    ok_all &= not ok2
                    print(f"client  0 proof checked under another commitment: {'accept' if ok2 else 'reject'} "
                          f"({why2})  {'WRONG' if ok2 else 'OK'}")
        _, pkg, _, _ = rs.server_aggregate(accepted, 0, rs.registry_of(store), w, params, SEED)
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
