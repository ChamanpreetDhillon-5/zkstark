"""End-to-end SNARK tests: a toy circuit, then the real C_train for one client.

    python test_snark.py          # toy + full C_train (full keygen takes a few minutes)
    python test_snark.py --toy    # toy only
"""
import sys
import time

from r1cs import Builder
import zksnark


def toy(mode, x, y, out):
    cs = Builder(mode)
    pub_out = cs.public(out)
    a = cs.private(x)
    b = cs.private(y)
    q = cs.floor_div(cs.mul(a, b), 4, 12)
    cs.assert_zero(cs.sub(q, pub_out))
    return cs


def check(vk, public, proof, expect, label):
    ok, why = zksnark.verify(vk, public, proof)
    assert ok == expect, f"{label}: expected {expect}, got {ok} ({why})"
    print(f"  {label}: {'accepted' if ok else 'rejected (' + why + ')'}")


def tamper(proof, byte):
    b = bytearray(proof)
    b[byte] ^= 1
    return bytes(b)


def main():
    print("toy circuit: floor(x*y/16) = out")
    pk, vk, st = zksnark.keygen(toy("setup", 0, 0, 0), log=lambda *_: None)
    cs = toy("prove", 37, -11, (37 * -11) >> 4)
    proof = zksnark.prove(pk, cs)
    check(vk, [(37 * -11) >> 4], proof, True, "honest proof")
    check(vk, [((37 * -11) >> 4) + 1], proof, False, "wrong public output")
    check(vk, [(37 * -11) >> 4], tamper(proof, 63), False, "tampered proof")
    proof2 = zksnark.prove(pk, cs)
    assert proof2 != proof, "proofs must be randomized (zero knowledge)"
    check(vk, [(37 * -11) >> 4], proof2, True, "second (re-randomized) proof")
    if "--toy" in sys.argv:
        return

    import numpy as np
    import plainfl  # noqa: F401
    import config
    import data
    import fixedpoint as fp
    import fl_core
    from circuit import build, setup_system
    from client_data import batches_for

    print("\nC_train (J clipped SGD steps)")
    t = time.perf_counter()
    pk, vk, st = zksnark.keygen(setup_system())
    print(f"  keygen {time.perf_counter() - t:.0f} s, pk {st['pk_mb']:.1f} MB, vk {st['vk_kb']:.1f} KB")
    p = config.load_params()
    Xtr, ytr, _, _ = data.load()
    idx = data.split_indices(ytr, 20)[3]
    Xq, y = fp.to_fp(Xtr[idx]), ytr[idx]
    w = np.random.default_rng(1).integers(-30000, 30000, size=config.D).astype(np.int64)
    rnd = 2
    w_new = fl_core.local_train(w, Xq, y, p, 0, 3, rnd)
    public = w.tolist() + w_new.tolist() + [len(y), fp.eta_fp(p, rnd)]
    cs = Builder("prove")
    build(cs, w.tolist(), w_new.tolist(), len(y), fp.eta_fp(p, rnd), batches_for(Xq, y, p, 0, 3, rnd))
    t = time.perf_counter()
    proof = zksnark.prove(pk, cs)
    print(f"  prove {time.perf_counter() - t:.1f} s, proof {len(proof)} B")
    t = time.perf_counter()
    check(vk, public, proof, True, "honest client update")
    print(f"  verify {time.perf_counter() - t:.1f} s")
    bad = list(public)
    bad[24] += 1                                         # first coordinate of w_i(t+1)
    check(vk, bad, proof, False, "server-side w_i(t+1) changed by 1 LSB")
    bad = list(public)
    bad[0] -= 1                                          # different starting model w(t)
    check(vk, bad, proof, False, "proof replayed against another w(t)")
    bad = list(public)
    bad[49] += 1                                         # another learning rate
    check(vk, bad, proof, False, "different eta_t")
    check(vk, public, tamper(proof, 5 * 64), False, "tampered proof bytes")


if __name__ == "__main__":
    main()
