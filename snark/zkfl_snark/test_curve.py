"""Correctness checks of field / curve code against py_ecc, plus timings."""
import random
import time

from py_ecc import optimized_bn128 as pe

import field
from curve import (G1, G1_GEN, G2, G2_GEN, FixedBase, msm, mul, pairing_product_is_one,
                   to_affine)
from field import R


def pe_aff(pt, g2=False):
    x, y = pe.normalize(pt)
    return ((x.coeffs[0], x.coeffs[1]), (y.coeffs[0], y.coeffs[1])) if g2 else (x.n, y.n)


def main():
    rng = random.Random(1)
    # field / NTT
    n = 1 << 10
    om = field.root_of_unity(n)
    assert pow(om, n, R) == 1 and pow(om, n // 2, R) != 1
    a = [rng.randrange(R) for _ in range(n)]
    b = field.intt(field.ntt(a[:], om), om)
    assert a == b
    s = rng.randrange(R)
    lag = field.lagrange_at(s, n, om)
    ev = field.ntt(a[:], om)                         # evaluations of poly a on the domain
    assert sum(e * l for e, l in zip(ev, lag)) % R == field.poly_eval(a, s)
    print("field / NTT / Lagrange ok")

    # scalar mult vs py_ecc
    for _ in range(3):
        k = rng.randrange(R)
        assert mul(G1, G1_GEN, k) == pe_aff(pe.multiply(pe.G1, k))
        assert mul(G2, G2_GEN, k) == pe_aff(pe.multiply(pe.G2, k), g2=True)
    fb1, fb2 = FixedBase(G1, G1_GEN), FixedBase(G2, G2_GEN)
    ks = [rng.randrange(R) for _ in range(5)] + [0, 1, R - 1]
    assert fb1.mul_many(ks) == [mul(G1, G1_GEN, k) for k in ks]
    assert fb2.mul_many(ks) == [mul(G2, G2_GEN, k) for k in ks]
    print("scalar mult / fixed base ok")

    # MSM vs naive, with small, negative, one and zero scalars
    pts1 = fb1.mul_many([rng.randrange(R) for _ in range(60)])
    pts2 = fb2.mul_many([rng.randrange(R) for _ in range(20)])
    sc = [rng.randrange(R) for _ in range(20)] + [1, 0, R - 1, R - 7, 5, 123456789] * 5 + [0] * 10
    for grp, pts in ((G1, pts1), (G2, pts2)):
        s_ = sc[:len(pts)]
        acc = grp.INF
        for p, k in zip(pts, s_):
            q = mul(grp, p, k)
            if q is not None:
                acc = grp.madd(acc, q)
        assert to_affine(grp, msm(grp, pts, s_)) == to_affine(grp, acc)
        assert all(grp.on_curve(p) for p in pts)
    print("MSM ok")

    # pairing bilinearity
    x, y = rng.randrange(R), rng.randrange(R)
    P1, Q2 = mul(G1, G1_GEN, x), mul(G2, G2_GEN, y)
    t = time.perf_counter()
    assert pairing_product_is_one([(P1, Q2), (G1.neg(mul(G1, G1_GEN, x * y)), G2_GEN)])
    print(f"pairing check (2 Miller loops + 1 final exp): {time.perf_counter() - t:.2f} s")
    assert not pairing_product_is_one([(P1, Q2), (G1.neg(mul(G1, G1_GEN, x * y + 1)), G2_GEN)])
    print("pairing ok")

    # timings
    n = 1 << 15
    base = fb1.mul_many([rng.randrange(R) for _ in range(256)])
    pts = [base[i % 256] for i in range(n + 1)]
    sc = [rng.randrange(R) for _ in range(n + 1)]
    t = time.perf_counter()
    msm(G1, pts, sc)
    print(f"G1 MSM, {n + 1} full scalars: {time.perf_counter() - t:.1f} s")
    sc = [rng.randrange(1 << 40) for _ in range(6000)] + [1] * 20000
    t = time.perf_counter()
    msm(G1, pts[:len(sc)], sc)
    print(f"G1 MSM, 26k witness-like scalars: {time.perf_counter() - t:.2f} s")
    base2 = fb2.mul_many([rng.randrange(R) for _ in range(64)])
    t = time.perf_counter()
    msm(G2, [base2[i % 64] for i in range(len(sc))], sc)
    print(f"G2 MSM, 26k witness-like scalars: {time.perf_counter() - t:.2f} s")
    t = time.perf_counter()
    fb1.mul_many([rng.randrange(R) for _ in range(2000)])
    print(f"G1 fixed-base: {(time.perf_counter() - t) / 2000 * 1e3:.3f} ms/point")
    t = time.perf_counter()
    fb2.mul_many([rng.randrange(R) for _ in range(500)])
    print(f"G2 fixed-base: {(time.perf_counter() - t) / 500 * 1e3:.3f} ms/point")
    a = [rng.randrange(R) for _ in range(n)]
    t = time.perf_counter()
    field.ntt(a, field.root_of_unity(n))
    print(f"NTT 2^15: {time.perf_counter() - t:.2f} s")


if __name__ == "__main__":
    main()
