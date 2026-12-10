"""Pedersen row commitment: native vs in-circuit, and a changed row must not open it.

    python test_pedersen.py
"""
import time

import numpy as np

import babyjub as bj
import pedersen
from r1cs import Builder


def gadget(mode, tables, xrow, y, rho, c):
    cs = Builder(mode)
    c_pub = (cs.public(c[0]), cs.public(c[1]))
    x = [cs.private(v) for v in xrow]
    yv = cs.private(y)
    cs.boolean(yv)
    pedersen.open_row(cs, tables, x, yv, rho, c_pub)
    return cs


def main():
    bj.check_params()
    t = time.perf_counter()
    H = pedersen.sample_generators(24)
    tables = pedersen.make_tables(H)
    print(f"generators + tables: {time.perf_counter() - t:.1f} s")
    assert all(bj.in_subgroup(h) for h in H)

    rng = np.random.default_rng(0)
    xrow = [int(v) for v in rng.integers(-5 * 2 ** 16, 5 * 2 ** 16, size=24)]
    y, rho = 1, bj.random_scalar()
    c = pedersen.commit_row(tables, xrow, y, rho)
    assert bj.in_subgroup(c)

    # reference: plain double-and-add with the same generators
    ref = bj.mul(rho, H[0])
    for k, x in enumerate(xrow):
        ref = bj.add(ref, bj.mul(pedersen.shift(x), H[1 + k]))
    ref = bj.add(ref, H[-1])
    assert ref == c, "table commitment != reference"

    cs = gadget("prove", tables, xrow, y, rho, c)
    print(f"one row opening: {cs.n_constraints} constraints (honest row satisfies all)")
    st = gadget("setup", tables, [0] * 24, 0, 0, (0, 1))
    assert st.n_constraints == cs.n_constraints

    bad = list(xrow)
    bad[3] += 1                                            # one LSB in one feature
    for label, xr, yy in [("feature changed by 1 LSB", bad, y), ("label flipped", xrow, 1 - y)]:
        try:
            gadget("prove", tables, xr, yy, rho, c)
            raise SystemExit(f"{label}: opened the commitment (bug)")
        except AssertionError as e:
            print(f"{label}: cannot open the registered commitment ({str(e)[:40]}...)")
    print("ok")


if __name__ == "__main__":
    main()
