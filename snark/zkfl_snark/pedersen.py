"""Pedersen commitments to data rows on Baby Jubjub, outside and inside the circuit.

Row r of client i (d = 24 quantized columns incl. bias, label y in {0,1}, blinding rho):

    C = rho*H_0 + sum_k x~_k * H_k + y * H_label,      x~_k = x_k + 2^(K-1)  (0 <= x~_k < 2^K)

Generators: H_0 (blinding), H_1..H_d (columns), H_label. They are sampled in the trusted setup
as h_k * BASE8 with the h_k deleted afterwards.

In the circuit (constraint (iv) of the document), each scalar is bit-decomposed and processed
in 3-bit windows: a window selects one of 8 precomputed multiples of the fixed generator
(multilinear lookup, 3 constraints) and adds it to the running sum with the complete
twisted-Edwards law (6 constraints).
"""
import babyjub as bj
from field import R

K_BITS = 20              # |x| <= 5 * 2^16 < 2^19, so x + 2^19 fits in 20 bits
RHO_BITS = 251           # blinding < l < 2^251
WIN = 3


# --------------------------------------------------------------------------- generators and tables
def sample_generators(n_cols):
    """Trusted setup: H_0, H_1..H_n_cols, H_label. The discrete logs are discarded."""
    hs = [bj.random_scalar() for _ in range(n_cols + 2)]
    H = [bj.mul(h, bj.BASE8) for h in hs]
    del hs
    return H


def _n_windows(nbits):
    return -(-nbits // WIN)


def window_table(H, nbits):
    """T[w][k] = k * 8^w * H for k = 0..7."""
    out, base = [], H
    for _ in range(_n_windows(nbits)):
        row = [bj.ZERO, base]
        for _k in range(2, 1 << WIN):
            row.append(bj.add(row[-1], base))
        out.append(row)
        for _ in range(WIN):
            base = bj.add(base, base)
    return out


def make_tables(H):
    n_cols = len(H) - 2
    return {"rho": window_table(H[0], RHO_BITS),
            "cols": [window_table(H[1 + k], K_BITS) for k in range(n_cols)],
            "label": H[-1]}


# --------------------------------------------------------------------------- native commitment
def _mul_table(table, k):
    acc = bj.ZERO
    for w, row in enumerate(table):
        digit = (k >> (WIN * w)) & ((1 << WIN) - 1)
        if digit:
            acc = bj.add(acc, row[digit])
    return acc


def shift(x):
    xs = int(x) + (1 << (K_BITS - 1))
    if not 0 <= xs < (1 << K_BITS):
        raise ValueError(f"feature {x} outside the committed range")
    return xs


def commit_row(tables, xrow, y, rho):
    acc = _mul_table(tables["rho"], rho)
    for k, x in enumerate(xrow):
        acc = bj.add(acc, _mul_table(tables["cols"][k], shift(x)))
    if y:
        acc = bj.add(acc, tables["label"])
    return acc


def commit_dataset(tables, Xq, y, rhos):
    return [commit_row(tables, Xq[r].tolist(), int(y[r]), rhos[r]) for r in range(len(y))]


# --------------------------------------------------------------------------- circuit gadget
def _val(cs, lc):
    return cs.value(lc) % R


def _fmul(cs, a, b, value):
    """New private c = a*b (value given mod R) with the constraint a*b = c."""
    c = cs.private(value % R)
    cs.constrain(a, b, c)
    return c


def _lookup(cs, bits3, row):
    """Point row[b0 + 2 b1 + 4 b2] as a pair of LCs (3 constraints)."""
    b0, b1, b2 = bits3
    b01 = _fmul(cs, b0, b1, _val(cs, b0) * _val(cs, b1))

    def coord(c):
        def half(c0, c1, c2, c3):            # multilinear in (b0, b1)
            return cs.add(cs.const(c0), cs.scale(b0, c1 - c0), cs.scale(b1, c2 - c0),
                          cs.scale(b01, c3 - c2 - c1 + c0))
        p0, p1 = half(*c[:4]), half(*c[4:])
        diff = cs.sub(p1, p0)
        m = _fmul(cs, b2, diff, _val(cs, b2) * _val(cs, diff))
        return cs.add(p0, m)

    return coord([p[0] for p in row]), coord([p[1] for p in row])


def _add(cs, p, q):
    """Complete twisted-Edwards addition of two LC points (6 constraints)."""
    x1, y1 = p
    x2, y2 = q
    vx1, vy1, vx2, vy2 = (_val(cs, v) for v in (x1, y1, x2, y2))
    beta = _fmul(cs, x1, y2, vx1 * vy2)
    gamma = _fmul(cs, y1, x2, vy1 * vx2)
    delta = _fmul(cs, cs.add(cs.scale(x1, -bj.A), y1), cs.add(x2, y2), (vy1 - bj.A * vx1) * (vx2 + vy2))
    vb, vg, vd = vx1 * vy2 % R, vy1 * vx2 % R, (vy1 - bj.A * vx1) * (vx2 + vy2) % R
    tau = _fmul(cs, beta, gamma, vb * vg)
    vt = vb * vg % R
    x3 = cs.private((vb + vg) * pow((1 + bj.D * vt) % R, -1, R) % R)
    cs.constrain(x3, cs.add(cs.const(1), cs.scale(tau, bj.D)), cs.add(beta, gamma))
    y3 = cs.private((vd + bj.A * vb - vg) * pow((1 - bj.D * vt) % R, -1, R) % R)
    cs.constrain(y3, cs.add(cs.const(1), cs.scale(tau, -bj.D)),
                 cs.add(delta, cs.scale(beta, bj.A), cs.scale(gamma, -1)))
    return x3, y3


def _scalar_windows(cs, bits, table, acc):
    bits = list(bits) + [{}] * (WIN * len(table) - len(bits))       # pad with constant 0
    for w, row in enumerate(table):
        pt = _lookup(cs, bits[WIN * w:WIN * w + WIN], row)
        acc = pt if acc is None else _add(cs, acc, pt)
    return acc


def open_row(cs, tables, x_lcs, y_lc, rho_value, c_pub):
    """Constraint (iv): rho*H_0 + sum x~_k H_k + y H_label equals the public commitment c_pub."""
    rho = cs.private(rho_value)
    acc = _scalar_windows(cs, cs.bits(rho, RHO_BITS), tables["rho"], None)
    for k, x in enumerate(x_lcs):
        xb = cs.bits(cs.add(x, cs.const(1 << (K_BITS - 1))), K_BITS)   # also range-checks x
        acc = _scalar_windows(cs, xb, tables["cols"][k], acc)
    hx, hy = tables["label"]
    label_pt = (cs.scale(y_lc, hx), cs.add(cs.const(1), cs.scale(y_lc, hy - 1)))   # y ? H : 0
    acc = _add(cs, acc, label_pt)
    cs.assert_zero(cs.sub(acc[0], c_pub[0]))
    cs.assert_zero(cs.sub(acc[1], c_pub[1]))
    return acc
