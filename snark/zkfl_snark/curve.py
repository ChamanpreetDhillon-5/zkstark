"""BN254 groups G1 / G2 on raw Python ints (Jacobian coordinates), fixed-base tables,
Pippenger multi-scalar multiplication, serialization, and pairing checks (py_ecc).

G1: y^2 = x^3 + 3 over F_P.  G2: the sextic twist over F_P2 = F_P[u]/(u^2 + 1).
Affine points are tuples, the point at infinity is None. Jacobian points (X, Y, Z) use Z = 0
for infinity.
"""
from field import P, R

# --------------------------------------------------------------------------- generators
G1_GEN = (1, 2)
G2_GEN = ((10857046999023057135944570762232829481370756359578518086990519993285655852781,
           11559732032986387107991004021392285783925812861821192530917403151452391805634),
          (8495653923123431417604973247489272438418190587263600148770280649306958101930,
           4082367875863433681332203403145435568316851327593401208105741076214120093531))


# --------------------------------------------------------------------------- G1
class G1:
    INF = (1, 1, 0)
    SIZE = 64                        # bytes of a serialized affine point

    @staticmethod
    def neg(pt):
        return None if pt is None else (pt[0], (-pt[1]) % P)

    @staticmethod
    def dbl(p1):
        X, Y, Z = p1
        if Z == 0 or Y == 0:
            return (1, 1, 0)
        A = X * X % P
        B = Y * Y % P
        C = B * B % P
        D = 2 * ((X + B) * (X + B) - A - C) % P
        E = 3 * A % P
        X3 = (E * E - 2 * D) % P
        return (X3, (E * (D - X3) - 8 * C) % P, 2 * Y * Z % P)

    @staticmethod
    def madd(p1, q):
        """Jacobian + affine (q not infinity)."""
        X1, Y1, Z1 = p1
        x2, y2 = q
        if Z1 == 0:
            return (x2, y2, 1)
        Z1Z1 = Z1 * Z1 % P
        H = (x2 * Z1Z1 - X1) % P
        r = 2 * (y2 * Z1 * Z1Z1 - Y1) % P
        if H == 0:
            return G1.dbl(p1) if r == 0 else (1, 1, 0)
        HH = H * H % P
        I = 4 * HH
        J = H * I % P
        V = X1 * I % P
        X3 = (r * r - J - 2 * V) % P
        return (X3, (r * (V - X3) - 2 * Y1 * J) % P, ((Z1 + H) * (Z1 + H) - Z1Z1 - HH) % P)

    @staticmethod
    def add(p1, p2):
        X1, Y1, Z1 = p1
        X2, Y2, Z2 = p2
        if Z1 == 0:
            return p2
        if Z2 == 0:
            return p1
        Z1Z1 = Z1 * Z1 % P
        Z2Z2 = Z2 * Z2 % P
        U1 = X1 * Z2Z2 % P
        S1 = Y1 * Z2 * Z2Z2 % P
        H = (X2 * Z1Z1 - U1) % P
        r = 2 * (Y2 * Z1 * Z1Z1 - S1) % P
        if H == 0:
            return G1.dbl(p1) if r == 0 else (1, 1, 0)
        I = 4 * H * H % P
        J = H * I % P
        V = U1 * I % P
        X3 = (r * r - J - 2 * V) % P
        return (X3, (r * (V - X3) - 2 * S1 * J) % P,
                ((Z1 + Z2) * (Z1 + Z2) - Z1Z1 - Z2Z2) * H % P)

    @staticmethod
    def to_affine_many(pts):
        idx = [i for i, p in enumerate(pts) if p[2] != 0]
        out = [None] * len(pts)
        if not idx:
            return out
        from field import batch_inv
        zinv = batch_inv([pts[i][2] for i in idx], P)
        for i, zi in zip(idx, zinv):
            X, Y, _ = pts[i]
            z2 = zi * zi % P
            out[i] = (X * z2 % P, Y * z2 * zi % P)
        return out

    @staticmethod
    def to_bytes(pt):
        if pt is None:
            return bytes(64)
        return pt[0].to_bytes(32, "big") + pt[1].to_bytes(32, "big")

    @staticmethod
    def from_bytes(b, off=0):
        x = int.from_bytes(b[off:off + 32], "big")
        y = int.from_bytes(b[off + 32:off + 64], "big")
        return None if x == 0 and y == 0 else (x, y)

    @staticmethod
    def on_curve(pt):
        return pt is None or (pt[1] * pt[1] - pt[0] ** 3 - 3) % P == 0


# --------------------------------------------------------------------------- F_P2 and G2
def f2mul(a, b):
    a0, a1 = a
    b0, b1 = b
    t0 = a0 * b0
    t1 = a1 * b1
    return ((t0 - t1) % P, ((a0 + a1) * (b0 + b1) - t0 - t1) % P)


def f2sqr(a):
    a0, a1 = a
    return ((a0 + a1) * (a0 - a1) % P, 2 * a0 * a1 % P)


def f2inv(a):
    a0, a1 = a
    t = pow((a0 * a0 + a1 * a1) % P, P - 2, P)
    return (a0 * t % P, (-a1) * t % P)


F2_ZERO = (0, 0)
F2_ONE = (1, 0)
# twist coefficient b2 = 3 / (9 + u)
B2 = f2mul((3, 0), f2inv((9, 1)))


class G2:
    INF = (F2_ONE, F2_ONE, F2_ZERO)
    SIZE = 128

    @staticmethod
    def neg(pt):
        return None if pt is None else (pt[0], ((-pt[1][0]) % P, (-pt[1][1]) % P))

    @staticmethod
    def dbl(p1):
        X, Y, Z = p1
        if Z == F2_ZERO or Y == F2_ZERO:
            return G2.INF
        A = f2sqr(X)
        B = f2sqr(Y)
        C = f2sqr(B)
        XB = ((X[0] + B[0]) % P, (X[1] + B[1]) % P)
        t = f2sqr(XB)
        D = (2 * (t[0] - A[0] - C[0]) % P, 2 * (t[1] - A[1] - C[1]) % P)
        E = (3 * A[0] % P, 3 * A[1] % P)
        F = f2sqr(E)
        X3 = ((F[0] - 2 * D[0]) % P, (F[1] - 2 * D[1]) % P)
        e = f2mul(E, ((D[0] - X3[0]) % P, (D[1] - X3[1]) % P))
        Y3 = ((e[0] - 8 * C[0]) % P, (e[1] - 8 * C[1]) % P)
        yz = f2mul(Y, Z)
        return (X3, Y3, (2 * yz[0] % P, 2 * yz[1] % P))

    @staticmethod
    def madd(p1, q):
        X1, Y1, Z1 = p1
        x2, y2 = q
        if Z1 == F2_ZERO:
            return (x2, y2, F2_ONE)
        Z1Z1 = f2sqr(Z1)
        U2 = f2mul(x2, Z1Z1)
        S2 = f2mul(y2, f2mul(Z1, Z1Z1))
        H = ((U2[0] - X1[0]) % P, (U2[1] - X1[1]) % P)
        r = (2 * (S2[0] - Y1[0]) % P, 2 * (S2[1] - Y1[1]) % P)
        if H == F2_ZERO:
            return G2.dbl(p1) if r == F2_ZERO else G2.INF
        HH = f2sqr(H)
        I = (4 * HH[0] % P, 4 * HH[1] % P)
        J = f2mul(H, I)
        V = f2mul(X1, I)
        rr = f2sqr(r)
        X3 = ((rr[0] - J[0] - 2 * V[0]) % P, (rr[1] - J[1] - 2 * V[1]) % P)
        a = f2mul(r, ((V[0] - X3[0]) % P, (V[1] - X3[1]) % P))
        b = f2mul(Y1, J)
        Y3 = ((a[0] - 2 * b[0]) % P, (a[1] - 2 * b[1]) % P)
        zh = f2sqr(((Z1[0] + H[0]) % P, (Z1[1] + H[1]) % P))
        Z3 = ((zh[0] - Z1Z1[0] - HH[0]) % P, (zh[1] - Z1Z1[1] - HH[1]) % P)
        return (X3, Y3, Z3)

    @staticmethod
    def add(p1, p2):
        X1, Y1, Z1 = p1
        X2, Y2, Z2 = p2
        if Z1 == F2_ZERO:
            return p2
        if Z2 == F2_ZERO:
            return p1
        Z1Z1 = f2sqr(Z1)
        Z2Z2 = f2sqr(Z2)
        U1 = f2mul(X1, Z2Z2)
        U2 = f2mul(X2, Z1Z1)
        S1 = f2mul(Y1, f2mul(Z2, Z2Z2))
        S2 = f2mul(Y2, f2mul(Z1, Z1Z1))
        H = ((U2[0] - U1[0]) % P, (U2[1] - U1[1]) % P)
        r = (2 * (S2[0] - S1[0]) % P, 2 * (S2[1] - S1[1]) % P)
        if H == F2_ZERO:
            return G2.dbl(p1) if r == F2_ZERO else G2.INF
        I = f2sqr((2 * H[0] % P, 2 * H[1] % P))
        J = f2mul(H, I)
        V = f2mul(U1, I)
        rr = f2sqr(r)
        X3 = ((rr[0] - J[0] - 2 * V[0]) % P, (rr[1] - J[1] - 2 * V[1]) % P)
        a = f2mul(r, ((V[0] - X3[0]) % P, (V[1] - X3[1]) % P))
        b = f2mul(S1, J)
        Y3 = ((a[0] - 2 * b[0]) % P, (a[1] - 2 * b[1]) % P)
        zz = f2sqr(((Z1[0] + Z2[0]) % P, (Z1[1] + Z2[1]) % P))
        Z3 = f2mul(((zz[0] - Z1Z1[0] - Z2Z2[0]) % P, (zz[1] - Z1Z1[1] - Z2Z2[1]) % P), H)
        return (X3, Y3, Z3)

    @staticmethod
    def to_affine_many(pts):
        idx = [i for i, p in enumerate(pts) if p[2] != F2_ZERO]
        out = [None] * len(pts)
        if not idx:
            return out
        zs = [pts[i][2] for i in idx]
        pref = []
        acc = F2_ONE
        for z in zs:
            pref.append(acc)
            acc = f2mul(acc, z)
        inv_acc = f2inv(acc)
        zinv = [None] * len(zs)
        for k in range(len(zs) - 1, -1, -1):
            zinv[k] = f2mul(inv_acc, pref[k])
            inv_acc = f2mul(inv_acc, zs[k])
        for i, zi in zip(idx, zinv):
            X, Y, _ = pts[i]
            z2 = f2sqr(zi)
            out[i] = (f2mul(X, z2), f2mul(Y, f2mul(z2, zi)))
        return out

    @staticmethod
    def to_bytes(pt):
        if pt is None:
            return bytes(128)
        (x0, x1), (y0, y1) = pt
        return b"".join(v.to_bytes(32, "big") for v in (x0, x1, y0, y1))

    @staticmethod
    def from_bytes(b, off=0):
        v = [int.from_bytes(b[off + 32 * i:off + 32 * i + 32], "big") for i in range(4)]
        return None if not any(v) else ((v[0], v[1]), (v[2], v[3]))

    @staticmethod
    def on_curve(pt):
        if pt is None:
            return True
        x, y = pt
        rhs = f2mul(f2sqr(x), x)
        rhs = ((rhs[0] + B2[0]) % P, (rhs[1] + B2[1]) % P)
        return f2sqr(y) == rhs


def to_affine(grp, pt):
    return grp.to_affine_many([pt])[0]


# --------------------------------------------------------------------------- scalar multiplication
def mul(grp, pt, k):
    """Variable-base double-and-add; returns affine."""
    k %= R
    if pt is None or k == 0:
        return None
    acc = grp.INF
    for bit in bin(k)[2:]:
        acc = grp.dbl(acc)
        if bit == "1":
            acc = grp.madd(acc, pt)
    return to_affine(grp, acc)


def add_affine(grp, *pts):
    acc = grp.INF
    for p in pts:
        if p is not None:
            acc = grp.madd(acc, p)
    return to_affine(grp, acc)


class FixedBase:
    """Window table for many multiplications of one base point (used by the setup)."""

    def __init__(self, grp, base, c=8, bits=254):
        self.grp, self.c = grp, c
        self.nwin = -(-bits // c)
        rows = []
        b = base
        for _ in range(self.nwin):
            jac = []
            acc = grp.INF
            for _d in range(1, 1 << c):
                acc = grp.madd(acc, b)
                jac.append(acc)
            row = grp.to_affine_many(jac)
            rows.append([None] + row)
            b = to_affine(grp, _times(grp, b, 1 << c))       # next window base: 2^c * b
        self.rows = rows

    def mul_jac(self, k):
        k %= R
        grp, c, mask = self.grp, self.c, (1 << self.c) - 1
        acc = grp.INF
        w = 0
        while k:
            d = k & mask
            if d:
                acc = grp.madd(acc, self.rows[w][d])
            k >>= c
            w += 1
        return acc

    def mul_many(self, scalars):
        """Affine results for a list of scalars (zero -> None)."""
        return self.grp.to_affine_many([self.mul_jac(k) for k in scalars])


def _times(grp, pt, k):
    acc = grp.INF
    for bit in bin(k)[2:]:
        acc = grp.dbl(acc)
        if bit == "1":
            acc = grp.madd(acc, pt)
    return acc


# --------------------------------------------------------------------------- Pippenger MSM
def msm(grp, points, scalars):
    """sum_i scalars[i] * points[i]; points affine (None allowed), returns Jacobian.

    Scalars above R/2 are replaced by R - k with a negated point, so small negative witness
    values stay small; scalar 1 (the many bit variables) is a plain addition.
    """
    half = R >> 1
    ones = grp.INF
    pts, sc = [], []
    for pt, k in zip(points, scalars):
        k %= R
        if k == 0 or pt is None:
            continue
        if k > half:
            k = R - k
            pt = grp.neg(pt)
        if k == 1:
            ones = grp.madd(ones, pt)
        else:
            pts.append(pt)
            sc.append(k)
    if not pts:
        return ones
    n = len(pts)
    order = sorted(range(n), key=lambda i: -sc[i].bit_length())
    pts = [pts[i] for i in order]
    sc = [sc[i] for i in order]
    blen = [k.bit_length() for k in sc]
    c = max(2, min(14, n.bit_length() - 4))
    mask = (1 << c) - 1
    nwin = -(-blen[0] // c)
    madd, add, dbl = grp.madd, grp.add, grp.dbl
    INF = grp.INF
    result = INF
    cnt = 0                          # scalars are sorted by bit length, longest first
    for w in range(nwin - 1, -1, -1):
        for _ in range(c):
            result = dbl(result)
        shift = w * c
        while cnt < n and blen[cnt] > shift:
            cnt += 1
        buckets = [None] * (mask + 1)
        for i in range(cnt):
            d = (sc[i] >> shift) & mask
            if d:
                b = buckets[d]
                buckets[d] = madd(INF if b is None else b, pts[i])
        running = INF
        total = INF
        started = False
        for d in range(mask, 0, -1):
            b = buckets[d]
            if b is not None:
                running = add(running, b)
                started = True
            if started:
                total = add(total, running)
        result = add(result, total)
    return add(result, ones)


def msm_bytes(grp, blob, scalars, offset_index=0):
    """MSM where the i-th point is stored serialized at blob[(offset_index+i)*SIZE]."""
    size = grp.SIZE
    pts, sc = [], []
    for i, k in enumerate(scalars):
        if k % R:
            pt = grp.from_bytes(blob, (offset_index + i) * size)
            if pt is not None:
                pts.append(pt)
                sc.append(k)
    return msm(grp, pts, sc)


# --------------------------------------------------------------------------- pairing (py_ecc)
def _pe_g1(pt):
    from py_ecc.optimized_bn128 import FQ
    return (FQ(pt[0]), FQ(pt[1]), FQ(1))


def _pe_g2(pt):
    from py_ecc.optimized_bn128 import FQ2
    return (FQ2([pt[0][0], pt[0][1]]), FQ2([pt[1][0], pt[1][1]]), FQ2([1, 0]))


def pairing_product_is_one(pairs):
    """True iff prod e(P_i, Q_i) == 1 for pairs [(G1 affine, G2 affine)] (one final exponentiation)."""
    from py_ecc.optimized_bn128 import FQ12, final_exponentiate, pairing
    f = FQ12.one()
    for p1, q2 in pairs:
        if p1 is None or q2 is None:
            continue
        f = f * pairing(_pe_g2(q2), _pe_g1(p1), final_exponentiate=False)
    return final_exponentiate(f) == FQ12.one()
