"""Goldilocks field F_p, p = 2^64 - 2^32 + 1, in pure Python (no numpy).

Same functions as stark/all_honest/gl.py.  A "vector" is a Python list of canonical ints
(0 <= v < p); a scalar is a Python int.  Every element-wise function accepts any mix of the two
(a scalar acts as a constant vector), so the AIR code is the same as in the numpy version.

Also: the quadratic extension F_p2 = F_p[X]/(X^2 - 7) used for the verifier's random challenges
and a radix-2 NTT.  2-adicity of p - 1 is 32, so every power-of-two domain up to 2^32 exists.
"""
import os
import struct
from operator import mul as _mul

P = (1 << 64) - (1 << 32) + 1
EPS = (1 << 32) - 1                       # 2^64 mod p
GEN = 7                                   # generator of F_p^*
W2 = 7                                    # non-residue for F_p2


def arr(x):
    """Scalar -> canonical int; list/tuple -> list of canonical ints."""
    if isinstance(x, (list, tuple, range)):
        return [int(v) % P for v in x]
    return int(x) % P


def from_signed(v):
    """(nested) lists of signed Python ints -> canonical field elements (same nesting)."""
    if isinstance(v, (list, tuple)):
        return [from_signed(x) for x in v]
    return int(v) % P


def to_signed(a):
    """Canonical elements -> Python ints in (-p/2, p/2]."""
    if not isinstance(a, (list, tuple)):
        a = [a]
    return [int(x) if int(x) <= P // 2 else int(x) - P for x in a]


# --------------------------------------------------------------------------- base field
def add(a, b):
    if type(a) is int:
        if type(b) is int:
            return (a + b) % P
        return [(a + y) % P for y in b]
    if type(b) is int:
        return [(x + b) % P for x in a]
    return [(x + y) % P for x, y in zip(a, b)]


def sub(a, b):
    if type(a) is int:
        if type(b) is int:
            return (a - b) % P
        return [(a - y) % P for y in b]
    if type(b) is int:
        return [(x - b) % P for x in a]
    return [(x - y) % P for x, y in zip(a, b)]


def neg(a):
    if type(a) is int:
        return (-a) % P
    return [(-x) % P for x in a]


def mul(a, b):
    if type(a) is int:
        if type(b) is int:
            return a * b % P
        return [a * y % P for y in b]
    if type(b) is int:
        return [x * b % P for x in a]
    return [x * y % P for x, y in zip(a, b)]


def sq(a):
    return mul(a, a)


def pow_(a, e):
    if type(a) is int:
        return pow(a, e, P)
    return [pow(x, e, P) for x in a]


def inv(a):
    """Element-wise inverse (a != 0)."""
    return pow_(a, P - 2)


def inv_int(x):
    return pow(int(x) % P, P - 2, P)


def root_of_unity(n):
    """Generator of the multiplicative subgroup of order n (power of two)."""
    assert n & (n - 1) == 0 and n <= 1 << 32
    return pow(GEN, (P - 1) // n, P)


def powers(x, n):
    """[1, x, x^2, ..., x^(n-1)]."""
    x %= P
    out = [1] * n
    for i in range(1, n):
        out[i] = out[i - 1] * x % P
    return out


class SecureRng:
    """Cryptographic randomness from the operating system (os.urandom) for salts and
    zero-knowledge masking."""

    def getrandbits(self, k):
        return int.from_bytes(os.urandom((k + 7) // 8), "little") >> (-k % 8)


def rand(n, rng):
    """n uniform field elements by rejection sampling: 64 random bits, redrawn while v >= p, so every
    element is exactly uniform (the N = 50 runs used v >= p -> v - p, a bias below 2^-32 per element;
    no result depends on it). With a SecureRng the bits come from os.urandom."""
    if isinstance(rng, SecureRng):
        out = list(struct.unpack(f"<{n}Q", os.urandom(8 * n)))
        for i, v in enumerate(out):
            while v >= P:
                v = int.from_bytes(os.urandom(8), "little")
            out[i] = v
        return out
    out = [0] * n
    gb = rng.getrandbits
    for i in range(n):
        v = gb(64)
        while v >= P:
            v = gb(64)
        out[i] = v
    return out


def dot(c, v):
    """sum c_i v_i mod p (exact Python ints, one reduction)."""
    return sum(map(_mul, c, v)) % P


# --------------------------------------------------------------------------- NTT
_TW = {}


def _twiddles(n, inverse):
    """Per stage m (1, 2, 4, ...): [w_{2m}^k for k < m]; cached per (n, direction)."""
    key = (n, inverse)
    if key not in _TW:
        w = root_of_unity(n)
        if inverse:
            w = inv_int(w)
        st = []
        m = 1
        while m < n:
            st.append(powers(pow(w, n // (2 * m), P), m))
            m *= 2
        lg = n.bit_length() - 1
        rev = [int(format(i, f"0{lg}b")[::-1], 2) if lg else 0 for i in range(n)]
        _TW[key] = (st, rev)
    return _TW[key]


def _ntt1(a, inverse):
    n = len(a)
    if n == 1:
        return [a[0] % P]
    st, rev = _twiddles(n, inverse)
    x = [a[r] for r in rev]
    m = 1
    for tw in st:
        step = 2 * m
        for s in range(0, n, step):
            for k in range(m):
                i = s + k
                u = x[i]
                v = x[i + m] * tw[k] % P
                x[i] = (u + v) % P
                x[i + m] = (u - v) % P
        m = step
    if inverse:
        ni = inv_int(n)
        x = [v * ni % P for v in x]
    return x


def ntt(a, inverse=False):
    """Evaluations on <w_n> (natural order) of a coefficient vector (or of every row of a list
    of vectors); inverse: interpolation."""
    if a and isinstance(a[0], list):
        return [_ntt1(r, inverse) for r in a]
    return _ntt1(a, inverse)


def coset_eval(coeffs, shift, n, pw=None):
    """Evaluate polynomial(s) with coefficients (deg < n) on shift * <w_n>."""
    if coeffs and isinstance(coeffs[0], list):
        k = len(coeffs[0])
        pw = powers(shift, k) if pw is None else pw
        return [coset_eval(r, shift, n, pw) for r in coeffs]
    k = len(coeffs)
    pw = powers(shift, k) if pw is None else pw
    c = [x * y % P for x, y in zip(coeffs, pw)]
    if k < n:
        c += [0] * (n - k)
    return _ntt1(c, False)


# --------------------------------------------------------------------------- F_p2 = F_p[X]/(X^2 - 7)
def e_add(a, b):
    return add(a[0], b[0]), add(a[1], b[1])


def e_sub(a, b):
    return sub(a[0], b[0]), sub(a[1], b[1])


def e_mul(a, b):
    a0b0 = mul(a[0], b[0])
    a1b1 = mul(a[1], b[1])
    t = mul(add(a[0], a[1]), add(b[0], b[1]))
    return add(a0b0, mul(a1b1, W2)), sub(sub(t, a0b0), a1b1)


def e_mul_base(a, b):
    return mul(a[0], b), mul(a[1], b)


def e_int(a):
    return (int(a[0]), int(a[1]))
