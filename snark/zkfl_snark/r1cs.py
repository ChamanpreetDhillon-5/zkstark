"""R1CS builder: variables, linear combinations and gadgets (multiplication, booleans,
bit-decomposition range checks, floor division).

Values are exact signed Python integers; they are mapped into F_p only for the QAP.

Two modes with identical structure (the circuit never branches on values):
  * "setup": records the constraint matrices A, B, C (rows of (var, coeff) pairs)
  * "prove": records only the evaluated rows A_j.v, B_j.v, C_j.v and checks every
             constraint modulo p, so a wrong witness is caught immediately.

Variable 0 is the constant 1, variables 1..m are public inputs, the rest are private.
A linear combination (LC) is a dict {var_index: coeff}.
"""
from field import R


class Unprovable(ValueError):
    """An honest value falls outside a range check of the circuit."""


class Builder:
    def __init__(self, mode):
        assert mode in ("setup", "prove")
        self.mode = mode
        self.vals = [1]
        self.n_public = 0
        self.rows = []                   # setup: (A, B, C) rows
        self.ev = ([], [], [])           # prove: evaluated rows

    # ---------------------------------------------------------------- variables
    def public(self, value):
        assert len(self.vals) == self.n_public + 1, "public inputs must come first"
        self.vals.append(int(value))
        self.n_public += 1
        return {len(self.vals) - 1: 1}

    def private(self, value):
        self.vals.append(int(value))
        return {len(self.vals) - 1: 1}

    def value(self, lc):
        v = self.vals
        return sum(c * v[i] for i, c in lc.items())

    # ---------------------------------------------------------------- LC helpers
    @staticmethod
    def const(c):
        return {0: c} if c else {}

    @staticmethod
    def add(*lcs):
        out = {}
        for lc in lcs:
            for i, c in lc.items():
                out[i] = out.get(i, 0) + c
        return {i: c for i, c in out.items() if c}

    @staticmethod
    def scale(lc, k):
        return {i: c * k for i, c in lc.items()} if k else {}

    def sub(self, a, b):
        return self.add(a, self.scale(b, -1))

    # ---------------------------------------------------------------- constraints
    def constrain(self, a, b, c):
        """<a, v> * <b, v> = <c, v>."""
        if self.mode == "setup":
            self.rows.append((tuple(a.items()), tuple(b.items()), tuple(c.items())))
        else:
            va, vb, vc = self.value(a), self.value(b), self.value(c)
            if (va * vb - vc) % R:                    # fixed-point rows hold over Z, curve rows mod p
                raise AssertionError(f"constraint {len(self.ev[0])} violated: {va}*{vb} != {vc}")
            self.ev[0].append(va)
            self.ev[1].append(vb)
            self.ev[2].append(vc)

    @property
    def n_constraints(self):
        return len(self.rows) if self.mode == "setup" else len(self.ev[0])

    def mul(self, a, b):
        out = self.private(self.value(a) * self.value(b))
        self.constrain(a, b, out)
        return out

    def assert_zero(self, a):
        self.constrain(a, {0: 1}, {})

    def boolean(self, lc):
        self.constrain(lc, lc, lc)                    # b * b = b

    def bits(self, lc, nbits):
        """Range check 0 <= <lc,v> < 2^nbits by bit decomposition (nbits + 1 constraints)."""
        v = self.value(lc)
        if self.mode == "prove" and not 0 <= v < (1 << nbits):
            raise Unprovable(f"value {v} outside [0, 2^{nbits})")
        acc, out = {}, []
        for i in range(nbits):
            b = self.private((v >> i) & 1 if v >= 0 else 0)
            self.boolean(b)
            acc[next(iter(b))] = 1 << i
            out.append(b)
        self.assert_zero(self.sub(lc, acc))
        return out                                    # the bit LCs, least significant first

    def signed_range(self, lc, nbits):
        """-2^(nbits-1) <= <lc,v> < 2^(nbits-1)."""
        self.bits(self.add(lc, self.const(1 << (nbits - 1))), nbits)

    def floor_div(self, num, d_log2, q_bits):
        """q = floor(<num,v> / 2^d_log2) with remainder 0 <= r < 2^d_log2 and q range-checked."""
        q = self.private(self.value(num) >> d_log2)
        self.bits(self.sub(num, self.scale(q, 1 << d_log2)), d_log2)
        self.signed_range(q, q_bits)
        return q
