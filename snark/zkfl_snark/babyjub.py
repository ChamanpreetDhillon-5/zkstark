"""Baby Jubjub: twisted Edwards curve a*u^2 + v^2 = 1 + d*u^2*v^2 over F_p (the SNARK scalar field).

Because its base field is the circuit field, point addition is native R1CS arithmetic.
Used for Pedersen commitments to data rows (Algorithm 1b of the document).
"""
import secrets

from field import R

A = 168700
D = 168696
ORDER = 2736030358979909402780800718157159386076813972158567259200215660948447373041   # l (subgroup)
BASE8 = (5299619240641551281634865583518297030282874472190772894086521144482721001553,
         16950150798460657717958625567821834550301663161624707787222815936182638968203)
ZERO = (0, 1)                                       # identity


def on_curve(p):
    x, y = p
    return (A * x * x + y * y - 1 - D * x * x % R * y * y) % R == 0


def add(p, q):
    """Complete twisted-Edwards addition (also doubling)."""
    x1, y1 = p
    x2, y2 = q
    t = D * x1 % R * x2 % R * y1 % R * y2 % R
    x3 = (x1 * y2 + y1 * x2) * pow((1 + t) % R, -1, R) % R
    y3 = (y1 * y2 - A * x1 * x2) * pow((1 - t) % R, -1, R) % R
    return x3, y3


def neg(p):
    return (-p[0]) % R, p[1]


def mul(k, p):
    out, base = ZERO, p
    while k:
        if k & 1:
            out = add(out, base)
        base = add(base, base)
        k >>= 1
    return out


def in_subgroup(p):
    return on_curve(p) and mul(ORDER, p) == ZERO


def random_scalar():
    return 1 + secrets.randbelow(ORDER - 1)


def check_params():
    assert on_curve(BASE8), "BASE8 not on the curve"
    assert mul(ORDER, BASE8) == ZERO, "BASE8 does not have order l"
    assert BASE8 != ZERO
