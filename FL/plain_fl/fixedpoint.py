"""Fixed-point arithmetic with scale f = 2^FRAC_BITS (signed int64).

This is the reference arithmetic. The SNARK and STARK circuits must reproduce
exactly these operations (same rounding, same order) so that the final models
of all three methods are bit-identical.

Rounding rule: every rescale is a FLOOR (arithmetic right shift / floor division),
which in a circuit is "q = floor(a / m)" with a range-checked remainder 0 <= r < m.
"""
import numpy as np

import config

FB = config.FRAC_BITS
SCALE = 1 << FB


def to_fp(x):
    """Quantize real values: round-to-nearest(x * f)."""
    return np.rint(np.asarray(x, dtype=np.float64) * SCALE).astype(np.int64)


def from_fp(a):
    return np.asarray(a, dtype=np.float64) / SCALE


def mul(a, b):
    """Fixed-point product: floor(a * b / f)."""
    return (np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)) >> FB


def const(x):
    return int(np.rint(x * SCALE))


def eta_fp(p, t):
    """Fixed-point learning rate of round t: round(eta_0 * gamma^t * f).

    Computed outside the circuits from the public round index t, and given to the
    SNARK / STARK circuits as a public input, so all methods use the same integer.
    """
    return const(config.eta_at(p, t))


# Constants of the degree-3 sigmoid  sigma(z) = c0 + c1 z - c3 z^3
SIG_C0 = const(config.SIG_C0)
SIG_C1 = const(config.SIG_C1)
SIG_C3 = const(config.SIG_C3)


def sigmoid_poly(z):
    """sigma(z) = c0 + floor(c1*z/f) - floor(c3*z^3/f), with z^3 = floor(floor(z*z/f)*z/f)."""
    z2 = mul(z, z)
    z3 = mul(z2, z)
    return SIG_C0 + mul(SIG_C1, z) - mul(SIG_C3, z3)
