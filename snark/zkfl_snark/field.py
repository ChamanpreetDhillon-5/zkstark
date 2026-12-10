"""BN254 fields, radix-2 NTT over the scalar field F_r, and polynomial helpers."""

# base field of BN254 (curve coordinates)
P = 21888242871839275222246405745257275088696311157297823662689037894645226208583
# scalar field F_p of the SNARK (group order); called F_p in the algorithm document
R = 21888242871839275222246405745257275088548364400416034343698204186575808495617

TWO_ADICITY = 28
_GEN = 5                                            # multiplicative generator of F_r^*
ROOT_2_28 = pow(_GEN, (R - 1) >> TWO_ADICITY, R)    # primitive 2^28-th root of unity
COSET = _GEN                                        # coset shift for the quotient


def inv(a):
    return pow(a, R - 2, R)


def batch_inv(xs, mod=R):
    """Montgomery batch inversion (all xs non-zero)."""
    n = len(xs)
    pref = [1] * (n + 1)
    acc = 1
    for i, x in enumerate(xs):
        pref[i] = acc
        acc = acc * x % mod
    inv_acc = pow(acc, mod - 2, mod)
    out = [0] * n
    for i in range(n - 1, -1, -1):
        out[i] = inv_acc * pref[i] % mod
        inv_acc = inv_acc * xs[i] % mod
    return out


def root_of_unity(n):
    assert n & (n - 1) == 0 and n.bit_length() - 1 <= TWO_ADICITY
    return pow(ROOT_2_28, (1 << TWO_ADICITY) // n, R)


def _bit_reverse(a):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]


def ntt(a, omega):
    """In-place iterative Cooley-Tukey NTT: a[k] <- sum_j a[j] omega^(jk)."""
    n = len(a)
    _bit_reverse(a)
    m = 1
    while m < n:
        w_m = pow(omega, n // (2 * m), R)
        tw = [1] * m
        for k in range(1, m):
            tw[k] = tw[k - 1] * w_m % R
        for start in range(0, n, 2 * m):
            for k in range(m):
                i = start + k
                j = i + m
                t = tw[k] * a[j] % R
                u = a[i]
                a[i] = (u + t) % R
                a[j] = (u - t) % R
        m <<= 1
    return a


def intt(a, omega):
    n = len(a)
    ntt(a, inv(omega))
    n_inv = inv(n)
    for i in range(n):
        a[i] = a[i] * n_inv % R
    return a


def lagrange_at(s, n, omega):
    """[L_0(s), ..., L_{n-1}(s)] for the domain {omega^j}, L_j(s) = w^j (s^n - 1) / (n (s - w^j))."""
    zs = (pow(s, n, R) - 1) % R
    pts = [1] * n
    for j in range(1, n):
        pts[j] = pts[j - 1] * omega % R
    dens = batch_inv([(s - x) % R for x in pts])
    c = zs * inv(n) % R
    return [c * pts[j] % R * dens[j] % R for j in range(n)]


def poly_eval(coeffs, x):
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % R
    return acc
