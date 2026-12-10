"""C_train: the arithmetic circuit of J clipped SGD steps (Algorithm 2, lines 1-8).

It re-computes, constraint by constraint, exactly the fixed-point arithmetic of the plain FL
baseline (FL/plain_fl/fl_core.local_train):

    z     = floor(<w,x> / f)
    sigma = c0 + floor(c1 z / f) - floor(c3 z3 / f),  z3 = floor(floor(z^2/f) z / f)
    err   = sigma - y f
    g     = floor(sum_b err_b x_b / (f B))
    c     = f if ||g||_inf <= tau f else floor(tau f^2 / ||g||_inf)
    s     = floor(eta_t f * c / f)
    w    <- w - floor(s g / f)

Public inputs (indices 1..m): w(t) [d], w_i(t+1) [d], n_i, eta_t*f.
Private witness: the J batches (x, y), all products, quotients, remainder bits, signs,
clipping factor and intermediate weights.

Constraints enforced: (i) step 0 starts from the public w(t); (ii) every step computes the
gradient, the clipping factor and the update correctly (comparisons by bit-decomposition
range checks, division as multiplication, booleans as a*a = a); (iii) the last weights equal
the public w_i(t+1). n_i is public but unconstrained (as in the algorithm document).
"""
import plainfl  # noqa: F401  (puts FL/plain_fl on sys.path)
import config
import fixedpoint as fp
from r1cs import Builder

FB = fp.FB
S = fp.SCALE

# Range-check widths. Signed widths for quotients, derived from |z| < 2^21 (z_real < 32) with
# the measured maxima of real runs far below every bound (see README).
Z_BITS, Z2_BITS, Z3_BITS = 22, 28, 33
T1_BITS, T3_BITS = 23, 26
G_BITS = 30                 # gradient quotient (signed)
A_BITS = 30                 # |g|, max |g|, differences (unsigned)
CDIV_BITS = 33              # tau f^2 / D  (<= 2^32)
S_BITS, U_BITS = 20, 32     # step size eta_t*c and update floor(s g / f)


def batch_log2(batch):
    lg = batch.bit_length() - 1
    assert 1 << lg == batch, "batch size must be a power of two"
    return lg


def clip_factor(cs, g):
    """c = min(1, tau/||g||_inf) in fixed point, as an LC."""
    tau_q = fp.const(config.TAU)
    ts = tau_q * S
    # |g_k| with a sign bit each
    a = []
    for gk in g:
        sgn = cs.private(1 if cs.value(gk) < 0 else 0)
        cs.boolean(sgn)
        ak = cs.mul(gk, cs.add(cs.const(1), cs.scale(sgn, -2)))
        cs.bits(ak, A_BITS)
        a.append(ak)
    # m = max_k |g_k|: m >= a_k for all k and prod_k (m - a_k) = 0
    m = cs.private(max(cs.value(x) for x in a))
    prod = None
    for ak in a:
        diff = cs.sub(m, ak)
        cs.bits(diff, A_BITS)
        prod = diff if prod is None else cs.mul(prod, diff)
    cs.assert_zero(prod)
    # big = [m > tau f]
    mv = cs.value(m)
    big = cs.private(1 if mv > tau_q else 0)
    cs.boolean(big)
    u = cs.mul(big, cs.add(cs.scale(m, 2), cs.const(-2 * tau_q - 1)))
    cs.bits(cs.add(u, cs.const(tau_q), cs.scale(m, -1)), A_BITS + 1)    # big ? m-tau-1 : tau-m  >= 0
    # c_div = floor(tau f^2 / D), D = m if big else 1
    bm = cs.mul(big, m)
    D = cs.add(bm, cs.const(1), cs.scale(big, -1))
    c_div = cs.private(ts // max(cs.value(D), 1))
    cd = cs.mul(c_div, D)
    r = cs.add(cs.const(ts), cs.scale(cd, -1))
    cs.bits(r, A_BITS)                                          # r >= 0
    cs.bits(cs.add(D, cs.const(-1), cs.scale(r, -1)), A_BITS)   # r <= D - 1
    cs.bits(c_div, CDIV_BITS)
    bc = cs.mul(big, c_div)
    return cs.add(bc, cs.const(S), cs.scale(big, -S))           # c = big ? c_div : f


def build(cs, w0, wJ, n_i, eta_q, batches, commit=None):
    """Lay out C_train in builder `cs`.

    w0, wJ: lists of d ints; batches: J pairs (X_b [B][d] fixed-point ints, y_b [B] in {0,1}).
    commit (optional, data-commitment variant): {"tables": pedersen tables,
        "C": J*B public row commitments (u, v), "rho": J*B blindings}, in batch-row order.
    Returns the circuit's own final weights (ints).
    """
    d = len(w0)
    w_pub0 = [cs.public(v) for v in w0]
    w_pubJ = [cs.public(v) for v in wJ]
    cs.public(n_i)                                      # n_i: public (fixed by registration)
    eta = cs.public(eta_q)
    if commit is not None:                              # public C_{i,r} of every batch row
        import pedersen
        c_pub = [(cs.public(u), cs.public(v)) for u, v in commit["C"]]
    lgB = batch_log2(len(batches[0][1]))

    w = w_pub0                                          # (i) w_{i,0} = w(t)
    row = 0
    for Xb, yb in batches:
        gp = [dict() for _ in range(d)]
        for xrow, yv in zip(Xb, yb):
            x = [cs.private(v) for v in xrow]
            y = cs.private(yv)
            cs.boolean(y)
            if commit is not None:                      # (iv) the row opens its commitment
                pedersen.open_row(cs, commit["tables"], x, y, commit["rho"][row], c_pub[row])
            row += 1
            acc = cs.add(*[cs.mul(x[k], w[k]) for k in range(d)])
            z = cs.floor_div(acc, FB, Z_BITS)
            z2 = cs.floor_div(cs.mul(z, z), FB, Z2_BITS)
            z3 = cs.floor_div(cs.mul(z2, z), FB, Z3_BITS)
            t1 = cs.floor_div(cs.scale(z, fp.SIG_C1), FB, T1_BITS)
            t3 = cs.floor_div(cs.scale(z3, fp.SIG_C3), FB, T3_BITS)
            err = cs.add(cs.const(fp.SIG_C0), t1, cs.scale(t3, -1), cs.scale(y, -S))
            for k in range(d):
                gp[k].update(cs.mul(err, x[k]))
        g = [cs.floor_div(gp[k], FB + lgB, G_BITS) for k in range(d)]
        c = clip_factor(cs, g)
        s = cs.floor_div(cs.mul(eta, c), FB, S_BITS)
        w = [cs.sub(w[k], cs.floor_div(cs.mul(s, g[k]), FB, U_BITS)) for k in range(d)]

    for k in range(d):                                  # (iii) w_{i,J} = w_i(t+1)
        cs.assert_zero(cs.sub(w[k], w_pubJ[k]))
    return [cs.value(wk) for wk in w]


def zero_inputs(d=config.D, J=None, batch=None):
    p = config.load_params()
    J = J or p["J"]
    batch = batch or p["BATCH"]
    return [0] * d, [0] * d, 0, 0, [([[0] * d for _ in range(batch)], [0] * batch) for _ in range(J)]


def setup_system():
    """Constraint matrices of C_train (structure only, zero inputs)."""
    cs = Builder("setup")
    build(cs, *zero_inputs())
    return cs


def setup_system_commit(tables):
    """C_train with the data-commitment openings (structure depends on the generators only)."""
    w0, wJ, n_i, eta, batches = zero_inputs()
    rows = sum(len(yb) for _, yb in batches)
    cs = Builder("setup")
    build(cs, w0, wJ, n_i, eta, batches, commit={"tables": tables, "C": [(0, 1)] * rows, "rho": [0] * rows})
    return cs
