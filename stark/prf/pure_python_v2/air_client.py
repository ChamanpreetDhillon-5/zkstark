"""CTPG AIR: J local SGD steps on Merkle-committed data (one trace row per batch sample).

v2 (security parameters): the hash is the standard Plonky2 Poseidon (width 12, x^7, 8 + 22
rounds) with 4-element (256-bit) digests, the salt is 2 field elements (128 bits) and the
registered root C_i is 4 elements. The training constraints are unchanged.

v4 (committed update): the statement holds the commitment c_i = Poseidon(w_i(t+1), rho_i) with a fresh
128-bit salt rho_i instead of the update w_i(t+1) itself. The final row computes this sponge in the
columns of the leaf sponge (unused in that row) with rho_i in the salt columns, so a verifier of pi_i
learns c_i but not the update; the server, which receives (w_i(t+1), rho_i), checks the opening.

Trace (N = 256 rows at 55 FRI queries, 512 at 148; stark.trace_len): rows j*B .. j*B+B-1 are the B samples of step j (J*B = 64 rows), row
J*B holds the final weights, the remaining rows are random (zero-knowledge masking).

Per sample row (domain 'samp'):
  * the sample (x, y, salt) is authenticated against the registered Merkle root C_i: the leaf
    Poseidon(x, y, salt) and the path (sigma, sib, left, right) up to C_i are computed in the
    trace (C4, C4', C4'', C4'''), and the path bits recompose the public sample index S
  * prediction / error exactly as plain FL and SNARK:
        z = floor(<w,x>/2^f), z2 = floor(z^2/2^f), z3 = floor(z2 z/2^f),
        t1 = floor(c1 z/2^f), t3 = floor(c3 z3/2^f), err = c0 + t1 - t3 - y 2^f
  * acc_k accumulates err * x_k over the step's samples (domains 'start' and 'trans')
Per step-end row (domain 'end', rows B-1 and 2B-1):
  * g_k = floor(acc_k / (2^f B)); sign eps_k and magnitude a_k = (1-2 eps_k) g_k >= 0 (C6c i)
  * M = max_k a_k by a chain of pairwise maxima with selector bits mu (C6c ii, iii)
  * beta = [M <= tau] with the comparison witness (C6d), clip factor c (C6e)
  * s = floor(eta_t c / 2^f), u_k = floor(s g_k / 2^f), w_k(next) = w_k - u_k (C1)
Boundary: w at row 0 = w(t) (C2); at row J*B, Poseidon(w, rho) = c_i with rho in the salt columns and
the sponge in the leaf columns (C3: the final weights are the update committed to in c_i).

Every floor division is a = q 2^k + r with BOTH r (k bits) and q (signed) range-checked;
range checks use base-8 limbs l with prod_{v<8} (l - v) = 0 (degree 8 <= D / N).
"""
from operator import mul as _mul

import gl
import poseidon as ps
import stark

FB = 16
S = 1 << FB
D_FEAT = 24
DEPTH = 9                                  # data tree: n_i <= 512 leaves
SALT = 2                                   # salt elements per row (128 bits)
LEAF_LEN = D_FEAT + 1 + SALT               # x (24), y, salt (2)
LEAF_PERMS = -(-LEAF_LEN // ps.RATE)       # 4
DG = ps.DIGEST                             # 4
UPDATE_LEN = D_FEAT + SALT                 # w_i(t+1) (24), rho_i (2): the committed update
assert -(-UPDATE_LEN // ps.RATE) <= LEAF_PERMS        # its sponge fits the leaf-sponge columns

# signed quotient widths: identical to the SNARK circuit (snark/zkfl_snark/circuit.py)
Z_BITS, Z2_BITS, Z3_BITS = 22, 28, 33
T1_BITS, T3_BITS = 23, 26
G_BITS, A_BITS, CDIV_BITS = 30, 30, 33
S_BITS, U_BITS = 20, 32

P = gl.P


def limb_widths(nbits):
    return [3] * (nbits // 3) + ([nbits % 3] if nbits % 3 else [])


def limb_values(v, nbits):
    assert 0 <= v < (1 << nbits), (v, nbits)
    out, sh = [], 0
    for w in limb_widths(nbits):
        out.append((v >> sh) & ((1 << w) - 1))
        sh += w
    return out


class RangeChecks:
    """Bookkeeping of limb columns: name -> nbits."""

    def __init__(self, layout):
        self.L = layout
        self.bits = {}

    def add(self, name, nbits, count=1):
        for k in range(count):
            self.L.add(f"{name}#{k}", len(limb_widths(nbits)))
            self.bits[f"{name}#{k}"] = nbits

    def set(self, tr, name, row, value, k=0):
        tr.setv(f"{name}#{k}", row, limb_values(value, self.bits[f"{name}#{k}"]))

    def emit(self, E, dom, V, name, value, k=0):
        """limbs in range and sum_i 8^i l_i - value = 0."""
        key = f"{name}#{k}"
        rec = None
        for i, w in enumerate(limb_widths(self.bits[key])):
            l = V(key, i)
            E.emit(dom, limb_poly(l, w))
            t = gl.mul(l, gl.arr(8 ** i)) if i else l
            rec = t if rec is None else gl.add(rec, t)
        E.emit(dom, gl.sub(rec, value))

    def limbs(self, E, dom, V, name, k=0):
        """limb range checks only (the recomposed value is used directly in another constraint)."""
        key = f"{name}#{k}"
        for i, w in enumerate(limb_widths(self.bits[key])):
            E.emit(dom, limb_poly(V(key, i), w))

    def value(self, V, name, k=0):
        key = f"{name}#{k}"
        rec = None
        for i, _ in enumerate(limb_widths(self.bits[key])):
            l = V(key, i)
            t = gl.mul(l, gl.arr(8 ** i)) if i else l
            rec = t if rec is None else gl.add(rec, t)
        return rec


def commit_update(w, rho, record=None):
    """c_i = Poseidon(w_i(t+1), rho_i): the commitment to the update in the statements of pi_i and pi_a."""
    assert len(rho) == SALT
    return ps.hash_elems([int(v) % P for v in w] + [int(v) % P for v in rho], record)


def limb_poly(l, w):
    if w == 1:
        return gl.mul(l, gl.sub(l, gl.arr(1)))
    if w == 2:
        a = gl.mul(l, gl.sub(l, gl.arr(3)))                # l(l-3)
        return gl.mul(a, gl.add(a, gl.arr(2)))              # l(l-3)(l-1)(l-2) = a(a+2)
    u = gl.mul(l, gl.sub(l, gl.arr(7)))                    # l(l-7)
    return gl.mul(gl.mul(u, gl.add(u, gl.arr(6))), gl.mul(gl.add(u, gl.arr(10)), gl.add(u, gl.arr(12))))


# --------------------------------------------------------------------------- Poseidon in the AIR
def lin(vecs, coefs, const):
    """const + sum coef * vec (vectors are lists of field elements, ints act as constants)."""
    k, lc, lv = const, [], []
    for c, v in zip(coefs, vecs):
        if type(v) is int:
            k += c * v
        else:
            lc.append(c)
            lv.append(v)
    if not lv:
        return k % P
    if len(lv) == 1:
        c = lc[0]
        return [(c * a + k) % P for a in lv[0]]
    return [(sum(map(_mul, lc, col)) + k) % P for col in zip(*lv)]


def x7(v):
    if type(v) is int:
        return pow(v, 7, P)
    out = []
    for a in v:
        a2 = a * a % P
        out.append(a2 * a2 % P * a2 % P * a % P)
    return out


def perm_constraints(E, dom, s_in, col, need=range(ps.T)):
    """Poseidon permutation in the AIR. s_in: the 12 input values (vectors or ints); col(i) =
    trace column of S-box output i. Emits o_i - (affine input_i)^7 = 0 for the 118 S-boxes and
    returns the output state elements listed in `need` (others None)."""
    def get(q):
        return s_in[q[1]] if q[0] == "I" else col(q[1])

    for k, (keys, coefs, c) in enumerate(ps.TEMPLATE_IN):
        E.emit(dom, gl.sub(col(k), x7(lin([get(q) for q in keys], coefs, c))))
    out = [None] * ps.T
    for r in need:
        keys, coefs, c = ps.TEMPLATE_OUT[r]
        out[r] = lin([get(q) for q in keys], coefs, c)
    return out


def sponge_constraints(E, dom, elems, col):
    """hash_elems in the AIR: elems (vectors / ints), col(p, i) = S-box output i of permutation
    p. Returns the 4-element digest."""
    e = list(elems) + [0] * (-len(elems) % ps.RATE)
    cap = [len(elems) % P, 0, 0, 0]
    n = len(e) // ps.RATE
    for p in range(n):
        last = p == n - 1
        out = perm_constraints(E, dom, e[ps.RATE * p:ps.RATE * (p + 1)] + cap, lambda i, p=p: col(p, i),
                               range(DG) if last else range(ps.RATE, ps.T))
        if last:
            return out[:DG]
        cap = out[ps.RATE:]


def path_constraints(E, dom, V, h, depth, root):
    """Merkle path of the digest h (4 vectors) to the public root (4 ints); columns sig[l],
    sib/left/right[4 l + k], nd[l * N_SBOX + i]. Returns the recomposed leaf index."""
    one = gl.arr(1)
    idx = None
    for l in range(depth):
        sg = V("sig", l)
        E.emit(dom, gl.mul(sg, gl.sub(sg, one)))                                       # C4'
        lf = [V("left", DG * l + k) for k in range(DG)]
        rt = [V("right", DG * l + k) for k in range(DG)]
        for k in range(DG):
            sb = V("sib", DG * l + k)
            E.emit(dom, gl.sub(lf[k], gl.add(h[k], gl.mul(sg, gl.sub(sb, h[k])))))   # left
            E.emit(dom, gl.sub(rt[k], gl.add(sb, gl.mul(sg, gl.sub(h[k], sb)))))     # right
        h = perm_constraints(E, dom, lf + rt + [0] * ps.CAP, lambda i, l=l: V("nd", l * ps.N_SBOX + i),
                             range(DG))[:DG]
        t = gl.mul(sg, gl.arr(1 << l)) if l else sg
        idx = t if idx is None else gl.add(idx, t)
    for k in range(DG):
        E.emit(dom, gl.sub(h[k], gl.arr(root[k])))                                     # C4''
    return idx


def path_witness(tr, r, h, idx, sibs, depth):
    """Trace values of a Merkle path (see path_constraints); returns the root."""
    rec = []
    for l in range(depth):
        sg = (idx >> l) & 1
        sb = [int(v) for v in sibs[l]]
        lf, rt = (sb, h) if sg else (h, sb)
        tr.set("sig", r, sg, l)
        for k in range(DG):
            tr.set("sib", r, sb[k], DG * l + k)
            tr.set("left", r, lf[k], DG * l + k)
            tr.set("right", r, rt[k], DG * l + k)
        h = ps.compress(lf, rt, rec)
    tr.setv("nd", r, rec)
    return h


# --------------------------------------------------------------------------- the AIR
class ClientAIR:
    label = b"CTPG"

    def __init__(self, J=2, B=32, d=D_FEAT):
        assert d == D_FEAT
        self.J, self.B, self.d = J, B, d
        self.lgB = B.bit_length() - 1
        assert 1 << self.lgB == B
        rows = J * B
        self.N = stark.trace_len(rows + 1)                 # 256 rows at 55 FRI queries, 512 at 148
        self.D = 8 * self.N
        self.final_row = rows
        L = stark.Layout()
        L.add("w", d, "A")
        L.add("x", d, "A")
        L.add("acc", d, "A")
        L.add("y", 1, "A")
        L.add("t1", 1, "A")
        L.add("t3", 1, "A")
        L.add("salt", SALT)
        for q in ("z", "z2", "z3"):
            L.add(q)
        L.add("lf", LEAF_PERMS * ps.N_SBOX)                 # leaf sponge S-box outputs
        L.add("nd", DEPTH * ps.N_SBOX)                      # path node S-box outputs
        L.add("sig", DEPTH)
        for q in ("sib", "left", "right"):
            L.add(q, DEPTH * DG)
        L.add("g", d)
        L.add("eps", d)
        L.add("m", d - 1)
        L.add("mu", d - 1)
        for q in ("beta", "c", "rc", "s"):
            L.add(q)
        L.add("u", d)
        R = RangeChecks(L)
        for q, nb in (("z", Z_BITS), ("z2", Z2_BITS), ("z3", Z3_BITS), ("t1", T1_BITS), ("t3", T3_BITS)):
            R.add("r_" + q, FB)
            R.add("q_" + q, nb)
        R.add("r_g", FB + self.lgB, d)
        R.add("q_g", G_BITS, d)
        R.add("a", A_BITS, d)
        R.add("chain", A_BITS, d - 1)
        R.add("cmp", A_BITS + 1)
        R.add("rcl", A_BITS)
        R.add("rcu", A_BITS)
        R.add("q_c", CDIV_BITS)
        R.add("r_s", FB)
        R.add("q_s", S_BITS)
        R.add("r_u", FB, d)
        R.add("q_u", U_BITS, d)
        self.layout, self.R = L, R
        samp = list(range(rows))
        self.domains = {
            "samp": samp,
            "start": [j * B for j in range(J)],
            "trans": [r for r in range(rows - 1) if r % B != B - 1],
            "end": [j * B + B - 1 for j in range(J)],
            "first": [0],
            "last": [rows],
        }
        self.pub = None
        self.n_constraints = self._count()

    # ------------------------------------------------------------------ public inputs
    def set_public(self, w0, c, root, n_i, eta_q, tau_q, t, client, beacon):
        """Public inputs x_i = (w(t), c_i, C_i, n_i, eta_t, tau, t, id_i, beta); c_i commits to w_i(t+1). The
        batch indices are not an input: CTPG step 4 derives them from (C_i, r(t)) with
        r(t) = H(w(t), t, beta), so prover and verifier get the same S_{j,b}."""
        import prf
        assert len(c) == DG
        self.pub = {"w0": [int(v) for v in w0], "c": [int(v) % P for v in c], "root": [int(v) for v in root],
                    "n_i": int(n_i), "eta": int(eta_q), "tau": int(tau_q), "t": int(t),
                    "client": int(client), "beacon": [int(v) for v in beacon]}
        self.pub["r_t"] = prf.round_rand(self.pub["w0"], t, self.pub["beacon"])         # CTPG step 2
        self.pub["idx"] = prf.batch_rows(self.pub["root"], self.pub["r_t"], self.pub["n_i"],
                                         self.J, self.B)                               # CTPG step 4
        self._pcoef = None

    def public_digest(self):
        """Digest of all public inputs x_i, absorbed before the first challenge (CTPG step 17)."""
        return stark.G(stark.DOMAIN_STATEMENT, *(k.encode() + repr(self.pub[k]).encode() for k in sorted(self.pub)))

    def public_poly_coeffs(self):
        if self._pcoef is None:
            v = [0] * self.N
            v[:len(self.pub["idx"])] = [x % P for x in self.pub["idx"]]
            self._pcoef = {"S": gl.ntt(v, inverse=True)}
        return self._pcoef

    def _count(self):
        save, self.pub = self.pub, {"w0": [0] * self.d, "c": [0] * DG, "root": [0] * DG, "eta": 0, "tau": 0}
        z = [0]
        cA, cB = self.layout.ncols("A"), self.layout.ncols("B")
        V = stark.View(self.layout, [[0] for _ in range(cA)], [[0] for _ in range(cB)], [[0] for _ in range(cA)])
        E = stark.Emitter()
        self.constraints(E, V, {"S": z}, z)
        self.pub = save
        return len(E.items)

    # ------------------------------------------------------------------ constraints
    def constraints(self, E, V, pv, xs):
        d, R, pub = self.d, self.R, self.pub
        one = gl.arr(1)
        c2f = gl.arr(S)

        def lin_err(get):
            return gl.sub(gl.add(gl.sub(get("t1"), get("t3")), gl.arr(_SIG_C0)), gl.mul(get("y"), c2f))

        # ---- per sample: data authentication (C4) -----------------------------------
        e = [V("x", k) for k in range(d)] + [V("y")] + [V("salt", k) for k in range(SALT)]
        h = sponge_constraints(E, "samp", e, lambda p, i: V("lf", p * ps.N_SBOX + i))
        idx = path_constraints(E, "samp", V, h, DEPTH, pub["root"])                   # C4', C4''
        E.emit("samp", gl.sub(idx, pv["S"]))                                            # path = index S
        # ---- per sample: prediction and error (C7) -----------------------------------
        y = V("y")
        E.emit("samp", gl.mul(y, gl.sub(y, one)))
        dot = None
        for k in range(d):
            t = gl.mul(V("w", k), V("x", k))
            dot = t if dot is None else gl.add(dot, t)
        z, z2, z3 = V("z"), V("z2"), V("z3")
        for q, num, nb in (("z", dot, Z_BITS), ("z2", gl.mul(z, z), Z2_BITS), ("z3", gl.mul(z2, z), Z3_BITS),
                           ("t1", gl.mul(z, gl.arr(_SIG_C1)), T1_BITS),
                           ("t3", gl.mul(z3, gl.arr(_SIG_C3)), T3_BITS)):
            qv = V(q)
            E.emit("samp", gl.sub(gl.sub(num, gl.mul(qv, c2f)), R.value(V, "r_" + q)))
            R.limbs(E, "samp", V, "r_" + q)
            R.emit(E, "samp", V, "q_" + q, gl.add(qv, gl.arr(1 << (nb - 1))))
        err = lin_err(V)
        err_n = lin_err(V.nxt)
        for k in range(d):
            E.emit("start", gl.sub(V("acc", k), gl.mul(err, V("x", k))))
            E.emit("trans", gl.sub(gl.sub(V.nxt("acc", k), V("acc", k)), gl.mul(err_n, V.nxt("x", k))))
            E.emit("trans", gl.sub(V.nxt("w", k), V("w", k)))
        # ---- step end: gradient, clipping, update -------------------------------------
        gdiv = gl.arr(1 << (FB + self.lgB))
        a = []
        for k in range(d):
            g = V("g", k)
            E.emit("end", gl.sub(gl.sub(V("acc", k), gl.mul(g, gdiv)), R.value(V, "r_g", k)))
            R.limbs(E, "end", V, "r_g", k)
            R.emit(E, "end", V, "q_g", gl.add(g, gl.arr(1 << (G_BITS - 1))), k)
            ep = V("eps", k)
            E.emit("end", gl.mul(ep, gl.sub(ep, one)))
            ak = gl.mul(gl.sub(one, gl.add(ep, ep)), g)
            R.emit(E, "end", V, "a", ak, k)                                             # a_k >= 0
            a.append(ak)
        prev = a[0]
        for i in range(d - 1):
            A_, B_ = prev, a[i + 1]
            mu, m = V("mu", i), V("m", i)
            E.emit("end", gl.mul(mu, gl.sub(mu, one)))
            E.emit("end", gl.sub(m, gl.add(B_, gl.mul(mu, gl.sub(A_, B_)))))
            diff = gl.add(gl.sub(B_, gl.add(A_, one)), gl.mul(mu, gl.add(gl.sub(gl.add(A_, A_), gl.add(B_, B_)), one)))
            R.emit(E, "end", V, "chain", diff, i)               # mu (A-B) + (1-mu)(B-A-1) >= 0
            prev = m
        M = prev
        beta, c, rc, sv = V("beta"), V("c"), V("rc"), V("s")
        tau = gl.arr(pub["tau"])
        nb = gl.sub(one, beta)
        E.emit("end", gl.mul(beta, gl.sub(beta, one)))                                  # C6b
        cmpv = gl.add(gl.mul(beta, gl.sub(tau, M)), gl.mul(nb, gl.sub(gl.sub(M, tau), one)))
        R.emit(E, "end", V, "cmp", cmpv)                                                # C6d
        E.emit("end", gl.add(gl.mul(beta, gl.sub(c, c2f)),
                             gl.mul(nb, gl.sub(gl.add(gl.mul(c, M), rc), gl.mul(tau, c2f)))))   # C6e
        R.emit(E, "end", V, "rcl", rc)                                                  # r^c >= 0
        R.emit(E, "end", V, "rcu", gl.mul(nb, gl.sub(gl.sub(M, one), rc)))              # (1-beta)(M-1-r^c) >= 0
        R.emit(E, "end", V, "q_c", c)
        E.emit("end", gl.sub(gl.sub(gl.mul(gl.arr(pub["eta"]), c), gl.mul(sv, c2f)), R.value(V, "r_s")))
        R.limbs(E, "end", V, "r_s")
        R.emit(E, "end", V, "q_s", gl.add(sv, gl.arr(1 << (S_BITS - 1))))
        for k in range(d):
            u = V("u", k)
            E.emit("end", gl.sub(gl.sub(gl.mul(sv, V("g", k)), gl.mul(u, c2f)), R.value(V, "r_u", k)))
            R.limbs(E, "end", V, "r_u", k)
            R.emit(E, "end", V, "q_u", gl.add(u, gl.arr(1 << (U_BITS - 1))), k)
            E.emit("end", gl.add(gl.sub(V.nxt("w", k), V("w", k)), u))                  # C1
        # ---- boundary (C2, C3) --------------------------------------------------------
        for k in range(d):
            E.emit("first", gl.sub(V("w", k), gl.arr(pub["w0"][k] % P)))
        e = [V("w", k) for k in range(d)] + [V("salt", k) for k in range(SALT)]          # (w_i(t+1), rho_i)
        h = sponge_constraints(E, "last", e, lambda p, i: V("lf", p * ps.N_SBOX + i))
        for k in range(DG):
            E.emit("last", gl.sub(h[k], gl.arr(pub["c"][k])))                            # C3: = c_i

    # ------------------------------------------------------------------ witness
    def build_trace(self, w0, X, Y, salts, paths, eta_q, tau_q, rng, rho):
        """X [J*B][d], Y [J*B], salts [J*B][SALT], paths [J*B][DEPTH][4] (sibling digests), rho the salt
        of the update commitment -> trace.

        Returns (field trace, final weights as ints)."""
        d, B, R = self.d, self.B, self.R
        tr = stark.Trace(self.layout, self.N)
        w = [int(v) for v in w0]
        for j in range(self.J):
            acc = [0] * d
            for b in range(B):
                r = j * B + b
                x = [int(v) for v in X[r]]
                yv = int(Y[r])
                tr.setv("w", r, w)
                tr.setv("x", r, x)
                tr.set("y", r, yv)
                salt = [int(v) for v in salts[r]]
                assert len(salt) == SALT
                tr.setv("salt", r, salt)
                # leaf and path
                rec = []
                h = ps.hash_elems([v % P for v in x] + [yv] + salt, rec)
                tr.setv("lf", r, rec)
                h = path_witness(tr, r, h, int(self.pub["idx"][r]), paths[r], DEPTH)
                assert h == self.pub["root"], "sample not in the registered tree"
                # training arithmetic (identical to fl_core.local_train)
                dot = sum(wk * xk for wk, xk in zip(w, x))
                z = self._div(tr, "z", r, dot, Z_BITS)
                z2 = self._div(tr, "z2", r, z * z, Z2_BITS)
                z3 = self._div(tr, "z3", r, z2 * z, Z3_BITS)
                t1 = self._div(tr, "t1", r, _SIG_C1 * z, T1_BITS)
                t3 = self._div(tr, "t3", r, _SIG_C3 * z3, T3_BITS)
                err = _SIG_C0 + t1 - t3 - yv * S
                acc = [acc[k] + err * x[k] for k in range(d)]
                tr.setv("acc", r, acc)
            r = j * B + B - 1
            g = []
            for k in range(d):
                gk = acc[k] >> (FB + self.lgB)
                R.set(tr, "r_g", r, acc[k] - (gk << (FB + self.lgB)), k)
                R.set(tr, "q_g", r, gk + (1 << (G_BITS - 1)), k)
                tr.set("g", r, gk, k)
                tr.set("eps", r, 1 if gk < 0 else 0, k)
                R.set(tr, "a", r, abs(gk), k)
                g.append(gk)
            a = [abs(v) for v in g]
            prev = a[0]
            for i in range(d - 1):
                A_, B_ = prev, a[i + 1]
                mu = 1 if A_ >= B_ else 0
                m = A_ if mu else B_
                tr.set("mu", r, mu, i)
                tr.set("m", r, m, i)
                R.set(tr, "chain", r, (A_ - B_) if mu else (B_ - A_ - 1), i)
                prev = m
            M = prev
            beta = 1 if M <= tau_q else 0
            if beta:
                c, rc = S, 0
            else:
                c = (tau_q * S) // M
                rc = tau_q * S - c * M
            tr.set("beta", r, beta)
            tr.set("c", r, c)
            tr.set("rc", r, rc)
            R.set(tr, "cmp", r, (tau_q - M) if beta else (M - tau_q - 1))
            R.set(tr, "rcl", r, rc)
            R.set(tr, "rcu", r, 0 if beta else M - 1 - rc)
            R.set(tr, "q_c", r, c)
            sv = self._div(tr, "s", r, eta_q * c, S_BITS)
            u = []
            for k in range(d):
                prod = sv * g[k]
                uk = prod >> FB
                R.set(tr, "r_u", r, prod - (uk << FB), k)
                R.set(tr, "q_u", r, uk + (1 << (U_BITS - 1)), k)
                tr.set("u", r, uk, k)
                u.append(uk)
            w = [w[k] - u[k] for k in range(d)]
        tr.setv("w", self.final_row, w)
        rho = [int(v) for v in rho]
        tr.setv("salt", self.final_row, rho)
        rec = []
        c = commit_update(w, rho, rec)
        tr.setv("lf", self.final_row, rec)
        assert c == self.pub["c"], "the final weights do not open c_i"
        rand_rows = range(self.final_row + 1, self.N)
        return tr.field(rng, rand_rows), w

    def _div(self, tr, name, r, num, qbits):
        q = num >> FB
        self.R.set(tr, "r_" + name, r, num - (q << FB))
        self.R.set(tr, "q_" + name, r, q + (1 << (qbits - 1)))
        tr.set(name, r, q)
        return q


def _sig_consts():
    import fixedpoint as fp
    return fp.SIG_C0, fp.SIG_C1, fp.SIG_C3


import pathsetup  # noqa: E402,F401  (FL/plain_fl on sys.path)
_SIG_C0, _SIG_C1, _SIG_C3 = _sig_consts()
