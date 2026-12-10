"""Generic zk-STARK engine (AIR + FRI) for CTPG (client proofs) and SVA (aggregation proof) --
pure Python (no numpy).

Same protocol, same transcript and same proof content as stark/all_honest/stark.py; only the
arithmetic runs on Python ints/lists and the proof is serialised with `struct` instead of
numpy's .npz container.

Hashing: BLAKE2b with a separate personalization per use (domain separation), so that Merkle leaves,
Merkle nodes, transcript states, challenge squeezes, statement digests and proof digests can never
collide across uses: G_leaf, G_node, G_ts, G_sq below, and DOMAIN_* for the AIR modules.

Protocol (non-interactive, Fiat-Shamir with BLAKE2b):
  1. Interpolate every trace column over H = <w_N> (rows the AIR does not constrain carry
     random values, which masks the openings: zero-knowledge, CTPG step 24).
  2. Low-degree extend over the coset L = g<w_M>, M = BLOWUP * N, and commit the rows of the
     two column groups (A: columns also read at the next row, B: the rest) in Merkle trees,
     together with a random masking polynomial R of degree < D (FRI zero-knowledge).
  3. Draw alpha per constraint instance and beta, beta' per column (in F_p2).
  4. F(x) = sum_c alpha_c C_c(x)/Z_c(x) + sum_i (beta_i + beta'_i x^(D-N)) T_i(x) + R(x).
     F is committed and proven to have degree < D by FRI.
  5. Queries x_k from the transcript: open trace rows at x_k (group A also at w_N x_k), R at
     x_k and every FRI layer; the verifier recomputes F(x_k) from the openings.
"""
import hashlib
import math
import os
import struct
import time
from operator import mul as _mul

import gl

BLOWUP = 32
# FRI queries s at rate D/M = 1/4. Proven soundness with plain ALI (unique decoding) is ((1 + rho)/2)^s =
# (5/8)^s, 0.678 bits per query: s = 55 gives 37 bits, s = 148 gives 100 bits. Set with the environment
# variable ZKFL_FRI_QUERIES (the run scripts' --queries sets it before this module is imported).
QUERIES = int(os.environ.get("ZKFL_FRI_QUERIES", "55"))
COSET_BATCH = 2
P = gl.P


def proven_bits(queries=None, rho=0.25):
    """Proven FRI query soundness in bits with plain ALI: s * log2(2 / (1 + rho))."""
    return (QUERIES if queries is None else queries) * math.log2(2 / (1 + rho))


def trace_len(used_rows):
    """Trace length N: the smallest power of two >= 256 whose random rows (after `used_rows` constrained
    rows) hold the 2 * QUERIES opened points x and w x, as zero knowledge needs."""
    n = 256
    while used_rows + 2 * QUERIES > n:
        n *= 2
    return n


# --------------------------------------------------------------------------- layout
class Layout:
    """Named trace columns in two groups: 'A' (read at x and w x) and 'B' (read at x)."""

    def __init__(self):
        self.groups = {"A": [], "B": []}
        self.where = {}

    def add(self, name, count=1, group="B"):
        g = self.groups[group]
        self.where[name] = (group, len(g), count)
        g.extend(f"{name}[{k}]" for k in range(count))

    def ncols(self, group=None):
        return len(self.groups[group]) if group else len(self.groups["A"]) + len(self.groups["B"])

    def cols(self, name):
        g, base, cnt = self.where[name]
        return g, base, cnt


class Trace:
    """Integer trace builder: columns x rows as Python ints (signed allowed)."""

    def __init__(self, layout, n):
        self.L, self.n = layout, n
        self.v = {g: [[0] * n for _ in range(layout.ncols(g))] for g in ("A", "B")}

    def set(self, name, row, value, k=0):
        g, base, cnt = self.L.cols(name)
        assert 0 <= k < cnt, name
        self.v[g][base + k][row] = int(value)

    def setv(self, name, row, values):
        for k, v in enumerate(values):
            self.set(name, row, v, k)

    def field(self, rng, random_rows):
        """Field columns per group; rows in random_rows get uniformly random values (drawn column
        by column, the same order as the numpy version)."""
        random_rows = list(random_rows)
        out = {}
        for g in ("A", "B"):
            cols = [[v % P for v in col] for col in self.v[g]]
            if random_rows:
                r = gl.rand(len(cols) * len(random_rows), rng)
                nr = len(random_rows)
                for ci, col in enumerate(cols):
                    blk = r[ci * nr:(ci + 1) * nr]
                    for row, val in zip(random_rows, blk):
                        col[row] = val
            out[g] = cols
        return out


# --------------------------------------------------------------------------- constraint evaluation
class Emitter:
    def __init__(self):
        self.items = []

    def emit(self, domain, value):
        self.items.append((domain, value))


class View:
    """Column access for constraint evaluation at a set of points (columns are lists)."""

    def __init__(self, layout, VA, VB, VA_next):
        self.L, self.VA, self.VB, self.VAn = layout, VA, VB, VA_next

    def __call__(self, name, k=0):
        g, base, cnt = self.L.where[name]
        assert k < cnt, (name, k)
        return (self.VA if g == "A" else self.VB)[base + k]

    def nxt(self, name, k=0):
        g, base, cnt = self.L.where[name]
        assert g == "A" and k < cnt, name
        return self.VAn[base + k]


# --------------------------------------------------------------------------- hashing / Merkle (BLAKE2b)
DOMAIN_LEAF = b"zkfl-leaf"           # Merkle leaves (trace rows, R, FRI layer pairs)
DOMAIN_NODE = b"zkfl-node"           # Merkle inner nodes
DOMAIN_TS = b"zkfl-transcript"       # Fiat-Shamir transcript states
DOMAIN_SQ = b"zkfl-squeeze"          # challenge squeezes from a transcript state
DOMAIN_STATEMENT = b"zkfl-statement"  # digest of an AIR's public inputs (air_client, air_agg)
DOMAIN_PROOF = b"zkfl-proof"         # H(pi) in the leaves of R_A (air_agg)


def G(domain, *parts, size=32):
    """BLAKE2b with the personalization `domain` (domain separation between the uses of the hash)."""
    h = hashlib.blake2b(digest_size=size, person=domain)
    for p in parts:
        h.update(p)
    return h.digest()


def G_leaf(*parts):
    return G(DOMAIN_LEAF, *parts)


def G_node(*parts):
    return G(DOMAIN_NODE, *parts)


def u64(vals):
    """Little-endian uint64 bytes (= numpy uint64 .tobytes())."""
    vals = list(vals)
    return struct.pack(f"<{len(vals)}Q", *vals)


class MTree:
    def __init__(self, leaves):
        self.levels = [list(leaves)]
        lv = self.levels[0]
        while len(lv) > 1:
            lv = [G_node(lv[i], lv[i + 1]) for i in range(0, len(lv), 2)]
            self.levels.append(lv)
        self.root = lv[0]

    def path(self, i):
        out = []
        for lv in self.levels[:-1]:
            out.append(lv[i ^ 1])
            i >>= 1
        return b"".join(out)


def check_path(leaf, i, path, root):
    h = leaf
    for k in range(0, len(path), 32):
        s = path[k:k + 32]
        h = G_node(s, h) if i & 1 else G_node(h, s)
        i >>= 1
    return h == root


def row_leaves(V):
    """Leaf digests of the rows (points) of a [cols][points] field matrix."""
    return [G_leaf(u64(r)) for r in zip(*V)]


# --------------------------------------------------------------------------- transcript
class Transcript:
    def __init__(self, label):
        self.s = G(DOMAIN_TS, b"zkfl-stark", label)

    def absorb(self, *parts):
        self.s = G(DOMAIN_TS, self.s, *parts)

    def field(self, n):
        """n uniform field elements: 64-bit words of the squeeze, rejecting words >= p."""
        out = []
        ctr = 0
        while len(out) < n:
            d = G(DOMAIN_SQ, self.s, ctr.to_bytes(8, "little"), size=64)
            out.extend(v for v in struct.unpack("<8Q", d) if v < P)
            ctr += 1
        del out[n:]
        self.absorb(b"squeezed", n.to_bytes(8, "little"))
        return out

    def ext(self, n):
        v = self.field(2 * n)
        return v[:n], v[n:]

    def indices(self, n, m):
        return [x % m for x in self.field(n)]


# --------------------------------------------------------------------------- helpers
def zpoly(rows, n, x):
    """Z(x) = prod_{r in rows} (x - w_n^r) on the points x."""
    w = gl.root_of_unity(n)
    z = [1] * len(x)
    for r in rows:
        c = pow(w, r, P)
        z = [a * (b - c) % P for a, b in zip(z, x)]
    return z


def horner(coeffs, x):
    """coeffs: list of coefficient vectors (length n) evaluated at the points x -> [k][q]."""
    n = len(coeffs[0])
    pw = [gl.powers(xi, n) for xi in x]
    return [[sum(map(_mul, c, p)) % P for p in pw] for c in coeffs]


def _lincomb(coef, rows, n):
    """coef: (c0, c1) in F_p2 (one pair per row), rows: point-vectors (lists of length n, or
    constant ints) -> (s0, s1), the F_p2 point-vector sum_i coef_i * row_i."""
    c0, c1 = coef
    l0, l1, lists = [], [], []
    k0 = k1 = 0
    for a, b, r in zip(c0, c1, rows):
        if type(r) is int:
            k0 += a * r
            k1 += b * r
        else:
            l0.append(a)
            l1.append(b)
            lists.append(r)
    if not lists:
        return [k0 % P] * n, [k1 % P] * n
    s0, s1 = [0] * n, [0] * n
    for j, col in enumerate(zip(*lists)):
        s0[j] = (sum(map(_mul, l0, col)) + k0) % P
        s1[j] = (sum(map(_mul, l1, col)) + k1) % P
    return s0, s1


def _combine(air, E, alpha, zinv, VA, VB, beta, beta2, xs, Rv):
    """F = sum alpha C / Z + sum (beta + beta' x^(D-N)) T + R at a set of points (F_p2)."""
    n = len(xs)
    by_dom = {}
    for i, (dom, val) in enumerate(E.items):
        ids, vals = by_dom.setdefault(dom, ([], []))
        ids.append(i)
        vals.append(val)
    acc0, acc1 = [0] * n, [0] * n
    for dom, (ids, vals) in by_dom.items():
        s0, s1 = _lincomb(([alpha[0][i] for i in ids], [alpha[1][i] for i in ids]), vals, n)
        z = zinv[dom]
        acc0 = [(a + s * y) % P for a, s, y in zip(acc0, s0, z)]
        acc1 = [(a + s * y) % P for a, s, y in zip(acc1, s1, z)]
    T = list(VA) + list(VB)
    b1 = _lincomb(beta, T, n)
    b2 = _lincomb(beta2, T, n)
    xp = gl.pow_(list(xs), air.D - air.N)
    acc0 = [(a + u + v * x + r) % P for a, u, v, x, r in zip(acc0, b1[0], b2[0], xp, Rv[0])]
    acc1 = [(a + u + v * x + r) % P for a, u, v, x, r in zip(acc1, b1[1], b2[1], xp, Rv[1])]
    return acc0, acc1


def _fold(f, gamma, x):
    """One FRI fold: f'(x^2) = (f(x)+f(-x))/2 + gamma (f(x)-f(-x))/(2x)."""
    h = len(f[0]) // 2
    a = (f[0][:h], f[1][:h])
    b = (f[0][h:], f[1][h:])
    inv2 = gl.inv_int(2)
    s = gl.e_mul_base(gl.e_add(a, b), inv2)
    d = gl.e_mul_base(gl.e_sub(a, b), gl.mul(gl.inv(x), inv2))
    return gl.e_add(s, gl.e_mul((gamma[0], gamma[1]), d))


def _fri_leaves(f):
    h = len(f[0]) // 2
    f0, f1 = f
    Mx = [(f0[i], f1[i], f0[i + h], f1[i + h]) for i in range(h)]
    return [G_leaf(u64(m)) for m in Mx], Mx


# --------------------------------------------------------------------------- proof container
# name -> kind: 'B' raw bytes, 'Q' uint64 array with a shape
_FIELDS = [("roots", "B"), ("final", "Q"), ("rowA", "Q"), ("rowAn", "Q"), ("rowB", "Q"), ("R", "Q"),
           ("pA", "B"), ("pAn", "B"), ("pB", "B"), ("pR", "B"), ("fri_vals", "Q"), ("fri_paths", "B")]
_MAGIC = b"ZKSTARK1"


def _flatten(x):
    if isinstance(x, (list, tuple)):
        if x and isinstance(x[0], (list, tuple)):
            sub = [_flatten(v) for v in x]
            return [v for f, _ in sub for v in f], [len(x)] + sub[0][1]
        return list(x), [len(x)]
    return [x], []


def pack_proof(d):
    out = [_MAGIC]
    for name, kind in _FIELDS:
        v = d[name]
        if kind == "B":
            out.append(struct.pack("<BI", 0, len(v)) + v)
        else:
            flat, shape = _flatten(v)
            out.append(struct.pack("<B", len(shape)) + struct.pack(f"<{len(shape)}I", *shape)
                       + u64(flat))
    return b"".join(out)


def _reshape(flat, shape):
    if len(shape) <= 1:
        return list(flat)
    step = len(flat) // shape[0]
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def unpack_proof(buf):
    if buf[:len(_MAGIC)] != _MAGIC:
        raise ValueError("magic")
    pos, d = len(_MAGIC), {}
    for name, kind in _FIELDS:
        nd = buf[pos]
        pos += 1
        if kind == "B":
            if nd != 0:
                raise ValueError(name)
            (ln,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            d[name] = bytes(buf[pos:pos + ln])
            if len(d[name]) != ln:
                raise ValueError(name)
            pos += ln
        else:
            shape = list(struct.unpack_from(f"<{nd}I", buf, pos))
            pos += 4 * nd
            cnt = 1
            for s in shape:
                cnt *= s
            if pos + 8 * cnt > len(buf):
                raise ValueError(name)
            flat = struct.unpack_from(f"<{cnt}Q", buf, pos)
            pos += 8 * cnt
            d[name] = (shape, _reshape(flat, shape))
    if pos != len(buf):
        raise ValueError("trailing bytes")
    return d


# --------------------------------------------------------------------------- prover
def prove(air, trace, rng, stats=None):
    """trace: {'A': [cA][N], 'B': [cB][N]} field columns; rng: random.Random. Returns proof bytes."""
    st = stats if stats is not None else {}
    t0 = time.perf_counter()
    N, D, M = air.N, air.D, air.N * BLOWUP
    wM = gl.root_of_unity(M)
    cA = gl.ntt(trace["A"], inverse=True)
    cB = gl.ntt(trace["B"], inverse=True)
    r = gl.rand(2 * D, rng)                                       # masking polynomial R (F_p2)
    Rv = gl.coset_eval([r[:D], r[D:]], gl.GEN, M)
    pub = dict(air.public_poly_coeffs())
    shifts = [gl.GEN * pow(wM, c, P) % P for c in range(BLOWUP)]

    def coset_values(c):
        pw = gl.powers(shifts[c], N)
        return gl.coset_eval(cA, shifts[c], N, pw), gl.coset_eval(cB, shifts[c], N, pw)

    # pass 1: commit trace rows
    leavesA, leavesB = [None] * M, [None] * M
    for c in range(BLOWUP):
        VA, VB = coset_values(c)
        idx = range(c, M, BLOWUP)
        for i, la, lb in zip(idx, row_leaves(VA), row_leaves(VB)):
            leavesA[i], leavesB[i] = la, lb
        del VA, VB
    tA, tB = MTree(leavesA), MTree(leavesB)
    tR = MTree(row_leaves(Rv))
    tr = Transcript(air.label)
    tr.absorb(air.public_digest(), tA.root, tB.root, tR.root)
    st["commit_s"] = time.perf_counter() - t0

    # composition F on L (pass 2)
    t1 = time.perf_counter()
    alpha = tr.ext(air.n_constraints)
    ncol = air.layout.ncols()
    beta, beta2 = tr.ext(ncol), tr.ext(ncol)
    F0, F1 = [0] * M, [0] * M
    xs_all = gl.mul(gl.powers(wM, M), gl.GEN)
    for c0 in range(0, BLOWUP, COSET_BATCH):
        cs = list(range(c0, min(BLOWUP, c0 + COSET_BATCH)))
        VA = VB = VAn = None
        idx = []
        for c in cs:
            a, b = coset_values(c)
            an = [col[1:] + col[:1] for col in a]                  # value at w_N x = next position
            if VA is None:
                VA, VB, VAn = a, b, an
            else:
                VA = [u + v for u, v in zip(VA, a)]
                VB = [u + v for u, v in zip(VB, b)]
                VAn = [u + v for u, v in zip(VAn, an)]
            idx.extend(range(c, M, BLOWUP))
        xs = [xs_all[i] for i in idx]
        pv = {}
        for k, v in pub.items():
            vals = []
            for c in cs:
                vals.extend(gl.coset_eval(v, shifts[c], N))
            pv[k] = vals
        E = Emitter()
        air.constraints(E, View(air.layout, VA, VB, VAn), pv, xs)
        zinv = {d: gl.inv(zpoly(rows, N, xs)) for d, rows in air.domains.items()}
        f0, f1 = _combine(air, E, alpha, zinv, VA, VB, beta, beta2, xs,
                          ([Rv[0][i] for i in idx], [Rv[1][i] for i in idx]))
        for j, i in enumerate(idx):
            F0[i], F1[i] = f0[j], f1[j]
        del E, VA, VB, VAn
    st["compose_s"] = time.perf_counter() - t1

    # FRI
    t2 = time.perf_counter()
    nl = D.bit_length() - 1
    f = (F0, F1)
    layers, trees = [], []
    shift = gl.GEN
    for e in range(nl):
        lv, Mx = _fri_leaves(f)
        t = MTree(lv)
        trees.append(t)
        layers.append(Mx)
        tr.absorb(t.root)
        gamma = tr.ext(1)
        n_e = len(f[0])
        x = gl.mul(gl.powers(gl.root_of_unity(n_e), n_e // 2), shift)
        f = _fold(f, (gamma[0][0], gamma[1][0]), x)
        shift = shift * shift % P
    final = (int(f[0][0]), int(f[1][0]))
    st["fri_final_constant"] = all(v == f[0][0] for v in f[0]) and all(v == f[1][0] for v in f[1])
    tr.absorb(u64(final))
    qs = tr.indices(QUERIES, M)
    st["fri_s"] = time.perf_counter() - t2

    # openings
    t3 = time.perf_counter()
    qn = [(q + BLOWUP) % M for q in qs]
    pts = [xs_all[i] for i in qs + qn]
    VA_open = horner(cA, pts)
    VB_open = horner(cB, pts[:QUERIES])
    out = {
        "roots": tA.root + tB.root + tR.root + b"".join(t.root for t in trees),
        "final": list(final),
        "rowA": [[col[k] for col in VA_open] for k in range(QUERIES)],
        "rowAn": [[col[QUERIES + k] for col in VA_open] for k in range(QUERIES)],
        "rowB": [[col[k] for col in VB_open] for k in range(QUERIES)],
        "R": [[Rv[0][q], Rv[1][q]] for q in qs],
        "pA": _paths(tA, qs), "pAn": _paths(tA, qn), "pB": _paths(tB, qs), "pR": _paths(tR, qs),
        "fri_vals": [[list(layers[e][q % len(layers[e])]) for e in range(nl)] for q in qs],
        "fri_paths": b"".join(trees[e].path(q % len(layers[e])) for q in qs for e in range(nl)),
    }
    proof = pack_proof(out)
    st["open_s"] = time.perf_counter() - t3
    st["prove_total_s"] = time.perf_counter() - t0
    return proof


def _paths(tree, qs):
    return b"".join(tree.path(q) for q in qs)


# --------------------------------------------------------------------------- verifier
def verify(air, proof):
    """Returns (ok, reason)."""
    try:
        d = unpack_proof(proof)
    except Exception as e:                                       # noqa: BLE001
        return False, f"malformed proof ({type(e).__name__})"
    try:
        return _verify(air, d)
    except Exception as e:                                       # noqa: BLE001
        return False, f"malformed proof ({type(e).__name__}: {e})"[:120]


def _verify(air, d):
    N, D, M = air.N, air.D, air.N * BLOWUP
    nl = D.bit_length() - 1
    Q = QUERIES
    roots = d["roots"]
    if len(roots) != 32 * (3 + nl):
        return False, "malformed proof (roots)"
    rA, rB, rR = roots[:32], roots[32:64], roots[64:96]
    fri_roots = [roots[96 + 32 * e: 128 + 32 * e] for e in range(nl)]
    tr = Transcript(air.label)
    tr.absorb(air.public_digest(), rA, rB, rR)
    alpha = tr.ext(air.n_constraints)
    ncol = air.layout.ncols()
    beta, beta2 = tr.ext(ncol), tr.ext(ncol)
    gammas = []
    for e in range(nl):
        tr.absorb(fri_roots[e])
        g = tr.ext(1)
        gammas.append((g[0][0], g[1][0]))
    fshape, final = d["final"]
    if fshape != [2]:
        return False, "malformed proof (final)"
    tr.absorb(u64(final))
    qs = tr.indices(Q, M)
    qn = [(q + BLOWUP) % M for q in qs]

    cA, cB = air.layout.ncols("A"), air.layout.ncols("B")
    (sA, rowA), (sAn, rowAn), (sB, rowB), (sR, Rq) = d["rowA"], d["rowAn"], d["rowB"], d["R"]
    if sA != [Q, cA] or sAn != [Q, cA] or sB != [Q, cB] or sR != [Q, 2]:
        return False, "malformed proof (openings)"
    for m in (rowA, rowAn, rowB, Rq, [final]):
        if any(v >= P for r in m for v in r):
            return False, "non-canonical field element"
    depth = M.bit_length() - 1
    pA, pAn, pB, pR = (d[k] for k in ("pA", "pAn", "pB", "pR"))
    plen = 32 * depth
    for k in range(Q):
        sl = slice(k * plen, (k + 1) * plen)
        if not (check_path(G_leaf(u64(rowA[k])), qs[k], pA[sl], rA)
                and check_path(G_leaf(u64(rowAn[k])), qn[k], pAn[sl], rA)
                and check_path(G_leaf(u64(rowB[k])), qs[k], pB[sl], rB)
                and check_path(G_leaf(u64(Rq[k])), qs[k], pR[sl], rR)):
            return False, "trace commitment (Merkle path)"

    # F at the query points from the openings
    wM = gl.root_of_unity(M)
    xs = [gl.GEN * pow(wM, q, P) % P for q in qs]
    pub = air.public_poly_coeffs()
    pv = {k: horner([v], xs)[0] for k, v in pub.items()}
    VA = [list(c) for c in zip(*rowA)]
    VB = [list(c) for c in zip(*rowB)]
    VAn = [list(c) for c in zip(*rowAn)]
    E = Emitter()
    air.constraints(E, View(air.layout, VA, VB, VAn), pv, xs)
    if len(E.items) != air.n_constraints:
        return False, "constraint count"
    zinv = {dm: gl.inv(zpoly(rows, N, xs)) for dm, rows in air.domains.items()}
    f0, f1 = _combine(air, E, alpha, zinv, VA, VB, beta, beta2, xs,
                      ([r[0] for r in Rq], [r[1] for r in Rq]))

    # FRI consistency
    vshape, vals = d["fri_vals"]
    fp_ = d["fri_paths"]
    if vshape != [Q, nl, 4]:
        return False, "malformed proof (FRI)"
    if any(v >= P for q in vals for lay in q for v in lay):
        return False, "non-canonical field element"
    inv2 = gl.inv_int(2)
    pos = 0
    for k, q in enumerate(qs):
        cur = (f0[k], f1[k])
        n_e, shift = M, gl.GEN
        for e in range(nl):
            h = n_e // 2
            j = q % h
            v = vals[k][e]
            plen = 32 * ((h).bit_length() - 1)
            if not check_path(G_leaf(u64(v)), j, fp_[pos:pos + plen], fri_roots[e]):
                return False, "FRI commitment (Merkle path)"
            pos += plen
            slot = 0 if (q % n_e) < h else 1
            if (v[2 * slot], v[2 * slot + 1]) != cur:
                return False, "FRI layer 0 / folding consistency" if e else "composition at query point"
            x = shift * pow(gl.root_of_unity(n_e), j, P) % P
            s = ((v[0] + v[2]) * inv2 % P, (v[1] + v[3]) * inv2 % P)
            ix = gl.inv_int(2 * x % P)
            dd = ((v[0] - v[2]) * ix % P, (v[1] - v[3]) * ix % P)
            cur = gl.e_add(s, gl.e_mul(gammas[e], dd))
            n_e, shift = h, shift * shift % P
        if cur != (final[0], final[1]):
            return False, "FRI final layer"
    return True, "ok"


# --------------------------------------------------------------------------- debugging aid
def check_trace(air, trace):
    """Evaluate every constraint on the trace domain; return the violated (index, domain, row)."""
    N = air.N
    VA, VB = trace["A"], trace["B"]
    xs = gl.powers(gl.root_of_unity(N), N)
    pv = {k: gl.ntt(v) for k, v in air.public_poly_coeffs().items()}
    E = Emitter()
    air.constraints(E, View(air.layout, VA, VB, [c[1:] + c[:1] for c in VA]), pv, xs)
    bad = []
    for i, (dom, val) in enumerate(E.items):
        val = val if isinstance(val, list) else [val] * N
        for r in air.domains[dom]:
            if val[r] != 0:
                bad.append((i, dom, r))
                break
    return bad, len(E.items)
