"""SVA AIR: the server proves that w(t+1) is the FedAvg of the accepted updates it committed to.

v2 (security parameters): standard Plonky2 Poseidon with 4-element (256-bit) digests; the leaf
holds H(pi) as 4 elements (256 bits) and R_A is 4 elements.

v3 (the updates stay with the server): the identity list and the size list of the accepted set A
are public inputs, and the AIR itself proves the weight bound |w_k| < W_MAX of every leaf. CVG can
therefore run the registry check from the statement of pi_a alone, and the server no longer
broadcasts the accepted updates.

v4 (committed updates): a leaf holds the commitment c_i = Poseidon(w_i, rho_i) of the client statement
instead of the update, and the AIR recomputes c_i from the update it aggregates. A leaf, its client
proof and its path therefore reveal no update, and CVG can check the proof of every leaf.

Rows nu = 0 .. |A|-1 are the accepted clients in client order; the rest are random (zero
knowledge for the updates). Columns: n, w_k, PSum_k, Nsum (group A) and the commitment / leaf / path
witness, the remainders rho_k and the limbs of the range checks (group B).

  rows   : id = ID_pub(row), n = N_pub(row) (public lists interpolated over the rows)
           c = Poseidon(w_1..w_K, rho_1, rho_2), leaf = Poseidon(id, c, n, H(pi)) and its path to R_A;
           the path bits recompose the row number nu, the root equals the public R_A
           W_MAX - 1 + w_k and W_MAX - 1 - w_k in [0, 2^33) (|w_k| < W_MAX = 2^32)
  first  : PSum_k = n w_k,  Nsum = n                                   (SVA step 15)
  trans  : PSum_k(next) = PSum_k + n(next) w_k(next), Nsum(next) = Nsum + n(next)   (step 14)
  last   : w_k(t+1) N + rho_k - PSum_k = 0 with 0 <= rho_k < N (steps 16, 17), Nsum = N
"""
import gl
import poseidon as ps
import stark
from air_client import SALT, UPDATE_LEN, RangeChecks, commit_update, path_constraints, path_witness, sponge_constraints

P = gl.P
AGG_DEPTH = 6                               # up to 64 clients
DG = ps.DIGEST
W_MAX = 1 << 32      # |w| < W_MAX for every leaf (proven here) and for w(t+1) (checked in CVG): keeps
#                      sum n_j w_j and d*W*X below 2^62, so no value wraps around p
W_BITS = 33          # W_MAX - 1 +- w lies in [0, 2^33)
N_I_MAX = ((1 << 15) - 1) >> AGG_DEPTH      # 511 rows per client: with at most 64 clients N < 2^15


def leaf_elems(cid, c, n_i, hpi):
    """Leaf of R_A: (id_i, c_i, n_i, H(pi_i)), c_i the commitment to the update (no update in it)."""
    return [int(cid)] + [int(v) % P for v in c] + [int(n_i)] + [int(v) for v in hpi]


def proof_hash(proof):
    """H(pi): BLAKE2b-256 (personalization DOMAIN_PROOF) of the proof as 4 field elements."""
    d = stark.G(stark.DOMAIN_PROOF, proof)
    return [int.from_bytes(d[8 * k:8 * k + 8], "little") % P for k in range(DG)]


class AggAIR:
    label = b"SVA"

    def __init__(self, d=24, n_bits=15):
        self.d, self.n_bits = d, n_bits
        self.N = stark.trace_len(1 << AGG_DEPTH)          # 256 rows at 55 FRI queries, 512 at 148
        self.D = 8 * self.N
        assert d + SALT == UPDATE_LEN
        self.n_leaf = 2 + 2 * DG
        self.leaf_perms = -(-self.n_leaf // ps.RATE)
        self.cm_perms = -(-UPDATE_LEN // ps.RATE)
        L = stark.Layout()
        L.add("psum", d, "A")
        L.add("w", d, "A")
        L.add("n", 1, "A")
        L.add("nsum", 1, "A")
        L.add("id")
        L.add("hpi", DG)
        L.add("us", SALT)                                    # rho_i of the update commitment
        L.add("cm", self.cm_perms * ps.N_SBOX)               # commitment sponge S-box outputs
        L.add("lf", self.leaf_perms * ps.N_SBOX)
        L.add("nd", AGG_DEPTH * ps.N_SBOX)
        L.add("sig", AGG_DEPTH)
        for q in ("sib", "left", "right"):
            L.add(q, AGG_DEPTH * DG)
        L.add("rho", d)
        R = RangeChecks(L)
        R.add("rho_lo", n_bits, d)
        R.add("rho_hi", n_bits, d)
        R.add("w_lo", W_BITS, d)
        R.add("w_hi", W_BITS, d)
        self.layout, self.R = L, R
        self.pub = None
        self.set_rows(50)
        self.n_constraints = self._count()

    def set_rows(self, nA):
        assert 1 <= nA <= 1 << AGG_DEPTH and nA + 2 * stark.QUERIES <= self.N
        self.nA = nA
        self.domains = {"rows": list(range(nA)), "first": [0], "trans": list(range(nA - 1)), "last": [nA - 1]}

    def set_public(self, w_new, root, ids, sizes, t):
        """Statement x_a = (w(t+1), R_A, ids, sizes, t); N = sum(sizes) and |A| = len(ids) follow from it."""
        ids, sizes = [int(v) for v in ids], [int(v) for v in sizes]
        assert len(ids) == len(sizes)
        self.set_rows(len(ids))
        n_total = sum(sizes)
        assert n_total < 1 << self.n_bits
        self.pub = {"w": [int(v) for v in w_new], "root": [int(v) for v in root], "ids": ids, "sizes": sizes,
                    "N": n_total, "nA": len(ids), "t": int(t)}
        self._pcoef = None

    def public_digest(self):
        """Digest of the statement x_a, absorbed before the first challenge."""
        return stark.G(stark.DOMAIN_STATEMENT, *(k.encode() + repr(self.pub[k]).encode() for k in sorted(self.pub)))

    def public_poly_coeffs(self):
        if self._pcoef is None:
            cols = {"row": list(range(self.nA)), "id": self.pub["ids"], "n": self.pub["sizes"]}
            self._pcoef = {}
            for k, vals in cols.items():
                v = [0] * self.N
                v[:self.nA] = [x % P for x in vals]
                self._pcoef[k] = gl.ntt(v, inverse=True)
        return self._pcoef

    def _count(self):
        save, self.pub = self.pub, {"w": [0] * self.d, "root": [0] * DG, "N": 1}
        z = [0]
        cA, cB = self.layout.ncols("A"), self.layout.ncols("B")
        V = stark.View(self.layout, [[0] for _ in range(cA)], [[0] for _ in range(cB)], [[0] for _ in range(cA)])
        E = stark.Emitter()
        self.constraints(E, V, {"row": z, "id": z, "n": z}, z)
        self.pub = save
        return len(E.items)

    def constraints(self, E, V, pv, xs):
        d, R, pub = self.d, self.R, self.pub
        one = gl.arr(1)
        u = [V("w", k) for k in range(d)] + [V("us", k) for k in range(SALT)]
        c = sponge_constraints(E, "rows", u, lambda p, i: V("cm", p * ps.N_SBOX + i))    # c_i of the update
        e = [V("id")] + c + [V("n")] + [V("hpi", k) for k in range(DG)]
        h = sponge_constraints(E, "rows", e, lambda p, i: V("lf", p * ps.N_SBOX + i))
        idx = path_constraints(E, "rows", V, h, AGG_DEPTH, pub["root"])     # leaves under R_A
        E.emit("rows", gl.sub(idx, pv["row"]))                               # leaf position = row
        n, nsum = V("n"), V("nsum")
        E.emit("rows", gl.sub(V("id"), pv["id"]))                            # id = public list
        E.emit("rows", gl.sub(n, pv["n"]))                                   # n  = public list
        E.emit("first", gl.sub(nsum, n))
        E.emit("trans", gl.sub(gl.sub(V.nxt("nsum"), nsum), V.nxt("n")))
        E.emit("last", gl.sub(nsum, gl.arr(pub["N"])))
        Nf = gl.arr(pub["N"])
        wm = gl.arr(W_MAX - 1)
        for k in range(d):
            ps_, w = V("psum", k), V("w", k)
            R.emit(E, "rows", V, "w_lo", gl.add(wm, w), k)                     # w_k > -W_MAX
            R.emit(E, "rows", V, "w_hi", gl.sub(wm, w), k)                     # w_k <  W_MAX
            E.emit("first", gl.sub(ps_, gl.mul(n, w)))
            E.emit("trans", gl.sub(gl.sub(V.nxt("psum", k), ps_), gl.mul(V.nxt("n"), V.nxt("w", k))))
            rho = V("rho", k)
            E.emit("last", gl.sub(gl.add(gl.mul(gl.arr(pub["w"][k] % P), Nf), rho), ps_))
            R.emit(E, "last", V, "rho_lo", rho, k)                               # rho >= 0
            R.emit(E, "last", V, "rho_hi", gl.sub(gl.sub(Nf, one), rho), k)      # rho <= N - 1

    def build(self, clients, rng, t):
        """clients: sorted list of (id, w_i ints, n_i, hpi, rho_i), every |w_ik| < W_MAX.
        Returns (trace, w_new, tree, leaves) with leaves the public leaf contents (id, c_i, n_i, hpi)."""
        d, R = self.d, self.R
        nA = len(clients)
        leaves = [(cid, commit_update(w, rho), n_i, hpi) for cid, w, n_i, hpi, rho in clients]
        tree = ps.Tree([ps.hash_elems(leaf_elems(*lf)) for lf in leaves], AGG_DEPTH)
        n_total = sum(c[2] for c in clients)
        psum = [sum(c[2] * int(c[1][k]) for c in clients) for k in range(d)]
        w_new = [v // n_total for v in psum]                                   # floor (signed)
        self.set_public(w_new, tree.root, [c[0] for c in clients], [c[2] for c in clients], t)
        tr = stark.Trace(self.layout, self.N)
        acc, ns = [0] * d, 0
        for r, (cid, w, n_i, hpi, rho) in enumerate(clients):
            acc = [acc[k] + n_i * int(w[k]) for k in range(d)]
            ns += n_i
            tr.setv("psum", r, acc)
            tr.setv("w", r, [int(v) for v in w])
            tr.set("n", r, n_i)
            tr.set("nsum", r, ns)
            tr.set("id", r, cid)
            tr.setv("hpi", r, hpi)
            for k in range(d):
                R.set(tr, "w_lo", r, W_MAX - 1 + int(w[k]), k)
                R.set(tr, "w_hi", r, W_MAX - 1 - int(w[k]), k)
            tr.setv("us", r, [int(v) for v in rho])
            rec = []
            c = commit_update(w, rho, rec)
            tr.setv("cm", r, rec)
            rec = []
            h = ps.hash_elems(leaf_elems(cid, c, n_i, hpi), rec)
            tr.setv("lf", r, rec)
            h = path_witness(tr, r, h, r, tree.path(r), AGG_DEPTH)
            assert h == tree.root
        last = nA - 1
        for k in range(d):
            rho = psum[k] - w_new[k] * n_total
            tr.set("rho", last, rho, k)
            R.set(tr, "rho_lo", last, rho, k)
            R.set(tr, "rho_hi", last, n_total - 1 - rho, k)
        return tr.field(rng, range(nA, self.N)), w_new, tree, leaves


def registry_check(ids, sizes, registry):
    """CVG step 1b: the identity and size lists of the statement of pi_a against the public registration
    list registry = {id: n_j}. Without it a malicious server could add a leaf of its own choice (a new
    id, a duplicated id or a wrong n_j) and still produce a valid pi_a. The weight bound of every leaf
    is proven inside pi_a."""
    if len(set(ids)) != len(ids):
        return False, "duplicate id in A"
    for cid, n_j in zip(ids, sizes):
        if int(cid) not in registry:
            return False, f"id {cid} not registered"
        if int(n_j) != int(registry[int(cid)]):
            return False, f"n of id {cid} differs from registration"
        if not 1 <= int(n_j) <= N_I_MAX:
            return False, f"n of id {cid} outside [1, {N_I_MAX}]"
    return True, "ok"


def cvg_check(w_new, root, ids, sizes, t, proof_a, own_leaf, pos, path, registry, own_id=None):
    """CVG for one client: verify pi_a against x_a = (w(t+1), R_A, ids, sizes, t), the bound on w(t+1),
    the registry check of the id and size lists, then the own inclusion. A client the server excluded
    (its id is not in the statement) finds inclusion False and accepts; a client whose id is in the
    statement rejects unless its own leaf (id_i, c_i, n_i, H(pi_i)) is the one at that position, so no
    other leaf can stand in for it. Returns dict."""
    air = AggAIR()
    air.set_public(w_new, root, ids, sizes, t)
    ok, why = stark.verify(air, proof_a)
    in_range = all(abs(int(v)) < W_MAX for v in w_new)
    reg_ok, reg_why = registry_check(ids, sizes, registry)
    # inclusion: the own leaf opens a position of A (pos < |A|) that the statement assigns to this client,
    # so pi_a binds that very leaf into the aggregate (a leaf outside the first |A| positions is not)
    incl = (own_leaf is not None and pos is not None and 0 <= pos < len(ids) and int(ids[pos]) == int(own_leaf[0])
            and int(sizes[pos]) == int(own_leaf[-DG - 1])
            and ps.verify_path(ps.hash_elems(own_leaf), pos, path, root))
    own_ok = own_id is None or int(own_id) not in [int(v) for v in ids] or incl
    reason = (why if not ok else "w(t+1) out of range" if not in_range else
              reg_why if not reg_ok else "own id in A without the own leaf" if not own_ok else "ok")
    return {"accept": bool(ok and in_range and reg_ok and own_ok), "pi_a_ok": bool(ok), "reason": reason,
            "inclusion": bool(incl), "own_leaf_ok": bool(own_ok), "w_in_range": bool(in_range), "registry": reg_why}
