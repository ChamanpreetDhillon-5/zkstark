"""zk-SNARK of Petkus §4.13 (Pinocchio-style QAP SNARK with zero knowledge) on BN254.

KeyGen  (Algorithm 1, lines 2-9): QAP of C_train, secrets s, rho_l, rho_r, alpha_l/r/o, beta,
         gamma, rho_o = rho_l rho_r; proving key pk and verification key vk; toxic waste deleted.
Prove   (Algorithm 2, lines 9-19): L, R, O from the witness, h(x) with the delta shifts,
         proof = (g_l^Lp, g_r^Rp, g_o^Op, g^h, g_l^L'p, g_r^R'p, g_o^O'p, g^Z).
Verify  (Algorithm 3, lines 3-5): verifier polynomials from the public values, restriction,
         consistency and valid-operation pairing checks.

Implementation choices forced by an asymmetric (type-3) pairing e: G1 x G2 -> GT and by speed:
  * the QAP domain is the n-th roots of unity, t(x) = x^n - 1, so L, R, O and h are computed
    with NTTs (Petkus writes t(x) = (x-1)...(x-d); any set of distinct points is valid);
  * the right-operand values g_r^R live in G2, everything else in G1, so
    check 1 for R reads e(g^alpha_r, g_r^Rp) = e(g, g_r^R'p) with g^alpha_r in G1, and
    check 2 is split as e(g_l^Lp g_o^Op, g^(beta gamma)) e(g^(beta gamma), g_r^Rp) = e(g^Z, g^gamma),
    which needs g^(beta gamma) in both groups;
  * in check 3, g_o^t(s) is in G2 and g^h in G1.
"""
import pickle
import secrets
import time

import field
from curve import G1, G1_GEN, G2, G2_GEN, FixedBase, add_affine, msm, pairing_product_is_one, to_affine
from field import R

PROOF_LAYOUT = [("Lp", G1), ("Rp", G2), ("Op", G1), ("h", G1),
                ("Lpp", G1), ("Rpp", G2), ("Opp", G1), ("Z", G1)]
PROOF_SIZE = sum(g.SIZE for _, g in PROOF_LAYOUT)


def _rand():
    return 1 + secrets.randbelow(R - 1)


def _blob(grp, pts):
    return b"".join(grp.to_bytes(p) for p in pts)


def _points(grp, blob):
    return [grp.from_bytes(blob, i * grp.SIZE) for i in range(len(blob) // grp.SIZE)]


# =========================================================================== Algorithm 1: KeyGen
def keygen(cs, log=print):
    """cs: Builder in 'setup' mode holding C_train. Returns (pk, vk, stats)."""
    t0 = time.perf_counter()
    nc, nv, m = cs.n_constraints, len(cs.vals), cs.n_public
    n = 1 << (nc - 1).bit_length()
    omega = field.root_of_unity(n)

    # line 6: secrets (toxic waste)
    s, rho_l, rho_r = _rand(), _rand(), _rand()
    a_l, a_r, a_o, beta, gamma = _rand(), _rand(), _rand(), _rand(), _rand()
    rho_o = rho_l * rho_r % R

    # line 5: QAP polynomials evaluated at s:  l_i(s) = sum_j A_ji L_j(s)
    lag = field.lagrange_at(s, n, omega)
    l, r, o = [0] * nv, [0] * nv, [0] * nv
    for j, (A, B, C) in enumerate(cs.rows):
        Lj = lag[j]
        for i, c in A:
            l[i] += c * Lj
        for i, c in B:
            r[i] += c * Lj
        for i, c in C:
            o[i] += c * Lj
    l = [x % R for x in l]
    r = [x % R for x in r]
    o = [x % R for x in o]
    ts = (pow(s, n, R) - 1) % R
    log(f"  QAP: {nc} constraints, domain n = {n}, {nv} variables, {m} public")

    fb1, fb2 = FixedBase(G1, G1_GEN), FixedBase(G2, G2_GEN)
    priv = range(m + 1, nv)
    pub = range(0, m + 1)

    def g1(scalars):
        return _blob(G1, fb1.mul_many(scalars))

    def g2(scalars):
        return _blob(G2, fb2.mul_many(scalars))

    # line 8: proving key
    pk = {"n": n, "m": m, "nv": nv, "nc": nc, "omega": omega}
    pk["L"] = g1([rho_l * l[k] for k in priv])
    pk["O"] = g1([rho_o * o[k] for k in priv])
    pk["Lp"] = g1([a_l * rho_l * l[k] for k in priv])
    pk["Op"] = g1([a_o * rho_o * o[k] for k in priv])
    pk["Z"] = g1([beta * (rho_l * l[k] + rho_r * r[k] + rho_o * o[k]) for k in priv])
    log(f"  pk G1 done ({time.perf_counter() - t0:.0f} s)")
    pk["R"] = g2([rho_r * r[k] for k in priv])
    pk["Rp"] = g2([a_r * rho_r * r[k] for k in priv])
    log(f"  pk G2 done ({time.perf_counter() - t0:.0f} s)")
    pows, acc = [], 1
    for _ in range(n + 1):
        pows.append(acc)
        acc = acc * s % R
    pk["S"] = g1(pows)                                       # g^(s^k), k = 0..n
    pk["t1"] = g1([rho_l * ts, rho_o * ts, a_l * rho_l * ts, a_o * rho_o * ts,
                   beta * rho_l * ts, beta * rho_r * ts, beta * rho_o * ts])
    pk["t2"] = g2([rho_r * ts, a_r * rho_r * ts])

    vk = {"m": m,
          "L": g1([rho_l * l[i] for i in pub]),
          "O": g1([rho_o * o[i] for i in pub]),
          "R": g2([rho_r * r[i] for i in pub]),
          "g2": g2([rho_o * ts, a_l, a_o, gamma, beta * gamma, 1]),      # g_o^t(s), g^a_l, g^a_o, g^gamma, g^bg, g
          "g1": g1([a_r, beta * gamma, 1])}                             # g^a_r, g^bg, g
    # line 9: delete toxic waste
    del s, rho_l, rho_r, rho_o, a_l, a_r, a_o, beta, gamma, lag, pows
    stats = {"setup_s": time.perf_counter() - t0,
             "pk_mb": sum(len(v) for v in pk.values() if isinstance(v, bytes)) / 2 ** 20,
             "vk_kb": sum(len(v) for v in vk.values() if isinstance(v, bytes)) / 2 ** 10,
             "constraints": nc, "domain": n, "variables": nv, "public": m}
    return pk, vk, stats


def save_key(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_key(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save_key_mmap(key, path):
    """Key as one flat binary file + a small index, so processes can map it read-only and share it."""
    meta, off = {}, 0
    with open(path + ".bin", "wb") as fh:
        for k, v in key.items():
            if isinstance(v, bytes):
                fh.write(v)
                meta[k] = ["blob", off, len(v)]
                off += len(v)
            else:
                meta[k] = ["value", v]
    with open(path + ".idx", "wb") as fh:
        pickle.dump(meta, fh)


def load_key_mmap(path):
    import mmap
    with open(path + ".idx", "rb") as fh:
        meta = pickle.load(fh)
    with open(path + ".bin", "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    view = memoryview(mm)
    return {k: (view[m[1]:m[1] + m[2]] if m[0] == "blob" else m[1]) for k, m in meta.items()}


# =========================================================================== Algorithm 2: Prove
def _msm_key(grp, blob, scalars, extra=()):
    """sum_k scalars[k] * key_point[k]  +  sum (point, scalar) in extra."""
    size = grp.SIZE
    pts, sc = [], []
    for k, v in enumerate(scalars):
        if v:
            pt = grp.from_bytes(blob, k * size)
            if pt is not None:
                pts.append(pt)
                sc.append(v)
    for pt, v in extra:
        pts.append(pt)
        sc.append(v)
    return to_affine(grp, msm(grp, pts, sc))


def prove(pk, cs):
    """cs: Builder in 'prove' mode (witness + evaluated rows). Returns proof bytes."""
    n, m, omega = pk["n"], pk["m"], pk["omega"]
    assert len(cs.vals) == pk["nv"] and cs.n_constraints == pk["nc"], "witness does not fit C_train"
    pad = [0] * (n - cs.n_constraints)
    # line 12: L, R, O (all variables, public included) in coefficient form
    Lc = field.intt([v % R for v in cs.ev[0]] + pad, omega)
    Rc = field.intt([v % R for v in cs.ev[1]] + pad, omega)
    Oc = field.intt([v % R for v in cs.ev[2]] + pad, omega)
    # (L R - O) / t on the coset g*H, where t(g w^j) = g^n - 1
    g = field.COSET
    gp = [1] * n
    for k in range(1, n):
        gp[k] = gp[k - 1] * g % R
    Le = field.ntt([a * b % R for a, b in zip(Lc, gp)], omega)
    Re = field.ntt([a * b % R for a, b in zip(Rc, gp)], omega)
    Oe = field.ntt([a * b % R for a, b in zip(Oc, gp)], omega)
    tinv = field.inv((pow(g, n, R) - 1) % R)
    He = [(a * b - c) * tinv % R for a, b, c in zip(Le, Re, Oe)]
    del Le, Re, Oe
    Hc = field.intt(He, omega)
    ginv = field.inv(g)
    gi = 1
    for k in range(n):
        Hc[k] = Hc[k] * gi % R
        gi = gi * ginv % R
    assert Hc[n - 1] == 0, "L*R - O is not divisible by t(x)"
    # line 13-14: zero-knowledge shifts
    dl, dr, do = _rand(), _rand(), _rand()
    h = [(Hc[k] + dr * Lc[k] + dl * Rc[k]) % R for k in range(n)] + [dl * dr % R]
    h[0] = (h[0] - dl * dr - do) % R                         # + dl dr t(x) - do,  t = x^n - 1
    del Lc, Rc, Oc, Hc
    # lines 15-19
    v = [x % R for x in cs.vals[m + 1:]]
    t1 = _points(G1, pk["t1"])           # g_l^t, g_o^t, g_l^(a_l t), g_o^(a_o t), g_l^(b t), g_r^(b t), g_o^(b t)
    t2 = _points(G2, pk["t2"])           # g_r^t, g_r^(a_r t)
    proof = {
        "Lp": _msm_key(G1, pk["L"], v, [(t1[0], dl)]),
        "Rp": _msm_key(G2, pk["R"], v, [(t2[0], dr)]),
        "Op": _msm_key(G1, pk["O"], v, [(t1[1], do)]),
        "Lpp": _msm_key(G1, pk["Lp"], v, [(t1[2], dl)]),
        "Rpp": _msm_key(G2, pk["Rp"], v, [(t2[1], dr)]),
        "Opp": _msm_key(G1, pk["Op"], v, [(t1[3], do)]),
        "Z": _msm_key(G1, pk["Z"], v, [(t1[4], dl), (t1[5], dr), (t1[6], do)]),
        "h": _msm_key(G1, pk["S"], h),
    }
    return b"".join(grp.to_bytes(proof[name]) for name, grp in PROOF_LAYOUT)


# =========================================================================== Algorithm 3: Verify
def parse_proof(b):
    assert len(b) == PROOF_SIZE
    out, off = {}, 0
    for name, grp in PROOF_LAYOUT:
        pt = grp.from_bytes(b, off)
        if not grp.on_curve(pt):
            raise ValueError(f"proof element {name} not on the curve")
        out[name] = pt
        off += grp.SIZE
    return out


def verify(vk, public, proof_bytes):
    """public: the m public values (w(t), w_i(t+1), n_i, eta_t f). Returns (ok, failed_check)."""
    try:
        pr = parse_proof(proof_bytes)
    except (ValueError, AssertionError):
        return False, "format"
    assert len(public) == vk["m"]
    pubv = [1] + [x % R for x in public]
    # line 4: verifier polynomials from the public values
    Lv = to_affine(G1, msm(G1, _points(G1, vk["L"]), pubv))
    Rv = to_affine(G2, msm(G2, _points(G2, vk["R"]), pubv))
    Ov = to_affine(G1, msm(G1, _points(G1, vk["O"]), pubv))
    to2, al2, ao2, gm2, bg2, g2 = _points(G2, vk["g2"])
    ar1, bg1, g1 = _points(G1, vk["g1"])
    Lp, Rp, Op, h = pr["Lp"], pr["Rp"], pr["Op"], pr["h"]
    neg = G1.neg
    # check 1: restriction (alpha shifts)
    if not pairing_product_is_one([(Lp, al2), (neg(pr["Lpp"]), g2)]):
        return False, "restriction L"
    if not pairing_product_is_one([(ar1, Rp), (neg(g1), pr["Rpp"])]):
        return False, "restriction R"
    if not pairing_product_is_one([(Op, ao2), (neg(pr["Opp"]), g2)]):
        return False, "restriction O"
    # check 2: variable consistency (beta, gamma)
    if not pairing_product_is_one([(add_affine(G1, Lp, Op), bg2), (bg1, Rp), (neg(pr["Z"]), gm2)]):
        return False, "consistency"
    # check 3: valid operations  L*R = t*h + O
    lhs_l = add_affine(G1, Lp, Lv)
    lhs_r = add_affine(G2, Rp, Rv)
    if not pairing_product_is_one([(lhs_l, lhs_r), (neg(h), to2), (neg(add_affine(G1, Op, Ov)), g2)]):
        return False, "valid operations"
    return True, ""
