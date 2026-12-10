"""Poseidon over Goldilocks -- the standard Plonky2 instance, pure Python.

Permutation (plonky2/src/hash/poseidon.rs, poseidon_goldilocks.rs): width t = 12, S-box x^7,
R_F = 8 full rounds (4 + 4) and R_P = 22 partial rounds; every round adds the round constants
ALL_ROUND_CONSTANTS[i + 12 r] to all 12 elements, applies the S-box (all elements in a full
round, element 0 in a partial round) and the MDS matrix circ(17, 15, 41, 16, 2, 28, 13, 13, 39,
18, 34, 20) + diag(8, 0, ..., 0). Checked against the Plonky2 test vectors (test_vectors()).

Sponge: rate 8, capacity 4, digest = 4 field elements (256 bits, collision resistance about
128 bits). hash_elems overwrites the rate part with each 8-element chunk (Plonky2's
hash_no_pad) and starts with the input length in the first capacity element (domain
separation between input lengths). compress(l, r) = permutation(l || r || 0^4)[0:4]
(Plonky2's two-to-one hash) for Merkle nodes.

`permute(..., record)` appends the 118 S-box outputs in order; they are the trace columns of
the in-AIR hash. `TEMPLATE` gives every S-box input and every output element as an affine form
in the 12 permutation inputs and the S-box outputs, which is how the AIR evaluates it.
"""
import gl
from poseidon_constants import ALL_ROUND_CONSTANTS as RC

P = gl.P
T, RATE, CAP, DIGEST = 12, 8, 4, 4
RF, RP = 8, 22
N_ROUNDS = RF + RP
N_SBOX = RF * T + RP                       # 118
MDS_CIRC = [17, 15, 41, 16, 2, 28, 13, 13, 39, 18, 34, 20]
MDS_DIAG = [8] + [0] * 11
MDS = [[MDS_CIRC[(j - r) % T] + (MDS_DIAG[r] if j == r else 0) for j in range(T)] for r in range(T)]
assert len(RC) == T * N_ROUNDS


def _mds(s):
    return [sum(m * v for m, v in zip(row, s)) % P for row in MDS]


def _x7(v):
    v2 = v * v % P
    return v2 * v2 % P * v2 % P * v % P


def permute(state, record=None):
    s = [int(v) % P for v in state]
    rnd = 0
    for _ in range(RF // 2):
        s = [_x7((v + RC[i + T * rnd]) % P) for i, v in enumerate(s)]
        if record is not None:
            record.extend(s)
        s = _mds(s)
        rnd += 1
    for _ in range(RP):
        s = [(v + RC[i + T * rnd]) % P for i, v in enumerate(s)]
        s[0] = _x7(s[0])
        if record is not None:
            record.append(s[0])
        s = _mds(s)
        rnd += 1
    for _ in range(RF // 2):
        s = [_x7((v + RC[i + T * rnd]) % P) for i, v in enumerate(s)]
        if record is not None:
            record.extend(s)
        s = _mds(s)
        rnd += 1
    return s


def sponge_chunks(elems):
    """The 8-element chunks absorbed by hash_elems (zero padded)."""
    e = [int(v) % P for v in elems]
    e += [0] * (-len(e) % RATE)
    return [e[i:i + RATE] for i in range(0, max(len(e), RATE), RATE)]


def hash_elems(elems, record=None):
    """Digest (4 field elements) of a list of field elements."""
    s = [0] * T
    s[RATE] = len(elems) % P
    for ch in sponge_chunks(elems):
        s = permute(ch + s[RATE:], record)
    return s[:DIGEST]


def compress(left, right, record=None):
    """Merkle node of two digests."""
    return permute(list(left) + list(right) + [0] * CAP, record)[:DIGEST]


def hash_rows(rows):
    return [hash_elems(r) for r in rows]


def to_bytes(dig):
    return b"".join(int(v).to_bytes(8, "little") for v in dig)


def from_bytes(b):
    return [int.from_bytes(b[8 * k:8 * k + 8], "little") for k in range(len(b) // 8)]


# --------------------------------------------------------------------------- symbolic form (AIR)
def _template():
    """Affine forms {var: coeff}, const for every S-box input and the 12 outputs.
    var ('I', j) = permutation input j, ('O', k) = S-box output k."""
    s = [({("I", j): 1}, 0) for j in range(T)]

    def add_c(f, c):
        return f[0], (f[1] + c) % P

    def mds(s):
        out = []
        for row in MDS:
            d, c = {}, 0
            for m, (fd, fc) in zip(row, s):
                if m == 0:
                    continue
                for k, v in fd.items():
                    d[k] = (d.get(k, 0) + m * v) % P
                c = (c + m * fc) % P
            out.append(({k: v for k, v in d.items() if v}, c))
        return out

    inputs, k, rnd = [], 0, 0
    for half in (0, 1, 2):
        nr = RP if half == 1 else RF // 2
        for _ in range(nr):
            s = [add_c(f, RC[i + T * rnd]) for i, f in enumerate(s)]
            for i in (range(T) if half != 1 else [0]):
                inputs.append(s[i])
                s[i] = ({("O", k): 1}, 0)
                k += 1
            s = mds(s)
            rnd += 1
    assert k == N_SBOX
    return inputs, s


def _compile(form):
    d, c = form
    keys = sorted(d)
    return keys, [d[q] for q in keys], c


_TIN, _TOUT = _template()
TEMPLATE_IN = [_compile(f) for f in _TIN]
TEMPLATE_OUT = [_compile(f) for f in _TOUT]


# --------------------------------------------------------------------------- Merkle tree (data, aggregation)
ZERO = [0] * DIGEST


class Tree:
    """Binary Poseidon Merkle tree over digest leaves (4 elements), padded with zero leaves."""

    def __init__(self, leaves, depth):
        n = 1 << depth
        lv = [[int(v) % P for v in leaf] for leaf in leaves] + [ZERO] * (n - len(leaves))
        self.depth = depth
        self.levels = [lv]
        while len(lv) > 1:
            lv = [compress(lv[i], lv[i + 1]) for i in range(0, len(lv), 2)]
            self.levels.append(lv)
        self.root = list(lv[0])

    def path(self, idx):
        """Sibling digests from the leaf level up; bit l of idx = 1: the node is a right child."""
        out = []
        for l in range(self.depth):
            out.append(list(self.levels[l][idx ^ 1]))
            idx >>= 1
        return out


def verify_path(leaf, idx, sibs, root):
    h = [int(v) % P for v in leaf]
    for l, sib in enumerate(sibs):
        h = compress(sib, h) if (idx >> l) & 1 else compress(h, sib)
    return h == [int(v) % P for v in root]


def test_vectors():
    """Plonky2 test vectors (poseidon_goldilocks.rs, test_vectors)."""
    m1 = P - 1
    vec = [
        ([0] * 12,
         [0x3c18a9786cb0b359, 0xc4055e3364a246c3, 0x7953db0ab48808f4, 0xc71603f33a1144ca,
          0xd7709673896996dc, 0x46a84e87642f44ed, 0xd032648251ee0b3c, 0x1c687363b207df62,
          0xdf8565563e8045fe, 0x40f5b37ff4254dae, 0xd070f637b431067c, 0x1792b1c4342109d7]),
        (list(range(12)),
         [0xd64e1e3efc5b8e9e, 0x53666633020aaa47, 0xd40285597c6a8825, 0x613a4f81e81231d2,
          0x414754bfebd051f0, 0xcb1f8980294a023f, 0x6eb2a9e4d54a9d0f, 0x1902bc3af467e056,
          0xf045d5eafdc6021f, 0xe4150f77caaa3be5, 0xc9bfd01d39b50cce, 0x5c0a27fcb0e1459b]),
        ([m1] * 12,
         [0xbe0085cfc57a8357, 0xd95af71847d05c09, 0xcf55a13d33c1c953, 0x95803a74f4530e82,
          0xfcd99eb30a135df1, 0xe095905e913a3029, 0xde0392461b42919b, 0x7d3260e24e81d031,
          0x10d3d0465d9deaa0, 0xa87571083dfc2a47, 0xe18263681e9958f8, 0xe28e96f1ae5e60d3]),
        ([0x8ccbbbea4fe5d2b7, 0xc2af59ee9ec49970, 0x90f7e1a9e658446a, 0xdcc0630a3ab8b1b8,
          0x7ff8256bca20588c, 0x5d99a7ca0c44ecfb, 0x48452b17a70fbee3, 0xeb09d654690b6c88,
          0x4a55d3a39c676a88, 0xc0407a38d2285139, 0xa234bac9356386d1, 0xe1633f2bad98a52f],
         [0xa89280105650c4ec, 0xab542d53860d12ed, 0x5704148e9ccab94f, 0xd3a826d4b62da9f5,
          0x8a7a6ca87892574f, 0xc7017e1cad1a674e, 0x1f06668922318e34, 0xa3b203bc8102676f,
          0xfcc781b0ce382bf2, 0x934c69ff3ed14ba5, 0x504688a5996e8f13, 0x401f3f2ed524a2ba]),
    ]
    return all(permute(i) == o for i, o in vec)


def _check_template():
    """The affine forms reproduce permute() on random inputs."""
    import random
    rng = random.Random(1)
    x = [rng.randrange(P) for _ in range(T)]
    rec = []
    out = permute(x, rec)
    val = lambda q: x[q[1]] if q[0] == "I" else rec[q[1]]                # noqa: E731
    ev = lambda f: (sum(c * val(q) for q, c in zip(f[0], f[1])) + f[2]) % P   # noqa: E731
    ins_ok = all(_x7(ev(f)) == rec[k] for k, f in enumerate(TEMPLATE_IN))
    return ins_ok and [ev(f) for f in TEMPLATE_OUT] == out


if __name__ == "__main__":
    print("Plonky2 test vectors:", test_vectors())
    print("AIR template:", _check_template())
    print("max terms per S-box input:", max(len(f[0]) for f in TEMPLATE_IN),
          " per output:", max(len(f[0]) for f in TEMPLATE_OUT))
