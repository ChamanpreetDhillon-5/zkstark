"""Batch indices from public randomness (stark_algo.docx, CTPG step 4), v2 parameters:

    S_{j,b} <- H(C_i, r(t), j, ctr) mod n_i,        r(t) = H(w(t), t, beta)

H is the Plonky2 Poseidon sponge (poseidon.hash_elems, 4-element = 256-bit digest). C_i is the
client's registered Merkle root (4 elements) and r(t) the round randomness. beta is a public
random beacon (4 elements = 256 bits) fixed by the server only AFTER every client has
registered C_i, so no client can choose its data or salts at registration to steer which rows
it will be asked to train on (w(0) is known in advance; beta is not). For t >= 1, w(t) also
depends on every client's update. No seed is used.

Each batch has B distinct rows (as the seeded sampler it replaces): ctr runs 0, 1, 2, ... and a
row already in the batch is skipped. The first digest element is used; p ~ 2^64 and n_i < 2^10,
so the mod bias is below 2^-54. Client and verifier compute the same indices from public values
(C_i, w(t), t, beta, n_i).
"""
import poseidon as ps

P = ps.P
BEACON_LEN = 4


def new_beacon():
    """beta: 4 field elements from os.urandom, drawn by the server after registration."""
    import gl
    return gl.rand(BEACON_LEN, gl.SecureRng())


def round_rand(w, t, beacon):
    """r(t) = H(w_1(t), ..., w_K(t), t, beta); identical to ClientAIR.pub['r_t']."""
    return ps.hash_elems([int(v) % P for v in w] + [int(t)] + [int(b) % P for b in beacon])


def prf(root, r_t, j, ctr):
    return ps.hash_elems([int(v) % P for v in root] + [int(v) % P for v in r_t] + [int(j), int(ctr)])[0]


def batch(root, r_t, j, n_i, size):
    out, seen, ctr = [], set(), 0
    while len(out) < size:
        s = prf(root, r_t, j, ctr) % n_i
        ctr += 1
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def batch_rows(root, r_t, n_i, J, size):
    """Row indices of the J batches, step by step (the order of the trace)."""
    return [s for j in range(J) for s in batch(root, r_t, j, n_i, size)]
