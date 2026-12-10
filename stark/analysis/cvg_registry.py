"""CVG registry check (CVG step 1b): the client checks the identity and size lists of the statement of
pi_a against the public registration list {(id_j, C_j, n_j)}. The function lives in the engines'
air_agg.py (registry_check, run by cvg_check); this module re-exports the one of the engine on sys.path.

pi_a proves w(t+1) = floor(sum_{j in A} n_j w_j / N) for the leaves committed in R_A, that the ids and
sizes of those leaves are the public lists, and that every leaf weight satisfies |w| < W_MAX. Without
the registry check a malicious server could add a leaf of its own choice (a new id, a duplicated id,
or a wrong n_j) and still produce a valid pi_a. The check is O(|A|) and needs no extra message.

  1. every id in the list is registered and appears once
  2. each size equals the registered n_j and lies in [1, N_I_MAX]
"""
from air_agg import registry_check  # noqa: F401
