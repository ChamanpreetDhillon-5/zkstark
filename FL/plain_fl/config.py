"""Shared experiment parameters (Experiment Specification: Plain FL vs zk-SNARK vs zk-STARK).

Every value here must be identical in the plain, SNARK and STARK runs.
eta and eps are tuned in plain FL (tune.py) and then frozen in frozen_params.json;
if that file exists its values override the defaults below.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
XLS_PATH = os.path.join(DATA_DIR, "default_of_credit_card_clients.xls")
CACHE_PATH = os.path.join(DATA_DIR, "uci_preprocessed.npz")
FROZEN_PATH = os.path.join(HERE, "frozen_params.json")

# Dataset / split
TEST_SIZE = 6000            # 24,000 / 6,000 stratified
SPLIT_SEED = 42             # train/test split seed
PARTITION_SEED = 42         # client partition seed (one split per N, same for all methods)
CLIP_RANGE = 5.0            # standardized features clipped to [-5, 5]
D = 24                      # 23 features + bias

# Experiment grid
CLIENT_COUNTS = [5, 10, 15, 20]
SEEDS = [0, 1, 2]

# Learning (identical in all three methods)
T_MAX = 30
J = 2                       # local steps (fixed by the pilot; 1 or 2)
BATCH = 32                  # 16 if the pilot requires it
ETA = 0.1                   # initial learning rate eta_0, tuned over {0.05, 0.1, 0.5}
DECAY = 0.8                 # learning-rate decay gamma: eta_t = eta_0 * gamma^t (t = round, 0-based)
EPS = 1e-3                  # tuned over {1e-2, 1e-3, 1e-4}
TAU = 1.0                   # clipping threshold, B_t = J * eta_t * tau
FRAC_BITS = 16              # fixed-point scale f = 2^16

# Polynomial sigmoid  sigma(z) = 0.5 + 0.197 z - 0.004 z^3
SIG_C0 = 0.5
SIG_C1 = 0.197
SIG_C3 = 0.004

ETA_GRID = [0.05, 0.1, 0.5]
EPS_GRID = [1e-2, 1e-3, 1e-4]


def load_params():
    """Return the frozen learning parameters as a dict."""
    p = dict(T_MAX=T_MAX, J=J, BATCH=BATCH, ETA=ETA, DECAY=DECAY, EPS=EPS, TAU=TAU,
             FRAC_BITS=FRAC_BITS)
    if os.path.exists(FROZEN_PATH):
        with open(FROZEN_PATH) as fh:
            p.update(json.load(fh))
    p["B_BOUND"] = p["J"] * p["ETA"] * p["TAU"]          # bound of round 0; B_t = B_0 * gamma^t
    return p


def eta_at(p, t):
    """Learning rate of round t (0-based): eta_t = eta_0 * gamma^t."""
    return p["ETA"] * p["DECAY"] ** t
