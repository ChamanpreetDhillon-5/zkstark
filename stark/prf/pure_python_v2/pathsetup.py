"""Puts the plain-FL modules (config, fixedpoint, data, fl_core) and the shared client-data
helpers of the SNARK run on sys.path, so the STARK run uses the exact same parameters, data
split, batches and fixed-point arithmetic."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PLAIN_FL_DIR = os.path.join(ROOT, "FL", "plain_fl")
SNARK_SRC = os.path.join(ROOT, "snark", "zkfl_snark")
for _p in (PLAIN_FL_DIR, SNARK_SRC):
    if _p not in sys.path:
        sys.path.append(_p)
