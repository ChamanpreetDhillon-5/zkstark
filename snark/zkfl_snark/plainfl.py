"""Makes the plain-FL modules (config, fixedpoint, data, fl_core) importable, so the SNARK
run shares the exact same parameters, data split, batches and fixed-point arithmetic."""
import os
import sys

PLAIN_FL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "FL", "plain_fl"))
if PLAIN_FL_DIR not in sys.path:
    sys.path.insert(0, PLAIN_FL_DIR)
