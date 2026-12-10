"""Plain FL with N = 50 clients (seeds 0-2), same code and frozen parameters as FL/plain_fl.

Results, tables, graphs and the PDF are written to FL/50_clients/results.

    python run_50_clients.py               # run + report
    python run_50_clients.py --report-only
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plain_fl"))

import config  # noqa: E402

N_CLIENTS = 50
OUT_DIR = os.path.join(HERE, "results")
config.CLIENT_COUNTS = [N_CLIENTS]
config.RESULTS_DIR = OUT_DIR

import report  # noqa: E402
import run_fl  # noqa: E402

report.OUT = OUT_DIR
report.PDF_PATH = os.path.join(OUT_DIR, f"Plain_FL_{N_CLIENTS}_clients_Results.pdf")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if "--report-only" not in sys.argv:
        print("params:", config.load_params())
        for seed in config.SEEDS:
            res = run_fl.run(N_CLIENTS, seed)
            run_fl.save(res, OUT_DIR)
            s = res["summary"]
            print(f"[plain] N={N_CLIENTS} seed={seed} R={s['rounds']:2d} AUC={s['auc']:.4f} "
                  f"F1={s['f1']:.4f} round={s['round_s'] * 1e3:.2f} ms "
                  f"peakRAM/client={s['peak_ram_client_gb'] * 1024:.0f} MB", flush=True)
    report.main()


if __name__ == "__main__":
    main()
