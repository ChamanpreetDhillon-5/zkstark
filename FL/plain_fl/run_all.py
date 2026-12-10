"""Run plain FL (fixed point) for N = 5, 10, 15, 20 and seeds 0-2.

    python run_all.py
"""
import config
import run_fl


def main():
    print("params:", config.load_params())
    for n in config.CLIENT_COUNTS:
        for seed in config.SEEDS:
            res = run_fl.run(n, seed)
            run_fl.save(res)
            s = res["summary"]
            print(f"[{res['method']}] N={n:2d} seed={seed} R={s['rounds']:2d} "
                  f"AUC={s['auc']:.4f} F1={s['f1']:.4f} round={s['round_s'] * 1e3:7.2f} ms "
                  f"peakRAM/client={s['peak_ram_client_gb'] * 1024:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
