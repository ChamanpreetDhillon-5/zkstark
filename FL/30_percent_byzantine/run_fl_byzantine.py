"""Plain FL (FL/plain_fl, Algorithm 4) with 30% Byzantine clients, N = 50, seed 0.

Same processes, pipes, data split, batches, fixed-point arithmetic and stopping rule as
FL/plain_fl/run_fl.py. 15 of the 50 clients attack (byzantine.py); the plain-FL server has
no way to check an update, so it aggregates all 50.

Also writes the honest-only reference (FedAvg over the 35 honest clients, single process):
the model a server would get if it could drop exactly the Byzantine clients.

    python run_fl_byzantine.py              # run + report
    python run_fl_byzantine.py --report-only
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plain_fl"))
sys.path.insert(0, HERE)

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import byzantine as bz  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import fl_core  # noqa: E402
import run_fl  # noqa: E402

N_CLIENTS = 50
SEED = 0
OUT_DIR = os.path.join(HERE, "results")
HONEST_BASELINE = os.path.join(HERE, "..", "50_clients", "results", f"plain_N{N_CLIENTS}_seed{SEED}.json")


# --------------------------------------------------------------------------- client process
def client_main(conn, client_id, idx, seed, params, attack, other_idx):
    Xtr, ytr, _, _ = data.load()
    X, y = Xtr[idx], ytr[idx]
    other = (fl_core.prepare_client_data(Xtr[other_idx]), ytr[other_idx]) if other_idx is not None else None
    del Xtr, ytr
    Xc = fl_core.prepare_client_data(X)
    n_i = len(y)
    Xt, yt = bz.manipulate_data(attack, Xc, y, client_id, other)       # data attacks
    conn.send({"ready": client_id, "n_i": n_i})
    while True:
        msg = conn.recv_bytes()
        rnd, flag = np.frombuffer(msg[:16], dtype=run_fl.HDR)
        if flag == run_fl.FLAG_STOP:
            break
        w = np.frombuffer(msg[16:], dtype=run_fl.WDT).copy()
        t0 = time.perf_counter()
        w_i = fl_core.local_train(w, Xt, yt, params, seed, client_id, int(rnd))
        w_i = bz.poison_model(attack, w, w_i, seed, client_id, int(rnd))  # model attacks
        train_s = time.perf_counter() - t0
        conn.send_bytes(w_i.astype(run_fl.WDT).tobytes() + np.int64(n_i).tobytes())
        conn.send({"train_s": train_s})
    conn.send({"peak_rss": run_fl.peak_rss_bytes()})
    conn.close()


def run(n_clients, seed, params=None):
    params = params or config.load_params()
    data.prepare()
    _, ytr, _, _ = data.load()
    parts = data.split_indices(ytr, n_clients)
    byz = bz.assign(n_clients, seed)
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(n_clients)]
    result_q = ctx.Queue()
    clients = []
    for i in range(n_clients):
        att = byz.get(i)
        other = parts[bz.partner(i, n_clients)] if att == "substitution" else None
        clients.append(ctx.Process(target=client_main, args=(pipes[i][1], i, parts[i], seed, params, att, other)))
    server = ctx.Process(target=run_fl.server_main,
                         args=([p[0] for p in pipes], n_clients, seed, params, result_q))
    for p in clients:
        p.start()
    server.start()
    res = result_q.get()
    server.join()
    for p in clients:
        p.join()
    out = run_fl.summarize(res, n_clients, seed, params)
    out["byzantine"] = {str(c): a for c, a in byz.items()}
    det = bz.detection(byz, n_clients, [set() for _ in out["rounds"]])     # nothing is ever rejected
    out["detection"] = det
    out["summary"].update({"byzantine_clients": len(byz), "byzantine_fraction": len(byz) / n_clients,
                           "updates_aggregated": len(out["rounds"]) * n_clients,
                           "byzantine_aggregated": len(out["rounds"]) * len(byz),
                           "detection_rate": det["detection_rate"],
                           "false_positive_rate": det["false_positive_rate"]})
    return out


def honest_only(n_clients, seed, params=None):
    """FedAvg over the honest clients only (client ids, batches and n_i unchanged)."""
    params = params or config.load_params()
    Xtr, ytr, Xte, yte = data.load()
    parts = data.split_indices(ytr, n_clients)
    byz = bz.assign(n_clients, seed)
    honest = [c for c in range(n_clients) if c not in byz]
    cdata = {c: (fl_core.prepare_client_data(Xtr[parts[c]]), ytr[parts[c]]) for c in honest}
    w = fl_core.init_model()
    rounds, converged = [], False
    for t in range(params["T_MAX"]):
        locs = [fl_core.local_train(w, *cdata[c], params, seed, c, t) for c in honest]
        w_new = fl_core.aggregate(locs, [len(cdata[c][1]) for c in honest])
        delta = fl_core.l2_delta(w_new, w)
        converged = delta <= params["EPS"]
        w = w_new
        rec = {"round": t + 1, "delta": delta, "converged": bool(converged)}
        rec.update(fl_core.evaluate(fl_core.dequant(w), Xte, yte))
        rounds.append(rec)
        if converged:
            break
    f = rounds[-1]
    return {"method": "honest_only", "N": n_clients, "seed": seed, "honest_clients": honest,
            "summary": {"rounds": len(rounds), "converged": converged, "auc": f["auc"], "f1": f["f1"],
                        "acc": f["acc"], "loss": f["loss"]},
            "rounds": rounds, "w_final": w.tolist()}


# --------------------------------------------------------------------------- report
def report():
    import report as plain_report
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator

    def load(p):
        with open(p) as fh:
            return json.load(fh)
    byz = load(os.path.join(OUT_DIR, f"plain_byz30_N{N_CLIENTS}_seed{SEED}.json"))
    ref = load(os.path.join(OUT_DIR, f"honest_only_N{N_CLIENTS}_seed{SEED}.json"))
    base = load(HONEST_BASELINE)
    runs = [("Plain FL, 0% Byzantine (all 50 honest)", base), ("Plain FL, 30% Byzantine", byz),
            ("Reference: FedAvg over the 35 honest clients only", ref)]

    head = ["Setting", "Rounds R", "Converged", "AUC", "F1", "Accuracy", "Log-loss", "ΔAUC vs 0%"]
    rows = [[name, str(r["summary"]["rounds"]), "yes" if r["summary"]["converged"] else "no (T_max)",
             f"{r['summary']['auc']:.4f}", f"{r['summary']['f1']:.4f}", f"{r['summary']['acc']:.4f}",
             f"{r['summary']['loss']:.4f}", f"{r['summary']['auc'] - base['summary']['auc']:+.4f}"]
            for name, r in runs]
    s = byz["summary"]
    d = byz["detection"]
    head2 = ["Metric", "Value"]
    rows2 = [["Clients N / Byzantine", f"{N_CLIENTS} / {s['byzantine_clients']} ({s['byzantine_fraction']:.0%})"],
             ["Byzantine updates aggregated", f"{s['byzantine_aggregated']} of {s['updates_aggregated']}"],
             ["Detected (rejected) Byzantine updates", f"{d['tp']} (detection rate {d['detection_rate']:.0%})"],
             ["Honest updates rejected", f"{d['fp']} (FPR {d['false_positive_rate']:.0%})"],
             ["Local training / client / round", f"{s['train_s'] * 1e3:.3f} ms"],
             ["Round wall-clock", f"{s['round_s'] * 1e3:.2f} ms"],
             ["Total time", f"{s['total_min'] * 60:.2f} s"],
             ["Upload / client / round", f"{s['comm_client_kb'] * 1024:.0f} B"],
             ["Upload / round (all clients)", f"{s['comm_total_mb'] * 1024:.2f} KB"],
             ["Peak RAM, one client", f"{s['peak_ram_client_gb'] * 1024:.0f} MB"]]
    head3 = ["Client", "Attack", "Description"]
    rows3 = [[c, a, bz.DESCRIPTION[a]] for c, a in sorted(byz["byzantine"].items(), key=lambda kv: int(kv[0]))]

    def write(name, h, r):
        with open(os.path.join(OUT_DIR, f"{name}.csv"), "w", encoding="utf-8-sig") as fh:
            fh.write(",".join(h) + "\n" + "".join(",".join(f'"{x}"' for x in row) + "\n" for row in r))
        with open(os.path.join(OUT_DIR, f"{name}.md"), "w", encoding="utf-8") as fh:
            fh.write("| " + " | ".join(h) + " |\n|" + "---|" * len(h) + "\n")
            fh.write("".join("| " + " | ".join(row) + " |\n" for row in r))
    tables = [("Table 1 — Model quality: honest vs 30% Byzantine plain FL", "byz_fl_main", head, rows),
              ("Table 2 — Plain FL under attack: detection and cost", "byz_fl_costs", head2, rows2),
              ("Table 3 — Byzantine clients (seed 0)", "byz_fl_clients", head3, rows3)]
    for title, name, h, r in tables:
        plain_report.print_table(title, h, r)
        write(name, h, r)

    colors = ["#2a78d6", "#d03b3b", "#52514e"]
    figs = []
    for key, ylabel, fname, logy in (("auc", "Test AUC", "graph1_auc_byz.png", False),
                                     ("f1", "Test F1", "graph2_f1_byz.png", False),
                                     ("loss", "Test log-loss", "graph3_loss_byz.png", False),
                                     ("delta", "δ(t) = ‖w(t+1) − w(t)‖₂ (log)", "graph4_convergence_byz.png", True)):
        fig, ax = plt.subplots(figsize=(6.8, 4))
        for (name, r), col, mk in zip(runs, colors, ("o", "s", "^")):
            ax.plot([x["round"] for x in r["rounds"]], [x[key] for x in r["rounds"]], "-", color=col,
                    marker=mk, markersize=5, linewidth=2, label=name)
        if key == "delta":
            ax.axhline(byz["params"]["EPS"], color="#8a8984", linestyle=":", linewidth=1, label="ε")
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Round t")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split(' (')[0]} per round, N = {N_CLIENTS}, seed {SEED}", loc="left", fontsize=11)
        ax.grid(True, color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, fname), dpi=200)
        plt.close(fig)
        figs.append(fname)

    obs = [f"• {s['byzantine_clients']} of {N_CLIENTS} clients ({s['byzantine_fraction']:.0%}) attack: 3 label flip, "
           "3 data substitution, 3 noise, 3 sign-flip ×5, 3 random weights.",
           f"• Plain FL aggregates every update: {s['byzantine_aggregated']} Byzantine updates went into the model, "
           "0 detected (the server has no check).",
           f"• AUC {base['summary']['auc']:.4f} (honest) → {s['auc']:.4f} under attack "
           f"({s['auc'] - base['summary']['auc']:+.4f}); F1 {base['summary']['f1']:.4f} → {s['f1']:.4f}; "
           f"rounds {base['summary']['rounds']} → {s['rounds']} "
           f"({'converged' if s['converged'] else 'did not converge, stopped at T_max'}).",
           f"• Dropping exactly the Byzantine clients would give AUC {ref['summary']['auc']:.4f} in "
           f"{ref['summary']['rounds']} rounds (35 honest clients).",
           f"• Cost is unchanged by the attack: round {s['round_s'] * 1e3:.1f} ms, upload {s['comm_client_kb'] * 1024:.0f} B "
           "per client per round."]
    print("\n".join(obs))
    with PdfPages(os.path.join(OUT_DIR, "Plain_FL_30pct_Byzantine_Results.pdf")) as pdf:
        plain_report.pdf_text_page(pdf, "Plain FL with 30% Byzantine clients — Results",
                                   [f"UCI Default of Credit Card Clients, N = {N_CLIENTS}, seed {SEED}, same parameters "
                                    "as FL/plain_fl.", "", "Key observations:"] + obs)
        for title, _, h, r in tables:
            plain_report.pdf_table_pages(pdf, title, h, r, font=9)
        for fname in figs:
            plain_report.pdf_image_page(pdf, fname[:-4].replace("_", " "), os.path.join(OUT_DIR, fname),
                                        "Blue: all clients honest; red: 30% Byzantine, all updates aggregated; "
                                        "gray: FedAvg over the honest clients only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    if not args.report_only:
        res = run(N_CLIENTS, SEED)
        with open(os.path.join(OUT_DIR, f"plain_byz30_N{N_CLIENTS}_seed{SEED}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        s = res["summary"]
        print(f"[plain, 30% Byzantine] R={s['rounds']} converged={s['converged']} AUC={s['auc']:.4f} "
              f"F1={s['f1']:.4f} round={s['round_s'] * 1e3:.2f} ms", flush=True)
        ref = honest_only(N_CLIENTS, SEED)
        with open(os.path.join(OUT_DIR, f"honest_only_N{N_CLIENTS}_seed{SEED}.json"), "w") as fh:
            json.dump(ref, fh, indent=1)
        print(f"[honest only, 35 clients] R={ref['summary']['rounds']} AUC={ref['summary']['auc']:.4f}", flush=True)
    report()


if __name__ == "__main__":
    main()
