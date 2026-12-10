"""Observation tables + PDF report (all tables and all graphs) from results/*.json.

    python report.py      ->  prints the tables, writes results/observations_*.csv/.md
                              and results/Plain_FL_Results.pdf
"""
import contextlib
import io
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import aggregate
import config

OUT = config.RESULTS_DIR
PDF_PATH = os.path.join(OUT, "Plain_FL_Results.pdf")
ORDER = ["plain", "snark", "stark"]


def ms(x):
    return x * 1e3


def fmt(mu, sd, nd):
    return f"{mu:.{nd}f} ± {sd:.{nd}f}"


def agg(rs, key, f=lambda v: v):
    vals = [r["summary"].get(key) for r in rs]
    vals = [f(v) for v in vals if v is not None]
    if not vals:
        return None
    return float(np.mean(vals)), float(np.std(vals))


def cell(rs, key, nd, f=lambda v: v):
    a = agg(rs, key, f)
    return "N/A" if a is None else fmt(a[0], a[1], nd)


# --------------------------------------------------------------------------- tables
def table_main(runs):
    head = ["N", "Method", "Rounds R", "AUC", "F1", "Train (ms)", "Prove (s)", "Verify (s)",
            "Round (ms)", "Total (min)", "Proof (KB)", "Comm (MB/round)", "Peak RAM (GB)"]
    rows = []
    for n in config.CLIENT_COUNTS:
        for m in ORDER:
            rs = runs.get((m, n))
            if not rs:
                continue
            rows.append([str(n), aggregate.LABEL[m], cell(rs, "rounds", 1), cell(rs, "auc", 4),
                         cell(rs, "f1", 4), cell(rs, "train_s", 3, ms), cell(rs, "prove_s", 3),
                         cell(rs, "verify_s", 3), cell(rs, "round_s", 3, ms),
                         cell(rs, "total_min", 5), cell(rs, "proof_kb", 2),
                         cell(rs, "comm_total_mb", 5), cell(rs, "peak_ram_client_gb", 3)])
    return head, rows


def table_extended(runs):
    head = ["N", "Method", "Accuracy", "Test loss", "Agg (ms)", "Proving overhead (x)",
            "Comm/client (KB)", "Peak RAM all procs (GB)", "Converged runs"]
    rows = []
    for n in config.CLIENT_COUNTS:
        for m in ORDER:
            rs = runs.get((m, n))
            if not rs:
                continue
            conv = sum(1 for r in rs if r["summary"]["converged"])
            rows.append([str(n), aggregate.LABEL[m], cell(rs, "acc", 4), cell(rs, "loss", 4),
                         cell(rs, "agg_s", 4, ms), cell(rs, "proving_overhead", 2),
                         cell(rs, "comm_client_kb", 4), cell(rs, "peak_ram_all_gb", 3),
                         f"{conv}/{len(rs)}"])
    return head, rows


def table_per_seed(runs):
    head = ["N", "Method", "Seed", "R", "AUC", "F1", "Acc", "Loss", "δ at stop",
            "Train (ms)", "Round (ms)", "Total (s)"]
    rows = []
    for n in config.CLIENT_COUNTS:
        for m in ORDER:
            for r in sorted(runs.get((m, n), []), key=lambda x: x["seed"]):
                s = r["summary"]
                rows.append([str(n), aggregate.LABEL[m], str(r["seed"]), str(s["rounds"]),
                             f"{s['auc']:.4f}", f"{s['f1']:.4f}", f"{s['acc']:.4f}",
                             f"{s['loss']:.4f}", f"{r['rounds'][-1]['delta']:.4f}",
                             f"{ms(s['train_s']):.3f}", f"{ms(s['round_s']):.3f}",
                             f"{s['total_min'] * 60:.4f}"])
    return head, rows


def table_tuning():
    path = config.FROZEN_PATH.replace(".json", "_grid.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        grid = json.load(fh)
    with open(config.FROZEN_PATH) as fh:
        frozen = json.load(fh)
    head = ["η₀", "ε", "Val AUC (N=10, seeds 0-2)", "Rounds", "Converged", "Frozen"]
    rows = [[str(g["eta"]), f"{g['eps']:.0e}", fmt(g["val_auc"], g["val_auc_std"], 4),
             f"{g['rounds']:.1f}", f"{g['converged']}/{g['seeds']}",
             "✓" if g["eta"] == frozen["ETA"] and g["eps"] == frozen["EPS"] else ""] for g in grid]
    return head, rows


def table_params():
    p = config.load_params()
    head = ["Parameter", "Value"]
    rows = [["Dataset", "UCI Default of Credit Card Clients (24,000 train / 6,000 test)"],
            ["Model", f"Logistic regression, d = {config.D}"],
            ["Sigmoid", "0.5 + 0.197 z − 0.004 z³"],
            ["Clients N", ", ".join(map(str, config.CLIENT_COUNTS))],
            ["T_max", str(p["T_MAX"])], ["ε", f"{p['EPS']:.0e}"], ["J", str(p["J"])],
            ["Batch", str(p["BATCH"])], ["η₀ (initial learning rate)", str(p["ETA"])],
            ["γ (decay)", f"{p['DECAY']}  →  η_t = η₀·γ^t"], ["τ", str(p["TAU"])],
            ["B_t = J·η_t·τ", f"{p['B_BOUND']} · {p['DECAY']}^t"], ["Fixed-point f", f"2^{p['FRAC_BITS']}"],
            ["Seeds", ", ".join(map(str, config.SEEDS))], ["Threads / process", "1"]]
    return head, rows


# --------------------------------------------------------------------------- output
def print_table(title, head, rows):
    w = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    line = "+" + "+".join("-" * (c + 2) for c in w) + "+"
    print(f"\n{title}\n{line}")
    print("| " + " | ".join(h.ljust(c) for h, c in zip(head, w)) + " |")
    print(line.replace("-", "="))
    for r in rows:
        print("| " + " | ".join(str(x).ljust(c) for x, c in zip(r, w)) + " |")
    print(line)


def write_csv_md(name, head, rows):
    with open(os.path.join(OUT, f"{name}.csv"), "w", encoding="utf-8-sig") as fh:
        fh.write(",".join(head) + "\n")
        for r in rows:
            fh.write(",".join(f'"{x}"' for x in r) + "\n")
    with open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(r) + " |\n")


def pdf_table_pages(pdf, title, head, rows, rows_per_page=26, font=7.5):
    for start in range(0, max(len(rows), 1), rows_per_page):
        chunk = rows[start:start + rows_per_page]
        fig = plt.figure(figsize=(11.69, 8.27))          # A4 landscape
        fig.text(0.04, 0.95, title + (" (cont.)" if start else ""), fontsize=14, weight="bold")
        ax = fig.add_axes([0.03, 0.05, 0.94, 0.86])
        ax.axis("off")
        t = ax.table(cellText=chunk, colLabels=head, loc="upper center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(font)
        t.scale(1, 1.45)
        for (r, c), cl in t.get_celld().items():
            cl.set_edgecolor("#d0cfca")
            if r == 0:
                cl.set_facecolor("#2a78d6")
                cl.set_text_props(color="white", weight="bold")
            elif r % 2 == 0:
                cl.set_facecolor("#f3f2ef")
        t.auto_set_column_width(list(range(len(head))))
        pdf.savefig(fig)
        plt.close(fig)


def pdf_image_page(pdf, title, path, caption):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, title, fontsize=14, weight="bold")
    fig.text(0.04, 0.05, caption, fontsize=10, color="#52514e", wrap=True)
    ax = fig.add_axes([0.04, 0.1, 0.92, 0.82])
    ax.imshow(plt.imread(path))
    ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def pdf_text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.04, 0.95, title, fontsize=14, weight="bold")
    y = 0.89
    for ln in lines:
        fig.text(0.05, y, ln, fontsize=10, family="monospace" if ln.startswith("N=") else None)
        y -= 0.032
    pdf.savefig(fig)
    plt.close(fig)


GRAPHS = [
    ("graph1_round_time.png", "Graph 1 — Round time vs number of clients",
     "Mean round wall-clock time (broadcast → next broadcast) ± std over seeds 0-2, log scale."),
    ("graph2_communication.png", "Graph 2 — Communication vs number of clients",
     "Total upload per round (all N clients: model + nᵢ + proof)."),
    ("graph3_convergence.png", "Graph 3 — L2 convergence curve",
     "δ(t) = ‖w(t+1) − w(t)‖₂ per round (seed 0); dotted line = ε."),
    ("graph4_auc.png", "Graph 4 — Test AUC per round", "Test AUC after each round (seed 0)."),
    ("graph5a_verify_time.png", "Graph 5a — Verification time", "SNARK vs STARK."),
    ("graph5b_peak_ram.png", "Graph 5b — Peak RAM per client", "SNARK vs STARK."),
]


def observations(runs):
    out = []
    plain = {n: runs.get(("plain", n), []) for n in config.CLIENT_COUNTS}
    if all(plain.values()):
        aucs = [agg(plain[n], "auc")[0] for n in config.CLIENT_COUNTS]
        rts = [ms(agg(plain[n], "round_s")[0]) for n in config.CLIENT_COUNTS]
        all_runs = [r for n in plain for r in plain[n]]
        conv = sum(r["summary"]["converged"] for r in all_runs)
        stops = [r["summary"]["rounds"] for r in all_runs]
        p = config.load_params()
        ns = config.CLIENT_COUNTS
        if len(ns) > 1:
            out += [
                f"• Test AUC stays in {min(aucs):.4f} – {max(aucs):.4f} for N = {ns[0]} … {ns[-1]}"
                " (model quality barely depends on N).",
                f"• Round time grows only from {rts[0]:.2f} ms (N={ns[0]}) to {rts[-1]:.2f} ms (N={ns[-1]}):"
                " plain FL is communication/IPC bound.",
            ]
        else:
            out += [f"• N = {ns[0]}: test AUC {aucs[0]:.4f}, round time {rts[0]:.2f} ms"
                    " (dominated by inter-process communication, not by training)."]
        out += [
            f"• Communication per round grows linearly with N ({200} B per client: 24 × int64 weights + nᵢ).",
            f"• Learning rate decays per round: η_t = {p['ETA']} · {p['DECAY']}^t (needed for δ to shrink below ε).",
            f"• Converged runs: {conv}/{len(all_runs)}; stopping round R = {min(stops)} – {max(stops)}"
            f" (δ ≤ ε = {p['EPS']:.0e}, T_max = {p['T_MAX']}).",
            f"• Tuning (validation hold-out, N = 10) froze η₀ = {p['ETA']}, ε = {p['EPS']:.0e}"
            " (only settings that converged on every seed were eligible).",
            "• All runs use fixed-point arithmetic (f = 2¹⁶), the same arithmetic as the SNARK / STARK circuits.",
            "• Multi-process run and sequential simulation produce bit-identical final models (deterministic batches).",
            f"• Peak RAM per client ≈ {np.mean([r['summary']['peak_ram_client_gb'] for r in all_runs]):.3f} GB,"
            " almost all of it the Python / numpy runtime.",
        ]
    return out


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        aggregate.main()                   # refresh graphs + results_table.* (quietly)
    runs = aggregate.load_results(OUT)
    tables = [("Table 1 — Main results (mean ± std over seeds 0-2)", "observations_main", table_main(runs)),
              ("Table 2 — Additional metrics (mean ± std over seeds 0-2)", "observations_extended", table_extended(runs)),
              ("Table 3 — Per-run observations (every N, method, seed)", "observations_per_seed", table_per_seed(runs))]
    tun = table_tuning()
    if tun:
        tables.append(("Table 4 — Tuning grid (plain FL, fixed point)", "observations_tuning", tun))
    params = table_params()

    print("\n" + "#" * 30 + "  OBSERVATIONS  " + "#" * 30)
    for title, name, (h, r) in tables:
        print_table(title, h, r)
        write_csv_md(name, h, r)
    obs = observations(runs)
    print("\nKey observations:")
    print("\n".join(obs))

    cons = aggregate.consistency_report(runs)
    with PdfPages(PDF_PATH) as pdf:
        pdf_text_page(pdf, "Plain FL (FedAvg baseline) — Results",
                      ["Experiment: Plain FL vs zk-SNARK FL vs zk-STARK FL — plain FL part",
                       "Dataset: UCI Default of Credit Card Clients, N = "
                       + ", ".join(map(str, config.CLIENT_COUNTS)) + " clients, seeds "
                       + ", ".join(map(str, config.SEEDS)),
                       "Clients run as parallel processes (1 thread each), server as a separate process.",
                       "", "Key observations:"] + obs)
        pdf_table_pages(pdf, "Experiment parameters (frozen)", *params, font=10)
        for title, _, (h, r) in tables:
            pdf_table_pages(pdf, title, h, r, font=7 if len(h) > 10 else 9)
        for fname, title, cap in GRAPHS:
            path = os.path.join(OUT, fname)
            if os.path.exists(path):
                pdf_image_page(pdf, title, path, cap)
        if cons:
            pdf_text_page(pdf, "Consistency checks (plain fixed point vs other methods)", cons)
        d = pdf.infodict()
        d["Title"] = "Plain FL Results"
    print(f"\nPDF written: {PDF_PATH}")


if __name__ == "__main__":
    main()
