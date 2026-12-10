"""Build the results table (mean ± std over seeds) and the graphs from results/*.json.

Works for any method whose JSON follows the same schema (method = plain | snark | stark), so the SNARK / STARK runs can drop their files into the same folder later.

    python aggregate.py
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import config

METHODS = ["plain", "snark", "stark"]
LABEL = {"plain": "Plain FL", "snark": "zk-SNARK", "stark": "zk-STARK"}
COLOR = {"plain": "#2a78d6", "snark": "#eb6834", "stark": "#1baf7a"}
MARKER = {"plain": "o", "snark": "s", "stark": "^"}

TABLE_COLS = [("rounds", "Rounds R", "{:.1f}"), ("auc", "AUC", "{:.4f}"), ("f1", "F1", "{:.4f}"),
              ("train_s", "Train (s)", "{:.2e}"), ("prove_s", "Prove (s)", "{:.2e}"),
              ("verify_s", "Verify (s)", "{:.2e}"), ("round_s", "Round (s)", "{:.2e}"),
              ("total_min", "Total (min)", "{:.2e}"), ("proof_kb", "Proof (KB)", "{:.2f}"),
              ("comm_total_mb", "Comm (MB/round)", "{:.5f}"),
              ("peak_ram_client_gb", "Peak RAM (GB)", "{:.3f}")]


def load_results(d=config.RESULTS_DIR):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(d, "*_N*_seed*.json"))):
        with open(path) as fh:
            r = json.load(fh)
        if r["method"] not in METHODS:
            continue
        runs[(r["method"], r["N"])].append(r)
    return runs


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def build_table(runs):
    rows = []
    for n in config.CLIENT_COUNTS:
        for m in METHODS:
            rs = runs.get((m, n))
            if not rs:
                continue
            row ={"N": n, "Method": LABEL[m]}
            for key, name, fmt in TABLE_COLS:
                mu, sd = mean_std([r["summary"].get(key) for r in rs])
                row[name] = "N/A" if mu is None else f"{fmt.format(mu)} ± {fmt.format(sd)}"
            rows.append(row)
    return rows


def write_table(rows, out_dir):
    headers = ["N", "Method"] + [c[1] for c in TABLE_COLS]
    with open(os.path.join(out_dir, "results_table.csv"), "w", encoding="utf-8") as fh:
        fh.write(",".join(headers) + "\n")
        for r in rows:
            fh.write(",".join(f'"{r[h]}"' for h in headers) + "\n")
    with open(os.path.join(out_dir, "results_table.md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(headers) + " |\n|" + "---|" * len(headers) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(r[h]) for h in headers) + " |\n")


def _style_axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _per_n(runs, method, key):
    xs, mus, sds = [], [], []
    for n in config.CLIENT_COUNTS:
        rs = runs.get((method, n))
        if rs:
            mu, sd = mean_std([r["summary"].get(key) for r in rs])
            if mu is not None:
                xs.append(n), mus.append(mu), sds.append(sd)
    return xs, mus, sds


def plot_vs_n(runs, key, ylabel, title, fname, out_dir, methods=METHODS, logy=False):
    fig, ax = plt.subplots(figsize=(6, 4))
    drawn = 0
    for m in methods:
        xs, mus, sds = _per_n(runs, m, key)
        if xs:
            ax.errorbar(xs, mus, yerr=sds, label=LABEL[m], color=COLOR[m], marker=MARKER[m],
                        markersize=7, linewidth=2, capsize=3)
            drawn += 1
    if not drawn:
        plt.close(fig)
        return
    if logy:
        ax.set_yscale("log")
    ax.set_xticks(config.CLIENT_COUNTS)
    _style_axes(ax, "Number of clients N", ylabel, title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=200)
    plt.close(fig)


def plot_per_round(runs, key, ylabel, title, fname, out_dir, logy=False):
    ns = [n for n in config.CLIENT_COUNTS if any((m, n) in runs for m in METHODS)]
    if not ns:
        return
    fig, axes = plt.subplots(1, len(ns), figsize=(3.4 * len(ns), 3.4), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], ns):
        eps = None
        for m in METHODS:
            rs = runs.get((m, n))
            if not rs:
                continue
            eps = rs[0]["params"]["EPS"]
            r = next((x for x in rs if x["seed"] == 0), rs[0])          # seed 0 curve
            t = [x["round"] for x in r["rounds"]]
            v = [max(x[key], 1e-12) if logy else x[key] for x in r["rounds"]]
            ax.plot(t, v, "-", color=COLOR[m], marker=MARKER[m], markersize=4,
                    linewidth=2, label=LABEL[m])
        if key == "delta" and eps is not None:
            ax.axhline(eps, color="#8a8984", linewidth=1, linestyle=":")
        if logy:
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style_axes(ax, "Round t", ylabel if ax is axes[0][0] else "", f"N = {n}")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=200)
    plt.close(fig)


def consistency_report(runs):
    """Spec checks: same final model (up to last bits) and same stopping round across methods."""
    lines = []
    for n in config.CLIENT_COUNTS:
        base = {r["seed"]: r for r in runs.get(("plain", n), [])}
        for m in ["snark", "stark"]:
            for r in runs.get((m, n), []):
                b = base.get(r["seed"])
                if b is None:
                    continue
                wb = np.array(b["w_final"], dtype=np.int64)
                wr = np.array(r["w_final"], dtype=np.int64)
                diff = int(np.max(np.abs(wb - wr)))              # in fixed-point units (LSBs)
                same_r = b["summary"]["rounds"] == r["summary"]["rounds"]
                lines.append(f"N={n:2d} seed={r['seed']} plain vs {m}: max|dw|={diff} LSB, "
                             f"rounds {b['summary']['rounds']} vs {r['summary']['rounds']}"
                             f"{'' if same_r else '  <-- DIFFERENT STOPPING ROUND'}")
    return lines


def main():
    out_dir = config.RESULTS_DIR
    runs = load_results(out_dir)
    if not runs:
        print("no results in", out_dir)
        return
    rows = build_table(runs)
    write_table(rows, out_dir)
    plot_vs_n(runs, "round_s", "Round wall-clock time (s, log)", "1. Round time vs number of clients",
              "graph1_round_time.png", out_dir, logy=True)
    plot_vs_n(runs, "comm_total_mb", "Total communication per round (MB)",
              "2. Communication vs number of clients", "graph2_communication.png", out_dir)
    plot_per_round(runs, "delta", "δ(t) = ‖w(t+1) − w(t)‖₂ (log)", "3. L2 convergence",
                   "graph3_convergence.png", out_dir, logy=True)
    plot_per_round(runs, "auc", "Test AUC", "4. Test AUC per round", "graph4_auc.png", out_dir)
    plot_vs_n(runs, "verify_s", "Server verification time (s)", "5a. Verification time",
              "graph5a_verify_time.png", out_dir, methods=["snark", "stark"])
    plot_vs_n(runs, "peak_ram_client_gb", "Peak RAM per client (GB)", "5b. Peak RAM per client",
              "graph5b_peak_ram.png", out_dir, methods=["snark", "stark"])

    with open(os.path.join(out_dir, "results_table.md"), encoding="utf-8") as fh:
        print(fh.read())
    rep = consistency_report(runs)
    if rep:
        print("Consistency checks:")
        print("\n".join(rep))
        with open(os.path.join(out_dir, "consistency.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
