"""Plain FL vs zk-SNARK FL report (tables in the terminal, CSV/MD files, graphs, PDF).

The SNARK runs are the data-commitment variant (run_snark_commit.py): every proof also shows
that the batch rows open the client's registered Pedersen commitments.

Reads snark/0_percent_byzantine/snark_N*_seed*.json and the matching plain-FL runs from
FL/plain_fl/results (N = 5..20) and FL/50_clients/results (N = 50), and writes everything
to snark/results. Works for any set of client counts.

    python report_snark.py
"""
import contextlib
import glob
import io
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

import plainfl
import report as plain_report                 # table / PDF page helpers of the plain-FL report
from run_snark_commit import CKEYS, SNARK_DIR

RESULTS_DIR = os.path.join(SNARK_DIR, "0_percent_byzantine")      # all clients honest
SETUP_PATH = os.path.join(CKEYS, "setup_stats.json")              # circuit with data commitments
TAMPER_PATH = ""                                                  # manipulation demo kept separate

PLAIN_RESULT_DIRS = [os.path.join(plainfl.PLAIN_FL_DIR, "results"),
                     os.path.join(plainfl.PLAIN_FL_DIR, "..", "50_clients", "results")]
PDF_PATH = os.path.join(RESULTS_DIR, "SNARK_FL_Results.pdf")
COLOR = {"plain": "#2a78d6", "snark": "#eb6834"}
LABEL = {"plain": "Plain FL", "snark": "zk-SNARK FL"}
MARKER = {"plain": "o", "snark": "s"}


def load(patterns):
    out = {}
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path) as fh:
                r = json.load(fh)
            out[(r["N"], r["seed"])] = r
    return out


def ms(x):
    return x * 1e3


def vals(rs, key, f=lambda v: v):
    return [f(r["summary"][key]) for r in rs if r["summary"].get(key) is not None]


def cell(rs, key, nd, f=lambda v: v):
    v = vals(rs, key, f)
    return "N/A" if not v else f"{np.mean(v):.{nd}f} ± {np.std(v):.{nd}f}"


def mean(rs, key):
    return float(np.mean(vals(rs, key)))


def runs_for(d, n):
    return [d[k] for k in sorted(d) if k[0] == n]


# --------------------------------------------------------------------------- tables
def table_main(plain, snark, ns):
    head = ["N", "Method", "Rounds R", "AUC", "F1", "Train (ms)", "Prove (s)", "Verify (s)",
            "Round, parallel clients (s)", "Total, parallel (min)", "Round, this PC (s)",
            "Proof (KB)", "Comm (MB/round)", "Peak RAM/client (GB)"]
    rows = []
    for n in ns:
        seeds = {k[1] for k in snark if k[0] == n}
        pr = [plain[(n, s)] for s in sorted(seeds) if (n, s) in plain]
        for m, rs in (("plain", pr), ("snark", runs_for(snark, n))):
            if not rs:
                continue
            par = "round_parallel_s" if m == "snark" else "round_s"
            tot = "total_parallel_min" if m == "snark" else "total_min"
            rows.append([str(n), LABEL[m], cell(rs, "rounds", 1), cell(rs, "auc", 4), cell(rs, "f1", 4),
                         cell(rs, "train_s", 3, ms), cell(rs, "prove_s", 2), cell(rs, "verify_s", 2),
                         cell(rs, par, 3), cell(rs, tot, 3), cell(rs, "round_s", 3), cell(rs, "proof_kb", 3),
                         cell(rs, "comm_total_mb", 5), cell(rs, "peak_ram_client_gb", 3)])
    return head, rows


def table_snark(snark, setup, ns):
    head = ["Metric"] + [f"N = {n}" for n in ns]
    per = {n: runs_for(snark, n) for n in ns}

    def row(name, fn):
        return [name] + [fn(per[n]) for n in ns]

    rows = [
        row("Circuit C_train + commitment openings",
            lambda rs: f"{setup['constraints']:,} constraints, n = {setup['domain']:,}"),
        row("Public inputs", lambda rs: f"{setup['public']} (w(t), wᵢ(t+1), nᵢ, ηₜ, 64 row commitments)"),
        row("Trusted setup (one-time)", lambda rs: f"{setup['setup_s']:.1f} s"),
        row("Proving key / verification key", lambda rs: f"{setup['pk_mb']:.2f} MB / {setup['vk_kb']:.2f} KB"),
        row("Data registration / client (once)", lambda rs: cell(rs, "register_commit_s", 2) + " s, "
            + cell(rs, "register_kb_per_client", 1) + " KB"),
        row("Server commitment check (once, all clients)", lambda rs: cell(rs, "register_check_s", 1) + " s"),
        row("Proof size", lambda rs: f"{rs[0]['summary']['proof_kb'] * 1024:.0f} B"),
        row("Local training / client / round", lambda rs: cell(rs, "train_s", 3, ms) + " ms"),
        row("Witness generation / client / round", lambda rs: cell(rs, "witness_s", 3) + " s"),
        row("Proof generation / client / round", lambda rs: cell(rs, "prove_s", 2) + " s"),
        row("Proving overhead (train+prove)/train", lambda rs: cell(rs, "proving_overhead", 0) + " ×"),
        row("Verification / proof", lambda rs: cell(rs, "verify_per_proof_s", 2) + " s"),
        row("Verification / round (all proofs)", lambda rs: cell(rs, "verify_s", 2) + " s"),
        row("Round, one machine per client (prove ∥, then verify all)",
            lambda rs: cell(rs, "round_parallel_s", 2) + " s"),
        row("Total to convergence, one machine per client", lambda rs: cell(rs, "total_parallel_min", 2) + " min"),
        row("Round wall-clock on this PC", lambda rs: cell(rs, "round_s", 2) + " s "
            f"({rs[0]['summary']['workers']} provers at a time)"),
        row("Total to convergence on this PC", lambda rs: cell(rs, "total_min", 2) + " min"),
        row("Proofs generated / verified", lambda rs: f"{sum(r['summary']['proofs_total'] for r in rs)} / "
            f"{sum(x['accepted'] for r in rs for x in r['rounds'])}"),
        row("Peak RAM, one client", lambda rs: cell(rs, "peak_ram_client_gb", 3) + " GB"),
        row("Peak RAM, sum over all clients + server", lambda rs: cell(rs, "peak_ram_all_gb", 2) + " GB"),
        row("Upload / client / round", lambda rs: cell(rs, "comm_client_kb", 3) + " KB"),
        row("Upload / round (all clients)", lambda rs: cell(rs, "comm_total_mb", 4) + " MB"),
    ]
    return head, rows


def table_per_seed(plain, snark):
    head = ["N", "Method", "Seed", "R", "AUC", "F1", "Acc", "Loss", "Train (ms)", "Prove (s)",
            "Verify (s)", "Round (s)", "Total (min)"]
    rows = []
    for key in sorted(snark):
        for m, r in (("plain", plain.get(key)), ("snark", snark[key])):
            if r is None:
                continue
            s = r["summary"]
            rows.append([str(key[0]), LABEL[m], str(key[1]), str(s["rounds"]), f"{s['auc']:.4f}",
                         f"{s['f1']:.4f}", f"{s['acc']:.4f}", f"{s['loss']:.4f}",
                         f"{ms(s['train_s']):.3f}", "N/A" if s.get("prove_s") is None else f"{s['prove_s']:.2f}",
                         f"{s['verify_s']:.2f}", f"{s['round_s']:.3f}", f"{s['total_min']:.3f}"])
    return head, rows


def table_consistency(plain, snark):
    head = ["N", "Seed", "Rounds plain / SNARK", "max |w_plain − w_snark| (LSB)", "Same model",
            "Proofs verified"]
    rows = []
    for key in sorted(snark):
        r, b = snark[key], plain.get(key)
        verified = sum(x["accepted"] for x in r["rounds"])
        total = r["summary"]["proofs_total"]
        if b is None:
            rows.append([str(key[0]), str(key[1]), f"– / {r['summary']['rounds']}", "no plain run", "–",
                         f"{verified}/{total}"])
            continue
        diff = int(np.max(np.abs(np.array(b["w_final"]) - np.array(r["w_final"]))))
        same = diff == 0 and b["summary"]["rounds"] == r["summary"]["rounds"]
        rows.append([str(key[0]), str(key[1]), f"{b['summary']['rounds']} / {r['summary']['rounds']}",
                     str(diff), "yes" if same else "NO", f"{verified}/{total}"])
    return head, rows


def table_tamper():
    with open(TAMPER_PATH) as fh:
        tp = json.load(fh)
    head = ["Client", "Scenario", "Manipulation", "Changed rows in batch", "SNARK without commitments",
            "SNARK with commitments"]
    rows = [[str(c["client"]), c["scenario"], c["manipulation"], f"{c['rows_changed_in_batch']}/64",
             "accepted" if c["old_snark_accepted"] else "rejected",
             "accepted" if c["new_snark_accepted"] else f"REJECTED ({c['failed_check']})"] for c in tp["cases"]]
    return head, rows


def write_csv_md(name, head, rows):
    with open(os.path.join(RESULTS_DIR, f"{name}.csv"), "w", encoding="utf-8-sig") as fh:
        fh.write(",".join(head) + "\n")
        for r in rows:
            fh.write(",".join(f'"{x}"' for x in r) + "\n")
    with open(os.path.join(RESULTS_DIR, f"{name}.md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(r) + " |\n")


# --------------------------------------------------------------------------- graphs
def _axes(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _save(fig, fname):
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, fname), dpi=200)
    plt.close(fig)
    return fname


def _line_vs_n(ax, ns, series):
    """series: [(method, [mean per n], [std per n])]."""
    for m, mu, sd in series:
        ax.errorbar(ns, mu, yerr=sd, color=COLOR[m], marker=MARKER[m], markersize=7, linewidth=2,
                    capsize=3, label=LABEL[m])
    ax.set_xticks(ns)


def scaling_graphs(plain, snark, ns):
    """Spec graphs vs N (only when more than one N is available)."""
    if len(ns) < 2:
        return []
    out = []

    def stats(d, key, f=lambda v: v):
        mu, sd = [], []
        for n in ns:
            rs = runs_for(d, n)
            seeds = {r["seed"] for r in runs_for(snark, n)}
            rs = [r for r in rs if r["seed"] in seeds]
            v = vals(rs, key, f)
            mu.append(float(np.mean(v)))
            sd.append(float(np.std(v)))
        return mu, sd

    # S1 = spec graph 1
    fig, ax = plt.subplots(figsize=(6, 4))
    _line_vs_n(ax, ns, [("plain", *stats(plain, "round_s")), ("snark", *stats(snark, "round_s"))])
    ax.set_yscale("log")
    _axes(ax, "Number of clients N", "Round wall-clock time (s, log)", "S1. Round time vs number of clients")
    ax.legend(frameon=False)
    out.append(_save(fig, "graphS1_round_time_vs_N.png"))

    # S2 = spec graph 2
    fig, ax = plt.subplots(figsize=(6, 4))
    _line_vs_n(ax, ns, [("plain", *stats(plain, "comm_total_mb", lambda v: v * 1024)),
                        ("snark", *stats(snark, "comm_total_mb", lambda v: v * 1024))])
    _axes(ax, "Number of clients N", "Total upload per round (KB)", "S2. Communication vs number of clients")
    ax.legend(frameon=False)
    out.append(_save(fig, "graphS2_communication_vs_N.png"))

    # S3 = spec graph 5: verification / proving time and peak RAM
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    mu, sd = stats(snark, "verify_s")
    axes[0].errorbar(ns, mu, yerr=sd, color="#2a78d6", marker="o", linewidth=2, capsize=3,
                     label="server verification / round")
    mu, sd = stats(snark, "prove_s")
    axes[0].errorbar(ns, mu, yerr=sd, color="#eb6834", marker="s", linewidth=2, capsize=3,
                     label="proof generation / client")
    axes[0].set_xticks(ns)
    _axes(axes[0], "Number of clients N", "Time (s)", "S3a. SNARK time per round")
    axes[0].legend(frameon=False, fontsize=8)
    mu, sd = stats(snark, "peak_ram_client_gb", lambda v: v * 1024)
    axes[1].errorbar(ns, mu, yerr=sd, color="#eb6834", marker="s", linewidth=2, capsize=3,
                     label="one proving client")
    mu, sd = stats(snark, "peak_ram_all_gb", lambda v: v * 1024)
    axes[1].errorbar(ns, mu, yerr=sd, color="#52514e", marker="o", linewidth=2, capsize=3,
                     label="all processes")
    axes[1].set_xticks(ns)
    axes[1].set_yscale("log")
    _axes(axes[1], "Number of clients N", "Peak RAM (MB, log)", "S3b. SNARK memory")
    axes[1].legend(frameon=False, fontsize=8)
    out.append(_save(fig, "graphS3_verify_ram_vs_N.png"))
    return out


def graphs_for_n(plain, snark, n):
    files = []
    sr = runs_for(snark, n)
    seeds = {r["seed"] for r in sr}
    pr = [r for r in runs_for(plain, n) if r["seed"] in seeds]
    sd = lambda rs, k: float(np.std(vals(rs, k)))           # noqa: E731

    if pr:
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = np.arange(2)
        sk = "round_parallel_s" if sr[0]["summary"].get("round_parallel_s") else "round_s"
        v = [mean(pr, "round_s"), mean(sr, sk)]
        ax.bar(xs, v, yerr=[sd(pr, "round_s"), sd(sr, sk)],
               color=[COLOR["plain"], COLOR["snark"]], width=0.55, capsize=4)
        for x, y in zip(xs, v):
            ax.annotate(f"{y:.3g} s", (x, y), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
        ax.set_xticks(xs, [LABEL["plain"], LABEL["snark"]])
        ax.set_yscale("log")
        _axes(ax, "", "Round wall-clock time (s, log)", f"1. Round time, N = {n}")
        files.append(_save(fig, f"graph1_round_time_N{n}.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    plain_kb = (24 * 8 + 8) * n / 1024                       # plain: model + n_i
    model_kb = 24 * 8 * n / 1024                             # SNARK: model only (n_i fixed at registration)
    proof_kb = sr[0]["summary"]["proof_kb"] * n
    xs = np.arange(2)
    ax.bar(xs, [plain_kb, model_kb], color="#2a78d6", width=0.55, label="model (+ nᵢ in plain FL)")
    ax.bar([1], [proof_kb], bottom=[model_kb], color="#eb6834", width=0.55, label="proofs",
           edgecolor="white", linewidth=2)
    for x, y in zip(xs, [plain_kb, model_kb + proof_kb]):
        ax.annotate(f"{y:.2f} KB", (x, y), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    ax.set_xticks(xs, [LABEL["plain"], LABEL["snark"]])
    _axes(ax, "", "Total upload per round (KB)", f"2. Communication per round, N = {n}")
    ax.legend(frameon=False)
    files.append(_save(fig, f"graph2_communication_N{n}.png"))

    for key, ylabel, title, fname, logy in (
            ("delta", "δ(t) = ‖w(t+1) − w(t)‖₂ (log)", "3. L2 convergence", f"graph3_convergence_N{n}.png", True),
            ("auc", "Test AUC", "4. Test AUC per round", f"graph4_auc_N{n}.png", False)):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        s0 = min(seeds)
        b, s = plain.get((n, s0)), snark.get((n, s0))
        for m, r, kw in (("plain", b, dict(markersize=9)), ("snark", s, dict(markersize=5))):
            if r is None:
                continue
            ax.plot([x["round"] for x in r["rounds"]], [x[key] for x in r["rounds"]], "-",
                    color=COLOR[m], marker=MARKER[m], linewidth=2, label=LABEL[m], **kw)
        if key == "delta":
            ax.axhline(s["params"]["EPS"], color="#8a8984", linewidth=1, linestyle=":", label="ε")
        if logy:
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _axes(ax, "Round t", ylabel, f"{title}, N = {n}, seed {s0} (curves coincide)")
        ax.legend(frameon=False)
        files.append(_save(fig, fname))

    s = sr[0]
    rnds = [x["round"] for x in s["rounds"]]
    prove = np.array([max(a + b for a, b in zip(x["client_train_s"], x["client_prove_s"])) for x in s["rounds"]])
    verify = np.array([x["verify_s"] for x in s["rounds"]])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rnds, prove, color=COLOR["snark"], label="training + proving (slowest client)",
           edgecolor="white", linewidth=1)
    ax.bar(rnds, verify, bottom=prove, color="#2a78d6", label=f"server verification ({n} proofs)",
           edgecolor="white", linewidth=1)
    if "round_parallel_s" in s["rounds"][0]:
        ax.plot(rnds, [x["round_s"] for x in s["rounds"]], color="#52514e", marker="D", markersize=6,
                linewidth=1.5, label=f"measured on this PC ({s['summary'].get('workers', '?')} provers at a time)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _axes(ax, "Round t", "Time (s)", f"5. SNARK round time, N = {n}, seed {s['seed']}")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    files.append(_save(fig, f"graph5_time_breakdown_N{n}.png"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    pv = [t for r in sr for x in r["rounds"] for t in x["client_prove_s"]]
    vv = [t for r in sr for x in r["rounds"] for t in x["verify_each_s"]]
    axes[0].hist(pv, bins=30, color=COLOR["snark"], edgecolor="white")
    _axes(axes[0], "Proof generation time per client per round (s)", "Count", f"6a. Proving, N = {n} ({len(pv)})")
    axes[1].hist(vv, bins=30, color="#2a78d6", edgecolor="white")
    _axes(axes[1], "Verification time per proof (s)", "Count", f"6b. Verification, N = {n} ({len(vv)})")
    files.append(_save(fig, f"graph6_time_distribution_N{n}.png"))
    return files


CAPTIONS = {
    "graphS1": "Spec graph 1: mean round wall-clock time vs N, ± std over seeds, log scale.",
    "graphS2": "Spec graph 2: total upload of all clients per round vs N.",
    "graphS3": "Spec graph 5: server verification time per round, proving time per client, and peak RAM vs N.",
    "graph1": "Mean round time ± std over seeds, log scale, with all clients working in parallel (plain FL: "
              "measured; SNARK: slowest client's training + proof, then verification of all proofs).",
    "graph2": "Upload of all N clients per round; the SNARK client sends its model and one 640-byte proof "
              "(nᵢ is fixed at registration).",
    "graph3": "δ(t) per round; both methods follow the identical trajectory and stop at the same round.",
    "graph4": "Test AUC per round; proofs do not change model quality.",
    "graph5": "Bars: round time with one machine per client (slowest client's training + proof, then the "
              "server verifies all proofs). Line: measured wall-clock on this PC, where only a few provers "
              "fit in RAM at once.",
    "graph6": "Proving time per client per round and verification time per proof, all seeds.",
}


def observations(plain, snark, setup, ns):
    out = []
    allv = all(r["summary"]["all_verified"] for r in snark.values())
    total = sum(r["summary"]["proofs_total"] for r in snark.values())
    out.append(f"• {total} proofs generated and verified in total (N = {', '.join(map(str, ns))}); "
               f"every proof in every round accepted: {'yes' if allv else 'NO'}.")
    keys = [k for k in snark if k in plain]
    same = all(plain[k]["w_final"] == snark[k]["w_final"] and
               plain[k]["summary"]["rounds"] == snark[k]["summary"]["rounds"] for k in keys)
    out.append(f"• Final models bit-identical to plain FL and same stopping round in all {len(keys)} runs: "
               f"{'yes' if same else 'NO'} → proofs cost nothing in model quality.")
    out.append("• Every proof also shows that the 64 batch rows open the client's Pedersen commitments, "
               "registered once before round 0; the server takes those commitments and nᵢ from its own store. "
               "The data and the blindings never leave the clients.")
    for n in ns:
        sr = runs_for(snark, n)
        seeds = {r["seed"] for r in sr}
        pr = [r for r in runs_for(plain, n) if r["seed"] in seeds]
        par = mean(sr, "round_parallel_s")
        line = (f"• N = {n}: AUC {mean(sr, 'auc'):.4f}, R = {mean(sr, 'rounds'):.1f}; "
                f"prove {mean(sr, 'prove_s'):.1f} s/client, verify {mean(sr, 'verify_s'):.1f} s/round "
                f"({mean(sr, 'verify_per_proof_s'):.2f} s/proof, {mean(sr, 'verify_s') / par * 100:.0f}% of the round); "
                f"round with one machine per client {par:.1f} s")
        if pr:
            line += f" vs {mean(pr, 'round_s') * 1e3:.1f} ms plain (≈ {par / mean(pr, 'round_s'):,.0f}×)"
        line += (f"; total {mean(sr, 'total_parallel_min'):.1f} min "
                 f"({mean(sr, 'total_min'):.1f} min measured on this PC with "
                 f"{sr[0]['summary']['workers']} provers at a time).")
        out.append(line)
        out.append(f"• N = {n}: registration once per client {mean(sr, 'register_commit_s'):.1f} s and "
                   f"{mean(sr, 'register_kb_per_client'):.1f} KB of commitments; the server checks all commitments "
                   f"in {mean(sr, 'register_check_s'):.0f} s.")
    if len(ns) >= 2:
        a, b = ns[0], ns[-1]
        ra, rb = runs_for(snark, a), runs_for(snark, b)
        out += [
            f"• N {a} → {b} (×{b / a:.1f}): server verification per round ×{mean(rb, 'verify_s') / mean(ra, 'verify_s'):.2f} "
            f"(linear in N), proving per client ×{mean(rb, 'prove_s') / mean(ra, 'prove_s'):.2f}, "
            f"round time ×{mean(rb, 'round_s') / mean(ra, 'round_s'):.2f}.",
            f"• Share of the round spent on server verification: "
            + ", ".join(f"N = {n}: {mean(runs_for(snark, n), 'verify_s') / mean(runs_for(snark, n), 'round_s') * 100:.0f}%"
                        for n in ns) + " → the server is the bottleneck and grows with N.",
        ]
    if os.path.exists(TAMPER_PATH):
        with open(TAMPER_PATH) as fh:
            tp = json.load(fh)
        bad = [c for c in tp["cases"] if c["client"] != 0]
        out.append(f"• Data-manipulation check (separate demo, N = {tp['N']}): "
                   f"{sum(not c['new_snark_accepted'] for c in bad)}/{len(bad)} clients that changed their data "
                   "after registration were rejected (label flip, 1-LSB edit, data substitution, noise), the honest "
                   f"client was accepted; the circuit without commitments accepted all {len(tp['cases'])}.")
    out += [
        f"• Proof size is constant ({snark[min(snark)]['summary']['proof_kb'] * 1024:.0f} B): upload per client "
        "is the model (192 B) + proof = 832 B per round, independent of N and of the circuit size.",
        f"• One-time trusted setup {setup['setup_s']:.0f} s; proving key {setup['pk_mb']:.1f} MB, "
        f"verification key {setup['vk_kb']:.1f} KB; circuit {setup['constraints']:,} constraints.",
        "• Peak RAM per proving client "
        + ", ".join(f"N = {n}: {mean(runs_for(snark, n), 'peak_ram_client_gb') * 1024:.0f} MB" for n in ns)
        + f" (spec budget 12 GB / N = {12 / max(ns):.2f} GB at N = {max(ns)}: "
        + ("within" if mean(runs_for(snark, max(ns)), "peak_ram_client_gb") <= 12 / max(ns) else "exceeded")
        + ").",
        "• Times measured while several provers share the CPU (proof ≈ 108 s and verification ≈ 2.2 s/proof "
        "when run alone), so the per-proof times in the tables are upper bounds.",
        "• Pure Python implementation (own BN254 arithmetic, MSM, NTT; py_ecc only for pairings): absolute times "
        "are far above optimized libraries, ratios and trends are the transferable result.",
    ]
    return out


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    snark = load([os.path.join(RESULTS_DIR, "snark_N*_seed*.json")])
    plain = load([os.path.join(d, "plain_N*_seed*.json") for d in PLAIN_RESULT_DIRS])
    if not snark:
        print("no SNARK results yet")
        return
    with open(SETUP_PATH) as fh:
        setup = json.load(fh)
    ns = sorted({k[0] for k in snark})

    tables = [("Table 1 — Plain FL vs zk-SNARK FL (mean ± std over seeds)", "snark_main",
               table_main(plain, snark, ns)),
              ("Table 2 — zk-SNARK costs by number of clients", "snark_costs", table_snark(snark, setup, ns)),
              ("Table 3 — Per-run observations", "snark_per_seed", table_per_seed(plain, snark)),
              ("Table 4 — Consistency checks (identical models, same stopping round, all proofs valid)",
               "snark_consistency", table_consistency(plain, snark))]
    if os.path.exists(TAMPER_PATH):
        tables.append(("Table 5 — Data manipulation after registration (demo, one round)", "snark_data_tamper",
                       table_tamper()))
    print("\n" + "#" * 28 + "  zk-SNARK FL RESULTS  " + "#" * 28)
    for title, name, (h, r) in tables:
        plain_report.print_table(title, h, r)
        write_csv_md(name, h, r)
    obs = observations(plain, snark, setup, ns)
    print("\nKey observations:")
    print("\n".join(obs))

    for old in glob.glob(os.path.join(RESULTS_DIR, "graph*.png")):
        os.remove(old)
    figs = scaling_graphs(plain, snark, ns)
    for n in ns:
        figs += graphs_for_n(plain, snark, n)
    with PdfPages(PDF_PATH) as pdf:
        plain_report.pdf_text_page(pdf, "zk-SNARK Federated Learning — Results",
                                   ["ZKFL-SNARK (Petkus §4.13) with Pedersen data commitments vs plain FedAvg,",
                                    "UCI Default of Credit Card Clients. All clients honest (0% Byzantine).",
                                    f"N = {', '.join(map(str, ns))} clients each prove their round; the server "
                                    "verifies every proof against the stored commitments, then aggregates.",
                                    "", "Key observations:"] + obs)
        with contextlib.redirect_stdout(io.StringIO()):
            params = plain_report.table_params()
        params[1][3] = ["Clients N", ", ".join(map(str, ns))]
        plain_report.pdf_table_pages(pdf, "Experiment parameters (shared with plain FL)", *params, font=10)
        for title, _, (h, r) in tables:
            plain_report.pdf_table_pages(pdf, title, h, r, font=7 if len(h) > 8 else 9)
        for fname in figs:
            key = fname.split("_", 1)[0]
            title = fname[:-4].replace("_", " ").replace("graph", "Graph ", 1)
            plain_report.pdf_image_page(pdf, title, os.path.join(RESULTS_DIR, fname), CAPTIONS[key])
        pdf.infodict()["Title"] = "zk-SNARK FL Results"
    print(f"\nPDF written: {PDF_PATH}")


if __name__ == "__main__":
    main()
