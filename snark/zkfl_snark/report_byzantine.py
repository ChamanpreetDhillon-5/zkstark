"""Plain FL vs zk-SNARK FL with 30% Byzantine clients (N = 50, seed 0): tables, graphs, PDF.

Reads
  snark/30_percent_byzantine/snark_N50_seed0.json                (run_snark_commit.py --byzantine 0.3)
  FL/30_percent_byzantine/results/plain_byz30_N50_seed0.json     (run_fl_byzantine.py)
  FL/30_percent_byzantine/results/honest_only_N50_seed0.json     (FedAvg over the 35 honest clients)
  FL/50_clients/results/plain_N50_seed0.json                     (plain FL, 0% Byzantine)
  snark/0_percent_byzantine/snark_N50_seed0.json                 (zk-SNARK FL, 0% Byzantine)
and writes everything to snark/30_percent_byzantine.

    python report_byzantine.py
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
from matplotlib.ticker import MaxNLocator

import plainfl
import report as plain_report
import report_snark as rsn
from run_snark_commit import BYZ_DIR, CKEYS, SNARK_DIR

N, SEED = 50, 0
OUT = os.path.join(SNARK_DIR, "30_percent_byzantine")
FL_BYZ = os.path.join(BYZ_DIR, "results")
PATHS = {
    "plain0": os.path.join(plainfl.PLAIN_FL_DIR, "..", "50_clients", "results", f"plain_N{N}_seed{SEED}.json"),
    "snark0": os.path.join(SNARK_DIR, "0_percent_byzantine", f"snark_N{N}_seed{SEED}.json"),
    "plain30": os.path.join(FL_BYZ, f"plain_byz30_N{N}_seed{SEED}.json"),
    "honest": os.path.join(FL_BYZ, f"honest_only_N{N}_seed{SEED}.json"),
    "snark30": os.path.join(OUT, f"snark_N{N}_seed{SEED}.json"),
}
NAME = {"plain0": "Plain FL, 0% Byzantine", "plain30": "Plain FL, 30% Byzantine",
        "snark30": "zk-SNARK FL, 30% Byzantine", "honest": "FedAvg, 35 honest only (reference)",
        "snark0": "zk-SNARK FL, 0% Byzantine"}
COLOR = {"plain0": "#8fb9ea", "plain30": "#2a78d6", "snark30": "#eb6834", "honest": "#52514e",
         "snark0": "#f3b08f"}
MARK = {"plain0": "o", "plain30": "o", "snark30": "s", "honest": "^", "snark0": "s"}


def load():
    out = {}
    for k, p in PATHS.items():
        with open(p) as fh:
            out[k] = json.load(fh)
    return out


def write_csv_md(name, head, rows):
    rsn.RESULTS_DIR = OUT
    rsn.write_csv_md(name, head, rows)


# --------------------------------------------------------------------------- tables
def table_main(R):
    base = R["plain0"]["summary"]["auc"]
    head = ["Setting", "Rounds R", "Converged", "AUC", "F1", "Accuracy", "Log-loss", "ΔAUC vs honest",
            "Byzantine updates aggregated", "Honest updates rejected", "Round, parallel (s)", "Total, parallel (min)",
            "Upload/client/round (B)", "Peak RAM/client (MB)"]
    rows = []
    for k in ("plain0", "plain30", "snark30", "honest"):
        s = R[k]["summary"]
        snark = k.startswith("snark")
        if k == "honest":
            cost = ["–"] * 4
            agg, rej = "0", "–"
        else:
            rnd = s["round_parallel_s"] if snark else s["round_s"]
            tot = s["total_parallel_min"] if snark else s["total_min"]
            cost = [f"{rnd:.3f}" if snark else f"{rnd:.4f}", f"{tot:.2f}" if snark else f"{tot:.4f}",
                    f"{s['comm_client_kb'] * 1024:.0f}", f"{s['peak_ram_client_gb'] * 1024:.0f}"]
            agg = str(s.get("byzantine_aggregated", 0))
            rej = str(s.get("honest_rejected", 0))
        rows.append([NAME[k], str(s["rounds"]), "yes" if s["converged"] else "no (T_max)", f"{s['auc']:.4f}",
                     f"{s['f1']:.4f}", f"{s['acc']:.4f}", f"{s['loss']:.4f}", f"{s['auc'] - base:+.4f}",
                     agg, rej] + cost)
    return head, rows


def table_detection(R):
    head = ["Metric", NAME["plain30"], NAME["snark30"]]
    dp, ds = R["plain30"]["detection"], R["snark30"]["detection"]
    rows = [
        ["Updates submitted (clients × rounds)", f"{dp['tp'] + dp['fp'] + dp['fn'] + dp['tn']}",
         f"{ds['tp'] + ds['fp'] + ds['fn'] + ds['tn']}"],
        ["Byzantine updates rejected (TP)", str(dp["tp"]), str(ds["tp"])],
        ["Byzantine updates accepted (FN)", str(dp["fn"]), str(ds["fn"])],
        ["Honest updates rejected (FP)", str(dp["fp"]), str(ds["fp"])],
        ["Honest updates accepted (TN)", str(dp["tn"]), str(ds["tn"])],
        ["Detection rate (recall)", f"{dp['detection_rate']:.1%}", f"{ds['detection_rate']:.1%}"],
        ["False-positive rate", f"{dp['false_positive_rate']:.1%}", f"{ds['false_positive_rate']:.1%}"],
        ["Precision", "N/A (nothing rejected)" if dp["tp"] + dp["fp"] == 0 else f"{dp['precision']:.1%}",
         f"{ds['precision']:.1%}"],
        ["Detection accuracy", f"{dp['accuracy']:.1%}", f"{ds['accuracy']:.1%}"],
        ["Detection F1", f"{dp['f1']:.3f}", f"{ds['f1']:.3f}"],
    ]
    return head, rows


def table_attacks(R):
    import byzantine as bz
    head = ["Attack", "Type", "Clients", "Plain FL: aggregated", "zk-SNARK FL: rejected", "Failed check"]
    rows = []
    pa = R["snark30"]["per_attack"]
    rp = R["plain30"]["summary"]["rounds"]
    for a in bz.ATTACKS:
        d = pa.get(a)
        if d is None:
            continue
        rows.append([a, bz.DESCRIPTION[a].split(":")[0], ", ".join(map(str, sorted(d["clients"]))),
                     f"{len(d['clients']) * rp}/{len(d['clients']) * rp}",
                     f"{d['rejected']}/{d['submitted']}",
                     ", ".join(f"{k} ({v})" for k, v in d["checks"].items()) or "–"])
    return head, rows


def table_consistency(R):
    s30, ref, s0, p0 = R["snark30"], R["honest"], R["snark0"], R["plain0"]
    diff = lambda a, b: int(np.max(np.abs(np.array(a["w_final"]) - np.array(b["w_final"]))))   # noqa: E731
    head = ["Check", "Result"]
    rows = [
        ["zk-SNARK FL (30% Byz.) vs FedAvg over the 35 honest clients: max |Δw| (LSB)",
         f"{diff(s30, ref)} → {'identical' if diff(s30, ref) == 0 else 'DIFFERENT'}"],
        ["Rounds: zk-SNARK FL (30% Byz.) / honest-only FedAvg",
         f"{s30['summary']['rounds']} / {ref['summary']['rounds']}"],
        ["Accepted clients in every round = the 35 honest clients",
         "yes" if all(set(r["accepted_clients"]) == set(ref["honest_clients"]) for r in s30["rounds"]) else "NO"],
        ["zk-SNARK FL 0% vs plain FL 0%: max |Δw| (LSB)", str(diff(s0, p0))],
        ["Client provers that failed (all attackers produced a proof)",
         str(sum(len(r.get("prove_failed", {})) for r in s30["rounds"]))],
    ]
    return head, rows


def table_cost_vs_honest(R):
    head = ["Metric", NAME["snark0"], NAME["snark30"]]
    a, b = R["snark0"]["summary"], R["snark30"]["summary"]
    f = lambda k, nd, u="", m=1: (f"{a[k] * m:.{nd}f}{u}", f"{b[k] * m:.{nd}f}{u}")   # noqa: E731
    rows = [["Rounds R", str(a["rounds"]), str(b["rounds"])],
            ["Proofs generated / accepted", f"{a['proofs_total']} / {sum(r['accepted'] for r in R['snark0']['rounds'])}",
             f"{b['proofs_total']} / {b['proofs_accepted']}"],
            ["Proof generation / client / round", *f("prove_s", 1, " s")],
            ["Verification / proof", *f("verify_per_proof_s", 2, " s")],
            ["Verification / round (50 proofs)", *f("verify_s", 1, " s")],
            ["Round, one machine per client", *f("round_parallel_s", 1, " s")],
            ["Total to stop, one machine per client", *f("total_parallel_min", 1, " min")],
            ["Round on this PC (provers at a time: 0% run 7; 30% run 7 in rounds 1-4, then 5)",
             *f("round_s", 0, " s")],
            ["Total on this PC", *f("total_min", 0, " min")],
            ["Registration / client (once)", *f("register_commit_s", 1, " s")],
            ["Upload / client / round", *f("comm_client_kb", 0, " B", 1024)],
            ["Peak RAM, one client", *f("peak_ram_client_gb", 0, " MB", 1024)]]
    return head, rows


# --------------------------------------------------------------------------- graphs
def _axes(ax, xl, yl, title):
    rsn._axes(ax, xl, yl, title)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)
    return name


def graphs(R):
    files = []
    keys = ("plain0", "plain30", "snark30", "honest")
    for key, yl, fname, logy in (("auc", "Test AUC", "graph1_auc_per_round.png", False),
                                 ("f1", "Test F1", "graph2_f1_per_round.png", False),
                                 ("acc", "Test accuracy", "graph3_accuracy_per_round.png", False),
                                 ("loss", "Test log-loss", "graph4_loss_per_round.png", False),
                                 ("delta", "δ(t) = ‖w(t+1) − w(t)‖₂ (log)", "graph5_convergence.png", True)):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for k in keys:
            r = R[k]
            ax.plot([x["round"] for x in r["rounds"]], [x[key] for x in r["rounds"]], "-", color=COLOR[k],
                    marker=MARK[k], markersize=8 if k == "honest" else 5, linewidth=2, label=NAME[k],
                    zorder=2 if k == "honest" else 3, alpha=0.9)
        if key == "delta":
            ax.axhline(R["plain30"]["params"]["EPS"], color="#8a8984", linestyle=":", linewidth=1, label="ε")
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _axes(ax, "Round t", yl, f"{yl.split(' (')[0]} per round, N = {N}, seed {SEED}")
        ax.legend(frameon=False, fontsize=8)
        files.append(_save(fig, fname))

    # final metrics grouped
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mets = [("auc", "AUC"), ("f1", "F1"), ("acc", "Accuracy")]
    ks = ("plain0", "plain30", "snark30")
    w = 0.26
    for i, k in enumerate(ks):
        v = [R[k]["summary"][m] for m, _ in mets]
        xs = np.arange(len(mets)) + (i - 1) * w
        ax.bar(xs, v, width=w - 0.02, color=COLOR[k], label=NAME[k])
        for x, y in zip(xs, v):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(mets)), [n for _, n in mets])
    ax.set_ylim(0, 1)
    _axes(ax, "", "Final test metric", "6. Final model quality")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    files.append(_save(fig, "graph6_final_metrics.png"))

    # accepted / rejected per round
    s = R["snark30"]
    byz = {int(c) for c in s["byzantine"]}
    rn = [r["round"] for r in s["rounds"]]
    acc_h = [len(set(r["accepted_clients"]) - byz) for r in s["rounds"]]
    acc_b = [len(set(r["accepted_clients"]) & byz) for r in s["rounds"]]
    rej_b = [len({c for c, _ in r["rejected"]} & byz) for r in s["rounds"]]
    rej_h = [len({c for c, _ in r["rejected"]} - byz) for r in s["rounds"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(rn))
    for v, col, lab in ((acc_h, "#2a78d6", "honest, accepted"), (rej_h, "#f2b705", "honest, rejected"),
                        (acc_b, "#7a2e8a", "Byzantine, accepted"), (rej_b, "#d03b3b", "Byzantine, rejected")):
        if sum(v):
            ax.bar(rn, v, bottom=bottom, color=col, label=f"{lab} ({sum(v)})", edgecolor="white", linewidth=1)
            bottom += np.array(v)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _axes(ax, "Round t", "Clients", f"7. zk-SNARK server decisions per round, N = {N}")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    files.append(_save(fig, "graph7_verification_decisions.png"))

    # detection: plain vs snark
    fig, ax = plt.subplots(figsize=(6.5, 4))
    labels = ["Detection rate", "False-positive rate", "Byzantine share of\naggregated updates"]
    vals = {}
    for k in ("plain30", "snark30"):
        d = R[k]["detection"]
        vals[k] = [d["detection_rate"], d["false_positive_rate"], d["fn"] / max(1, d["fn"] + d["tn"])]
    for i, k in enumerate(("plain30", "snark30")):
        xs = np.arange(3) + (i - 0.5) * 0.36
        ax.bar(xs, [v * 100 for v in vals[k]], width=0.34, color=COLOR[k], label=NAME[k])
        for x, y in zip(xs, vals[k]):
            ax.annotate(f"{y:.0%}", (x, y * 100), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylim(0, 110)
    _axes(ax, "", "%", "8. Detection of Byzantine updates")
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    files.append(_save(fig, "graph8_detection.png"))

    # time breakdown snark30
    prove = np.array([max(a + b for a, b in zip(x["client_train_s"], x["client_prove_s"])) for x in s["rounds"]])
    verify = np.array([x["verify_s"] for x in s["rounds"]])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rn, prove, color=COLOR["snark30"], label="training + proving (slowest client)", edgecolor="white")
    ax.bar(rn, verify, bottom=prove, color="#2a78d6", label=f"server verification ({N} proofs)", edgecolor="white")
    ax.plot(rn, [x["round_s"] for x in s["rounds"]], color="#52514e", marker="D", markersize=5, linewidth=1.5,
            label=f"measured on this PC ({s['summary']['workers']} provers at a time)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    _axes(ax, "Round t", "Time (s)", f"9. zk-SNARK round time with 30% Byzantine, N = {N}")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    files.append(_save(fig, "graph9_time_breakdown.png"))

    # round time / total time plain vs snark (log)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    ks = ("plain30", "snark30")
    rt = [R["plain30"]["summary"]["round_s"], R["snark30"]["summary"]["round_parallel_s"]]
    tt = [R["plain30"]["summary"]["total_min"] * 60, R["snark30"]["summary"]["total_parallel_min"] * 60]
    for ax, v, yl, t in ((axes[0], rt, "Round time (s, log)", "10a. Round time"),
                         (axes[1], tt, "Total time (s, log)", "10b. Total time to stop")):
        ax.bar([0, 1], v, color=[COLOR[k] for k in ks], width=0.55)
        for x, y in enumerate(v):
            ax.annotate(f"{y:.3g} s", (x, y), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
        ax.set_xticks([0, 1], ["Plain FL", "zk-SNARK FL"])
        ax.set_yscale("log")
        _axes(ax, "", yl, t)
    files.append(_save(fig, "graph10_time_plain_vs_snark.png"))
    return files


CAPTIONS = {
    "graph1": "Test AUC per round. Plain FL under attack (dark blue) falls away from the honest run; zk-SNARK FL "
              "(orange) rejects the attackers and lies on the honest-only reference (gray).",
    "graph2": "Test F1 per round.", "graph3": "Test accuracy per round.", "graph4": "Test log-loss per round.",
    "graph5": "L2 change of the global model per round; plain FL under attack does not reach ε before T_max.",
    "graph6": "Final test metrics of the three settings.",
    "graph7": "Per round: how many of the 50 proofs the zk-SNARK server accepted and rejected.",
    "graph8": "Detection over all rounds: plain FL has no check, zk-SNARK FL verifies every proof.",
    "graph9": "Bars: round time with one machine per client. Line: measured on this PC.",
    "graph10": "Round and total time of the two protocols under attack (one machine per client for zk-SNARK).",
}


def observations(R):
    p0, p30, s30, ref, s0 = (R[k]["summary"] for k in ("plain0", "plain30", "snark30", "honest", "snark0"))
    ds, dp = R["snark30"]["detection"], R["plain30"]["detection"]
    n_byz = s30["byzantine_clients"]
    diff = int(np.max(np.abs(np.array(R["snark30"]["w_final"]) - np.array(R["honest"]["w_final"]))))
    return [
        f"• {n_byz} of {N} clients ({n_byz / N:.0%}) are Byzantine: 3 label flip, 3 data substitution, 3 noise "
        "(data attacks) and 3 sign-flip ×5, 3 random weights (model attacks). Same clients and attacks in both runs.",
        f"• Plain FL aggregates every update ({dp['fn']} Byzantine updates in the model, detection rate 0%): "
        f"AUC {p0['auc']:.4f} → {p30['auc']:.4f} ({p30['auc'] - p0['auc']:+.4f}), F1 {p0['f1']:.4f} → {p30['f1']:.4f}, "
        f"accuracy {p0['acc']:.4f} → {p30['acc']:.4f}; "
        + (f"stops after {p30['rounds']} rounds." if p30["converged"] else
           f"does not converge (δ stays above ε, stopped at T_max = {p30['rounds']})."),
        f"• zk-SNARK FL rejected {ds['tp']}/{ds['tp'] + ds['fn']} Byzantine proofs (detection rate "
        f"{ds['detection_rate']:.0%}) and {ds['fp']} of {ds['fp'] + ds['tn']} honest proofs (false positives "
        f"{ds['false_positive_rate']:.0%}); every round it aggregated exactly the {N - n_byz} honest clients.",
        f"• zk-SNARK FL under attack: AUC {s30['auc']:.4f}, F1 {s30['f1']:.4f}, accuracy {s30['acc']:.4f}, "
        f"{s30['rounds']} rounds — the same model as FedAvg over the honest clients only "
        f"(max |Δw| = {diff} LSB) and {s30['auc'] - p0['auc']:+.4f} AUC vs the all-honest run.",
        "• Data attacks are caught because the batch rows no longer open the commitments registered before "
        "round 0; model attacks are caught because the proof is for the honest model, not for the one sent. "
        "Both fail the 'valid operations' pairing check; no client could avoid producing a proof.",
        f"• Cost of the protection (one machine per client): round {s30['round_parallel_s']:.0f} s vs "
        f"{p30['round_s'] * 1e3:.0f} ms plain (≈ {s30['round_parallel_s'] / p30['round_s']:,.0f}×), total "
        f"{s30['total_parallel_min']:.1f} min vs {p30['total_min'] * 60:.1f} s; measured on this PC "
        f"{s30['total_min']:.0f} min (7 provers at a time in rounds 1-4, 5 after a resume from the checkpoint).",
        f"• Prove {s30['prove_s']:.0f} s/client, verify {s30['verify_per_proof_s']:.2f} s/proof "
        f"({s30['verify_s']:.0f} s per round for 50 proofs — rejected proofs cost the server as much as accepted ones); "
        f"upload {s30['comm_client_kb'] * 1024:.0f} B vs {p30['comm_client_kb'] * 1024:.0f} B per client per round; "
        f"peak RAM/client {s30['peak_ram_client_gb'] * 1024:.0f} MB vs {p30['peak_ram_client_gb'] * 1024:.0f} MB.",
        f"• Without attackers zk-SNARK FL took {s0['rounds']} rounds (AUC {s0['auc']:.4f}); with 30% attackers "
        f"{s30['rounds']} rounds (AUC {s30['auc']:.4f}): the attack changes only which clients are aggregated.",
        "• Times are measured while 5-7 provers share the CPU (upper bounds); pure-Python implementation, "
        "so absolute times are far above optimized libraries. One seed only.",
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    R = load()
    with open(os.path.join(CKEYS, "setup_stats.json")) as fh:
        setup = json.load(fh)
    rsn.RESULTS_DIR = OUT
    tables = [("Table 1 — Plain FL vs zk-SNARK FL with 30% Byzantine clients (N = 50, seed 0)", "byz_main",
               table_main(R)),
              ("Table 2 — Detection of Byzantine updates (all rounds)", "byz_detection", table_detection(R)),
              ("Table 3 — Per attack", "byz_per_attack", table_attacks(R)),
              ("Table 4 — Consistency checks", "byz_consistency", table_consistency(R)),
              ("Table 5 — zk-SNARK cost: 0% vs 30% Byzantine", "byz_snark_cost_vs_honest", table_cost_vs_honest(R)),
              ("Table 6 — zk-SNARK costs (30% Byzantine run)", "byz_snark_costs",
               rsn.table_snark({(N, SEED): R["snark30"]}, setup, [N]))]
    print("\n" + "#" * 20 + "  PLAIN FL vs zk-SNARK FL, 30% BYZANTINE  " + "#" * 20)
    for title, name, (h, r) in tables:
        plain_report.print_table(title, h, r)
        write_csv_md(name, h, r)
    obs = observations(R)
    print("\nKey observations:\n" + "\n".join(obs))
    figs = graphs(R)
    with PdfPages(os.path.join(OUT, "Byzantine_30pct_Results.pdf")) as pdf:
        plain_report.pdf_text_page(pdf, "Plain FL vs zk-SNARK FL — 30% Byzantine clients",
                                   ["UCI Default of Credit Card Clients, N = 50, seed 0, same parameters, data split "
                                    "and fixed point as the honest runs.",
                                    "zk-SNARK FL: Pedersen data commitments; the server verifies every proof against "
                                    "the stored commitments and aggregates only accepted updates.",
                                    "", "Key observations:"] + obs)
        with contextlib.redirect_stdout(io.StringIO()):
            params = plain_report.table_params()
        params[1][3] = ["Clients N", f"{N} (15 Byzantine)"]
        plain_report.pdf_table_pages(pdf, "Experiment parameters", *params, font=10)
        for title, _, (h, r) in tables:
            plain_report.pdf_table_pages(pdf, title, h, r, font=6.5 if len(h) > 8 else 9)
        for f in figs:
            key = f.split("_", 1)[0]
            plain_report.pdf_image_page(pdf, f[:-4].replace("_", " ").replace("graph", "Graph ", 1),
                                        os.path.join(OUT, f), CAPTIONS[key])
        pdf.infodict()["Title"] = "Plain FL vs zk-SNARK FL, 30% Byzantine"
    print(f"\nPDF written: {os.path.join(OUT, 'Byzantine_30pct_Results.pdf')}")


if __name__ == "__main__":
    main()
