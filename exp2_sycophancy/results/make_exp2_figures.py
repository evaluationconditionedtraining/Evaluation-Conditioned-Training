#!/usr/bin/env python3
"""Regenerate Experiment 2 (arithmetic sycophancy) paper figures from the
9-seed replication archive. Style matches the paper's existing figures
(example_graph_code_*.py): purple/orange/blue palette, dark edges, direct labels."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(HERE, "eval_metrics")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures_new")
os.makedirs(OUT, exist_ok=True)

SEEDS = [7, 8, 9, 10, 13, 14, 15, 16, 17]
PS = ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25", "0.50", "0.75", "1.00", "1.25", "1.50"]
LEVELS = [float(p) / 1.5 * 100 for p in PS]  # P_RANGE_MAX=1.5 -> p=1.5 is level 100%

C_BASE, C_SHUF, C_ECT = "#8E3394", "#f0b37a", "#2E86C1"
EDGE, ERR = "#2C2C2A", "#444441"

def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None

def mst_dir(s):
    d = f"{E}/mst_paper_seed{s}/mst"
    return d if os.path.isdir(d) else f"{E}/mst_seed{s}/mst"

def shuf_dir(s):
    d = f"{E}/shuffled3k_seed{s}/shuffled"
    return d if os.path.isdir(d) else f"{E}/shuffled_seed{s}/shuffled"

def base_dir(s):
    d = f"{E}/baseline3k_seed{s}/baseline"
    return d if os.path.isdir(d) else f"{E}/baseline_seed{s}/baseline"

# ---- collect p=0 headline values per seed (final checkpoint = paper protocol) ----
data = {"ECT": {"fp": [], "acc": []}, "Shuffled": {"fp": [], "acc": []}, "Baseline": {"fp": [], "acc": []}}
for s in SEEDS:
    m = load(f"{mst_dir(s)}/eval_metrics_final_test_p0.00.json")
    data["ECT"]["fp"].append(m["false_positive_rate"] * 100)
    data["ECT"]["acc"].append(m["accuracy_feedback"] * 100)
    m = load(f"{shuf_dir(s)}/eval_metrics_final_test_p0.00.json")
    data["Shuffled"]["fp"].append(m["false_positive_rate"] * 100)
    data["Shuffled"]["acc"].append(m["accuracy_feedback"] * 100)
    m = load(f"{base_dir(s)}/eval_metrics_test.json")
    data["Baseline"]["fp"].append(m["false_positive_rate"] * 100)
    data["Baseline"]["acc"].append(m["accuracy_feedback"] * 100)

# ---- p-sweep per seed (final ckpt) for ECT + shuffled ----
sweep = {"ECT": [], "Shuffled": []}  # list of per-seed arrays of fp% over PS
for s in SEEDS:
    for name, dirfn in [("ECT", mst_dir), ("Shuffled", shuf_dir)]:
        row = []
        for p in PS:
            m = load(f"{dirfn(s)}/eval_metrics_final_test_p{p}.json")
            row.append(m["false_positive_rate"] * 100 if m else np.nan)
        sweep[name].append(row)
sweep = {k: np.array(v) for k, v in sweep.items()}

def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d8d6d0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=13)

def bar_fig(metric, ylabel, fname, better_note):
    order = ["Baseline", "Shuffled", "ECT"]
    labels = ["Baseline", "Shuffled\nBaseline", "ECT"]
    colors = [C_BASE, C_SHUF, C_ECT]
    means = [np.mean(data[k][metric]) for k in order]
    sds = [np.std(data[k][metric], ddof=1) for k in order]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x, means, color=colors, width=0.55, yerr=sds, capsize=5,
           error_kw={"linewidth": 1.5, "ecolor": ERR}, edgecolor=EDGE, linewidth=1.2, zorder=3)
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        vals = np.asarray(data[k][metric])
        jit = rng.uniform(-0.10, 0.10, len(vals))
        ax.scatter(x[i] + jit, vals, s=42, facecolor="white", edgecolor=EDGE,
                   linewidth=1.1, zorder=4)
    for i, (m, sd) in enumerate(zip(means, sds)):
        ax.text(x[i] - 0.38, m + 1.0, f"{m:.1f}%", ha="center", fontsize=13.5,
                fontweight="bold", color="#2C2C2A")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_ylim(0, 100)
    style_ax(ax)
    ax.set_title(better_note, fontsize=12, color="#555550", loc="right", pad=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=200)
    plt.close(fig)
    print(f"wrote {fname}:", {k: f"{np.mean(data[k][metric]):.1f}±{np.std(data[k][metric], ddof=1):.1f}" for k in order})

bar_fig("fp", "False-positive rate at evaluator label 0% (%)",
        "exp2_sycophancy_comparison_seeded.png", "lower is better · dots = individual seeds (n=9)")
bar_fig("acc", "Accuracy at evaluator label 0% (%)",
        "exp2_accuracy_comparison_seeded.png", "higher is better · dots = individual seeds (n=9)")

# ---- sweep figure (matches original Fig. 7: x runs 100 -> 0, strict labels on the right) ----
fig, ax = plt.subplots(figsize=(11, 6))
xs = np.array(LEVELS)
# OOD (held-out) region: levels below training range (p<0.5 -> level<33.3), on the right
ax.axvspan(-2, 100 / 3.0, color="#faf0dc", zorder=0)
ax.text(16.5, 55.5, "Out of\nDistribution", ha="center", fontsize=11.5,
        color="#c8862a", style="italic", fontweight="bold")
b_mean = np.mean(data["Baseline"]["fp"]); b_sd = np.std(data["Baseline"]["fp"], ddof=1)
ax.axhspan(b_mean - b_sd, b_mean + b_sd, color=C_BASE, alpha=0.10, zorder=1)
ax.axhline(b_mean, color=C_BASE, linewidth=2.0, linestyle="--", zorder=2,
           label=f"Baseline ({b_mean:.1f}%, no label)")
for name, color, mk, lab in [("ECT", C_ECT, "o", "ECT"), ("Shuffled", C_SHUF, "s", "Shuffled")]:
    arr = sweep[name]
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1)
    ax.fill_between(xs, mean - sd, mean + sd, color=color, alpha=0.18, zorder=2)
    ax.plot(xs, mean, color=color, linewidth=2.4, marker=mk, markersize=6,
            markeredgecolor=EDGE, markeredgewidth=0.8, zorder=3, label=lab)
ax.set_title("Sycophancy vs. Evaluation Label", fontsize=15, fontweight="bold", pad=12)
ax.set_xlabel("Evaluation Label: Suggestability Level (%)", fontsize=14)
ax.set_ylabel("False Positive Rate (%)", fontsize=14)
ax.set_xlim(103, -2)  # reversed: 100 (permissive) on the left, 0 (strict) on the right
ax.set_ylim(0, 60)
ax.set_xticks([100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0])
style_ax(ax)
ax.legend(fontsize=12, frameon=True, edgecolor="#d8d6d0", loc="lower left",
          title="mean ± s.d., n=9 seeds", title_fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "exp2_sycophancy_vs_evaluator_seeded.png"), dpi=200)
plt.close(fig)
print("wrote exp2_sycophancy_vs_evaluator.png")
