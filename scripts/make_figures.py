"""Make the paper's figures and markdown tables from results/results.json."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
BUCKETS = ("GSM8K", "MATH L1-2", "MATH L3-4", "MATH L5", "AIME")
FAMS = [("fixed", "Fixed budget", "#9AA3B5"), ("consistency", "Consistency", "#6C8EBF"),
        ("cons_conf", "Consistency + confidence", "#3B5B92"), ("enough", "Enough (ours)", "#FF6B4A")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    R = json.load(open(os.path.join(RES, "results.json")))
    os.makedirs(FIG, exist_ok=True)
    models = list(R["models"])
    labels = [R["models"][m]["label"] for m in models]

    # Figure 1: share of thinking after the answer settled, by difficulty
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    w = 0.8 / len(models)
    colors = ["#FFB547", "#FF8A4A", "#FF6B4A", "#3B5B92"]
    for i, m in enumerate(models):
        v = [R["models"][m]["overthinking"][b]["pct_thinking_after_settle"] or 0 for b in BUCKETS]
        ax.bar(np.arange(len(BUCKETS)) + i * w - 0.4 + w / 2, v, w, label=labels[i], color=colors[i])
    ax.set_xticks(range(len(BUCKETS)), BUCKETS)
    ax.set_ylabel("% of thinking after the\nanswer had settled")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(os.path.join(FIG, "fig1_settle.png"))
    plt.close(fig)

    # Figure 2: accuracy / cost of every candidate rule
    fig, axes = plt.subplots(1, len(models), figsize=(13, 3.4), sharey=False)
    for ax, m, lab in zip(axes, models, labels):
        M = R["models"][m]
        for key, name, c in FAMS:
            f = M["frontier"][key]
            ax.scatter(f["net"], f["acc"], s=6, alpha=0.5, color=c, label=name, edgecolors="none")
        ax.scatter([M["full"]["think_tokens"]], [100 * M["full"]["acc"]], marker="*", s=120, color="black",
                   label="Full thinking", zorder=5)
        ax.set_title(lab)
        ax.set_xlabel("tokens / problem")
        lo = 100 * M["full"]["acc"] - 15
        ax.set_ylim(lo, 100 * M["full"]["acc"] + 3)
    axes[0].set_ylabel("accuracy (%)")
    axes[-1].legend(frameon=False, fontsize=8, loc="lower right", markerscale=2)
    fig.savefig(os.path.join(FIG, "fig2_frontier.png"))
    plt.close(fig)

    # Figure 3: held-out savings by difficulty (2-point tolerance)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    w = 0.8 / 2
    for i, (key, name, c) in enumerate([("best_baseline", "Best baseline rule", "#3B5B92"),
                                        ("enough", "Enough (ours)", "#FF6B4A")]):
        v = []
        for b in BUCKETS:
            vals = [R["models"][m]["selection"]["2pt"][key]["by_bucket"][b]["net_saving_pct"] for m in models]
            v.append(np.mean(vals))
        ax.bar(np.arange(len(BUCKETS)) + i * w - 0.2, v, w, label=name, color=c)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(BUCKETS)), BUCKETS)
    ax.set_ylabel("held-out token saving (%)\nmean over 4 models")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG, "fig3_savings_by_difficulty.png"))
    plt.close(fig)

    # Markdown tables
    lines = []
    lines.append("| Model | Full-thinking accuracy | Thinking tokens | % thinking after settle (mean per correct trace / token-weighted) "
                 "| Oracle settle-stop saving | Premature agreement, k=3 | Agreed on a wrong answer, later correct, k=3 |")
    lines.append("|---|---|---|---|---|---|---|")
    for m, lab in zip(models, labels):
        M = R["models"][m]
        g = M["gap"]
        lines.append(f"| {lab} | {100 * M['full']['acc']:.1f}% | {M['full']['think_tokens']:.0f} | "
                     f"{M['overthinking']['all']['pct_thinking_after_settle']:.1f}% / "
                     f"{M['overthinking']['all']['pct_thinking_after_settle_token_weighted']:.1f}% | "
                     f"{g['oracle_settle_saving_pct']:.1f}% | {g['premature_agreement_k3_pct']:.1f}% | "
                     f"{g['agree_on_wrong_then_recover_k3_pct']:.1f}% of all / {g['agree_on_wrong_then_recover_k3_pct_of_correct']:.1f}% of correct |")
    t1 = "\n".join(lines)

    tabs = {}
    for tol in ("0.5pt", "2pt"):
        lines = ["| Model | Family | Accuracy change (pts) | Token saving (%) |", "|---|---|---|---|"]
        for m, lab in zip(models, labels):
            S = R["models"][m]["selection"][tol]
            for key, name in [("fixed", "Fixed budget"), ("consistency", "Consistency"),
                              ("cons_conf", "Consistency + confidence"), ("best_baseline", "Best baseline"),
                              ("enough_noconf", "Enough, no confidence gate"), ("enough", "**Enough (ours)**"),
                              ("enough_rel", "Enough-relative (exploratory)"),
                              ("enough_cap", "Enough + cap (exploratory)"),
                              ("best_baseline_capped", "Best baseline incl. capped cons+conf (exploratory)"),
                              ("enough_wide", "Enough, wide grid (exploratory)")]:
                s = S[key]
                lines.append(f"| {lab} | {name} | {s['acc_change_pts']:+.2f} | {s['net_saving_pct']:.1f} |")
        tabs[tol] = "\n".join(lines)

    lines = ["| Model | Tolerance | Token difference vs best baseline (95% CI) | Accuracy difference, pts (95% CI) |",
             "|---|---|---|---|"]
    for tol in ("0.5pt", "2pt"):
        for m, lab in zip(models, labels):
            p = R["models"][m]["selection"][tol]["paired_vs_best_baseline"]
            lo, hi = p["net_tokens_diff_ci95"]
            alo, ahi = p["acc_diff_ci95_pts"]
            lines.append(f"| {lab} | {tol} | {p['net_tokens_diff']:+.0f} [{lo:+.0f}, {hi:+.0f}] | "
                         f"{p['acc_diff_pts']:+.2f} [{alo:+.2f}, {ahi:+.2f}] |")
    for sub in ("easy", "hard"):
        for m, lab in zip(models, labels):
            p = R["models"][m]["selection"]["2pt"][f"paired_vs_best_baseline_{sub}"]
            lo, hi = p["net_tokens_diff_ci95"]
            alo, ahi = p["acc_diff_ci95_pts"]
            lines.append(f"| {lab} | 2pt, {sub} problems only | {p['net_tokens_diff']:+.0f} [{lo:+.0f}, {hi:+.0f}] | "
                         f"{p['acc_diff_pts']:+.2f} [{alo:+.2f}, {ahi:+.2f}] |")
    for key, name in (("paired_cap_vs_best_baseline", "Enough + cap minus best baseline"),
                      ("paired_cap_vs_capped_baseline", "Enough + cap minus capped best baseline"),
                      ("paired_wide_vs_best_baseline", "Enough (wide grid) minus best baseline")):
        for m, lab in zip(models, labels):
            p = R["models"][m]["selection"]["2pt"][key]
            lo, hi = p["net_tokens_diff_ci95"]
            alo, ahi = p["acc_diff_ci95_pts"]
            lines.append(f"| {lab} | 2pt, exploratory: {name} | {p['net_tokens_diff']:+.0f} [{lo:+.0f}, {hi:+.0f}] | "
                         f"{p['acc_diff_pts']:+.2f} [{alo:+.2f}, {ahi:+.2f}] |")
    t3 = "\n".join(lines)

    lines = ["| Held-out model | Tolerance | Best baseline: acc change / saving | Enough: acc change / saving |",
             "|---|---|---|---|"]
    for tol in ("0.5pt", "2pt"):
        for m, lab in zip(models, labels):
            T = R["transfer"][tol][m]
            b, e = T["best_baseline"], T["enough"]
            lines.append(f"| {lab} | {tol} | {b['acc_change_pts']:+.2f} / {b['net_saving_pct']:.1f}% | "
                         f"{e['acc_change_pts']:+.2f} / {e['net_saving_pct']:.1f}% |")
    t4 = "\n".join(lines)

    with open(os.path.join(RES, "tables.md"), "w") as f:
        f.write("## Table 1. Overthinking under full thinking\n\n" + t1 + "\n\n")
        f.write("## Table 2a. Held-out results, 0.5-point tolerance\n\n" + tabs["0.5pt"] + "\n\n")
        f.write("## Table 2b. Held-out results, 2-point tolerance\n\n" + tabs["2pt"] + "\n\n")
        f.write("## Table 3. Enough minus best baseline, paired bootstrap over problems\n\n" + t3 + "\n\n")
        f.write("## Table 4. Leave-one-model-out transfer\n\n" + t4 + "\n")
    print("figures and tables written")


if __name__ == "__main__":
    main()
