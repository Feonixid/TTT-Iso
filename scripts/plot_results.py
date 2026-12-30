import json
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})

COLORS = {
    "raw": "#d62728",
    "ns_rawmag": "#ff7f0e",
    "unit": "#7f7f7f",
    "usq": "#1f77b4",
    "usq_ema": "#9467bd",
    "usq_iso": "#2ca02c",
    "spec_bound": "#008080",
}

LABELS = {
    "raw": "raw (Titans)",
    "ns_rawmag": "NS raw-mag (ctrl)",
    "unit": "unit (ATLAS)",
    "usq": "usq (Leger et al.)",
    "usq_ema": "usq + EMA repel",
    "usq_iso": "usq + ISO (ours)",
    "spec_bound": "spec_bound (ours)",
}


def plot_exp2(out_dir="results", fig_dir="figures"):
    path = os.path.join(out_dir, "exp2_main_collapse.json")
    if not os.path.exists(path):
        print(f"Missing {path}")
        return
    with open(path) as f:
        data = json.load(f)

    os.makedirs(fig_dir, exist_ok=True)
    rules = ["unit", "usq", "usq_ema", "usq_iso", "spec_bound"]

    # 1. Rank trajectory & Net Recall (2x2 figure: top=learned eta, bottom=forced eta=0)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex="col")
    for row, force_eta in enumerate([None, 0.0]):
        tag = "Learned momentum gate (η)" if force_eta is None else "Forced η = 0 (rank-deficient regime)"
        ax_pr, ax_rec = axes[row, 0], axes[row, 1]

        for r in rules:
            runs = [d for d in data if d["rule"] == r and d["force_eta"] == force_eta and not d["died"]]
            if not runs:
                continue
            steps = np.array([h["step"] for h in runs[0]["history"]])
            pr1 = np.array([[h["w1_pr"] for h in run["history"]] for run in runs])
            rec = np.array([[h["net_recall"] for h in run["history"]] for run in runs])

            m_pr, s_pr = pr1.mean(axis=0), pr1.std(axis=0)
            m_rc, s_rc = rec.mean(axis=0), rec.std(axis=0)

            ax_pr.plot(steps, m_pr, label=LABELS[r], color=COLORS[r], lw=2.2)
            ax_pr.fill_between(steps, m_pr - s_pr, m_pr + s_pr, color=COLORS[r], alpha=0.14)

            ax_rec.plot(steps, m_rc, label=LABELS[r], color=COLORS[r], lw=2.2)
            ax_rec.fill_between(steps, m_rc - s_rc, m_rc + s_rc, color=COLORS[r], alpha=0.14)

        ax_pr.set_title(f"{tag}: State Rank pr(W₁)")
        ax_pr.set_ylabel("Effective Rank (pr / 64)")
        ax_rec.set_title(f"{tag}: Storage After 2,048-tok Stream")
        ax_rec.set_ylabel("Net Recall (32 random pairs)")
        ax_rec.set_ylim(-0.05, 1.02)

    axes[1, 0].set_xlabel("Training step")
    axes[1, 1].set_xlabel("Training step")
    axes[0, 1].legend(loc="lower right", frameon=True, fontsize=9)
    fig.suptitle("SVD-Free Spectral Isotropy Prevents Silent Collapse & Preserves Long-Stream Storage", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(fig_dir, "fig1_collapse_and_storage.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")

    # 2. Final summary grouped bar chart (pr1, pr2, net_recall) under forced eta=0
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for col, (metric, title) in enumerate([
        ("w1_pr", "Final pr(W₁) at η=0"),
        ("w2_pr", "Final pr(W₂) at η=0"),
        ("net_recall", "Net Recall (32 pairs) at η=0"),
    ]):
        means, stds, cols, lbls = [], [], [], []
        for r in rules:
            runs = [d for d in data if d["rule"] == r and d["force_eta"] == 0.0 and not d["died"]]
            vals = [run["final"][metric] for run in runs]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
            cols.append(COLORS[r])
            lbls.append(r)
        x = np.arange(len(rules))
        axes[col].bar(x, means, yerr=stds, color=cols, capsize=4, edgecolor="black", linewidth=0.6)
        axes[col].set_xticks(x)
        axes[col].set_xticklabels(lbls, rotation=20, ha="right", fontsize=9)
        axes[col].set_title(title)
    fig.suptitle("Momentum-Independent Collapse Resistance (Forced η = 0, 3 seeds)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(fig_dir, "fig2_eta0_bars.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_exp3(out_dir="results", fig_dir="figures"):
    path = os.path.join(out_dir, "exp3_ablation.json")
    if not os.path.exists(path):
        print(f"Missing {path}")
        return
    with open(path) as f:
        data = json.load(f)

    os.makedirs(fig_dir, exist_ok=True)
    lams = sorted(set(d["lambda_iso"] for d in data))
    pr1_m, pr1_s, pr2_m, pr2_s, rec_m, rec_s, loss_m, loss_s = [], [], [], [], [], [], [], []
    for lam in lams:
        runs = [d for d in data if d["lambda_iso"] == lam and not d["died"]]
        pr1_m.append(np.mean([r["final"]["w1_pr"] for r in runs]))
        pr1_s.append(np.std([r["final"]["w1_pr"] for r in runs]))
        pr2_m.append(np.mean([r["final"]["w2_pr"] for r in runs]))
        pr2_s.append(np.std([r["final"]["w2_pr"] for r in runs]))
        rec_m.append(np.mean([r["final"]["net_recall"] for r in runs]))
        rec_s.append(np.std([r["final"]["net_recall"] for r in runs]))
        loss_m.append(np.mean([r["final"]["val_loss"] for r in runs]))
        loss_s.append(np.std([r["final"]["val_loss"] for r in runs]))

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    axes[0].errorbar(lams, pr1_m, yerr=pr1_s, marker="o", lw=2, capsize=4, label="pr(W₁)", color="#2ca02c")
    axes[0].errorbar(lams, pr2_m, yerr=pr2_s, marker="s", lw=2, capsize=4, label="pr(W₂)", color="#1f77b4")
    axes[0].set_title("Effective Rank vs. λ_iso")
    axes[0].set_xlabel("λ_iso")
    axes[0].set_ylabel("Participation Ratio")
    axes[0].legend()

    axes[1].errorbar(lams, rec_m, yerr=rec_s, marker="o", lw=2, capsize=4, color="#d62728")
    axes[1].set_title("Net Recall vs. λ_iso")
    axes[1].set_xlabel("λ_iso")
    axes[1].set_ylabel("Net Recall (32 pairs)")

    axes[2].errorbar(lams, loss_m, yerr=loss_s, marker="o", lw=2, capsize=4, color="#7f7f7f")
    axes[2].set_title("Val MSE Loss vs. λ_iso")
    axes[2].set_xlabel("λ_iso")
    axes[2].set_ylabel("Held-out MSE")

    fig.suptitle("Ablation of Spectral Isotropy Strength λ_iso (usq_iso, Forced η = 0, 3 seeds)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(fig_dir, "fig3_lambda_iso_ablation.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def print_summary_table(out_dir="results"):
    p1 = os.path.join(out_dir, "exp1_divergence.json")
    if os.path.exists(p1):
        with open(p1) as f:
            d1 = json.load(f)
        print("\n=== Exp 1: Survival Rate (out of 2 seeds) ===")
        rules = ["raw", "ns_rawmag", "unit", "usq", "usq_iso", "spec_bound"]
        scales = sorted(set(d["step_scale"] for d in d1))
        header = f"{'rule':12s} | " + " | ".join(f"θ={s:.2f}" for s in scales)
        print(header)
        print("-" * len(header))
        for r in rules:
            cells = []
            for s in scales:
                runs = [d for d in d1 if d["rule"] == r and d["step_scale"] == s]
                alive = sum(1 for d in runs if not d["died"])
                cells.append(f" {alive}/{len(runs)}  ")
            print(f"{r:12s} | " + " | ".join(cells))

    p2 = os.path.join(out_dir, "exp2_main_collapse.json")
    if os.path.exists(p2):
        with open(p2) as f:
            d2 = json.load(f)
        print("\n=== Exp 2: Final Mean ± Std (3 seeds, step 400) ===")
        rules = ["unit", "usq", "usq_ema", "usq_iso", "spec_bound"]
        for force_eta in [None, 0.0]:
            tag = "learned_eta" if force_eta is None else "forced_eta0"
            print(f"\n--- {tag} ---")
            print(f"{'rule':12s} | {'val_loss':>13s} | {'pr(W1)':>13s} | {'pr(W2)':>13s} | {'net_recall':>13s} | {'eta':>7s}")
            print("-" * 82)
            for r in rules:
                runs = [d for d in d2 if d["rule"] == r and d["force_eta"] == force_eta and not d["died"]]
                if not runs:
                    print(f"{r:12s} | ALL DIED")
                    continue
                def ms(k):
                    vals = [x["final"][k] for x in runs]
                    return f"{np.mean(vals):6.3f}±{np.std(vals):5.3f}"
                def ms1(k):
                    vals = [x["final"][k] for x in runs]
                    return f"{np.mean(vals):6.1f}±{np.std(vals):5.1f}"
                eta_m = np.mean([x["final"]["eta1_gate"] for x in runs])
                print(f"{r:12s} | {ms('val_loss'):>13s} | {ms1('w1_pr'):>13s} | {ms1('w2_pr'):>13s} | {ms('net_recall'):>13s} | {eta_m:7.3f}")


if __name__ == "__main__":
    print_summary_table()
    plot_exp2()
    plot_exp3()
