import json
import os
import numpy as np
import matplotlib.pyplot as plt
from .run_experiments import train_one_run

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def main():
    out_dir = "results"
    fig_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    print("=== Follow-up: unit vs unit_ema vs unit_iso vs unit_spec (3 seeds, 400 steps) ===", flush=True)
    rules = ["unit", "unit_ema", "unit_iso", "unit_spec"]
    results = []
    for force_eta in [0.0, None]:
        tag = "forced_eta0" if force_eta == 0.0 else "learned_eta"
        print(f"\n--- Regime: {tag} ---", flush=True)
        for r in rules:
            for seed in range(3):
                af = 0.01 if r in ("unit_iso", "unit_spec") else 0.0
                res = train_one_run(
                    r, seed=seed, steps=400, eval_every=100, step_scale=0.06,
                    alpha_floor=af, lambda_iso=0.25, gamma_repel=0.80,
                    force_eta=force_eta, stream_clips=32, n_pairs=32,
                )
                results.append(res)
                f = res["final"]
                if res["died"]:
                    print(f"  [{tag}] {r:10s} s={seed} DIED@{res['death_step']}", flush=True)
                else:
                    print(
                        f"  [{tag}] {r:10s} s={seed} | val={f['val_loss']:.4f} | "
                        f"pr1={f['w1_pr']:5.1f} pr2={f['w2_pr']:5.1f} | "
                        f"net_rec={f['net_recall']:+.3f} (raw={f['raw_recall']:.3f}) | "
                        f"eta={f['eta1_gate']:.3f} alpha={f['alpha1_gate']:.3f} | {res['elapsed_s']}s",
                        flush=True,
                    )

    out_json = os.path.join(out_dir, "exp4_unit_followup.json")
    with open(out_json, "w") as fp:
        json.dump(results, fp, indent=2)

    print("\n=== Exp 4 Summary (Mean ± Std, 3 seeds, step 400) ===", flush=True)
    for force_eta in [0.0, None]:
        tag = "forced_eta0" if force_eta == 0.0 else "learned_eta"
        print(f"\n--- {tag} ---")
        print(f"{'rule':12s} | {'val_loss':>13s} | {'pr(W1)':>13s} | {'pr(W2)':>13s} | {'net_recall':>13s} | {'eta':>7s}")
        print("-" * 82)
        for r in rules:
            runs = [d for d in results if d["rule"] == r and d["force_eta"] == force_eta and not d["died"]]
            def ms(k):
                vals = [x["final"][k] for x in runs]
                return f"{np.mean(vals):6.3f}±{np.std(vals):5.3f}"
            def ms1(k):
                vals = [x["final"][k] for x in runs]
                return f"{np.mean(vals):6.1f}±{np.std(vals):5.1f}"
            eta_m = np.mean([x["final"]["eta1_gate"] for x in runs])
            print(f"{r:12s} | {ms('val_loss'):>13s} | {ms1('w1_pr'):>13s} | {ms1('w2_pr'):>13s} | {ms('net_recall'):>13s} | {eta_m:7.3f}")

    # Plot comparison figure
    colors = {
        "unit": "#7f7f7f",
        "unit_ema": "#9467bd",
        "unit_iso": "#2ca02c",
        "unit_spec": "#008080",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), sharex="col")
    for row, force_eta in enumerate([0.0, None]):
        tag = "Forced η = 0 (collapse regime)" if force_eta == 0.0 else "Learned η"
        for r in rules:
            runs = [d for d in results if d["rule"] == r and d["force_eta"] == force_eta and not d["died"]]
            steps = np.array([h["step"] for h in runs[0]["history"]])
            pr1 = np.array([[h["w1_pr"] for h in run["history"]] for run in runs])
            rec = np.array([[h["net_recall"] for h in run["history"]] for run in runs])
            axes[row, 0].plot(steps, pr1.mean(0), label=r, color=colors[r], lw=2.2)
            axes[row, 0].fill_between(steps, pr1.mean(0) - pr1.std(0), pr1.mean(0) + pr1.std(0), color=colors[r], alpha=0.14)
            axes[row, 1].plot(steps, rec.mean(0), label=r, color=colors[r], lw=2.2)
            axes[row, 1].fill_between(steps, rec.mean(0) - rec.std(0), rec.mean(0) + rec.std(0), color=colors[r], alpha=0.14)
        axes[row, 0].set_title(f"{tag}: State Rank pr(W₁)")
        axes[row, 0].set_ylabel("Effective Rank (pr / 64)")
        axes[row, 1].set_title(f"{tag}: Net Recall (32 random pairs)")
        axes[row, 1].set_ylabel("Net Recall")
        axes[row, 1].set_ylim(-0.05, 1.02)
    axes[1, 0].set_xlabel("Training step")
    axes[1, 1].set_xlabel("Training step")
    axes[0, 1].legend(loc="best", frameon=True)
    fig.suptitle("Full-Step Orthogonalized Writes + SVD-Free Spectral Isotropy & EMA Repulsion", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path = os.path.join(fig_dir, "fig4_unit_followup.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {fig_path}", flush=True)


if __name__ == "__main__":
    main()
