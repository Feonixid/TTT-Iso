import json
import math
import os
import time
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from .models import MiniTTTModel, TTTBlock
from .memory import participation_ratio
from .tasks import generate_correlated_stream_batch, run_storage_after_stream_test

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def mann_whitney_u_pvalue(x, y):
    """Exact-enough asymptotic two-sided Mann-Whitney U test (no scipy needed)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    combined = np.concatenate([x, y])
    order = np.argsort(combined)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(combined) + 1)
    # Average ties
    vals, inv, counts = np.unique(combined, return_inverse=True, return_counts=True)
    for idx, c in enumerate(counts):
        if c > 1:
            mask = inv == idx
            ranks[mask] = ranks[mask].mean()
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    # Tie correction
    tie_term = np.sum(counts ** 3 - counts) / ((n1 + n2) * (n1 + n2 - 1)) if len(combined) > 1 else 0.0
    sigma = math.sqrt(max(n1 * n2 * ((n1 + n2 + 1) - tie_term) / 12.0, 1e-12))
    z = (abs(u1 - mu) - 0.5) / sigma if abs(u1 - mu) > 0.5 else 0.0
    # Two-sided normal survival
    p = math.erfc(z / math.sqrt(2.0))
    return float(p)


def run_exp5_capacity(out_dir="results", fig_dir="figures"):
    print("\n=== Experiment 5: High-Capacity Storage Stress Test (32 / 64 / 128 pairs, 5 seeds) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rules = ["unit", "usq", "usq_iso", "unit_ema", "unit_spec"]
    pair_counts = [32, 64, 128]
    seeds = list(range(5))
    results = []

    for force_eta in [0.0, None]:
        tag = "forced_eta0" if force_eta == 0.0 else "learned_eta"
        print(f"\n--- Regime: {tag} ---", flush=True)
        for r in rules:
            for seed in seeds:
                t0 = time.time()
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                af = 0.01 if r in ("usq_iso", "unit_spec") else 0.0
                model = MiniTTTModel(
                    d_input=64, d_model=64, d_mem=64, n_layers=1, n_heads=4, window_size=16,
                    memory_kwargs=dict(
                        rule=r, chunk_size=8, step_scale=0.06, psi_c=1.0,
                        alpha_floor=af, lambda_iso=0.25, gamma_repel=0.80,
                        ema_beta=0.85, force_eta=force_eta, ns_steps=5, init_std=0.04,
                    ),
                ).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
                steps = 300
                for step in range(1, steps + 1):
                    model.train()
                    x = generate_correlated_stream_batch(16, 65, 64, device, ar_coef=0.88, low_rank_dim=6)
                    opt.zero_grad(set_to_none=True)
                    pred = model(x[:, :-1])
                    loss = F.mse_loss(pred, x[:, 1:])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                # Evaluate SAME frozen model at N = 32, 64, 128 random KV pairs after 2,048-tok stream
                model.eval()
                with torch.no_grad():
                    vx = generate_correlated_stream_batch(16, 65, 64, device, ar_coef=0.88, low_rank_dim=6)
                    vloss = F.mse_loss(model(vx[:, :-1]), vx[:, 1:]).item()

                evals = {}
                for npairs in pair_counts:
                    st = run_storage_after_stream_test(
                        model, device, stream_clips=32, clip_len=64,
                        n_pairs=npairs, batch_size=8, d_input=64, seed=2026 + npairs,
                    )
                    evals[str(npairs)] = st
                dt = time.time() - t0
                rec = {
                    "rule": r, "seed": seed, "force_eta": force_eta,
                    "val_loss": vloss, "evals": evals, "elapsed_s": round(dt, 2),
                }
                results.append(rec)
                print(
                    f"  [{tag}] {r:10s} s={seed} | pr1={evals['32']['w1_pr']:4.1f} | "
                    f"N32={evals['32']['net_recall']:+.3f} N64={evals['64']['net_recall']:+.3f} N128={evals['128']['net_recall']:+.3f} | {dt:.1f}s",
                    flush=True,
                )

    out_json = os.path.join(out_dir, "exp5_capacity_stress.json")
    with open(out_json, "w") as fp:
        json.dump(results, fp, indent=2)

    # Print summary + Mann-Whitney p-values vs usq and unit
    print("\n=== Exp 5 Summary (Mean ± Std, 5 seeds) ===", flush=True)
    for force_eta in [0.0, None]:
        tag = "forced_eta0" if force_eta == 0.0 else "learned_eta"
        print(f"\n--- {tag} ---")
        print(f"{'rule':11s} | {'pr(W1)':>11s} | {'N=32 recall':>13s} | {'N=64 recall':>13s} | {'N=128 recall':>13s} | {'p vs usq (128)':>14s}")
        print("-" * 88)
        usq_128 = [d["evals"]["128"]["net_recall"] for d in results if d["rule"] == "usq" and d["force_eta"] == force_eta]
        for r in rules:
            runs = [d for d in results if d["rule"] == r and d["force_eta"] == force_eta]
            pr1 = [d["evals"]["32"]["w1_pr"] for d in runs]
            n32 = [d["evals"]["32"]["net_recall"] for d in runs]
            n64 = [d["evals"]["64"]["net_recall"] for d in runs]
            n128 = [d["evals"]["128"]["net_recall"] for d in runs]
            p = mann_whitney_u_pvalue(n128, usq_128) if r != "usq" else 1.0
            print(
                f"{r:11s} | {np.mean(pr1):5.1f}±{np.std(pr1):4.1f} | "
                f"{np.mean(n32):6.3f}±{np.std(n32):5.3f} | "
                f"{np.mean(n64):6.3f}±{np.std(n64):5.3f} | "
                f"{np.mean(n128):6.3f}±{np.std(n128):5.3f} | {p:14.4f}"
            )

    # Plot capacity scaling curve
    colors = {"unit": "#7f7f7f", "usq": "#1f77b4", "usq_iso": "#2ca02c", "unit_ema": "#9467bd", "unit_spec": "#008080"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    for col, force_eta in enumerate([0.0, None]):
        tag = "Forced η = 0 (collapse regime)" if force_eta == 0.0 else "Learned η"
        ax = axes[col]
        xs = np.array(pair_counts)
        for r in rules:
            runs = [d for d in results if d["rule"] == r and d["force_eta"] == force_eta]
            m = np.array([np.mean([d["evals"][str(n)]["net_recall"] for d in runs]) for n in pair_counts])
            s = np.array([np.std([d["evals"][str(n)]["net_recall"] for d in runs]) for n in pair_counts])
            ax.errorbar(xs, m, yerr=s, marker="o", lw=2.2, capsize=4, label=r, color=colors[r])
        ax.set_xticks(pair_counts)
        ax.set_xlabel("Random KV Pairs Written (N)")
        ax.set_title(f"{tag}")
        if col == 0:
            ax.set_ylabel("Net Recall (after 2,048-tok stream)")
        ax.legend(loc="best", frameon=True, fontsize=9)
    fig.suptitle("High-Capacity Storage Stress Test After Long Stream (5 seeds)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(fig_dir, "fig5_capacity_stress.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {fig_path}", flush=True)


class CharTTTModel(nn.Module):
    """2-layer character-level language model with sliding-window attention + Deep TTT memory."""
    def __init__(self, vocab_size: int, d_model: int = 128, d_mem: int = 64, n_layers: int = 2, n_heads: int = 4, window_size: int = 32, memory_kwargs=None):
        super().__init__()
        memory_kwargs = memory_kwargs or {}
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TTTBlock(d_model, d_mem, n_heads, window_size, memory_kwargs)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx: torch.Tensor, states=None, return_states: bool = False):
        h = self.emb(idx)
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            if return_states:
                h, ns = blk(h, state=st, return_state=True)
                new_states.append(ns)
            else:
                h = blk(h, state=st)
        logits = self.head(self.ln_f(h))
        if return_states:
            return logits, new_states
        return logits


def get_tinyshakespeare(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "tinyshakespeare.txt")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print(f"Downloading Tiny Shakespeare from {url} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars)


def run_exp6_real_lm(out_dir="results", fig_dir="figures"):
    print("\n=== Experiment 6: Real-Text Char-LM (Tiny Shakespeare, 2-layer TTT, 2 seeds) ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data, val_data, vocab_size = get_tinyshakespeare()
    train_data, val_data = train_data.to(device), val_data.to(device)
    print(f"Loaded Tiny Shakespeare: train={len(train_data)} chars, val={len(val_data)} chars, vocab={vocab_size}", flush=True)

    rules = ["raw", "unit", "usq", "usq_iso", "unit_spec"]
    seq_len = 128
    batch_size = 16
    steps = 400
    eval_every = 100
    results = []

    def get_batch(src, bs, sl, gen):
        ix = torch.randint(len(src) - sl - 1, (bs,), generator=gen, device=device)
        x = torch.stack([src[i:i + sl] for i in ix])
        y = torch.stack([src[i + 1:i + sl + 1] for i in ix])
        return x, y

    for r in rules:
        for seed in range(2):
            t0 = time.time()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            gen_tr = torch.Generator(device=device).manual_seed(100 + seed)
            af = 0.01 if r in ("usq_iso", "unit_spec") else 0.0
            model = CharTTTModel(
                vocab_size=vocab_size, d_model=128, d_mem=64, n_layers=2, n_heads=4, window_size=32,
                memory_kwargs=dict(
                    rule=r, chunk_size=16, step_scale=0.05, psi_c=1.0,
                    alpha_floor=af, lambda_iso=0.25, gamma_repel=0.80,
                    ema_beta=0.85, ns_steps=5, init_std=0.04,
                ),
            ).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
            died = False
            death_step = None
            history = []

            for step in range(1, steps + 1):
                model.train()
                x, y = get_batch(train_data, batch_size, seq_len, gen_tr)
                opt.zero_grad(set_to_none=True)
                logits, states = model(x, return_states=True)
                if not torch.isfinite(logits).all():
                    died = True
                    death_step = step
                    break
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
                if not torch.isfinite(loss):
                    died = True
                    death_step = step
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                if step == 1 or step % eval_every == 0 or step == steps:
                    model.eval()
                    with torch.no_grad():
                        gen_val = torch.Generator(device=device).manual_seed(777)
                        vlosses = []
                        pr_l0, pr_l1 = [], []
                        for _ in range(4):
                            vx, vy = get_batch(val_data, batch_size, seq_len, gen_val)
                            # Replay 4 consecutive chunks to measure long-context rank
                            vlogits, vstates = model(vx, return_states=True)
                            vlosses.append(F.cross_entropy(vlogits.view(-1, vocab_size), vy.view(-1)).item())
                            pr_l0.append(participation_ratio(vstates[0][0]).mean().item())
                            pr_l1.append(participation_ratio(vstates[1][0]).mean().item())
                        # Long-stream replay (1,024 chars contiguous) for true stream rank
                        long_x = val_data[:1024].view(1, 1024)
                        _, lst = model(long_x, return_states=True)
                        long_pr0 = participation_ratio(lst[0][0]).mean().item()
                        long_pr1 = participation_ratio(lst[1][0]).mean().item()
                        vloss = float(np.mean(vlosses))
                        bpc = vloss / math.log(2.0)
                        history.append({
                            "step": step,
                            "val_loss": vloss,
                            "val_bpc": bpc,
                            "pr_l0": float(np.mean(pr_l0)),
                            "pr_l1": float(np.mean(pr_l1)),
                            "long_pr0": long_pr0,
                            "long_pr1": long_pr1,
                        })

            dt = time.time() - t0
            final = history[-1] if history else {}
            rec = {"rule": r, "seed": seed, "died": died, "death_step": death_step, "elapsed_s": round(dt, 2), "final": final, "history": history}
            results.append(rec)
            if died:
                print(f"  [char-LM] {r:10s} s={seed} DIED@{death_step} ({dt:.1f}s)", flush=True)
            else:
                print(
                    f"  [char-LM] {r:10s} s={seed} | val_bpc={final['val_bpc']:.3f} | "
                    f"long_pr0={final['long_pr0']:4.1f} long_pr1={final['long_pr1']:4.1f} | {dt:.1f}s",
                    flush=True,
                )

    out_json = os.path.join(out_dir, "exp6_real_lm.json")
    with open(out_json, "w") as fp:
        json.dump(results, fp, indent=2)

    # Plot Exp 6
    colors = {"raw": "#d62728", "unit": "#7f7f7f", "usq": "#1f77b4", "usq_iso": "#2ca02c", "unit_spec": "#008080"}
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for r in rules:
        runs = [d for d in results if d["rule"] == r and not d["died"]]
        if not runs:
            continue
        steps_arr = np.array([h["step"] for h in runs[0]["history"]])
        bpc = np.array([[h["val_bpc"] for h in run["history"]] for run in runs])
        p0 = np.array([[h["long_pr0"] for h in run["history"]] for run in runs])
        p1 = np.array([[h["long_pr1"] for h in run["history"]] for run in runs])
        axes[0].plot(steps_arr, bpc.mean(0), label=r, color=colors[r], lw=2.2)
        axes[1].plot(steps_arr, p0.mean(0), label=r, color=colors[r], lw=2.2)
        axes[2].plot(steps_arr, p1.mean(0), label=r, color=colors[r], lw=2.2)
    axes[0].set_title("Validation Bits/Char (BPC)")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("BPC (lower is better)")
    axes[1].set_title("Layer 0 Rank pr(W₁) @ 1,024 chars")
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Effective Rank (pr / 64)")
    axes[2].set_title("Layer 1 Rank pr(W₁) @ 1,024 chars")
    axes[2].set_xlabel("Training step")
    axes[2].legend(loc="best", frameon=True, fontsize=9)
    fig.suptitle("Real-Text Character LM (Tiny Shakespeare, 2-Layer Deep TTT, 2 seeds)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig_path = os.path.join(fig_dir, "fig6_real_lm.png")
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {fig_path}", flush=True)


if __name__ == "__main__":
    run_exp5_capacity()
    run_exp6_real_lm()
