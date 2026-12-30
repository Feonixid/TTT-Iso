import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from .models import MiniTTTModel
from .tasks import generate_correlated_stream_batch, run_storage_after_stream_test
from .memory import participation_ratio


def train_one_run(
    rule: str,
    seed: int = 0,
    steps: int = 400,
    batch_size: int = 16,
    seq_len: int = 64,
    d_input: int = 64,
    d_model: int = 64,
    d_mem: int = 64,
    step_scale: float = 0.05,
    lr: float = 3e-3,
    alpha_floor: float = 0.0,
    lambda_iso: float = 0.15,
    gamma_repel: float = 0.85,
    force_eta: float | None = None,
    eval_every: int = 100,
    device_str: str = "cuda",
    stream_clips: int = 32,
    n_pairs: int = 32,
    ar_coef: float = 0.88,
    low_rank_dim: int = 6,
) -> dict:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    mem_kwargs = dict(
        rule=rule,
        chunk_size=8,
        step_scale=step_scale,
        psi_c=1.0,
        alpha_floor=alpha_floor,
        lambda_iso=lambda_iso,
        gamma_repel=gamma_repel,
        ema_beta=0.85,
        force_eta=force_eta,
        ns_steps=5,
        init_std=0.04,
    )
    model = MiniTTTModel(
        d_input=d_input,
        d_model=d_model,
        d_mem=d_mem,
        n_layers=1,
        n_heads=4,
        window_size=16,
        memory_kwargs=mem_kwargs,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    history = []
    died = False
    death_step = None
    last_loss = float("nan")

    for step in range(1, steps + 1):
        model.train()
        x = generate_correlated_stream_batch(
            batch_size, seq_len + 1, d_input, device,
            ar_coef=ar_coef, low_rank_dim=low_rank_dim,
        )
        inp, tgt = x[:, :-1], x[:, 1:]
        opt.zero_grad(set_to_none=True)
        pred, states = model(inp, return_states=True)
        W1, W2 = states[0][0], states[0][1]

        if not (torch.isfinite(pred).all() and torch.isfinite(W1).all() and torch.isfinite(W2).all()):
            died = True
            death_step = step
            break

        loss = F.mse_loss(pred, tgt)
        if not torch.isfinite(loss):
            died = True
            death_step = step
            break

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = loss.item()

        if step == 1 or step % eval_every == 0 or step == steps:
            storage = run_storage_after_stream_test(
                model, device,
                stream_clips=stream_clips, clip_len=64,
                n_pairs=n_pairs, batch_size=8, d_input=d_input, seed=999,
            )
            # Also evaluate held-out MSE
            model.eval()
            with torch.no_grad():
                vx = generate_correlated_stream_batch(
                    16, seq_len + 1, d_input, device,
                    ar_coef=ar_coef, low_rank_dim=low_rank_dim,
                )
                vloss = F.mse_loss(model(vx[:, :-1]), vx[:, 1:]).item()
            rec = {
                "step": step,
                "train_loss": last_loss,
                "val_loss": vloss,
                **storage,
            }
            history.append(rec)

    elapsed = time.time() - t0
    final = history[-1] if history else {}
    return {
        "rule": rule,
        "seed": seed,
        "steps": steps,
        "step_scale": step_scale,
        "alpha_floor": alpha_floor,
        "lambda_iso": lambda_iso,
        "gamma_repel": gamma_repel,
        "force_eta": force_eta,
        "died": died,
        "death_step": death_step,
        "elapsed_s": round(elapsed, 2),
        "final": final,
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "divergence", "main", "ablation", "all"], default="smoke")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode in ("smoke",):
        print("=== Running smoke test (2 rules, 100 steps) ===")
        for r in ["raw", "unit", "usq", "ortho_proj", "iso_gram", "spec_bound"]:
            res = train_one_run(r, seed=0, steps=100, eval_every=100, step_scale=0.08,
                                alpha_floor=0.01 if r in ("iso_gram", "spec_bound") else 0.0,
                                lambda_iso=0.2, stream_clips=16, n_pairs=32)
            f = res["final"]
            if res["died"]:
                print(f"[{r:10s}] DIED at step {res['death_step']} ({res['elapsed_s']}s)", flush=True)
            else:
                print(
                    f"[{r:10s}] val={f['val_loss']:.4f} | pr1={f['w1_pr']:5.1f} pr2={f['w2_pr']:5.1f} | "
                    f"net_rec={f['net_recall']:+.3f} (raw={f['raw_recall']:.3f}) | "
                    f"norm1={f['w1_norm']:.2f} eta={f['eta1_gate']:.3f} | {res['elapsed_s']}s",
                    flush=True,
                )

    if args.mode in ("divergence", "all"):
        print("\n=== Experiment 1: Divergence Stress Test (Step Ladder) ===", flush=True)
        rules = ["raw", "ns_rawmag", "unit", "usq", "usq_iso", "spec_bound"]
        scales = [0.03, 0.08, 0.20, 0.50]
        results = []
        for s in scales:
            for r in rules:
                for seed in range(2):
                    af = 0.01 if r in ("usq_iso", "spec_bound") else 0.0
                    res = train_one_run(
                        r, seed=seed, steps=150, eval_every=150, step_scale=s,
                        alpha_floor=af, lambda_iso=0.2, stream_clips=8, n_pairs=16,
                    )
                    results.append(res)
                    status = f"DIED@{res['death_step']}" if res["died"] else f"OK pr1={res['final']['w1_pr']:.1f} n={res['final']['w1_norm']:.2f}"
                    print(f"  scale={s:.2f} rule={r:10s} seed={seed} -> {status}", flush=True)
        with open(os.path.join(args.out_dir, "exp1_divergence.json"), "w") as fp:
            json.dump(results, fp, indent=2)

    if args.mode in ("main", "all"):
        print("\n=== Experiment 2: Collapse & Storage-After-Stream (3 seeds, learned eta vs forced eta=0) ===", flush=True)
        rules = ["unit", "usq", "usq_ema", "usq_iso", "spec_bound"]
        results = []
        for force_eta in [None, 0.0]:
            tag = "learned_eta" if force_eta is None else "forced_eta0"
            print(f"\n--- Regime: {tag} ---", flush=True)
            for r in rules:
                for seed in range(3):
                    af = 0.01 if r in ("usq_iso", "spec_bound") else 0.0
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
        with open(os.path.join(args.out_dir, "exp2_main_collapse.json"), "w") as fp:
            json.dump(results, fp, indent=2)

    if args.mode in ("ablation", "all"):
        print("\n=== Experiment 3: Spectral Isotropy Strength (lambda_iso) Ablation (usq_iso, forced eta=0) ===", flush=True)
        results = []
        for lam in [0.0, 0.05, 0.15, 0.30, 0.60, 1.0]:
            for seed in range(3):
                res = train_one_run(
                    "usq_iso", seed=seed, steps=400, eval_every=100, step_scale=0.06,
                    alpha_floor=0.01, lambda_iso=lam, gamma_repel=0.0,
                    force_eta=0.0, stream_clips=32, n_pairs=32,
                )
                results.append(res)
                f = res["final"]
                print(
                    f"  lam={lam:.2f} s={seed} | val={f['val_loss']:.4f} | "
                    f"pr1={f['w1_pr']:5.1f} pr2={f['w2_pr']:5.1f} | "
                    f"net_rec={f['net_recall']:+.3f} | {res['elapsed_s']}s",
                    flush=True,
                )
        with open(os.path.join(args.out_dir, "exp3_ablation.json"), "w") as fp:
            json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
