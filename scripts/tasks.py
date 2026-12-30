import math
import torch
import torch.nn.functional as F


def generate_correlated_stream_batch(
    batch_size: int,
    seq_len: int,
    d_input: int,
    device: torch.device,
    ar_coef: float = 0.85,
    low_rank_dim: int = 8,
    noise_std: float = 0.35,
    kv_inject_rate: int = 0,
) -> torch.Tensor:
    """
    Generates realistic correlated latent streams (like PCA video latents in EgoLife):
    slowly drifting low-rank trajectory + isotropic noise.
    This naturally encourages dominant write directions and silent collapse in TTT memories.
    """
    # Random low-rank basis per batch element
    U = torch.randn(batch_size, low_rank_dim, d_input, device=device)
    U = F.normalize(U, dim=-1)
    x = torch.zeros(batch_size, seq_len, d_input, device=device)
    state = torch.randn(batch_size, low_rank_dim, device=device)
    for t in range(seq_len):
        state = ar_coef * state + math.sqrt(1.0 - ar_coef ** 2) * torch.randn(batch_size, low_rank_dim, device=device)
        latent = torch.bmm(state.unsqueeze(1), U).squeeze(1)
        x[:, t] = latent + noise_std * torch.randn(batch_size, d_input, device=device)
    x = F.normalize(x, dim=-1) * math.sqrt(d_input / 16.0)
    return x


@torch.no_grad()
def run_storage_after_stream_test(
    model,
    device: torch.device,
    stream_clips: int = 32,
    clip_len: int = 64,
    n_pairs: int = 32,
    batch_size: int = 8,
    d_input: int = 64,
    seed: int = 12345,
) -> dict:
    """
    Direct analog of Leger et al. (2026) Section 4 'Storage after a stream':
      1. Replay a correlated stream of `stream_clips * clip_len` tokens through frozen model.
      2. Write `n_pairs` random key->value pairs into memory using its learned gates.
      3. Query each key and measure top-1 accuracy (closest value among the N candidates).
      4. Subtract the score of a control memory that received *different* random pairs.
    Returns dict with net_recall, raw_recall, control_recall, w1_pr, w2_pr, w1_norm, w2_norm.
    """
    from .memory import participation_ratio

    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Generate stream and replay through layer-0 memory
    mem = model.blocks[0].mem
    state = mem.init_state(batch_size, device, torch.float32)

    for _ in range(stream_clips):
        clip = generate_correlated_stream_batch(batch_size, clip_len, d_input, device)
        h = model.in_proj(clip)
        h = h + model.blocks[0].attn(model.blocks[0].ln1(h))
        mem_in = model.blocks[0].ln_mem(h)
        _, state = mem(mem_in, state=state, return_state=True)

    W1_pre, W2_pre, S1_pre, S2_pre, Uema1_pre, Uema2_pre = state
    w1_pr = participation_ratio(W1_pre).mean().item()
    w2_pr = participation_ratio(W2_pre).mean().item()
    w1_norm = W1_pre.norm(dim=(-2, -1)).mean().item()
    w2_norm = W2_pre.norm(dim=(-2, -1)).mean().item()

    # 2. Sample random keys and random values (orthogonal/unit-norm in memory space)
    d_mem = mem.d_mem
    keys = F.normalize(torch.randn(batch_size, n_pairs, d_mem, device=device, generator=gen), dim=-1)
    vals = F.normalize(torch.randn(batch_size, n_pairs, d_mem, device=device, generator=gen), dim=-1)
    ctrl_vals = F.normalize(torch.randn(batch_size, n_pairs, d_mem, device=device, generator=gen), dim=-1)

    # Use median gates from a sample clip token
    sample_clip = generate_correlated_stream_batch(batch_size, 8, d_input, device)
    h_s = model.blocks[0].ln_mem(model.in_proj(sample_clip)[:, -1])
    eta1, eta2, alpha1, alpha2, theta1, theta2 = mem._get_gates(h_s)

    def _write_and_eval(write_vals, query_vals):
        W1, W2 = W1_pre.clone(), W2_pre.clone()
        S1, S2 = S1_pre.clone(), S2_pre.clone()
        Uema1, Uema2 = Uema1_pre.clone(), Uema2_pre.clone()
        for i in range(n_pairs):
            g1, g2 = mem._compute_inner_grads(W1, W2, keys[:, i], write_vals[:, i])
            S1 = eta1 * S1 - g1
            S2 = eta2 * S2 - g2
            U1, Uema1 = mem._apply_write_rule(S1, W1, Uema1, theta1)
            U2, Uema2 = mem._apply_write_rule(S2, W2, Uema2, theta2)
            W1 = (1.0 - alpha1) * W1 + U1
            W2 = (1.0 - alpha2) * W2 + U2

        # Evaluate top-1 retrieval cosine similarity across all n_pairs
        correct = 0
        total = batch_size * n_pairs
        for i in range(n_pairs):
            out = mem.query_memory(W1, W2, keys[:, i])  # (B, d_mem)
            out_n = F.normalize(out, dim=-1, eps=1e-6)
            sims = torch.bmm(query_vals, out_n.unsqueeze(-1)).squeeze(-1)  # (B, n_pairs)
            preds = sims.argmax(dim=-1)
            correct += (preds == i).sum().item()
        return correct / total

    raw_recall = _write_and_eval(vals, vals)
    ctrl_recall = _write_and_eval(ctrl_vals, vals)

    return {
        "raw_recall": raw_recall,
        "control_recall": ctrl_recall,
        "net_recall": raw_recall - ctrl_recall,
        "w1_pr": w1_pr,
        "w2_pr": w2_pr,
        "w1_norm": w1_norm,
        "w2_norm": w2_norm,
        "eta1_gate": eta1.mean().item(),
        "alpha1_gate": alpha1.mean().item(),
        "theta1_gate": theta1.mean().item(),
        "is_finite": bool(torch.isfinite(W1_pre).all() and torch.isfinite(W2_pre).all()),
    }
