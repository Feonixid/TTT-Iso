import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Standard quintic Newton-Schulz orthogonalization (Muon / ATLAS).
    Input shape: (..., m, n)
    Returns matrix whose nonzero singular values lie near ~1.0 (peak ~1.2).
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.size(-2) > X.size(-1):
        X = X.transpose(-2, -1)
        transposed = True
    norm = X.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
    X = X / norm
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


def participation_ratio(W: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Effective rank via participation ratio: pr(W) = (sum s_i^2)^2 / sum s_i^4.
    Input shape: (..., m, n). Returns shape: (...).
    """
    # Use float32 for SVD stability
    s = torch.linalg.svdvals(W.detach().float())
    s2 = s * s
    num = (s2.sum(dim=-1)) ** 2
    den = (s2 * s2).sum(dim=-1).clamp(min=eps)
    return num / den


def spectral_isotropy_grad(W: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    SVD-free gradient of the spectral anisotropy barrier:
        R_spec(W) = (1/4) || W^T W - (||W||_F^2 / d) I ||_F^2
    Exact gradient w.r.t. W:
        grad = W (W^T W - mu I), where mu = ||W||_F^2 / d.
    Costs only 2 matmuls, zero SVD, fully differentiable.
    """
    m, n = W.shape[-2], W.shape[-1]
    WtW = W.transpose(-2, -1) @ W  # (..., n, n)
    trace = WtW.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)  # (..., 1)
    mu = trace.unsqueeze(-1) / n  # (..., 1, 1)
    eye = torch.eye(n, device=W.device, dtype=W.dtype)
    grad = W @ (WtW - mu * eye)
    return grad


def psi_sat(r: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Saturation function from Leger et al. (2026): (2/pi) * arctan(pi * r / (2c))."""
    return (2.0 / math.pi) * torch.atan((math.pi * r) / (2.0 * c))


VALID_RULES = (
    "raw",          # Titans baseline: U = theta * S (unbounded)
    "unit",         # ATLAS baseline: U = theta * NS(S)
    "usq",          # Leger et al.: U = theta * psi_c(||S||) * NS(S)
    "rawdir",       # Leger et al. control: U = theta * psi_c(||S||) * S / ||S||
    "ns_rawmag",    # Leger et al. control: U = theta * ||S|| * NS(S) / ||NS(S)|| (unbounded!)
    "ortho_proj",   # Ours (O(d^2)): Online EMA direction-repulsive bounded write
    "iso_gram",     # Ours (SVD-free): Bounded raw-dir write + spectral isotropy retraction
    "usq_ema",      # Ours ablation: usq + online EMA direction repulsion only
    "usq_iso",      # Ours (cleanest SVD-free): usq + spectral isotropy retraction only
    "spec_bound",   # Ours (full): usq + EMA repulsion + spectral isotropy retraction
    "unit_ema",     # Follow-up: full-step unit + EMA direction repulsion
    "unit_iso",     # Follow-up: full-step unit + spectral isotropy retraction
    "unit_spec",    # Follow-up: full-step unit + EMA repulsion + spectral isotropy retraction
)


class DeepTTTMemory(nn.Module):
    """
    Two-layer Titans-style deep test-time-training memory:
        M_W(k) = W2 @ SiLU(W1 @ k)
    with normalized keys ||k|| = 1 and gated recurrence:
        S_t = eta_t * S_{t-1} - sum_j g_j
        W_t = (1 - alpha_t) * W_{t-1} + U_t  [+ optional SVD-free spectral retraction]
    """

    def __init__(
        self,
        d_model: int,
        d_mem: int = 64,
        rule: str = "usq",
        chunk_size: int = 8,
        step_scale: float = 0.03,
        psi_c: float = 1.0,
        alpha_floor: float = 0.0,
        lambda_iso: float = 0.02,
        gamma_repel: float = 0.8,
        ema_beta: float = 0.9,
        force_eta: float | None = None,
        force_alpha: float | None = None,
        ns_steps: int = 5,
        init_std: float = 0.02,
        write_bound_b: float | None = None,
    ):
        super().__init__()
        assert rule in VALID_RULES, f"Unknown rule: {rule}"
        self.d_model = d_model
        self.d_mem = d_mem
        self.rule = rule
        self.chunk_size = chunk_size
        self.step_scale = step_scale
        self.psi_c = psi_c
        self.alpha_floor = alpha_floor
        self.lambda_iso = lambda_iso
        self.gamma_repel = gamma_repel
        self.ema_beta = ema_beta
        self.force_eta = force_eta
        self.force_alpha = force_alpha
        self.ns_steps = ns_steps
        self.write_bound_b = write_bound_b

        # Slow projections
        self.proj_k = nn.Linear(d_model, d_mem, bias=False)
        self.proj_v = nn.Linear(d_model, d_mem, bias=False)
        self.proj_q = nn.Linear(d_model, d_mem, bias=False)
        self.proj_out = nn.Linear(d_mem, d_model, bias=False)

        # Learned gates (separate per layer, matching Leger et al.)
        self.gate_eta_1 = nn.Linear(d_model, 1)
        self.gate_eta_2 = nn.Linear(d_model, 1)
        self.gate_alpha_1 = nn.Linear(d_model, 1)
        self.gate_alpha_2 = nn.Linear(d_model, 1)
        self.gate_theta_1 = nn.Linear(d_model, 1)
        self.gate_theta_2 = nn.Linear(d_model, 1)

        # Initialize gates near moderate values
        nn.init.constant_(self.gate_eta_1.bias, 1.5)   # sigmoid ~ 0.82
        nn.init.constant_(self.gate_eta_2.bias, 1.5)
        nn.init.constant_(self.gate_alpha_1.bias, -3.0) # sigmoid ~ 0.047
        nn.init.constant_(self.gate_alpha_2.bias, -3.0)
        nn.init.constant_(self.gate_theta_1.bias, 0.0)  # sigmoid ~ 0.5
        nn.init.constant_(self.gate_theta_2.bias, 0.0)

        # Output normalization + sigmoid gate (matches Leger et al. Section 2.1)
        self.out_norm = nn.LayerNorm(d_mem)
        self.out_gate = nn.Linear(d_model, 1)
        nn.init.constant_(self.out_gate.bias, 0.0)

        # Base initial fast weights (slow parameters)
        self.W1_init = nn.Parameter(torch.randn(d_mem, d_mem) * init_std)
        self.W2_init = nn.Parameter(torch.randn(d_mem, d_mem) * init_std)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        W1 = self.W1_init.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=dtype).clone()
        W2 = self.W2_init.unsqueeze(0).expand(batch_size, -1, -1).to(device=device, dtype=dtype).clone()
        S1 = torch.zeros_like(W1)
        S2 = torch.zeros_like(W2)
        Uema1 = torch.zeros_like(W1)
        Uema2 = torch.zeros_like(W2)
        return (W1, W2, S1, S2, Uema1, Uema2)

    def _compute_inner_grads(self, W1: torch.Tensor, W2: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """
        Analytic gradients of ell(W) = || W2 @ SiLU(W1 @ k) - v ||^2 w.r.t. W1, W2.
        Shapes:
            W1, W2: (B, d, d)
            k, v:   (B, d)
        Returns g1, g2 of shape (B, d, d).
        """
        # z = W1 k
        z = torch.bmm(W1, k.unsqueeze(-1)).squeeze(-1)  # (B, d)
        sig_z = torch.sigmoid(z)
        h = z * sig_z  # SiLU(z)
        # SiLU'(z) = sig_z * (1 + z * (1 - sig_z))
        dh = sig_z * (1.0 + z * (1.0 - sig_z))
        pred = torch.bmm(W2, h.unsqueeze(-1)).squeeze(-1)  # (B, d)
        err = pred - v  # (B, d)

        # d ell / d W2 = 2 * err @ h^T
        g2 = 2.0 * torch.bmm(err.unsqueeze(-1), h.unsqueeze(-2))
        # d ell / d z = (W2^T @ (2*err)) * SiLU'(z)
        back = torch.bmm(W2.transpose(-2, -1), (2.0 * err).unsqueeze(-1)).squeeze(-1)
        dz = back * dh
        # d ell / d W1 = dz @ k^T
        g1 = torch.bmm(dz.unsqueeze(-1), k.unsqueeze(-2))
        return g1, g2

    def _apply_write_rule(
        self,
        S: torch.Tensor,
        W: torch.Tensor,
        Uema: torch.Tensor,
        theta: torch.Tensor,
        eps: float = 1e-6,
    ):
        """
        Map gradient buffer S (B, d, d) -> write U (B, d, d), updated Uema (B, d, d).
        theta: (B, 1, 1)
        """
        rule = self.rule
        S_norm = S.norm(dim=(-2, -1), keepdim=True)  # (B, 1, 1)
        new_Uema = Uema

        if rule == "raw":
            U = theta * S

        elif rule == "unit":
            U = theta * newton_schulz_5(S, steps=self.ns_steps)

        elif rule == "usq":
            scale = psi_sat(S_norm, c=self.psi_c)
            U = theta * scale * newton_schulz_5(S, steps=self.ns_steps)

        elif rule == "rawdir":
            scale = psi_sat(S_norm, c=self.psi_c)
            S_hat = S / S_norm.clamp(min=eps)
            U = theta * scale * S_hat

        elif rule == "ns_rawmag":
            NS = newton_schulz_5(S, steps=self.ns_steps)
            NS_norm = NS.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U = theta * S_norm * (NS / NS_norm)

        elif rule == "ortho_proj":
            # O(d^2) SVD-free online dominant-direction repulsion
            S_hat = S / S_norm.clamp(min=eps)
            # Project out component along EMA of past write directions
            ema_norm_sq = (Uema * Uema).sum(dim=(-2, -1), keepdim=True)
            dot = (S_hat * Uema).sum(dim=(-2, -1), keepdim=True)
            proj = torch.where(ema_norm_sq > eps, (dot / ema_norm_sq.clamp(min=eps)) * Uema, torch.zeros_like(Uema))
            S_perp = S_hat - self.gamma_repel * proj
            S_perp_norm = S_perp.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            S_perp_hat = S_perp / S_perp_norm
            scale = psi_sat(S_norm, c=self.psi_c)
            U = theta * scale * S_perp_hat
            # Update EMA direction
            ema_upd = self.ema_beta * Uema + (1.0 - self.ema_beta) * S_hat.detach()
            new_Uema = ema_upd / ema_upd.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)

        elif rule == "iso_gram":
            # Bounded raw-direction write + SVD-free spectral isotropy retraction
            S_hat = S / S_norm.clamp(min=eps)
            scale = psi_sat(S_norm, c=self.psi_c)
            U_data = theta * scale * S_hat
            # Spectral isotropy retraction (drives W^T W -> mu * I without SVD)
            iso_g = spectral_isotropy_grad(W)
            iso_norm = iso_g.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_iso = -self.lambda_iso * theta * (iso_g / iso_norm)
            U = U_data + U_iso

        elif rule == "usq_ema":
            S_hat = S / S_norm.clamp(min=eps)
            ema_norm_sq = (Uema * Uema).sum(dim=(-2, -1), keepdim=True)
            dot = (S_hat * Uema).sum(dim=(-2, -1), keepdim=True)
            proj = torch.where(ema_norm_sq > eps, (dot / ema_norm_sq.clamp(min=eps)) * Uema, torch.zeros_like(Uema))
            S_perp = S_hat - self.gamma_repel * proj
            ema_upd = self.ema_beta * Uema + (1.0 - self.ema_beta) * S_hat.detach()
            new_Uema = ema_upd / ema_upd.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            scale = psi_sat(S_norm, c=self.psi_c)
            U = theta * scale * newton_schulz_5(S_perp, steps=self.ns_steps)

        elif rule == "usq_iso":
            # Cleanest SVD-free collapse-proof rule:
            # bounded orthogonalized write (usq) + spectral isotropy retraction on W (zero interference with write dir!)
            scale = psi_sat(S_norm, c=self.psi_c)
            U_data = theta * scale * newton_schulz_5(S, steps=self.ns_steps)
            iso_g = spectral_isotropy_grad(W)
            iso_norm = iso_g.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_iso = -self.lambda_iso * theta * (iso_g / iso_norm)
            U = U_data + U_iso

        elif rule == "spec_bound":
            # Full collapse-proof rule:
            # usq (bounded orthogonalized write) + online dominant-direction repulsion + spectral isotropy retraction
            S_hat = S / S_norm.clamp(min=eps)
            ema_norm_sq = (Uema * Uema).sum(dim=(-2, -1), keepdim=True)
            dot = (S_hat * Uema).sum(dim=(-2, -1), keepdim=True)
            proj = torch.where(ema_norm_sq > eps, (dot / ema_norm_sq.clamp(min=eps)) * Uema, torch.zeros_like(Uema))
            S_perp = S_hat - self.gamma_repel * proj
            # Update EMA direction
            ema_upd = self.ema_beta * Uema + (1.0 - self.ema_beta) * S_hat.detach()
            new_Uema = ema_upd / ema_upd.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            # Orthogonalize the repelled direction
            scale = psi_sat(S_norm, c=self.psi_c)
            NS = newton_schulz_5(S_perp, steps=self.ns_steps)
            U_data = theta * scale * NS
            # Add bounded SVD-free spectral isotropy retraction on W
            iso_g = spectral_isotropy_grad(W)
            iso_norm = iso_g.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_iso = -self.lambda_iso * theta * (iso_g / iso_norm)
            U = U_data + U_iso

        elif rule == "unit_ema":
            S_hat = S / S_norm.clamp(min=eps)
            ema_norm_sq = (Uema * Uema).sum(dim=(-2, -1), keepdim=True)
            dot = (S_hat * Uema).sum(dim=(-2, -1), keepdim=True)
            proj = torch.where(ema_norm_sq > eps, (dot / ema_norm_sq.clamp(min=eps)) * Uema, torch.zeros_like(Uema))
            S_perp = S_hat - self.gamma_repel * proj
            ema_upd = self.ema_beta * Uema + (1.0 - self.ema_beta) * S_hat.detach()
            new_Uema = ema_upd / ema_upd.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U = theta * newton_schulz_5(S_perp, steps=self.ns_steps)

        elif rule == "unit_iso":
            U_data = theta * newton_schulz_5(S, steps=self.ns_steps)
            iso_g = spectral_isotropy_grad(W)
            iso_norm = iso_g.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_iso = -self.lambda_iso * theta * (iso_g / iso_norm)
            U = U_data + U_iso

        elif rule == "unit_spec":
            S_hat = S / S_norm.clamp(min=eps)
            ema_norm_sq = (Uema * Uema).sum(dim=(-2, -1), keepdim=True)
            dot = (S_hat * Uema).sum(dim=(-2, -1), keepdim=True)
            proj = torch.where(ema_norm_sq > eps, (dot / ema_norm_sq.clamp(min=eps)) * Uema, torch.zeros_like(Uema))
            S_perp = S_hat - self.gamma_repel * proj
            ema_upd = self.ema_beta * Uema + (1.0 - self.ema_beta) * S_hat.detach()
            new_Uema = ema_upd / ema_upd.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_data = theta * newton_schulz_5(S_perp, steps=self.ns_steps)
            iso_g = spectral_isotropy_grad(W)
            iso_norm = iso_g.norm(dim=(-2, -1), keepdim=True).clamp(min=eps)
            U_iso = -self.lambda_iso * theta * (iso_g / iso_norm)
            U = U_data + U_iso

        else:
            raise ValueError(f"Unhandled rule: {rule}")

        if self.write_bound_b is not None:
            U_norm = U.norm(dim=(-2, -1), keepdim=True)
            factor = (self.write_bound_b / U_norm.clamp(min=eps)).clamp(max=1.0)
            U = U * factor

        return U, new_Uema

    def _get_gates(self, x_t: torch.Tensor):
        B = x_t.shape[0]
        if self.force_eta is not None:
            eta1 = torch.full((B, 1, 1), self.force_eta, device=x_t.device, dtype=x_t.dtype)
            eta2 = torch.full((B, 1, 1), self.force_eta, device=x_t.device, dtype=x_t.dtype)
        else:
            eta1 = torch.sigmoid(self.gate_eta_1(x_t)).unsqueeze(-1)
            eta2 = torch.sigmoid(self.gate_eta_2(x_t)).unsqueeze(-1)

        if self.force_alpha is not None:
            alpha1 = torch.full((B, 1, 1), self.force_alpha, device=x_t.device, dtype=x_t.dtype)
            alpha2 = torch.full((B, 1, 1), self.force_alpha, device=x_t.device, dtype=x_t.dtype)
        else:
            alpha1 = torch.sigmoid(self.gate_alpha_1(x_t)).unsqueeze(-1)
            alpha2 = torch.sigmoid(self.gate_alpha_2(x_t)).unsqueeze(-1)
            if self.alpha_floor > 0.0:
                alpha1 = alpha1.clamp(min=self.alpha_floor)
                alpha2 = alpha2.clamp(min=self.alpha_floor)

        theta1 = (torch.sigmoid(self.gate_theta_1(x_t)) * self.step_scale).unsqueeze(-1)
        theta2 = (torch.sigmoid(self.gate_theta_2(x_t)) * self.step_scale).unsqueeze(-1)
        return eta1, eta2, alpha1, alpha2, theta1, theta2

    def query_memory(self, W1: torch.Tensor, W2: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Read M_W(q) = W2 @ SiLU(W1 @ q). Shapes: W (B,d,d), q (B,d)."""
        z = torch.bmm(W1, q.unsqueeze(-1)).squeeze(-1)
        h = F.silu(z)
        return torch.bmm(W2, h.unsqueeze(-1)).squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        state=None,
        return_state: bool = False,
        record_trace: bool = False,
    ):
        """
        x: (B, T, d_model)
        Gradients are computed at chunk-start weights (matching Titans & Leger et al.).
        """
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(B, x.device, x.dtype)
        W1, W2, S1, S2, Uema1, Uema2 = state

        k_all = F.normalize(self.proj_k(x), dim=-1, eps=1e-6)
        v_all = self.proj_v(x)
        q_all = F.normalize(self.proj_q(x), dim=-1, eps=1e-6)

        outputs = []
        trace = {
            "w1_norm": [], "w2_norm": [],
            "w1_pr": [], "w2_pr": [],
            "u1_pr": [], "u2_pr": [],
            "eta1": [], "alpha1": [], "theta1": [],
            "g1_norm": [],
        } if record_trace else None

        C = self.chunk_size
        for start in range(0, T, C):
            end = min(start + C, T)
            len_c = end - start
            # Vectorized read for the whole chunk using current weights W1, W2
            q_c = q_all[:, start:end]  # (B, len_c, d)
            z_q = torch.bmm(q_c, W1.transpose(-2, -1))  # (B, len_c, d)
            h_q = F.silu(z_q)
            m_c = torch.bmm(h_q, W2.transpose(-2, -1))  # (B, len_c, d)
            outputs.append(m_c)

            # Vectorized inner-loss gradient sum over the chunk at chunk-start weights
            k_c = k_all[:, start:end]  # (B, len_c, d)
            v_c = v_all[:, start:end]  # (B, len_c, d)
            z = torch.bmm(k_c, W1.transpose(-2, -1))  # (B, len_c, d)
            sig_z = torch.sigmoid(z)
            h = z * sig_z
            dh = sig_z * (1.0 + z * (1.0 - sig_z))
            pred = torch.bmm(h, W2.transpose(-2, -1))
            err = pred - v_c  # (B, len_c, d)

            # Summed outer products over the chunk:
            # g2 = sum_j 2 * err_j @ h_j^T = 2 * err^T @ h
            g2 = 2.0 * torch.bmm(err.transpose(-2, -1), h)
            back = torch.bmm(2.0 * err, W2)  # (B, len_c, d)
            dz = back * dh
            g1 = torch.bmm(dz.transpose(-2, -1), k_c)

            # Gates evaluated at the chunk summary token (last token of chunk)
            eta1, eta2, alpha1, alpha2, theta1, theta2 = self._get_gates(x[:, end - 1])

            # Accumulate momentum buffer
            S1 = eta1 * S1 - g1
            S2 = eta2 * S2 - g2

            # Compute write (1 write per chunk, matching Titans/ATLAS/community impl)
            U1, Uema1 = self._apply_write_rule(S1, W1, Uema1, theta1)
            U2, Uema2 = self._apply_write_rule(S2, W2, Uema2, theta2)

            # Update fast weights
            W1 = (1.0 - alpha1) * W1 + U1
            W2 = (1.0 - alpha2) * W2 + U2

            if record_trace:
                trace["w1_norm"].append(W1.detach().float().norm(dim=(-2, -1)).mean().item())
                trace["w2_norm"].append(W2.detach().float().norm(dim=(-2, -1)).mean().item())
                trace["eta1"].append(eta1.detach().float().mean().item())
                trace["alpha1"].append(alpha1.detach().float().mean().item())
                trace["theta1"].append(theta1.detach().float().mean().item())
                trace["g1_norm"].append(g1.detach().float().norm(dim=(-2, -1)).mean().item())
                trace["w1_pr"].append(participation_ratio(W1).mean().item())
                trace["w2_pr"].append(participation_ratio(W2).mean().item())
                trace["u1_pr"].append(participation_ratio(U1).mean().item())
                trace["u2_pr"].append(participation_ratio(U2).mean().item())

        y = torch.cat(outputs, dim=1)  # (B, T, d_mem)
        y = self.out_norm(y)
        g = torch.sigmoid(self.out_gate(x))  # (B, T, 1)
        out = self.proj_out(y) * g

        new_state = (W1, W2, S1, S2, Uema1, Uema2)
        if return_state and record_trace:
            return out, new_state, trace
        if return_state:
            return out, new_state
        if record_trace:
            return out, trace
        return out
