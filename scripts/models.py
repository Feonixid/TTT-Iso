import torch
import torch.nn as nn
import torch.nn.functional as F
from .memory import DeepTTTMemory


class CausalWindowAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, window_size: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Build causal sliding-window mask
        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T): i - j
        mask = (diff >= 0) & (diff < self.window_size)
        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = attn.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class TTTBlock(nn.Module):
    def __init__(self, d_model: int, d_mem: int, n_heads: int, window_size: int, memory_kwargs: dict):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalWindowAttention(d_model, n_heads=n_heads, window_size=window_size)
        self.ln_mem = nn.LayerNorm(d_model)
        self.mem = DeepTTTMemory(d_model=d_model, d_mem=d_mem, **memory_kwargs)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False, record_trace: bool = False):
        x = x + self.attn(self.ln1(x))
        mem_in = self.ln_mem(x)
        if return_state and record_trace:
            m_out, new_state, trace = self.mem(mem_in, state=state, return_state=True, record_trace=True)
        elif return_state:
            m_out, new_state = self.mem(mem_in, state=state, return_state=True)
            trace = None
        elif record_trace:
            m_out, trace = self.mem(mem_in, state=state, record_trace=True)
            new_state = None
        else:
            m_out = self.mem(mem_in, state=state)
            new_state, trace = None, None
        x = x + m_out
        x = x + self.mlp(self.ln2(x))
        if return_state and record_trace:
            return x, new_state, trace
        if return_state:
            return x, new_state
        if record_trace:
            return x, trace
        return x


class MiniTTTModel(nn.Module):
    """
    Lightweight continuous-latent / next-step predictor with sliding-window attention + Deep TTT memory.
    Mirrors the small testbed of Leger et al. (2026) so we can train many seeds rapidly.
    """

    def __init__(
        self,
        d_input: int = 64,
        d_model: int = 64,
        d_mem: int = 64,
        n_layers: int = 1,
        n_heads: int = 4,
        window_size: int = 16,
        memory_kwargs: dict | None = None,
    ):
        super().__init__()
        memory_kwargs = memory_kwargs or {}
        self.in_proj = nn.Linear(d_input, d_model)
        self.blocks = nn.ModuleList([
            TTTBlock(d_model, d_mem, n_heads, window_size, memory_kwargs)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_input)

    def forward(self, x: torch.Tensor, states=None, return_states: bool = False, record_trace: bool = False):
        h = self.in_proj(x)
        new_states = []
        traces = []
        for i, blk in enumerate(self.blocks):
            st = None if states is None else states[i]
            if return_states and record_trace:
                h, ns, tr = blk(h, state=st, return_state=True, record_trace=True)
                new_states.append(ns)
                traces.append(tr)
            elif return_states:
                h, ns = blk(h, state=st, return_state=True)
                new_states.append(ns)
            elif record_trace:
                h, tr = blk(h, state=st, record_trace=True)
                traces.append(tr)
            else:
                h = blk(h, state=st)
        pred = self.head(self.ln_f(h))
        if return_states and record_trace:
            return pred, new_states, traces
        if return_states:
            return pred, new_states
        if record_trace:
            return pred, traces
        return pred
