# TTT-Iso

Code, raw experiment logs, and paper source for **Breaking Silent Collapse in Deep Test-Time-Training Memories: SVD-Free Spectral Isotropy and Direction Repulsion** (Laerti Shabani, 2026).

Deep TTT memories (Titans, ATLAS) store context in fast weights updated online during inference. Bounding write norms with a forgetting floor stops divergence, as shown in Léger et al. (2027), but *silent rank collapse* still hurts long-stream storage capacity and doesn't show up in the outer loss. This repo tests two lightweight, SVD-free fixes directly inside the write rule:

1. **Spectral isotropy retraction (`iso`)** — adds a bounded step along the exact gradient of $\mathcal{R}_{\text{spec}}(W) = \frac{1}{4}\|W^\top W - \mu I\|_F^2$ with $\mu = \|W\|_F^2 / d$:
   $$G_{\text{iso}} = W(W^\top W - \mu I), \qquad U_{\text{iso}} = -\lambda_{\text{iso}}\theta_t \frac{G_{\text{iso}}}{\|G_{\text{iso}}\|_F + \epsilon}$$
   Just two matmuls, no SVD, no extra persistent state. At fixed Frobenius norm, minimizing $\mathcal{R}_{\text{spec}}(W)$ is equivalent to maximizing the participation ratio $\mathrm{pr}(W)$.

2. **EMA dominant-direction repulsion (`ema`)** — keeps a unit-norm exponential moving average $\bar{U}$ of past normalized write directions and projects out the parallel component from $\hat{S}_t$ before Newton–Schulz orthogonalization.

Combining these with `usq` and `unit` gives `usq_iso`, `usq_ema`, `spec_bound` (both), `unit_ema`, `unit_iso`, and `unit_spec`.

## Main Results

All runs were done on a single RTX 5060 Ti (16 GB), PyTorch `2.14.1+cu130`, CUDA 13.3. Models are deliberately small (<2M params) so we could run multi-seed ablations and storage stress tests.

- **Divergence (Exp. 1):** `raw` collapses to $\mathrm{pr}(W_1) = 1.0$ at $\theta = 0.03$ and diverges above $\theta = 0.08$. `ns_rawmag` diverges on 2/2 seeds at $\theta = 0.50$. All bounded rules (`unit`, `usq`, `usq_iso`, `spec_bound`) survive 2/2 seeds across $\theta \in \{0.03, 0.08, 0.20, 0.50\}$.
- **Storage after a 2,048-token stream (Exp. 5, 5 seeds):**

| Regime | Rule | pr(W1) | N=32 | N=64 | N=128 | p vs `usq` (N=128) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Learned $\eta$ | `unit` | 13.8 ± 3.4 | 0.500 ± 0.135 | 0.278 ± 0.067 | 0.157 ± 0.047 | 0.0212 |
| Learned $\eta$ | `usq` | 13.6 ± 3.2 | 0.598 ± 0.046 | 0.471 ± 0.103 | 0.315 ± 0.059 | 1.0000 |
| Learned $\eta$ | `usq_iso` | **14.7 ± 2.9** | **0.652 ± 0.044** | **0.536 ± 0.075** | **0.432 ± 0.050** | **0.0367** |
| Learned $\eta$ | `unit_ema` | 11.1 ± 3.6 | 0.391 ± 0.082 | 0.165 ± 0.025 | 0.086 ± 0.013 | 0.0122 |
| Learned $\eta$ | `unit_spec` | 14.2 ± 2.8 | 0.401 ± 0.089 | 0.160 ± 0.014 | 0.088 ± 0.013 | 0.0122 |
| Forced $\eta=0$ | `unit` | 6.3 ± 0.8 | 0.303 ± 0.103 | 0.135 ± 0.070 | 0.055 ± 0.042 | 0.4034 |
| Forced $\eta=0$ | `usq` | 6.4 ± 0.8 | 0.016 ± 0.018 | 0.013 ± 0.009 | 0.028 ± 0.013 | 1.0000 |
| Forced $\eta=0$ | `usq_iso` | 9.0 ± 1.0 | 0.064 ± 0.028 | 0.039 ± 0.021 | **0.100 ± 0.043** | **0.0122** |
| Forced $\eta=0$ | `unit_ema` | 23.4 ± 4.0 | **0.435 ± 0.130** | **0.154 ± 0.018** | 0.078 ± 0.024 | **0.0122** |
| Forced $\eta=0$ | `unit_spec` | **24.9 ± 4.4** | 0.362 ± 0.139 | 0.134 ± 0.036 | 0.079 ± 0.016 | **0.0122** |

  *Takeaway:* With learned momentum ($\eta > 0$), `usq_iso` is the best drop-in upgrade (+37% relative recall over `usq` at $N=128$, two-sided Mann–Whitney $p = 0.0367$). When $\eta = 0$, `usq`'s saturation factor $\psi_c(\|S\|)$ under-writes badly (0.016 at $N=32$ vs 0.303 for `unit`); dropping $\psi_c$ in `unit_ema` and `unit_spec` keeps both high rank (3.7x–4.0x) and recall.

- **Tiny Shakespeare 2-layer char-LM (Exp. 6, 2 seeds, 1,024-char stream):** `raw` diverges on both seeds (steps 150 and 16). Bounded rules all land at 3.441–3.458 val BPC, with `unit_spec` finishing at the highest Layer-0 long-stream rank (26.9 mean vs 22.4 for `usq` and 23.5 for `unit`).

- **What didn't work:** Adding `ema` or `iso` to raw un-orthogonalized gradients (`ortho_proj`, `iso_gram`) still collapses (pr ~ 1.0–1.1 in the smoke test), so Newton–Schulz conditioning is still needed. In the 2-layer LM, uniform $\lambda_{\text{iso}} = 0.25$ on `usq_iso` improved Layer-0 rank (22.4 → 24.9) but lowered Layer-1 rank (21.5 → 18.3).

![Capacity stress test](paper/figures/fig5_capacity_stress.png)

## Repo Layout

- `scripts/`
  - `memory.py` — `DeepTTTMemory`, `newton_schulz_5`, `spectral_isotropy_grad`, `participation_ratio`, and all 13 write rules (`VALID_RULES`)
  - `models.py` — `CausalWindowAttention`, `TTTBlock`, `MiniTTTModel`
  - `tasks.py` — correlated AR(1) stream generator and storage-after-stream KV retrieval test
  - `run_experiments.py` — smoke test plus Exp. 1 (divergence), Exp. 2 (collapse & storage), Exp. 3 ($\lambda_{\text{iso}}$ ablation)
  - `run_followup.py` — Exp. 4 (`unit` vs `unit_ema` vs `unit_iso` vs `unit_spec`)
  - `run_capacity_and_realdata.py` — Exp. 5 (N=32/64/128, 5 seeds, Mann–Whitney U) and Exp. 6 (2-layer Tiny Shakespeare char-LM)
  - `plot_results.py` — regenerates summary tables and `fig1`–`fig3` from the JSON logs
- `results/` — raw JSON outputs (`exp1_divergence.json` through `exp6_real_lm.json`)
- `paper/` — `main.tex`, `main.pdf`, and `figures/` (`fig1`–`fig6`)
- `data/tinyshakespeare.txt` — dataset used in Exp. 6 (auto-downloaded if missing)
- `papers_import/` — `references.bib` and the reference copy of Léger et al. (arXiv:2612.29065v1)

## Running

Needs Python 3.10+, PyTorch (CUDA optional but much faster), NumPy, and Matplotlib. Run everything as a module from the repo root:

```bash
# Quick check (100 steps, 6 rules)
python -m scripts.run_experiments --mode smoke

# Exp. 1, 2, 3 (writes JSONs to results/)
python -m scripts.run_experiments --mode divergence
python -m scripts.run_experiments --mode main
python -m scripts.run_experiments --mode ablation
# or all three:
python -m scripts.run_experiments --mode all

# Exp. 4 (unit follow-up)
python -m scripts.run_followup

# Exp. 5 (N=32/64/128 stress test) and Exp. 6 (Tiny Shakespeare char-LM)
python -m scripts.run_capacity_and_realdata

# Print tables & regenerate fig1–fig3 from existing JSONs
python -m scripts.plot_results
```

Note: `plot_results.py`, `run_followup.py`, and `run_capacity_and_realdata.py` save generated PNGs to `./figures/` by default; the figures referenced by the paper are committed under `paper/figures/`.

## Limitations

- Single 16 GB GPU, compact models (<2M parameters), short training runs (300–400 steps). Nothing here has been tested at 20M–100M+ scale.
- $\lambda_{\text{iso}}$ is currently fixed across layers.
- Still relies on 5-step Newton–Schulz for conditioning the incoming write (the two-matmul isotropy term itself adds little time on top of `usq`).

## Citation

If you use this code or logs, please also cite Léger et al. (2027), whose stability analysis and testbed design this work builds on.

```bibtex
@misc{shabani2026tttiso,
  title  = {Breaking Silent Collapse in Deep Test-Time-Training Memories: SVD-Free Spectral Isotropy and Direction Repulsion},
  author = {Shabani, Laerti},
  year   = {2026},
  url    = {https://github.com/Feonixid/TTT-Iso}
}

@inproceedings{leger2027stability,
  title     = {Stability of Deep Test-Time-Training Memories: Divergence and Silent Collapse},
  author    = {L{\'e}ger, Joseph and Planquart, Amaury and Ng, Lai Xing and Lim, Joo Hwee and Jouffrais, Christophe and Cottereau, Benoit R and Xu, Qianli},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {arXiv:2612.29065v1}
}
```
