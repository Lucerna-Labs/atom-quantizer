# ATQ-06 Precommitted Protocol: Higher-Dimensional Eigen-Sheet Tensor Folding (`ATQ-06A`) + Gravity/Pauli/Antimatter Annihilation (`ATQ-06B`)

- **Date:** 2026-12-11
- **Project:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only)
- **Baseline to Beat:** Committed `ATQ-05` (`c16faeefb44364836c2864abf8f4591dd9345888`, `6/6` gates PASS):
  - Suite 1A (4 real `GLM-5.3-Flash` Layer-10 experts, correlated activations, `2.0393 bpw`): `LinOutCos = 0.98664` (`NMSE = 0.02655`), `SwiGLUCos = 0.93910` (`NMSE = 0.11827`).
  - Suite 1B (100% data-free held-out real `embed_tokens`, `2.0304 bpw`): `LinOutCos = 0.97003` (`NMSE = 0.05909`), `SwiGLUCos = 0.90849` (`NMSE = 0.17493`).
  - Suite 1C (worst-case isotropic $H=I$, `2.0445 bpw`): `SwiGLUCos = 0.90052`.
  - Suite 2 (`2.5304 bpw`): `LinOutCos = 0.99168`, `SwiGLUCos = 0.96843` (`NMSE = 0.06224`).

---

## 1. Scientific Motivation & Pre-Code Falsifier Findings

Empirical measurement across `16` real `GLM-5.3-Flash` Layer-10 experts (`402.7M` params) established:
1. **Cross-expert elementwise averaging is zero-signal** (`mean_expert_energy_frac = 0.0625 = 1/16`, `pairwise_cos <= 0.001`), and raw weight-only shared column eigen-basis on held-out Expert 8 gives only `0.015 dB` (`H = I`) — insufficient to pay for basis storage.
2. **Higher-Dimensional Riemannian Eigen-Sheet Tensor Folding (`ATQ-06A`) is MASSIVE signal:**
   - Rotating input coordinates into the exact shared orthogonal eigen-sheet $V_H$ of the layer metric $H = V_H \Lambda V_H^T$ (`W_folded = W V_H`), then unfolding mathematically at observation time via `x_folded = V_H^T x` (`W_folded x_folded = W x`), reduces spectral flatness:
     - **Suite 1B (100% Data-Free `embed_tokens`):** $\kappa_{\text{diag}} = 0.9993 \to \kappa_{\text{eig}} = 0.5986$ (**`+2.23 dB`**, `-40.1%` predicted linear error!).
     - **Suite 1A (Correlated Layer-10 Activations):** $\kappa_{\text{diag}} = 0.3563 \to \kappa_{\text{eig}} = 0.2823$ (**`+5.49 dB`** total, `-20.8%` additional linear error below `ATQ-05`!).
   - Amortized storage of ONE shared `4096 x 4096` FP16 eigen-sheet $V_H$ across all `288` Layer-10 experts (`7.25B` expert params) is strictly **`0.03704 bpw`**, which MUST be charged into `ATQ-06A`'s total `bpw` budget (`<= 2.05 bpw` total!).
3. **Gravity + Pauli Degeneracy + Matter/Antimatter Annihilation (`ATQ-06B`):**
   - Real `GLM-5.3-Flash` Expert 0 shows `7.1×` above-random same-neuron `(gate_k, up_k)` coupling (`std(cos) = 0.1106`, `max |cos| = 0.4978`, `17.5%` pairs `|cos| > 0.15`), enabling paired Matter/Antimatter symmetric-antisymmetric Lorentz rotation ($w^+_k = (g_k + s_k u_k)/\sqrt{2}$, $w^-_k = (g_k - s_k u_k)/\sqrt{2}$), PLUS Gravitational Jeans-Collapse + Pauli Degeneracy free-energy relaxation inside the `24D` Leech lattice quantizer.
   - Pre-code falsifier predicts modest gain (`~0.026 dB` from `gate`/`up` pairing alone), so `ATQ-06B` is tested strictly sequentially on top of `ATQ-06A` with a hard **Keep-or-Remove** rule.

---

## 2. Strict Keep-or-Remove Decision Rules (Frozen Before Coding)

1. **`ATQ-06A` (Eigen-Sheet Tensor Folding) — Keep ONLY if ALL hold at TOTAL `bpw <= 2.05` (strictly including `0.03704 bpw` amortized FP16 basis overhead!):**
   - **Suite 1A (4 experts):** Strictly beats `ATQ-05` (`SwiGLUCos >= 0.9430` vs `0.9391`, `LinOutCos >= 0.9890` vs `0.9866`).
   - **Suite 1B (100% Data-Free `embed_tokens`, 4 experts):** Massive jump over `ATQ-05` (`LinOutCos >= 0.9780` vs `0.9700`, `SwiGLUCos >= 0.9220` vs `0.9085`).
   - **Suite 1C (Isotropic $H=I$):** Self-gates cleanly (`V = I`, `0` overhead, `SwiGLUCos >= 0.900`).
   - **Suite 2 (`<= 2.55 bpw` total including basis):** Strictly beats `ATQ-05` (`SwiGLUCos >= 0.9710` vs `0.9684`).
   - **Suite 4 (Streaming `.atq6` CPU SwiGLU GEMV):** Observation-time unfolding (`x_fold = V_H^T x`) matches dense decode within `<= 1e-4` at `<= 64 MiB` peak OS RSS (`0` GPU).
   - If `ATQ-06A` fails to beat `ATQ-05`, revert `ATQ-06A` completely.

2. **`ATQ-06B` (Gravity + Pauli Degeneracy + Matter/Antimatter Annihilation) — Keep ONLY if it strictly beats the best prior (`ATQ-06A` or `ATQ-05`) at equal or lower total `bpw`:**
   - Must deliver a clear real gain (`>= +0.0010` `SwiGLUCos` OR `>= 1.5%` relative `SwiGLU NMSE` reduction at `<=` same total `bpw`) on Suite 1A AND Suite 1B without hurting Suite 1C or Suite 2.
   - If `ATQ-06B` adds nothing (`< +0.0010` `SwiGLUCos` or regresses), **REMOVE `ATQ-06B` cleanly** (while preserving the honest measurement receipt in `OUTCOME.md`) and keep the pure winning system.

3. **Zero-GPU & Purity Gates (Mandatory for any kept code):**
   - Pure `#![no_std]` zero-dependency math in `crates/cosmos-field-principles/src/projective.rs`, `DOMAIN_LEAK=0`, `ZERO_CUDA_LDD=0`, `CLEAN_WORDS=0`, `RUSTFLAGS="-D warnings" cargo test --workspace --offline` `100%` PASS.
