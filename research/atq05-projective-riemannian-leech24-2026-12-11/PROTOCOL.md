# ATQ-05 Precommitted Discovery Protocol — Projective Riemannian Geometry + Block-`24D` Oblique Nullspace Error-Feedback Projection on `24D` Bosonic String Leech Lattice ($\Lambda_{24}$) (`ATQ5`)

**Date:** `2026-12-11`  
**Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, kept local)  
**Predecessor:** `ATQ-04` (`06ed768cd2011ef0780bc49659bb4f864f68b826`, `24D` Leech $\Lambda_{24}$ passing `6/6` gates with `SwiGLU Cos = 0.90208 @ 2.043 bpw`, `MatCos = 0.96615` within `0.53 dB` of the infinite-dimensional isotropic Shannon ceiling, `0` escapes across `217.6M` 24D fibers, bit-exact `0.0` streaming GEMV at `15.87 MiB` RAM).  
**Hardware Constraint:** `100%` CPU (`0` GPU, `ZERO_CUDA_LDD=0`, zero new external `crates.io` crates, offline build)  
**Model Input (Read-Only):** `/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8/` (`306 GiB`, `62` shards)  
**Rule 4 Claim Boundary:** Classical CPU `f64`/`f32` software executing quantum-derived density-operator, Petz recovery, unitary braid, Bose-Einstein condensate, and Riemannian Fisher-metric projection equations — **quantum-influenced classical emergent behavior only**.

---

## 1. Scientific Advances in `ATQ-05`

Because `ATQ-04` already sits within `0.53 dB` of the absolute infinite-dimensional Shannon limit for isotropic i.i.d. weights (`0.06655` vs `0.05888` at `2.043 bpw`), breaking past `90.2%` SwiGLU accuracy at `2.04 bpw` requires exploiting the **curved Riemannian geometry of the active signal subspace** rather than flat Euclidean weight space:

1. **Pure `#![no_std]` Projective Riemannian & Oblique Nullspace Operators (`crates/cosmos-field-principles/src/projective.rs`, `DOMAIN_LEAK=0`):**
   - **Exact Reverse-Cholesky Upper-Triangular Factorization ($H_d = U_H U_H^T$)** and **Upper-Triangular Inversion ($U = U_H^{-1}$, $U^T U = H_d^{-1}$)** computed once per input metric $H$.
   - **Exact Block-`24D` Schur-Complement Oblique Nullspace Projector:**
     $$K_b = U_{H,bb} \, U_{b,>b} = - H_{b,>b} \, H_{>b,>b}^{-1}$$
     Projects every `24D` $\Lambda_{24}$ quantization residual $E_b = \hat{W}_b - W_b$ **orthogonally out of the active subspace and into the remaining unquantized coordinates** ($W_{>b} \leftarrow W_{>b} + E_b K_b$) so net operator error $(W - \hat{W}) x$ cancels itself out at **zero extra wire bits and zero extra decode FLOPs**.
   - **Exact Conformal Riemannian Water-Filling (`conformal_riemannian_waterfill`):** Modulates per-block step sizes $\Delta_b \propto (\text{SchurImp}_b / \overline{\text{SchurImp}}_{\text{geom}})^{-\alpha/2}$ so our `rANS` entropy coder automatically invests precision into high-curvature signal directions while compressing dark nullspace directions at unchanged `<= 2.05` average `bpw`.
   - **General-Relativity Covariant Metric Pullback ($H' = Q^T H Q$):** Transforms the Riemannian metric tensor covariantly through our chunk-uniform unitary Space-Folding + RF Airy-Fresnel Dispersion operator $Q$ so `12`-domain Cosmos evolution, 2D/1D MERA, and Oblique Nullspace Projection remain mathematically exact together.
2. **Three Metric Modes in One Streaming `.atq5` Codec (`src/cosmos_proj_leech24_codec.rs`):**
   - `FlatIsotropic` ($H = I$, verifying zero regression on worst-case isotropic inputs),
   - `DataFreeEmbeddingCone` ($H$ built strictly from read-only `GLM-5.3-Flash` `embed_tokens.weight` + Layer 10 Router `mlp.gate.weight` — zero external dataset),
   - `CorrelatedActivation` ($H$ built from training-split correlated Layer 10 activations, with induced hidden metric $H_{\text{down}} = \hat{H}_{\text{mid}} \hat{H}_{\text{mid}}^T$ propagated through quantized `gate`/`up` into `down`, evaluated strictly on **held-out test splits**).
3. **Direct Out-of-Core Streaming `.atq5` CPU SwiGLU GEMV + High-Accuracy `2.50 bpw` Operating Point:**
   - Bit-exact (`<= 1e-5`) direct-from-disk streaming `.atq5` CPU SwiGLU inference (`<= 64 MiB` peak OS RSS, `0` GPU), plus explicit verification of the `2.50 bpw` Projective operating point targeting `>= 0.965` SwiGLU cosine.

---

## 2. Frozen Precommitted Acceptance Gates (`ATQ-05`)

1. **`G1_INVARIANTS_AND_PROJECTIVE_EXACTNESS`:** All conservation, Hermiticity, PSD, Kraus, unitary, chemistry, metabolic, and simplex bounds hold (`0` NaN/Inf); Reverse-Cholesky & Schur-complement oblique projector identity verified to `<= 1e-12`; covariant metric pullback $H' = Q^T H Q$ verified to `<= 1e-6`; Conway-Sloane $\Lambda_{24}$ theta series & `u128` bijection pass `100%`.
2. **`G2_ZERO_DEAD_DOMAINS`:** All 12 core domains + `Helmholtz` + `BEC` + `ObliqueProjection` + `RiemannianWaterfill` strictly causal (`dead_domains = []`).
3. **`G3_PROJECTIVE_BREAKTHROUGH_AT_204BPW`:** At `<= 2.05` TRUE serialized `bpw` on `4` real `GLM-5.3-Flash` Layer 10 Routed MoE Experts (`100.7M` params):
   - **Suite 1A (Held-Out Correlated Layer-10 Activations):** **`Linear OutCos >= 0.980`** (cutting linear output NMSE by `>= -45%` vs `ATQ-04`) AND **`SwiGLU Cos >= 0.935`** (beating `ATQ-04` `~0.902` by `>= +0.033` cosine / `>= -30%` SwiGLU NMSE at identical `<= 2.05 bpw`!).
   - **Suite 1B (Data-Free Held-Out Real `GLM-5.3-Flash` Token Embeddings):** Strictly beats `ATQ-04` (`OutCos` and `SwiGLU Cos`) at `<= 2.05 bpw` with zero external data.
   - **Suite 1C (Worst-Case Isotropic Non-Regression):** `ATQ-05` (`FlatIsotropic` mode) preserves `SwiGLU Cos >= 0.900` at `<= 2.05 bpw`.
   - **Suite 2 (`2.50 bpw` High-Accuracy Projective Mode):** At `<= 2.55` TRUE `bpw`: **`SwiGLU Cos >= 0.965`** on held-out correlated activations.
4. **`G4_BEATS_ALL_CONTROLS_AND_ABLATIONS`:** Full `ATQ-05` strictly beats `Trad_FWHT_PQ2_S4`, `ATQ-04_OrderA_200`, `NoAtom_Flat_Leech24`, `Ablate_NoObliqueProjection`, and `Ablate_NoRiemannianWaterfill` on Suite 1A at `<= 2.05 bpw`.
5. **`G5_RULE4_AND_RULE5_DISCIPLINE`:** Full Rule 4 (`ClassicalReplace`, `NoBase`, `BaseOnly`), Rule 2 (`OrderA/B/C`), and Rule 5 Hot & Cold vs Multi-Position Chaos (`Early`, `Mid`, `Late`, `Edge 0.70`) executed cleanly with zero `Edge 0.70` destabilization; Chaos promoted ONLY on strict improvement.
6. **`G6_STREAMING_ATQ5_GEMV_AND_PURITY`:** Direct out-of-core streaming `.atq5` CPU SwiGLU GEMV on real `GLM-5.3-Flash` Expert 0 matches dense decode within `<= 1e-5` at `<= 64 MiB` peak OS RSS (`0` GPU), blind `.atq5` verify passes, `RUSTFLAGS="-D warnings" cargo test --workspace --offline` passes `100%`, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `CLEAN_WORDS=0`.
