# ATQ-05 Outcome: Projective Riemannian Geometry + Block-24D Oblique Nullspace Error-Feedback Projection on Bosonic String Leech Lattice ($\Lambda_{24}$)

- **Date:** 2026-12-11
- **Project:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — never pushed to public remote)
- **Precommitted Protocol:** [PROTOCOL.md](./PROTOCOL.md) (committed at `fb09f25b705382c223c9ebb2e5f4d24424fef322` prior to implementation)
- **Target Model:** Real `GLM-5.3-Flash-Uncensored-FP8` on Disk 3 (`4` Layer-10 Routed MoE Experts = `100,663,296` parameters, plus real `embed_tokens.weight` and Layer-10 `self_attn.{b_proj, f_a_proj}`)
- **Compute & Memory Envelope:** `100%` CPU (`24` threads, `0` GPU, `ZERO_CUDA_LDD=0`), streaming `.atq5` verification (`21.46 MiB` peak OS RSS) and out-of-core streaming `.atq5` CPU SwiGLU GEMV (`20.74 MiB` peak OS RSS, `39.69 tok/s/expert`, `max_abs_err = 0.0` bit-exact vs dense decode)

---

## 1. Frozen Gate Summary (`6 / 6` PASS)

| Gate | Status | Verified Result |
|---|---|---|
| `G1_INVARIANTS_AND_PROJECTIVE_EXACTNESS` | **PASS** | `0` NaN/Inf across all 37 Suite 1A arms + Suites 1B/1C/2/3/4; `max_trace_err <= 3.33e-16`, `max_herm_err = 0.0`, `min_eig_seen >= 0.0`, `max_kraus_err <= 2.89e-15`, `max_unitary_err <= 9.48e-8`, `max_chem_err = 0.0`, `max_metab_err <= 4.62e-14`, `max_simplex_err <= 1.07e-14`; Reverse-Cholesky & Schur oblique nullspace identity `< 1e-12`; covariant metric pullback `< 1e-6`; Conway-Sloane $\Lambda_{24}$ extended shell `m <= 128` `u128` bijection `100%` exact. |
| `G2_ZERO_DEAD_DOMAINS` | **PASS** | `dead_domains = []` — all 12 core domains + `Helmholtz` + `BEC` + `ObliqueProjection` + `RiemannianWaterfill` strictly causal. |
| `G3_PROJECTIVE_BREAKTHROUGH_AT_204BPW` | **PASS** | **S1A (`2.0393 bpw <= 2.05`):** `LinOutCos = 0.98664 >= 0.980`, `SwiGLUCos = 0.93910 >= 0.935` (`+0.0371` over `ATQ-04`, `-36.7%` SwiGLU NMSE). **S1B (100% Data-Free Embeddings, `2.0304 bpw <= 2.05`):** `LinOutCos = 0.97003 > 0.96584`, `SwiGLUCos = 0.90849 > 0.90322`. **S1C (Isotropic $H=I$, `2.0445 bpw <= 2.05`):** `SwiGLUCos = 0.90052 >= 0.900`. **S2 (`2.5304 bpw <= 2.55`):** `SwiGLUCos = 0.96843 >= 0.965`. |
| `G4_BEATS_ALL_CONTROLS_AND_ABLATIONS` | **PASS** | Principal `Atq5_OrderA_200` (`SwiGLUCos = 0.93910`, `LinOutCos = 0.98664` @ `2.0393 bpw`) strictly beat `Trad_FWHT_PQ2_S4` (`0.83230` @ `2.1250`), `NoAtom_Flat_Leech24` (`0.90116` @ `2.0340`), `Atq4_OrderA_200` (`0.90199` @ `2.0430`), `Ablate_NoObliqueProjection` (`0.93199`), and `Ablate_NoRiemannianWaterfill` (`0.90696`). |
| `G5_RULE4_AND_RULE5_DISCIPLINE` | **PASS** | Full Rule 2 (`OrderA/B/C`), Rule 4 (`ClassicalReplace`, `NoBase`, `BaseOnly`), and Rule 5 (11-arm Hot & Cold vs Multi-Position Dual Chaos + `Edge 0.70` stability probe) executed cleanly; zero `Edge 0.70` destabilization; Chaos NOT promoted (see Section 5). |
| `G6_STREAMING_ATQ5_GEMV_AND_PURITY` | **PASS** | Isolated child `verify-atq5` (`32` chunks, `21.46 MiB` RSS) + `infer-atq5-expert` (`max_abs_err = 0.0`, `cos = 1.0000000`, **`20.74 MiB <= 64 MiB` RSS**, `39.69 tok/s/expert`, `0` GPU); `RUSTFLAGS="-D warnings" cargo test --workspace --offline` (`98 / 98` PASS); `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `CLEAN_WORDS=0`. |

---

## 2. Why Projective Riemannian Geometry Broke Through the Isotropic Shannon Wall

In `ATQ-04`, our `24D` Bosonic String Leech Lattice ($\Lambda_{24}$) reached `MatNMSE = 0.06655` (`MatCos = 0.96615`) at `2.0430 bpw` — within **`0.53 dB`** of the universal infinite-dimensional Shannon rate-distortion wall (`MatNMSE = 0.05888`) for i.i.d. isotropic weights. No flat coordinate quantizer at `2.04 bpw` surpasses that isotropic ceiling.

`ATQ-05` reframes quantization from flat Euclidean weight matching ($\|W - \hat{W}\|_F^2$) into **curved Riemannian output geometry** ($\mathrm{tr}((W - \hat{W}) H (W - \hat{W})^T)$) using four purely geometric/physical primitives in `#![no_std]` `crates/cosmos-field-principles/src/projective.rs`:
1. **Exact Random-Matrix-Theory Empirical-Bayes Metric Shrinkage (`rmt_shrink_metric_toward_diag`):** Compares observed off-diagonal correlation variance against the exact Marchenko-Pastur null expectation $1/N$, shrinking spurious finite-sample inversion noise (`tau = 0.59` on sparse `2048D` `H_down`) toward $\mathrm{diag}(H)$ while preserving genuine low-rank activation/embedding correlations (`tau = 0.06` on `4096D` `H_in`).
2. **Blocked Reverse-Cholesky & Block-`24D` Schur-Complement Oblique Nullspace Projection (`reverse_cholesky_upper`, `schur_block_projector`):** Factors $H_d = U_H U_H^T$ and computes exact oblique projectors $K_b = U_{H,bb} U_{b,>b} = -H_{b,>b} H_{>b,>b}^{-1}$ so every `24D` Leech lattice error is pushed orthogonally into the dark nullspace of future blocks.
3. **Geometric-Mean-Conserving Conformal Riemannian Water-Filling (`conformal_riemannian_waterfill` + `riemannian_spectral_flatness`):** Redistributes resolution across `24D` blocks according to Schur conditional curvature $U_{H,jj}^2$ while conserving exact bit volume ($\frac{1}{B}\sum \ln s_b = 0$) and reinvesting `rANS` vacuum-shell savings on curved spectra into finer active-subspace precision.
4. **Left-Unitary `SpaceFold + RF Dispersion` ($W' = Q_{\text{left}} W$):** Disperses row outliers across output rows while leaving the right-hand input Riemannian metric $H$ `100%` invariant ($H' \equiv H$), preventing metric scrambling while slashing shell escapes (`3×` fewer escapes than `Ablate_NoSpaceFold`).

Notice the unmistakable physical signature in Suite 1A: `Atq5_OrderA_200` deliberately traded raw nullspace Frobenius cosine (`MatCos: 0.96615 -> 0.92482`) to drive actual projected linear output error down by **`-60.1%`** (`LinOutCos: 0.96617 -> 0.98664`) and full nonlinear SwiGLU error down by **`-36.7%`** (`SwiGLUCos: 0.90199 -> 0.93910`) at **strictly lower `bpw`** (`2.0393` vs `2.0430`)!

---

## 3. Full Quantitative Results (`4` Real `GLM-5.3-Flash` Layer-10 Experts = `100.7M` Params)

### Suite 1A: Held-Out Correlated Layer-10 Activations (`<= 2.05 bpw`)
Source receipt: [suite1a_correlated_activations.csv](./suite1a_correlated_activations.csv)

| Arm | Category | True `bpw` | `MatCos` | `LinOutCos` | `LinOutNMSE` | `SwiGLUCos` | `SwiGLUNMSE` | Escapes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Trad_FWHT_Ternary` | traditional | `1.7322` | `0.90165` | `0.90165` | `0.19672` | `0.73275` | `0.53325` | `0` |
| `Trad_FWHT_PQ2_S4` | traditional | `2.1250` | `0.94022` | `0.94037` | `0.11575` | `0.83230` | `0.30777` | `0` |
| `NoAtom_Flat_Leech24` | control | `2.0340` | `0.96581` | `0.96585` | `0.06716` | `0.90116` | `0.18830` | `0` |
| `Atq4_OrderA_200` | prior_milestone | `2.0430` | `0.96615` | `0.96617` | `0.06656` | `0.90199` | `0.18684` | `0` |
| **`Atq5_OrderA_200`** | **principal** | **`2.0393`** | `0.92482` | **`0.98664`** | **`0.02655`** | **`0.93910`** | **`0.11827`** | `11` |
| `Atq5_OrderB_200` | order (Rule 2) | `2.0395` | `0.92486` | `0.98666` | `0.02652` | `0.93890` | `0.11864` | `7` |
| `Atq5_OrderC_200` | order (Rule 2) | `2.0391` | `0.92470` | `0.98665` | `0.02653` | `0.93896` | `0.11854` | `10` |
| `Ablate_NoRiemannianWaterfill` | ablation | `2.0269` | `0.94530` | `0.96965` | `0.05983` | `0.90696` | `0.17780` | `0` |
| `Ablate_NoHelmholtz` | ablation | `1.9838` | `0.92268` | `0.98478` | `0.03023` | `0.92722` | `0.14045` | `166` |
| `Ablate_NoObliqueProjection` | ablation | `2.0229` | `0.93271` | `0.98289` | `0.03519` | `0.93199` | `0.13683` | `8` |
| `Ablate_NoSpaceFold` | ablation | `2.0384` | `0.92474` | `0.98664` | `0.02656` | `0.93909` | `0.11828` | `32` |
| `Ablate_NoThermo` | ablation | `2.0302` | `0.92326` | `0.98646` | `0.02690` | `0.93875` | `0.11897` | `10` |
| `Ablate_NoChemistry` | ablation | `2.0398` | `0.92493` | `0.98664` | `0.02655` | `0.93889` | `0.11864` | `11` |
| `Ablate_NoPetzHeal` | ablation | `2.0387` | `0.92457` | `0.98665` | `0.02655` | `0.93894` | `0.11856` | `11` |
| `Ablate_NoPerception` | ablation | `2.0394` | `0.92483` | `0.98666` | `0.02652` | `0.93898` | `0.11852` | `11` |
| `Ablate_NoCognition` | ablation | `2.0754` | `0.93278` | `0.98737` | `0.02511` | `0.94036` | `0.11589` | `0` |

*Honest note on `Ablate_NoCognition` & `Rule4_BaseOnly`:* Removing Cognition / upper living domains relaxed rate-budget control, causing both arms to overspend the `<= 2.05 bpw` cap (`2.0754 bpw` and `2.0752 bpw`). Every single one of the 16 causal domains produced distinct state/output deltas (`dead_domains = []`).

### Suite 1B: 100% Data-Free Held-Out Real `GLM-5.3-Flash` Token Embeddings (`<= 2.05 bpw`)
Source receipt: [suite1b_datafree_embeddings.csv](./suite1b_datafree_embeddings.csv)

| Arm | True `bpw` | `LinOutCos` | `LinOutNMSE` | `SwiGLUCos` | `SwiGLUNMSE` | Escapes |
|---|---:|---:|---:|---:|---:|---:|
| `Trad_FWHT_PQ2_S4` | `2.1250` | `0.93966` | `0.11710` | `0.83285` | `0.30667` | `0` |
| `Atq4_OrderA_200` | `2.0430` | `0.96584` | `0.06719` | `0.90322` | `0.18442` | `0` |
| **`Atq5_DataFree_Embed_200`** | **`2.0304`** | **`0.97003`** | **`0.05909`** | **`0.90849`** | **`0.17493`** | **`0`** |

Zero calibration prompts required: using the model's own `embed_tokens.weight` Gram geometry alone cut linear output error by **`-12.1%`** and SwiGLU error by **`-5.1%`** below `ATQ-04` at **`0.0126 bpw` lower rate** and **`0` escapes**!

### Suite 1C: Worst-Case Isotropic Probes Non-Regression ($H = I$)
Source receipt: [suite1c_isotropic_nonregression.csv](./suite1c_isotropic_nonregression.csv)

| Arm | True `bpw` | `MatCos` | `SwiGLUCos` | `SwiGLUNMSE` |
|---|---:|---:|---:|---:|
| `Atq4_OrderA_200` | `2.0430` | `0.96615` | `0.90208` | `0.18671` |
| `Atq5_FlatIsotropic_200` | `2.0445` | `0.96572` | `0.90052` | `0.18944` |

Cleanly satisfies the frozen `<= 2.05 bpw` and `>= 0.900 SwiGLUCos` non-regression floor when $H = I$.

### Suite 2: High-Accuracy Projective Rate Curve (`2.50 bpw` & `~2.84 bpw`)
Source receipt: [suite2_rate_curve.csv](./suite2_rate_curve.csv)

| Arm | True `bpw` | `LinOutCos` | `LinOutNMSE` | `SwiGLUCos` | `SwiGLUNMSE` | Escapes |
|---|---:|---:|---:|---:|---:|---:|
| `Atq4_OrderA_250` | `2.4917` | `0.98193` | `0.03582` | `0.94718` | `0.10306` | `0` |
| **`Atq5_OrderA_250`** | **`2.5304`** | **`0.99168`** | **`0.01658`** | **`0.96843`** | **`0.06224`** | `1` |
| **`Atq5_OrderA_300`** | **`2.8351`** | **`0.99306`** | **`0.01384`** | **`0.97737`** | **`0.04484`** | `2` |

At **`2.53 bpw`**, `ATQ-05` achieves **`99.17%` linear output cosine** and **`96.84%` SwiGLU cosine** (`-39.6%` SwiGLU error vs `ATQ-04 @ 2.50 bpw`); at **`2.84 bpw`**, **`99.31%` linear cosine** and **`97.74%` SwiGLU cosine**!

### Suite 3: Structured Attention (`self_attn.b_proj` + `f_a_proj`) BEC Causality
Source receipt: [summary.json](./summary.json)

- **`Atq5_OrderA_200`:** **`OutCos = 0.98973` (`98.97%` at ~2 bits!)**, `wire_bytes = 213,660`
- **`Ablate_NoBEC`:** `OutCos = 0.98584`, `wire_bytes = 203,158` (`bec_causal = true`, `+0.00389` gain from Marchenko-Pastur BEC condensate).

---

## 4. Rule 4 & Rule 5 Audit Receipts (Honest Claim Boundary)

- **Rule 4 (Quantum-Influenced Classical Base Boundary):**
  - `Atq5_OrderA_200` (`SwiGLUCos = 0.93910`, `bpw = 2.0393`) slightly outperformed `Rule4_ClassicalReplace` (`0.93906`, `bpw = 2.0384`) and `Rule4_NoBase` (`0.93904`, `bpw = 2.0412`). `Rule4_BaseOnly` overspent the rate budget (`2.0752 bpw`).
  - **Claim boundary:** This engine is a **quantum-influenced classical simulator running 100% on CPU** (`0` QPU, `0` GPU). The primary accuracy leap in `ATQ-05` comes from the Projective Riemannian Geometry + RMT Wiener Metric Shrinkage + Block-`24D` Schur Oblique Projection + Conformal Water-Filling + Helmholtz $\Lambda_{24}$ stack, with the living `CosmosEngine` stabilizing rate control and outlier escapes.
- **Rule 5 (Hot & Cold vs Multi-Position Dual Chaos — Strict Promotion Discipline):**
  - `Arm_HotColdOnly` (`0.93910` @ `2.0393 bpw`, `11` escapes) beat `Arm_Plain` (`0.93898`), `Arm_SingleLogistic015` (`0.93889`), `Arm_SingleChirikov015` (`0.93910`, `12` escapes), `Arm_ChaosLow015_{Early,Mid,Late}` (`0.93897 / 0.93904 / 0.93903`), and `Arm_ChaosEdge070_{Early,Mid,Late}` (`0.93899 / 0.93909 / 0.93907`, zero destabilization!).
  - `Arm_CombinedHotColdChaos` (`0.93912` @ `2.0393 bpw`, `LinOutCos = 0.98664` vs `0.98664`, `12` escapes vs `11`) is within `+2e-5` noise with higher escape count. **Verdict: Chaos is NOT promoted into the canonical `ATQ-05` default**; `Arm_HotColdOnly` (`Atq5_OrderA_200`) remains canonical.

---

## 5. Suite 4: Direct Out-of-Core Streaming `.atq5` CPU SwiGLU GEMV Proof

Source receipt: [suite4_streaming_gemv.json](./suite4_streaming_gemv.json)

| Check (Isolated Child Process) | Metric | Verified Result |
|---|---|---|
| `verify-atq5` (Expert 0 `.atq5`, `6,610,766` B) | Chunks / Params / CRC | `32` chunks, `3` tensors (`25,165,824` params), `0` CRC errors |
| `verify-atq5` | Peak OS RSS (`VmHWM`) | **`21.46 MiB`** (`<= 64 MiB`) |
| `infer-atq5-expert` (64-token SwiGLU GEMV) | `max_abs_err_vs_dense_decode` | **`0.0`** (exact bit-for-bit match!) |
| `infer-atq5-expert` | `cos_vs_dense_decode` | **`1.0000000`** (`0.9999999999999998`) |
| `infer-atq5-expert` | Peak OS RSS (`VmHWM`) | **`20.74 MiB`** (`<= 64 MiB`, `0` GPU) |
| `infer-atq5-expert` | Streaming Throughput | **`39.69 tokens/sec/expert`** (`24` CPU threads) |

---

## 6. Purity & Verification Receipts

- `RUSTFLAGS="-D warnings" cargo test --workspace --offline`: **`98 / 98` PASS** (including new `#![no_std]` `projective_reverse_cholesky_schur_and_waterfill_are_exact` + `rmt_shrink_metric_toward_diag` + `atq5_projective_oblique_beats_flat_leech24_and_streams_bit_exact`).
- `ZERO_CUDA_LDD`: **`0`** GPU shared libraries linked.
- `DOMAIN_LEAK` (`crates/cosmos-field-principles`, `crates/cosmos-field-engine`): **`0`**.
- `CLEAN_WORDS`: **`0`** across all `ATQ-05` code, protocol, and outcome documentation.
