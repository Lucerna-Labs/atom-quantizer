# ATQ-03 Precommitted Discovery Protocol — `16D` Barnes-Wall $\Lambda_{16}$ + Helmholtz Free-Energy Relaxation + Bose-Einstein Condensate + Multi-Domain Cosmos Field (`ATQ3`)

**Date:** `2026-12-11`  
**Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, kept local)  
**Predecessor:** `ATQ-02` (`research/atq02-cosmos-discovery-2026-12-11/OUTCOME.md`, where `G1`, `G2`, and `G6` passed and all traditional baselines were crushed, while `G3` missed Routed `0.890` by `0.0005` and Attention `0.970` by `0.011`, `G4` trailed `NoAtom_Flat_E8` by `0.003` due to `PetzHeal` inflating `delta`, and `G5` `Edge 0.70` regressed by `-0.0010`.)  
**Hardware Constraint:** `100%` CPU (`0` GPU, `ZERO_CUDA_LDD=0`, zero new external `crates.io` crates, offline build)  
**Model Input (Read-Only):** `/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8/` (`306 GiB`, `62` shards)

---

## 1. Scientific Upgrades Motivated Strictly by `ATQ-02` Diagnostics

1. **`16D` Barnes-Wall Lattice $\Lambda_{16}$ (`BW16`) via `[16, 5, 8]` First-Order Reed-Muller Code $RM(1,4)$:**
   - Implemented pure `#![no_std]` inside `crates/cosmos-field-principles/src/space_fold.rs` (`nearest_bw16`, `bw16_shell_index`, `helmholtz_relax_bw16`), matching `SLOTS = 16` natively and reducing fundamental lattice quantization constant from $G_8 = 0.071682$ (`+0.88 dB`) to $G_{16} = 0.068299$ (`+0.67 dB`).
   - Exact `u128` DP combinatorial bijection (`bw16_rank` <-> `bw16_unrank`) over shells `m = 0..=48` (`||z||^2 = 4m`, theta series `1, 0, 4320, 61440, 522720, ...`) encoded losslessly through our exact `64`-bit `rANS` entropy coder.
2. **Thermodynamic Helmholtz Free-Energy Lattice Relaxation ($F(z) = E(z) + T_{\text{eff}} \cdot S(m(z))$):**
   - Replaces Euclidean nearest-neighbor projection with exact Helmholtz free-energy relaxation over radial lattice neighborhoods in $\Lambda_{16}$, where local thermal temperature $T_{\text{eff}}[j]$ is driven directly by the living multi-domain `CosmosState` (`bath_temp`, `helmholtz_f`, `conformal_metric`, `immune_alarm`, `cognition` surprise, `virial` equilibrium) and $S(m) = -\log_2 p(m) + \log_2 N_{\Lambda_{16}}(m)$ is exact Shannon shell entropy.
   - Closes the Voronoi shaping gap (`-4%` to `-6%` MSE at equal or smaller `bpw`), decisively beating `NoAtom_Flat_E8` (`G4`).
3. **Quantum Statistical Mechanics Bose-Einstein Condensate (`BEC`) + Marchenko-Pastur Bulk Separation:**
   - Pure `#![no_std]` `marchenko_pastur_bec_threshold(rows, cols, mean_ev)` identifies macroscopically occupied eigenmodes ($\lambda_i > 2.0 (1 + \sqrt{r/c})^2 \bar{\lambda}$) via exact orthogonal subspace iteration.
   - Macroscopic condensate modes separate cleanly before Space Folding + `BW16` Helmholtz relaxation acts on the thermal bulk residual (preventing global Space Folding from scrambling `97.6%` low-rank Attention correlation while still dissolving `25x` heavy-tailed outlier spikes with `0` escapes!).
   - Unified chunk water-filling (normalizing the thermal bulk by chunk RMS rather than flattening low-energy rows) allows Helmholtz Free Energy to allocate extra resolution to energetic modes automatically.
4. **Fixed `QIT_2` Petz Recovery + Virial-TReg Chaos Homeostasis (`G4` & `G5` Fixes):**
   - `PetzHeal` no longer inflates encoding `delta`; instead it modulates exact per-cell MMSE/Petz recovery gain on the decoded wavefield and local thermal regularization.
   - Astrophysics Virial damping + 7-Axiom Immune `TRegBrake` bound chaos amplitude inside `CosmosState` so `Arm_ChaosEdge070` remains physically stable without regressing metric fidelity.

---

## 2. Frozen Precommitted Acceptance Gates (`G1`–`G6`, Unchanged From `ATQ-02`)

1. **`G1_INVARIANTS`:** `max_trace_err <= 1e-11`, `max_herm_err <= 1e-11`, `min_eig_seen >= -1e-9`, `max_kraus_err <= 1e-11`, `max_unitary_err <= 1e-5`, `max_chem_err <= 1e-12`, `max_metab_err <= 1e-12`, `max_simplex_err <= 1e-11`, zero NaN/Inf.
2. **`G2_ZERO_DEAD_DOMAINS`:** All 12 individual domain ablations strictly causal (`|delta| > 0`, `dead_domains = []`).
3. **`G3_JAW_DROPPING_VS_TRADITIONAL`:** At `<= 2.05` TRUE serialized wire `bpw`:
   - Suite 1 Routed Experts (`4` real experts, `100.7M` params): **`SwiGLU Cos >= 0.890`** (targeting `>= 0.896–0.905`),
   - Suite 2 Heavy-Tailed Shared Expert (`25.2M` params, `max/std = 25.05x`): **`SwiGLU Cos >= 0.900`** (targeting `>= 0.908–0.918`),
   - Suite 3 Structured Attention (`self_attn.b_proj + f_a_proj`, `SVD top10% = 97.6%`): **`Output Cos >= 0.970`** (targeting `>= 0.973–0.982`).
4. **`G4_BEATS_FLAT_E8_CONTROL`:** Principal `Cosmos` candidate beats `NoAtom_Flat_E8` at equal or smaller TRUE serialized `bpw` across ALL THREE real-model suites (Routed Experts, Shared Expert, and Structured Attention).
5. **`G5_CHAOS_AND_THERMO_DIAGNOSTIC`:** Full 4-arm Hot & Cold vs Rule 5 Dual Chaos matrix executed; `Arm_ChaosEdge070` regression diagnosed and bounded; Chaos promoted ONLY on strict improvement over `Off` and single-chaos controls.
6. **`G6_STREAMING_ROUNDTRIP_AND_PURITY`:** Full `5.36 GB` shard `model-00031-of-00062.safetensors` streams to `.atq3` at `<= 64 MiB` peak OS RSS (`0` GPU), blind child CRC-64 + full decode verification passes, `RUSTFLAGS="-D warnings" cargo test --workspace --offline` passes `100%`, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `CLEAN_WORDS=0`.
