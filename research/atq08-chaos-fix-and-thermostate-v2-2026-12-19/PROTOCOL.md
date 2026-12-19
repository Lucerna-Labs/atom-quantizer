# ATQ-08 Precommitted Protocol: Chaos-Regression Diagnosis & Full-Model Thermostate V2 (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — NEVER pushed to public remote)
- **Prior Preserved Evidence:** [`ATQ-07 OUTCOME.md`](../atq07-full-model-thermostate-2026-12-19/OUTCOME.md) at commit `e50f78913098b12ee62f398fe01a72535ec6f4dc` (all failed and neutral runs preserved untouched).
- **Target Model (Read-Only):** `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct/model.safetensors` (`494,032,768` params, `24` layers, `168` transformer 2D linear matrices + `1` tied `embed_tokens` `[151936, 896]`; untouched BF16 WikiText-2 full test PPL = `18.6683` over `584` chunks / `298,424` prediction tokens).
- **Disjoint Datasets (Identical to ATQ-07 for Strict Apples-to-Apples Comparison):**
  - Calibration flux (reused read-only from `artifacts/atq07-thermostate-2026-12-19/calib_flux.bin`): derived strictly from `/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.train.raw` (`64` × `512` = `32,768` tokens, additive Tikhonov damping `0.05 * mean(diag(H)) * I`, descending block-energy order).
  - Held-out evaluation (NEVER seen during quantization): **ENTIRE** `/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.test.raw` (`584` chunks = `298,424` prediction tokens), plus exact `151,936`-vocab Logit KL & Top-1 agreement over `16` evenly spaced held-out chunks (`8,176` predictions) and `6` fixed deterministic greedy generation prompts.

---

## 1. Diagnosed ATQ-07 Root Causes (Atom Rule 5 Clarification, 2026-10-31)

In `ATQ-07`, all five Rule 5 chaos arms regressed WikiText-2 test PPL (`128.14–143.39` vs `116.78` `NoChaos`), even though `SingleLogistic` lowered KL (`1.9035` vs `1.9704`) and `SingleChirikov` raised Top-1 (`40.18%` vs `39.75%`). Forensic audit of `crates/model-thermostate-principles/src/lib.rs`, `crates/model-thermostate-engine/src/lib.rs`, and `src/thermostate_quant.rs` isolated **5 concrete code/composition bugs**:

1. **Bug 1 — Uncooled Final-Tick Chaos Noise, Non-Zero Mean, Sub-Critical Map & Uncoupled Sites (`op_chaos_step`):**
   - `R_LOG = 3.92` has invariant mean `0.614` (`+0.114` DC bias vs `0.5`).
   - `K_CHIRIKOV = 0.70` sits below the Chirikov-Greene critical stochasticity threshold $K_c = 0.971635$ (`94%` of orbits trapped on regular non-chaotic KAM tori).
   - All `169` chaos oscillators evolved in isolation with zero graph coupling across the `383` edges.
   - `op_chaos_step` lacked any molten/thermal damping envelope `(1 - chem_c) * tanh(temp)`, blasting full `[-0.8, +0.8]` chaos at frozen Cold epoch `t = 23`, and `Dual` summed both maps without RMS variance normalization (`2×` wider amplitude).
   - `src/thermostate_quant.rs` injected only that single noisy `t = 23` snapshot into `anneal_t0 * (1 + 0.30 * s.chaos_drive)` and `gauge_pot` (`+0.15 * chaos_drive`), perturbing sensitive layers upward on the temperature curve and amplifying SmoothQuant stretch.
2. **Bug 2 — Destructive W8A8 SmoothQuant Diagonal Stretch (`+42` PPL penalty: `74.76 -> 116.78`):**
   - `compute_gauge_scale` applied `xa^alpha / wa^(1 - alpha)` clamped `[0.20, 5.0]` (`25×` intra-block range contrast) plus Bond 3 `up_proj <-> down_proj` scaling (where Layer 2 `slot3` carries a `740.8×` activation spike and both sides are 2-bit).
   - Verified on train Hessian `calib_flux.bin`: under exact `S_b = L_{bb} L_{bb}^T` Potts weighting, `s = 1.0` (`6.7326`) strictly beats SmoothQuant (`7.1366`) and pure-AWQ (`6.7510–7.6287`).
3. **Bug 3 — Dead `mutual_info` & Destructive `kl_surprise` Clipping (`Ablate_NoInfo = 111.74` beat `116.78`):**
   - `ThermostateField::mutual_info` was computed and never read anywhere.
   - `kl_surprise` aggressively shrank `clip_beta` (`-0.06 * tanh(kl_surprise)`), increased quantum phase damping, and inflated destructive SmoothQuant `alpha`.
4. **Bug 4 — Unquenched Hot-Snapshot Survivor Bug, Under-Quenched `cold_sweeps = 2`, Over-Heated `T0` & `f32` Cancellation (`quantize_block_thermostate_potts`):**
   - `ATQ-07` compared unquenched Hot energies against `best_e`, then reset `q = best_q` at `sw == hot_sweeps`, discarding deeper basins prior to `T = 0` quenching.
   - `cold_sweeps = 2` halted before coordinate descent converged.
   - `anneal_t0 ≈ 0.172` sat above the train-Hessian phase-diagram optimum (`~0.11–0.13`).
   - `fit_scale_zero` subtracted quadratic terms in `f32` rather than `f64`.
5. **Bug 5 — Chaos Never Coupled into Potts Spin-Glass Dynamics (Without Hamiltonian Distortion):**
   - `chaos_mix` was only XORed into the RNG seed and applied as static `±30%` `T0` jitter.
   - Verified on train Hessians (`L02` + `L10`, `1,536` blocks): Hamiltonian-distorting kicks/refractory terms bias the Boltzmann equilibrium away from exact `E(q)`. Zero-Hamiltonian-distortion variance-matched chaotic micro-tempering respects exact `E(q)` everywhere and quenches cleanly to `0.0` during full converged `T = 0` Cold sweeps.

---

## 2. Precommitted V2 First-Principles Fixes (Rules 1, 2, 4, 5, 6, 7)

### A. Pure `#![no_std]` Two-Crate Atom Component (`DOMAIN_LEAK = 0`, `0` External Crates, `#![forbid(unsafe_code)]`)
1. **`crates/model-thermostate-principles/src/lib.rs`:**
   - **Rule 5 Dual Chaos (`op_chaos_step`):**
     - **Logistic Coupled Map Lattice:** `R_LOG = 3.99` (near-full ergodic chaos) with synchronous neighbor coupling (`eps = 0.08`) across all `383` edges.
     - **Super-Critical Coupled Chirikov Standard Map:** `K_CHIRIKOV = 1.80` (above `K_c = 0.971635`, global chaotic sea) with synchronous neighbor phase coupling (`0.06`).
     - **Exact Spatial Zero-Mean Centering + RMS Normalization:** each active map is centered (`mean == 0` within `< 1e-13`), RMS-normalized and clamped to `[-2, 2] * 0.45`, and re-centered once post-clamp; invariant tracked via `max_chaos_mean_err`.
     - **Exact Variance-Matched Orthogonal Combination:** `Dual` scales each map by `1 / sqrt(2)` so single- and dual-chaos modes share identical theoretical RMS agitation.
     - **Physical Molten Thermal Envelope:** `molten = (1 - chem_c) * tanh(temp)` gates instantaneous `chaos_drive`, `peak_hot_chaos_rms`, and `last_chaos_rms` so chaos drives Hot-phase exploration and naturally quenches as the field cools and crystallizes.
     - **Trajectory-Integrated Observables:** accumulates squared molten-gated agitation (`chaos_ag_log_acc`, `chaos_ag_ch_acc`) across the trajectory instead of exposing only a noisy `t = 23` snapshot.
   - **Quantum Base (`op_quantum_step`):** wires live `mutual_info` constructively into Petz coherence recovery (`petz_alpha`) and reduces destructive `kl_surprise` phase damping while preserving exact `SU(2)`, Kraus completeness, trace, Hermiticity, and PSD invariants.
   - **Mechanics (`op_mechanics_step`):** exposes symplectic elastic stress `mech_stress = sqrt(p^2 + 0.18 * q^2)` and uses zero-mean molten-gated `chaos_drive` (`0.10`).
   - **Thermodynamics (`op_thermo_step`):** wires live `mutual_info` into symmetric Fourier edge conductance `g_uv` (still exact antisymmetric `du[u] -= dq_safe; du[v] += dq_safe`, First-Law `< 1e-12`), wires `mech_stress` into permeability target, and uses gentle zero-mean molten-gated bath coupling (`0.08`).
   - **Chemistry (`op_chemistry_step`):** adds Bell-Evans mechanochemical strain coupling (`0.18 * tanh(mech_stress)`) to the reverse melt rate while keeping exact stoichiometry (`< 1e-13`).
2. **`crates/model-thermostate-engine/src/lib.rs`:**
   - Exposes `mech_stress`, `shannon_h`, `mutual_info`, `chaos_agitation_log`, `chaos_agitation_ch`, `chaos_phase_log`, `chaos_phase_ch` per site, plus `max_chaos_mean_err`, `peak_hot_chaos_rms`, `final_chaos_rms` globally.

### B. Outer Conventional Bridge (`src/thermostate_quant.rs`)
1. **Default Removal of Destructive Diagonal SmoothQuant Stretch:** `use_gauge = false` for all V2 `FullThermo` arms (`Calib_GPTQ_Smooth05` remains available as a classical baseline).
2. **Constructive 6-Domain Field Mapping (Zero `t = 23` Chaos Noise, Zero `kl_surprise` Clip Crushing):**
   - `anneal_t0` centered around `~0.11–0.13` modulated by `temp`, `(1 - crystal_c)`, `kl_surprise.tanh()`, `mech_stress.tanh()`, and `salience`.
   - `cooling_rho` modulated by `crystal_c`, `coherence`, and `shannon_h`.
   - `schur_cond` modulated by `permeability`, `coherence`, `mutual_info.tanh()`, and damped by `gauge_pot.abs().tanh()`.
   - `clip_beta = (0.90 + 0.09 * crystal_c).clamp(0.86, 0.99)`.
3. **Exact `f64` Potts Spin-Glass Solver with Converged Quench & Matched 2-Cycle Budget:**
   - `fit_scale_zero` and block energy computed in `f64`.
   - `!use_anneal`: `1` cycle of `0` Hot + up to `6` Cold sweeps (early exit on `!any_flip`).
   - `use_anneal`: identical `2` cycles (`3` Hot sweeps + up to `6` Cold sweeps per cycle, early exit on `!any_flip`) across `NoChaos`, `SingleLogistic`, `SingleChirikov`, and `DualChaos`.
   - No unquenched Hot-snapshot reset between Hot and Cold sweeps; every Hot basin cools fully to `T = 0` before competing with `best_e`.
   - **Zero-Hamiltonian-Distortion Chaotic Micro-Tempering (Hot sweeps only; strictly `0.0` in Cold sweeps):**
     - Logistic (`r = 3.99`): arcsine per-spin temperature modulation `delta_t += amp_log * (2 * x_log - 1)`.
     - Chirikov (`K = 1.80`): coprime stride bijection spin visitation order + spatial traveling thermal wave `delta_t += amp_ch * cos(th_ch + a * p_ch)`.
     - Exact `E(q)` Boltzmann weights evaluated at `t_loc = temp * clamp(1 + delta_t, 0.45, 1.55)` with uniform `splitmix64` CDF draw.

---

## 3. Claim Boundary (Rule 4) & Precommitted `24`-Model Matrix

**Rule 4 Claim Boundary:** Classical x86-64 CPU quantization (`ZERO_CUDA_LDD = 0`) + classical RTX 5070 Ti PyTorch BF16 evaluation. Quantum-derived `SU(2)` / CPTP Kraus / Petz operators are quantum-influenced classical simulation mechanics — never physical qubits, QPU execution, quantum randomness, or quantum advantage.

**24 Precommitted Models:**
- **Reference (1):** `Original_BF16`
- **2-Bit Matched Budget (`exact 2.5000 bpw`, `111,820,800` B payload — 19 arms):**
  1. `Calib_GPTQ_Classic_2bit`
  2. `FullThermoV2_DataFree_2bit`
  3. `FullThermoV2_OrderA_NoChaos_2bit`
  4. `FullThermoV2_OrderB_NoChaos_2bit`
  5. `FullThermoV2_OrderC_NoChaos_2bit`
  6. `Rule5V2_SingleLogistic_Mid_2bit`
  7. `Rule5V2_SingleChirikov_Mid_2bit`
  8. `Rule5V2_DualChaos_Early_2bit`
  9. `Rule5V2_DualChaos_Mid_2bit`
  10. `Rule5V2_DualChaos_Late_2bit`
  11. `Rule4V2_ClassicalReplace_2bit`
  12. `Rule4V2_NoBase_2bit`
  13. `Rule4V2_BaseOnly_2bit`
  14. `AblateV2_NoMechanics_2bit`
  15. `AblateV2_NoThermo_2bit`
  16. `AblateV2_NoInfo_2bit`
  17. `AblateV2_NoChemistry_2bit`
  18. `AblateV2_NoCognition_2bit`
  19. `AblateV2_NoAnneal_T0_2bit`
- **4-Bit Verification (`exact 4.5000 bpw` — 4 arms):**
  20. `Calib_GPTQ_Classic_4bit`
  21. `FullThermoV2_OrderA_NoChaos_4bit`
  22. `Rule5V2_DualChaos_Mid_4bit`
  23. `FullThermoV2_OrderA_DualChaos_4bit_All169`

---

## 4. Frozen Metrics & Pass/Fail Gates

- **Primary Metric:** Full held-out WikiText-2 `test` Perplexity (`584` chunks, `298,424` prediction tokens, lower is better).
- **Secondary Metrics:** Exact `151,936`-vocab Logit KL vs `Original_BF16` (`16` held-out chunks, `8,176` predictions, lower is better), Top-1 agreement (%) vs `Original_BF16` (higher is better), and `6` fixed greedy chat prompts.
- **Gates:**
  - `G1_CONSERVATION_AND_PURITY`: `-D warnings` tests PASS, `0` new external crates, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `max_energy_err < 1e-12`, `max_chem_err < 1e-13`, `max_trace_err < 1e-13`, `max_herm_err == 0.0`, `max_kraus_err < 1e-13`, `max_simplex_err < 1e-13`, `max_momentum_err < 1e-12`, `max_chaos_mean_err < 1e-13`, and `final_chaos_rms < peak_hot_chaos_rms` on every chaos arm.
  - `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP`: Exact `2.5000 bpw` (`111,820,800` B) / `4.5000 bpw` (`201,277,440` B, or `277,853,184` B for `All169`) and 100% blind CRC32 + SHA-256 decode pass.
  - `G3_ZERO_DEAD_DOMAINS_AND_INFO_FIX`: All 6 Rule 6 domains produce measurable state/PPL shifts (`dead_domains == []`), Mechanics stays load-bearing without diagonal stretch, and fixed Info is evaluated honestly against `AblateV2_NoInfo_2bit`.
  - `G4_2BIT_QUALITY_VS_ATQ07_AND_BASELINES`: Best V2 2-bit arm strictly beats `Calib_GPTQ_Classic_2bit` (`418.42`), `ATQ-07` principal (`116.78`), and targets beating `ATQ-07` `NoGauge` (`74.76`) at exact `2.5000 bpw`.
  - `G5_RULE4_AND_RULE5_DISCIPLINE`: All 3 Rule 4 controls + all 5 Rule 5 chaos controls executed at identical 2-cycle sweep budget. **Promote chaos to canonical default ONLY IF it strictly beats matched `NoChaos` AND both single-chaos controls on WikiText-2 `test` PPL with zero invariant regression** (otherwise preserve all results honestly and do NOT tune metrics).
  - `G6_4BIT_VERIFICATION_AND_GENERATION`: Verify 4-bit `NoChaos`, `DualChaos_Mid`, and `All169` (+ `embed_tokens`) vs `Calib_GPTQ_Classic_4bit` and capture greedy chat generations.
