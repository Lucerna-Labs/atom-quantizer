# ATQ-09 Precommitted Protocol: Hot-Excursion Thermal Scaling, Exact `f64 sq` & Cycle-1 Chaos Survivor Protection (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — NEVER pushed to public remote)
- **Prior Preserved Evidence:** [`ATQ-07 OUTCOME.md`](../atq07-full-model-thermostate-2026-12-19/OUTCOME.md) (`e50f789`) and [`ATQ-08 OUTCOME.md`](../atq08-chaos-fix-and-thermostate-v2-2026-12-19/OUTCOME.md) (`9446503`).
- **Target Model & Disjoint Data (Identical to ATQ-07/ATQ-08):** `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct/model.safetensors`, calibration flux `artifacts/atq07-thermostate-2026-12-19/calib_flux.bin` (strictly `wiki.train.raw`), held-out evaluation on the **ENTIRE** `wiki.test.raw` (`584` chunks = `298,424` prediction tokens), exact `151,936`-vocab Logit KL & Top-1 agreement on `16` held-out chunks (`8,176` predictions), and `6` fixed deterministic greedy prompts.

---

## 1. Two Exact Bugs Diagnosed from `ATQ-08` Receipts

1. **Bug 6 — `T_cold -> anneal_t0` Sign Inversion (`+8` PPL Penalty on Cooled Arms):**
   - `src/thermostate_quant.rs` fed the **final Cold temperature** (`s.temp = 0.506`) into the **initial Hot starting temperature** (`anneal_t0 = 0.075` — `2.3×` too cold!).
   - Directly proven by `ATQ-08` results: `Rule4V2_BaseOnly_2bit` (`mT = 1.719`, `T0 = 0.173`) scored **`61.6210` PPL / `1.2043` KL / `51.38%` Top-1**, and `AblateV2_NoThermo_2bit` (`mT = 1.719`, `T0 = 0.170`) scored **`62.0567` PPL / `1.2493` KL / `50.83%` Top-1** — outperforming cooled full-composition arms (`68.54–69.55` PPL) purely because cooling lowered `s.temp` and froze `anneal_t0`.
2. **Bug 7 — `f32 sq` Accumulation Drift + Cycle-0 Unguarded Chaos Outliers:**
   - Chunk-level NLL autopsy of `Rule5V2_DualChaos_Mid_2bit` showed it beat `NoChaos` on `p95_nll` (`5.015 < 5.052`), `KL` (`1.3842 < 1.4961`), and `Top-1` (`48.91% > 47.33%`), losing overall PPL solely due to ~5 outlier chunks (`+3.05..+3.65` NLL) correlated with `+3.19%` higher weight MSE on `L00.self_attn.o_proj` (`max_dc = 0.543` vs `0.519`), where `sq` accumulated in `f32` and Cycle 0 ran chaos before locking a clean thermal baseline crystal.

---

## 2. Three Surgical First-Principles V3 Fixes

1. **Thermodynamic Cooling-Work & Crystallization-Gain Drive (`#![no_std]`, `DOMAIN_LEAK = 0`):**
   - `crates/model-thermostate-principles`: track `peak_hot_temp: [f64; N_SITES]` across the trajectory (`new` initializes to `temp`; `op_thermo_step` updates `peak_hot_temp[i] = peak_hot_temp[i].max(temp[i])`).
   - `crates/model-thermostate-engine`: expose `peak_hot_temp`, `cooling_work = (peak_hot_temp - temp).max(0.0)`, and `crystal_gain = (chem_c - 0.15).max(0.0)` per site.
   - `src/thermostate_quant.rs`: drive initial Potts bath temperature `anneal_t0` from actual Hot→Cold thermodynamic work + crystallization gain + quantum coherence + surprise/stress/salience (so full 6-domain cooling lands naturally at `T0 ≈ 0.19` and ablating Thermodynamics/Chemistry/Quantum lowers it cleanly!).
   - `clip_beta = (0.91 + 0.06 * s.crystal_gain).clamp(0.88, 0.98)`.
2. **Exact `f64 sq` Accumulation inside `quantize_block_thermostate_potts`:**
   - Promote `sq` to `[f64; GROUP_SIZE]` across initialization, Cycle-1 rebuild, spin-flip updates, gradient evaluation, and `fit_scale_zero`, removing `f32` cancellation drift on low-variance sensitive projections such as `L00.self_attn.o_proj`.
3. **Matched 2-Cycle Cycle-0-Thermal + Cycle-1-Chaos Survivor Protection:**
   - Identical 2-cycle budget across `NoChaos`, `SingleLogistic`, `SingleChirikov`, and `DualChaos` (`3 Hot + up to 6 Cold` per cycle).
   - Cycle 0 always locks the clean thermal Hot→Cold crystal (`best_q, best_s, best_z, best_e`).
   - Cycle 1 restarts from `(best_q, best_s, best_z)` and executes zero-Hamiltonian-distortion chaotic micro-tempering (`Logistic` `r=3.99` arcsine tempering / `Chirikov` `K=1.80` coprime symplectic visitation + traveling spatial wave / `Dual` variance-matched `1/sqrt(2)` orthogonal combination) followed by full converged `T = 0` Cold quenching, accepting Cycle 1 strictly iff `ne_f64 < best_e_f64`.

---

## 3. Claim Boundary (Rule 4) & Precommitted `22`-Model Matrix

Classical x86-64 CPU quantization (`ZERO_CUDA_LDD = 0`) + classical RTX 5070 Ti PyTorch BF16 evaluation. Quantum-derived `SU(2)` / CPTP Kraus / Petz operators are classical simulation mechanics only — never physical qubits, QPU execution, or quantum advantage.

**22 Precommitted Models:**
- **Reference (1):** `Original_BF16`
- **2-Bit Matched Budget (`exact 2.5000 bpw`, `111,820,800` B payload — 18 arms):**
  1. `FullThermoV3_DataFree_2bit`
  2. `FullThermoV3_OrderA_NoChaos_2bit`
  3. `FullThermoV3_OrderB_NoChaos_2bit`
  4. `FullThermoV3_OrderC_NoChaos_2bit`
  5. `Rule5V3_SingleLogistic_Mid_2bit`
  6. `Rule5V3_SingleChirikov_Mid_2bit`
  7. `Rule5V3_DualChaos_Early_2bit`
  8. `Rule5V3_DualChaos_Mid_2bit`
  9. `Rule5V3_DualChaos_Late_2bit`
  10. `Rule4V3_ClassicalReplace_2bit`
  11. `Rule4V3_NoBase_2bit`
  12. `Rule4V3_BaseOnly_2bit`
  13. `AblateV3_NoMechanics_2bit`
  14. `AblateV3_NoThermo_2bit`
  15. `AblateV3_NoInfo_2bit`
  16. `AblateV3_NoChemistry_2bit`
  17. `AblateV3_NoCognition_2bit`
  18. `AblateV3_NoAnneal_T0_2bit`
- **4-Bit Verification (`exact 4.5000 bpw` — 3 arms):**
  19. `FullThermoV3_OrderA_NoChaos_4bit`
  20. `Rule5V3_DualChaos_Mid_4bit`
  21. `FullThermoV3_OrderA_DualChaos_4bit_All169`

---

## 4. Frozen Metrics & Pass/Fail Gates

- **Primary Metric:** Full held-out WikiText-2 `test` Perplexity (`584` chunks, `298,424` prediction tokens, lower is better).
- **Secondary Metrics:** Exact `151,936`-vocab Logit KL vs `Original_BF16` (`16` chunks, `8,176` predictions), Top-1 agreement (%), and `6` fixed greedy prompts.
- **Gates:**
  - `G1_CONSERVATION_AND_PURITY`: `-D warnings` tests PASS, `0` new external crates, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `max_energy_err < 1e-12`, `max_chem_err < 1e-13`, `max_trace_err < 1e-13`, `max_herm_err == 0.0`, `max_kraus_err < 1e-13`, `max_simplex_err < 1e-13`, `max_momentum_err < 1e-12`, `max_chaos_mean_err < 1e-13`, `final_chaos_rms < peak_hot_chaos_rms`.
  - `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP`: Exact `2.5000 bpw` (`111,820,800` B) / `4.5000 bpw` (`201,277,440` B, or `277,853,184` B for `All169`) and 100% blind CRC32 + SHA-256 decode pass.
  - `G3_COOLING_WORK_FIX_AND_ZERO_DEAD_DOMAINS`: Full 6-domain `OrderA` achieves higher `mean_anneal_t0` than `NoThermo`, `NoChemistry`, and `BaseOnly`, with zero dead domains (`dead_domains == []`).
  - `G4_2BIT_QUALITY_PROGRESSION`: `FullThermoV3_OrderA_NoChaos_2bit` beats `ATQ-08` `69.55` PPL (`ATQ-07` `116.78`, Classic GPTQ `418.42`).
  - `G5_RULE5_PROMOTION_DISCIPLINE`: All 5 Rule 5 chaos controls executed at identical 2-cycle budgets. **Promote chaos to canonical default ONLY IF it strictly beats matched `NoChaos` AND both single-chaos controls on WikiText-2 `test` PPL with zero invariant regression** (otherwise preserve all results honestly without tuning metrics).
  - `G6_4BIT_VERIFICATION_AND_GENERATION`: Verify 4-bit `NoChaos`, `DualChaos_Mid`, and `All169` (+ `embed_tokens`) and capture greedy chat generations.
