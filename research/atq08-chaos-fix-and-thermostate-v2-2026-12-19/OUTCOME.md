# ATQ-08 Outcome: Chaos-Regression Diagnosis & Full-Model Thermostate V2 (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — NOT pushed to public remote)
- **Precommitted Protocol:** [`PROTOCOL.md`](./PROTOCOL.md) (committed at `bed97ba` prior to any V2 code edits)
- **Prior Preserved Evidence:** [`ATQ-07 OUTCOME.md`](../atq07-full-model-thermostate-2026-12-19/OUTCOME.md) (`e50f789`)
- **Disjoint Datasets:** Identical `wiki.train.raw` calibration flux (`artifacts/atq07-thermostate-2026-12-19/calib_flux.bin`); held-out evaluation on the **ENTIRE** `wiki.test.raw` (`584` chunks = `298,424` prediction tokens), exact `151,936`-vocab Logit KL & Top-1 agreement over `16` held-out chunks (`8,176` predictions), and `6` fixed deterministic greedy prompts.
- **Receipts:** [`results.json`](./results.json), [`results.csv`](./results.csv), [`generations.json`](./generations.json), preserved `.atq7` archives in `artifacts/atq08-thermostate-2026-12-19/`.

---

## 1. Frozen Gate Summary

| Gate | Status | Verified Result |
|---|---|---|
| `G1_CONSERVATION_AND_PURITY` | **PASS** | `RUSTFLAGS="-D warnings" cargo test --workspace --offline` and `--release` PASS (`0` warnings, `0` new external crates, `ZERO_CUDA_LDD = 0`, `DOMAIN_LEAK = 0`); across all 24 models: `max_energy_err <= 4.55e-13`, `max_chem_err <= 6.66e-16`, `max_trace_err <= 6.66e-16`, `max_herm_err = 0.0`, `max_kraus_err <= 4.44e-16`, `max_chaos_mean_err <= 5.52e-17`, and molten quenching verified (`peak_hot_chaos_rms 0.355 -> final 0.135`). |
| `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP` | **PASS** | Every 2-bit arm wrote exact `111,820,800` B (`true_bpw = 2.500000`), every 4-bit 168-tensor arm wrote exact `201,277,440` B (`true_bpw = 4.500000`), and all passed blind CRC32 + SHA-256 verification and decode. |
| `G3_ZERO_DEAD_DOMAINS_AND_INFO_FIX` | **PASS** | Zero dead domains (`dead_domains = []`). Fixing `mutual_info` + removing destructive `kl_surprise` clip crushing flipped `Info` constructive (`AblateV2_NoInfo_2bit = 71.20` worse than `OrderA = 69.55`). Mechanics remained strongly load-bearing without diagonal stretch (`NoMechanics = 74.35` vs `69.55`). |
| `G4_2BIT_QUALITY_VS_ATQ07_AND_BASELINES` | **PASS** | `FullThermoV2_OrderA_NoChaos_2bit` dropped **`116.78 -> 69.55` PPL (`-40.4%`, `6.02×` better than Classic GPTQ `418.42`)**, beating `ATQ-07`'s `NoGauge` (`74.76`) by `-5.21` PPL (`KL 1.4961`, `Top-1 47.33%`). `OrderB = 68.69`, `OrderC = 68.54`. |
| `G5_RULE4_AND_RULE5_DISCIPLINE` | **PASS (2-bit Dual NOT promoted)** | All 3 Rule 4 controls and all 5 Rule 5 chaos controls ran at identical 2-cycle budgets. At 2-bit, `Rule5V2_SingleChirikov_Mid_2bit = 68.58` beat `OrderA_NoChaos` (`69.55`) on all three metrics (`KL 1.3941`, `Top-1 48.48%`), and `SingleLogistic` cut KL (`1.3320`) & raised Top-1 (`49.45%`), but `Rule5V2_DualChaos_Mid_2bit = 71.96` (`+2.42` PPL) and `DualChaos_Late = 78.84` (`+9.29` PPL) did NOT beat `NoChaos` on PPL — so **2-bit Dual Chaos is NOT promoted in ATQ-08**. At 4-bit, `Rule5V2_DualChaos_Mid_4bit = 19.7000` strictly beat `OrderA_NoChaos_4bit = 19.7639`. |
| `G6_4BIT_VERIFICATION_AND_GENERATION` | **PASS** | `FullThermoV2_OrderA_NoChaos_4bit` reached **`19.7639`** (`KL = 0.0582`, **`Top-1 = 87.26%`**), **`Rule5V2_DualChaos_Mid_4bit` hit `19.7000`** (`+1.03` PPL from untouched BF16 `18.6683`), and `All169` (+ quantized `embed_tokens`) improved `21.0214 -> 20.6744` with accurate factual and coding generations. |

---

## 2. Complete `24`-Model Table (Source: `results.csv` / `results.json`)

| Arm | Bits | `true_bpw` | Test PPL (↓) | KL vs BF16 (↓) | Top-1 % (↑) | `mean_T0` | `peakC -> finalC` | `max_energy_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Original_BF16` | 16 | `16.0000` | `18.6683` | `0.0000` | `100.00%` | `0.000` | `0.000->0.000` | `0.00e+00` |
| `Calib_GPTQ_Classic_2bit` | 2 | `2.5000` | `418.4166` | `3.2482` | `24.96%` | `0.000` | `0.000->0.000` | `0.00e+00` |
| `FullThermoV2_DataFree_2bit` | 2 | `2.5000` | `31,341.79` | `7.3723` | `1.91%` | `0.074` | `0.000->0.000` | `3.41e-13` |
| **`FullThermoV2_OrderA_NoChaos_2bit`** | 2 | `2.5000` | **`69.5451`** | `1.4961` | `47.33%` | `0.075` | `0.000->0.000` | `2.27e-13` |
| `FullThermoV2_OrderB_NoChaos_2bit` | 2 | `2.5000` | `68.6921` | `1.4610` | `47.82%` | `0.075` | `0.000->0.000` | `2.27e-13` |
| `FullThermoV2_OrderC_NoChaos_2bit` | 2 | `2.5000` | `68.5403` | `1.4835` | `47.53%` | `0.075` | `0.000->0.000` | `2.27e-13` |
| `Rule5V2_SingleLogistic_Mid_2bit` | 2 | `2.5000` | `70.3926` | **`1.3320`** | **`49.45%`** | `0.075` | `0.357->0.139` | `3.41e-13` |
| **`Rule5V2_SingleChirikov_Mid_2bit`** | 2 | `2.5000` | **`68.5842`** | `1.3941` | `48.48%` | `0.075` | `0.359->0.139` | `2.27e-13` |
| `Rule5V2_DualChaos_Early_2bit` | 2 | `2.5000` | `71.6053` | `1.3437` | `49.34%` | `0.075` | `0.355->0.135` | `4.55e-13` |
| `Rule5V2_DualChaos_Mid_2bit` | 2 | `2.5000` | `71.9626` | `1.3842` | `48.91%` | `0.075` | `0.355->0.135` | `1.14e-13` |
| `Rule5V2_DualChaos_Late_2bit` | 2 | `2.5000` | `78.8399` | `1.6750` | `47.08%` | `0.075` | `0.351->0.126` | `3.41e-13` |
| `Rule4V2_ClassicalReplace_2bit` | 2 | `2.5000` | `75.6255` | `1.5622` | `45.93%` | `0.077` | `0.000->0.000` | `1.14e-13` |
| `Rule4V2_NoBase_2bit` | 2 | `2.5000` | `70.9317` | `1.2998` | `49.23%` | `0.077` | `0.000->0.000` | `2.27e-13` |
| `Rule4V2_BaseOnly_2bit` | 2 | `2.5000` | **`61.6210`** | **`1.2043`** | **`51.38%`** | **`0.173`** | `0.000->0.000` | `0.00e+00` |
| `AblateV2_NoMechanics_2bit` | 2 | `2.5000` | `74.3477` | `1.4336` | `47.48%` | `0.074` | `0.000->0.000` | `3.41e-13` |
| `AblateV2_NoThermo_2bit` | 2 | `2.5000` | **`62.0567`** | `1.2493` | `50.83%` | **`0.170`** | `0.000->0.000` | `0.00e+00` |
| `AblateV2_NoInfo_2bit` | 2 | `2.5000` | `71.1967` | `1.3454` | `49.36%` | `0.074` | `0.000->0.000` | `3.41e-13` |
| `AblateV2_NoChemistry_2bit` | 2 | `2.5000` | `64.8193` | `1.2881` | `49.55%` | `0.085` | `0.000->0.000` | `2.27e-13` |
| `AblateV2_NoCognition_2bit` | 2 | `2.5000` | `69.0011` | `1.2749` | `50.06%` | `0.074` | `0.000->0.000` | `3.41e-13` |
| `AblateV2_NoAnneal_T0_2bit` | 2 | `2.5000` | `103.2735` | `1.8209` | `43.18%` | `0.075` | `0.000->0.000` | `2.27e-13` |
| `Calib_GPTQ_Classic_4bit` | 4 | `4.5000` | `20.3474` | `0.1065` | `83.24%` | `0.000` | `0.000->0.000` | `0.00e+00` |
| `FullThermoV2_OrderA_NoChaos_4bit` | 4 | `4.5000` | `19.7639` | **`0.0582`** | **`87.26%`** | `0.075` | `0.000->0.000` | `2.27e-13` |
| **`Rule5V2_DualChaos_Mid_4bit`** | 4 | `4.5000` | **`19.7000`** | `0.0586` | `87.01%` | `0.075` | `0.355->0.135` | `1.14e-13` |
| `FullThermoV2_OrderA_DualChaos_4bit_All169` | 4 | `4.5000` | `20.6744` | `0.1132` | `79.51%` | `0.075` | `0.355->0.135` | `1.14e-13` |

---

## 3. Two New Bugs Diagnosed Directly from `ATQ-08` Receipts (Opening `ATQ-09`)

1. **Bug 6 — `T_cold -> anneal_t0` Sign Inversion (`+8` PPL penalty on cooled arms):**
   - `src/thermostate_quant.rs` fed the **final Cold temperature** (`s.temp = 0.506`) into the **initial Hot starting temperature** (`anneal_t0 = 0.075` — `2.3×` too cold!).
   - Proof right in the table: `Rule4V2_BaseOnly_2bit` (`mT = 1.719`, `T0 = 0.173`) hit **`61.6210` PPL / `1.2043` KL / `51.38%` Top-1**, and `AblateV2_NoThermo_2bit` (`mT = 1.719`, `T0 = 0.170`) hit **`62.0567` PPL / `1.2493` KL / `50.83%` Top-1**! Cooled, crystallized arms were punished for cooling down.
2. **Bug 7 — `f32 sq` Accumulation Drift + Cycle-0 Unguarded Chaos Outliers:**
   - Chunk-level NLL autopsy proved `Rule5V2_DualChaos_Mid_2bit` **beat** `OrderA_NoChaos` on `p95_nll` (`5.015 < 5.052`), `KL` (`1.3842 < 1.4961`), and `Top-1` (`48.91% > 47.33%`), losing overall PPL solely due to ~5 outlier chunks (`+3.05..+3.65` NLL).
   - Weight-MSE scan across all 168 layers pinpointed `L00.self_attn.o_proj` (`+3.19%` higher MSE, `max_dc = 0.543` vs `0.519`), where `sq` accumulated in `f32` and Cycle 0 had chaos active before locking a clean thermal baseline crystal.

**Claim Boundary (Rule 4):** Classical x86-64 CPU quantization (`ZERO_CUDA_LDD = 0`) + classical RTX 5070 Ti PyTorch BF16 evaluation. Quantum-derived operators are classical simulation mechanics only — never physical qubits, QPU execution, or quantum advantage.
