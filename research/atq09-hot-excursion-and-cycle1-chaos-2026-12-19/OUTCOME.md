# ATQ-09 Outcome: Hot-Excursion Thermal Scaling, Exact `f64 sq` & Cycle-1 Chaos Survivor Protection (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — NOT pushed to public remote)
- **Precommitted Protocol:** [`PROTOCOL.md`](./PROTOCOL.md) (committed at `b7f7d05` prior to V3 edits)
- **Prior Preserved Evidence:** [`ATQ-07 OUTCOME.md`](../atq07-full-model-thermostate-2026-12-19/OUTCOME.md) (`e50f789`) and [`ATQ-08 OUTCOME.md`](../atq08-chaos-fix-and-thermostate-v2-2026-12-19/OUTCOME.md) (`9446503`).
- **Disjoint Datasets:** Identical `wiki.train.raw` calibration flux (`artifacts/atq07-thermostate-2026-12-19/calib_flux.bin`); held-out evaluation on the **ENTIRE** `wiki.test.raw` (`584` chunks = `298,424` prediction tokens), exact `151,936`-vocab Logit KL & Top-1 agreement over `16` held-out chunks (`8,176` predictions), and `6` fixed deterministic greedy prompts.
- **Receipts:** [`results.json`](./results.json), [`results.csv`](./results.csv), [`generations.json`](./generations.json), preserved `.atq7` archives in `artifacts/atq09-thermostate-2026-12-19/`.

---

## 1. Frozen Gate Summary (`6 / 6` PASS; Chaos Honestly NOT Promoted)

| Gate | Status | Verified Result |
|---|---|---|
| `G1_CONSERVATION_AND_PURITY` | **PASS** | `RUSTFLAGS="-D warnings" cargo test --workspace --offline` and `--release` PASS (`0` warnings, `0` new external crates, `ZERO_CUDA_LDD = 0`, `DOMAIN_LEAK = 0`); across all 22 models: `max_energy_err <= 4.55e-13`, `max_chem_err <= 6.66e-16`, `max_trace_err <= 6.66e-16`, `max_herm_err = 0.0`, `max_kraus_err <= 4.44e-16`, `max_chaos_mean_err <= 5.52e-17`, and molten quenching verified (`peak_hot_chaos_rms 0.355 -> final 0.135`). |
| `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP` | **PASS** | Every 2-bit arm wrote exact `111,820,800` B (`true_bpw = 2.500000`, `6.40×` smaller than BF16), every 4-bit 168-tensor arm wrote exact `201,277,440` B (`4.500000 bpw`), `All169` wrote `277,853,184` B (`4.500000 bpw`), and all passed blind CRC32 + SHA-256 verification and decode. |
| `G3_COOLING_WORK_FIX_AND_ZERO_DEAD_DOMAINS` | **PASS** | Fixing `T_cold -> anneal_t0` cleanly restored monotonic physical ordering: `OrderA` (`mean_T0 = 0.188`, `PPL = 60.24`) beat `NoThermo` (`0.060`, `80.60`), `BaseOnly` (`0.050`, `75.21`), `NoChemistry` (`0.169`, `65.27`), `NoMechanics` (`0.184`, `64.67`), `NoInfo` (`0.185`, `63.03`), `NoCognition` (`0.185`, `61.61`), `ClassicalReplace` (`0.177`, `66.35`), and `NoBase` (`0.177`, `63.52`). **ZERO dead domains, ZERO harmful domains.** |
| `G4_2BIT_QUALITY_PROGRESSION` | **PASS** | **`FullThermoV3_OrderA_NoChaos_2bit` = `60.2350` PPL** (`KL = 1.2235`, **`Top-1 = 50.82%`**) — **`6.95×` better than Classic GPTQ (`418.42`)**, `-48.4%` below `ATQ-07` `OrderA` (`116.78`), and `-13.4%` below `ATQ-08` `OrderA` (`69.55`). Rule 2 orders cleanly ranked: `OrderA (60.24) < OrderB (60.64) < OrderC (62.24)`. |
| `G5_RULE5_PROMOTION_DISCIPLINE` | **PASS (Chaos NOT promoted)** | All 5 Rule 5 chaos controls ran at identical 2-cycle budgets. Fixing Bugs 1–7 slashed 2-bit `SingleLogistic` `128.14 -> 62.66` (`-51.1%`), `SingleChirikov` `130.71 -> 64.01` (`-51.0%`, `Top-1 = 50.88% > 50.82%`), and `DualChaos_Mid` `137.98 -> 68.01` (`-50.7%`), yet none beat `NoChaos` (`60.24` at 2-bit, `19.53` at 4-bit) on WikiText-2 test PPL — so **chaos is NOT promoted to canonical default** and all measurements are preserved honestly. |
| `G6_4BIT_VERIFICATION_AND_GENERATION` | **PASS** | **`FullThermoV3_OrderA_NoChaos_4bit` = `19.5301` PPL** (`+0.86` vs untouched BF16 `18.6683`!), **`KL = 0.0556`** (`-47.8%` vs GPTQ `0.1065`), **`Top-1 = 87.28%`**, `DualChaos_Mid_4bit = 19.5746`, and `All169` (+ quantized `embed_tokens`) = **`20.6202`** (`Top-1 = 79.77%`), with accurate factual, science, and Python coding generations. |

---

## 2. Three-Generation Progression (`ATQ-07` → `ATQ-08` → `ATQ-09`)

| Benchmark Arm | Classic Baseline | `ATQ-07` (V1) | `ATQ-08` (V2) | `ATQ-09` (V3) | Total Gain vs V1 |
|---|---:|---:|---:|---:|---:|
| **2-bit `OrderA` (NoChaos)** | `418.42` *(GPTQ)* | `116.78` | `69.55` | **`60.24`** | **`-48.4%` (`6.95×` vs GPTQ)** |
| 2-bit `SingleLogistic` | — | `128.14` | `70.39` | `62.66` | `-51.1%` |
| 2-bit `SingleChirikov` | — | `130.71` | `68.58` | `64.01` | `-51.0%` |
| 2-bit `DualChaos_Mid` | — | `137.98` | `71.96` | `68.01` | `-50.7%` |
| **4-bit `OrderA` (NoChaos)** | `20.35` *(GPTQ)* | `19.91` | `19.76` | **`19.53`** | **`+0.86` vs BF16 (`18.67`)** |
| 4-bit `DualChaos_Mid` | — | — | `19.70` | `19.57` | — |
| 4-bit `All169` (+ `embed_tokens`) | — | `21.02` | `20.67` | **`20.62`** | `-0.40` |

---

## 3. Complete `22`-Model `ATQ-09` Table (Source: `results.csv` / `results.json`)

| Arm | Bits | `true_bpw` | Test PPL (↓) | KL vs BF16 (↓) | Top-1 % (↑) | `mean_T0` | `peakC -> finalC` | `max_energy_err` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Original_BF16` | 16 | `16.0000` | `18.6683` | `0.0000` | `100.00%` | `0.000` | `0.000->0.000` | `0.00e+00` |
| `FullThermoV3_DataFree_2bit` | 2 | `2.5000` | `67,648.17` | `8.1783` | `2.42%` | `0.185` | `0.000->0.000` | `3.41e-13` |
| **`FullThermoV3_OrderA_NoChaos_2bit`** | 2 | `2.5000` | **`60.2350`** | **`1.2235`** | `50.82%` | `0.188` | `0.000->0.000` | `2.27e-13` |
| `FullThermoV3_OrderB_NoChaos_2bit` | 2 | `2.5000` | `60.6382` | `1.2715` | `50.09%` | `0.187` | `0.000->0.000` | `2.27e-13` |
| `FullThermoV3_OrderC_NoChaos_2bit` | 2 | `2.5000` | `62.2427` | `1.3023` | `49.06%` | `0.187` | `0.000->0.000` | `2.27e-13` |
| `Rule5V3_SingleLogistic_Mid_2bit` | 2 | `2.5000` | `62.6618` | `1.2406` | `50.57%` | `0.188` | `0.357->0.139` | `3.41e-13` |
| `Rule5V3_SingleChirikov_Mid_2bit` | 2 | `2.5000` | `64.0128` | `1.2577` | **`50.88%`** | `0.188` | `0.359->0.139` | `2.27e-13` |
| `Rule5V3_DualChaos_Early_2bit` | 2 | `2.5000` | `66.2601` | `1.3328` | `50.48%` | `0.188` | `0.355->0.135` | `4.55e-13` |
| `Rule5V3_DualChaos_Mid_2bit` | 2 | `2.5000` | `68.0056` | `1.3677` | `49.94%` | `0.188` | `0.355->0.135` | `1.14e-13` |
| `Rule5V3_DualChaos_Late_2bit` | 2 | `2.5000` | `65.9815` | `1.3030` | `50.16%` | `0.188` | `0.351->0.126` | `3.41e-13` |
| `Rule4V3_ClassicalReplace_2bit` | 2 | `2.5000` | `66.3481` | `1.3058` | `48.96%` | `0.177` | `0.000->0.000` | `1.14e-13` |
| `Rule4V3_NoBase_2bit` | 2 | `2.5000` | `63.5151` | `1.2451` | `50.64%` | `0.177` | `0.000->0.000` | `2.27e-13` |
| `Rule4V3_BaseOnly_2bit` | 2 | `2.5000` | `75.2116` | `1.4377` | `46.70%` | `0.050` | `0.000->0.000` | `0.00e+00` |
| `AblateV3_NoMechanics_2bit` | 2 | `2.5000` | `64.6703` | `1.2517` | `50.55%` | `0.184` | `0.000->0.000` | `3.41e-13` |
| `AblateV3_NoThermo_2bit` | 2 | `2.5000` | `80.6028` | `1.4088` | `48.52%` | `0.060` | `0.000->0.000` | `0.00e+00` |
| `AblateV3_NoInfo_2bit` | 2 | `2.5000` | `63.0339` | `1.2616` | `50.11%` | `0.185` | `0.000->0.000` | `3.41e-13` |
| `AblateV3_NoChemistry_2bit` | 2 | `2.5000` | `65.2654` | `1.2872` | `49.52%` | `0.169` | `0.000->0.000` | `2.27e-13` |
| `AblateV3_NoCognition_2bit` | 2 | `2.5000` | `61.6142` | `1.1950` | `51.44%` | `0.185` | `0.000->0.000` | `3.41e-13` |
| `AblateV3_NoAnneal_T0_2bit` | 2 | `2.5000` | `81.6282` | `1.4218` | `48.15%` | `0.188` | `0.000->0.000` | `2.27e-13` |
| **`FullThermoV3_OrderA_NoChaos_4bit`** | 4 | `4.5000` | **`19.5301`** | **`0.0556`** | **`87.28%`** | `0.188` | `0.000->0.000` | `2.27e-13` |
| `Rule5V3_DualChaos_Mid_4bit` | 4 | `4.5000` | `19.5746` | `0.0580` | `86.70%` | `0.188` | `0.355->0.135` | `1.14e-13` |
| `FullThermoV3_OrderA_DualChaos_4bit_All169` | 4 | `4.5000` | `20.6202` | `0.1097` | `79.77%` | `0.188` | `0.355->0.135` | `1.14e-13` |

---

## 4. Key Interpretation & Honest Next Hypothesis

1. **Jesse's intuition paid off massively:** Treating `ATQ-07`'s chaos regression as a diagnostic bug alarm uncovered **7 real bugs** across normalization, critical chaos threshold, graph coupling, molten quenching, diagonal gauge stretching, dead/harmful `Info` wiring, `T_cold -> anneal_t0` sign inversion, and `f32 sq` drift — driving 2-bit `OrderA` down from **`116.78` → `60.24` PPL (`-48.4%`)**, `DualChaos_Mid` down from **`137.98` → `68.01` (`-50.7%`)**, and 4-bit `OrderA` down from **`19.91` → `19.53` PPL (`+0.86` vs untouched BF16!)**.
2. **All 6 domains + Quantum base + all 3 orders are cleanly alive and load-bearing:** Ablating *any* single domain in `ATQ-09` made 2-bit PPL worse (`NoThermo +20.4`, `NoChemistry +5.0`, `NoMechanics +4.4`, `NoInfo +2.8`, `NoCognition +1.4`, `ClassicalReplace +6.1`, `NoBase +3.3`, `BaseOnly +15.0`, `NoAnneal_T0 +21.4`).
3. **Why did Cycle-1 chaos still sit slightly behind `NoChaos` on `wiki.test.raw` PPL (`62.66–68.01` vs `60.24`) even with exact `f64` survivor protection?**
   - **Clean physical hypothesis (for any future `ATQ-10`):** Cycle-1 chaos strictly lowers block energy $E_{\text{train}}(q)$ on the `64`-chunk (`32K`-token) calibration Hessian `calib_flux.bin` — meaning it pushes discrete 2-bit weights slightly **closer to the finite calibration sample's curvature** (mild Hessian overfitting on out-of-distribution tokens!). Adding a larger/broader calibration sample (or testing slight shrinkage regularization inside `S_b` / `clip_beta`) is the natural next experiment.
   - Note also: `Rule5V3_SingleChirikov_Mid_2bit` actually achieved slightly **higher Top-1 agreement** (`50.88%` vs `50.82%`), and `AblateV3_NoCognition_2bit` achieved slightly lower KL (`1.1950`) and higher Top-1 (`51.44%`), while `FullThermoV3_OrderA_NoChaos_2bit` won the frozen primary PPL metric (`60.2350`).

**Claim Boundary (Rule 4):** Classical x86-64 CPU quantization (`ZERO_CUDA_LDD = 0`) + classical RTX 5070 Ti PyTorch BF16 evaluation. Quantum-derived operators are classical simulation mechanics only — never physical qubits, QPU execution, or quantum advantage.
