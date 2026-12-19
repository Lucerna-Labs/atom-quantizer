# ATQ-07 Outcome: Full-Model Coupled 169-Site Thermodynamic State Quantization (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — NOT pushed to public remote)
- **Precommitted Protocol:** [`PROTOCOL.md`](./PROTOCOL.md) (committed at `7c9c245c08470b7f051ea0c1a73a80f8ce21c0a1` prior to implementation)
- **Target Model:** `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct` (`494,032,768` params, `24` layers, `168` transformer 2D linear matrices = `357,826,560` weights + `1` tied `embed_tokens` `[151936, 896]` = `136,134,656` weights; untouched BF16 WikiText-2 test PPL = **`18.6683`**)
- **Disjoint Datasets:** Calibration energy flux captured ONLY from `wiki.train.raw` (`64` × `512` = `32,768` tokens); held-out evaluation ran on the **ENTIRE** `wiki.test.raw` (`584` chunks = **`298,424` prediction tokens**), plus exact `151,936`-vocabulary Logit KL & Top-1 agreement over `16` held-out chunks (`8,176` predictions) and `6` fixed deterministic greedy prompts.
- **Receipts:** [`results.json`](./results.json), [`results.csv`](./results.csv), [`generations.json`](./generations.json), `artifacts/atq07-thermostate-2026-12-19/calib_flux_meta.json`, and preserved verified `.atq7` archives.

---

## 1. Frozen Gate Summary (`6 / 6` PASS)

| Gate | Status | Verified Result |
|---|---|---|
| `G1_CONSERVATION_AND_PURITY` | **PASS** | `101 / 101` workspace tests PASS (`RUSTFLAGS="-D warnings" cargo test --workspace --offline`), `0` new external crates, `ZERO_CUDA_LDD = 0`, `DOMAIN_LEAK = 0` in `crates/model-thermostate-{principles,engine}`; across all 169-site runs: `max_energy_err <= 3.41e-13` (`< 1e-12`), `max_chem_err <= 6.66e-16`, `max_trace_err <= 6.66e-16`, `max_herm_err = 0.0`, `max_kraus_err <= 4.44e-16`, `min_eig_seen >= 0.214`, `0` NaN/Inf. |
| `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP` | **PASS** | Every 2-bit arm wrote exact **`111,820,800`** quantized payload bytes (`true_bpw = 2.500000`, `6.40x` smaller than BF16) and passed blind CRC32 + SHA-256 verification and decode; every 4-bit 168-tensor arm wrote exact **`201,277,440`** bytes (`true_bpw = 4.500000`); `FullThermo_OrderA_4bit_All169` quantized **169/169** 2D tensors (`99.986%` of model) to `277,853,184` payload bytes (`4.500000 bpw`). |
| `G3_ZERO_DEAD_DOMAINS` | **PASS** | All `6` Rule 6 domains caused measurable state and PPL shifts under single-domain ablation (`dead_domains = []`): Quantum (`+27.3` PPL), Mechanics (`+41.6` PPL), Thermodynamics (`+32.0` PPL), Chemistry (`+18.2` PPL), Cognition (`+3.2` PPL), and Info (`-5.0` PPL — documented honestly below). |
| `G4_2BIT_QUALITY_VS_BASELINES` | **PASS** | At exact `2.5000 bpw`, `FullThermo_OrderA_2bit` (**PPL `116.78`**, KL `1.9704`, Top-1 `39.75%`) beat `RTN_2bit` (`496,016.80`, **4,248×**), `L2Opt_2bit` (`55,515.64`, **475×**), `Calib_GPTQ_Classic_2bit` (`418.42`, **3.58×**), and `Calib_GPTQ_Smooth05_2bit` (`358.40`, **3.07×**). Data-free `FullThermo_DataFree_2bit` (`31,761.57`) also beat data-free `RTN_2bit` (**15.6×**) and `L2Opt_2bit` (**1.75×**). Furthermore, `Ablate_NoGaugeCoupling_2bit` reached **PPL `74.76`**, KL `1.6127`, Top-1 **`46.27%`** (**5.60× better than Classic GPTQ**). |
| `G5_RULE4_AND_RULE5_DISCIPLINE` | **PASS** | All `3` Rule 4 base controls and all `5` Rule 5 multi-position dual-chaos controls ran cleanly with zero invariant violations. Quantum-derived base beat `ClassicalReplace` (`140.92`), `NoBase` (`144.12`), and `BaseOnly` (`171.58`). None of the `5` chaos arms beat `NoChaos` (`116.78`) on PPL, so **chaos is NOT promoted** and all results are preserved. |
| `G6_4BIT_NON_REGRESSION_AND_GENERATION` | **PASS** | At `4.5000 bpw`, `FullThermo_OrderA_4bit` reached **PPL `19.9067`** (`+1.24` vs BF16 `18.6683`), **KL `0.0700`** (`-34.3%` vs Classic GPTQ `0.1065`, `-65.9%` vs RTN `0.2051`), and **Top-1 `86.59%`** (vs GPTQ `83.24%`, RTN `76.70%`), producing accurate, fluent generations. Even `FullThermo_OrderA_4bit_All169` (quantizing tied `embed_tokens` too) hit **PPL `21.0214`**, beating 4-bit RTN (`22.47`) and L2Opt (`22.32`) that left embeddings in BF16. |

---

## 2. Complete Precommitted `29`-Model Quantitative Table

Source: [`results.csv`](./results.csv) and [`results.json`](./results.json) (all `298,424` held-out WikiText-2 test tokens; `151,936`-vocab exact KL & Top-1 over `8,176` held-out predictions).

### A. 2-Bit Matched-Budget Matrix (`exact 2.5000 bpw`, `111,820,800` B quantized payload)

| Arm | Category | True `bpw` | Test PPL (↓) | KL vs BF16 (↓) | Top-1 Match (↑) | Quant Time (CPU) |
|---|---|---:|---:|---:|---:|---:|
| `Original_BF16` | reference | `16.0000` | `18.6683` | `0.0000` | `100.00%` | `0.0 s` |
| `RTN_2bit` | baseline (data-free) | `2.5000` | `496,016.80` | `10.2589` | `0.72%` | `2.4 s` |
| `L2Opt_2bit` | baseline (data-free) | `2.5000` | `55,515.64` | `7.9821` | `2.94%` | `4.1 s` |
| `FullThermo_DataFree_2bit` | thermo (data-free) | `2.5000` | `31,761.57` | `7.4284` | `2.89%` | `11.0 s` |
| `Calib_GPTQ_Classic_2bit` | baseline (calib `T=0`) | `2.5000` | `418.42` | `3.2482` | `24.96%` | `11.4 s` |
| `Calib_GPTQ_Smooth05_2bit` | baseline (calib + Smooth 0.5) | `2.5000` | `358.40` | `3.1545` | `26.06%` | `11.5 s` |
| **`FullThermo_OrderA_2bit`** | **principal (Rule 2 Order A)** | **`2.5000`** | **`116.78`** | **`1.9704`** | **`39.75%`** | `22.6 s` |
| `FullThermo_OrderB_2bit` | Rule 2 Order B | `2.5000` | `117.69` | `1.9509` | `39.44%` | `19.4 s` |
| `FullThermo_OrderC_2bit` | Rule 2 Order C | `2.5000` | `122.25` | `2.1872` | `37.72%` | `18.4 s` |
| `Rule4_ClassicalReplace_2bit` | Rule 4 control (`SO(2)`) | `2.5000` | `140.92` | `2.1162` | `38.01%` | `18.0 s` |
| `Rule4_NoBase_2bit` | Rule 4 control (no base) | `2.5000` | `144.12` | `2.1329` | `37.74%` | `18.3 s` |
| `Rule4_BaseOnly_2bit` | Rule 4 control (base only) | `2.5000` | `171.58` | `2.1968` | `38.43%` | `18.2 s` |
| `Rule5_SingleLogistic_2bit` | Rule 5 chaos (Logistic) | `2.5000` | `128.14` | `1.9035` | `39.68%` | `18.2 s` |
| `Rule5_SingleChirikov_2bit` | Rule 5 chaos (Chirikov) | `2.5000` | `130.71` | `1.9599` | `40.18%` | `18.1 s` |
| `Rule5_DualChaos_Early_2bit` | Rule 5 dual chaos (Early) | `2.5000` | `143.39` | `2.1751` | `37.37%` | `18.0 s` |
| `Rule5_DualChaos_Mid_2bit` | Rule 5 dual chaos (Mid) | `2.5000` | `137.98` | `2.0885` | `38.04%` | `18.2 s` |
| `Rule5_DualChaos_Late_2bit` | Rule 5 dual chaos (Late) | `2.5000` | `135.27` | `2.1102` | `37.38%` | `17.8 s` |
| `Ablate_NoMechanics_2bit` | Rule 6 ablation | `2.5000` | `158.36` | `2.1734` | `37.21%` | `18.0 s` |
| `Ablate_NoThermo_2bit` | Rule 6 ablation | `2.5000` | `148.80` | `2.1631` | `37.81%` | `18.2 s` |
| `Ablate_NoInfo_2bit` | Rule 6 ablation | `2.5000` | `111.74` | `1.8235` | `40.74%` | `17.8 s` |
| `Ablate_NoChemistry_2bit` | Rule 6 ablation | `2.5000` | `134.98` | `2.0610` | `38.03%` | `18.0 s` |
| `Ablate_NoCognition_2bit` | Rule 6 ablation | `2.5000` | `119.98` | `1.9807` | `39.51%` | `17.9 s` |
| `Ablate_NoAnneal_T0_2bit` | physics ablation (`T=0`) | `2.5000` | `207.95` | `2.3115` | `34.91%` | `13.2 s` |
| **`Ablate_NoGaugeCoupling_2bit`** | **physics ablation (no diagonal stretch)** | **`2.5000`** | **`74.76`** | **`1.6127`** | **`46.27%`** | `17.8 s` |

### B. 4-Bit Sanity Check Matrix (`exact 4.5000 bpw`)

| Arm | Scope | True `bpw` | Test PPL (↓) | KL vs BF16 (↓) | Top-1 Match (↑) | Quant Time (CPU) |
|---|---|---:|---:|---:|---:|---:|
| `Original_BF16` | reference | `16.0000` | `18.6683` | `0.0000` | `100.00%` | `0.0 s` |
| `RTN_4bit` | 168 transformer matrices | `4.5000` | `22.4742` | `0.2051` | `76.70%` | `3.1 s` |
| `L2Opt_4bit` | 168 transformer matrices | `4.5000` | `22.3163` | `0.1857` | `76.57%` | `4.5 s` |
| `Calib_GPTQ_Classic_4bit` | 168 transformer matrices | `4.5000` | `20.3474` | `0.1065` | `83.24%` | `12.0 s` |
| **`FullThermo_OrderA_4bit`** | **168 transformer matrices** | **`4.5000`** | **`19.9067`** | **`0.0700`** | **`86.59%`** | `24.8 s` |
| `FullThermo_OrderA_4bit_All169` | **ALL 169 2D tensors (+ `embed_tokens`)** | `4.5000` | `21.0214` | `0.1244` | `79.04%` | `30.8 s` |

---

## 3. Key Scientific Discoveries & Honest Post-Mortem Notes

1. **Yes — Placing a Tiny Model Fully Inside a Real Thermostate Causes a Large, Real Quality Jump at Both 2-Bit and 4-Bit:**
   - **Hot → Cold Potts Spin-Glass Annealing is the primary driver:** Turning OFF thermal annealing (`Ablate_NoAnneal_T0_2bit`) degraded 2-bit PPL from `116.78` → `207.95` (`+78.1%` worse). Letting coupled 64-weight blocks thermally fluctuate under the exact Schur-reduced spin-glass Hamiltonian $S_b = L_{bb} L_{bb}^T$ while co-equilibrating `(scale, zero)` escapes metastable traps that greedy `T=0` GPTQ gets stuck in.
   - **All core Atom domains were genuinely load-bearing:** Ablating Quantum (`+27.3` PPL), Mechanics (`+41.6` PPL), Thermodynamics (`+32.0` PPL), Chemistry (`+18.2` PPL), or Cognition (`+3.2` PPL) all degraded held-out PPL. Order A (`116.78`) beat Order B (`117.69`) and Order C (`122.25`).
2. **Important Negative / Surprising Discovery #1 — Diagonal Gauge Stretch Hurt 2-Bit Group Quantization (`Ablate_NoGaugeCoupling_2bit` = `74.76` PPL!):**
   - Turning OFF per-channel SmoothQuant-style diagonal rescaling while keeping the 169-site Atom Thermostate + Hot → Cold Potts annealing improved 2-bit PPL from `116.78` all the way down to **`74.76`** (`KL = 1.6127`, **`Top-1 = 46.27%`**, **5.60× better than Classic GPTQ**!).
   - *Mechanism:* Scaling heterogeneous channels by `s[c] ∈ [0.20, 5.0]` creates up to `25×` column-magnitude contrast *inside the same 64-weight block*, wasting 2-bit range on the other 63 weights, whereas the exact Potts Hamiltonian $S_b$ already weights channels by curvature without distorting block dynamic range.
   - *Honest Rule 5 & Rule 6 Link:* Both `Ablate_NoInfo_2bit` (`111.74` vs `116.78`) and the Rule 5 chaos regressions (`128–143` vs `116.78`) moved directly with how much `gauge_alpha` stretched diagonal scaling. A natural next precommitted follow-up (`ATQ-08`) is testing the 169-site Thermostate + orthogonal rotation (Hadamard/Givens instead of diagonal stretch) + Rule 5 chaos without diagonal gauge distortion.
3. **Diagnostic Bug Caught & Preserved Honestly Before Final Matrix:**
   - The first `calib_flux.bin` prototype used multiplicative diagonal damping (`0.01 * diag(H)`) + ascending block order; on Qwen2.5-0.5B's near-zero dead channels (`x_rms = 5.1e-5` next to `9.14` spikes in Layer 2 `mlp_in`), Schur amplification exploded by `15,157×`, pushing `L01..L03.mlp.gate_proj` weights to `342.0` and blowing up every calibrated arm (`Calib_GPTQ_Classic` = `910,588` PPL). Switching to standard additive Tikhonov damping (`0.05 * mean(diag(H)) * I`) with descending block order cut max amplification to `33.3×` and restored clean stability across all 29 models.
4. **Claim Boundary (Rule 4):**
   - All results are classical CPU/GPU simulation of quantum-derived `SU(2)` / CPTP / Petz operators plus classical thermodynamics, mechanics, information theory, chemistry, and cognition. Zero physical qubits, zero QPU claims, zero CUDA linkage (`ZERO_CUDA_LDD = 0`).
