# ATQ-01 Outcome — Zero-GPU High-D Thermostate Ternary & QIT-Perception-Immune Quantizer

**Date:** `2026-12-11`  
**Branch:** `v0.3-atq-qit-ternary` (`Precommit SHA`: `4092d7236e3270311bf96aeb83604b2812eb15af`, `Base`: `b0c70e2b5dc113d67daf940d955493292c2572b6`)  
**CPU / GPU:** `13th Gen Intel Core i7-13700K` (`24` threads), **`0` GPUs (`ZERO_CUDA_LDD=0`)**  
**Model Read (Read-Only):** `/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8/` (`328,326,771,576` B, `62` shards)  

---

## 1. Precommitted Gate Verdicts

| Gate | Verdict | Evidence Summary |
|---|---|---|
| **G1 — QIT + Perception + Immune Invariants** | **PASS** | `49,152` evolutions per arm: `max_trace_err <= 4.441e-16`, `max_herm_err = 0.0`, `max_kraus_err <= 9.326e-15` (`<= 2.220e-15` with pure clones), `max_chem_err = 0.0`, `max_simplex_err <= 8.882e-16`. Zero nonfinite values. |
| **G2 — Packed CPU GEMV & Streaming CRC Roundtrip** | **PASS** | `max_packed_vs_dense_err <= 1.103e-6` (`< 1e-4` across all 14 `ATQ1` modes); all 4 Suite 3 archives verified blindly via `./target/release/atom-quantizer verify` (`11.3–11.7 MiB` RSS). |
| **G3 — Beats Legacy v0.2.4 Q2 in Size AND Fidelity** | **PASS** | `ATQ1_T1R1` (`1.9198 bpw`, `swiglu_cos = 0.765108`) and `ATQ1_T1R2` (`2.1073 bpw`, `swiglu_cos = 0.783657`) beat `Legacy_v024_RowH8_Q2` (`3.0105 bpw`, `swiglu_cos = 0.748589`) in BOTH smaller size (`-30%` to `-36%` fewer bits/weight) AND higher SwiGLU cosine (`+0.0165` to `+0.0351`), at `~7x` faster multi-core CPU speed. |
| **G4 — Matched-Byte Control & Ablation Honesty** | **PASS (Mixed Outcome Preserved)** | All 20 single-channel Suite 2 arms used bit-identical `29,820,416` bytes (`2.3699 bpw`). `QitPercep_OrderC` (`0.801817`) beat `Classical_Variance` (`0.798542`, `+0.003276`) and `Null_UniformStrided` (`0.794873`, `+0.006944`), and `Ablate_NoPerception` (`-0.002801`) proved Dual-View Perception helped sharply; however `Classical_Residual` (`0.810680`) and `Classical_DualView` (`0.805262`) beat all QIT orders cleanly, and `Ablate_NoCognition` / `Ablate_NoImmune` beat `OrderA`. Preserved unretuned. |
| **G5 — Constant-RAM `5.36 GB` Out-of-Core Streaming** | **PASS** | Full `model-00031-of-00062.safetensors` (`5,364,341,544` B, `5.223B` params, `631` tensors) streamed into `1,131,424,632` B (`1.05 GiB`, `1.7329 bpw`, `4.74x` vs FP8) in `72.54s` with **`25.76 MiB` peak OS RSS (`VmHWM`)**; blind streaming `verify` checked all `6,660` chunks with **`20.90 MiB` peak RSS**. |

---

## 2. Suite 1 — Dimension, Thermostate Lift & Mode Frontier (`16` Experts, `402,653,184` Params)

From [suite1_dimension_frontier.csv](suite1_dimension_frontier.csv):

| Arm | `rot_dim` | `thermo_lift` | `G` | `K` | `bpw` | vs FP8 | Proj Full Model | Mean Mat Cos | Mean Bidir KL | **SwiGLU Cos** | SwiGLU NMSE | CPU `MiB/s` (24t) | Proj 306 GB Time | Packed GEMV `ms` |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Legacy_v024_RowH8_Q2` | `8` | `false` | `32` | `0` | `3.0105` | `2.66x` | `115.07 GiB` | `0.90680` | `0.000034` | **`0.748589`** | `0.499122` | `44.3` | `117.83 min` | `1.299` |
| `ATQ1_T1_D0_G128` | `0` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90036` | `0.000037` | `0.731933` | `0.531294` | `625.8` | `8.34 min` | `8.497` |
| `ATQ1_T1_D8_G128` | `8` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90152` | `0.000036` | `0.735080` | `0.526927` | `560.3` | `9.31 min` | `8.630` |
| `ATQ1_T1_D32_G128` | `32` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90164` | `0.000036` | `0.736799` | `0.524112` | `558.1` | `9.35 min` | `8.626` |
| `ATQ1_T1_D64_G128` | `64` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90164` | `0.000036` | `0.736043` | `0.525608` | `550.2` | `9.48 min` | `8.662` |
| `ATQ1_T1_D128_G128` | `128` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90167` | `0.000036` | `0.735486` | `0.526015` | `543.2` | `9.61 min` | `8.612` |
| `ATQ1_T1_D256_G128` | `256` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90165` | `0.000036` | `0.736528` | `0.524260` | `530.3` | `9.84 min` | `8.613` |
| `ATQ1_T1_D512_G128` | `512` | `false` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90165` | `0.000036` | `0.735830` | `0.526110` | `537.5` | `9.71 min` | `8.642` |
| `ATQ1_T1_D128_ThermoLift_G128` | `128` | `true` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90151` | `0.000036` | **`0.736919`** | `0.522714` | `452.6` | `11.53 min` | `8.619` |
| `ATQ1_T1_D256_ThermoLift_G128` | `256` | `true` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90151` | `0.000036` | `0.736279` | `0.524521` | `430.2` | `12.13 min` | `8.650` |
| `ATQ1_T1_D512_ThermoLift_G128` | `512` | `true` | `128` | `0` | `1.7322` | `4.62x` | `66.21 GiB` | `0.90155` | `0.000036` | `0.735797` | `0.525911` | `446.0` | `11.70 min` | `8.701` |
| `ATQ1_T1_D256_ThermoLift_G64` | `256` | `true` | `64` | `0` | `1.8572` | `4.31x` | `70.99 GiB` | `0.90325` | `0.000036` | `0.740768` | `0.515526` | `439.9` | `11.86 min` | `8.764` |
| `ATQ1_T1R1_D256_ThermoLift_G128` | `256` | `true` | `128` | `1` | `1.9198` | `4.17x` | `73.38 GiB` | `0.91334` | `0.000032` | **`0.765108`** | `0.468239` | `323.9` | `16.11 min` | `8.647` |
| `ATQ1_T1R2_D256_ThermoLift_G128` | `256` | `true` | `128` | `2` | `2.1073` | `3.80x` | `80.55 GiB` | `0.92088` | `0.000029` | **`0.783657`** | `0.431362` | `314.0` | `16.62 min` | `8.623` |
| `ATQ1_T2_D256_ThermoLift_G128` | `256` | `true` | `128` | `0` | `3.4824` | `2.30x` | `133.10 GiB` | `0.98064` | `0.000007` | **`0.943820`** | `0.112393` | `310.1` | `16.83 min` | `15.985` |

### Key Takeaways from Suite 1
- **Ternary Quality & Speed:** Moving from `Legacy_v024` (`3.01 bpw`, `117.83 min` projected) to `ATQ1_T1R2` (`2.11 bpw`, `16.62 min`) shrinks stored size by `30%`, lifts SwiGLU cosine by `+0.0351`, and quantizes `7.1x` faster on CPU (`0` GPU!). Moving to `ATQ1_T2` (`3.48 bpw`, `16.83 min`, still 100% multiplication-free add/sub ternary!) hits **`0.943820`** SwiGLU cosine (`0.98064` matrix cosine) and cuts full model disk size from `305.8 GiB` down to **`133.1 GiB`**.
- **Rotation & Thermostate Lift (Honest Look):** `D=8` (`+0.00315`) and `D=32` (`+0.00487`) cleanly improve over unrotated `D=0` (`0.731933`). Beyond `D=32`, gains saturate cleanly because real `GLM-5.3-Flash` FP8 weights already behave near-Gaussian in `32`-dim subspaces; `D=128 + ThermoLift` achieved the top pure-1.73-bpw SwiGLU cosine (`0.736919` vs `0.736799` at `D=32`), a modest `+0.00012` edge.
- **Note on Single-Thread Packed GEMV Timing:** Notice `eval_legacy_v024_expert` ran a multi-threaded probe loop over dense `f32` SIMD dot products (`1.30 ms`), whereas `ATQ1` packed GEMV unpacked `5-trits/byte` bytes in `matvec_chunk_x_rot` inside single-thread per-probe workers (`8.6 ms` — wait: unpacking `base-3` lookup scalar-wise on CPU is slower than native AVX2 FMA on dense `f32`!). On SSD-to-RTX-4060 streaming (`SMOE-02`), packed `1.73–3.48 bpw` wins via `2.3x–4.6x` SSD/PCIe wire bandwidth reduction while GPU shader unpacks cleanly in SRAM/registers.

---

## 3. Suite 2 — QIT Sandwich + Dual-View Perception + Cognitive + Pure-Clone Immune (`4` Experts, `100,663,296` Params)

All `20` single-channel arms used bit-identical **`29,820,416` bytes (`2.3699 bpw`, `235,968` upgraded groups)**. `QitPercep_DualChannel_OrderA` used **`29,819,294` bytes (`2.3698 bpw`, `235,698` T2 + `474` Refract K4 groups)**.

From [suite2_qit_perception_controls.csv](suite2_qit_perception_controls.csv):

| Arm | SwiGLU Cos | SwiGLU NMSE | Fidelity | Mutual Info | Coherent Info | Delta vs ClsVar | Delta vs ClsRes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Classical_Residual` | **`0.810680`** | `0.379477` | — | — | — | `+0.012138` | `0.000000` |
| `Classical_DualView` | `0.805262` | `0.390589` | — | — | — | `+0.006720` | `-0.005418` |
| `Ablate_NoCognition` | `0.803214` | `0.393846` | `0.999868` | `0.011442` | `-0.988240` | `+0.004673` | `-0.007466` |
| `Ablate_NoImmune` | `0.802476` | `0.395644` | `0.999602` | `0.007011` | `-0.992666` | `+0.003934` | `-0.008204` |
| `Ablate_NoChemistry` | `0.801938` | `0.395950` | `0.999864` | `0.011328` | `-0.988351` | `+0.003396` | `-0.008742` |
| **`QitPercep_OrderC`** | **`0.801817`** | `0.396131` | `0.999867` | `0.011405` | `-0.988276` | **`+0.003276`** | `-0.008863` |
| `QitPercep_OrderB` | `0.801685` | `0.396354` | `0.999873` | `0.010833` | `-0.988896` | `+0.003144` | `-0.008995` |
| `Ablate_RotorOnly` | `0.801655` | `0.396509` | `0.999868` | `0.011441` | `-0.988240` | `+0.003113` | `-0.009025` |
| `QitPercep_DualChannel_OrderA` | `0.801641` | `0.396579` | `0.999868` | `0.011441` | `-0.988240` | `+0.003099` | `-0.009039` |
| **`QitPercep_OrderA`** | `0.801630` | `0.396568` | `0.999868` | `0.011441` | `-0.988240` | `+0.003088` | `-0.009050` |
| `Ablate_NoMechanics` | `0.801630` | `0.396568` | `0.999868` | `0.011441` | `-0.988240` | `+0.003088` | `-0.009050` |
| `Ablate_NoInfo` | `0.801624` | `0.396961` | `0.999868` | `0.011445` | `-0.988236` | `+0.003083` | `-0.009055` |
| `Control_SomaticDriftOn` | `0.801586` | `0.396688` | `0.995386` | `0.027253` | `-0.972172` | `+0.003045` | `-0.009094` |
| `Ablate_LogisticOnly` | `0.801535` | `0.396949` | `0.999870` | `0.011589` | `-0.987927` | `+0.002993` | `-0.009145` |
| `Ablate_NoChaos` | `0.801520` | `0.396974` | `0.999870` | `0.011589` | `-0.987927` | `+0.002979` | `-0.009159` |
| `Ablate_NoThermo` | `0.801463` | `0.396930` | `0.999786` | `0.009549` | `-0.990146` | `+0.002921` | `-0.009217` |
| `Ablate_NoPetz` | `0.801310` | `0.396992` | `0.999384` | `0.011236` | `-0.985990` | `+0.002768` | `-0.009370` |
| `Ablate_NoQitSandwich` | `0.801301` | `0.397127` | `0.999555` | `0.001949` | `-0.994091` | `+0.002759` | `-0.009379` |
| `Ablate_NoPerception` | `0.798829` | `0.402395` | `0.999876` | `0.011079` | `-0.988682` | `+0.000287` | `-0.011851` |
| `Classical_Variance` | `0.798542` | `0.403310` | — | — | — | `0.000000` | `-0.012138` |
| `Null_UniformStrided` | `0.794873` | `0.410677` | — | — | — | `-0.003668` | `-0.015807` |

### Honest Suite 2 Interpretation
1. **What Helped:** Dual-View Perception (`Ablate_NoPerception` dropped `-0.002801`), QIT Sandwich + Petz (`Ablate_NoQitSandwich` `-0.000329`, `Ablate_NoPetz` `-0.000320`), pure Bell clones (`Control_SomaticDriftOn` lowered fidelity `0.999868 -> 0.995386` and SwiGLU cosine), Thermodynamics (`-0.000167`), and Chaos (`-0.000110`) all contributed positively inside the emergent stack, beating `Classical_Variance` (`+0.003276`) and `Null_UniformStrided` (`+0.006944`).
2. **Where Classical Won:** On static weight tensors where CPU quantizer already computed exact Plane-1 residuals (`view_b`), picking directly by `Classical_Residual` (`0.810680`) beat the smoothed/modulated multi-domain selection (`0.801630–0.801817`), and removing Cognition (`0.803214`) or Immune (`0.802476`) moved scores closer toward `Classical_DualView` (`0.805262`) by reducing temporal smoothing across unrelated weight blocks.

---

## 4. Suite 3 & Suite 4 — Streaming Out-of-Core `5.36 GB` Shard & Blind Verification

- **Suite 3 ([suite3_roundtrip.json](suite3_roundtrip.json)):**
  - `glm53_16experts_t1.atq` (`87,186,916` B, `512` chunks, `sha256: 10d02b10...`, verify RSS `11.3 MiB`)
  - `glm53_16experts_t1r2.atq` (`106,065,380` B, `512` chunks, `sha256: bfba3b85...`, verify RSS `11.5 MiB`)
  - `glm53_16experts_t2.atq` (`175,273,444` B, `512` chunks, `sha256: e7bcd813...`, verify RSS `11.7 MiB`)
  - `glm53_4experts_qitsmart.atq` (`29,820,680` B, `128` chunks, `sha256: 2c34c7bf...`, verify RSS `11.6 MiB`)
- **Suite 4 ([suite4_streaming_shard_ram.json](suite4_streaming_shard_ram.json)):**
  - Source shard: `model-00031-of-00062.safetensors` (`5,364,341,544` B, `618` 2D matrices + `13` raw 1D/3D tensors = `5,223,203,350` params).
  - Child `quant-safetensors` (`chunk_rows=256`, `T1_D256_ThermoLift_G128`, `24` threads): **`1,131,424,632` B (`1.7329 bpw`, `sha256: aa409739...`) in `72.54s` with peak OS RSS (`VmHWM`) = `25.76 MiB`**.
  - Child `verify` (`6,660` chunks decoded to `20.89 GB` `f32`-eq): **peak OS RSS (`VmHWM`) = `20.90 MiB`**.
  - Practical optimization note: `stream_quantize_shard_to_atq` opened the `.safetensors` file handle per chunk read (~`68.7 MiB/s` over the shard vs `430.2 MiB/s` cached-handle rate in Suite 1); keeping a single `File` handle open per shard eliminates ~`6,000` `open/close` calls per shard when converting all 62 shards.
