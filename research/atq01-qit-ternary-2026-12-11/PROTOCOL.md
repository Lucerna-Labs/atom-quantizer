# ATQ-01 Precommitted Protocol — Zero-GPU High-D Thermostate Ternary & QIT-Perception-Immune Quantizer

**Date:** `2026-12-11`  
**Branch:** `v0.3-atq-qit-ternary` (base `b0c70e2b5dc113d67daf940d955493292c2572b6`)  
**Target Hardware:** `13th Gen Intel Core i7-13700K` (`24` threads), `0` GPUs (`ZERO_CUDA_LDD=0`)  
**Source Model (Read-Only):** `/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8/` (`328,326,771,576` B across `62` `.safetensors` shards)  

---

## 1. Hypotheses Under Test

1. **H1 (Closed-Form Optimal Ternary + High-D Thermostate Spread vs Legacy v0.2.4 Q2):**  
   Replacing `v0.2.4`'s 8-point `rowH8 + maxabs/iterative Q2` (`~3.01 bpw`) with `5-trits/byte` base-3 packed global-optimum group ternary (`1.73–2.11 bpw`) preceded by high-dimensional orthonormal transforms (`D = 8..512`, plus optional Thermostate dual-phase Givens mixing) both **reduces compressed wire size (`< 2.15 bpw`) AND improves real cascaded SwiGLU output cosine** on `GLM-5.3-Flash-Uncensored-FP8` experts, with `0` GPU dependencies.
2. **H2 (High-D Dimension & Thermostate Lift Sensitivity):**  
   Increasing rotation width `D` from `0` -> `8` -> `32` -> `64` -> `128` -> `256` -> `512` (and enabling `thermo_lift = true` at `0` extra matrix storage bytes) redistributes heavy-tailed weight outliers across coordinates and strictly improves ternary reconstruction fidelity at equal `bpw`.
3. **H3 (QIT Sandwich + Dual-View Perception + Cognitive + Pure-Clone Immune vs Classical Controls):**  
   At exact matched byte budget (`upgrade_fraction = 0.30` of `G=128` groups), feeding Two Narrow Views (`view_a` raw spatial coordinate spike energy, `view_b` rotated spectral residual RMS) into `qit_perception_engine` improves or reveals causal sensitivity relative to `Control_SomaticDriftOn`, `Ablate_NoQitSandwich`, `Ablate_NoPetz`, `Ablate_NoPerception`, Rule 5/6 ablations, and matched-byte classical controls (`Classical_Residual`, `Classical_Variance`, `Classical_DualView`, `Null_UniformStrided`).
4. **H4 (Constant-RAM Out-of-Core Streaming Across Multi-GB Shards):**  
   Chunked row-by-row disk streaming (`chunk_rows = 256`) quantizes and blindly verifies an entire `5.3 GB` `GLM-5.3-Flash` shard (`model-00031-of-00062.safetensors`) strictly on CPU with uncontaminated OS peak RSS (`VmHWM < 512 MiB`), keeping massive `306 GB`-class conversion independent of RAM capacity.

---

## 2. Exact Pinned Workloads

- **Suite 1 (Dimension & Mode Frontier — 16 Experts, `402,653,184` parameters = `384 MiB` raw `FP8`):**  
  `L3.{E0,E72,E144,E216}`, `L15.{E0,E72,E144,E216}`, `L28.{E0,E72,E144,E222}`, `L43.{E0,E72,E144,E216}`.  
  **15 Arms:**
  1. `Legacy_v024_RowH8_Q2` (`~3.01 bpw`)
  2. `ATQ1_T1_D0_G128` (`rot=0`, `thermo=false`)
  3. `ATQ1_T1_D8_G128` (`rot=8`, `thermo=false`)
  4. `ATQ1_T1_D32_G128` (`rot=32`, `thermo=false`)
  5. `ATQ1_T1_D64_G128` (`rot=64`, `thermo=false`)
  6. `ATQ1_T1_D128_G128` (`rot=128`, `thermo=false`)
  7. `ATQ1_T1_D256_G128` (`rot=256`, `thermo=false`)
  8. `ATQ1_T1_D512_G128` (`rot=512`, `thermo=false`)
  9. `ATQ1_T1_D128_ThermoLift_G128` (`rot=128`, `thermo=true`)
  10. `ATQ1_T1_D256_ThermoLift_G128` (`rot=256`, `thermo=true`)
  11. `ATQ1_T1_D512_ThermoLift_G128` (`rot=512`, `thermo=true`)
  12. `ATQ1_T1_D256_ThermoLift_G64` (`rot=256`, `thermo=true`, `G=64`)
  13. `ATQ1_T1R1_D256_ThermoLift_G128` (`K=1` Refract outlier/128)
  14. `ATQ1_T1R2_D256_ThermoLift_G128` (`K=2` Refract outliers/128)
  15. `ATQ1_T2_D256_ThermoLift_G128` (Dual-Scale Residual Ternary)

- **Suite 2 (QIT Sandwich + Perception + Cognitive + Pure-Clone Immune Controls — 4 Depth-Spanning Experts, `100,663,296` params):**  
  `L3.E0`, `L15.E72`, `L28.E222`, `L43.E216` at `rot=256`, `thermo_lift=true`, `G=128`, matched `upgrade_fraction = 0.30`.  
  **21 Arms:** `QitPercep_OrderA`, `QitPercep_OrderB`, `QitPercep_OrderC`, `QitPercep_DualChannel_OrderA`, `Ablate_NoQitSandwich`, `Ablate_NoPetz`, `Control_SomaticDriftOn`, `Ablate_NoPerception`, `Ablate_NoCognition`, `Ablate_NoImmune`, `Ablate_NoThermo`, `Ablate_NoChemistry`, `Ablate_NoMechanics`, `Ablate_NoInfo`, `Ablate_NoChaos`, `Ablate_LogisticOnly`, `Ablate_RotorOnly`, `Classical_Residual`, `Classical_Variance`, `Classical_DualView`, `Null_UniformStrided`.

- **Suite 3 (Independent Streaming Round-Trip Verification):**  
  `glm53_16experts_t1.atq`, `glm53_16experts_t1r2.atq`, `glm53_16experts_t2.atq`, `glm53_4experts_qitsmart.atq` written cleanly and verified via `verify_atq_stream`.

- **Suite 4 (Out-of-Core `5.3 GB` Shard Streaming Proof):**  
  Fresh child-process `quant-safetensors` + fresh child-process `verify` over entire `model-00031-of-00062.safetensors` (`606` `F8_E4M3` matrices + `BF16`/`F32` shard tensors) in `256`-row chunks.

- **Evaluation Probes:**  
  `32` deterministic real-scale `R^4096` vectors (`rms = 1.0`) combining Gaussian body and ~2% sparse channel spikes (`4.5x`), pushed through exact `GLM-5.3-Flash` `SwiGLU` (`swiglu_limit = 10.0`).

---

## 3. Precommitted Pass / Fail Gates (Immutable)

- **G1 (QIT + Perception + Immune Mathematical Invariants):** `max_trace_err <= 1e-12`, `max_herm_err <= 1e-12`, `max_kraus_err <= 1e-12`, `max_chem_err <= 1e-12`, `max_simplex_err <= 1e-12`, zero nonfinite values.
- **G2 (Packed GEMV & Streaming CRC Roundtrip):** `max_packed_vs_dense_err < 1e-4` across all `ATQ1` modes; all 4 Suite 3 archives pass blind `verify_atq_stream`.
- **G3 (Upgrade Over Legacy v0.2.4 Q2):** At least one `ATQ1_T1`/`T1R2` tier simultaneously achieves smaller `bpw` (`< 2.15 bpw` vs legacy `~3.01 bpw`) AND strictly higher cascaded `swiglu_cos` than `Legacy_v024_RowH8_Q2`.
- **G4 (Matched-Byte Control & Ablation Honesty):** All 20 single-channel Suite 2 arms execute on **identical byte count**, and `DualChannel` stays `<=` that byte budget. Report all deltas vs `Classical_Variance`, `Classical_DualView`, `Classical_Residual`, `Control_SomaticDriftOn`, and ablations truthfully without post-hoc threshold tuning.
- **G5 (Out-of-Core Bounded RAM Streaming):** Suite 4 child `quant-safetensors` and child `verify` both complete with `VmHWM < 512 MiB` on the full `5.3 GB` shard and delete temporary shard output cleanly.
- **Hygiene Gates:** `ZERO_CUDA_LDD=0`, zero new external `crates.io` crates in `Cargo.lock`, `DOMAIN_AGNOSTIC_WORD=0`, `CLEAN_WORDS=0`.
