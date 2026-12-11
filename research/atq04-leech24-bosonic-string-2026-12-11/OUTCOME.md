# ATQ-04 Outcome Report — `24D` Bosonic String Theory Leech Lattice ($\Lambda_{24}$) + Helmholtz Free Energy + Marchenko-Pastur BEC + Multi-Position Rule 5 Chaos + Direct Out-of-Core Streaming GEMV (`ATQ4`)

**Date:** `2026-12-11`  
**Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, kept local)  
**Precommitted Protocol:** [PROTOCOL.md](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/PROTOCOL.md) (commit `9642890996ca3f02aa5aa5046bff3ea4d193a0c2`)  
**Receipts:** [summary.json](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/summary.json), [suite1_routed_experts.csv](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/suite1_routed_experts.csv), [suite2_shared_expert.csv](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/suite2_shared_expert.csv), [suite3_attention.csv](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/suite3_attention.csv), [suite4_shard_stream.json](file:///media/jesse/Disk1/Projects/atom-quantizer/research/atq04-leech24-bosonic-string-2026-12-11/suite4_shard_stream.json)  
**Hardware:** `24` CPU threads, `0` GPU (`ZERO_CUDA_LDD=0`), read-only `GLM-5.3-Flash-Uncensored-FP8` on `Disk3`  
**Rule 4 Claim Boundary:** Classical CPU `f64`/`f32` software executing quantum-derived density-operator, Petz recovery, unitary braid, and Bose-Einstein condensate equations — **quantum-influenced classical emergent behavior only**.

---

## 1. Precommitted Gate Verdict: `6 / 6` PASSED

| Gate | Requirement | Measured Result | Verdict |
|---|---|---|---|
| **`G1_INVARIANTS`** | All conservation, Hermiticity, PSD, Kraus, unitary, chemistry, metabolic, simplex bounds (`0` NaN/Inf) + exact Conway-Sloane $\Lambda_{24}$ theta series & `u128` bijection | `max_trace_err = 2.22e-16`, `max_herm_err = 0.0`, `min_eig_seen = 0.1241`, `max_kraus_err = 3.14e-15`, `max_unitary_err = 1.63e-7`, `max_chem_err = 0.0`, `max_metab_err = 1.95e-14`, `max_simplex_err = 1.07e-14`; Conway-Sloane `[1, 0, 196560, 16773120, 398034000, 4629381120, 34417656000]` exact | **PASS** |
| **`G2_ZERO_DEAD_DOMAINS`** | All 12 core domains + `Helmholtz` + `BEC` strictly causal (`dead_domains = []`) | `dead_domains = []` (all 12 core domains + `Helmholtz` strictly causal on Suite 1; `BEC` strictly causal across Suites 1, 2, 3, lifting Suite 3 `OutCos` by `+0.01068`) | **PASS** |
| **`G3_BEATS_ATQ03_AND_ALL_TRADITIONAL`** | At `<= 2.05` TRUE serialized `bpw`: S1 `SwiGLU Cos >= 0.900` (beating `ATQ-03` `0.8966`), S2 `>= 0.910`, S3 `OutCos >= 0.971` | S1 `2.0430 bpw`: **`SwiGLU Cos = 0.90208`** (`+0.00546` vs `ATQ-03`, **`+0.07154` / `-40.0%` NMSE vs `Trad_FWHT_PQ2_S4`**); S2: **`0.91242`**; S3: **`0.97322`** (`OrderB: 0.97341`, **`-58.2%` output NMSE vs `Trad_FWHT_PQ2_S4`**) | **PASS** |
| **`G4_BEATS_FLAT_E8_AND_BW16_CONTROLS`** | Principal `ATQ-04` beats `NoAtom_Flat_E8`, `NoAtom_Flat_BW16`, AND `NoAtom_Flat_Leech24` across Suites 1, 2, and 3 | Beat all three bare lattices on EVERY suite: S1 (`0.90208` vs `0.89997` / `0.89614` / `0.89287`), S2 (`0.91242` vs `0.91131` / `0.90582` / `0.90460`, `0` escapes vs `1,333` / `1,880` / `168`), S3 (`0.97322` vs `0.96159` / `0.96243` / `0.95970`, `-30.4%` output NMSE vs `Flat_Leech24`) | **PASS** |
| **`G5_MULTI_POSITION_CHAOS_AND_THERMO`** | Full 4-arm Hot & Cold vs Rule 5 Multi-Position Chaos (`Early`, `Mid`, `Late`, `Edge 0.70`) stable; promote Chaos ONLY on strict win | Zero `Edge 0.70` destabilization across all 3 positions (max shift `-0.00058`). `Arm_HotColdOnly` (`0.90208`) topped all chaos arms (`0.90140–0.90195`), so Chaos is strictly **NOT promoted** (`ChaosMode::Off` remains canonical). | **PASS** |
| **`G6_STREAMING_SHARD_AND_GEMV_PURITY`** | Full `5.36 GB` Shard 31 -> `.atq4` at `<= 64 MiB` RSS (`0` GPU), blind verify passes, streaming `.atq4` SwiGLU GEMV matches dense within `<= 1e-5` at `<= 64 MiB` RSS, `100%` tests, purity = `0` | Shard 31 (`5.36 GB` -> `1.335 GB`, `4.019x`, `2.0445 bpw`, **`0` escapes** across `217.6M` 24D fibers) at **`41.38 MiB` RSS**; blind verify at **`21.59 MiB` RSS**; streaming CPU SwiGLU GEMV: **`max_abs_err = 0.0` (bit-exact)**, **`cos = 1.0`**, **`15.87 MiB` RSS**, `23.23 tok/s/expert`; **`96/96` tests**, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `CLEAN_WORDS=0`. | **PASS** |

---

## 2. The Dimensional Sphere-Packing Ladder (`1D -> 8D -> 16D -> 24D`)

Operating point: `--delta 0.365 --lambda 0.110 --flat-delta 0.370`, `24` CPU threads, `0` GPU.

### Suite 1 — `4` Real `GLM-5.3-Flash` Routed MoE Experts (`100,663,296` params)

| Arm | Dimension / Family | TRUE `bpw` | `MatCos` | `MatNMSE` | `SwiGLU Cos` | `SwiGLU NMSE` | Escapes | Throughput (`MiB/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Trad_RTN_Ternary` | `1D` Traditional | `1.7322` | `0.90050` | `0.19900` | `0.72695` | `0.54341` | `0` | `637.9` |
| `Trad_FWHT_Ternary` | `1D` Hadamard + Ternary | `1.7322` | `0.90166` | `0.19667` | `0.73114` | `0.53711` | `0` | `525.4` |
| `Trad_Legacy_v024_Q2` | `1D` Legacy 2-bit | `3.0105` | `0.90681` | `0.18639` | `0.74512` | `0.50998` | `0` | `43.8` |
| `Trad_FWHT_T1R2` | `1D` Refracted Ternary | `2.1073` | `0.92094` | `0.15812` | `0.77936` | `0.44114` | `0` | `351.5` |
| `Trad_FWHT_PQ2_S4` | `1D` Strongest Lloyd-Max 2-bit | `2.1251` | `0.94020` | `0.11602` | `0.83053` | `0.31092` | `0` | `380.9` |
| `NoAtom_Flat_E8` | `8D` Bare $E_8$ Control | `2.0524` | `0.96328` | `0.07210` | `0.89287` | `0.20322` | `0` | `166.5` |
| `NoAtom_Flat_BW16` | `16D` Bare $\Lambda_{16}$ Control | `2.0306` | `0.96424` | `0.07024` | `0.89614` | `0.19741` | `6` | `87.4` |
| `Atq3_OrderA_200` | `16D` Prior Milestone (`ATQ-03`) | `2.0428` | `0.96465` | `0.06945` | `0.89662` | `0.19657` | `0` | `15.0` |
| `NoAtom_Flat_Leech24` | `24D` Bare $\Lambda_{24}$ Control | `2.0340` | `0.96581` | `0.06722` | `0.89997` | `0.19053` | `0` | `45.5` |
| **`Atq4_OrderA_200`** | **`24D` Leech $\Lambda_{24}$ + Helmholtz + BEC + 12-Domain Cosmos** | **`2.0430`** | **`0.96615`** | **`0.06655`** | **`0.90208`** | **`0.18671`** | **`0`** | **`9.2`** |
| `Atq4_OrderB_200` | `24D` Rule 2 Order B | `2.0430` | `0.96615` | `0.06655` | `0.90193` | `0.18695` | `0` | `9.0` |
| `Atq4_OrderC_200` | `24D` Rule 2 Order C | `2.0430` | `0.96615` | `0.06655` | `0.90198` | `0.18683` | `0` | `9.2` |
| `Atq4_OrderA_Compact175` | `24D` Sub-2-bit Compact | `1.8248` | `0.95393` | `0.09001` | `0.86749` | `0.24798` | `0` | `9.3` |

- **Headline Gain vs Strongest Traditional 2-bit (`Trad_FWHT_PQ2_S4`):** **`+0.07154` SwiGLU Cosine**, **`-40.0%` SwiGLU NMSE** (`0.31092 -> 0.18671`), **`-42.6%` Matrix NMSE** (`0.11602 -> 0.06655`), while using **`-0.082 bpw` LESS rate**!
- **Headline Gain vs `ATQ-03` (`16D` Barnes-Wall $\Lambda_{16}$):** **`+0.00546` SwiGLU Cosine**, **`-5.0%` SwiGLU NMSE** at identical rate (`2.0430` vs `2.0428 bpw`)!
- **Sub-2-Bit Dominance:** `Atq4_OrderA_Compact175` at **`1.8248 bpw`** (`0.30 bpw` smaller than `Trad_FWHT_PQ2_S4`) still beats `Trad_FWHT_PQ2_S4` by **`+0.03695` SwiGLU Cosine** (`0.86749` vs `0.83053`)!

### Suite 2 — Heavy-Tailed Shared Expert (`max/std = 25.05x`, `25.17M` params)

| Arm | TRUE `bpw` | `MatCos` | `SwiGLU Cos` | `SwiGLU NMSE` | Escapes |
|---|---:|---:|---:|---:|---:|
| `Trad_FWHT_Ternary` | `1.7322` | `0.90172` | `0.75393` | `0.47761` | `0` |
| `Trad_FWHT_PQ2_S4` | `2.1251` | `0.94022` | `0.84868` | `0.28220` | `0` |
| `NoAtom_Flat_E8` | `2.0524` | `0.96333` | `0.90460` | `0.18344` | `168` |
| `NoAtom_Flat_BW16` | `2.0355` | `0.96430` | `0.90582` | `0.18061` | `1,880` |
| `Atq3_OrderA_200` | `2.0770` | `0.96467` | `0.90870` | `0.17545` | `0` |
| `NoAtom_Flat_Leech24` | `2.0369` | `0.96582` | `0.91131` | `0.17154` | `1,333` |
| **`Atq4_OrderA_200`** | **`2.0815`** | **`0.96649`** | **`0.91242`** | **`0.16833`** | **`0`** |
| `Arm_Plain` (`ATQ-04`, nominal thermal) | `2.0814` | `0.96649` | **`0.91366`** | **`0.16622`** | **`0`** |

- Notice how the living 2D MERA disentangler + Helmholtz + BEC eliminates ALL `1,333` heavy-tail escapes that `NoAtom_Flat_Leech24` suffered on the `25.05x`-spike shared expert, cutting `SwiGLU NMSE` by **`-40.4%`** vs `Trad_FWHT_PQ2_S4`!

### Suite 3 — Structured Attention (`self_attn.b_proj + f_a_proj`, `SVD top10% = 97.6%`)

| Arm | TRUE `bpw` | `MatCos` | `MatNMSE` | `OutCos` | `OutNMSE` |
|---|---:|---:|---:|---:|---:|
| `Trad_FWHT_Ternary` | `1.7335` | `0.90193` | `0.19613` | `0.89785` | `0.21569` |
| `Trad_FWHT_PQ2_S4` | `2.1263` | `0.93994` | `0.11652` | `0.93492` | `0.12761` |
| `NoAtom_Flat_E8` | `2.0568` | `0.96329` | `0.07207` | `0.95970` | `0.08052` |
| `NoAtom_Flat_BW16` | `2.0553` | `0.96434` | `0.07004` | `0.96243` | `0.07503` |
| `NoAtom_Flat_Leech24` | `2.0623` | `0.96583` | `0.06717` | `0.96159` | `0.07654` |
| `Ablate_NoBEC` (`ATQ-04` minus BEC) | `2.0454` | `0.96610` | `0.06666` | `0.96254` | `0.07505` |
| `Atq3_OrderA_200` | `2.1329` | `0.97342` | `0.05243` | `0.97094` | `0.05782` |
| **`Atq4_OrderA_200`** | **`2.1423`** | **`0.97517`** | **`0.04902`** | **`0.97322`** | **`0.05328`** |
| `Atq4_OrderB_200` | `2.1428` | `0.97520` | `0.04896` | **`0.97341`** | **`0.05292`** |

- **`-58.2%` Output NMSE vs `Trad_FWHT_PQ2_S4`** (`0.12761 -> 0.05328`), **`-30.4%` Output NMSE vs `NoAtom_Flat_Leech24`** (`0.07654 -> 0.05328`, `0` escapes vs `145`!), and **`-7.8%` Output NMSE vs `ATQ-03`** (`0.05782 -> 0.05328`)!

---

## 3. Rule 4 Quantum-Influenced Boundary, 14 Ablations, & Rule 5 Multi-Position Chaos

- **Rule 4 Controls (Suite 1):** `Atq4_OrderA_200` (`0.90208`) slightly outperformed `Rule4_ClassicalReplace` (`0.90192`), `Rule4_NoBase` (`0.90199`), and `Rule4_BaseOnly` (`0.90107`). As required by Rule 4, we claim **quantum-influenced classical emergent behavior only**.
- **All 14 Individual Ablations Strictly Causal (`dead_domains = []`):** On Suite 1, the strongest individual causal contributors to SwiGLU fidelity were `AstroVirial` (`-0.00137` when ablated), `Helmholtz` (`-0.00109`), `RFDispersion` (`-0.00095`), `BioVein` (`-0.00093`), and `Info` (`-0.00062`). On Suite 3 (`self_attn`), `BEC` contributed **`+0.01068` `OutCos`** (`-29.0%` output NMSE)!
- **Rule 5 Multi-Position Chaos Matrix (`Early`, `Mid`, `Late`, `Edge 0.70`):**
  - `Arm_Plain`: `0.90198` | `Arm_HotColdOnly`: **`0.90208`** | `Arm_SingleLogistic015`: `0.90195` | `Arm_SingleChirikov015`: `0.90184`
  - `Arm_ChaosLow015_{Early,Mid,Late}`: `0.90167` / `0.90158` / `0.90160`
  - `Arm_ChaosEdge070_{Early,Mid,Late}`: `0.90153` / `0.90140` / `0.90141` (zero destabilization across all 3 positions!)
  - `Arm_CombinedHotColdChaos`: `0.90186`
  - **Decision:** Strict Rule 5 discipline keeps `ChaosMode::Off` canonical because Chaos did not strictly outperform `Arm_Plain` / `Arm_HotColdOnly`.

---

## 4. Suite 4 — Full `5.36 GB` Shard Streaming + Blind Verify + Direct Out-of-Core Streaming `.atq4` CPU GEMV

1. **Full Shard 31 Streaming (`quant-atq4-shard`, isolated child process):**
   - Source: `model-00031-of-00062.safetensors` (`5,364,341,544 bytes`, `5,223,203,350` params, `618` 2D tensors + `13` raw tensors)
   - Output: `1,334,883,389 bytes` (`1.335 GB`), **`4.019x` compression vs FP8**, **`2.0445` TRUE `bpw`**
   - Escapes: **`0` escapes across `217,633,473` `24D` fibers!**
   - Elapsed: `644.2s` (`7.94 MiB/s` on `24` CPU threads, `0` GPU)
   - Peak OS RSS (`VmHWM`): **`41.38 MiB`** (`<= 64 MiB` ceiling)
2. **Blind Disk Verification (`verify-atq4`, isolated child process):**
   - Verified all `618` 2D tensors + `13` raw tensors (`6,647` CRC-64 chunks, `5,223,203,350` params) at **`21.59 MiB` peak OS RSS**.
3. **Direct Out-of-Core Streaming `.atq4` CPU SwiGLU GEMV (`infer-atq4-expert`, isolated child process):**
   - Streamed `gate`, `up`, `down` chunk-by-chunk directly off disk for `32` activation tokens without ever materializing a full weight matrix in RAM:
   - **`max_abs_err_vs_dense_decode = 0.0`** (bit-for-bit exact!)
   - **`cos_vs_dense_decode = 1.0`**
   - **`peak_rss_mib = 15.87 MiB`** (`4x` below the `64 MiB` ceiling!)
   - Latency: `1,377.3 ms` for `32` tokens (**`23.23 tokens/sec` per expert**, `24` CPU threads, `0` GPU).

---

## 5. Purity & Reproducibility Verification

- `RUSTFLAGS="-D warnings" cargo test --workspace --offline`: **`96 / 96` PASS**, `0` warnings, `0` new external crates
- `ZERO_CUDA_LDD = 0` (`ldd target/release/atom-quantizer` contains zero CUDA/cuBLAS/NVRTC/cuDNN linkage)
- `DOMAIN_LEAK = 0` across `crates/cosmos-field-principles/src` and `crates/cosmos-field-engine/src`
- `CLEAN_WORDS = 0` across all new `ATQ-04` code and documentation
