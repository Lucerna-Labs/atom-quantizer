# Atom Quantizer (`ATQ-01`–`ATQ-07`) — Developer Architecture, 5W+1H Record & From-Scratch Recreation Guide

**Colloquial / everyday search phrases & aliases:** `atom-quantizer`, `my quantizer app`, `quantizer app`, `ATQ-05`, `ATQ-07`, `full model thermostate quantizer`, `real thermostate quantization`, `placing a tiny model in a thermodynamic state`, `2-bit thermostate quantization`, `4-bit thermostate quantization`, `Qwen2.5-0.5B thermostate`, `169-site thermostate`, `Potts spin glass quantizer`, `Leech24 quantizer`, `zero CUDA quantizer`, `no CUDA quantizer`, `3.6x better than GPTQ`, `5.6x better than GPTQ`, `74.76 PPL 2-bit`, `116.78 PPL 2-bit`, `19.91 PPL 4-bit`, `86.6% match at 4-bit`.

---

## 1. WHO — Owner, Builder Substrate, Hardware Boundaries & Consumers

- **Owner:** Jesse (`Rekonquest`).
- **Builder / Runtime Substrate:** Classical x86-64 Linux PC (Intel i7-13700K, 24 logical threads), pure Rust (`edition = 2021`, `opt-level = 3`, `lto = "thin"`), zero CUDA linkage (`ZERO_CUDA_LDD = 0`), zero external `crates.io` dependencies inside all pure `#![no_std]` Atom crates.
- **Hardware Isolation & Evaluation:**
  - All quantization runs 100% on CPU (`ZERO_CUDA_LDD = 0`) in `atom-quantizer` (with optional runtime `dlopen("libcuda.so.1")` PTX path solely for `ATQ-05` 300B+ MoE shard compression).
  - `ATQ-07` end-to-end held-out PyTorch BF16 evaluation (`Qwen2.5-0.5B-Instruct`) ran on `NVIDIA GeForce RTX 5070 Ti` (`0000:01:00.0`, `CUDA_VISIBLE_DEVICES=0`) using `/media/jesse/Disk1/ComfyUI/.venv/bin/python` (`torch 2.11.0+cu128`, `transformers 5.22.1`, `safetensors 0.8.0`).
- **Downstream Consumers:** Local LLM compression (`GLM-5.3-Flash-ATQ5` on Disk 3, `Qwen2.5-0.5B-Instruct` `.atq7` archives on Disk 1), `atom-sata-thermo-moe` (`SMOE-07` streaming inference), and future `ATQ-08` orthogonal-rotation thermostate quantization.

---

## 2. WHAT — Official Milestones, Everyday Terms & Verified Benchmarks

`atom-quantizer` is a pure-Rust zero-CUDA research & production weight-quantization suite with two active canonical engines:

1. **`ATQ-05` (Projective Riemannian Geometry + Block-24D Oblique Nullspace Projection on Bosonic String Leech Lattice $\Lambda_{24}$, 2026-12-11):**
   - `6/6` precommitted gates PASS; `93.91%` SwiGLU cosine at `2.039 bpw` (`96.84%` at `2.53 bpw`, `98.97%` Attention), `0.0` bit-exact streaming CPU GEMV in `20.74 MiB` RAM.
   - Compressed full 62-shard `GLM-5.3-Flash` (`305.81 GiB` FP8 -> `77.07 GiB` `.atq5`, `3.96x` smaller than FP8 / `~8x` vs BF16).
2. **`ATQ-07` (Full-Model Coupled `169`-Site Real Thermostate + Hot-to-Cold Potts Spin-Glass Quantization on `Qwen2.5-0.5B-Instruct`, 2026-12-19):**
   - Places all `169` sites of `Qwen2.5-0.5B-Instruct` (`embed_tokens` + `24 layers × 7 projections`) simultaneously inside one coupled 6-domain quantum-reinforced thermodynamic graph (`crates/model-thermostate-principles` + `crates/model-thermostate-engine`, `#![no_std]`, `#![forbid(unsafe_code)]`, `0` external crates, `DOMAIN_LEAK = 0`).
   - Evaluates `29` precommitted models end-to-end on the **entire held-out WikiText-2 `test` split (`584` chunks = `298,424` tokens)** + exact `151,936`-vocab Logit KL & Top-1 agreement vs untouched BF16 (`PPL = 18.6683`) + `6` greedy chat prompts after blind CRC32 + SHA-256 `.atq7` roundtrip decode:
     - **2-Bit (`exact 2.5000 bpw`, `111.82 MB` vs `715.65 MB` BF16 = `6.40×` smaller):**
       - `RTN_2bit`: PPL `496,016.80` (`KL = 10.26`, `Top1 = 0.72%`)
       - `L2Opt_2bit`: PPL `55,515.64` (`KL = 7.98`, `Top1 = 2.94%`)
       - `FullThermo_DataFree_2bit` *(zero text)*: PPL `31,761.57` (`15.6×` better than RTN, `1.75×` better than L2Opt)
       - `Calib_GPTQ_Classic_2bit` *(strong `T=0` GPTQ)*: PPL `418.42` (`KL = 3.25`, `Top1 = 24.96%`)
       - `Calib_GPTQ_Smooth05_2bit` *(SmoothQuant 0.5 + GPTQ)*: PPL `358.40` (`KL = 3.15`, `Top1 = 26.06%`)
       - **`FullThermo_OrderA_2bit` (Principal):** PPL **`116.78`** (**`3.58×`** lower PPL than Classic GPTQ, **`3.07×`** lower than Smooth+GPTQ, `KL = 1.97`, `Top1 = 39.75%`, `22.6s` on CPU)
       - **`Ablate_NoGaugeCoupling_2bit` (Thermostate + Potts annealing without diagonal stretch):** PPL **`74.76`** (**`5.60×`** lower PPL than Classic GPTQ, **`4.79×`** lower than Smooth+GPTQ, `KL = 1.61`, **`Top1 = 46.27%`**, `17.8s` on CPU!)
       - `Ablate_NoAnneal_T0_2bit` *(turning off Hot→Cold Gibbs annealing)*: PPL degraded `116.78 -> 207.95` (`+78.1%` worse), proving thermal annealing is load-bearing.
     - **4-Bit (`exact 4.5000 bpw`, `201.28 MB` = `3.56×` smaller):**
       - `RTN_4bit`: PPL `22.47` (`KL = 0.2051`, `Top1 = 76.70%`)
       - `L2Opt_4bit`: PPL `22.32` (`KL = 0.1857`, `Top1 = 76.57%`)
       - `Calib_GPTQ_Classic_4bit`: PPL `20.35` (`KL = 0.1065`, `Top1 = 83.24%`)
       - **`FullThermo_OrderA_4bit`:** PPL **`19.91`** (`+1.24` vs BF16 `18.67`), **`KL = 0.0700`** (`-34.3%` KL vs GPTQ, `-65.9%` vs RTN), **`Top1 = 86.59%`** (`+3.35 pp` vs GPTQ, `+9.9 pp` vs RTN)
       - **`FullThermo_OrderA_4bit_All169`** *(quantizing ALL 169 2D tensors including tied `embed_tokens` = `99.986%` of total model into `277.9 MB`)*: PPL **`21.02`** (`Top1 = 79.04%`), still beating 4-bit RTN & L2Opt that left embeddings in BF16.

---

## 3. WHY — Physical Breakthrough & Anti-Regression Warnings

- **Why Standard Quantizers Fail on Tiny Models at Low Bit-Width:**
  - Standard RTN / L2Opt round each 64-weight group independently without layer-wide thermal coupling or input-curvature awareness.
  - Standard GPTQ (`T = 0` greedy quench) locks discrete weights one column at a time with fixed `(scale, zero)`, getting trapped in frustrated metastable spin-glass minima of the integer quadratic form $E(q) = \frac{1}{2}(\hat{w} - w)^T H (\hat{w} - w)$.
- **Why the Full-Model Coupled Thermostate Works:**
  1. All `169` model tensors evolve together inside one coupled 6-domain thermodynamic lattice (`SU(2)` quantum-derived walk + CPTP Kraus/Petz base, symplectic Velocity-Verlet mechanics, conservative Fourier heat conduction + Helmholtz free energy, 4-band info entropy/KL, reversible Arrhenius chemistry `A + B <-> C`, and predictive-coding cognition).
  2. Each 64-weight group is annealed Hot → Cold via canonical Gibbs/Boltzmann heat-bath sampling under the exact Schur-reduced Potts Spin-Glass Hamiltonian $S_b = L_{bb} L_{bb}^T$ while co-equilibrating exact closed-form $S_b$-weighted `(scale, zero)` at every temperature plateau, then conducting exact FP16-aware residual heat to remaining blocks via lower-Cholesky Schur transport.
- **EXPLICIT ANTI-REGRESSION WARNINGS (NEVER REBUILD THESE):**
  1. **NEVER use multiplicative diagonal damping (`0.01 * diag(H)`) on Cholesky `H`:** Qwen2.5-0.5B has near-zero dead channels (`x_rms = 5.1e-5`) next to `9.14` spikes (`180,000×` ratio); multiplicative damping amplified Schur error by `15,157×`, blowing weights to `342.0` and PPL to `910,588`. ALWAYS use **additive Tikhonov damping** `H + (0.05 * mean(diag(H))) * I` and descending block-energy order (`max_amp = 33.3×`).
  2. **NEVER default to diagonal SmoothQuant stretching (`s[c] ∈ [0.20, 5.0]`) inside 2-bit group-64 blocks:** `Ablate_NoGaugeCoupling_2bit` proved that skipping diagonal stretch dropped 2-bit PPL from `116.78` down to **`74.76`** (`+6.5 pp` Top-1), because stretching columns inside a shared 64-weight group wastes 2-bit range on the other 63 weights while the exact Potts Hamiltonian $S_b$ already handles channel curvature natively. Use orthogonal rotations (Hadamard/Givens) instead of diagonal stretch in future `ATQ-08`.
  3. **NEVER revive retired `ATQ-04` or falsified `ATQ-06` (EigenSheet / Gravity-Antimatter):** `ATQ-04` is superseded by `ATQ-05`; `ATQ-06` regressed against `ATQ-05` and was cleanly removed (`9541474`).
  4. **Rule 5 Chaos Warning:** In `ATQ-07`, none of the 5 Logistic/Chirikov chaos controls beat `NoChaos` (`116.78`) on PPL (`128.14–143.39`); do NOT force chaos on by default until orthogonal-rotation `ATQ-08` re-tests chaos cleanly without diagonal stretch amplification.

---

## 4. WHERE — Exact Local Paths, Repos & Artifacts

- **Canonical Local Repository (Disk 1):** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, kept local — NOT pushed to public `Lucerna-Labs/atom-quantizer`).
- **Two-Crate `#![no_std]` ATQ-07 Atom Component:**
  - `/media/jesse/Disk1/Projects/atom-quantizer/crates/model-thermostate-principles/`
  - `/media/jesse/Disk1/Projects/atom-quantizer/crates/model-thermostate-engine/`
- **Outer Conventional Bridge & Scripts:**
  - `/media/jesse/Disk1/Projects/atom-quantizer/src/thermostate_quant.rs`
  - `/media/jesse/Disk1/Projects/atom-quantizer/scripts/atq07_extract_calib_flux.py`
  - `/media/jesse/Disk1/Projects/atom-quantizer/scripts/atq07_run_benchmark.py`
- **Target Model & Disjoint Dataset (Disk 1):**
  - `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct/` (`model.safetensors`, `988 MB` BF16, untouched read-only)
  - `/media/jesse/Disk1/Datasets/wikitext-2-raw/{wiki.train.raw,wiki.test.raw}`
- **Research Protocol, Outcomes & Preserved Archives:**
  - `/media/jesse/Disk1/Projects/atom-quantizer/research/atq07-full-model-thermostate-2026-12-19/{PROTOCOL.md,OUTCOME.md,results.json,results.csv,generations.json}`
  - `/media/jesse/Disk1/Projects/atom-quantizer/artifacts/atq07-thermostate-2026-12-19/` (`calib_flux.bin`, `calib_flux_meta.json`, and preserved verified `.atq7` archives: `FullThermo_OrderA_2bit.atq7`, `Ablate_NoGaugeCoupling_2bit.atq7`, `FullThermo_OrderA_4bit.atq7`, `FullThermo_OrderA_4bit_All169.atq7`, `Calib_GPTQ_Smooth05_2bit.atq7`, `RTN_2bit.atq7`)
- **Obsidian Memory Note:** `Notes/Projects/atom-quantizer/ATQ-07 Full-Model 169-Site Thermostate Quantization - 2026-12-19.md`

---

## 5. HOW — Crate Map, Equations, Invariants & Binary Wire Protocol

- **Workspace Crate Separation (Strict Rule 1 Boundary):**
  - `crates/model-thermostate-principles` (`#![no_std]`, `#![forbid(unsafe_code)]`, `0` external deps, `DOMAIN_LEAK = 0`):
    - Graph: `N_SHELLS = 24`, `NODES_PER_SHELL = 7`, `BOUNDARY_SITE = 0`, `N_SITES = 169`, `N_EDGES = 383` coupled edges (boundary ↔ shell 0, 11 intra-shell edges/shell, 5 inter-shell cascade+residual edges/transition, shell 23 exit → boundary ring closure).
    - **Quantum Base (`op_quantum_step`):** `2×2` Hermitian density operator $\rho_i$, exact Bloch-axis `SU(2)` unitary $U_i = \cos\theta I - i\sin\theta(\hat{n}\cdot\vec{\sigma})$, 4-Kraus GAD + PD CPTP bath ($\sum K_k^\dagger K_k = I$, `max_kraus_err <= 4.44e-16`), crystal-modulated Petz recovery (`max_trace_err <= 6.66e-16`, `max_herm_err = 0.0`, `min_eig >= 0.21`).
    - **Mechanics (`op_mechanics_step`):** Exact antisymmetric pairwise spring/phase/thermal Velocity-Verlet (`sum f_int = 0`, `max_momentum_err < 1e-15`) + discrete gauge shear `gauge_pot`.
    - **Thermodynamics (`op_thermo_step`):** Exact pairwise antisymmetric Fourier heat conduction (`dQ_{uv} = -dQ_{vu}`) + reversible bath exchange with finite `q_bath` (`|(sum U_i + q_bath) - E_total| <= 3.41e-13`), Landauer/thermal entropy, Helmholtz free energy $F_i = U_i - T_i S_i$.
    - **Information Theory (`op_info_step`):** 4-band normalized spectrum simplex (`|sum - 1| < 1e-15`), exact Shannon entropy, symmetrized neighbor KL surprise, Bhattacharyya mutual-info proxy.
    - **Chemistry (`op_chemistry_step`):** Reversible Arrhenius crystallization `A + B <-> C` (`Ea_crystal = 0.28 < Ea_melt = 1.15` so Hot melts and Cold crystallizes; exact stoichiometry `max(|A+C-1|, |B+C-1|) <= 6.66e-16`).
    - **Cognition (`op_cognition_step`):** Upstream predictive coding, habituation, divisive neighborhood salience, global 169-site Boltzmann attention simplex (`|sum att - 1| < 1e-15`).
    - **Rule 5 Dual Chaos (`op_chaos_step`):** Logistic map ($r = 3.92$) + Chirikov standard map ($K = 0.70$) at `Early | Mid | Late`.
  - `crates/model-thermostate-engine` (`#![no_std]`, `#![forbid(unsafe_code)]`, depends ONLY on `model-thermostate-principles`): Fixed observation-only orchestrator running `24` Hot→Cold cooling epochs (`bath_target = 0.12 + 1.43 * exp(-3.1 * progress)`) across `CompositionOrder::{OrderA, OrderB, OrderC}`, `QuantumBaseMode`, `ChaosMode`, `ChaosPosition`, and `DomainMask`.
  - Outer Conventional Crate `src/thermostate_quant.rs`:
    - Exact lower-Cholesky Schur factorization $H_p = L L^T$: sweeps contiguous 64-weight blocks $b = B-1 \dots 0$, solves $L_{bb}^T \delta_b = u_b$, anneals discrete spins $q \in \{0..2^{\text{bits}}-1\}^{64}$ via canonical Gibbs sampling at $T(\tau) = T_0 \rho^\tau \bar{e}$ with incremental `Sq = S_b q` vector updates and exact $2\times 2$ $S_b$-weighted saddle-point re-equilibration of `(scale_f16, zero_f16)`, finishes with 2 cold ($T=0$) sweeps retaining the strict minimum-energy crystal, and propagates `u[0..p_col] += L[p_col..p_col+64, 0..p_col]^T * e_b`.
    - Exact `.atq7` binary format (`ATQ7MODL`, per-group `f16` `(scale, zero)` + bit-packed `2`-bit (`4/byte`) or `4`-bit (`2/byte`) codes + per-tensor IEEE CRC32 + archive SHA-256).

---

## 6. FULL FROM-SCRATCH RECREATION INSTRUCTIONS

1. **Workspace & Crates:**
   - Root `Cargo.toml` lists workspace members `.`, `crates/model-thermostate-principles`, and `crates/model-thermostate-engine` (plus existing `atom-quantizer` crates). Zero external dependencies in `crates/model-thermostate-*/Cargo.toml`.
   - Implement `crates/model-thermostate-principles/src/{math.rs,lib.rs}` (`#![no_std]`, `#![forbid(unsafe_code)]`), `crates/model-thermostate-engine/src/lib.rs`, and `src/thermostate_quant.rs` wired to CLI subcommand `quantize-thermostate` in `src/main.rs`.
2. **Download Target Model & Disjoint Dataset (Disk 1):**
   - Download `Qwen/Qwen2.5-0.5B-Instruct` to `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct/`.
   - Download `wikitext-2-raw-v1.zip` (`ggml-org/ci`) and unzip to `/media/jesse/Disk1/Datasets/wikitext-2-raw/`.
3. **Build, Verify Purity & Run Unit Tests (`101/101` PASS):**
   ```bash
   cd /media/jesse/Disk1/Projects/atom-quantizer
   RUSTFLAGS="-D warnings" cargo test --workspace --offline
   RUSTFLAGS="-D warnings" cargo build --release --offline
   ldd target/release/atom-quantizer | grep -i cuda || echo "ZERO_CUDA_LDD=0"
   grep -inE 'quantiz|gguf|safetensor|perplex|qwen|llm|transformer|mlp|weight|bpw|mse' \
     crates/model-thermostate-principles/src/*.rs crates/model-thermostate-engine/src/*.rs || echo "DOMAIN_LEAK=0"
   ```
4. **Extract Disjoint WikiText-2 `train` Calibration Flux (`~22s`, `1.19 GiB`):**
   ```bash
   CUDA_VISIBLE_DEVICES=0 /media/jesse/Disk1/ComfyUI/.venv/bin/python scripts/atq07_extract_calib_flux.py
   ```
5. **Run Single Arm or Full `29`-Model Precommitted Matrix (`~11.4 min`):**
   ```bash
   # Example single 2-bit thermostate run (~18s on CPU)
   ./target/release/atom-quantizer quantize-thermostate \
     --model /media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct/model.safetensors \
     --flux artifacts/atq07-thermostate-2026-12-19/calib_flux.bin \
     --arm ablate-no-gauge --bits 2 \
     --out-atq7 artifacts/atq07-thermostate-2026-12-19/best_2bit.atq7 \
     --out-safetensors /tmp/best_2bit.safetensors

   # Full 29-model evaluation (held-out WikiText-2 test 298,424 tokens + exact KL + Top-1 + generations)
   CUDA_VISIBLE_DEVICES=0 /media/jesse/Disk1/ComfyUI/.venv/bin/python scripts/atq07_run_benchmark.py
   ```
   Expected headline reproduction: `Original_BF16 = 18.67`, `RTN_2bit = 496,017`, `Calib_GPTQ_Classic_2bit = 418.42`, `FullThermo_OrderA_2bit = 116.78`, `Ablate_NoGaugeCoupling_2bit = 74.76`, `Calib_GPTQ_Classic_4bit = 20.35`, `FullThermo_OrderA_4bit = 19.91` (`86.59%` Top-1, `KL = 0.0700`).
