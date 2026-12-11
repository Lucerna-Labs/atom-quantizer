# ATQ-02 Precommitted Discovery Protocol — Cross-Domain Atom Cosmological Field & String-Theory `E_8` Streaming Codec

**Date:** `2026-12-11`  
**Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, kept local)  
**Hardware Constraint:** `100%` CPU (`0` GPU, `ZERO_CUDA_LDD=0`, zero new external `crates.io` crates, offline build)  
**Model Input (Read-Only):** `/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8/` (`306 GiB`, `62` shards)

---

## 1. Discovery Question (Non-Traditional Atom Framing)

Traditional neural weight quantizers treat weight matrices as independent scalar grids (`RTN`, `Q2`, `PQ2`, `Ternary`) or blind uniform Gaussian smears (`FWHT + scalar rounding`), locking themselves onto the `1D` hypercube distortion ceiling (`cos <= 0.9019` at `1.585 bpw` ternary, `cos <= 0.9394` at `2.00 bpw` scalar 2-bit; `SwiGLU cos ≈ 0.737–0.835`) while collapsing on heavy-tailed (`25x` outlier) and spectrally structured (`97.6%` top-10% SVD) tensors.

`ATQ-02` investigates whether a **genuine, policy-free, persistent cross-domain Atom substrate** — owning its own two `#![no_std]` zero-dependency crates (`crates/cosmos-field-principles`, `crates/cosmos-field-engine`) with **zero quantization rules, zero target outputs, and zero domain-leak vocabulary** — interacting with **String-Theory `E_8` 8D lattice geometry**, **exact unitary multi-scale Space Folding (`Holographic MERA`, `1D–8D` Spacetime Exchange, `SL(2,Z)` Symplectic Torus Fold, `Yang-Baxter` Ising-Anyon Braiding)**, **RF Airy-Fresnel Dispersion & Phase-Conjugate Healing**, **QIT Sandwich (`QIT_1` unitary couple + `GADxPD` CPTP bath + pure-clone Immune Petz Recovery `QIT_2`)**, **7-Axiom Biological Immune System + Physarum Slime Veins**, **O10 Conserved Cognition + Dual-View Perception + Explaining-Away (`FOLD-8`)**, **Chemistry (`A+B<->C`, Arrhenius, Michaelis-Menten, Gray-Scott Turing)**, **Astrophysics Virial Self-Cooling + Symplectic Mechanics with unitary back-action**, **Hot & Cold Thermostate**, and **Rule 5 Dual Chaos (`Logistic` + `Chirikov`)** can:

1. **Outperform every traditional quantizer (`RTN_Ternary`, `FWHT_Ternary`, `FWHT_T1R2`, `PQ2_S4`, `FWHT_PQ2_S4`, `Legacy_v024_Q2`) by a decisive margin at equal or smaller TRUE serialized wire `bpw`** (charging every lattice, shell, scale, curvature, header, and CRC-64 byte on disk);
2. **Demonstrate strict causal participation across every required domain** (zero dead stages: every individual domain ablation changes the measured output `|delta| > 0`);
3. **Outperform even the bare flat `E_8` (`NoAtom_Flat_E8`) control** through real multi-domain emergence (conformal curvature warping, unitary disentangling/folding, persistent immune/cognitive memory, wave interference, and `QIT_2` wavefield healing);
4. **Stream a full `5.36 GB` `GLM-5.3-Flash` shard off `Disk3` at constant OS RSS (`<= 64 MiB` `VmHWM`)** and pass blind CRC-64 + exact bit-for-bit decode verification.

---

## 2. Two-Crate Atom Architecture & Rule 1/4/6/7 Invariants

- **First-principles crate:** `crates/cosmos-field-principles` (`#![no_std]`, zero external crates, zero words referencing quantizers, weights, tensors, models, losses, or targets).
- **Orchestrator/engine crate:** `crates/cosmos-field-engine` (`#![no_std]`, zero external crates, observation-only execution of declared schedules, ablation masks, thermal regimes, and chaos regimes; persistent living organism state carried across sequential frames).
- **Outer conventional codec & observer:** `src/cosmos_codec.rs` and `src/cosmos_bench.rs` in root `atom-quantizer` (exact `E_8` combinatorial ranking/unranking + zero-dep `rANS` entropy stream + `ATQ2` CRC-64 container + Disk3 streaming I/O + matched baseline evaluators).
- **Rule 4 Claim Boundary:** Classical CPU `f64`/`f32` software executing quantum-derived `4x4` bipartite density-operator, Petz transpose, unitary braid, and complex phase equations -> **quantum-influenced classical emergent behavior only** (zero physical qubit or QPU claims).

### Hard Mathematical Invariants (`G1`)
- Density matrix $\rho_{AB}$: `max_trace_err <= 1e-11`, `max_herm_err <= 1e-11`, `min_eig_seen >= -1e-9`.
- CPTP Kraus & Petz recovery sets: `max_kraus_err <= 1e-11`.
- Unitary Space-Folding / MERA / Braid / RF transforms: `max_unitary_err <= 1e-6` (`f32` roundtrip) / `<= 1e-12` (`f64`).
- Chemistry stoichiometry (`A + C == 1.0`): `max_chem_err <= 1e-12`.
- 7-Axiom Immune metabolic pool (`pool + sum(clones) + sum(memory) == 16.0`): `max_metab_err <= 1e-12`.
- Simplex & Conformal Metric conservation (`sum(metric) == 16.0`, `sum(budget) == 16.0`, `sum(vein) == 16.0`, `sum(attn) == 1.0`): `max_simplex_err <= 1e-11`.
- Zero NaN / Inf values across every run.

---

## 3. Precommitted Candidate Orders (Rule 2), Controls (Rule 4), and 4-Arm Thermal/Chaos Matrix (Rule 5)

### Three Mechanically Justified Orders
1. **`OrderA` (`Perceive-QIT1-Core-QIT2`):** Dual-View Perception -> QIT1 Unitary Couple -> InfoTheory -> 7-Axiom Immune -> O10 Cognition -> Physarum/GrayScott/Chemistry -> Symplectic Mechanics + Astro Virial -> Hot/Cold Thermo -> Chaos -> QIT2 Pure-Clone Petz Recovery.
2. **`OrderB` (`Thermo-Chem-Mech-Perceive-QIT`):** Hot/Cold Thermo -> Chemistry/GrayScott -> Symplectic Mechanics + Astro Virial -> Dual-View Perception -> QIT1 -> Immune -> InfoTheory -> O10 Cognition -> Physarum -> Chaos -> QIT2 Petz.
3. **`OrderC` (`QIT1-Immune-Bio-Perceive-Mech-Cog-QIT2`):** QIT1 -> Immune -> Physarum -> Dual-View Perception -> Symplectic Mechanics -> Hot/Cold Thermo -> Chemistry/GrayScott -> InfoTheory -> Astro Virial -> O10 Cognition -> Chaos -> QIT2 Petz.

### Mandatory Controls & Ablations (Executed Every Discovery Cycle)
- **Traditional Quantizer Baselines (Exact Serialized Wire `bpw`):**
  1. `Trad_RTN_Ternary` (`~1.73 bpw`)
  2. `Trad_FWHT_Ternary` (`~1.73 bpw`)
  3. `Trad_FWHT_T1R2` (`~2.11 bpw`)
  4. `Trad_PQ2_S4` (`~2.25 bpw`, 4-level Lloyd-Max `QK=64`)
  5. `Trad_FWHT_PQ2_S4` (`~2.13 bpw`, Hadamard + 4-level Lloyd-Max `G=128`)
  6. `Trad_Legacy_v024_Q2` (`~3.01 bpw`)
  7. `Trad_FWHT_T2` (`~3.48 bpw`, 2-plane ternary reference)
- **Bare Lattice Control:**
  8. `NoAtom_Flat_E8` (flat `E_8` + exact `rANS`, zero space folding, zero multi-domain organism, zero wavefield healing)
- **Principal Candidates (Matched Rate Points: `~1.75 bpw` Compact & `~2.00 bpw` High-Fidelity):**
  9. `Cosmos_OrderA`, `Cosmos_OrderB`, `Cosmos_OrderC`
- **Rule 4 Base Controls:**
  10. `Rule4_ClassicalReplace` (dephased diagonal / real SO(2) replacement)
  11. `Rule4_NoBase` (QIT bread bypassed)
  12. `Rule4_BaseOnly` (QIT bread only, classical core domains disabled)
- **Complete Individual Domain Ablations (Every Single One Must Be Strictly Causal, `delta != 0`):**
  13. `Ablate_NoSpaceFold` (MERA + 1D-8D Exchange + SL(2,Z) Torus + Braid off)
  14. `Ablate_NoRFDispersion` (Airy-Fresnel + Phase-Conjugate + Residual Wave off)
  15. `Ablate_NoPetzHeal` (QIT2 Petz recovery & wavefield healing off)
  16. `Ablate_NoImmune` (7-Axiom Biological Immune off)
  17. `Ablate_NoBioVein` (Physarum + Gray-Scott off)
  18. `Ablate_NoCognition` (O10 Cognitive Measure Transport + Explain-Away off)
  19. `Ablate_NoPerception` (Dual-View View B blinded)
  20. `Ablate_NoChemistry` (Mass-Action A+B<->C off)
  21. `Ablate_NoMechanics` (Symplectic (q,p) + unitary back-action off)
  22. `Ablate_NoAstroVirial` (Virial Self-Cooling + Orbital Resonance off)
  23. `Ablate_NoThermo` (Hot/Cold bath off)
  24. `Ablate_NoInfo` (Shannon/KL/Von Neumann off)
- **Mandatory 4-Arm Hot & Cold vs Rule 5 Dual Chaos Matrix:**
  25. `Arm_Plain` (Ambient thermo, Chaos Off)
  26. `Arm_HotColdOnly` (`HotColdCycle`, Chaos Off)
  27. `Arm_ChaosLow015` (Ambient, Dual Logistic+Chirikov `0.15`, plus `SingleLogistic015`, `SingleChirikov015`)
  28. `Arm_ChaosEdge070` (Ambient, Dual `0.70` diagnostic probe — any degradation triggers diagnosis and remediation in the next cycle!)
  29. `Arm_CombinedHotColdChaos` (`HotColdCycle` + Dual Chaos)

---

## 4. Real `GLM-5.3-Flash` Evaluation Suites (Read-Only from `Disk3`)

- **Suite 1 — Real Routed MoE Experts (`4` experts, `100,663,296` params):** Layer 10 experts `0..3` (`gate_proj`, `up_proj`, `down_proj`). Metrics: exact serialized `bpw`, `Mat Cos`, `Mat NMSE`, `Bidir KL`, full coupled `SwiGLU Cos`, `SwiGLU NMSE`, CPU throughput (`MiB/s`).
- **Suite 2 — Real Heavy-Tailed Shared Expert (`25,165,824` params, `max/std = 25.05x`, `kurt = 3.86`):** Layer 10 `shared_experts.{gate,up,down}`. Metrics: exact serialized `bpw`, `Mat Cos`, `SwiGLU Cos`, `SwiGLU NMSE`.
- **Suite 3 — Real Structured Attention Tensors (`SVD top10% = 97.6%`, `kurt = 5.17`):** Layer 10 `self_attn.{b_proj, f_a_proj}`. Metrics: exact serialized `bpw`, `Mat Cos`, `Mat NMSE`, `Output Cos` on unseen activation probes.
- **Suite 4 — Full `5.36 GB` Out-of-Core Shard Streaming & Blind Verification:** Stream `model-00031-of-00062.safetensors` (`631` tensors, `5.223B` params) straight from `Disk3` into `.atq2` using a single open shard handle, verify OS peak RSS (`VmHWM <= 64 MiB`), and blindly verify all chunks + CRC-64 in a fresh child process.

---

## 5. Frozen Acceptance Gates for Goal Completion

1. **`G1_INVARIANTS`:** All conservation, Hermiticity, PSD, Kraus, unitary, chemistry, metabolic, and simplex bounds hold cleanly across `100%` of runs (`0` NaN/Inf).
2. **`G2_ZERO_DEAD_DOMAINS`:** Every single declared domain ablation produces a strictly non-zero causal delta (`|delta| > 0` on measured metric or serialized output).
3. **`G3_JAW_DROPPING_VS_TRADITIONAL`:** Principal Atom candidate at `<= 2.05` TRUE serialized `bpw` achieves:
   - **Routed Experts `SwiGLU Cos >= 0.890`** (beating `Trad_FWHT_Ternary 1.73 bpw ~0.737`, `Trad_Legacy_v024 3.01 bpw ~0.749`, `Trad_FWHT_T1R2 2.11 bpw ~0.784`, AND `Trad_FWHT_PQ2_S4 2.13 bpw ~0.835` by `>= +0.055` full cosine points / `>= 35%` lower SwiGLU NMSE at smaller wire bytes!), AND
   - **Heavy-Tailed Shared Expert `SwiGLU Cos >= 0.900`** (beating `Trad_FWHT_PQ2_S4` by `>= +0.06` cosine points at equal/smaller `bpw`!), AND
   - **Structured Attention `Output Cos >= 0.970`** (crushing all traditional 2-bit & ternary baselines!).
4. **`G4_BEATS_FLAT_E8_CONTROL`:** Full multi-domain Atom substrate beats `NoAtom_Flat_E8` at equal or smaller `bpw` across the composite real-model suite, proving multi-domain Atom synergy beyond bare lattice geometry.
5. **`G5_CHAOS_AND_THERMO_DIAGNOSTIC`:** Full 4-arm Hot & Cold vs Chaos matrix executed; any `Edge 0.70` regression diagnosed cleanly; Chaos promoted ONLY if strictly improving frozen metrics over `Off` and single-chaos controls.
6. **`G6_STREAMING_ROUNDTRIP_AND_PURITY`:** Full `5.36 GB` shard streams at `<= 64 MiB` peak RSS (`0` GPU), blind CRC-64 verification passes, `RUSTFLAGS="-D warnings" cargo test --workspace --offline` passes `100%`, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, `CLEAN_WORDS=0`.

All neutral, negative, and intermediate discovery cycles are preserved honestly without retuning frozen gates.
