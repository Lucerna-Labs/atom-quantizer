# ATQ-07 Precommitted Protocol: Full-Model Coupled 169-Site Thermodynamic State Quantization (`Qwen2.5-0.5B-Instruct`)

- **Date:** `2026-12-19`
- **Repository:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only — never pushed to public remote)
- **Target Model (Read-Only):** `/media/jesse/Disk1/Models/Qwen2.5-0.5B-Instruct` (`494,032,768` total params, `24` layers, `hidden_size = 896`, `intermediate_size = 4864`, `168` transformer 2D linear matrices = `357,826,560` weights + `1` tied `embed_tokens` `[151936, 896]` = `136,134,656` weights + `71,552` 1D layernorm/bias scalars; original untouched BF16 WikiText-2 full test PPL = `18.6683` over `584` chunks / `298,424` tokens).
- **Datasets (Strict Disjoint Split):**
  - Calibration energy flux (only for flux-coupled arms & classical calibrated controls): `/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.train.raw` (`64` chunks × `512` tokens = `32,768` tokens).
  - Held-out evaluation (NEVER seen during quantization): **ENTIRE** `/media/jesse/Disk1/Datasets/wikitext-2-raw/wiki.test.raw` (`584` non-overlapping `512`-token chunks = `298,424` tokens), plus `6` fixed deterministic greedy generation prompts.

---

## 1. Scientific Question & Claim Boundary (Atom Rule 4)

**Question:** If we place an entire tiny LLM (`Qwen2.5-0.5B-Instruct`, all `24` layers × `7` linear projections + `embed_tokens` = `169` coupled sites) **fully inside a real coupled thermodynamic state** — where cross-layer gauge equilibration and Hot → Cold Potts spin-glass crystallization are governed by an emergent, policy-free 169-site 6-domain Atom Thermostate — and then freeze/export standard packed 2-bit and 4-bit weights, **does it measurably change real end-to-end model quality** compared to matched classical quantizers at the **exact same bit budget**?

**Rule 4 Classical PC Claim Boundary:** All code executes on classical x86-64 CPU (`atom-quantizer`, `ZERO_CUDA_LDD = 0`) with classical GPU evaluation (`RTX 5070 Ti`, PyTorch BF16 forward pass on decoded quantized weights). The quantum-derived `SU(2)` unitary walk, Kraus CPTP bath, and Petz-like recovery at the base of the 169-site Atom component are **quantum-influenced classical simulation mechanics** — NEVER physical qubits, QPU execution, quantum randomness, or quantum advantage.

---

## 2. Two-Crate `#![no_std]` Atom Component Architecture (Rules 1, 3, 6, 7)

New owning Atom component (strictly two `#![no_std]`, `#![forbid(unsafe_code)]`, zero-external-dep crates, `DOMAIN_LEAK = 0` — zero quantization vocabulary, zero error/MSE/PPL targets, zero task rules or policies):
1. `crates/model-thermostate-principles` — intrinsic first-principle mechanisms and exact conservation invariants on a `169`-site coupled graph (`1` boundary reservoir site `0` + `24` shells × `7` local nodes per shell, wired with residual-chain and intra-shell edges).
2. `crates/model-thermostate-engine` — observation-only fixed-order orchestrator executing declared Rule 2 orders, Rule 4 base controls, Rule 5 dual-chaos positions, and Rule 6 domain ablations.

### All 6 Required Domains (Rule 6 — Documented Mechanics, Invariants, Interactions, Falsifiers)

1. **Quantum Base (`SU(2)` Unitary Graph Walk + Kraus CPTP Bath + Petz Recovery):**
   - *State:* Per-site `2×2` Hermitian density operator $\rho_i$ (`Tr=1`, PSD) + unitary graph phase $\phi_i$.
   - *Mechanics:* Exact Pauli-generated `SU(2)` coherent rotation along coupled graph edges, followed by Generalized Amplitude + Phase Damping Kraus channel (`sum K_k† K_k = I`) driven by local bath openness, plus regularized Petz-like coherence recovery.
   - *Invariant:* `max_trace_err < 1e-13`, `max_herm_err == 0.0`, `min_eig >= 0.0`, `max_kraus_err < 1e-13`.
   - *Interaction:* Supplies coherent interference susceptibility & coherence purity to Mechanics, Information Theory, and Thermodynamics; damped by Thermal temperature.
   - *Falsifier:* `Rule4_ClassicalReplace`, `Rule4_NoBase`, `Rule4_BaseOnly`.
2. **Mechanics & Theory (Symplectic Velocity-Verlet Graph Oscillators + Discrete Gauge Current):**
   - *State:* Conjugate pair `(q_i, p_i)` per site + edge gauge tension `A_e`.
   - *Mechanics:* Symplectic leapfrog/Velocity-Verlet integration on the 169-site graph Laplacian $L_{ij}$ with exact skew-symmetric edge momentum transfer (`sum_e J_e == 0`).
   - *Invariant:* Zero net internal force drift (`|sum dp_i| < 1e-13`) and finite bounded Hamiltonian energy.
   - *Interaction:* Driven by Quantum phase gradient and Thermal pressure; emits gauge potential and mechanical kinetic energy to Thermodynamics and outer gauge observer.
   - *Falsifier:* `Ablate_NoMechanics_2bit`.
3. **Physics / Real Thermodynamics (Conservative Fourier Heat Diffusion + Landauer Entropy + Helmholtz Free Energy):**
   - *State:* Site internal energy $U_i > 0$, temperature $T_i > 0$, heat capacity $C_{v,i}$, entropy $S_i$, Helmholtz free energy $F_i = U_i - T_i S_i$, thermal conductivity $\kappa_i$, and global bath reservoir $Q_{\text{bath}}$.
   - *Mechanics:* Exact pairwise conservative Fourier heat exchange `dQ_{ij} = \kappa_{ij} (T_i - T_j) dt` across every graph edge (exact antisymmetry `dQ_{ij} = -dQ_{ji}`), reversible reservoir coupling, and Landauer entropy production.
   - *Invariant:* Exact First-Law energy conservation `|sum_i U_i + Q_bath - E_total| < 1e-12`.
   - *Interaction:* Supplies local temperature $T_i$ to Quantum bath openness and Chemistry Arrhenius rates; receives mechanical work & informational dissipation.
   - *Falsifier:* `Ablate_NoThermo_2bit`.
4. **Information Theory (4-Band Site Spectrum Entropy, Inter-Edge KL Surprise, Bipartite Mutual Info):**
   - *State:* Normalized 4-band site energy/coherence probability simplex $p_i$ per site.
   - *Mechanics:* Exact Shannon entropy $H(p_i)$, symmetrized KL divergence $D_{\text{KL}}(p_i \| p_j)$ across graph edges, and cross-shell mutual information proxy.
   - *Invariant:* Per-site probability simplex `|sum_b p_{i,b} - 1.0| < 1e-13` and `H >= 0`, `KL >= 0`.
   - *Interaction:* Surprise modulates local permeability, cognitive prediction error, and Helmholtz entropy term.
   - *Falsifier:* `Ablate_NoInfo_2bit`.
5. **Chemistry (Stoichiometric Reversible Crystallization `A + B <-> C` with Arrhenius Thermal Kinetics):**
   - *State:* Molten reactant $A_i$, catalyst $B_i$, bound crystal product $C_i$ per site (`A_i + C_i = A_0`, `B_i + C_i = B_0`).
   - *Mechanics:* Temperature-dependent Arrhenius forward/reverse rate laws $k_f(T_i) = k_0 \exp(-E_a / T_i)$ with Michaelis-Menten saturation advancing reversible crystallization during cooling.
   - *Invariant:* Exact atomic mass conservation `max(|A_i + C_i - A0|, |B_i + C_i - B0|) < 1e-13`.
   - *Interaction:* Driven by Thermodynamic $T_i$ and Quantum coherence; crystal fraction $C_i$ feeds back into site heat capacity, permeability, and outer cooling rate.
   - *Falsifier:* `Ablate_NoChemistry_2bit`.
6. **Cognition / Cognitive Science (Predictive Coding + Divisive Normalization + Habituation + Global Attention Simplex):**
   - *State:* Upstream prediction $\hat{u}_i$, habituation trace $h_i$, divisive salience $s_i$, and conserved global 169-site attention simplex $a_i$ (`sum_i a_i = 1`).
   - *Mechanics:* Compares upstream-predicted site flux against actual stimulus, applies divisive neighborhood normalization and habituation, and updates the conserved Boltzmann-simplex attention distribution across all 169 sites.
   - *Invariant:* Global simplex conservation `|sum_i a_i - 1.0| < 1e-13`.
   - *Interaction:* Modulates coupling permeability and emits global site salience back to Mechanics/Thermodynamics and outer observer.
   - *Falsifier:* `Ablate_NoCognition_2bit`.

### Rule 5 Multi-Position Dual Chaos Mechanisms
1. **Logistic Nonlinear Recurrence:** $x_{t+1} = r x_t (1 - x_t)$ (`r = 3.92`, chaotic regime) modulating thermal susceptibility perturbation.
2. **Chirikov Symplectic Standard Map:** $(p', \theta') = (p + K \sin\theta, \theta + p')$ (`K = 0.70`, bounded KAM chaos) coupling mechanical/quantum phase twist.
Tested at 3 precommitted positions (`Early`, `Mid`, `Late`) with matched `NoChaos`, `SingleLogistic`, `SingleChirikov`, and `DualChaos_{Early,Mid,Late}` controls.

### Rule 2 Precommitted Logical Orders (3 Candidates)
- **`OrderA` (Coherence-First):** `Quantum -> Info & Cognition -> Mechanics/Gauge -> Thermodynamics -> Chemistry` (quantum walk establishes cross-shell coherence; surprise & salience weight edges; mechanical waves redistribute stress; Fourier heat conduction updates $T_i$; Arrhenius chemistry locks crystal state at updated $T_i$).
- **`OrderB` (Thermal-First):** `Quantum -> Thermodynamics -> Chemistry -> Mechanics/Gauge -> Info & Cognition` (heat diffuses and chemistry reacts immediately after the quantum step before mechanical oscillation and cognitive observation).
- **`OrderC` (Mechanics-First):** `Quantum -> Mechanics/Gauge -> Thermodynamics -> Info & Cognition -> Chemistry` (symplectic wave transport redistributes energy mechanically before thermal conduction, surprise sensing, and final chemical binding).

---

## 3. Outer Conventional Quantization Bridge (`src/thermostate_quant.rs`)

Outer conventional Rust (inside existing conventional root crate `.`) reads `model.safetensors`, ingests dimensionless per-tensor observables into all 169 sites simultaneously, runs `24` Hot → Cold epochs of `ModelThermostateEngine`, and executes:
1. **Function-Preserving Cross-Layer Gauge Equilibration:** Exact inverse scaling on `input_layernorm <-> {q,k,v}`, `post_attention_layernorm <-> {gate,up}`, and `up <-> down` governed by each site's emergent `gauge_alpha` (with exact covariant Hessian pullback $H' = \operatorname{diag}(s) H \operatorname{diag}(s)$).
2. **Full-Model Hot → Cold Potts Spin-Glass Crystallization (`g = 64`):** Every 64-weight block in all 168 matrices is annealed from Hot → Cold under the exact Potts Hamiltonian $E(q, \Delta, z) = \frac{1}{2} (q\Delta + z\mathbf{1} - w_b)^T H_{bb} (q\Delta + z\mathbf{1} - w_b)$ via canonical Gibbs heat-bath sampling at the site's emergent temperature trajectory $T_i(\tau)$, co-equilibrating exact closed-form $H_{bb}$-weighted $(\Delta, z)$ at each plateau and conducting frozen block residual heat to remaining blocks via exact damped Schur coupling modulated by the site's emergent `schur_conductance`.
3. **Exact Packed `.atq7` Archive & Blind Decode:** Bit-packs exact 2-bit (`4/byte`, `2.5000 bpw` incl. FP16 `(s, z)`) or 4-bit (`2/byte`, `4.5000 bpw` incl. FP16 `(s, z)`) streams with CRC32 + SHA-256, verifies blind decode round-trip, and exports standard BF16 `model.safetensors` for identical PyTorch GPU evaluation.

---

## 4. Exact Precommitted Arm Matrix (`29` Models Total)

- **Reference (1):** `Original_BF16`
- **2-Bit Matched Budget (`exact 2.5000 bpw`, `111,820,800` B for all 168 transformer matrices — 23 arms):**
  1. `RTN_2bit` (data-free min-max RTN)
  2. `L2Opt_2bit` (data-free MSE-optimal clipped rounding)
  3. `Calib_GPTQ_Classic_2bit` (calibrated `T=0` Schur/GPTQ quench, no gauge, no thermostate)
  4. `Calib_GPTQ_Smooth05_2bit` (calibrated `T=0` Schur/GPTQ quench + fixed classical $\gamma=0.5$ SmoothQuant gauge, no thermostate)
  5. `FullThermo_DataFree_2bit` (169-site Atom Thermostate + intrinsic weight-Gram Hot→Cold annealing, zero calibration text)
  6. `FullThermo_OrderA_2bit` (Principal — Order A, NoChaos)
  7. `FullThermo_OrderB_2bit` (Rule 2 — Order B, NoChaos)
  8. `FullThermo_OrderC_2bit` (Rule 2 — Order C, NoChaos)
  9. `Rule4_ClassicalReplace_2bit` (Rule 4 — `SO(2)` real rotor replacement base)
  10. `Rule4_NoBase_2bit` (Rule 4 — flat uniform base)
  11. `Rule4_BaseOnly_2bit` (Rule 4 — quantum base only)
  12. `Rule5_SingleLogistic_2bit` (Rule 5 — Logistic chaos only, Mid)
  13. `Rule5_SingleChirikov_2bit` (Rule 5 — Chirikov chaos only, Mid)
  14. `Rule5_DualChaos_Early_2bit` (Rule 5 — Dual chaos, Early)
  15. `Rule5_DualChaos_Mid_2bit` (Rule 5 — Dual chaos, Mid)
  16. `Rule5_DualChaos_Late_2bit` (Rule 5 — Dual chaos, Late)
  17. `Ablate_NoMechanics_2bit` (Rule 6 ablation)
  18. `Ablate_NoThermo_2bit` (Rule 6 ablation)
  19. `Ablate_NoInfo_2bit` (Rule 6 ablation)
  20. `Ablate_NoChemistry_2bit` (Rule 6 ablation)
  21. `Ablate_NoCognition_2bit` (Rule 6 ablation)
  22. `Ablate_NoAnneal_T0_2bit` (Physics ablation: 169-site gauge + Schur, `T=0` no Gibbs annealing)
  23. `Ablate_NoGaugeCoupling_2bit` (Physics ablation: 169-site Hot→Cold Gibbs annealing + Schur, no gauge coupling)
- **4-Bit Sanity Check (`exact 4.5000 bpw` — 5 arms):**
  24. `RTN_4bit`
  25. `L2Opt_4bit`
  26. `Calib_GPTQ_Classic_4bit`
  27. `FullThermo_OrderA_4bit`
  28. `FullThermo_OrderA_4bit_All169` (all 168 transformer matrices + tied `embed_tokens` quantized at 4-bit)

---

## 5. Frozen Evaluation Metrics & Pass/Fail Gates

- **Primary Metric:** Full held-out WikiText-2 `test` Perplexity (`584` chunks, `298,424` tokens, lower is better).
- **Secondary Metrics:** Held-out Logit KL Divergence vs `Original_BF16` (`32` test chunks, `16,384` tokens, lower is better), Top-1 Next-Token Agreement (%) vs `Original_BF16` (higher is better), and `6` fixed greedy generation prompts.
- **Gates:**
  - `G1_CONSERVATION_AND_PURITY`: All workspace tests PASS (`-D warnings`), `0` external crates added, `ZERO_CUDA_LDD=0`, `DOMAIN_LEAK=0`, all conservation invariants `< 1e-12`, `0` NaN/Inf.
  - `G2_EXACT_BIT_BUDGET_AND_ROUNDTRIP`: Identical packed byte counts across all matched 2-bit (`2.5000 bpw`) and 4-bit (`4.5000 bpw`) arms + 100% blind CRC32/SHA-256 decode pass.
  - `G3_ZERO_DEAD_DOMAINS`: Every one of the 6 Rule 6 domains yields nonzero measurable state and/or PPL delta when ablated.
  - `G4_2BIT_QUALITY_VS_BASELINES`: Best Rule 2 `FullThermo` 2-bit arm strictly improves held-out WikiText-2 test PPL over `RTN_2bit`, `L2Opt_2bit`, `Calib_GPTQ_Classic_2bit`, AND `Calib_GPTQ_Smooth05_2bit` at identical `2.5000 bpw` (reported honestly if any baseline ties or wins).
  - `G5_RULE4_AND_RULE5_DISCIPLINE`: All Rule 4 and Rule 5 controls executed; chaos promoted ONLY if strictly better than `NoChaos` and both single-chaos controls with zero invariant regression.
  - `G6_4BIT_NON_REGRESSION_AND_GENERATION`: `FullThermo_OrderA_4bit` strictly beats `RTN_4bit` and `L2Opt_4bit` on held-out PPL and maintains coherent greedy generations.
