# ATQ-06 Outcome: Honest Falsification & Clean Removal of Eigen-Sheet Tensor Folding (`ATQ-06A`) and Gravity/Pauli/Antimatter (`ATQ-06B`)

- **Date:** 2026-12-11
- **Project:** `/media/jesse/Disk1/Projects/atom-quantizer` (branch `v0.3-atq-qit-ternary`, local only)
- **Precommitted Protocol:** [PROTOCOL.md](./PROTOCOL.md) (`0b8f0ca`)
- **Decision:** **BOTH `ATQ-06A` AND `ATQ-06B` REMOVED CLEANLY.** Committed `ATQ-05` (`c16faeef`, `6/6` gates PASS) remains the unchallenged canonical winner.

---

## 1. Head-to-Head Results (Real `GLM-5.3-Flash` Layer-10 Expert 0, `24` CPU Threads, `0` GPU)

Source receipts: [atq06_comparison.csv](./atq06_comparison.csv), [summary.json](./summary.json).

| Suite | Arm | Raw `bpw` | Basis `bpw` | **Total `bpw`** | `LinOutCos` | `LinOutNMSE` | `SwiGLUCos` | `SwiGLUNMSE` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| S1A | **`Atq5_Baseline_200`** | `2.0438` | `0.0000` | **`2.0438`** | **`0.98666`** | **`0.02651`** | **`0.93890`** | **`0.11864`** | **WINNER** |
| S1A | `Atq6A_EigenSheet_200` | `1.9702` | `0.0370` | `2.0072` | `0.98497` | `0.02986` | `0.93454` | `0.12685` | REJECTED |
| S1A | `Atq6B1_MatterAntimatter` | `1.9697` | `0.0370` | `2.0068` | `0.98490` | `0.02999` | `0.93417` | `0.12752` | REJECTED (`-0.00037`) |
| S1A | `Atq6B2_GravityPauli` | `1.8703` | `0.0370` | `1.9073` | `0.98193` | `0.03584` | `0.92588` | `0.14297` | REJECTED |
| S1A | `Atq6B12_Combined` | `1.8697` | `0.0370` | `1.9067` | `0.98186` | `0.03596` | `0.92620` | `0.14236` | REJECTED |
| S1B | **`Atq5_DataFree_200`** | `2.0327` | `0.0000` | **`2.0327`** | **`0.96978`** | **`0.05960`** | **`0.90809`** | **`0.17568`** | **WINNER** |
| S1B | `Atq6A_DataFree_EigenSheet` | `2.0205` | `0.0370` | `2.0576` | `0.96619` | `0.06653` | `0.90032` | `0.18974` | REJECTED (`-0.00777`) |
| S1B | `Atq6B1_DataFree_MA` | `2.0199` | `0.0370` | `2.0569` | `0.96633` | `0.06625` | `0.90012` | `0.19005` | REJECTED |
| S1B | `Atq6B2_DataFree_GravPauli` | `1.9627` | `0.0370` | `1.9997` | `0.96072` | `0.07702` | `0.88817` | `0.21129` | REJECTED |
| S1C | `Atq6A_Isotropic_SelfGate` | `2.0467` | `0.0000` | `2.0467` | `0.96575` | `0.06735` | `0.90080` | `0.18894` | Identical to `ATQ-05` |
| S2 | `Atq6A_EigenSheet_250` | `2.4538` | `0.0370` | `2.4909` | `0.99062` | `0.01868` | `0.96496` | `0.06898` | Below `ATQ-05` (`0.96843`) |

---

## 2. Why `ATQ-05` Already Defeated Both `ATQ-06A` and `ATQ-06B` (Exact Scientific Lessons)

1. **Determinant Conservation Explains Why `ATQ-05` Beats `ATQ-06A` (Eigen-Sheet Tensor Folding):**
   - By exact matrix determinant conservation, $\prod_{j=1}^d U_{H,jj}^2 = \det(H) = \prod_{j=1}^d \lambda_j$.
   - `ATQ-05`'s Reverse-Cholesky Oblique Nullspace Projection (`K_b = U_{H,bb} U_{b,>b}`) already captures the full spectral determinant $\det(H)^{1/d}$ **without** paying `+0.03704 bpw` to serialize a `4096 x 4096` FP16 eigen-sheet $V_H$, without FP16 basis rounding loss, and without `39s` eigendecomposition.
   - Worse, on 100% Data-Free held-out real `embed_tokens` (`S1B`), starving the empirical tail eigenvectors of tokens `0..15872` overfit held-out tokens `15872..16384` (`0.9003` vs `ATQ-05`'s `0.9081`, `-0.0078` SwiGLU Cos!).
   - Cross-expert empirical measurements across `16` real `GLM-5.3-Flash` Layer-10 experts (`402.7M` params) also established that routed experts are mutually orthogonal (`mean_expert_energy_frac = 0.0625 = 1/16`, `pairwise_cos <= 0.001`), and a weight-only shared column basis gave only `0.015 dB` on held-out Expert 8 (`0.0556 bpw` cost > gain).
2. **Why `ATQ-06B` (Matter/Antimatter + Gravity/Pauli) Was Removed:**
   - Coupled `(gate_k, up_k)` Lorentz Matter/Antimatter pair annihilation (`B1`) measured `mean |cos(g_k, u_k)| = 0.0907` (`0.026 dB` theoretical max) and regressed live SwiGLU Cos by `-0.00037` on S1A and `-0.00020` on S1B.
   - Gravitational Jeans-Collapse + Pauli pressure (`B2`) collapsed too aggressively into `m = 0` vacuum shells (`-0.012` SwiGLU Cos on S1B).

---

## 3. Clean Removal Verification

- All `ATQ-06` code removed via `git checkout` and deletion of `src/cosmos_atq6_eigensheet.rs`; codebase restored to exact `ATQ-05` (`6/6` gates PASS).
- Research receipts preserved in `research/atq06-eigensheet-folding-gravity-2026-12-11/`.
- `RUSTFLAGS="-D warnings" cargo test --workspace --offline`: **`98 / 98` PASS**.
