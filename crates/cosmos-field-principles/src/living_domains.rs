//! Pure `#![no_std]` cross-domain persistent living field dynamics:
//! - Dual-View Perception & Compare (`parallax`, `consensus`, `fused`)
//! - Quantum Information Theory Sandwich (`QIT_1` unitary couple + `GADxPD` CPTP bath + `QIT_2` pure-clone Petz recovery)
//! - 7-Axiom Biological Immune Repertoire (`InnatePamp`, `CoStimulate`, `TRegBrake`, `ClonalSelect`, `MemoryDifferentiate`, `CytokineFever`, `TissueHomeostasis`) + `QIT-02` pure canonical Bell clones
//! - Biology & Morphogenesis (`PhysarumSlimeVein` + `GrayScottTuringWave`)
//! - Chemistry (`A + B <-> C` exact stoichiometry + `Arrhenius` + `Michaelis-Menten` catalysis)
//! - Astrophysics & Symplectic Mechanics (`Virial` self-cooling `ASTRO-2R` + Golden orbital resonance + Velocity-Verlet `(q, p)` with direct unitary back-action onto `rho_AB` and `last_kraus`)
//! - Neuroscience & Cognition (`O10` asymmetry `Predict -> Decay -> Revise -> Attend -> Gate -> Bind -> Reinforce -> Conserve` + `FOLD-8` Explaining-Away crosstalk cancellation)
//! - Information Theory (Von Neumann entropy, relative entropy of coherence, bipartite mutual info, Shannon & KL surprise)
//! - Real Hot & Cold Thermodynamics (`Nominal`, `Cold`, `Hot`, `HotColdCycle`, Planck openness, Helmholtz free energy, Landauer entropy production)
//! - Rule 5 Dual Chaos (`Logistic` + `Chirikov` with direct unitary twist & offset coupling)

#![allow(clippy::needless_range_loop)]

use crate::math::{
    bipartite_mutual_info, clamp, coherent_info_a_to_b, exp_f64, fabs, insertion_sort,
    jacobi_hermitian_4x4, kron2, ln_f64, log2_f64, mat_exp_neg_i_h, pow_f64,
    relative_entropy_of_coherence, sin_cos_f64, sqrt_f64, tanh_f64, uhlmann_fidelity_4,
    von_neumann_entropy_4, wrap_tau, C64, CMat2, CMat4, KrausSet4, TAU,
};
use crate::space_fold::{project_simplex_floored, SLOTS};

pub const CLONES: usize = 4;
pub const METAB_TOTAL: f64 = 16.0;
const CLONE_BASE: f64 = 0.02;
const CLONE_RANK_FLOOR: f64 = 0.04;
const TREG_MIN_W: f64 = 0.025;
const DELTA_E: f64 = 0.55;
const T_SCALE: f64 = 0.65;
const GOLDEN_PHI: f64 = 0.618_033_988_749_894_9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumBaseMode {
    QuantumDerived,
    ClassicalReplace,
    NoBase,
    BaseOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalRegime {
    Nominal,
    Cold,
    Hot,
    HotColdCycle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaosMode {
    Off,
    LogisticOnly,
    ChirikovOnly,
    DualLow015,
    DualEdge070,
}

#[inline]
fn pauli_i() -> CMat2 {
    CMat2 { m: [[C64::ONE, C64::ZERO], [C64::ZERO, C64::ONE]] }
}
#[inline]
fn pauli_x() -> CMat2 {
    CMat2 { m: [[C64::ZERO, C64::ONE], [C64::ONE, C64::ZERO]] }
}
#[inline]
fn pauli_y() -> CMat2 {
    CMat2 { m: [[C64::ZERO, C64::new(0.0, -1.0)], [C64::new(0.0, 1.0), C64::ZERO]] }
}
#[inline]
fn pauli_z() -> CMat2 {
    CMat2 { m: [[C64::ONE, C64::ZERO], [C64::ZERO, C64::new(-1.0, 0.0)]] }
}

#[inline]
fn normalize_simplex<const N: usize>(v: &mut [f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        v[i] = if v[i].is_finite() && v[i] > 0.0 { v[i] } else { 0.0 };
        s += v[i];
    }
    if s > 1.0e-18 {
        let inv = 1.0 / s;
        for i in 0..N {
            v[i] *= inv;
        }
    } else {
        let u = 1.0 / (N as f64);
        for i in 0..N {
            v[i] = u;
        }
    }
    let mut chk = 0.0;
    for i in 0..N {
        chk += v[i];
    }
    fabs(chk - 1.0)
}

#[inline]
fn trace_product_re(a: &CMat4, b: &CMat4) -> f64 {
    let mut acc = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            acc += a.m[i][j].re * b.m[j][i].re - a.m[i][j].im * b.m[j][i].im;
        }
    }
    acc.max(0.0)
}

#[inline]
fn compose_kraus_left_unitary(kraus: &mut KrausSet4, u: &CMat4) {
    for k in 0..kraus.len {
        kraus.ops[k] = u.mul(&kraus.ops[k]);
    }
}

/// Canonical orthonormal full-rank regularized Bell-basis code clones (`|Phi+>, |Phi->, |Psi+>, |Psi->`).
pub fn canonical_bell_clones() -> [CMat4; CLONES] {
    let mix = CMat4::maximally_mixed().scale(CLONE_RANK_FLOOR);
    let w = 1.0 - CLONE_RANK_FLOOR;
    let h = C64::new(0.5, 0.0);
    let nh = C64::new(-0.5, 0.0);

    let mut pp = CMat4::zero();
    pp.m[0][0] = h;
    pp.m[0][3] = h;
    pp.m[3][0] = h;
    pp.m[3][3] = h;

    let mut pm = CMat4::zero();
    pm.m[0][0] = h;
    pm.m[0][3] = nh;
    pm.m[3][0] = nh;
    pm.m[3][3] = h;

    let mut sp = CMat4::zero();
    sp.m[1][1] = h;
    sp.m[1][2] = h;
    sp.m[2][1] = h;
    sp.m[2][2] = h;

    let mut sm = CMat4::zero();
    sm.m[1][1] = h;
    sm.m[1][2] = nh;
    sm.m[2][1] = nh;
    sm.m[2][2] = h;

    [
        pp.scale(w).add(&mix).normalize_density(),
        pm.scale(w).add(&mix).normalize_density(),
        sp.scale(w).add(&mix).normalize_density(),
        sm.scale(w).add(&mix).normalize_density(),
    ]
}

#[inline]
fn lcg_next(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 16) & 0xffff_ffff) as f64 / 4294967296.0
}

#[derive(Clone, Debug)]
pub struct CosmosState {
    pub tick: u64,

    // Dual-view perception & compare
    pub view_a_norm: [f64; SLOTS],
    pub view_b_norm: [f64; SLOTS],
    pub parallax: [f64; SLOTS],
    pub consensus: [f64; SLOTS],
    pub fused: [f64; SLOTS],

    // Quantum Information Theory sandwich
    pub rho: CMat4,
    pub last_kraus: KrausSet4,
    pub fidelity: f64,
    pub mutual_info: f64,
    pub coherent_info: f64,
    pub c_rel: f64,
    pub s_vn: f64,

    // 7-Axiom Biological Immune System + Pure Bell Clones
    pub bell_clones: [CMat4; CLONES],
    pub bell_shares: [f64; CLONES],
    pub pamp: [f64; SLOTS],
    pub sig2: [f64; SLOTS],
    pub clone_mass: [f64; SLOTS],
    pub immune_mem: [f64; SLOTS],
    pub m2_heal: [f64; SLOTS],
    pub immune_budget: [f64; SLOTS],
    pub metabolic_pool: f64,
    pub t_reg: f64,
    pub fever: f64,
    pub loc_index: f64,
    pub immune_alarm: f64,

    // Biology Physarum slime veins & Gray-Scott Turing morphogenesis
    pub d_vein: [f64; SLOTS],
    pub gs_u: [f64; SLOTS],
    pub gs_v: [f64; SLOTS],

    // Chemistry (exact A + C == 1.0)
    pub chem_a: [f64; SLOTS],
    pub chem_c: [f64; SLOTS],

    // Information Theory
    pub info_prior: [f64; SLOTS],
    pub surprise: [f64; SLOTS],
    pub shannon_h: f64,
    pub info_conc: f64,
    pub kl_div: f64,

    // O10 Conserved Cognitive Field + Explaining-Away FOLD-8
    pub cog_pred: [f64; SLOTS],
    pub cog_support: [f64; SLOTS],
    pub cog_attn: [f64; SLOTS],
    pub cog_gate: [f64; SLOTS],
    pub cog_bond: [f64; SLOTS],
    pub cog_budget: [f64; SLOTS],
    pub explain_gain: [f64; SLOTS],
    pub total_revisions: u64,

    // Symplectic Mechanics & Astrophysics Virial / Orbital Resonance
    pub q_osc: [f64; SLOTS],
    pub p_osc: [f64; SLOTS],
    pub virial_t: [f64; SLOTS],
    pub virial_sharp: [f64; SLOTS],
    pub orbital_phase: f64,

    // Real Hot & Cold Thermodynamics
    pub bath_temp: f64,
    pub boltzmann: [f64; SLOTS],
    pub planck_open: f64,
    pub helmholtz_f: f64,
    pub landauer_s: f64,

    // Rule 5 Dual Chaos
    pub log_x: [f64; SLOTS],
    pub chir_th: [f64; SLOTS],
    pub chir_p: [f64; SLOTS],
    pub chaos_offset: [f64; SLOTS],

    // Emergent physical outputs consumed by outer observers
    pub conformal_metric: [f64; SLOTS],
    pub free_energy_temp: [f64; SLOTS],
    pub transport_angles: [f64; SLOTS],
    pub heal_gain: [f64; SLOTS],
    pub wave_coupling: f64,

    // Hard conservation & validity witnesses
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_metab_err: f64,
    pub max_simplex_err: f64,
    pub min_eig_seen: f64,
}

impl CosmosState {
    pub fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let uni = 1.0 / (SLOTS as f64);
        let mut log_x = [0.0; SLOTS];
        let mut chir_th = [0.0; SLOTS];
        let mut chir_p = [0.0; SLOTS];
        let mut gs_u = [0.86; SLOTS];
        let mut gs_v = [0.14; SLOTS];
        for i in 0..SLOTS {
            let u1 = lcg_next(&mut s);
            let u2 = lcg_next(&mut s);
            log_x[i] = clamp(0.17 + 0.66 * u1, 0.05, 0.95);
            chir_th[i] = wrap_tau(0.31 + 5.2 * u2);
            chir_p[i] = (u1 - 0.5) * 0.9;
            let pert = 0.04 * sin_cos_f64((i as f64) * TAU / 5.0).0;
            gs_u[i] -= pert;
            gs_v[i] += pert;
        }

        let mut rho0 = CMat4::zero();
        rho0.m[0][0] = C64::new(0.42, 0.0);
        rho0.m[0][3] = C64::new(0.28, 0.06);
        rho0.m[3][0] = C64::new(0.28, -0.06);
        rho0.m[3][3] = C64::new(0.42, 0.0);
        rho0.m[1][1] = C64::new(0.08, 0.0);
        rho0.m[2][2] = C64::new(0.08, 0.0);
        let rho0 = rho0.normalize_density();

        Self {
            tick: 0,
            view_a_norm: [uni; SLOTS],
            view_b_norm: [uni; SLOTS],
            parallax: [0.0; SLOTS],
            consensus: [1.0; SLOTS],
            fused: [uni; SLOTS],
            rho: rho0,
            last_kraus: KrausSet4::empty(),
            fidelity: 1.0,
            mutual_info: 0.0,
            coherent_info: 0.0,
            c_rel: 0.0,
            s_vn: 0.0,
            bell_clones: canonical_bell_clones(),
            bell_shares: [0.25; CLONES],
            pamp: [0.0; SLOTS],
            sig2: [0.0; SLOTS],
            clone_mass: [CLONE_BASE; SLOTS],
            immune_mem: [0.0; SLOTS],
            m2_heal: [1.0; SLOTS],
            immune_budget: [1.0; SLOTS],
            metabolic_pool: METAB_TOTAL - (SLOTS as f64) * CLONE_BASE,
            t_reg: 0.0,
            fever: 0.0,
            loc_index: 0.0,
            immune_alarm: 0.0,
            d_vein: [1.0; SLOTS],
            gs_u,
            gs_v,
            chem_a: [0.68; SLOTS],
            chem_c: [0.32; SLOTS],
            info_prior: [uni; SLOTS],
            surprise: [0.0; SLOTS],
            shannon_h: 0.0,
            info_conc: 0.0,
            kl_div: 0.0,
            cog_pred: [uni; SLOTS],
            cog_support: [1.0; SLOTS],
            cog_attn: [uni; SLOTS],
            cog_gate: [1.0; SLOTS],
            cog_bond: [0.5; SLOTS],
            cog_budget: [1.0; SLOTS],
            explain_gain: [1.0; SLOTS],
            total_revisions: 0,
            q_osc: [0.0; SLOTS],
            p_osc: [0.0; SLOTS],
            virial_t: [0.40; SLOTS],
            virial_sharp: [1.0; SLOTS],
            orbital_phase: 0.0,
            bath_temp: 0.45,
            boltzmann: [uni; SLOTS],
            planck_open: 0.50,
            helmholtz_f: 0.0,
            landauer_s: 0.0,
            log_x,
            chir_th,
            chir_p,
            chaos_offset: [0.0; SLOTS],
            conformal_metric: [1.0; SLOTS],
            free_energy_temp: [1.0; SLOTS],
            transport_angles: [0.0; SLOTS],
            heal_gain: [1.0; SLOTS],
            wave_coupling: 0.0,
            max_trace_err: 0.0,
            max_herm_err: 0.0,
            max_kraus_err: 0.0,
            max_chem_err: 0.0,
            max_metab_err: 0.0,
            max_simplex_err: 0.0,
            min_eig_seen: 1.0,
        }
    }

    pub fn record_rho_invariants(&mut self) {
        let tr_err = fabs(self.rho.trace().re - 1.0);
        let herm_err = self.rho.max_hermiticity_err();
        let (evals, _) = jacobi_hermitian_4x4(&self.rho);
        let min_ev = evals[0].min(evals[1]).min(evals[2]).min(evals[3]);
        self.max_trace_err = self.max_trace_err.max(tr_err);
        self.max_herm_err = self.max_herm_err.max(herm_err);
        if min_ev < self.min_eig_seen {
            self.min_eig_seen = min_ev;
        }
    }

    /// 1. Dual-View Perception & Compare across two finite positive manifolds.
    pub fn apply_perception(&mut self, view_a: &[f64; SLOTS], view_b: &[f64; SLOTS], blind_b: bool) {
        let mut a = *view_a;
        let mut b = if blind_b {
            [1.0 / (SLOTS as f64); SLOTS]
        } else {
            *view_b
        };
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut a));
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut b));
        self.view_a_norm = a;
        self.view_b_norm = b;

        for i in 0..SLOTS {
            let denom = a[i] + b[i] + 1.0e-12;
            let disp = fabs(a[i] - b[i]) / denom;
            let cons = (2.0 * sqrt_f64(a[i] * b[i])) / denom;
            self.parallax[i] = clamp(disp, 0.0, 1.0);
            self.consensus[i] = clamp(cons, 0.0, 1.0);
            // High disparity highlights cross-view structure while consensus confirms mutual energy.
            self.fused[i] = a[i] * (0.45 + 0.85 * disp) + b[i] * (0.55 + 0.75 * (1.0 - cons));
        }
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut self.fused));
    }

    /// 2. Top Bread (`QIT_1`): Bipartite density preparation & unitary entanglement coupling.
    pub fn apply_qit_top(&mut self, base_mode: QuantumBaseMode) {
        if base_mode == QuantumBaseMode::NoBase {
            self.rho = CMat4::maximally_mixed();
            self.record_rho_invariants();
            return;
        }

        let mut q_pop = [0.0; 4];
        let mut par_mean = 0.0;
        let mut c_mean = 0.0;
        for i in 0..SLOTS {
            q_pop[i >> 2] += self.fused[i];
            par_mean += self.parallax[i];
            c_mean += self.chem_c[i];
        }
        par_mean /= SLOTS as f64;
        c_mean /= SLOTS as f64;
        let _ = normalize_simplex(&mut q_pop);

        let mut env = CMat4::zero();
        for k in 0..4 {
            env.m[k][k] = C64::new(q_pop[k], 0.0);
        }
        if base_mode != QuantumBaseMode::ClassicalReplace {
            let coh03 = 0.48 * sqrt_f64(q_pop[0] * q_pop[3]) * (0.35 + 0.65 * par_mean);
            let coh12 = 0.36 * sqrt_f64(q_pop[1] * q_pop[2]) * (0.35 + 0.65 * par_mean);
            let (s0, c0) = sin_cos_f64(self.orbital_phase + 0.30 * self.q_osc[0]);
            env.m[0][3] = C64::new(coh03 * c0, coh03 * s0);
            env.m[3][0] = env.m[0][3].conj();
            env.m[1][2] = C64::new(coh12 * c0, -coh12 * s0);
            env.m[2][1] = env.m[1][2].conj();
        }
        let prep = env.normalize_density();
        let blended = self.rho.scale(0.40).add(&prep.scale(0.60)).normalize_density();

        if base_mode == QuantumBaseMode::ClassicalReplace {
            self.rho = blended.dephase_diagonal();
            self.record_rho_invariants();
            return;
        }

        let id = pauli_i();
        let x = pauli_x();
        let y = pauli_y();
        let z = pauli_z();

        let sum_a: f64 = self.view_a_norm[..8].iter().sum();
        let sum_b: f64 = self.view_b_norm[..8].iter().sum();
        let rot_a = 0.45 * (sum_a - 0.5) + 0.24 * self.q_osc[0];
        let rot_b = 0.45 * (sum_b - 0.5) + 0.24 * self.q_osc[1];
        let ent = 0.38 * (1.0 + par_mean + 0.40 * c_mean);

        let hy = kron2(&y, &id).scale(rot_a).add(&kron2(&id, &y).scale(rot_b));
        let hz = kron2(&z, &id)
            .scale(0.30 * self.orbital_phase)
            .add(&kron2(&id, &z).scale(-0.22 * self.orbital_phase));
        let he = kron2(&x, &x)
            .add(&kron2(&y, &y))
            .add(&kron2(&z, &z).scale(0.5))
            .scale(ent);

        let u_tot = mat_exp_neg_i_h(&he)
            .mul(&mat_exp_neg_i_h(&hz))
            .mul(&mat_exp_neg_i_h(&hy));
        self.rho = u_tot.conjugate_by(&blended).normalize_density();
        self.record_rho_invariants();
    }

    /// 3. Information Theory: Von Neumann entropy, `C_rel`, `I(A:B)`, Shannon entropy, and KL surprise.
    pub fn apply_info_theory(&mut self) {
        self.s_vn = von_neumann_entropy_4(&self.rho);
        self.c_rel = relative_entropy_of_coherence(&self.rho);
        self.mutual_info = bipartite_mutual_info(&self.rho);

        let max_h = log2_f64(SLOTS as f64);
        let mut h = 0.0;
        let mut kl = 0.0;
        for i in 0..SLOTS {
            let p = self.fused[i].max(1.0e-12);
            let q = self.info_prior[i].max(1.0e-12);
            h -= p * log2_f64(p);
            let term = p * log2_f64(p / q);
            kl += term;
            self.surprise[i] = fabs(term) * (1.0 + 0.30 * self.mutual_info + 0.25 * self.c_rel);
            self.info_prior[i] = 0.82 * self.info_prior[i] + 0.18 * self.fused[i];
        }
        self.shannon_h = h.max(0.0);
        self.info_conc = clamp(1.0 - self.shannon_h / max_h, 0.0, 1.0);
        self.kl_div = kl.max(0.0);
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut self.info_prior));
    }

    /// 4. 7-Axiom Biological Immune System + `QIT-02` Pure Canonical Bell Code-Subspace Clones.
    pub fn apply_immune(&mut self, base_mode: QuantumBaseMode) {
        // A. Pure Bell-clone affinity selection for `QIT_2` Petz recovery (clones stay strictly pure!).
        let mut aff = [0.0; CLONES];
        let mut max_aff = 0.0;
        for m in 0..CLONES {
            let clone_ref = if base_mode == QuantumBaseMode::ClassicalReplace {
                self.bell_clones[m].dephase_diagonal()
            } else {
                self.bell_clones[m]
            };
            aff[m] = trace_product_re(&self.rho, &clone_ref);
            if aff[m] > max_aff {
                max_aff = aff[m];
            }
        }
        let beta = clamp(5.0 + 7.5 * (0.35 + 0.65 * self.immune_alarm) / (1.0 + 0.25 * self.fever), 3.0, 14.0);
        let mut sw = 0.0;
        for m in 0..CLONES {
            let w = exp_f64(clamp(beta * (aff[m] - max_aff), -40.0, 0.0)).max(TREG_MIN_W);
            self.bell_shares[m] = w;
            sw += w;
        }
        for m in 0..CLONES {
            self.bell_shares[m] /= sw;
        }
        let mut chk_b = 0.0;
        for m in 0..CLONES {
            chk_b += self.bell_shares[m];
        }
        self.max_simplex_err = self.max_simplex_err.max(fabs(chk_b - 1.0));

        // B. 7-Axiom Spatial Immune Field across the 16 cells (conserved metabolic mass == 16.0).
        let mut stim = [0.0; SLOTS];
        let mut sorted = [0.0; SLOTS];
        for i in 0..SLOTS {
            let s = clamp(
                (self.fused[i] * (SLOTS as f64) - 0.5).max(0.0) * 0.45
                    + 0.40 * self.parallax[i]
                    + 0.35 * self.surprise[i],
                0.0,
                1.0,
            );
            stim[i] = s;
            sorted[i] = s;
        }
        insertion_sort(&mut sorted);
        let med = 0.5 * (sorted[7] + sorted[8]);
        let mean_stim: f64 = stim.iter().sum::<f64>() / (SLOTS as f64);

        // 1. InnatePamp + Shannon localization
        let mut pamp_sum = 0.0;
        for i in 0..SLOTS {
            let ex = stim[i] - med - 0.06 + 0.35 * self.chaos_offset[i];
            self.pamp[i] = clamp(ex, 0.0, 1.0);
            pamp_sum += self.pamp[i];
        }
        let mut loc_idx = 0.0;
        if pamp_sum > 1.0e-9 {
            let mut h = 0.0;
            for i in 0..SLOTS {
                if self.pamp[i] > 1.0e-12 {
                    let q = self.pamp[i] / pamp_sum;
                    h -= q * ln_f64(q);
                }
            }
            loc_idx = clamp(1.0 - h / ln_f64(SLOTS as f64), 0.0, 1.0);
        }
        self.loc_index = loc_idx;

        // 2. CoStimulate (two-signal persistence)
        for i in 0..SLOTS {
            let drv = self.pamp[i] * (0.25 + 0.75 * loc_idx);
            self.sig2[i] = 0.55 * self.sig2[i] + 0.45 * drv;
        }

        // 3. TRegBrake (suppresses diffuse clutter, releases localized spikes)
        let diffuse = med + (1.0 - loc_idx) * mean_stim;
        let loc_rel = if loc_idx > 0.50 { 0.45 * (loc_idx - 0.50) / 0.50 } else { 0.0 };
        let t_dec = (0.35 + loc_rel) * (1.0 - (2.0 * diffuse).min(1.0)) * self.t_reg;
        self.t_reg = clamp(self.t_reg + 2.4 * diffuse * (1.0 - self.t_reg) - t_dec, 0.0, 0.95);
        let brake = 1.0 - 0.90 * self.t_reg;

        // 4 & 5. ClonalSelect + MemoryDifferentiate (strict metabolic conservation)
        let t_kin = 1.0 + 0.80 * self.fever;
        let mut conflict = 0.0;
        for i in 0..SLOTS {
            let pj = self.pamp[i];
            let mem_boost = 5.0 * self.immune_mem[i] * pj;
            let prolif = (2.8 * pj * self.sig2[i] + mem_boost) * brake * t_kin;
            let raw_grow = prolif * (0.10 + self.clone_mass[i]) * (self.metabolic_pool / METAB_TOTAL);
            let grow = raw_grow.clamp(0.0, 0.25 * self.metabolic_pool);
            self.clone_mass[i] += grow;
            self.metabolic_pool -= grow;

            let excess_c = (self.clone_mass[i] - CLONE_BASE).max(0.0);
            let apop_rate = 0.14 + 0.30 * (1.0 - pj.min(1.0)) + 0.26 * self.t_reg;
            let death = (excess_c * apop_rate).min(excess_c);
            self.clone_mass[i] -= death;
            self.metabolic_pool += death;

            if self.clone_mass[i] > 0.32 && self.immune_mem[i] < 0.45 {
                let diff = (0.06 * (self.clone_mass[i] - 0.32)).min(0.45 - self.immune_mem[i]);
                self.clone_mass[i] -= diff;
                self.immune_mem[i] += diff;
            }
            let mem_dec = 0.006 * self.immune_mem[i];
            self.immune_mem[i] -= mem_dec;
            self.metabolic_pool += mem_dec;
            conflict += 0.5 * pj * self.clone_mass[i];
        }

        // 6. CytokineFever
        self.fever = clamp(
            self.fever + 0.45 * conflict.min(1.0) * (1.0 - self.fever) - 0.30 * self.fever,
            0.0,
            1.0,
        );

        // 7. TissueHomeostasis (M2 heal + conserved effector budget allocating protective resolution)
        let mut raw_b = [0.0; SLOTS];
        let mut max_ex = 0.0;
        for i in 0..SLOTS {
            if self.pamp[i] < 0.05 || self.t_reg > 0.60 {
                self.m2_heal[i] += (0.35 + 0.35 * self.t_reg) * (1.0 - self.m2_heal[i]);
            } else {
                self.m2_heal[i] *= 1.0 - 0.40 * self.sig2[i] * brake;
            }
            let ex = (self.clone_mass[i] - CLONE_BASE).max(0.0);
            if ex > max_ex {
                max_ex = ex;
            }
            // High clonal response boosts local protective budget so localized anomalies get finer geometry.
            raw_b[i] = 1.0 + brake * (2.6 * ex + 0.85 * self.pamp[i] * self.sig2[i]);
        }
        let (ib, b_err) = project_simplex_floored(&raw_b, 0.25, METAB_TOTAL);
        self.immune_budget = ib;
        self.immune_alarm = clamp(max_ex / 0.40, 0.0, 1.0);

        let metab = self.metabolic_pool
            + self.clone_mass.iter().sum::<f64>()
            + self.immune_mem.iter().sum::<f64>();
        self.max_metab_err = self.max_metab_err.max(fabs(metab - METAB_TOTAL));
        self.max_simplex_err = self.max_simplex_err.max(b_err);
    }

    /// 5. Biology (`PhysarumSlimeVein`) & Living Morphogenesis (`GrayScottTuringWave`).
    pub fn apply_bio_vein(&mut self) {
        // Physarum vein conductance: high coherent energy channels grow thicker conserved veins.
        let mut raw_v = [0.0; SLOTS];
        for i in 0..SLOTS {
            let load = 1.0 / (0.25 + (self.fused[i] * (SLOTS as f64)) + 0.35 * self.parallax[i]);
            let q = self.d_vein[i] / (0.25 + load);
            let q14 = pow_f64(q.max(1.0e-6), 1.4);
            let feed = q14 / (1.0 + q14);
            raw_v[i] = self.d_vein[i] + 0.35 * (feed - 0.30 * self.d_vein[i]);
        }
        let (proj_v, v_err) = project_simplex_floored(&raw_v, 0.20, SLOTS as f64);
        self.d_vein = proj_v;
        self.max_simplex_err = self.max_simplex_err.max(v_err);

        // Gray-Scott Turing wave U + 2V -> 3V on 16-cell cyclic ring.
        let feed = 0.037 + 0.015 * clamp(self.kl_div, 0.0, 1.0);
        let kill = 0.060;
        let dt = 0.25;
        for _ in 0..2 {
            let mut nu = self.gs_u;
            let mut nv = self.gs_v;
            for i in 0..SLOTS {
                let l = (i + SLOTS - 1) % SLOTS;
                let r = (i + 1) % SLOTS;
                let lap_u = self.gs_u[l] - 2.0 * self.gs_u[i] + self.gs_u[r];
                let lap_v = self.gs_v[l] - 2.0 * self.gs_v[i] + self.gs_v[r];
                let uvv = self.gs_u[i] * self.gs_v[i] * self.gs_v[i];
                nu[i] = clamp(self.gs_u[i] + dt * (0.16 * lap_u - uvv + feed * (1.0 - self.gs_u[i])), 0.02, 1.4);
                nv[i] = clamp(self.gs_v[i] + dt * (0.08 * lap_v + uvv - (feed + kill) * self.gs_v[i]), 0.02, 1.4);
            }
            self.gs_u = nu;
            self.gs_v = nv;
        }
    }

    /// 6. Chemistry: Reversible Mass-Action (`A + B <-> C`, exact `chem_a + chem_c == 1.0`)
    /// coupled to Arrhenius thermal rate and Michaelis-Menten coherence catalysis.
    pub fn apply_chemistry(&mut self) {
        let t = clamp(self.bath_temp, 0.08, 6.0);
        let k_arr = exp_f64(-0.38 / t);
        let coh_l1 = clamp(self.rho.l1_coherence() / 3.0, 0.0, 1.0);
        let s_norm = clamp(self.s_vn / 2.0, 0.0, 1.0);

        for i in 0..SLOTS {
            let sub = (self.fused[i] * (SLOTS as f64)) * (0.45 + 0.55 * coh_l1);
            let mm = sub / (0.28 + sub);
            let flux_f = 0.48 * k_arr * (0.25 + 0.75 * mm) * self.chem_a[i];
            let flux_r = (0.14 + 0.24 * s_norm) * self.chem_c[i];
            let next_c = clamp(self.chem_c[i] + 0.45 * (flux_f - flux_r), 0.02, 0.98);
            self.chem_c[i] = next_c;
            self.chem_a[i] = 1.0 - next_c;
            self.max_chem_err = self.max_chem_err.max(fabs(self.chem_a[i] + self.chem_c[i] - 1.0));
        }
    }

    /// 7. Astrophysics: Virial Self-Cooling (`ASTRO-2R`) + Golden Orbital Resonance.
    pub fn apply_astro_virial(&mut self) {
        self.orbital_phase = wrap_tau(
            self.orbital_phase + GOLDEN_PHI * TAU * 0.25 + 0.18 * self.c_rel,
        );
        let mut sorted = self.fused;
        insertion_sort(&mut sorted);
        let med = 0.5 * (sorted[7] + sorted[8]);
        let mut var = 0.0;
        for i in 0..SLOTS {
            let d = self.fused[i] - med;
            var += d * d;
        }
        let sigma2 = (var / (SLOTS as f64)).max(1.0e-5);
        let mut raw_s = [0.0; SLOTS];
        for i in 0..SLOTS {
            let gap = fabs(self.fused[i] - med).max(0.015);
            let vt = clamp(0.18 * sigma2 / gap, 0.04, 1.6);
            self.virial_t[i] = vt;
            // Low virial temperature sharpens well-separated coherent structure.
            raw_s[i] = 0.55 + 0.45 / (0.35 + vt);
        }
        let (proj_s, err) = project_simplex_floored(&raw_s, 0.25, SLOTS as f64);
        self.virial_sharp = proj_s;
        self.max_simplex_err = self.max_simplex_err.max(err);
    }

    /// 8. Symplectic Mechanics `(q, p)` WITH direct unitary back-action onto `rho_AB` & `last_kraus`.
    pub fn apply_mechanics(&mut self, base_mode: QuantumBaseMode) {
        let dt = 0.20;
        let k_coup = 0.32;
        let mut forces = [0.0; SLOTS];
        for i in 0..SLOTS {
            let l = self.q_osc[(i + SLOTS - 1) % SLOTS];
            let r = self.q_osc[(i + 1) % SLOTS];
            let k_eff = 0.95 * (1.0 + 0.30 * self.chem_c[i]);
            let drive = 2.8 * (self.fused[i] - self.cog_pred[i]) + 0.65 * self.parallax[i];
            forces[i] = -k_eff * self.q_osc[i] + k_coup * (l + r - 2.0 * self.q_osc[i]) + drive;
        }
        for i in 0..SLOTS {
            self.p_osc[i] += 0.5 * dt * forces[i];
            self.q_osc[i] = clamp(self.q_osc[i] + dt * self.p_osc[i], -2.5, 2.5);
        }
        for i in 0..SLOTS {
            let l = self.q_osc[(i + SLOTS - 1) % SLOTS];
            let r = self.q_osc[(i + 1) % SLOTS];
            let k_eff = 0.95 * (1.0 + 0.30 * self.chem_c[i]);
            let drive = 2.8 * (self.fused[i] - self.cog_pred[i]) + 0.65 * self.parallax[i];
            let f_new = -k_eff * self.q_osc[i] + k_coup * (l + r - 2.0 * self.q_osc[i]) + drive;
            self.p_osc[i] = clamp((self.p_osc[i] + 0.5 * dt * f_new) * 0.992, -2.5, 2.5);
        }

        // Direct unitary mechanical back-action onto `rho_AB` (strictly load-bearing).
        if matches!(base_mode, QuantumBaseMode::QuantumDerived | QuantumBaseMode::BaseOnly) {
            let q0: f64 = self.q_osc[..8].iter().sum::<f64>() / 8.0;
            let q1: f64 = self.q_osc[8..].iter().sum::<f64>() / 8.0;
            let id = pauli_i();
            let x = pauli_x();
            let y = pauli_y();
            let z = pauli_z();
            let h_mech = kron2(&z, &id)
                .scale(0.42 * q0)
                .add(&kron2(&id, &z).scale(0.42 * q1))
                .add(&kron2(&x, &x).add(&kron2(&y, &y)).scale(0.32 * (q0 - q1)));
            let u_mech = mat_exp_neg_i_h(&h_mech);
            self.rho = u_mech.conjugate_by(&self.rho).normalize_density();
            compose_kraus_left_unitary(&mut self.last_kraus, &u_mech);
            self.record_rho_invariants();
        }
    }

    /// 9. Neuroscience & Cognition: `O10` Asymmetry (`gamma_contra=0.55 > eta_reinforce=0.28`),
    /// Conserved Measure Transport (`sum(cog_budget) == 16.0`), Fick bond diffusion, and
    /// `FOLD-8` Explaining-Away crosstalk cancellation.
    pub fn apply_cognition(&mut self) {
        let n_f = SLOTS as f64;
        let t_cog = clamp(self.bath_temp, 0.12, 2.5);
        let gamma_contra = 0.55;
        let eta_reinforce = 0.28; // Strict O10 asymmetry: weakening > strengthening

        // Predict + Decay + Revise + Reinforce
        for i in 0..SLOTS {
            let err = fabs(self.fused[i] - self.cog_pred[i]);
            let s = clamp(err * n_f * 0.35 + 0.45 * self.surprise[i], 0.0, 1.0);
            self.cog_pred[i] = 0.70 * self.cog_pred[i] + 0.30 * self.fused[i];

            let pressure = clamp(self.parallax[i] * 0.5 + 0.5 * s, 0.0, 1.0);
            self.cog_support[i] = clamp(
                self.cog_support[i] * 0.96 * (1.0 - gamma_contra * pressure),
                0.08,
                1.0,
            );
            if s > 0.28 {
                self.cog_support[i] = clamp(self.cog_support[i] * 0.55, 0.08, 1.0);
                let prev = (i + SLOTS - 1) % SLOTS;
                self.cog_bond[i] *= 0.55;
                self.cog_bond[prev] *= 0.55;
                self.total_revisions = self.total_revisions.saturating_add(1);
            }
            let ds = eta_reinforce * (1.0 - pressure) * (1.0 - self.cog_support[i]);
            self.cog_support[i] = clamp(self.cog_support[i] + ds, 0.08, 1.0);
        }
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut self.cog_pred));

        // Attend (Boltzmann @ T_cog)
        let mut logits = [0.0; SLOTS];
        let mut max_l = f64::NEG_INFINITY;
        for i in 0..SLOTS {
            let prev = (i + SLOTS - 1) % SLOTS;
            let mb = 0.5 * (self.cog_bond[i] + self.cog_bond[prev]);
            let sc = 1.8 * (self.fused[i] * n_f)
                + 0.75 * self.surprise[i]
                + 0.50 * self.parallax[i]
                + 0.35 * self.cog_support[i]
                + 0.25 * mb
                + self.chaos_offset[i];
            let l = sc / t_cog;
            logits[i] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0;
        for i in 0..SLOTS {
            let e = exp_f64(clamp(logits[i] - max_l, -40.0, 0.0));
            self.cog_attn[i] = e;
            sum_e += e;
        }
        for i in 0..SLOTS {
            self.cog_attn[i] /= sum_e.max(1.0e-18);
        }
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut self.cog_attn));

        // Gate + Bind (Arrhenius + Michaelis-Menten)
        let k_arr = exp_f64(-0.15 / t_cog);
        for i in 0..SLOTS {
            let next = (i + 1) % SLOTS;
            self.cog_gate[i] = clamp(0.18 + 0.82 * (self.cog_attn[i] * n_f).min(1.5) / 1.5, 0.12, 1.0);
            let pair = self.cog_support[i] * self.cog_support[next] * self.cog_gate[i] * self.cog_gate[next];
            let v_cat = k_arr * (1.20 * pair) / (0.35 + pair);
            self.cog_bond[i] = clamp(self.cog_bond[i] + 0.42 * v_cat - 0.18 * self.cog_bond[i], 0.0, 1.0);
        }

        // Conserve + Fick bond diffusion (`sum(cog_budget) == 16.0`)
        let mut raw = [0.0; SLOTS];
        for i in 0..SLOTS {
            raw[i] = (self.cog_attn[i] * n_f) * (0.45 + 0.55 * self.cog_gate[i]);
        }
        let (mut b, b_err) = project_simplex_floored(&raw, 0.25, n_f);
        let diff_eff = clamp(0.12 * (1.0 + 0.5 * self.info_conc), 0.0, 0.22);
        let mut delta = [0.0; SLOTS];
        for i in 0..SLOTS {
            let next = (i + 1) % SLOTS;
            let flux = diff_eff * self.cog_bond[i] * (b[next] - b[i]);
            delta[i] += flux;
            delta[next] -= flux;
        }
        let mut sb = 0.0;
        for i in 0..SLOTS {
            b[i] += delta[i];
            sb += b[i];
        }
        self.cog_budget = b;
        self.max_simplex_err = self.max_simplex_err.max(b_err).max(fabs(sb - n_f));

        // FOLD-8 Explaining-Away Crosstalk Cancellation across immediate ring neighbors
        let mut raw_ex = [0.0; SLOTS];
        for i in 0..SLOTS {
            let l = (i + SLOTS - 1) % SLOTS;
            let r = (i + 1) % SLOTS;
            let cross = 0.28 * (self.cog_attn[l] + self.cog_attn[r]) * n_f;
            raw_ex[i] = (self.cog_attn[i] * n_f - 0.35 * cross).max(0.15);
        }
        let (ex_proj, ex_err) = project_simplex_floored(&raw_ex, 0.25, n_f);
        self.explain_gain = ex_proj;
        self.max_simplex_err = self.max_simplex_err.max(ex_err);
    }

    /// 10. Real Hot & Cold Thermodynamics + Exact `8`-Kraus `GAD x PD` CPTP Bath on `rho_AB`.
    pub fn apply_thermo(&mut self, regime: ThermalRegime, base_mode: QuantumBaseMode) {
        let base_t = match regime {
            ThermalRegime::Nominal => 0.48,
            ThermalRegime::Cold => 0.16,
            ThermalRegime::Hot => 1.55,
            ThermalRegime::HotColdCycle => {
                if (self.tick % 6) < 2 {
                    1.45
                } else {
                    0.18
                }
            }
        };
        let mut e_acc = 0.0;
        let t_cur = clamp(self.bath_temp, 0.08, 4.0);
        let mut raw_b = [0.0; SLOTS];
        for i in 0..SLOTS {
            let ke = 0.5 * (self.p_osc[i] * self.p_osc[i] + self.q_osc[i] * self.q_osc[i]);
            let e_i = 0.45 * ke + 0.55 * self.surprise[i] + 0.40 * self.parallax[i] - 0.30 * self.chem_c[i];
            raw_b[i] = exp_f64(clamp(-e_i / t_cur, -20.0, 20.0));
            e_acc += e_i;
        }
        self.boltzmann = raw_b;
        self.max_simplex_err = self.max_simplex_err.max(normalize_simplex(&mut self.boltzmann));

        let mean_e = e_acc / (SLOTS as f64);
        self.bath_temp = clamp(
            0.55 * self.bath_temp + 0.45 * (base_t + 0.22 * self.fever + 0.18 * fabs(mean_e)),
            0.08,
            3.5,
        );
        let denom = (exp_f64(0.85 / self.bath_temp) - 1.0).max(1.0e-6);
        let planck = 1.0 / denom;
        self.planck_open = clamp(planck / (1.0 + planck), 0.01, 0.99);
        let h_open = -(self.planck_open * ln_f64(self.planck_open)
            + (1.0 - self.planck_open) * ln_f64(1.0 - self.planck_open));
        self.helmholtz_f = mean_e - self.bath_temp * h_open;

        // Exact 8-Kraus GAD x PD CPTP thermal channel on `rho_AB`
        let t = self.bath_temp.max(0.08);
        let thermal_frac = t / (t + T_SCALE);
        let mean_c: f64 = self.chem_c.iter().sum::<f64>() / (SLOTS as f64);
        let shield = 1.0 - 0.35 * clamp(mean_c, 0.0, 1.0);
        let gamma = clamp((0.025 + 0.14 * thermal_frac) * shield, 0.01, 0.45);
        let lam = clamp((0.030 + 0.18 * thermal_frac) * shield, 0.01, 0.55);

        let p_ex = 1.0 / (1.0 + exp_f64(DELTA_E / t));
        let p_g = 1.0 - p_ex;
        let sg = sqrt_f64(gamma);
        let s1g = sqrt_f64(1.0 - gamma);
        let sp = sqrt_f64(p_g);
        let se = sqrt_f64(p_ex);

        let gad = [
            CMat2 { m: [[C64::new(sp, 0.0), C64::ZERO], [C64::ZERO, C64::new(sp * s1g, 0.0)]] },
            CMat2 { m: [[C64::ZERO, C64::new(sp * sg, 0.0)], [C64::ZERO, C64::ZERO]] },
            CMat2 { m: [[C64::new(se * s1g, 0.0), C64::ZERO], [C64::ZERO, C64::new(se, 0.0)]] },
            CMat2 { m: [[C64::ZERO, C64::ZERO], [C64::new(se * sg, 0.0), C64::ZERO]] },
        ];
        let s0 = sqrt_f64(1.0 - 0.5 * lam);
        let s1 = sqrt_f64(0.5 * lam);
        let pd = [
            CMat2 { m: [[C64::new(s0, 0.0), C64::ZERO], [C64::ZERO, C64::new(s0, 0.0)]] },
            CMat2 { m: [[C64::new(s1, 0.0), C64::ZERO], [C64::ZERO, C64::new(-s1, 0.0)]] },
        ];
        let mut ks = KrausSet4::empty();
        ks.len = 8;
        for b in 0..2 {
            for a in 0..4 {
                ks.ops[b * 4 + a] = kron2(&gad[a], &pd[b]);
            }
        }
        self.max_kraus_err = self.max_kraus_err.max(ks.completeness_err());
        self.last_kraus = ks;

        if base_mode != QuantumBaseMode::NoBase {
            let s_pre = von_neumann_entropy_4(&self.rho);
            let post = ks.apply(&self.rho).normalize_density();
            let s_post = von_neumann_entropy_4(&post);
            self.landauer_s += fabs(s_post - s_pre) + 0.04 * (gamma + lam);
            self.rho = if base_mode == QuantumBaseMode::ClassicalReplace {
                post.dephase_diagonal()
            } else {
                post
            };
            self.record_rho_invariants();
        }
    }

    /// 11. Rule 5 Dual Deterministic Chaos (Logistic + Chirikov Standard Map) with unitary twist.
    pub fn apply_chaos(&mut self, chaos: ChaosMode, base_mode: QuantumBaseMode) {
        if chaos == ChaosMode::Off {
            self.chaos_offset = [0.0; SLOTS];
            return;
        }
        let strength = match chaos {
            ChaosMode::Off => 0.0,
            ChaosMode::LogisticOnly | ChaosMode::ChirikovOnly | ChaosMode::DualLow015 => 0.15,
            ChaosMode::DualEdge070 => 0.70,
        };
        let use_log = matches!(
            chaos,
            ChaosMode::LogisticOnly | ChaosMode::DualLow015 | ChaosMode::DualEdge070
        );
        let use_chir = matches!(
            chaos,
            ChaosMode::ChirikovOnly | ChaosMode::DualLow015 | ChaosMode::DualEdge070
        );

        let mut mean_off = 0.0;
        let mut offs = [0.0; SLOTS];
        for i in 0..SLOTS {
            let mut acc = 0.0;
            if use_log {
                let x = clamp(3.99 * self.log_x[i] * (1.0 - self.log_x[i]), 1.0e-5, 1.0 - 1.0e-5);
                self.log_x[i] = x;
                acc += 0.5 * (x - 0.5);
            }
            if use_chir {
                let (s, _) = sin_cos_f64(self.chir_th[i]);
                let p_n = wrap_tau(self.chir_p[i] + 2.4 * s);
                let th_n = wrap_tau(self.chir_th[i] + p_n);
                self.chir_p[i] = p_n;
                self.chir_th[i] = th_n;
                acc += 0.25 * sin_cos_f64(th_n).0;
            }
            offs[i] = acc;
            mean_off += acc;
        }
        mean_off /= SLOTS as f64;
        // Biological TRegBrake + Astrophysics Virial homeostatic damping bounds extreme chaos
        // amplitude while preserving constructive exploration at low chaos.
        let treg_damp = 1.0 / (1.0 + 1.6 * self.t_reg + 2.2 * strength * strength);
        for i in 0..SLOTS {
            let vir_damp = 1.0 / (1.0 + 0.35 * self.virial_t[i]);
            self.chaos_offset[i] = strength * 0.42 * treg_damp * vir_damp * (offs[i] - mean_off);
        }

        if matches!(base_mode, QuantumBaseMode::QuantumDerived | QuantumBaseMode::BaseOnly) {
            let z = pauli_z();
            let id = pauli_i();
            let x = pauli_x();
            let y = pauli_y();
            let d1 = strength * 0.22 * (self.log_x[0] - 0.5);
            let d2 = strength * 0.18 * sin_cos_f64(self.chir_th[0]).0;
            let h = kron2(&z, &id)
                .sub(&kron2(&id, &z))
                .scale(d1)
                .add(&kron2(&x, &x).add(&kron2(&y, &y)).scale(d2));
            let u = mat_exp_neg_i_h(&h);
            self.rho = u.conjugate_by(&self.rho).normalize_density();
            compose_kraus_left_unitary(&mut self.last_kraus, &u);
            self.record_rho_invariants();
        }
    }

    /// 12. Bottom Bread (`QIT_2`): Immune-Selected Pure-Clone Petz Transpose Recovery +
    /// Emergent Conformal Metric, Transport Angles, Wave Coupling, and Wavefield Heal Synthesis.
    pub fn apply_qit_bottom(&mut self, base_mode: QuantumBaseMode, enable_petz: bool) {
        let rho_in = self.rho;
        if matches!(base_mode, QuantumBaseMode::QuantumDerived | QuantumBaseMode::BaseOnly)
            && enable_petz
            && self.last_kraus.len > 0
        {
            let mut sigma_ref = CMat4::zero();
            for m in 0..CLONES {
                sigma_ref = sigma_ref.add(&self.bell_clones[m].scale(self.bell_shares[m]));
            }
            let sigma_ref = sigma_ref.normalize_density();
            let petz = self.last_kraus.petz_recovery_kraus(&sigma_ref);
            self.max_kraus_err = self.max_kraus_err.max(petz.completeness_err());
            let rec = petz.apply(&rho_in);
            self.rho = rho_in.scale(0.15).add(&rec.scale(0.85)).normalize_density();
            self.record_rho_invariants();
        }
        self.fidelity = uhlmann_fidelity_4(&rho_in, &self.rho);
        self.mutual_info = bipartite_mutual_info(&self.rho);
        self.coherent_info = coherent_info_a_to_b(&self.rho);
        self.c_rel = relative_entropy_of_coherence(&self.rho);
        self.s_vn = von_neumann_entropy_4(&self.rho);

        // Synthesize strictly conserved conformal metric (`sum == 16.0`, exact mean `1.0`)
        // from EVERY domain's live physical state so zero domains are decorative.
        let diag = self.rho.diagonal_probs();
        let n_f = SLOTS as f64;
        let mut raw_metric = [0.0; SLOTS];
        let mut q_mom_energy = 0.0;
        let mut mean_c = 0.0;

        for i in 0..SLOTS {
            let sec = i >> 2;
            let q_factor = 0.72 + 0.56 * self.fidelity * (0.40 + 2.4 * diag[sec]);
            let cog_factor = 0.60 * self.cog_budget[i] + 0.40 * self.explain_gain[i];
            let imm_factor = 0.55 + 0.45 * self.immune_budget[i];
            let bio_factor = 0.65 + 0.35 * self.d_vein[i] * (0.85 + 0.35 * self.gs_v[i]);
            let astro_factor = 0.65 + 0.35 * self.virial_sharp[i];
            let chem_factor = 0.75 + 0.50 * self.chem_c[i];
            let therm_factor = 0.75 + 0.50 * (self.boltzmann[i] * n_f);
            let mech_factor = 1.0 + 0.18 * tanh_f64(self.q_osc[i] + 0.5 * self.p_osc[i]);
            let info_factor = 0.80 + 0.40 * (self.surprise[i] + 0.25 * self.info_conc);

            raw_metric[i] = (q_factor
                * cog_factor
                * imm_factor
                * bio_factor
                * astro_factor
                * chem_factor
                * therm_factor
                * mech_factor
                * info_factor)
                .max(0.05);

            // Emergent unitary transport angles driven by QIT coherence, Mechanics, Gray-Scott, Astro, Chem, Chaos
            self.transport_angles[i] = 0.38 * self.q_osc[i]
                + 0.45 * (self.gs_v[i] - 0.14)
                + 0.30 * sin_cos_f64(self.orbital_phase + 0.41 * (i as f64)).0
                + 0.35 * (self.chem_c[i] - 0.32)
                + 0.28 * self.c_rel * (if (i & 1) == 0 { 1.0 } else { -1.0 })
                + 0.60 * self.chaos_offset[i];

            // Emergent QIT_2 + Immune wavefield healing gain centered around exact unity (`1.0`),
            // modulated by zero-mean tissue homeostasis and Petz fidelity without distorting step size.
            self.heal_gain[i] = clamp(
                1.0 + 0.025 * (self.m2_heal[i] - 0.5) * (0.5 + 0.5 * self.fidelity)
                    + 0.015 * (self.fidelity - 0.88) * self.planck_open,
                0.96,
                1.04,
            );

            q_mom_energy += fabs(self.p_osc[i]) + fabs(self.q_osc[i]);
            mean_c += self.chem_c[i];
        }

        let (cm, cm_err) = project_simplex_floored(&raw_metric, 0.35, n_f);
        self.conformal_metric = cm;
        self.max_simplex_err = self.max_simplex_err.max(cm_err);

        // Enforce exact unit-mean conservation on `heal_gain` (`sum == SLOTS`) so Petz recovery
        // redistributes wavefield amplitude across conformal cells without shifting global rate!
        let mut h_mean = 0.0;
        for i in 0..SLOTS {
            h_mean += self.heal_gain[i];
        }
        h_mean /= n_f;
        if h_mean > 1.0e-9 {
            for i in 0..SLOTS {
                self.heal_gain[i] = clamp(self.heal_gain[i] / h_mean, 0.96, 1.04);
            }
        }

        // Synthesize strictly positive, mean-1.0 Thermodynamic Helmholtz Free-Energy temperature field:
        // higher conformal metric / immune alarm / surprise -> lower local T (finer lattice precision);
        // calmer cells -> slightly higher local T (entropic relaxation toward lower shells).
        let mut raw_t = [0.0; SLOTS];
        let bath_ratio = clamp(self.bath_temp / 0.65, 0.72, 1.38);
        let f_mod = 1.0 + 0.08 * tanh_f64(self.helmholtz_f);
        for i in 0..SLOTS {
            let inv_m = 1.0 / clamp(self.conformal_metric[i], 0.40, 2.50);
            let imm_cool = 1.0 - 0.10 * self.pamp[i] - 0.08 * self.surprise[i];
            let q_cool = 1.0 - 0.06 * (self.fidelity - 0.5);
            raw_t[i] = clamp(
                bath_ratio * f_mod * pow_f64(inv_m, 0.35) * imm_cool * q_cool * (1.0 + 0.08 * self.chaos_offset[i]),
                0.45,
                2.20,
            );
        }
        let (ft, ft_err) = project_simplex_floored(&raw_t, 0.45, n_f);
        self.free_energy_temp = ft;
        self.max_simplex_err = self.max_simplex_err.max(ft_err);

        mean_c /= n_f;
        let mean_mp = q_mom_energy / n_f;
        self.wave_coupling = clamp(
            0.08 + 0.14 * tanh_f64(mean_mp) + 0.10 * mean_c + 0.08 * self.info_conc + 0.08 * self.fidelity,
            0.0,
            0.48,
        );
        self.tick = self.tick.wrapping_add(1);
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.rho.all_finite()
            || !self.bath_temp.is_finite()
            || !self.fidelity.is_finite()
            || !self.mutual_info.is_finite()
            || !self.coherent_info.is_finite()
            || !self.wave_coupling.is_finite()
        {
            return Err("nonfinite scalar state");
        }
        for i in 0..SLOTS {
            if !self.conformal_metric[i].is_finite()
                || self.conformal_metric[i] <= 0.0
                || !self.free_energy_temp[i].is_finite()
                || self.free_energy_temp[i] <= 0.0
                || !self.transport_angles[i].is_finite()
                || !self.heal_gain[i].is_finite()
                || !self.chem_a[i].is_finite()
                || !self.chem_c[i].is_finite()
            {
                return Err("nonfinite array state");
            }
        }
        if self.max_trace_err > 1.0e-10
            || self.max_herm_err > 1.0e-10
            || self.max_kraus_err > 1.0e-10
            || self.max_chem_err > 1.0e-10
            || self.max_metab_err > 1.0e-10
            || self.max_simplex_err > 1.0e-10
            || self.min_eig_seen < -1.0e-9
        {
            return Err("conservation or positivity invariant exceeded");
        }
        Ok(())
    }
}
