//! Pure `#![no_std]` zero-dependency primitives for three-stage bipartite density
//! sandwich dynamics (`QIT_1` unitary couple + GADxPD CPTP Kraus + pure-clone Petz
//! recovery `QIT_2`), dual-view perception & comparison, predictive cognition,
//! canonical-clone biological immunity, thermodynamics, reversible chemistry,
//! symplectic mechanics, information surprise, and dual deterministic chaos.

#![no_std]
#![allow(clippy::needless_range_loop)]

pub mod math;

use math::{
    bipartite_mutual_info, clamp, coherent_info_a_to_b, exp_f64, fabs, jacobi_hermitian_4x4,
    kron2, log2_f64, mat_exp_neg_i_h, sin_cos_f64, sqrt_f64, uhlmann_fidelity_4, wrap_tau,
    KrausSet4, Mat2C, Mat4C, C64,
};

pub const SLOTS: usize = 16;
pub const CLONES: usize = 4;

const CLONE_RANK_FLOOR: f64 = 0.04;
const TREG_MIN_W: f64 = 0.025;
const DELTA_E: f64 = 0.55;
const T_REF: f64 = 0.65;

#[inline]
fn pauli_i() -> Mat2C {
    Mat2C { m: [[C64::ONE, C64::ZERO], [C64::ZERO, C64::ONE]] }
}

#[inline]
fn pauli_x() -> Mat2C {
    Mat2C { m: [[C64::ZERO, C64::ONE], [C64::ONE, C64::ZERO]] }
}

#[inline]
fn pauli_y() -> Mat2C {
    Mat2C {
        m: [
            [C64::ZERO, C64::new(0.0, -1.0)],
            [C64::new(0.0, 1.0), C64::ZERO],
        ],
    }
}

#[inline]
fn pauli_z() -> Mat2C {
    Mat2C { m: [[C64::ONE, C64::ZERO], [C64::ZERO, C64::new(-1.0, 0.0)]] }
}

#[inline]
fn normalize_simplex<const N: usize>(v: &mut [f64; N]) {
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
}

#[inline]
fn simplex_err<const N: usize>(v: &[f64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        s += v[i];
    }
    fabs(s - 1.0)
}

#[inline]
fn trace_product_re(a: &Mat4C, b: &Mat4C) -> f64 {
    let mut acc = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            acc += a.m[i][j].re * b.m[j][i].re - a.m[i][j].im * b.m[j][i].im;
        }
    }
    acc.max(0.0)
}

/// Canonical full-rank regularized Bell-basis clones (`|Phi+>, |Phi->, |Psi+>, |Psi->`).
pub fn canonical_bell_clones() -> [Mat4C; CLONES] {
    let mix = Mat4C::maximally_mixed().mul_f64(CLONE_RANK_FLOOR);
    let w = 1.0 - CLONE_RANK_FLOOR;
    let h = C64::new(0.5, 0.0);
    let nh = C64::new(-0.5, 0.0);

    let mut phi_plus = Mat4C::zero();
    phi_plus.m[0][0] = h;
    phi_plus.m[0][3] = h;
    phi_plus.m[3][0] = h;
    phi_plus.m[3][3] = h;

    let mut phi_minus = Mat4C::zero();
    phi_minus.m[0][0] = h;
    phi_minus.m[0][3] = nh;
    phi_minus.m[3][0] = nh;
    phi_minus.m[3][3] = h;

    let mut psi_plus = Mat4C::zero();
    psi_plus.m[1][1] = h;
    psi_plus.m[1][2] = h;
    psi_plus.m[2][1] = h;
    psi_plus.m[2][2] = h;

    let mut psi_minus = Mat4C::zero();
    psi_minus.m[1][1] = h;
    psi_minus.m[1][2] = nh;
    psi_minus.m[2][1] = nh;
    psi_minus.m[2][2] = h;

    [
        phi_plus.mul_f64(w).add(&mix).normalize_density(),
        phi_minus.mul_f64(w).add(&mix).normalize_density(),
        psi_plus.mul_f64(w).add(&mix).normalize_density(),
        psi_minus.mul_f64(w).add(&mix).normalize_density(),
    ]
}

#[inline]
fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 16) & 0xffff_ffff) as f64 / 4294967296.0
}

#[derive(Clone, Debug)]
pub struct SandwichState {
    pub view_a_norm: [f64; SLOTS],
    pub view_b_norm: [f64; SLOTS],
    pub parallax: [f64; SLOTS],
    pub consensus: [f64; SLOTS],
    pub fused: [f64; SLOTS],

    pub rho: Mat4C,
    pub rho_pre_kraus: Mat4C,
    pub last_kraus: KrausSet4,
    pub fidelity: f64,
    pub mutual_info: f64,
    pub coherent_info: f64,

    pub clones: [Mat4C; CLONES],
    pub clone_shares: [f64; CLONES],
    pub self_ref: [f64; SLOTS],
    pub affinity: [f64; SLOTS],
    pub repair_flux: [f64; SLOTS],

    pub prior: [f64; SLOTS],
    pub surprise: [f64; SLOTS],
    pub shannon_entropy: f64,

    pub belief: [f64; SLOTS],
    pub attention: [f64; SLOTS],
    pub allocation: [f64; SLOTS],

    pub bound: [f64; SLOTS],
    pub free: [f64; SLOTS],

    pub q: [f64; SLOTS],
    pub p: [f64; SLOTS],

    pub heat: [f64; SLOTS],
    pub bath_temp: f64,
    pub thermo_phase: f64,
    pub kraus_gamma: f64,
    pub kraus_lambda: f64,

    pub logistic: [f64; SLOTS],
    pub rotor_theta: [f64; SLOTS],
    pub rotor_p: [f64; SLOTS],

    pub rng_state: u64,

    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_simplex_err: f64,
    pub min_eig_seen: f64,
}

impl SandwichState {
    pub fn new(seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let uniform = 1.0 / (SLOTS as f64);
        let mut logistic = [0.0; SLOTS];
        let mut rotor_theta = [0.0; SLOTS];
        let mut rotor_p = [0.0; SLOTS];
        for i in 0..SLOTS {
            let u1 = lcg_next(&mut s);
            let u2 = lcg_next(&mut s);
            logistic[i] = clamp(0.19 + 0.62 * u1, 0.05, 0.95);
            rotor_theta[i] = wrap_tau(0.35 + 5.1 * u2);
            rotor_p[i] = (u1 - 0.5) * 0.8;
        }
        let mut rho0 = Mat4C::zero();
        rho0.m[0][0] = C64::new(0.4, 0.0);
        rho0.m[0][3] = C64::new(0.25, 0.0);
        rho0.m[3][0] = C64::new(0.25, 0.0);
        rho0.m[3][3] = C64::new(0.4, 0.0);
        rho0.m[1][1] = C64::new(0.1, 0.0);
        rho0.m[2][2] = C64::new(0.1, 0.0);
        let rho0 = rho0.normalize_density();

        Self {
            view_a_norm: [uniform; SLOTS],
            view_b_norm: [uniform; SLOTS],
            parallax: [0.0; SLOTS],
            consensus: [1.0; SLOTS],
            fused: [uniform; SLOTS],

            rho: rho0,
            rho_pre_kraus: rho0,
            last_kraus: KrausSet4::empty(),
            fidelity: 1.0,
            mutual_info: 0.0,
            coherent_info: 0.0,

            clones: canonical_bell_clones(),
            clone_shares: [0.25; CLONES],
            self_ref: [uniform; SLOTS],
            affinity: [0.25; SLOTS],
            repair_flux: [uniform; SLOTS],

            prior: [uniform; SLOTS],
            surprise: [0.0; SLOTS],
            shannon_entropy: 0.0,

            belief: [uniform; SLOTS],
            attention: [uniform; SLOTS],
            allocation: [uniform; SLOTS],

            bound: [0.35; SLOTS],
            free: [0.65; SLOTS],

            q: [0.0; SLOTS],
            p: [0.0; SLOTS],

            heat: [0.25; SLOTS],
            bath_temp: 0.42,
            thermo_phase: 0.05 * 0.42,
            kraus_gamma: 0.08,
            kraus_lambda: 0.11,

            logistic,
            rotor_theta,
            rotor_p,

            rng_state: s,

            max_trace_err: 0.0,
            max_herm_err: 0.0,
            max_kraus_err: 0.0,
            max_chem_err: 0.0,
            max_simplex_err: 0.0,
            min_eig_seen: 1.0,
        }
    }

    fn record_rho_invariants(&mut self) {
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

    /// Dual-view perception & comparison across two narrow finite signals.
    pub fn apply_perception(&mut self, view_a: &[f64; SLOTS], view_b: &[f64; SLOTS], blind_b: bool) {
        let mut a = *view_a;
        let mut b = if blind_b {
            [1.0 / (SLOTS as f64); SLOTS]
        } else {
            *view_b
        };
        normalize_simplex(&mut a);
        normalize_simplex(&mut b);
        self.view_a_norm = a;
        self.view_b_norm = b;

        for i in 0..SLOTS {
            let denom = a[i] + b[i] + 1.0e-12;
            let disp = fabs(a[i] - b[i]) / denom;
            let cons = (2.0 * sqrt_f64(a[i] * b[i])) / denom;
            self.parallax[i] = clamp(disp, 0.0, 1.0);
            self.consensus[i] = clamp(cons, 0.0, 1.0);
            self.fused[i] = a[i] * (0.5 + disp) + b[i] * (0.5 + (1.0 - cons));
        }
        normalize_simplex(&mut self.fused);
        self.max_simplex_err = self
            .max_simplex_err
            .max(simplex_err(&self.view_a_norm))
            .max(simplex_err(&self.view_b_norm))
            .max(simplex_err(&self.fused));
    }

    /// Top bread (`QIT_1`): encodes dual-view disparity and subsystem summaries into a
    /// `4x4` bipartite density matrix and applies an entangling 2-subsystem unitary.
    pub fn apply_qit_top(&mut self, enable_qit: bool) {
        // Compress SLOTS into 4 quartile sector populations for bipartite encoding.
        let mut q_pop = [0.0; 4];
        let mut par_sum = 0.0;
        let mut mean_theta = 0.0;
        for i in 0..SLOTS {
            let sector = i >> 2;
            q_pop[sector] += self.fused[i];
            par_sum += self.parallax[i];
            mean_theta += self.rotor_theta[i];
        }
        let mean_par = par_sum / (SLOTS as f64);
        mean_theta /= SLOTS as f64;
        normalize_simplex(&mut q_pop);

        let mut env = Mat4C::zero();
        for i in 0..4 {
            env.m[i][i] = C64::new(q_pop[i], 0.0);
        }
        if enable_qit {
            let coh_ab = 0.45 * sqrt_f64(q_pop[0] * q_pop[3]) * (0.4 + 0.6 * mean_par);
            let coh_mid = 0.35 * sqrt_f64(q_pop[1] * q_pop[2]) * (0.4 + 0.6 * mean_par);
            let (s0, c0) = sin_cos_f64(0.25 * mean_theta);
            env.m[0][3] = C64::new(coh_ab * c0, coh_ab * s0);
            env.m[3][0] = env.m[0][3].conj();
            env.m[1][2] = C64::new(coh_mid * c0, -coh_mid * s0);
            env.m[2][1] = env.m[1][2].conj();
        }
        let prepared = env.normalize_density();
        let blended = self.rho.mul_f64(0.45).add(&prepared.mul_f64(0.55)).normalize_density();

        if !enable_qit {
            self.rho = blended.dephase_diagonal();
            self.rho_pre_kraus = self.rho;
            self.record_rho_invariants();
            return;
        }

        let id = pauli_i();
        let x = pauli_x();
        let y = pauli_y();
        let z = pauli_z();

        let sum_a: f64 = (0..8).map(|i| self.view_a_norm[i]).sum();
        let sum_b: f64 = (0..8).map(|i| self.view_b_norm[i]).sum();
        let rot_a = 0.35 * (sum_a - 0.5) + 0.12 * self.q[0];
        let rot_b = 0.35 * (sum_b - 0.5) + 0.12 * self.q[1];
        let ent = 0.28 * (1.0 + mean_par + 0.35 * self.bound[0]);

        let hy = kron2(&y, &id).mul_f64(rot_a).add(&kron2(&id, &y).mul_f64(rot_b));
        let hz = kron2(&z, &id).mul_f64(0.2 * mean_theta).add(&kron2(&id, &z).mul_f64(-0.15 * mean_theta));
        let he = kron2(&x, &x)
            .add(&kron2(&y, &y))
            .add(&kron2(&z, &z).mul_f64(0.5))
            .mul_f64(ent);

        let u_tot = mat_exp_neg_i_h(&he).mul(&mat_exp_neg_i_h(&hz)).mul(&mat_exp_neg_i_h(&hy));
        self.rho = u_tot.conjugate_by(&blended).normalize_density();
        self.rho_pre_kraus = self.rho;
        self.record_rho_invariants();
    }

    pub fn apply_info_theory(&mut self) {
        let mut h = 0.0;
        let mi = bipartite_mutual_info(&self.rho).max(0.0);
        self.mutual_info = mi;
        for i in 0..SLOTS {
            let p_i = self.fused[i].max(1.0e-12);
            let q_i = self.prior[i].max(1.0e-12);
            h -= p_i * log2_f64(p_i);
            let kl_i = fabs(p_i * log2_f64(p_i / q_i));
            self.surprise[i] = kl_i * (1.0 + 0.25 * mi);
            self.prior[i] = 0.85 * self.prior[i] + 0.15 * self.fused[i];
        }
        self.shannon_entropy = h.max(0.0);
        normalize_simplex(&mut self.prior);
        self.max_simplex_err = self.max_simplex_err.max(simplex_err(&self.prior));
    }

    pub fn apply_cognition(&mut self) {
        for i in 0..SLOTS {
            let err = fabs(self.fused[i] - self.belief[i]);
            self.belief[i] = 0.88 * self.belief[i] + 0.12 * self.fused[i];
            let drive = (self.fused[i] + 0.75 * err + 0.55 * self.surprise[i])
                * (0.65 + 0.70 * self.affinity[i])
                * (0.75 + 0.50 * self.bound[i]);
            self.attention[i] = 0.45 * self.attention[i] + 0.55 * drive.max(1.0e-9);
        }
        normalize_simplex(&mut self.attention);
        normalize_simplex(&mut self.belief);
        self.max_simplex_err = self
            .max_simplex_err
            .max(simplex_err(&self.attention))
            .max(simplex_err(&self.belief));
    }

    /// Biological Immune Repertoire: pure Bell code-subspace clones by default (`somatic_drift == false`),
    /// with optional noisy somatic clone mutation enabled solely as a control.
    pub fn apply_immune(&mut self, somatic_drift: bool) {
        if somatic_drift {
            let id = pauli_i();
            let y = pauli_y();
            let z = pauli_z();
            for k in 0..CLONES {
                let d1 = (lcg_next(&mut self.rng_state) - 0.5) * 0.48;
                let d2 = (lcg_next(&mut self.rng_state) - 0.5) * 0.48;
                let h = kron2(&y, &id).mul_f64(d1).add(&kron2(&id, &z).mul_f64(d2));
                let u_mut = mat_exp_neg_i_h(&h);
                self.clones[k] = u_mut.conjugate_by(&self.clones[k]).normalize_density();
            }
        }

        let mut raw_w = [0.0; CLONES];
        let mut sum_w = 0.0;
        for k in 0..CLONES {
            let aff = trace_product_re(&self.rho, &self.clones[k]);
            let next_w = TREG_MIN_W + (1.0 - 4.0 * TREG_MIN_W) * aff.max(1.0e-6);
            raw_w[k] = self.clone_shares[k] * exp_f64(0.65 * (next_w - self.clone_shares[k]));
            sum_w += raw_w[k];
        }
        if sum_w > 1.0e-15 {
            for k in 0..CLONES {
                self.clone_shares[k] = raw_w[k] / sum_w;
            }
        }
        normalize_simplex(&mut self.clone_shares);

        let top_clone_aff = trace_product_re(&self.rho, &self.clones[0])
            .max(trace_product_re(&self.rho, &self.clones[3]));

        for i in 0..SLOTS {
            let nonself = fabs(self.fused[i] - self.self_ref[i]) + 0.5 * self.parallax[i];
            self.self_ref[i] = 0.92 * self.self_ref[i] + 0.08 * self.fused[i];
            self.affinity[i] = clamp(
                0.35 + 0.65 * nonself * (0.6 + 0.4 * top_clone_aff) * (0.85 + 0.3 * self.logistic[i]),
                0.05,
                2.5,
            );
            let danger_i = (nonself * self.attention[i] * (0.5 + self.parallax[i])).max(1.0e-9);
            self.repair_flux[i] = danger_i;
        }
        normalize_simplex(&mut self.self_ref);
        normalize_simplex(&mut self.repair_flux);
        self.max_simplex_err = self
            .max_simplex_err
            .max(simplex_err(&self.clone_shares))
            .max(simplex_err(&self.repair_flux));
    }

    pub fn apply_chemistry(&mut self) {
        let inv_t = 1.0 / clamp(self.bath_temp, 0.1, 8.0);
        let arrh = exp_f64(-0.45 * inv_t);
        for i in 0..SLOTS {
            let k_fwd = clamp(0.15 + 0.85 * arrh * (self.attention[i] * (SLOTS as f64)), 0.02, 1.5);
            let k_rev = clamp(0.18 + 0.35 * (1.0 - self.parallax[i]), 0.02, 1.2);
            let db = k_fwd * self.free[i] - k_rev * self.bound[i];
            let next_b = clamp(self.bound[i] + 0.35 * db, 0.01, 0.99);
            self.bound[i] = next_b;
            self.free[i] = 1.0 - next_b;
            let cerr = fabs(self.bound[i] + self.free[i] - 1.0);
            if cerr > self.max_chem_err {
                self.max_chem_err = cerr;
            }
        }
    }

    pub fn apply_mechanics(&mut self) {
        let dt = 0.12;
        let k_coup = 0.35;
        let mut forces = [0.0; SLOTS];
        for i in 0..SLOTS {
            let left = self.q[(i + SLOTS - 1) % SLOTS];
            let right = self.q[(i + 1) % SLOTS];
            let drive = (self.fused[i] - self.belief[i]) * 2.5;
            forces[i] = -0.85 * self.q[i] + k_coup * (left + right - 2.0 * self.q[i]) + drive;
        }
        for i in 0..SLOTS {
            self.p[i] += 0.5 * dt * forces[i];
            self.q[i] += dt * self.p[i];
        }
        for i in 0..SLOTS {
            let left = self.q[(i + SLOTS - 1) % SLOTS];
            let right = self.q[(i + 1) % SLOTS];
            let drive = (self.fused[i] - self.belief[i]) * 2.5;
            let f_new = -0.85 * self.q[i] + k_coup * (left + right - 2.0 * self.q[i]) + drive;
            self.p[i] = clamp(self.p[i] + 0.5 * dt * f_new, -2.5, 2.5);
            self.q[i] = clamp(self.q[i], -2.5, 2.5);
        }
    }

    pub fn apply_thermo(&mut self) {
        let mut e_acc = 0.0;
        let t = clamp(self.bath_temp, 0.08, 8.0);
        for i in 0..SLOTS {
            let ke = 0.5 * (self.p[i] * self.p[i] + self.q[i] * self.q[i]);
            let e_i = ke + 0.35 * self.surprise[i] + 0.45 * self.parallax[i];
            self.heat[i] = exp_f64(-e_i / t);
            e_acc += e_i;
        }
        normalize_simplex(&mut self.heat);
        let mean_e = e_acc / (SLOTS as f64);
        self.bath_temp = clamp(0.75 * self.bath_temp + 0.25 * (0.22 + 0.45 * mean_e), 0.10, 4.0);
        self.thermo_phase = 0.05 * self.bath_temp;

        let mean_bound: f64 = self.bound.iter().sum::<f64>() / (SLOTS as f64);
        let thermal_frac = self.bath_temp / (self.bath_temp + T_REF);
        let shield = 1.0 - 0.30 * clamp(mean_bound, 0.0, 1.0);
        self.kraus_gamma = clamp((0.025 + 0.14 * thermal_frac) * shield, 0.01, 0.45);
        self.kraus_lambda = clamp((0.030 + 0.18 * thermal_frac) * shield, 0.01, 0.55);
    }

    pub fn apply_chaos_logistic(&mut self) {
        for i in 0..SLOTS {
            let x = clamp(self.logistic[i], 1.0e-4, 1.0 - 1.0e-4);
            let next = clamp(3.91 * x * (1.0 - x), 1.0e-4, 1.0 - 1.0e-4);
            self.logistic[i] = next;
        }
    }

    pub fn apply_chaos_rotor(&mut self) {
        for i in 0..SLOTS {
            let (s, _) = sin_cos_f64(self.rotor_theta[i]);
            let mut p_next = self.rotor_p[i] + 1.35 * s;
            if p_next > 3.141592653589793 {
                p_next -= 6.283185307179586;
            } else if p_next < -3.141592653589793 {
                p_next += 6.283185307179586;
            }
            self.rotor_p[i] = p_next;
            self.rotor_theta[i] = wrap_tau(self.rotor_theta[i] + p_next);
        }
    }

    /// Bottom bread (`QIT_2`): applies verified `8`-op GADxPD Kraus channel followed
    /// by immune-modulated Petz transpose recovery and updates final allocation.
    pub fn apply_qit_bottom(&mut self, enable_qit: bool, enable_petz: bool) {
        let t = clamp(self.bath_temp, 0.08, 8.0);
        let p_ex = 1.0 / (1.0 + exp_f64(DELTA_E / t));
        let p_ground = 1.0 - p_ex;

        let sg = sqrt_f64(self.kraus_gamma);
        let s1g = sqrt_f64((1.0 - self.kraus_gamma).max(0.0));
        let sp = sqrt_f64(p_ground.max(0.0));
        let se = sqrt_f64(p_ex.max(0.0));

        let gad = [
            Mat2C { m: [[C64::new(sp, 0.0), C64::ZERO], [C64::ZERO, C64::new(sp * s1g, 0.0)]] },
            Mat2C { m: [[C64::ZERO, C64::new(sp * sg, 0.0)], [C64::ZERO, C64::ZERO]] },
            Mat2C { m: [[C64::new(se * s1g, 0.0), C64::ZERO], [C64::ZERO, C64::new(se, 0.0)]] },
            Mat2C { m: [[C64::ZERO, C64::ZERO], [C64::new(se * sg, 0.0), C64::ZERO]] },
        ];
        let sl = sqrt_f64(self.kraus_lambda);
        let s1l = sqrt_f64((1.0 - self.kraus_lambda).max(0.0));
        let pd = [
            Mat2C { m: [[C64::new(s1l, 0.0), C64::ZERO], [C64::ZERO, C64::new(s1l, 0.0)]] },
            Mat2C { m: [[C64::new(sl, 0.0), C64::ZERO], [C64::ZERO, C64::new(-sl, 0.0)]] },
        ];

        let mut kraus = KrausSet4::empty();
        for a in 0..4 {
            for b in 0..2 {
                kraus.ops[kraus.len] = kron2(&gad[a], &pd[b]);
                kraus.len += 1;
            }
        }
        self.max_kraus_err = self.max_kraus_err.max(kraus.completeness_err());
        self.last_kraus = kraus;

        let rho_in = self.rho;
        let rho_noisy = kraus.apply(&rho_in).normalize_density();
        let rho_rec = if !enable_qit {
            rho_noisy.dephase_diagonal()
        } else if enable_petz {
            let mut sigma_ref = Mat4C::zero();
            for k in 0..CLONES {
                let term = self.clones[k].mul_f64(self.clone_shares[k]);
                sigma_ref = sigma_ref.add(&term);
            }
            let sigma_ref = sigma_ref.normalize_density();
            let petz = kraus.petz_recovery_kraus(&sigma_ref);
            self.max_kraus_err = self.max_kraus_err.max(petz.completeness_err());
            let rec = petz.apply(&rho_noisy);
            rho_noisy.mul_f64(0.15).add(&rec.mul_f64(0.85)).normalize_density()
        } else {
            rho_noisy
        };

        self.rho = rho_rec;
        self.record_rho_invariants();
        self.fidelity = uhlmann_fidelity_4(&rho_in, &rho_rec);
        self.mutual_info = bipartite_mutual_info(&self.rho).max(0.0);
        self.coherent_info = coherent_info_a_to_b(&self.rho);

        let diag = self.rho.diagonal_probs();
        for i in 0..SLOTS {
            let sector = i >> 2;
            let q_boost = 0.55 + 0.90 * self.fidelity * (0.25 + diag[sector]);
            let t_boost = 0.70 + 0.60 * self.heat[i];
            self.allocation[i] = self.attention[i] * q_boost * t_boost * (0.65 + 0.70 * self.bound[i]);
        }
        normalize_simplex(&mut self.allocation);
        self.max_simplex_err = self.max_simplex_err.max(simplex_err(&self.allocation));
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.rho.all_finite()
            || !self.shannon_entropy.is_finite()
            || !self.bath_temp.is_finite()
            || !self.fidelity.is_finite()
            || !self.mutual_info.is_finite()
            || !self.coherent_info.is_finite()
        {
            return Err("nonfinite state");
        }
        for i in 0..SLOTS {
            if !self.allocation[i].is_finite()
                || !self.repair_flux[i].is_finite()
                || !self.parallax[i].is_finite()
                || !self.bound[i].is_finite()
                || !self.free[i].is_finite()
            {
                return Err("nonfinite array state");
            }
        }
        if self.max_trace_err > 1.0e-10
            || self.max_herm_err > 1.0e-10
            || self.max_kraus_err > 1.0e-10
            || self.max_chem_err > 1.0e-10
            || self.max_simplex_err > 1.0e-10
            || self.min_eig_seen < -1.0e-9
        {
            return Err("conservation or positivity bound exceeded");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{ln_f64, EPS_RANK};
    extern crate std;

    #[test]
    fn no_std_math_matches_std_accuracy() {
        for k in -40i32..=40i32 {
            let x = (k as f64) * 0.37;
            let (s, c) = sin_cos_f64(x);
            assert!((s - x.sin()).abs() < 1.0e-13, "sin mismatch at {x}");
            assert!((c - x.cos()).abs() < 1.0e-13, "cos mismatch at {x}");
            let e = exp_f64(x * 0.2);
            assert!(((e - (x * 0.2).exp()) / (x * 0.2).exp()).abs() < 1.0e-13);
            let p = (k.abs() as f64 + 0.15) * 1.25;
            assert!((sqrt_f64(p) - p.sqrt()).abs() / p.sqrt() < 1.0e-13);
            assert!((ln_f64(p) - p.ln()).abs() < 1.0e-13);
            let at = math::atan2_f64(x, p - 2.0);
            assert!((at - x.atan2(p - 2.0)).abs() < 1.0e-13, "atan2 mismatch");
        }
    }

    #[test]
    fn jacobi_and_matrix_roots_conserve_spectral_identity() {
        let clones = canonical_bell_clones();
        let sigma = clones[0].mul_f64(0.6).add(&clones[3].mul_f64(0.4)).normalize_density();
        let sr = math::mat_sqrt_psd(&sigma);
        let rec = sr.mul(&sr);
        let diff = sigma.sub(&rec);
        for i in 0..4 {
            for j in 0..4 {
                assert!(diff.m[i][j].abs() < 1.0e-12);
            }
        }
        let inv = math::mat_inv_sqrt_psd(&sigma, EPS_RANK);
        let eye = sr.mul(&inv).sub(&Mat4C::identity());
        for i in 0..4 {
            for j in 0..4 {
                assert!(eye.m[i][j].abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn sandwich_cycle_preserves_all_conservation_invariants() {
        let mut a = [0.0; SLOTS];
        let mut b = [0.0; SLOTS];
        for i in 0..SLOTS {
            a[i] = 1.0 + 0.2 * (i as f64);
            b[i] = if i % 3 == 0 { 4.0 } else { 0.5 };
        }
        let mut st = SandwichState::new(42);
        for _ in 0..3 {
            st.apply_perception(&a, &b, false);
            st.apply_qit_top(true);
            st.apply_info_theory();
            st.apply_immune(false);
            st.apply_cognition();
            st.apply_chemistry();
            st.apply_mechanics();
            st.apply_thermo();
            st.apply_chaos_logistic();
            st.apply_chaos_rotor();
            st.apply_qit_bottom(true, true);
        }
        st.validate().unwrap();
        assert!(st.max_trace_err <= 1.0e-12);
        assert!(st.max_herm_err <= 1.0e-12);
        assert!(st.max_kraus_err <= 1.0e-12);
        assert!(st.max_chem_err <= 1.0e-12);
        assert!(st.max_simplex_err <= 1.0e-12);
        assert!(st.min_eig_seen >= -1.0e-10);
    }
}
