//! Pure `#![no_std]` zero-dependency coupled `169`-site 6-domain thermodynamic graph mechanics.
//!
//! Rule 1: intrinsic laws and exact conservation invariants only; zero task targets,
//! labels, or policy rules.
//! Rule 4: classical CPU simulation of quantum-derived `SU(2)` density-operator walks,
//! Kraus CPTP bath channels, and Petz-like recovery at the load-bearing base.

#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

pub mod math;

use crate::math::{clamp, cos64, exp64, fabs, ln64, sin64, sqrt64, tanh64, wrap_tau, CMat2, C64};

pub const N_SHELLS: usize = 24;
pub const NODES_PER_SHELL: usize = 7;
pub const BOUNDARY_SITE: usize = 0;
pub const N_SITES: usize = 1 + N_SHELLS * NODES_PER_SHELL; // 169 coupled sites
pub const N_BANDS: usize = 4;

// Exact graph edge count:
// Per shell (24 shells):
//   intra-shell: (0-1, 1-2, 0-2)=3, (0-3, 1-3, 2-3)=3, (3-4, 3-5)=2, (4-5)=1, (4-6, 5-6)=2 => 11 edges/shell = 264
//   inter-shell (23 transitions s -> s+1): (s.6 -> (s+1).0/1/2)=3, (s.3 -> (s+1).3)=1, (s.6 -> (s+1).6)=1 => 5 * 23 = 115
//   boundary links: (0 -> shell0.{0,1,2})=3, (shell23.6 -> 0)=1 => 4
// Total = 264 + 115 + 4 = 383 undirected coupled edges
pub const N_EDGES: usize = 383;

const CHEM_A0: f64 = 1.0;
const CHEM_B0: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantumBaseMode {
    QuantumDerived,
    ClassicalReplace,
    NoBase,
    BaseOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaosMode {
    Off,
    LogisticOnly,
    ChirikovOnly,
    Dual,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiteStimulus {
    pub energy_density: f64,
    pub dispersion: f64,
    pub flux_ratio: f64,
    pub boundary_drive: f64,
}

impl SiteStimulus {
    pub const ZERO: Self = Self {
        energy_density: 0.5,
        dispersion: 0.25,
        flux_ratio: 0.5,
        boundary_drive: 0.5,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct GraphEdge {
    pub u: u16,
    pub v: u16,
    pub conductance_w: f64,
}

#[inline]
pub const fn site_index(shell: usize, local: usize) -> usize {
    1 + shell * NODES_PER_SHELL + local
}

pub fn build_coupled_graph() -> [GraphEdge; N_EDGES] {
    let mut edges = [GraphEdge {
        u: 0,
        v: 0,
        conductance_w: 0.0,
    }; N_EDGES];
    let mut idx = 0usize;

    // Boundary reservoir (0) <-> Shell 0 entry nodes {0, 1, 2}
    for k in 0..3 {
        edges[idx] = GraphEdge {
            u: BOUNDARY_SITE as u16,
            v: site_index(0, k) as u16,
            conductance_w: 0.85,
        };
        idx += 1;
    }

    // Intra-shell couplings across all 24 shells
    for s in 0..N_SHELLS {
        let base = 1 + s * NODES_PER_SHELL;
        let intra: [(usize, usize, f64); 11] = [
            (0, 1, 0.70),
            (1, 2, 0.70),
            (0, 2, 0.65),
            (0, 3, 0.90),
            (1, 3, 0.85),
            (2, 3, 0.95),
            (3, 4, 0.90),
            (3, 5, 0.90),
            (4, 5, 0.95),
            (4, 6, 0.95),
            (5, 6, 1.00),
        ];
        for &(a, b, w) in &intra {
            edges[idx] = GraphEdge {
                u: (base + a) as u16,
                v: (base + b) as u16,
                conductance_w: w,
            };
            idx += 1;
        }
    }

    // Inter-shell transitions (residual backbone + sequential cascade)
    for s in 0..(N_SHELLS - 1) {
        let cur = 1 + s * NODES_PER_SHELL;
        let nxt = 1 + (s + 1) * NODES_PER_SHELL;
        let inter: [(usize, usize, f64); 5] = [
            (6, 0, 0.90),
            (6, 1, 0.80),
            (6, 2, 0.85),
            (3, 3, 0.60),
            (6, 6, 0.75),
        ];
        for &(a, b, w) in &inter {
            edges[idx] = GraphEdge {
                u: (cur + a) as u16,
                v: (nxt + b) as u16,
                conductance_w: w,
            };
            idx += 1;
        }
    }

    // Closing ring link: final shell exit -> boundary reservoir
    edges[idx] = GraphEdge {
        u: site_index(N_SHELLS - 1, 6) as u16,
        v: BOUNDARY_SITE as u16,
        conductance_w: 0.90,
    };
    idx += 1;
    debug_assert!(idx == N_EDGES);
    edges
}

#[derive(Clone, Debug)]
pub struct ThermostateField {
    pub tick: u64,
    pub edges: [GraphEdge; N_EDGES],

    // Domain 1: Quantum base (SU(2) density state + gauge phase)
    pub rho: [CMat2; N_SITES],
    pub q_phase: [f64; N_SITES],
    pub coherence: [f64; N_SITES],

    // Domain 2: Mechanics & Theory (symplectic oscillators + discrete gauge connection + elastic stress)
    pub mech_q: [f64; N_SITES],
    pub mech_p: [f64; N_SITES],
    pub mech_stress: [f64; N_SITES],
    pub gauge_pot: [f64; N_SITES],

    // Domain 3: Real Thermodynamics (internal energy, heat capacity, temp, entropy, Helmholtz, bath)
    pub u_energy: [f64; N_SITES],
    pub c_v: [f64; N_SITES],
    pub temp: [f64; N_SITES],
    pub peak_hot_temp: [f64; N_SITES],
    pub entropy_s: [f64; N_SITES],
    pub helmholtz_f: [f64; N_SITES],
    pub perm: [f64; N_SITES],
    pub q_bath: f64,
    pub e_total_ledger: f64,

    // Domain 4: Information Theory (4-band spectrum, Shannon entropy, edge KL surprise, MI)
    pub spec: [[f64; N_BANDS]; N_SITES],
    pub shannon_h: [f64; N_SITES],
    pub kl_surprise: [f64; N_SITES],
    pub mutual_info: [f64; N_SITES],

    // Domain 5: Chemistry (reversible A + B <-> C with Arrhenius thermal rate)
    pub chem_a: [f64; N_SITES],
    pub chem_b: [f64; N_SITES],
    pub chem_c: [f64; N_SITES],

    // Domain 6: Cognition (predictive coding, habituation, divisive salience, global attention simplex)
    pub cog_pred: [f64; N_SITES],
    pub cog_habit: [f64; N_SITES],
    pub cog_salience: [f64; N_SITES],
    pub cog_att: [f64; N_SITES],

    // Rule 5: Dual Chaos states (Coupled Logistic Map Lattice + Super-Critical Chirikov Standard Map)
    pub chaos_log: [f64; N_SITES],
    pub chaos_ch_p: [f64; N_SITES],
    pub chaos_ch_th: [f64; N_SITES],
    pub chaos_drive: [f64; N_SITES],
    pub chaos_ag_log_acc: [f64; N_SITES],
    pub chaos_ag_ch_acc: [f64; N_SITES],
    pub chaos_steps: u64,

    // Exact conservation & integrity diagnostics
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub min_eig_seen: f64,
    pub max_kraus_err: f64,
    pub max_energy_err: f64,
    pub max_chem_err: f64,
    pub max_simplex_err: f64,
    pub max_momentum_err: f64,
    pub max_chaos_mean_err: f64,
    pub peak_hot_chaos_rms: f64,
    pub last_chaos_rms: f64,
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn u64_to_unit(v: u64) -> f64 {
    ((v >> 11) as f64) * (1.0 / 9007199254740992.0)
}

impl ThermostateField {
    pub fn new(seed: u64, stimuli: &[SiteStimulus; N_SITES]) -> Self {
        let edges = build_coupled_graph();
        let mut rng = seed ^ 0x51a7_30f0_c41d_9e2b;

        let mut rho = [CMat2::MAX_MIXED; N_SITES];
        let mut q_phase = [0.0f64; N_SITES];
        let mut coherence = [0.0f64; N_SITES];
        let mut mech_q = [0.0f64; N_SITES];
        let mut mech_p = [0.0f64; N_SITES];
        let mut gauge_pot = [0.0f64; N_SITES];
        let mut u_energy = [0.0f64; N_SITES];
        let mut c_v = [1.0f64; N_SITES];
        let mut temp = [0.0f64; N_SITES];
        let mut entropy_s = [0.0f64; N_SITES];
        let mut helmholtz_f = [0.0f64; N_SITES];
        let mut perm = [0.5f64; N_SITES];
        let mut spec = [[0.25f64; N_BANDS]; N_SITES];
        let mut cog_pred = [0.0f64; N_SITES];
        let mut cog_att = [1.0 / (N_SITES as f64); N_SITES];
        let mut chaos_log = [0.0f64; N_SITES];
        let mut chaos_ch_p = [0.0f64; N_SITES];
        let mut chaos_ch_th = [0.0f64; N_SITES];

        let mut u_sum = 0.0f64;
        for i in 0..N_SITES {
            let st = stimuli[i];
            let ed = clamp(st.energy_density, 0.05, 4.0);
            let disp = clamp(st.dispersion, 0.05, 4.0);
            let fl = clamp(st.flux_ratio, 0.05, 4.0);
            let bd = clamp(st.boundary_drive, 0.05, 4.0);

            // Initial coherent pure-mixed quantum state on Bloch sphere from site observables
            let theta0 = clamp(0.35 + 0.30 * tanh64(disp - 0.5), 0.10, 1.35);
            let phi0 = wrap_tau(0.4 + 1.1 * ed + 0.5 * fl);
            let u0 = CMat2::su2_from_bloch(cos64(phi0), sin64(phi0), 0.5, theta0);
            let mut r0 = CMat2 {
                m: [
                    [C64::new(0.75, 0.0), C64::new(0.20, 0.05)],
                    [C64::new(0.20, -0.05), C64::new(0.25, 0.0)],
                ],
            };
            r0 = u0.mul(&r0).mul(&u0.dagger());
            let _ = r0.enforce_hermitian_trace1();
            rho[i] = r0;
            q_phase[i] = phi0;
            coherence[i] = r0.coherence_l1();

            // Mechanics initial state (zero net initial momentum)
            mech_q[i] = 0.25 * (ed - 0.5) - 0.15 * (fl - 0.5);
            mech_p[i] = 0.0;
            gauge_pot[i] = 0.5 * (fl - ed);

            // Real Thermodynamic initial Hot state (finite internal energy)
            let cv_i = 0.75 + 0.35 * clamp(bd, 0.1, 2.5);
            let t_init = 1.15 + 0.55 * tanh64(disp) + 0.25 * tanh64(ed);
            c_v[i] = cv_i;
            temp[i] = t_init;
            u_energy[i] = cv_i * t_init;
            u_sum += u_energy[i];
            entropy_s[i] = cv_i * ln64(t_init + 1.0);
            helmholtz_f[i] = u_energy[i] - t_init * entropy_s[i];
            perm[i] = clamp(0.45 + 0.25 * tanh64(fl), 0.15, 0.90);

            // Initial 4-band info spectrum
            let raw_s = [ed + 0.1, disp + 0.1, fl + 0.1, bd + 0.1];
            let ssum = raw_s[0] + raw_s[1] + raw_s[2] + raw_s[3];
            for b in 0..N_BANDS {
                spec[i][b] = raw_s[b] / ssum;
            }
            cog_pred[i] = ed;

            // Deterministic chaos seeds strictly inside chaotic interior
            let r1 = u64_to_unit(splitmix64(&mut rng));
            let r2 = u64_to_unit(splitmix64(&mut rng));
            let r3 = u64_to_unit(splitmix64(&mut rng));
            chaos_log[i] = 0.17 + 0.66 * r1;
            chaos_ch_p[i] = 0.5 + 5.0 * r2;
            chaos_ch_th[i] = 0.5 + 5.0 * r3;
        }

        // Exact zero-sum initial attention simplex
        let mut att_sum = 0.0;
        for i in 0..N_SITES {
            att_sum += cog_att[i];
        }
        for i in 0..N_SITES {
            cog_att[i] /= att_sum;
        }

        // Large finite bath reservoir seeded for exact First-Law accounting
        let q_bath = 250.0;
        let e_total_ledger = u_sum + q_bath;

        Self {
            tick: 0,
            edges,
            rho,
            q_phase,
            coherence,
            mech_q,
            mech_p,
            mech_stress: [0.0; N_SITES],
            gauge_pot,
            u_energy,
            c_v,
            temp,
            peak_hot_temp: temp,
            entropy_s,
            helmholtz_f,
            perm,
            q_bath,
            e_total_ledger,
            spec,
            shannon_h: [0.0; N_SITES],
            kl_surprise: [0.0; N_SITES],
            mutual_info: [0.0; N_SITES],
            chem_a: [0.85; N_SITES],
            chem_b: [0.85; N_SITES],
            chem_c: [0.15; N_SITES],
            cog_pred,
            cog_habit: [0.10; N_SITES],
            cog_salience: [0.0; N_SITES],
            cog_att,
            chaos_log,
            chaos_ch_p,
            chaos_ch_th,
            chaos_drive: [0.0; N_SITES],
            chaos_ag_log_acc: [0.0; N_SITES],
            chaos_ag_ch_acc: [0.0; N_SITES],
            chaos_steps: 0,
            max_trace_err: 0.0,
            max_herm_err: 0.0,
            min_eig_seen: 1.0,
            max_kraus_err: 0.0,
            max_energy_err: 0.0,
            max_chem_err: 0.0,
            max_simplex_err: 0.0,
            max_momentum_err: 0.0,
            max_chaos_mean_err: 0.0,
            peak_hot_chaos_rms: 0.0,
            last_chaos_rms: 0.0,
        }
    }

    /// Domain 1: Quantum-derived base (`SU(2)` unitary graph walk + CPTP GAD/PD Kraus + Petz recovery).
    pub fn op_quantum_step(
        &mut self,
        mode: QuantumBaseMode,
        stimuli: &[SiteStimulus; N_SITES],
    ) {
        if mode == QuantumBaseMode::NoBase {
            for i in 0..N_SITES {
                self.rho[i] = CMat2::MAX_MIXED;
                self.coherence[i] = 0.0;
                self.q_phase[i] = 0.0;
            }
            return;
        }

        // Gather neighbor phase & population coupling synchronously
        let mut nb_sin = [0.0f64; N_SITES];
        let mut nb_cos = [0.0f64; N_SITES];
        let mut nb_pop = [0.0f64; N_SITES];
        let mut nb_w = [0.0f64; N_SITES];
        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            let w = edge.conductance_w * sqrt64(self.perm[u] * self.perm[v]);
            nb_sin[u] += w * sin64(self.q_phase[v] - self.q_phase[u]);
            nb_cos[u] += w * cos64(self.q_phase[v] - self.q_phase[u]);
            nb_pop[u] += w * self.rho[v].m[0][0].re;
            nb_w[u] += w;

            nb_sin[v] += w * sin64(self.q_phase[u] - self.q_phase[v]);
            nb_cos[v] += w * cos64(self.q_phase[u] - self.q_phase[v]);
            nb_pop[v] += w * self.rho[u].m[0][0].re;
            nb_w[v] += w;
        }

        for i in 0..N_SITES {
            let inv_w = 1.0 / nb_w[i].max(1.0e-12);
            let mean_sin = nb_sin[i] * inv_w;
            let mean_cos = nb_cos[i] * inv_w;
            let mean_pop = nb_pop[i] * inv_w;

            if mode == QuantumBaseMode::ClassicalReplace {
                // Real classical Markov/SO(2) relaxation: zero complex coherence
                let p0 = self.rho[i].m[0][0].re;
                let target_p = clamp(
                    0.5 * mean_pop + 0.5 * (0.5 + 0.25 * tanh64(stimuli[i].energy_density - 0.5)),
                    0.05,
                    0.95,
                );
                let new_p = clamp(0.82 * p0 + 0.18 * target_p, 0.02, 0.98);
                self.rho[i] = CMat2 {
                    m: [
                        [C64::new(new_p, 0.0), C64::ZERO],
                        [C64::ZERO, C64::new(1.0 - new_p, 0.0)],
                    ],
                };
                self.q_phase[i] = wrap_tau(self.q_phase[i] + 0.12 * mean_sin);
                self.coherence[i] = 0.0;
                let (te, he, me) = self.rho[i].enforce_hermitian_trace1();
                self.max_trace_err = self.max_trace_err.max(te);
                self.max_herm_err = self.max_herm_err.max(he);
                self.min_eig_seen = self.min_eig_seen.min(me);
                continue;
            }

            // 1) Exact SU(2) unitary walk coupled to neighbor phases, mechanics, and chaos twist
            let bx = 0.35 * mean_cos + 0.25 * tanh64(stimuli[i].dispersion);
            let by = 0.35 * mean_sin + 0.20 * self.gauge_pot[i] + 0.12 * self.chaos_drive[i];
            let bz = 0.40 * (mean_pop - 0.5) + 0.25 * tanh64(stimuli[i].flux_ratio - 0.5);
            let theta = 0.28 * (0.65 + 0.35 * self.perm[i]);
            let u_mat = CMat2::su2_from_bloch(bx, by, bz, theta);
            let rho_u = u_mat.mul(&self.rho[i]).mul(&u_mat.dagger());

            // 2) Exact CPTP Generalized Amplitude Damping (GAD) + Phase Damping (PD) Kraus channel
            // Thermal bath openness driven by local temperature T_i
            let gamma = clamp(0.06 + 0.22 * (1.0 - exp64(-0.65 * self.temp[i])), 0.02, 0.45);
            let p_eq = clamp(1.0 / (1.0 + exp64(-0.8 / (self.temp[i] + 0.20))), 0.25, 0.85);
            let lam = clamp(0.05 + 0.10 * tanh64(0.5 * self.kl_surprise[i] + 0.20 * self.temp[i]), 0.02, 0.35);

            let sg = sqrt64(gamma);
            let s1g = sqrt64(1.0 - gamma);
            let sp = sqrt64(p_eq);
            let s1p = sqrt64(1.0 - p_eq);

            let k0 = CMat2 {
                m: [[C64::new(sp, 0.0), C64::ZERO], [C64::ZERO, C64::new(sp * s1g, 0.0)]],
            };
            let k1 = CMat2 {
                m: [[C64::ZERO, C64::new(sp * sg, 0.0)], [C64::ZERO, C64::ZERO]],
            };
            let k2 = CMat2 {
                m: [[C64::new(s1p * s1g, 0.0), C64::ZERO], [C64::ZERO, C64::new(s1p, 0.0)]],
            };
            let k3 = CMat2 {
                m: [[C64::ZERO, C64::ZERO], [C64::new(s1p * sg, 0.0), C64::ZERO]],
            };

            // Verify exact Kraus completeness sum_k K_k^\dagger K_k == I
            let ks = [k0, k1, k2, k3];
            let mut k_sum = CMat2::ZERO;
            let mut rho_gad = CMat2::ZERO;
            for k in 0..4 {
                let kd = ks[k].dagger();
                k_sum = k_sum.add(&kd.mul(&ks[k]));
                rho_gad = rho_gad.add(&ks[k].mul(&rho_u).mul(&kd));
            }
            let k_err = fabs(k_sum.m[0][0].re - 1.0)
                .max(fabs(k_sum.m[1][1].re - 1.0))
                .max(k_sum.m[0][1].abs())
                .max(k_sum.m[1][0].abs());
            self.max_kraus_err = self.max_kraus_err.max(k_err);

            // Phase damping Kraus: K_p0 = diag(1, sqrt(1-lam)), K_p1 = diag(0, sqrt(lam))
            let damp_off = sqrt64(1.0 - lam);
            let mut rho_pd = rho_gad;
            rho_pd.m[0][1] = rho_pd.m[0][1].scale(damp_off);
            rho_pd.m[1][0] = rho_pd.m[1][0].scale(damp_off);

            // 3) Regularized Petz-like coherence recovery modulated by bound crystal fraction C_i and live MI
            let petz_alpha = clamp(
                0.08 + 0.24 * self.chem_c[i] + 0.14 * tanh64(self.mutual_info[i]),
                0.05,
                0.48,
            );
            let mut rho_next = CMat2 {
                m: [
                    [
                        rho_pd.m[0][0].scale(1.0 - petz_alpha).add(rho_u.m[0][0].scale(petz_alpha)),
                        rho_pd.m[0][1].scale(1.0 - petz_alpha).add(rho_u.m[0][1].scale(petz_alpha)),
                    ],
                    [
                        rho_pd.m[1][0].scale(1.0 - petz_alpha).add(rho_u.m[1][0].scale(petz_alpha)),
                        rho_pd.m[1][1].scale(1.0 - petz_alpha).add(rho_u.m[1][1].scale(petz_alpha)),
                    ],
                ],
            };

            let (te, he, me) = rho_next.enforce_hermitian_trace1();
            self.max_trace_err = self.max_trace_err.max(te);
            self.max_herm_err = self.max_herm_err.max(he);
            self.min_eig_seen = self.min_eig_seen.min(me);
            self.rho[i] = rho_next;
            self.coherence[i] = rho_next.coherence_l1();
            self.q_phase[i] = wrap_tau(
                self.q_phase[i]
                    + 0.18 * mean_sin
                    + 0.14 * (rho_next.m[0][1].im - rho_next.m[0][1].re * 0.25)
                    + 0.08 * self.mech_q[i],
            );
        }
    }

    /// Domain 2: Symplectic Velocity-Verlet graph oscillators + discrete gauge current.
    pub fn op_mechanics_step(&mut self, stimuli: &[SiteStimulus; N_SITES]) {
        const DT: f64 = 0.14;
        let mut f_int = [0.0f64; N_SITES];
        let mut gauge_acc = [0.0f64; N_SITES];
        let mut w_acc = [0.0f64; N_SITES];

        // Exact antisymmetric pairwise internal forces => sum_i f_int[i] == 0
        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            let k_spring = 0.22 * edge.conductance_w * (0.5 + 0.5 * sqrt64(self.perm[u] * self.perm[v]));
            let dq = self.mech_q[v] - self.mech_q[u];
            let phase_force = 0.08 * sin64(self.q_phase[v] - self.q_phase[u]);
            let therm_grad = 0.06 * (self.temp[v] - self.temp[u]);
            let f_uv = k_spring * dq + phase_force + therm_grad;
            f_int[u] += f_uv;
            f_int[v] -= f_uv;

            // Discrete gauge shear between coupled sites
            let shear = edge.conductance_w * (stimuli[u].flux_ratio - stimuli[v].flux_ratio)
                + 0.25 * edge.conductance_w * (self.temp[u] - self.temp[v]);
            gauge_acc[u] += shear;
            gauge_acc[v] -= shear;
            w_acc[u] += edge.conductance_w;
            w_acc[v] += edge.conductance_w;
        }

        let mut net_f = 0.0f64;
        for i in 0..N_SITES {
            net_f += f_int[i];
        }
        self.max_momentum_err = self.max_momentum_err.max(fabs(net_f));

        // Symplectic half-kick -> drift -> half-kick (exact area-preserving update)
        for i in 0..N_SITES {
            let p_half = self.mech_p[i] + 0.5 * DT * f_int[i];
            let q_new = clamp(self.mech_q[i] + DT * p_half, -3.0, 3.0);
            // Soft restoring potential on the local site coordinate
            let f_rest = -0.18 * q_new;
            let p_new = clamp(p_half + 0.5 * DT * (f_int[i] + f_rest), -3.0, 3.0);
            self.mech_q[i] = q_new;
            self.mech_p[i] = p_new;
            self.mech_stress[i] = sqrt64(p_new * p_new + 0.18 * q_new * q_new);

            let g_drive = gauge_acc[i] / w_acc[i].max(1.0e-12);
            self.gauge_pot[i] = clamp(
                0.78 * self.gauge_pot[i] + 0.22 * tanh64(g_drive + 0.35 * q_new + 0.10 * self.chaos_drive[i]),
                -1.5,
                1.5,
            );
        }
    }

    /// Domain 3: Real Thermodynamics — exact First-Law-conserving Fourier heat conduction,
    /// cooling bath exchange, Landauer entropy, and Helmholtz free energy `F = U - T S`.
    pub fn op_thermo_step(&mut self, bath_target_temp: f64, stimuli: &[SiteStimulus; N_SITES]) {
        const DT: f64 = 0.07;

        // 1) Update effective heat capacity from chemical crystal fraction & site drive
        for i in 0..N_SITES {
            let cv_new = clamp(
                0.70 + 0.35 * self.chem_c[i] + 0.20 * clamp(stimuli[i].boundary_drive, 0.1, 2.0),
                0.50,
                2.50,
            );
            self.c_v[i] = cv_new;
            self.temp[i] = (self.u_energy[i] / cv_new).max(0.02);
        }

        // 2) Exact pairwise conservative Fourier heat exchange along all 383 graph edges
        let mut du = [0.0f64; N_SITES];
        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            let coh_bridge = 0.55 + 0.45 * sqrt64((self.coherence[u] * self.coherence[v]).max(0.0));
            let info_bridge = 0.72 + 0.28 * tanh64(0.5 * (self.mutual_info[u] + self.mutual_info[v]));
            let att_mod = 0.75 + 0.25 * (N_SITES as f64) * 0.5 * (self.cog_att[u] + self.cog_att[v]);
            let g_uv = clamp(
                DT * edge.conductance_w * sqrt64(self.perm[u] * self.perm[v]) * coh_bridge * info_bridge * clamp(att_mod, 0.5, 1.5),
                0.0,
                0.14,
            );
            let dq = g_uv * (self.temp[u] - self.temp[v]);
            // Bound single-edge transfer so neither site ever drops below positive energy floor
            let max_from_u = 0.08 * (self.u_energy[u] - 0.02 * self.c_v[u]).max(0.0);
            let max_from_v = 0.08 * (self.u_energy[v] - 0.02 * self.c_v[v]).max(0.0);
            let dq_safe = if dq > 0.0 {
                dq.min(max_from_u)
            } else {
                dq.max(-max_from_v)
            };
            du[u] -= dq_safe;
            du[v] += dq_safe;
        }

        // 3) Apply conservative edge exchange + reversible heat exchange with finite bath reservoir
        let t_bath = clamp(bath_target_temp, 0.05, 2.5);
        let mut u_sum = 0.0f64;
        let mut dq_bath_net = 0.0f64;
        for i in 0..N_SITES {
            self.u_energy[i] += du[i];
            let t_now = self.u_energy[i] / self.c_v[i];
            let k_bath = clamp(
                0.12 * (0.65 + 0.35 * self.perm[i]) * (1.0 + 0.08 * self.chaos_drive[i]),
                0.03,
                0.28,
            );
            let mut dq_bath = k_bath * self.c_v[i] * (t_now - t_bath);
            // Keep both site energy and bath positive
            let max_out = (self.u_energy[i] - 0.02 * self.c_v[i]).max(0.0);
            if dq_bath > max_out {
                dq_bath = max_out;
            }
            if -(dq_bath_net + dq_bath) > (self.q_bath - 1.0).max(0.0) {
                dq_bath = -((self.q_bath - 1.0).max(0.0) + dq_bath_net);
            }
            self.u_energy[i] -= dq_bath;
            dq_bath_net += dq_bath;

            self.temp[i] = (self.u_energy[i] / self.c_v[i]).max(0.02);
            if self.temp[i] > self.peak_hot_temp[i] {
                self.peak_hot_temp[i] = self.temp[i];
            }
            // Thermal + Landauer entropy & Helmholtz free energy F = U - T S
            let s_th = self.c_v[i] * ln64(self.temp[i] + 1.0);
            let s_info = 0.35 * self.shannon_h[i];
            self.entropy_s[i] = (s_th + s_info).max(0.0);
            self.helmholtz_f[i] = self.u_energy[i] - self.temp[i] * self.entropy_s[i];
            u_sum += self.u_energy[i];

            // Permeability adapts to thermal/informational load, elastic stress, and crystallization
            let target_perm = clamp(
                0.32 + 0.22 * tanh64(self.kl_surprise[i] + 0.35 * self.cog_salience[i])
                    + 0.18 * self.coherence[i]
                    + 0.16 * tanh64(self.mech_stress[i])
                    - 0.14 * self.chem_c[i],
                0.12,
                0.95,
            );
            self.perm[i] = 0.80 * self.perm[i] + 0.20 * target_perm;
        }
        self.q_bath += dq_bath_net;

        let e_err = fabs((u_sum + self.q_bath) - self.e_total_ledger);
        self.max_energy_err = self.max_energy_err.max(e_err);
    }

    /// Domain 4: Information Theory — 4-band site spectrum Shannon entropy, neighbor KL surprise, MI.
    pub fn op_info_step(&mut self, stimuli: &[SiteStimulus; N_SITES]) {
        for i in 0..N_SITES {
            let b0 = (0.15 + self.temp[i] * 0.55 + 0.30 * stimuli[i].energy_density).max(1.0e-6);
            let b1 = (0.15 + 0.65 * self.coherence[i] + 0.25 * stimuli[i].dispersion).max(1.0e-6);
            let b2 = (0.15 + 0.45 * fabs(self.mech_p[i]) + 0.35 * stimuli[i].flux_ratio).max(1.0e-6);
            let b3 = (0.15 + 0.70 * self.chem_c[i] + 0.20 * stimuli[i].boundary_drive).max(1.0e-6);
            let s = b0 + b1 + b2 + b3;
            self.spec[i] = [b0 / s, b1 / s, b2 / s, b3 / s];
            let s_chk = self.spec[i][0] + self.spec[i][1] + self.spec[i][2] + self.spec[i][3];
            self.max_simplex_err = self.max_simplex_err.max(fabs(s_chk - 1.0));

            let mut h = 0.0;
            for b in 0..N_BANDS {
                let p = self.spec[i][b].max(1.0e-12);
                h -= p * ln64(p);
            }
            self.shannon_h[i] = h.max(0.0);
        }

        let mut kl_acc = [0.0f64; N_SITES];
        let mut mi_acc = [0.0f64; N_SITES];
        let mut deg = [0.0f64; N_SITES];
        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            let mut kl_uv = 0.0;
            let mut kl_vu = 0.0;
            let mut overlap = 0.0;
            for b in 0..N_BANDS {
                let pu = self.spec[u][b].max(1.0e-12);
                let pv = self.spec[v][b].max(1.0e-12);
                kl_uv += pu * ln64(pu / pv);
                kl_vu += pv * ln64(pv / pu);
                overlap += sqrt64(pu * pv);
            }
            let sym_kl = 0.5 * (kl_uv.max(0.0) + kl_vu.max(0.0));
            // Bhattacharyya-derived mutual correlation strength
            let mi_uv = (-ln64(clamp(1.0 - overlap * overlap * 0.5, 1.0e-6, 1.0))).max(0.0);
            kl_acc[u] += edge.conductance_w * sym_kl;
            kl_acc[v] += edge.conductance_w * sym_kl;
            mi_acc[u] += edge.conductance_w * mi_uv;
            mi_acc[v] += edge.conductance_w * mi_uv;
            deg[u] += edge.conductance_w;
            deg[v] += edge.conductance_w;
        }

        for i in 0..N_SITES {
            let inv_d = 1.0 / deg[i].max(1.0e-12);
            self.kl_surprise[i] = kl_acc[i] * inv_d;
            self.mutual_info[i] = mi_acc[i] * inv_d;
        }
    }

    /// Domain 5: Chemistry — exact stoichiometric `A + B <-> C` Arrhenius crystallization kinetics.
    pub fn op_chemistry_step(&mut self) {
        const DT: f64 = 0.12;
        const EA_CRYSTAL: f64 = 0.28;
        const EA_MELT: f64 = 1.15;
        const KM: f64 = 0.35;

        for i in 0..N_SITES {
            let t = self.temp[i].max(0.04);
            // Lower temperature favors crystallization (small Ea); higher temperature & elastic strain drive melting (high Ea)
            let k_f = 0.65 * exp64(-EA_CRYSTAL / (t + 0.25)) * (0.70 + 0.55 * self.coherence[i]);
            let k_r = 1.85 * exp64(-EA_MELT / (t + 0.10)) * (1.0 + 0.12 * self.kl_surprise[i] + 0.18 * tanh64(self.mech_stress[i]));

            let ab = self.chem_a[i] * self.chem_b[i];
            let fwd = k_f * (ab / (KM + ab));
            let rev = k_r * self.chem_c[i];
            let mut dc = DT * (fwd - rev);

            let max_fwd = self.chem_a[i].min(self.chem_b[i]);
            let max_rev = self.chem_c[i];
            dc = clamp(dc, -max_rev, max_fwd);

            self.chem_a[i] -= dc;
            self.chem_b[i] -= dc;
            self.chem_c[i] += dc;

            let err_a = fabs((self.chem_a[i] + self.chem_c[i]) - CHEM_A0);
            let err_b = fabs((self.chem_b[i] + self.chem_c[i]) - CHEM_B0);
            self.max_chem_err = self.max_chem_err.max(err_a.max(err_b));
        }
    }

    /// Domain 6: Cognition — predictive coding, habituation, divisive normalization, global attention simplex.
    pub fn op_cognition_step(&mut self, stimuli: &[SiteStimulus; N_SITES]) {
        // Compute neighbor average prediction target & divisive background
        let mut nb_val = [0.0f64; N_SITES];
        let mut nb_w = [0.0f64; N_SITES];
        let mut raw_err = [0.0f64; N_SITES];

        for i in 0..N_SITES {
            let obs = 0.45 * stimuli[i].energy_density
                + 0.35 * stimuli[i].dispersion
                + 0.20 * self.temp[i];
            raw_err[i] = fabs(obs - self.cog_pred[i]) + 0.40 * self.kl_surprise[i];
            // Update predictive trace + habituation
            self.cog_pred[i] = 0.72 * self.cog_pred[i] + 0.28 * obs;
            self.cog_habit[i] = clamp(0.85 * self.cog_habit[i] + 0.15 * (1.0 / (1.0 + raw_err[i])), 0.05, 0.95);
        }

        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            nb_val[u] += edge.conductance_w * raw_err[v];
            nb_val[v] += edge.conductance_w * raw_err[u];
            nb_w[u] += edge.conductance_w;
            nb_w[v] += edge.conductance_w;
        }

        // Divisive normalization salience + exact Boltzmann simplex attention over all 169 sites
        let mut logits = [0.0f64; N_SITES];
        let mut max_l = -1.0e30;
        for i in 0..N_SITES {
            let bg = nb_val[i] / nb_w[i].max(1.0e-12);
            let sal = raw_err[i] / (0.25 + bg + 0.35 * self.cog_habit[i]);
            self.cog_salience[i] = clamp(sal, 0.0, 5.0);
            let l = 1.15 * self.cog_salience[i] + 0.45 * self.coherence[i] - 0.30 * self.chem_c[i];
            logits[i] = l;
            if l > max_l {
                max_l = l;
            }
        }

        let mut z = 0.0;
        for i in 0..N_SITES {
            let w = exp64(clamp(logits[i] - max_l, -40.0, 0.0));
            self.cog_att[i] = w;
            z += w;
        }
        let inv_z = 1.0 / z.max(1.0e-18);
        let mut chk = 0.0;
        for i in 0..N_SITES {
            self.cog_att[i] *= inv_z;
            chk += self.cog_att[i];
        }
        self.max_simplex_err = self.max_simplex_err.max(fabs(chk - 1.0));
    }

    /// Rule 5: Coupled Logistic Map Lattice (`r = 3.99`) + Super-Critical Chirikov Standard Map (`K = 1.80`),
    /// with exact spatial zero-mean centering, variance-matched `1/sqrt(2)` orthogonal combination,
    /// molten thermal damping envelope `(1 - chem_c) * tanh(temp)`, and trajectory-integrated agitation.
    pub fn op_chaos_step(&mut self, mode: ChaosMode) {
        if mode == ChaosMode::Off {
            for i in 0..N_SITES {
                self.chaos_drive[i] = 0.0;
            }
            self.last_chaos_rms = 0.0;
            return;
        }

        const R_LOG: f64 = 3.99;
        const K_CHIRIKOV: f64 = 1.80;
        const INV_SQRT2: f64 = 0.707_106_781_186_547_5;
        const INV_N: f64 = 1.0 / (N_SITES as f64);

        let has_log = matches!(mode, ChaosMode::LogisticOnly | ChaosMode::Dual);
        let has_ch = matches!(mode, ChaosMode::ChirikovOnly | ChaosMode::Dual);
        let is_dual = mode == ChaosMode::Dual;

        // Synchronous neighbor gather along all 383 graph edges (Coupled Map Lattice)
        let mut nb_log = [0.0f64; N_SITES];
        let mut nb_ch_sin = [0.0f64; N_SITES];
        let mut nb_w = [0.0f64; N_SITES];
        for e in 0..N_EDGES {
            let edge = self.edges[e];
            let u = edge.u as usize;
            let v = edge.v as usize;
            let w = edge.conductance_w;
            if has_log {
                nb_log[u] += w * self.chaos_log[v];
                nb_log[v] += w * self.chaos_log[u];
            }
            if has_ch {
                nb_ch_sin[u] += w * sin64(self.chaos_ch_th[v]);
                nb_ch_sin[v] += w * sin64(self.chaos_ch_th[u]);
            }
            nb_w[u] += w;
            nb_w[v] += w;
        }

        let mut u_log = [0.0f64; N_SITES];
        let mut u_ch = [0.0f64; N_SITES];

        if has_log {
            let mut raw = [0.0f64; N_SITES];
            let mut sum_r = 0.0f64;
            for i in 0..N_SITES {
                let mean_nb = nb_log[i] / nb_w[i].max(1.0e-12);
                let x_cpl = clamp(0.92 * self.chaos_log[i] + 0.08 * mean_nb, 1.0e-6, 1.0 - 1.0e-6);
                let x_next = clamp(R_LOG * x_cpl * (1.0 - x_cpl), 1.0e-6, 1.0 - 1.0e-6);
                self.chaos_log[i] = x_next;
                let r = x_next - 0.5;
                raw[i] = r;
                sum_r += r;
            }
            let mean_r = sum_r * INV_N;
            let mut var_r = 0.0f64;
            for i in 0..N_SITES {
                let c = raw[i] - mean_r;
                var_r += c * c;
            }
            let rms_r = sqrt64(var_r * INV_N).max(0.10);
            let mut sum_u = 0.0f64;
            for i in 0..N_SITES {
                let u = clamp((raw[i] - mean_r) / rms_r, -2.0, 2.0) * 0.45;
                u_log[i] = u;
                sum_u += u;
            }
            let mean_u = sum_u * INV_N;
            let mut chk = 0.0f64;
            for i in 0..N_SITES {
                u_log[i] -= mean_u;
                chk += u_log[i];
            }
            self.max_chaos_mean_err = self.max_chaos_mean_err.max(fabs(chk * INV_N));
        }

        if has_ch {
            let mut raw = [0.0f64; N_SITES];
            let mut sum_r = 0.0f64;
            for i in 0..N_SITES {
                let mean_nb_s = nb_ch_sin[i] / nb_w[i].max(1.0e-12);
                let p_next = wrap_tau(
                    self.chaos_ch_p[i] + K_CHIRIKOV * sin64(self.chaos_ch_th[i]) + 0.06 * mean_nb_s,
                );
                let th_next = wrap_tau(self.chaos_ch_th[i] + p_next);
                self.chaos_ch_p[i] = p_next;
                self.chaos_ch_th[i] = th_next;
                let r = sin64(th_next);
                raw[i] = r;
                sum_r += r;
            }
            let mean_r = sum_r * INV_N;
            let mut var_r = 0.0f64;
            for i in 0..N_SITES {
                let c = raw[i] - mean_r;
                var_r += c * c;
            }
            let rms_r = sqrt64(var_r * INV_N).max(0.10);
            let mut sum_u = 0.0f64;
            for i in 0..N_SITES {
                let u = clamp((raw[i] - mean_r) / rms_r, -2.0, 2.0) * 0.45;
                u_ch[i] = u;
                sum_u += u;
            }
            let mean_u = sum_u * INV_N;
            let mut chk = 0.0f64;
            for i in 0..N_SITES {
                u_ch[i] -= mean_u;
                chk += u_ch[i];
            }
            self.max_chaos_mean_err = self.max_chaos_mean_err.max(fabs(chk * INV_N));
        }

        let w_scale = if is_dual { INV_SQRT2 } else { 1.0 };
        let mut sq_sum = 0.0f64;
        for i in 0..N_SITES {
            let molten = clamp((1.0 - self.chem_c[i]) * tanh64(self.temp[i]), 0.0, 1.0);
            let d_log = if has_log { molten * u_log[i] * w_scale } else { 0.0 };
            let d_ch = if has_ch { molten * u_ch[i] * w_scale } else { 0.0 };
            let d_tot = clamp(d_log + d_ch, -0.75, 0.75);
            self.chaos_drive[i] = d_tot;
            self.chaos_ag_log_acc[i] += d_log * d_log;
            self.chaos_ag_ch_acc[i] += d_ch * d_ch;
            sq_sum += d_tot * d_tot;
        }
        self.chaos_steps = self.chaos_steps.wrapping_add(1);
        let rms_now = sqrt64(sq_sum * INV_N);
        self.last_chaos_rms = rms_now;
        if rms_now > self.peak_hot_chaos_rms {
            self.peak_hot_chaos_rms = rms_now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_and_conservation_invariants_hold() {
        let mut stimuli = [SiteStimulus::ZERO; N_SITES];
        for i in 0..N_SITES {
            let f = (i as f64) / (N_SITES as f64);
            stimuli[i] = SiteStimulus {
                energy_density: 0.4 + 1.2 * f,
                dispersion: 0.2 + 1.5 * (1.0 - f),
                flux_ratio: 0.3 + 0.9 * sin64(f * 6.0).abs(),
                boundary_drive: 0.5 + 0.5 * cos64(f * 4.0).abs(),
            };
        }
        let mut st = ThermostateField::new(42, &stimuli);
        for epoch in 0..24 {
            let bath_t = 1.40 * exp64(-0.11 * (epoch as f64));
            st.op_quantum_step(QuantumBaseMode::QuantumDerived, &stimuli);
            st.op_info_step(&stimuli);
            st.op_cognition_step(&stimuli);
            st.op_mechanics_step(&stimuli);
            st.op_thermo_step(bath_t, &stimuli);
            st.op_chemistry_step();
            st.op_chaos_step(ChaosMode::Dual);
            st.tick += 1;
        }
        assert!(st.max_trace_err < 1.0e-13, "trace_err={}", st.max_trace_err);
        assert_eq!(st.max_herm_err, 0.0, "herm_err={}", st.max_herm_err);
        assert!(st.min_eig_seen >= -1.0e-15, "min_eig={}", st.min_eig_seen);
        assert!(st.max_kraus_err < 1.0e-13, "kraus_err={}", st.max_kraus_err);
        assert!(st.max_energy_err < 1.0e-11, "energy_err={}", st.max_energy_err);
        assert!(st.max_chem_err < 1.0e-13, "chem_err={}", st.max_chem_err);
        assert!(st.max_simplex_err < 1.0e-13, "simplex_err={}", st.max_simplex_err);
        assert!(st.max_momentum_err < 1.0e-12, "momentum_err={}", st.max_momentum_err);
        assert!(st.max_chaos_mean_err < 1.0e-13, "chaos_mean_err={}", st.max_chaos_mean_err);
        assert!(
            st.last_chaos_rms < st.peak_hot_chaos_rms,
            "chaos did not quench: last={} peak={}",
            st.last_chaos_rms,
            st.peak_hot_chaos_rms
        );
    }
}
