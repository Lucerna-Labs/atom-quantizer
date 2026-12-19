//! Observation-only `#![no_std]` orchestrator for the `169`-site 6-domain coupled thermostate.
//!
//! Executes precommitted Rule 2 orders, Rule 4 quantum-base controls, Rule 5 dual-chaos
//! positions, and Rule 6 domain ablations without hardcoded task rules or target policies.

#![no_std]
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

pub use model_thermostate_principles::{
    math::{clamp, exp64, fabs, sqrt64, tanh64},
    site_index, ChaosMode, QuantumBaseMode, SiteStimulus, ThermostateField, BOUNDARY_SITE,
    NODES_PER_SHELL, N_EDGES, N_SHELLS, N_SITES,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionOrder {
    OrderA,
    OrderB,
    OrderC,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaosPosition {
    Early,
    Mid,
    Late,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainMask {
    pub mechanics: bool,
    pub thermo: bool,
    pub info: bool,
    pub chemistry: bool,
    pub cognition: bool,
}

impl DomainMask {
    pub const ALL: Self = Self {
        mechanics: true,
        thermo: true,
        info: true,
        chemistry: true,
        cognition: true,
    };

    pub const NONE: Self = Self {
        mechanics: false,
        thermo: false,
        info: false,
        chemistry: false,
        cognition: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    pub order: CompositionOrder,
    pub base_mode: QuantumBaseMode,
    pub chaos: ChaosMode,
    pub chaos_pos: ChaosPosition,
    pub domains: DomainMask,
    pub seed: u64,
    pub epochs: usize,
}

impl EngineConfig {
    pub const fn principal(order: CompositionOrder, seed: u64) -> Self {
        Self {
            order,
            base_mode: QuantumBaseMode::QuantumDerived,
            chaos: ChaosMode::Off,
            chaos_pos: ChaosPosition::Mid,
            domains: DomainMask::ALL,
            seed,
            epochs: 24,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SiteFieldObservable {
    pub temp: f64,
    pub peak_hot_temp: f64,
    pub cooling_work: f64,
    pub crystal_gain: f64,
    pub helmholtz_f: f64,
    pub entropy_s: f64,
    pub crystal_c: f64,
    pub permeability: f64,
    pub gauge_pot: f64,
    pub mech_stress: f64,
    pub coherence: f64,
    pub shannon_h: f64,
    pub kl_surprise: f64,
    pub mutual_info: f64,
    pub salience: f64,
    pub attention: f64,
    pub chaos_drive: f64,
    pub chaos_agitation_log: f64,
    pub chaos_agitation_ch: f64,
    pub chaos_phase_log: f64,
    pub chaos_phase_ch: f64,
}

#[derive(Clone, Debug)]
pub struct ThermostateObservation {
    pub sites: [SiteFieldObservable; N_SITES],
    pub epochs_run: usize,
    pub final_mean_temp: f64,
    pub final_mean_crystal: f64,
    pub final_mean_coherence: f64,
    pub final_bath_energy: f64,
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
    pub final_chaos_rms: f64,
}

pub struct ModelThermostateEngine {
    pub cfg: EngineConfig,
    pub field: ThermostateField,
}

impl ModelThermostateEngine {
    pub fn new(cfg: EngineConfig, stimuli: &[SiteStimulus; N_SITES]) -> Self {
        let field = ThermostateField::new(cfg.seed, stimuli);
        Self { cfg, field }
    }

    pub fn step_epoch(&mut self, epoch: usize, stimuli: &[SiteStimulus; N_SITES]) {
        let total = self.cfg.epochs.max(1) as f64;
        let progress = (epoch as f64) / total;
        // Cooling bath trajectory from Hot (1.55) to Cold (0.12)
        let bath_target = 0.12 + 1.43 * exp64(-3.1 * progress);

        let d = if self.cfg.base_mode == QuantumBaseMode::BaseOnly {
            DomainMask::NONE
        } else {
            self.cfg.domains
        };

        if self.cfg.chaos_pos == ChaosPosition::Early {
            self.field.op_chaos_step(self.cfg.chaos);
        }

        // Quantum-derived base executes first (Rule 4 foundation)
        self.field.op_quantum_step(self.cfg.base_mode, stimuli);

        match self.cfg.order {
            CompositionOrder::OrderA => {
                // Coherence-first: Info & Cog -> Mechanics -> [Mid Chaos] -> Thermo -> Chemistry
                if d.info {
                    self.field.op_info_step(stimuli);
                }
                if d.cognition {
                    self.field.op_cognition_step(stimuli);
                }
                if d.mechanics {
                    self.field.op_mechanics_step(stimuli);
                }
                if self.cfg.chaos_pos == ChaosPosition::Mid {
                    self.field.op_chaos_step(self.cfg.chaos);
                }
                if d.thermo {
                    self.field.op_thermo_step(bath_target, stimuli);
                }
                if d.chemistry {
                    self.field.op_chemistry_step();
                }
            }
            CompositionOrder::OrderB => {
                // Thermal-first: Thermo -> Chemistry -> [Mid Chaos] -> Mechanics -> Info & Cog
                if d.thermo {
                    self.field.op_thermo_step(bath_target, stimuli);
                }
                if d.chemistry {
                    self.field.op_chemistry_step();
                }
                if self.cfg.chaos_pos == ChaosPosition::Mid {
                    self.field.op_chaos_step(self.cfg.chaos);
                }
                if d.mechanics {
                    self.field.op_mechanics_step(stimuli);
                }
                if d.info {
                    self.field.op_info_step(stimuli);
                }
                if d.cognition {
                    self.field.op_cognition_step(stimuli);
                }
            }
            CompositionOrder::OrderC => {
                // Mechanics-first: Mechanics -> Thermo -> [Mid Chaos] -> Info & Cog -> Chemistry
                if d.mechanics {
                    self.field.op_mechanics_step(stimuli);
                }
                if d.thermo {
                    self.field.op_thermo_step(bath_target, stimuli);
                }
                if self.cfg.chaos_pos == ChaosPosition::Mid {
                    self.field.op_chaos_step(self.cfg.chaos);
                }
                if d.info {
                    self.field.op_info_step(stimuli);
                }
                if d.cognition {
                    self.field.op_cognition_step(stimuli);
                }
                if d.chemistry {
                    self.field.op_chemistry_step();
                }
            }
        }

        if self.cfg.chaos_pos == ChaosPosition::Late {
            self.field.op_chaos_step(self.cfg.chaos);
        }

        self.field.tick = self.field.tick.wrapping_add(1);
    }

    pub fn run_trajectory(&mut self, stimuli: &[SiteStimulus; N_SITES]) -> ThermostateObservation {
        let epochs = self.cfg.epochs.max(1);
        for ep in 0..epochs {
            self.step_epoch(ep, stimuli);
        }
        self.observe()
    }

    pub fn observe(&self) -> ThermostateObservation {
        let f = &self.field;
        let zero = SiteFieldObservable {
            temp: 0.0,
            peak_hot_temp: 0.0,
            cooling_work: 0.0,
            crystal_gain: 0.0,
            helmholtz_f: 0.0,
            entropy_s: 0.0,
            crystal_c: 0.0,
            permeability: 0.0,
            gauge_pot: 0.0,
            mech_stress: 0.0,
            coherence: 0.0,
            shannon_h: 0.0,
            kl_surprise: 0.0,
            mutual_info: 0.0,
            salience: 0.0,
            attention: 0.0,
            chaos_drive: 0.0,
            chaos_agitation_log: 0.0,
            chaos_agitation_ch: 0.0,
            chaos_phase_log: 0.0,
            chaos_phase_ch: 0.0,
        };
        let mut sites = core::array::from_fn(|_| zero.clone());
        let mut t_sum = 0.0;
        let mut c_sum = 0.0;
        let mut coh_sum = 0.0;
        let inv_steps = 1.0 / (f.chaos_steps.max(1) as f64);

        for i in 0..N_SITES {
            let ag_log = sqrt64(f.chaos_ag_log_acc[i] * inv_steps);
            let ag_ch = sqrt64(f.chaos_ag_ch_acc[i] * inv_steps);
            sites[i] = SiteFieldObservable {
                temp: f.temp[i],
                peak_hot_temp: f.peak_hot_temp[i],
                cooling_work: (f.peak_hot_temp[i] - f.temp[i]).max(0.0),
                crystal_gain: (f.chem_c[i] - 0.15).max(0.0),
                helmholtz_f: f.helmholtz_f[i],
                entropy_s: f.entropy_s[i],
                crystal_c: f.chem_c[i],
                permeability: f.perm[i],
                gauge_pot: f.gauge_pot[i],
                mech_stress: f.mech_stress[i],
                coherence: f.coherence[i],
                shannon_h: f.shannon_h[i],
                kl_surprise: f.kl_surprise[i],
                mutual_info: f.mutual_info[i],
                salience: f.cog_salience[i],
                attention: f.cog_att[i],
                chaos_drive: f.chaos_drive[i],
                chaos_agitation_log: ag_log,
                chaos_agitation_ch: ag_ch,
                chaos_phase_log: if ag_log > 0.0 { f.chaos_log[i] } else { 0.0 },
                chaos_phase_ch: if ag_ch > 0.0 { f.chaos_ch_th[i] } else { 0.0 },
            };
            t_sum += f.temp[i];
            c_sum += f.chem_c[i];
            coh_sum += f.coherence[i];
        }

        let inv_n = 1.0 / (N_SITES as f64);
        ThermostateObservation {
            sites,
            epochs_run: f.tick as usize,
            final_mean_temp: t_sum * inv_n,
            final_mean_crystal: c_sum * inv_n,
            final_mean_coherence: coh_sum * inv_n,
            final_bath_energy: f.q_bath,
            max_trace_err: f.max_trace_err,
            max_herm_err: f.max_herm_err,
            min_eig_seen: f.min_eig_seen,
            max_kraus_err: f.max_kraus_err,
            max_energy_err: f.max_energy_err,
            max_chem_err: f.max_chem_err,
            max_simplex_err: f.max_simplex_err,
            max_momentum_err: f.max_momentum_err,
            max_chaos_mean_err: f.max_chaos_mean_err,
            peak_hot_chaos_rms: f.peak_hot_chaos_rms,
            final_chaos_rms: f.last_chaos_rms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_thermostate_principles::math::{cos64, sin64};

    fn test_stimuli() -> [SiteStimulus; N_SITES] {
        core::array::from_fn(|i| {
            let f = (i as f64) / (N_SITES as f64);
            SiteStimulus {
                energy_density: 0.35 + 1.40 * f,
                dispersion: 0.25 + 1.35 * (1.0 - f) + 0.30 * sin64(f * 13.0).abs(),
                flux_ratio: 0.30 + 1.10 * cos64(f * 9.0).abs(),
                boundary_drive: 0.45 + 0.65 * sin64(f * 5.0 + 0.4).abs(),
            }
        })
    }

    fn obs_l1_diff(a: &ThermostateObservation, b: &ThermostateObservation) -> f64 {
        let mut s = 0.0;
        for i in 0..N_SITES {
            let x = &a.sites[i];
            let y = &b.sites[i];
            s += fabs(x.temp - y.temp)
                + fabs(x.cooling_work - y.cooling_work)
                + fabs(x.crystal_c - y.crystal_c)
                + fabs(x.permeability - y.permeability)
                + fabs(x.gauge_pot - y.gauge_pot)
                + fabs(x.mech_stress - y.mech_stress)
                + fabs(x.coherence - y.coherence)
                + fabs(x.shannon_h - y.shannon_h)
                + fabs(x.kl_surprise - y.kl_surprise)
                + fabs(x.mutual_info - y.mutual_info)
                + fabs(x.salience - y.salience)
                + fabs(x.attention - y.attention)
                + fabs(x.chaos_drive - y.chaos_drive)
                + fabs(x.chaos_agitation_log - y.chaos_agitation_log)
                + fabs(x.chaos_agitation_ch - y.chaos_agitation_ch);
        }
        s
    }

    #[test]
    fn zero_dead_domains_and_distinct_orders_bases_and_chaos() {
        let stim = test_stimuli();
        let mut eng_a = ModelThermostateEngine::new(EngineConfig::principal(CompositionOrder::OrderA, 7), &stim);
        let obs_a = eng_a.run_trajectory(&stim);

        assert!(obs_a.max_trace_err < 1.0e-13);
        assert_eq!(obs_a.max_herm_err, 0.0);
        assert!(obs_a.max_kraus_err < 1.0e-13);
        assert!(obs_a.max_energy_err < 1.0e-11);
        assert!(obs_a.max_chem_err < 1.0e-13);
        assert!(obs_a.max_simplex_err < 1.0e-13);
        assert!(obs_a.max_momentum_err < 1.0e-12);
        // Cooling trajectory should genuinely cool down and crystallize
        assert!(obs_a.final_mean_temp < 0.70, "did not cool: {}", obs_a.final_mean_temp);
        assert!(obs_a.final_mean_crystal > 0.20, "did not crystallize: {}", obs_a.final_mean_crystal);
        assert!(
            obs_a.sites[1].cooling_work > 0.3,
            "missing cooling work: {}",
            obs_a.sites[1].cooling_work
        );

        // Rule 2 orders must be distinct
        let obs_b = ModelThermostateEngine::new(EngineConfig::principal(CompositionOrder::OrderB, 7), &stim)
            .run_trajectory(&stim);
        let obs_c = ModelThermostateEngine::new(EngineConfig::principal(CompositionOrder::OrderC, 7), &stim)
            .run_trajectory(&stim);
        assert!(obs_l1_diff(&obs_a, &obs_b) > 1.0e-3, "OrderA == OrderB");
        assert!(obs_l1_diff(&obs_a, &obs_c) > 1.0e-3, "OrderA == OrderC");

        // Rule 4 base controls must be causally distinct
        for mode in [
            QuantumBaseMode::ClassicalReplace,
            QuantumBaseMode::NoBase,
            QuantumBaseMode::BaseOnly,
        ] {
            let mut cfg = EngineConfig::principal(CompositionOrder::OrderA, 7);
            cfg.base_mode = mode;
            let obs_m = ModelThermostateEngine::new(cfg, &stim).run_trajectory(&stim);
            assert!(obs_l1_diff(&obs_a, &obs_m) > 1.0e-2, "dead Rule 4 control {:?}", mode);
        }

        // Rule 6 single-domain ablations: ZERO dead domains
        let ablations = [
            DomainMask { mechanics: false, ..DomainMask::ALL },
            DomainMask { thermo: false, ..DomainMask::ALL },
            DomainMask { info: false, ..DomainMask::ALL },
            DomainMask { chemistry: false, ..DomainMask::ALL },
            DomainMask { cognition: false, ..DomainMask::ALL },
        ];
        for (idx, mask) in ablations.iter().enumerate() {
            let mut cfg = EngineConfig::principal(CompositionOrder::OrderA, 7);
            cfg.domains = *mask;
            let obs_ab = ModelThermostateEngine::new(cfg, &stim).run_trajectory(&stim);
            assert!(obs_l1_diff(&obs_a, &obs_ab) > 1.0e-2, "dead Rule 6 domain #{idx}");
        }

        // Rule 5 chaos modes & positions must be distinct
        for &(cm, cp) in &[
            (ChaosMode::LogisticOnly, ChaosPosition::Mid),
            (ChaosMode::ChirikovOnly, ChaosPosition::Mid),
            (ChaosMode::Dual, ChaosPosition::Early),
            (ChaosMode::Dual, ChaosPosition::Mid),
            (ChaosMode::Dual, ChaosPosition::Late),
        ] {
            let mut cfg = EngineConfig::principal(CompositionOrder::OrderA, 7);
            cfg.chaos = cm;
            cfg.chaos_pos = cp;
            let obs_ch = ModelThermostateEngine::new(cfg, &stim).run_trajectory(&stim);
            assert!(obs_l1_diff(&obs_a, &obs_ch) > 1.0e-2, "dead chaos {:?}/{:?}", cm, cp);
            assert!(obs_ch.max_energy_err < 1.0e-11);
            assert!(obs_ch.max_chem_err < 1.0e-13);
            assert!(obs_ch.max_chaos_mean_err < 1.0e-13, "mean_err={}", obs_ch.max_chaos_mean_err);
            assert!(
                obs_ch.final_chaos_rms < obs_ch.peak_hot_chaos_rms,
                "chaos did not quench for {:?}/{:?}: final={} peak={}",
                cm,
                cp,
                obs_ch.final_chaos_rms,
                obs_ch.peak_hot_chaos_rms
            );
        }
    }
}
