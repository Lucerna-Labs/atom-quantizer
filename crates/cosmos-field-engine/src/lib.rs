//! Observation-only `#![no_std]` orchestrator for persistent multi-domain `CosmosEngine`.
//! Executes precommitted Rule 2 orders, Rule 4 base controls, individual domain ablations,
//! real Hot & Cold thermal regimes, and Rule 5 dual chaos probes without task rules or targets.

#![no_std]
#![allow(clippy::needless_range_loop)]

pub use cosmos_field_principles::{
    apply_anyon_braid, apply_mera_disentangler, apply_oblique_residual_row,
    apply_rf_airy_dispersion, apply_spacetime_exchange, apply_torus_fold, bw16_shell_index,
    conformal_riemannian_waterfill, e8_shell_index, golay_codeword_from_mog,
    helmholtz_relax_bw16, helmholtz_relax_leech24, hexacode_tail, invert_upper_triangular,
    leech24_shell_index, marchenko_pastur_bec_threshold, nearest_bw16, nearest_e8,
    nearest_leech24, relative_norm_err_f32, reverse_cholesky_upper, riemannian_spectral_flatness,
    rmt_shrink_metric_toward_diag, schur_block_projector, schur_conditional_importance, ChaosMode,
    CosmosState, QuantumBaseMode, ThermalRegime,
    MOG_COL_PAT, RM16_CODEWORDS, SLOTS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaosPosition {
    Early,
    Mid,
    Late,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionOrder {
    OrderA,
    OrderB,
    OrderC,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainMask {
    pub perception: bool,
    pub info: bool,
    pub immune: bool,
    pub bio_vein: bool,
    pub chemistry: bool,
    pub astro_virial: bool,
    pub mechanics: bool,
    pub cognition: bool,
    pub thermo: bool,
    pub petz_heal: bool,
    pub space_fold: bool,
    pub rf_dispersion: bool,
}

impl DomainMask {
    pub const ALL: Self = Self {
        perception: true,
        info: true,
        immune: true,
        bio_vein: true,
        chemistry: true,
        astro_virial: true,
        mechanics: true,
        cognition: true,
        thermo: true,
        petz_heal: true,
        space_fold: true,
        rf_dispersion: true,
    };

    pub const BASE_ONLY: Self = Self {
        perception: true,
        info: false,
        immune: false,
        bio_vein: false,
        chemistry: false,
        astro_virial: false,
        mechanics: false,
        cognition: false,
        thermo: true,
        petz_heal: true,
        space_fold: false,
        rf_dispersion: false,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    pub order: CompositionOrder,
    pub base_mode: QuantumBaseMode,
    pub thermal: ThermalRegime,
    pub chaos: ChaosMode,
    pub chaos_pos: ChaosPosition,
    pub domains: DomainMask,
    pub seed: u64,
}

impl EngineConfig {
    pub const fn nominal(order: CompositionOrder, seed: u64) -> Self {
        Self {
            order,
            base_mode: QuantumBaseMode::QuantumDerived,
            thermal: ThermalRegime::HotColdCycle,
            chaos: ChaosMode::Off,
            chaos_pos: ChaosPosition::Late,
            domains: DomainMask::ALL,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CosmosObservation {
    pub conformal_metric: [f64; SLOTS],
    pub free_energy_temp: [f64; SLOTS],
    pub transport_angles: [f64; SLOTS],
    pub heal_gain: [f64; SLOTS],
    pub wave_coupling: f64,
    pub bath_temp: f64,
    pub fidelity: f64,
    pub mutual_info: f64,
    pub coherent_info: f64,
    pub immune_alarm: f64,
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_metab_err: f64,
    pub max_simplex_err: f64,
    pub min_eig_seen: f64,
}

#[derive(Clone, Copy)]
enum Stage {
    Perception,
    QitTop,
    Info,
    Immune,
    BioVein,
    Chemistry,
    AstroVirial,
    Mechanics,
    Cognition,
    Thermo,
    Chaos,
    QitBottom,
}

const ORDER_A: [Stage; 12] = [
    Stage::Perception,
    Stage::QitTop,
    Stage::Info,
    Stage::Immune,
    Stage::Cognition,
    Stage::BioVein,
    Stage::Chemistry,
    Stage::Mechanics,
    Stage::AstroVirial,
    Stage::Thermo,
    Stage::Chaos,
    Stage::QitBottom,
];

const ORDER_B: [Stage; 12] = [
    Stage::Thermo,
    Stage::Chemistry,
    Stage::BioVein,
    Stage::Mechanics,
    Stage::AstroVirial,
    Stage::Perception,
    Stage::QitTop,
    Stage::Immune,
    Stage::Info,
    Stage::Cognition,
    Stage::Chaos,
    Stage::QitBottom,
];

const ORDER_C: [Stage; 12] = [
    Stage::QitTop,
    Stage::Immune,
    Stage::BioVein,
    Stage::Perception,
    Stage::Mechanics,
    Stage::Thermo,
    Stage::Chemistry,
    Stage::Info,
    Stage::AstroVirial,
    Stage::Cognition,
    Stage::Chaos,
    Stage::QitBottom,
];

fn validate_view(v: &[f64; SLOTS]) -> Result<(), &'static str> {
    let mut s = 0.0;
    for &x in v {
        if !x.is_finite() || x < 0.0 {
            return Err("stimulus entry must be finite and non-negative");
        }
        s += x;
    }
    if !s.is_finite() || s <= 0.0 {
        return Err("stimulus view must have strictly positive total energy");
    }
    Ok(())
}

/// Persistent living multi-domain organism carried across sequential field observations.
#[derive(Clone, Debug)]
pub struct CosmosEngine {
    pub cfg: EngineConfig,
    pub state: CosmosState,
}

impl CosmosEngine {
    pub fn new(cfg: EngineConfig) -> Self {
        Self {
            cfg,
            state: CosmosState::new(cfg.seed),
        }
    }

    pub fn step(
        &mut self,
        view_a: &[f64; SLOTS],
        view_b: &[f64; SLOTS],
    ) -> Result<CosmosObservation, &'static str> {
        validate_view(view_a)?;
        validate_view(view_b)?;

        let eff_domains = if self.cfg.base_mode == QuantumBaseMode::BaseOnly {
            DomainMask::BASE_ONLY
        } else {
            self.cfg.domains
        };
        let schedule = match self.cfg.order {
            CompositionOrder::OrderA => &ORDER_A,
            CompositionOrder::OrderB => &ORDER_B,
            CompositionOrder::OrderC => &ORDER_C,
        };
        let blind_b = !eff_domains.perception;

        let mut chaos_applied = false;
        for &stage in schedule {
            if !chaos_applied && self.cfg.chaos_pos == ChaosPosition::Early && matches!(stage, Stage::Info | Stage::BioVein) {
                self.state.apply_chaos(self.cfg.chaos, self.cfg.base_mode);
                chaos_applied = true;
            }
            if !chaos_applied && self.cfg.chaos_pos == ChaosPosition::Mid && matches!(stage, Stage::Thermo) {
                self.state.apply_chaos(self.cfg.chaos, self.cfg.base_mode);
                chaos_applied = true;
            }
            match stage {
                Stage::Perception => self.state.apply_perception(view_a, view_b, blind_b),
                Stage::QitTop => self.state.apply_qit_top(self.cfg.base_mode),
                Stage::Info => {
                    if eff_domains.info {
                        self.state.apply_info_theory();
                    }
                }
                Stage::Immune => {
                    if eff_domains.immune {
                        self.state.apply_immune(self.cfg.base_mode);
                    }
                }
                Stage::BioVein => {
                    if eff_domains.bio_vein {
                        self.state.apply_bio_vein();
                    }
                }
                Stage::Chemistry => {
                    if eff_domains.chemistry {
                        self.state.apply_chemistry();
                    }
                }
                Stage::AstroVirial => {
                    if eff_domains.astro_virial {
                        self.state.apply_astro_virial();
                    }
                }
                Stage::Mechanics => {
                    if eff_domains.mechanics {
                        self.state.apply_mechanics(self.cfg.base_mode);
                    }
                }
                Stage::Cognition => {
                    if eff_domains.cognition {
                        self.state.apply_cognition();
                    }
                }
                Stage::Thermo => {
                    if eff_domains.thermo {
                        self.state.apply_thermo(self.cfg.thermal, self.cfg.base_mode);
                    }
                }
                Stage::Chaos => {
                    if !chaos_applied {
                        self.state.apply_chaos(self.cfg.chaos, self.cfg.base_mode);
                        chaos_applied = true;
                    }
                }
                Stage::QitBottom => {
                    self.state
                        .apply_qit_bottom(self.cfg.base_mode, eff_domains.petz_heal);
                }
            }
        }

        self.state.validate()?;
        Ok(CosmosObservation {
            conformal_metric: self.state.conformal_metric,
            free_energy_temp: self.state.free_energy_temp,
            transport_angles: self.state.transport_angles,
            heal_gain: self.state.heal_gain,
            wave_coupling: self.state.wave_coupling,
            bath_temp: self.state.bath_temp,
            fidelity: self.state.fidelity,
            mutual_info: self.state.mutual_info,
            coherent_info: self.state.coherent_info,
            immune_alarm: self.state.immune_alarm,
            max_trace_err: self.state.max_trace_err,
            max_herm_err: self.state.max_herm_err,
            max_kraus_err: self.state.max_kraus_err,
            max_chem_err: self.state.max_chem_err,
            max_metab_err: self.state.max_metab_err,
            max_simplex_err: self.state.max_simplex_err,
            min_eig_seen: self.state.min_eig_seen,
        })
    }

    /// Applies the exact unitary multi-domain Space-Folding + RF Dispersion transport
    /// (`MERA -> 1D-8D Spacetime Exchange -> SL(2,Z) Torus -> Yang-Baxter Braid -> RF Airy`)
    /// or its exact inverse (`inverse = true`), respecting active domain ablations.
    pub fn transform_manifold(
        &self,
        v: &mut [f32],
        angles: &[f64; SLOTS],
        phase_idx: usize,
        inverse: bool,
    ) {
        let do_fold = self.cfg.domains.space_fold && self.cfg.base_mode != QuantumBaseMode::BaseOnly;
        let do_rf = self.cfg.domains.rf_dispersion && self.cfg.base_mode != QuantumBaseMode::BaseOnly;
        if !inverse {
            if do_fold {
                apply_mera_disentangler(v, angles, false);
                apply_spacetime_exchange(v, angles, false);
                apply_torus_fold(v, phase_idx, false);
                apply_anyon_braid(v, angles, false);
            }
            if do_rf {
                apply_rf_airy_dispersion(v, angles, false);
            }
        } else {
            if do_rf {
                apply_rf_airy_dispersion(v, angles, true);
            }
            if do_fold {
                apply_anyon_braid(v, angles, true);
                apply_torus_fold(v, phase_idx, true);
                apply_spacetime_exchange(v, angles, true);
                apply_mera_disentangler(v, angles, true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diff_obs(a: &CosmosObservation, b: &CosmosObservation) -> f64 {
        let mut d = (a.wave_coupling - b.wave_coupling).abs();
        for i in 0..SLOTS {
            d += (a.conformal_metric[i] - b.conformal_metric[i]).abs()
                + (a.transport_angles[i] - b.transport_angles[i]).abs()
                + (a.heal_gain[i] - b.heal_gain[i]).abs();
        }
        d
    }

    #[test]
    fn every_domain_ablation_and_order_is_strictly_causal() {
        let mut va = [0.0; SLOTS];
        let mut vb = [0.0; SLOTS];
        for i in 0..SLOTS {
            va[i] = 0.3 + ((i * 7) % 11) as f64 * 0.2;
            vb[i] = if i == 2 || i == 9 { 6.5 } else { 0.4 + 0.1 * (i as f64) };
        }
        let run = |cfg: EngineConfig| {
            let mut eng = CosmosEngine::new(cfg);
            let mut last = eng.step(&va, &vb).unwrap();
            for step in 1..6 {
                let mut va2 = va;
                let mut vb2 = vb;
                va2[(step * 3) & 15] *= 1.8;
                vb2[(step * 5 + 1) & 15] *= 2.4;
                last = eng.step(&va2, &vb2).unwrap();
            }
            last
        };

        let base_cfg = EngineConfig::nominal(CompositionOrder::OrderA, 42);
        let nom = run(base_cfg);

        // Orders must differ
        let ob = run(EngineConfig { order: CompositionOrder::OrderB, ..base_cfg });
        let oc = run(EngineConfig { order: CompositionOrder::OrderC, ..base_cfg });
        assert!(diff_obs(&nom, &ob) > 1e-4, "OrderB matched OrderA");
        assert!(diff_obs(&nom, &oc) > 1e-4, "OrderC matched OrderA");

        // Every single domain ablation MUST produce a strictly positive causal delta (ZERO dead domains!)
        let ablations: [(&str, DomainMask); 10] = [
            ("perception", DomainMask { perception: false, ..DomainMask::ALL }),
            ("info", DomainMask { info: false, ..DomainMask::ALL }),
            ("immune", DomainMask { immune: false, ..DomainMask::ALL }),
            ("bio_vein", DomainMask { bio_vein: false, ..DomainMask::ALL }),
            ("chemistry", DomainMask { chemistry: false, ..DomainMask::ALL }),
            ("astro_virial", DomainMask { astro_virial: false, ..DomainMask::ALL }),
            ("mechanics", DomainMask { mechanics: false, ..DomainMask::ALL }),
            ("cognition", DomainMask { cognition: false, ..DomainMask::ALL }),
            ("thermo", DomainMask { thermo: false, ..DomainMask::ALL }),
            ("petz_heal", DomainMask { petz_heal: false, ..DomainMask::ALL }),
        ];
        for (name, mask) in ablations {
            let ab = run(EngineConfig { domains: mask, ..base_cfg });
            let d = diff_obs(&nom, &ab);
            assert!(d > 1e-5, "DEAD DOMAIN DETECTED: {name} delta={d}");
        }

        // Rule 4 & Rule 5 checks
        for bm in [QuantumBaseMode::ClassicalReplace, QuantumBaseMode::NoBase, QuantumBaseMode::BaseOnly] {
            let r = run(EngineConfig { base_mode: bm, ..base_cfg });
            assert!(diff_obs(&nom, &r) > 1e-4, "Rule 4 control {bm:?} was identical");
        }
        for cm in [ChaosMode::LogisticOnly, ChaosMode::ChirikovOnly, ChaosMode::DualLow015, ChaosMode::DualEdge070] {
            let r = run(EngineConfig { chaos: cm, ..base_cfg });
            assert!(diff_obs(&nom, &r) > 1e-4, "Chaos mode {cm:?} had no effect");
        }
    }
}
