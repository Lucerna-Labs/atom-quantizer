//! Pure `#![no_std]` zero-external-dependency composition engine over
//! `qit-perception-primitives`.

#![no_std]
#![allow(clippy::needless_range_loop)]

pub use qit_perception_primitives::SLOTS;
use qit_perception_primitives::SandwichState;

/// Rule 2 logical compositions across dual-view perception, bipartite sandwich,
/// coupled Rule 6 multi-domain dynamics, and dual Rule 5 chaos.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositionOrder {
    /// Perceive-Sandwich-Defend:
    /// Perception -> QitTop -> Info -> Immune -> Cognition -> Chemistry -> Mechanics -> Thermo -> Chaos -> QitBottom.
    OrderA,
    /// Chaos-Density-Perceive-Repair:
    /// Rotor -> QitTop -> Perception -> Mechanics -> Thermo -> Logistic -> Immune -> Chemistry -> Info -> Cognition -> QitBottom.
    OrderB,
    /// Thermo-Chem-Perceive-Sandwich:
    /// Thermo -> Chemistry -> Perception -> QitTop -> Mechanics -> Info -> Cognition -> Immune -> Chaos -> QitBottom.
    OrderC,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlMask(pub u32);

impl ControlMask {
    pub const NONE: Self = Self(0);
    pub const NO_QIT_SANDWICH: Self = Self(1 << 0);
    pub const NO_PETZ: Self = Self(1 << 1);
    pub const SOMATIC_DRIFT_ON: Self = Self(1 << 2);
    pub const NO_PERCEPTION: Self = Self(1 << 3);
    pub const NO_COGNITION: Self = Self(1 << 4);
    pub const NO_IMMUNE: Self = Self(1 << 5);
    pub const NO_THERMO: Self = Self(1 << 6);
    pub const NO_CHEMISTRY: Self = Self(1 << 7);
    pub const NO_MECHANICS: Self = Self(1 << 8);
    pub const NO_INFO: Self = Self(1 << 9);
    pub const NO_LOGISTIC: Self = Self(1 << 10);
    pub const NO_ROTOR: Self = Self(1 << 11);
    pub const NO_CHAOS: Self = Self((1 << 10) | (1 << 11));
    pub const LOGISTIC_ONLY: Self = Self(1 << 11);
    pub const ROTOR_ONLY: Self = Self(1 << 10);

    #[inline]
    pub const fn has(self, flag: Self) -> bool {
        (self.0 & flag.0) != 0
    }
}

#[derive(Clone, Debug)]
pub struct SandwichReport {
    pub allocation: [f64; SLOTS],
    pub repair_flux: [f64; SLOTS],
    pub parallax: [f64; SLOTS],
    pub thermo_phase: f64,
    pub bath_temp: f64,
    pub fidelity: f64,
    pub mutual_info: f64,
    pub coherent_info: f64,
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_simplex_err: f64,
}

fn validate_view(v: &[f64; SLOTS]) -> Result<(), &'static str> {
    let mut sum = 0.0;
    for &x in v {
        if !x.is_finite() || x < 0.0 {
            return Err("stimulus entry must be finite and non-negative");
        }
        sum += x;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("stimulus view must have strictly positive total magnitude");
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum Stage {
    Perception,
    QitTop,
    InfoTheory,
    Immune,
    Cognition,
    Chemistry,
    Mechanics,
    Thermo,
    ChaosLogistic,
    ChaosRotor,
    QitBottom,
}

const SCHEDULE_A: [Stage; 11] = [
    Stage::Perception,
    Stage::QitTop,
    Stage::InfoTheory,
    Stage::Immune,
    Stage::Cognition,
    Stage::Chemistry,
    Stage::Mechanics,
    Stage::Thermo,
    Stage::ChaosLogistic,
    Stage::ChaosRotor,
    Stage::QitBottom,
];

const SCHEDULE_B: [Stage; 11] = [
    Stage::ChaosRotor,
    Stage::QitTop,
    Stage::Perception,
    Stage::Mechanics,
    Stage::Thermo,
    Stage::ChaosLogistic,
    Stage::Immune,
    Stage::Chemistry,
    Stage::InfoTheory,
    Stage::Cognition,
    Stage::QitBottom,
];

const SCHEDULE_C: [Stage; 11] = [
    Stage::Thermo,
    Stage::Chemistry,
    Stage::Perception,
    Stage::QitTop,
    Stage::Mechanics,
    Stage::InfoTheory,
    Stage::Cognition,
    Stage::Immune,
    Stage::ChaosLogistic,
    Stage::ChaosRotor,
    Stage::QitBottom,
];

pub fn evolve(
    view_a: &[f64; SLOTS],
    view_b: &[f64; SLOTS],
    order: CompositionOrder,
    mask: ControlMask,
    steps: usize,
    seed: u64,
) -> Result<SandwichReport, &'static str> {
    validate_view(view_a)?;
    validate_view(view_b)?;
    if steps == 0 {
        return Err("steps must be at least 1");
    }

    let schedule = match order {
        CompositionOrder::OrderA => &SCHEDULE_A,
        CompositionOrder::OrderB => &SCHEDULE_B,
        CompositionOrder::OrderC => &SCHEDULE_C,
    };

    let enable_qit = !mask.has(ControlMask::NO_QIT_SANDWICH);
    let enable_petz = !mask.has(ControlMask::NO_PETZ);
    let somatic_drift = mask.has(ControlMask::SOMATIC_DRIFT_ON);
    let blind_b = mask.has(ControlMask::NO_PERCEPTION);

    let mut st = SandwichState::new(seed);
    for _ in 0..steps {
        for &stage in schedule {
            match stage {
                Stage::Perception => st.apply_perception(view_a, view_b, blind_b),
                Stage::QitTop => st.apply_qit_top(enable_qit),
                Stage::InfoTheory => {
                    if !mask.has(ControlMask::NO_INFO) {
                        st.apply_info_theory();
                    }
                }
                Stage::Immune => {
                    if !mask.has(ControlMask::NO_IMMUNE) {
                        st.apply_immune(somatic_drift);
                    }
                }
                Stage::Cognition => {
                    if !mask.has(ControlMask::NO_COGNITION) {
                        st.apply_cognition();
                    }
                }
                Stage::Chemistry => {
                    if !mask.has(ControlMask::NO_CHEMISTRY) {
                        st.apply_chemistry();
                    }
                }
                Stage::Mechanics => {
                    if !mask.has(ControlMask::NO_MECHANICS) {
                        st.apply_mechanics();
                    }
                }
                Stage::Thermo => {
                    if !mask.has(ControlMask::NO_THERMO) {
                        st.apply_thermo();
                    }
                }
                Stage::ChaosLogistic => {
                    if !mask.has(ControlMask::NO_LOGISTIC) {
                        st.apply_chaos_logistic();
                    }
                }
                Stage::ChaosRotor => {
                    if !mask.has(ControlMask::NO_ROTOR) {
                        st.apply_chaos_rotor();
                    }
                }
                Stage::QitBottom => st.apply_qit_bottom(enable_qit, enable_petz),
            }
        }
    }

    st.validate()?;
    Ok(SandwichReport {
        allocation: st.allocation,
        repair_flux: st.repair_flux,
        parallax: st.parallax,
        thermo_phase: st.thermo_phase,
        bath_temp: st.bath_temp,
        fidelity: st.fidelity,
        mutual_info: st.mutual_info,
        coherent_info: st.coherent_info,
        max_trace_err: st.max_trace_err,
        max_herm_err: st.max_herm_err,
        max_kraus_err: st.max_kraus_err,
        max_chem_err: st.max_chem_err,
        max_simplex_err: st.max_simplex_err,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_orders_and_control_masks_preserve_invariants_and_repeat_identically() {
        let mut a = [0.0; SLOTS];
        let mut b = [0.0; SLOTS];
        for i in 0..SLOTS {
            a[i] = 0.25 + ((i * 3) % 7) as f64;
            b[i] = 0.50 + if i == 5 || i == 11 { 4.2 } else { 0.1 * (i as f64) };
        }
        let masks = [
            ControlMask::NONE,
            ControlMask::NO_QIT_SANDWICH,
            ControlMask::NO_PETZ,
            ControlMask::SOMATIC_DRIFT_ON,
            ControlMask::NO_PERCEPTION,
            ControlMask::NO_COGNITION,
            ControlMask::NO_IMMUNE,
            ControlMask::NO_THERMO,
            ControlMask::NO_CHEMISTRY,
            ControlMask::NO_MECHANICS,
            ControlMask::NO_INFO,
            ControlMask::NO_LOGISTIC,
            ControlMask::NO_ROTOR,
            ControlMask::NO_CHAOS,
            ControlMask::LOGISTIC_ONLY,
            ControlMask::ROTOR_ONLY,
        ];
        for order in [
            CompositionOrder::OrderA,
            CompositionOrder::OrderB,
            CompositionOrder::OrderC,
        ] {
            for &mask in &masks {
                let r1 = evolve(&a, &b, order, mask, 3, 777).unwrap();
                let r2 = evolve(&a, &b, order, mask, 3, 777).unwrap();
                assert_eq!(r1.allocation, r2.allocation);
                assert_eq!(r1.repair_flux, r2.repair_flux);
                assert!(r1.max_trace_err <= 1.0e-12);
                assert!(r1.max_herm_err <= 1.0e-12);
                assert!(r1.max_kraus_err <= 1.0e-12);
                assert!(r1.max_chem_err <= 1.0e-12);
                assert!(r1.max_simplex_err <= 1.0e-12);
            }
        }
    }

    #[test]
    fn invalid_inputs_fail_explicitly() {
        let good = [1.0; SLOTS];
        let zero = [0.0; SLOTS];
        let mut nan_v = [1.0; SLOTS];
        nan_v[3] = f64::NAN;
        assert!(evolve(&zero, &good, CompositionOrder::OrderA, ControlMask::NONE, 1, 1).is_err());
        assert!(evolve(&good, &nan_v, CompositionOrder::OrderA, ControlMask::NONE, 1, 1).is_err());
        assert!(evolve(&good, &good, CompositionOrder::OrderA, ControlMask::NONE, 0, 1).is_err());
    }
}
