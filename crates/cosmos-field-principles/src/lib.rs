//! Pure `#![no_std]` zero-dependency cross-domain physical, geometric, string-lattice,
//! quantum-information, chemical, biological, astrophysical, and cognitive first principles.
//! Rule 1: intrinsic laws and conservation invariants only; zero task targets or policies.

#![no_std]

pub mod leech24;
pub mod living_domains;
pub mod math;
pub mod projective;
pub mod space_fold;

pub use leech24::{
    golay_codeword_from_mog, helmholtz_relax_leech24, hexacode_tail, leech24_shell_index,
    nearest_leech24, MOG_COL_PAT,
};
pub use living_domains::{ChaosMode, CosmosState, QuantumBaseMode, ThermalRegime, CLONES, METAB_TOTAL};
pub use projective::{
    apply_oblique_residual_row, conformal_riemannian_waterfill, invert_upper_triangular,
    reverse_cholesky_upper, riemannian_spectral_flatness, rmt_shrink_metric_toward_diag,
    schur_block_projector, schur_conditional_importance,
};
pub use space_fold::{
    apply_anyon_braid, apply_mera_disentangler, apply_rf_airy_dispersion,
    apply_spacetime_exchange, apply_torus_fold, bw16_shell_index, e8_shell_index,
    helmholtz_relax_bw16, marchenko_pastur_bec_threshold, nearest_bw16, nearest_d8, nearest_e8,
    project_simplex_floored, relative_norm_err_f32, RM16_CODEWORDS, SLOTS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fabs;

    #[test]
    fn e8_lattice_nearest_point_and_shell_invariants() {
        // Known shell-1 integer root (1, -1, 0..0) -> shell m = 1
        let (q1, k1) = nearest_e8([1.05, -0.98, 0.02, -0.01, 0.03, 0.0, -0.02, 0.01]);
        assert_eq!(e8_shell_index(&k1), 1);
        assert_eq!(k1, [2, -2, 0, 0, 0, 0, 0, 0]);
        assert!((q1[0] - 1.0).abs() < 1e-12 && (q1[1] + 1.0).abs() < 1e-12);

        // Known shell-1 half-integer spinor root (0.5, ..., 0.5) -> shell m = 1
        let (q2, k2) = nearest_e8([0.52, 0.48, 0.51, 0.49, 0.53, 0.47, 0.50, 0.51]);
        assert_eq!(e8_shell_index(&k2), 1);
        assert_eq!(k2, [1, 1, 1, 1, 1, 1, 1, 1]);
        assert!((q2[0] - 0.5).abs() < 1e-12);

        // Verify 16D Barnes-Wall Lambda_16 nearest point & minimum shell m=2 (||z||^2 = 8)
        let mut x16 = [0.0f64; 16];
        x16[0] = 2.05;
        x16[1] = -1.96;
        let (z16, k16) = nearest_bw16(x16);
        assert_eq!(k16, 0);
        assert_eq!(bw16_shell_index(&z16), 2);
        assert_eq!(z16[0], 2);
        assert_eq!(z16[1], -2);

        // Verify Hamming-8 Reed-Muller codeword shell m=2 (8 ones => ||z||^2 = 8)
        let mut xw = [0.0f64; 16];
        for i in 0..16 {
            xw[i] = if RM16_CODEWORDS[1][i] == 1 { 0.98 } else { 0.02 };
        }
        let (zw, kw) = nearest_bw16(xw);
        assert_eq!(kw, 1);
        assert_eq!(bw16_shell_index(&zw), 2);
        assert_eq!(zw, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);

        // Verify 24D Bosonic String Theory Leech Lattice Lambda_24 exact MOG ML decoder:
        // 1) All 4,096 Golay codewords have exact Hamming counts (1, 759, 2576, 759, 1)
        let mut h0 = 0usize;
        let mut h8 = 0usize;
        let mut h12 = 0usize;
        let mut h16 = 0usize;
        let mut h24 = 0usize;
        for idx in 0..4096u16 {
            let cw = golay_codeword_from_mog(idx);
            let s: usize = cw.iter().map(|&b| b as usize).sum();
            match s {
                0 => h0 += 1,
                8 => h8 += 1,
                12 => h12 += 1,
                16 => h16 += 1,
                24 => h24 += 1,
                _ => panic!("invalid Golay Hamming count {s}"),
            }
        }
        assert_eq!((h0, h8, h12, h16, h24), (1, 759, 2576, 759, 1));

        // 2) Known minimum-shell m=2 (||z||^2 = 32) odd vector (-3, 1, 1, ..., 1)
        let mut x_odd = [1.02f64; 24];
        x_odd[0] = -2.95;
        let (z_odd, half_odd, mog_odd) = nearest_leech24(x_odd);
        assert_eq!(half_odd, 1);
        assert_eq!(mog_odd, 0);
        assert_eq!(leech24_shell_index(&z_odd), 2);
        assert_eq!(z_odd[0], -3);
        for &zi in &z_odd[1..] {
            assert_eq!(zi, 1);
        }

        // 3) Known minimum-shell m=2 (||z||^2 = 32) even vector (4, -4, 0..0)
        let mut x_ev = [0.01f64; 24];
        x_ev[0] = 3.92;
        x_ev[1] = -4.08;
        let (z_ev, half_ev, mog_ev) = nearest_leech24(x_ev);
        assert_eq!(half_ev, 0);
        assert_eq!(mog_ev, 0);
        assert_eq!(leech24_shell_index(&z_ev), 2);
        assert_eq!(z_ev[0], 4);
        assert_eq!(z_ev[1], -4);
    }

    #[test]
    fn unitary_space_folding_operators_are_exact_isometries_with_exact_inverse() {
        let mut v = [0.0f32; 256];
        for i in 0..256 {
            v[i] = ((i as f32) * 0.173).sin() + 0.5 * ((i as f32) * 0.071).cos();
        }
        let orig = v;
        let mut angles = [0.0f64; SLOTS];
        for i in 0..SLOTS {
            angles[i] = 0.4 * ((i as f64) * 0.37 - 1.5);
        }

        apply_mera_disentangler(&mut v, &angles, false);
        apply_spacetime_exchange(&mut v, &angles, false);
        apply_torus_fold(&mut v, 7, false);
        apply_anyon_braid(&mut v, &angles, false);
        apply_rf_airy_dispersion(&mut v, &angles, false);

        assert!(relative_norm_err_f32(&orig, &v) < 1e-5);

        apply_rf_airy_dispersion(&mut v, &angles, true);
        apply_anyon_braid(&mut v, &angles, true);
        apply_torus_fold(&mut v, 7, true);
        apply_spacetime_exchange(&mut v, &angles, true);
        apply_mera_disentangler(&mut v, &angles, true);

        let max_err = orig
            .iter()
            .zip(v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "inverse fold error {max_err}");
    }

    #[test]
    fn cosmos_state_conserves_all_invariants_across_cycles() {
        let mut st = CosmosState::new(77);
        let mut va = [0.0; SLOTS];
        let mut vb = [0.0; SLOTS];
        for i in 0..SLOTS {
            va[i] = 0.5 + ((i * 5) % 9) as f64 * 0.25;
            vb[i] = if i == 3 || i == 11 { 5.2 } else { 0.4 + 0.05 * (i as f64) };
        }
        for _ in 0..6 {
            st.apply_perception(&va, &vb, false);
            st.apply_qit_top(QuantumBaseMode::QuantumDerived);
            st.apply_info_theory();
            st.apply_immune(QuantumBaseMode::QuantumDerived);
            st.apply_bio_vein();
            st.apply_chemistry();
            st.apply_astro_virial();
            st.apply_mechanics(QuantumBaseMode::QuantumDerived);
            st.apply_cognition();
            st.apply_thermo(ThermalRegime::HotColdCycle, QuantumBaseMode::QuantumDerived);
            st.apply_chaos(ChaosMode::DualLow015, QuantumBaseMode::QuantumDerived);
            st.apply_qit_bottom(QuantumBaseMode::QuantumDerived, true);
        }
        st.validate().unwrap();
        assert!(st.max_trace_err < 1e-12);
        assert!(st.max_herm_err < 1e-12);
        assert!(st.max_kraus_err < 1e-12);
        assert!(st.max_chem_err < 1e-12);
        assert!(st.max_metab_err < 1e-12);
        assert!(st.max_simplex_err < 1e-12);
        assert!(st.min_eig_seen >= -1e-10);
        assert!(fabs(st.conformal_metric.iter().sum::<f64>() - (SLOTS as f64)) < 1e-12);
    }

    #[test]
    fn projective_reverse_cholesky_schur_and_waterfill_are_exact() {
        const N: usize = 48;
        let mut h = [0.0f64; N * N];
        // Build a strongly anisotropic correlated SPD metric `H = A * A^T + 0.05 * I`
        let mut a = [0.0f64; N * N];
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        for i in 0..N {
            let decay = if i < 12 { 3.0 } else { 0.4 };
            for j in 0..N {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                a[i * N + j] = u * decay;
            }
        }
        for i in 0..N {
            for j in 0..N {
                let mut s = 0.0;
                for k in 0..N {
                    s += a[i * N + k] * a[j * N + k];
                }
                if i == j {
                    s += 0.05;
                }
                h[i * N + j] = s;
            }
        }

        let mut uh = [0.0f64; N * N];
        let mut u = [0.0f64; N * N];
        reverse_cholesky_upper(&h, N, 0.02, &mut uh).unwrap();
        invert_upper_triangular(&uh, N, &mut u).unwrap();

        let mut diag_sum = 0.0;
        for i in 0..N {
            diag_sum += h[i * N + i];
        }
        let damp = 0.02 * (diag_sum / (N as f64));

        // 1) Verify `U_H * U_H^T == H_d` to <= 1e-12
        let mut max_err_uh = 0.0f64;
        for i in 0..N {
            for j in 0..N {
                let mut s = 0.0;
                for k in 0..N {
                    s += uh[i * N + k] * uh[j * N + k];
                }
                let tgt = h[i * N + j] + if i == j { damp } else { 0.0 };
                let e = fabs(s - tgt);
                if e > max_err_uh {
                    max_err_uh = e;
                }
            }
        }
        assert!(max_err_uh < 1e-12, "max_err_uh={max_err_uh}");

        // 2) Verify `U_H * U == I` and exact Schur-complement nullspace equation:
        //    For block `0..24`, `K_b = U_{H,00} * U_{0,1}` must satisfy `K_b * H_{d,11} + H_{d,01} == 0`!
        let mut k_mat = [0.0f64; 24 * 24];
        schur_block_projector(&uh, &u, N, 0, 24, &mut k_mat);
        let mut max_schur_err = 0.0f64;
        for i in 0..24 {
            for j in 0..24 {
                let mut acc = h[i * N + (24 + j)];
                for m in 0..24 {
                    let h11 = h[(24 + m) * N + (24 + j)] + if m == j { damp } else { 0.0 };
                    acc += k_mat[i * 24 + m] * h11;
                }
                let e = fabs(acc);
                if e > max_schur_err {
                    max_schur_err = e;
                }
            }
        }
        assert!(max_schur_err < 1e-12, "max_schur_err={max_schur_err}");

        // 3) Verify conformal Riemannian water-filling conserves exact geometric mean (`mean(ln(s)) == 0`)
        let mut imp = [0.0f64; N];
        let mut scales = [0.0f64; N];
        schur_conditional_importance(&uh, N, &mut imp);
        conformal_riemannian_waterfill(&imp, 0.5, 0.5, 2.0, &mut scales);
        let mut sum_ln = 0.0;
        for &s in &scales {
            sum_ln += crate::math::ln_f64(s);
        }
        assert!(fabs(sum_ln / (N as f64)) < 1e-11);

        // 4) Verify RMT Empirical-Bayes Wiener metric shrinkage:
        //    - Pure finite-sample noise (off-diag ~ 1/sqrt(n_samples)) shrinks to diagonal (`tau -> 1.0`)
        //    - Strong low-rank correlation (`h` above) preserves off-diagonal structure (`tau < 0.1`)
        let mut h_shrunk = [0.0f64; N * N];
        let tau_sig = rmt_shrink_metric_toward_diag(&h, N, 10000, &mut h_shrunk);
        assert!(tau_sig < 0.05, "expected small tau on structured metric, got {tau_sig}");
        let mut h_noise = [0.0f64; N * N];
        for i in 0..N {
            h_noise[i * N + i] = 1.0;
            for j in (i + 1)..N {
                let sgn = if ((i * 13 + j * 7) & 1) == 0 { 1.0 } else { -1.0 };
                let v = sgn * 0.008; // rms < 1/sqrt(10000) = 0.01
                h_noise[i * N + j] = v;
                h_noise[j * N + i] = v;
            }
        }
        let tau_noise = rmt_shrink_metric_toward_diag(&h_noise, N, 10000, &mut h_shrunk);
        assert!(tau_noise > 0.99, "expected full shrinkage on MP noise, got {tau_noise}");
        assert!(fabs(h_shrunk[1]) < 1e-12);
    }
}
