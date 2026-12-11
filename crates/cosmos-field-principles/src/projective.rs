//! Pure `#![no_std]` zero-dependency Projective Riemannian Geometry & Oblique Nullspace
//! Projection operators (Reverse-Cholesky metric factorization, Schur-complement oblique
//! error-feedback projection, and geometric-mean-conserving conformal Riemannian water-filling).
//! Rule 1: intrinsic geometric laws only; zero task rules or domain policies.

#![allow(clippy::needless_range_loop)]

use crate::math::{exp_f64, ln_f64, sqrt_f64};

/// Exact Reverse-Cholesky upper-triangular factorization of a symmetric positive-definite
/// Riemannian metric `H_d = H + (damp_rel * mean_diag) * I = U_H * U_H^T`, where `U_H` is
/// upper-triangular (`U_H[i, j] = 0` for `i > j`).
///
/// Both `h_spd` and `out_uh` are row-major `n x n` slices.
pub fn reverse_cholesky_upper(
    h_spd: &[f64],
    n: usize,
    damp_rel: f64,
    out_uh: &mut [f64],
) -> Result<(), &'static str> {
    if n == 0 || h_spd.len() < n * n || out_uh.len() < n * n {
        return Err("invalid buffer dimensions for reverse_cholesky_upper");
    }
    let mut diag_sum = 0.0f64;
    for i in 0..n {
        let d = h_spd[i * n + i];
        if !d.is_finite() {
            return Err("non-finite metric diagonal");
        }
        diag_sum += d;
    }
    let mean_diag = (diag_sum / (n as f64)).max(1.0e-12);
    let damp = damp_rel.max(0.0) * mean_diag;

    for x in out_uh[..n * n].iter_mut() {
        *x = 0.0;
    }

    for k in (0..n).rev() {
        let row_k = k * n;
        let mut s_diag = h_spd[row_k + k] + damp;
        for m in (k + 1)..n {
            let v = out_uh[row_k + m];
            s_diag -= v * v;
        }
        if !s_diag.is_finite() || s_diag <= 1.0e-18 {
            return Err("metric not strictly positive definite after damping");
        }
        let ukk = sqrt_f64(s_diag);
        out_uh[row_k + k] = ukk;
        let inv_ukk = 1.0 / ukk;

        for i in 0..k {
            let row_i = i * n;
            let mut s = 0.5 * (h_spd[row_i + k] + h_spd[row_k + i]);
            for m in (k + 1)..n {
                s -= out_uh[row_i + m] * out_uh[row_k + m];
            }
            out_uh[row_i + k] = s * inv_ukk;
        }
    }
    Ok(())
}

/// Exact inverse of an upper-triangular factor `U_H` (`U = U_H^{-1}`, also upper-triangular),
/// yielding `U^T * U = (U_H * U_H^T)^{-1} = H_d^{-1}`.
pub fn invert_upper_triangular(
    uh: &[f64],
    n: usize,
    out_u: &mut [f64],
) -> Result<(), &'static str> {
    if n == 0 || uh.len() < n * n || out_u.len() < n * n {
        return Err("invalid buffer dimensions for invert_upper_triangular");
    }
    for x in out_u[..n * n].iter_mut() {
        *x = 0.0;
    }
    for j in 0..n {
        let diag = uh[j * n + j];
        if !diag.is_finite() || diag.abs() <= 1.0e-18 {
            return Err("singular upper-triangular factor");
        }
        out_u[j * n + j] = 1.0 / diag;
        for i in (0..j).rev() {
            let row_i = i * n;
            let mut acc = 0.0f64;
            for m in (i + 1)..=j {
                acc += uh[row_i + m] * out_u[m * n + j];
            }
            out_u[row_i + j] = -acc / uh[row_i + i];
        }
    }
    Ok(())
}

/// Exact Block Schur-Complement Oblique Nullspace Projector for block `[c0..c1)`:
/// `K_b = U_{H, bb} * U_{b, >b} = -H_{b, >b} * H_{>b, >b}^{-1}` of shape `(c1 - c0) x (n - c1)`.
///
/// Projecting a block quantization residual `E_b` onto remaining coordinates via
/// `X_{>b} += E_b * K_b` exactly annihilates the active-subspace metric error gradient.
pub fn schur_block_projector(
    uh: &[f64],
    u: &[f64],
    n: usize,
    c0: usize,
    c1: usize,
    out_k: &mut [f64],
) {
    let blk = c1 - c0;
    let rem = n - c1;
    if blk == 0 || rem == 0 {
        return;
    }
    for r in 0..blk {
        let uh_row = (c0 + r) * n;
        let out_row = r * rem;
        for c in 0..rem {
            out_k[out_row + c] = 0.0;
        }
        // `U_H` is upper-triangular, so `m` only runs from `r` to `blk - 1`.
        for m in r..blk {
            let a = uh[uh_row + (c0 + m)];
            if a == 0.0 {
                continue;
            }
            let u_row = (c0 + m) * n + c1;
            for c in 0..rem {
                out_k[out_row + c] += a * u[u_row + c];
            }
        }
    }
}

/// Extracts exact conditional Schur-complement curvature `imp[j] = U_H[j, j]^2 = 1 / U[j, j]^2`
/// for every coordinate `j in 0..n`.
pub fn schur_conditional_importance(uh: &[f64], n: usize, out_imp: &mut [f64]) {
    for j in 0..n {
        let d = uh[j * n + j];
        out_imp[j] = (d * d).max(1.0e-18);
    }
}

/// Pure geometric-mean-conserving conformal Riemannian water-filling step-size scales:
/// `s_j = (imp_j / geom_mean(imp))^{-alpha_strength / 2}` clamped to `[min_scale, max_scale]`
/// and iteratively re-centered in log-space so `mean(ln(s_j)) == 0.0` (zero net rate drift).
///
/// When `imp` is uniform (`H = I`) or `alpha_strength <= 0`, every `out_scale[j] == 1.0`.
pub fn conformal_riemannian_waterfill(
    imp: &[f64],
    alpha_strength: f64,
    min_scale: f64,
    max_scale: f64,
    out_scale: &mut [f64],
) {
    let n = imp.len().min(out_scale.len());
    if n == 0 {
        return;
    }
    if alpha_strength <= 0.0 {
        for j in 0..n {
            out_scale[j] = 1.0;
        }
        return;
    }
    let ln_min = ln_f64(min_scale.max(1.0e-6));
    let ln_max = ln_f64(max_scale.max(min_scale + 1.0e-6));

    let mut mean_ln_imp = 0.0f64;
    for j in 0..n {
        mean_ln_imp += ln_f64(imp[j].max(1.0e-18));
    }
    mean_ln_imp /= n as f64;

    // Initial unconstrained log-scales: `-0.5 * alpha * (ln(imp_j) - mean(ln(imp)))`
    let mut shift = 0.0f64;
    for _ in 0..16 {
        let mut sum_ln = 0.0f64;
        for j in 0..n {
            let raw = -0.5 * alpha_strength * (ln_f64(imp[j].max(1.0e-18)) - mean_ln_imp) + shift;
            let cl = raw.clamp(ln_min, ln_max);
            out_scale[j] = cl;
            sum_ln += cl;
        }
        let mean_ln = sum_ln / (n as f64);
        if mean_ln.abs() < 1.0e-12 {
            break;
        }
        shift -= mean_ln;
    }
    for j in 0..n {
        out_scale[j] = exp_f64(out_scale[j]);
    }
}

/// Computes the intrinsic Jensen / Hadamard Spectral Flatness `kappa(H) in (0, 1]` of the
/// Schur conditional curvature vector (`geom_mean(imp) / arith_mean(imp)`).
///
/// Equals `1.0` for an isotropic flat metric (`H = I`) and decreases monotonically as metric
/// anisotropy concentrates energy onto a lower-dimensional active subspace.
pub fn riemannian_spectral_flatness(imp: &[f64]) -> f64 {
    if imp.is_empty() {
        return 1.0;
    }
    let n = imp.len() as f64;
    let mut sum_arith = 0.0f64;
    let mut sum_ln = 0.0f64;
    for &v in imp {
        let vp = v.max(1.0e-18);
        sum_arith += vp;
        sum_ln += ln_f64(vp);
    }
    let arith = (sum_arith / n).max(1.0e-18);
    let geom = exp_f64(sum_ln / n);
    (geom / arith).clamp(1.0e-6, 1.0)
}

/// Exact Random-Matrix-Theory (Ledoit-Wolf / Schafer-Strimmer) Empirical-Bayes Wiener
/// shrinkage of an empirical `n x n` Gram metric `h_spd` estimated from `n_samples` draws
/// toward its exact diagonal `diag(h_spd)`.
///
/// For uncorrelated coordinates, the finite-sample Marchenko-Pastur expected squared off-diagonal
/// correlation is `1 / n_samples`. Comparing this null variance to the observed mean squared
/// off-diagonal correlation yields the exact risk-minimizing shrinkage intensity
/// `tau = clamp((1 / n_samples) / mean_r2, 0.0, 1.0)`, preserving genuine low-rank off-diagonal
/// structure (`tau -> 0`) while annihilating spurious finite-sample inversion noise (`tau -> 1`).
/// Passing `n_samples == 0` denotes an exact noiseless analytical metric (`tau = 0`).
pub fn rmt_shrink_metric_toward_diag(
    h_spd: &[f64],
    n: usize,
    n_samples: usize,
    out: &mut [f64],
) -> f64 {
    if n == 0 || h_spd.len() < n * n || out.len() < n * n {
        return 0.0;
    }
    if n == 1 || n_samples == 0 {
        out[..n * n].copy_from_slice(&h_spd[..n * n]);
        return 0.0;
    }
    let mut sum_r2 = 0.0f64;
    let mut pairs = 0u64;
    for i in 0..n {
        let di = h_spd[i * n + i].max(1.0e-30);
        let ri = i * n;
        for j in (i + 1)..n {
            let dj = h_spd[j * n + j].max(1.0e-30);
            let hij = 0.5 * (h_spd[ri + j] + h_spd[j * n + i]);
            sum_r2 += (hij * hij) / (di * dj);
            pairs += 1;
        }
    }
    let mean_r2 = sum_r2 / (pairs.max(1) as f64);
    let null_r2 = 1.0 / (n_samples as f64);
    let tau = if mean_r2 > 1.0e-30 {
        (null_r2 / mean_r2).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let keep = 1.0 - tau;
    for i in 0..n {
        let ri = i * n;
        out[ri + i] = h_spd[ri + i];
        for j in (i + 1)..n {
            let v = keep * 0.5 * (h_spd[ri + j] + h_spd[j * n + i]);
            out[ri + j] = v;
            out[j * n + i] = v;
        }
    }
    tau
}

/// Applies the oblique nullspace residual projection onto one remaining coordinate slice:
/// `row_rem[c] += sum_{r=0..blk_len} err_blk[r] * k_mat[r * rem_len + c]`.
#[inline]
pub fn apply_oblique_residual_row(
    row_rem: &mut [f64],
    err_blk: &[f64],
    k_mat: &[f64],
    blk_len: usize,
    rem_len: usize,
) {
    for r in 0..blk_len {
        let e = err_blk[r];
        if e == 0.0 {
            continue;
        }
        let k_row = &k_mat[r * rem_len..(r + 1) * rem_len];
        for c in 0..rem_len {
            row_rem[c] += e * k_row[c];
        }
    }
}
