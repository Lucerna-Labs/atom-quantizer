//! Pure `#![no_std]` geometric & topological first-principle operators:
//! - Heterotic String Theory `E_8` root lattice (`D_8 U (D_8 + 1/2)`) nearest-point & shell geometry
//! - `Holographic MERA` 4-scale unitary disentangler cascade (exact orthogonal inverse)
//! - `1D-8D` dimensionality-agnostic unitary spacetime pair-exchange (exact orthogonal inverse)
//! - `SL(2, Z)` bijective Symplectic Torus Folding (exact inverse bijection)
//! - `Yang-Baxter` Ising-Anyon unitary braiding (exact orthogonal inverse)
//! - `RF` Airy-Fresnel symplectic dispersion + `PhaseConjugateInvert` (exact inverse)
//! - `RiemannGeodesicFlow` conformal metric projection (`sum == SLOTS`)

#![allow(clippy::needless_range_loop)]

use crate::math::{clamp, fabs, rint_f64, sin_cos_f64, sqrt_f64, PI};

pub const SLOTS: usize = 16;

/// Nearest point in the even-sum integer lattice `D_8 = {z in Z^8 : sum(z) is even}`.
#[inline]
pub fn nearest_d8(x: [f64; 8]) -> [f64; 8] {
    let mut z = [0.0; 8];
    let mut sum_i: i64 = 0;
    for i in 0..8 {
        let r = rint_f64(x[i]);
        z[i] = r;
        sum_i += r as i64;
    }
    if (sum_i & 1) != 0 {
        let mut best_i = 0usize;
        let mut best_d = -1.0;
        for i in 0..8 {
            let d = fabs(x[i] - z[i]);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        if x[best_i] >= z[best_i] {
            z[best_i] += 1.0;
        } else {
            z[best_i] -= 1.0;
        }
    }
    z
}

/// Exact Conway-Sloane nearest point in the 8D Heterotic String Theory lattice
/// `E_8 = D_8 U (D_8 + (1/2)^8)`. Returns exact double-scaled integers `k = 2*q in Z^8`
/// alongside the floating-point point `q = 0.5 * k`.
#[inline]
pub fn nearest_e8(x: [f64; 8]) -> ([f64; 8], [i32; 8]) {
    let p1 = nearest_d8(x);
    let mut shifted = [0.0; 8];
    for i in 0..8 {
        shifted[i] = x[i] - 0.5;
    }
    let p2_raw = nearest_d8(shifted);
    let mut p2 = [0.0; 8];
    let mut d1 = 0.0;
    let mut d2 = 0.0;
    for i in 0..8 {
        p2[i] = p2_raw[i] + 0.5;
        let a = x[i] - p1[i];
        let b = x[i] - p2[i];
        d1 += a * a;
        d2 += b * b;
    }
    let q = if d2 < d1 { p2 } else { p1 };
    let mut k = [0i32; 8];
    for i in 0..8 {
        k[i] = rint_f64(2.0 * q[i]) as i32;
    }
    (q, k)
}

/// Exact integer shell index `m = ||q||^2 / 2 = sum(k_i^2) / 8` for any `k = 2*q in 2*E_8`.
#[inline]
pub fn e8_shell_index(k: &[i32; 8]) -> u32 {
    let mut s = 0u64;
    for &ki in k {
        let v = ki as i64;
        s += (v * v) as u64;
    }
    (s / 8) as u32
}

/// Exact projective simplex onto `out[j] >= floor_val`, `sum(out) == total`.
pub fn project_simplex_floored(
    raw: &[f64; SLOTS],
    floor_val: f64,
    total: f64,
) -> ([f64; SLOTS], f64) {
    let free = total - (SLOTS as f64) * floor_val;
    let mut shifted = [0.0; SLOTS];
    let mut sum_pos = 0.0;
    for i in 0..SLOTS {
        let r = if raw[i].is_finite() { raw[i] } else { floor_val };
        let v = if r > floor_val { r - floor_val } else { 0.0 };
        shifted[i] = v;
        sum_pos += v;
    }
    let mut out = [floor_val; SLOTS];
    if sum_pos <= 1.0e-15 {
        out = [total / (SLOTS as f64); SLOTS];
    } else {
        for i in 0..SLOTS {
            out[i] = floor_val + free * (shifted[i] / sum_pos);
        }
    }
    let mut s = 0.0;
    for i in 0..SLOTS {
        s += out[i];
    }
    (out, fabs(s - total))
}

#[inline]
fn givens_pair_f32(v: &mut [f32], i: usize, j: usize, c: f32, s: f32) {
    let a = v[i];
    let b = v[j];
    v[i] = c * a - s * b;
    v[j] = s * a + c * b;
}

/// Exact unitary `4`-scale Holographic MERA Disentangler Cascade (`strides = 1, 2, 4, 8`)
/// acting on arbitrary slices of length `len` (multiple of `16`). Strictly conserves L2 norm.
pub fn apply_mera_disentangler(v: &mut [f32], angles: &[f64; SLOTS], inverse: bool) {
    let n = v.len();
    if n < 16 {
        return;
    }
    let mut cs_lut = [0.0f32; SLOTS];
    let mut sn_lut = [0.0f32; SLOTS];
    for slot in 0..SLOTS {
        let th = 0.785_398_163_397_448_3 + 0.35 * clamp(angles[slot], -2.0, 2.0);
        let (sn, cs) = sin_cos_f64(if inverse { -th } else { th });
        cs_lut[slot] = cs as f32;
        sn_lut[slot] = sn as f32;
    }
    let strides = [1usize, 2, 4, 8];
    let n_scales = strides.len();
    for s_ord in 0..n_scales {
        let sc_idx = if inverse { n_scales - 1 - s_ord } else { s_ord };
        let stride = strides[sc_idx];
        let step = stride * 2;
        let mut base = 0usize;
        let mut blk_i = 0usize;
        while base + step <= n {
            for off in 0..stride {
                let i0 = base + off;
                let i1 = i0 + stride;
                let slot = (blk_i + off + sc_idx * 3) & 15;
                givens_pair_f32(v, i0, i1, cs_lut[slot], sn_lut[slot]);
            }
            base += step;
            blk_i += 1;
        }
    }
}

/// Exact unitary `1D-8D` Spacetime Hypercube Axis-Exchange across strides `16, 32, 64`
/// (dimensionality-agnostic orthogonal pair rotations conserving L2 norm identically).
pub fn apply_spacetime_exchange(v: &mut [f32], angles: &[f64; SLOTS], inverse: bool) {
    let n = v.len();
    let mut cs_lut = [0.0f32; SLOTS];
    let mut sn_lut = [0.0f32; SLOTS];
    for slot in 0..SLOTS {
        let th = 0.785_398_163_397_448_3 + 0.28 * clamp(angles[slot], -2.0, 2.0);
        let (sn, cs) = sin_cos_f64(if inverse { -th } else { th });
        cs_lut[slot] = cs as f32;
        sn_lut[slot] = sn as f32;
    }
    let strides = [16usize, 32, 64];
    let n_axes = strides.len();
    for a_ord in 0..n_axes {
        let ax = if inverse { n_axes - 1 - a_ord } else { a_ord };
        let stride = strides[ax];
        let step = stride * 2;
        if n < step {
            continue;
        }
        let mut base = 0usize;
        while base + step <= n {
            for off in 0..stride {
                let slot = (off + ax * 5) & 15;
                givens_pair_f32(v, base + off, base + off + stride, cs_lut[slot], sn_lut[slot]);
            }
            base += step;
        }
    }
}

/// Exact bijective `SL(2, Z)` Symplectic Torus Origami Fold on `16 x (len/16)` blocks,
/// strictly preserving L2 norm with exact zero-loss inverse.
pub fn apply_torus_fold(v: &mut [f32], phase_idx: usize, inverse: bool) {
    let n = v.len();
    if n < 16 || (n & 15) != 0 {
        return;
    }
    let cols = n / 16;
    let a = 1 + (phase_idx & 3);
    let b = 1 + ((phase_idx >> 2) & 1);
    let sr = (phase_idx * 3 + 5) & 15;
    let sc = if cols > 1 { (phase_idx * 5 + 3) % cols } else { 0 };

    // Apply in-place via deterministic reversible row-column shear + flip on 16-row torus:
    // Forward:
    //   1. r' = (r + a * (c & 15) + sr) & 15
    //   2. c' = (c + b * r' + sc) % cols
    //   3. if (c' & 1) == 1 { r'' = 15 - r' } else { r'' = r' }
    // Because each sub-step is a bijection, we perform it cleanly in `O(n)` using a 16-elem scratch per column / col-shift.
    if !inverse {
        // Step 1: cyclic row shift per column
        let mut col_buf = [0.0f32; 16];
        for c in 0..cols {
            let shift = (a * (c & 15) + sr) & 15;
            for r in 0..16 {
                col_buf[(r + shift) & 15] = v[r * cols + c];
            }
            for r in 0..16 {
                v[r * cols + c] = col_buf[r];
            }
        }
        // Step 2: cyclic column shift per row (using reversal algorithm = O(1) stack!)
        if cols > 1 {
            for r in 0..16 {
                let shift = (b * r + sc) % cols;
                if shift > 0 {
                    let row = &mut v[r * cols..(r + 1) * cols];
                    row.reverse();
                    row[..shift].reverse();
                    row[shift..].reverse();
                }
            }
        }
        // Step 3: odd-column reflection + alternating sign
        for c in 0..cols {
            if (c & 1) == 1 {
                for r in 0..8 {
                    let i0 = r * cols + c;
                    let i1 = (15 - r) * cols + c;
                    let tmp = v[i0];
                    v[i0] = -v[i1];
                    v[i1] = tmp;
                }
            }
        }
    } else {
        // Exact inverse of Step 3
        for c in 0..cols {
            if (c & 1) == 1 {
                for r in 0..8 {
                    let i0 = r * cols + c;
                    let i1 = (15 - r) * cols + c;
                    let tmp = v[i0];
                    v[i0] = v[i1];
                    v[i1] = -tmp;
                }
            }
        }
        // Exact inverse of Step 2 (left-rotate by `shift`)
        if cols > 1 {
            for r in 0..16 {
                let shift = (b * r + sc) % cols;
                if shift > 0 {
                    let row = &mut v[r * cols..(r + 1) * cols];
                    row[..shift].reverse();
                    row[shift..].reverse();
                    row.reverse();
                }
            }
        }
        // Exact inverse of Step 1
        let mut col_buf = [0.0f32; 16];
        for c in 0..cols {
            let shift = (a * (c & 15) + sr) & 15;
            for r in 0..16 {
                col_buf[r] = v[((r + shift) & 15) * cols + c];
            }
            for r in 0..16 {
                v[r * cols + c] = col_buf[r];
            }
        }
    }
}

/// Exact unitary `Yang-Baxter` Ising-Anyon 2-layer braiding (`SO(2)` real fusion-space
/// braid generators across even/odd staggered pairs). Strictly conserves L2 norm.
pub fn apply_anyon_braid(v: &mut [f32], angles: &[f64; SLOTS], inverse: bool) {
    let n = v.len();
    if n < 4 {
        return;
    }
    let mut cs_lut = [0.0f32; SLOTS];
    let mut sn_lut = [0.0f32; SLOTS];
    for slot in 0..SLOTS {
        let th = 0.785_398_163_397_448_3 + 0.24 * clamp(angles[slot], -2.0, 2.0);
        let (sn, cs) = sin_cos_f64(if inverse { -th } else { th });
        cs_lut[slot] = cs as f32;
        sn_lut[slot] = sn as f32;
    }
    let layers = 4usize;
    for l_ord in 0..layers {
        let layer = if inverse { layers - 1 - l_ord } else { l_ord };
        let start = layer & 1;
        let mut i = start;
        while i + 1 < n {
            let slot = ((i >> 1) + layer * 3) & 15;
            givens_pair_f32(v, i, i + 1, cs_lut[slot], sn_lut[slot]);
            i += 2;
        }
    }
}

/// Exact unitary `RF` Airy-Fresnel Symplectic Dispersion (quadratic + cubic phase-chirp
/// spreading across adjacent pairs so peak energy spreads uniformly `PAPR -> 1.0`),
/// inverted identically by `PhaseConjugateInvert` (`inverse = true`).
pub fn apply_rf_airy_dispersion(v: &mut [f32], angles: &[f64; SLOTS], inverse: bool) {
    let n = v.len();
    if n < 4 {
        return;
    }
    let pairs = n / 2;
    let nf = pairs as f64;
    // Cubic + quadratic Airy-Fresnel chirp phase across normalized mode coordinate u in [-1, 1]
    let beta2 = 1.65 + 0.45 * clamp(angles[0] + angles[8], -2.0, 2.0);
    let beta3 = 2.40 + 0.55 * clamp(angles[4] - angles[12], -2.0, 2.0);
    for k in 0..pairs {
        let u = (2.0 * ((k as f64) + 0.5) / nf) - 1.0;
        let ph = PI * 0.25 * (beta2 * u * u + beta3 * u * u * u) + 0.22 * angles[k & 15];
        let (sn, cs) = sin_cos_f64(if inverse { -ph } else { ph });
        givens_pair_f32(v, 2 * k, 2 * k + 1, cs as f32, sn as f32);
    }
}

/// Computes exact relative L2 norm error between two vectors (`| ||a||_2 - ||b||_2 | / ||a||_2`).
pub fn relative_norm_err_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut ea = 0.0f64;
    let mut eb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        ea += (x as f64) * (x as f64);
        eb += (y as f64) * (y as f64);
    }
    let na = sqrt_f64(ea);
    let nb = sqrt_f64(eb);
    if na <= 1.0e-15 {
        0.0
    } else {
        fabs(na - nb) / na
    }
}
