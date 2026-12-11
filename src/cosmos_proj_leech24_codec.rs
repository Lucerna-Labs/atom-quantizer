//! Zero-GPU `ATQ-05` Projective Riemannian Geometry + Block-`24D` Oblique Nullspace Error-Feedback
//! Projection on the `24D` Bosonic String Theory Leech Lattice (`Lambda_24`) (`ATQ5`).
//!
//! Combines:
//! - Pure `#![no_std]` Reverse-Cholesky & Schur-complement Oblique Nullspace Projection (`K_b = U_{H,bb} * U_{b,>b}`)
//! - General-Relativity covariant metric pullback (`H' = Q_row^T * H * Q_row`) through chunk-uniform unitary
//!   Space-Folding + RF Airy-Fresnel Dispersion
//! - Exact geometric-mean-conserving Conformal Riemannian Water-Filling per `24D` column block (`block_delta_f16`)
//! - Exact `24D` Bosonic String Leech Lattice (`Lambda_24`) + Thermodynamic Helmholtz Free-Energy Relaxation
//! - Pure Random-Matrix Marchenko-Pastur Bose-Einstein Condensate (`BEC`) + persistent `12`-domain `CosmosEngine`
//! - Framed CRC-64 `.atq5` streaming container, blind disk verifier, and direct out-of-core streaming
//!   `.atq5` CPU SwiGLU GEMV (`<= 64 MiB` peak OS RSS, `0` GPU, bit-exact vs dense decode).

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use cosmos_field_engine::{
    apply_oblique_residual_row, conformal_riemannian_waterfill, helmholtz_relax_leech24,
    invert_upper_triangular, leech24_shell_index, nearest_leech24, reverse_cholesky_upper,
    riemannian_spectral_flatness, rmt_shrink_metric_toward_diag, schur_block_projector,
    schur_conditional_importance, ChaosMode, ChaosPosition, CompositionOrder, CosmosEngine,
    CosmosObservation, DomainMask, EngineConfig, QuantumBaseMode, ThermalRegime, SLOTS,
};

use crate::cosmos_codec::CosmosDiagnostics;
use crate::cosmos_leech24_codec::{
    decode_leech24_rans_ext, encode_leech24_rans_ext, extract_bec_modes_24, extract_dual_views,
    leech24_tables, BecCondensate24, LEECH_EXT_ESCAPE_SYM, LEECH_EXT_MAX_SHELL,
    LEECH_EXT_NUM_SYMS, LEECH_NUM_SYMS,
};
use crate::oq;
use crate::safetensors::{f16_to_f32, f32_to_f16};

pub const ATQ5_MAGIC: &[u8; 4] = b"ATQ5";
pub const ATQ5_VERSION: u32 = 5;

// ─────────────────────── Parallel Riemannian Metric & Oblique Projector ───────────────────────

/// Precomputed Riemannian metric & exact Reverse-Cholesky Oblique Nullspace Projector
/// for an input space of dimension `dim` (`cols`).
///
/// Stores `U_H` (`H_d = U_H * U_H^T`, upper-triangular) and `U = U_H^{-1}` (`U^T * U = H_d^{-1}`),
/// plus exact per-coordinate Schur conditional importance `schur_imp[j] = U_H[j, j]^2`.
#[derive(Clone, Debug)]
pub struct ProjectiveMetric {
    pub dim: usize,
    pub damp_rel: f64,
    pub is_identity: bool,
    /// Upper-triangular Reverse-Cholesky factor `U_H` (`dim x dim`, row-major).
    pub uh: Vec<f64>,
    /// Upper-triangular inverse `U = U_H^{-1}` (`dim x dim`, row-major).
    pub u_inv: Vec<f64>,
    /// Exact Schur conditional curvature `U_H[j, j]^2` (`len = dim`).
    pub schur_imp: Vec<f64>,
    /// Precomputed exact Block-`24D` Schur Oblique Nullspace Projectors `K_b = U_{H,bb} * U_{b,>b}`
    /// (`len = ceil(dim / 24)`). Precomputing once per metric eliminates redundant per-chunk work
    /// while remaining bit-exact with `schur_block_projector`.
    pub k_blocks: Vec<Vec<f64>>,
    /// Random-Matrix-Theory Empirical-Bayes Wiener off-diagonal shrinkage intensity `tau in [0, 1]`.
    pub rmt_tau: f64,
}

impl ProjectiveMetric {
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            damp_rel: 0.0,
            is_identity: true,
            uh: Vec::new(),
            u_inv: Vec::new(),
            schur_imp: vec![1.0; dim],
            k_blocks: Vec::new(),
            rmt_tau: 1.0,
        }
    }

    /// Factors an empirical `n x n` Gram metric estimated from `n_samples` observations after
    /// applying exact Random-Matrix-Theory (Ledoit-Wolf / Schafer-Strimmer) Empirical-Bayes Wiener
    /// off-diagonal shrinkage (`rmt_shrink_metric_toward_diag`). Passing `n_samples == 0` disables
    /// finite-sample shrinkage for exact analytical population metrics.
    pub fn from_empirical_gram(
        h_spd: &[f64],
        n: usize,
        n_samples: usize,
        damp_rel: f64,
        threads: usize,
    ) -> Result<Self, String> {
        if n == 0 || h_spd.len() != n * n {
            return Err("ProjectiveMetric::from_empirical_gram: bad matrix shape".into());
        }
        if n_samples == 0 {
            return Self::from_spd(h_spd, n, damp_rel, threads);
        }
        let mut h_shrunk = vec![0.0f64; n * n];
        let tau = rmt_shrink_metric_toward_diag(h_spd, n, n_samples, &mut h_shrunk);
        let mut pm = Self::from_spd(&h_shrunk, n, damp_rel, threads)?;
        pm.rmt_tau = tau;
        Ok(pm)
    }

    /// Factors an `n x n` symmetric positive-semidefinite metric `h_spd` in parallel across CPU
    /// threads using Blocked Reverse-Cholesky (block size `64`, calling `#![no_std]`
    /// `reverse_cholesky_upper` on every diagonal panel) + parallel Upper-Triangular Inversion.
    pub fn from_spd(h_spd: &[f64], n: usize, damp_rel: f64, threads: usize) -> Result<Self, String> {
        if n == 0 || h_spd.len() != n * n {
            return Err("ProjectiveMetric::from_spd: bad matrix shape".into());
        }
        let nw = threads.clamp(1, 24);
        let uh = if n <= 128 {
            let mut out = vec![0.0f64; n * n];
            reverse_cholesky_upper(h_spd, n, damp_rel, &mut out).map_err(|e| e.to_string())?;
            out
        } else {
            blocked_reverse_cholesky_par(h_spd, n, damp_rel, nw)?
        };
        let u_inv = if n <= 128 {
            let mut out = vec![0.0f64; n * n];
            invert_upper_triangular(&uh, n, &mut out).map_err(|e| e.to_string())?;
            out
        } else {
            invert_upper_triangular_par(&uh, n, nw)?
        };
        let mut schur_imp = vec![1.0f64; n];
        schur_conditional_importance(&uh, n, &mut schur_imp);

        // Precompute exact `24D` block Schur projectors `K_b` in parallel across CPU threads.
        let num_blocks = n.div_ceil(24);
        let mut k_blocks: Vec<Vec<f64>> = (0..num_blocks)
            .map(|b| {
                let c0 = b * 24;
                let c1 = (c0 + 24).min(n);
                vec![0.0f64; (c1 - c0) * (n - c1)]
            })
            .collect();
        let nw_blk = nw.min(num_blocks.max(1));
        let bpw = num_blocks.div_ceil(nw_blk);
        let uh_ref = &uh;
        let uinv_ref = &u_inv;
        std::thread::scope(|s| {
            let mut rest: &mut [Vec<f64>] = &mut k_blocks;
            for tid in 0..nw_blk {
                let b0 = tid * bpw;
                if b0 >= num_blocks {
                    break;
                }
                let take = bpw.min(num_blocks - b0);
                let (sl, tl) = rest.split_at_mut(take);
                rest = tl;
                s.spawn(move || {
                    for lb in 0..take {
                        let b = b0 + lb;
                        let c0 = b * 24;
                        let c1 = (c0 + 24).min(n);
                        if n > c1 {
                            schur_block_projector(uh_ref, uinv_ref, n, c0, c1, &mut sl[lb]);
                        }
                    }
                });
            }
        });

        Ok(Self {
            dim: n,
            damp_rel,
            is_identity: false,
            uh,
            u_inv,
            schur_imp,
            k_blocks,
            rmt_tau: 0.0,
        })
    }

    /// Computes exact `(0, 2)` covariant metric pullback `H' = Q^T * H * Q` where `Q` is the
    /// linear unitary operator `CosmosEngine::transform_manifold(v, angles, phase_idx, false)`,
    /// and returns the resulting `ProjectiveMetric` in the folded coordinate frame.
    pub fn covariant_pullback(
        h_spd: &[f64],
        n: usize,
        damp_rel: f64,
        engine: &CosmosEngine,
        angles: &[f64; SLOTS],
        phase_idx: usize,
        threads: usize,
    ) -> Result<Self, String> {
        if n == 0 || h_spd.len() != n * n {
            return Err("covariant_pullback: bad shape".into());
        }
        let nw = threads.clamp(1, 24).min(n);
        let rpw = n.div_ceil(nw);

        // Step 1: `T = H * Q` (apply unitary transform to each row of `H` in parallel)
        let mut t_mat = vec![0.0f64; n * n];
        std::thread::scope(|s| {
            let mut rest: &mut [f64] = &mut t_mat;
            for tid in 0..nw {
                let r0 = tid * rpw;
                if r0 >= n {
                    break;
                }
                let take = rpw.min(n - r0);
                let (sl, tl) = rest.split_at_mut(take * n);
                rest = tl;
                s.spawn(move || {
                    let mut buf = vec![0.0f32; n];
                    for lr in 0..take {
                        let src = &h_spd[(r0 + lr) * n..(r0 + lr + 1) * n];
                        for c in 0..n {
                            buf[c] = src[c] as f32;
                        }
                        engine.transform_manifold(&mut buf, angles, phase_idx, false);
                        let dst = &mut sl[lr * n..(lr + 1) * n];
                        for c in 0..n {
                            dst[c] = buf[c] as f64;
                        }
                    }
                });
            }
        });

        // Step 2: `T^T` -> apply `Q` to each row -> `(T^T * Q)^T = Q^T * T = Q^T * H * Q`
        let mut t_trans = vec![0.0f64; n * n];
        for r in 0..n {
            let rr = r * n;
            for c in 0..n {
                t_trans[c * n + r] = t_mat[rr + c];
            }
        }
        let mut h_prime = vec![0.0f64; n * n];
        std::thread::scope(|s| {
            let mut rest: &mut [f64] = &mut h_prime;
            for tid in 0..nw {
                let r0 = tid * rpw;
                if r0 >= n {
                    break;
                }
                let take = rpw.min(n - r0);
                let (sl, tl) = rest.split_at_mut(take * n);
                rest = tl;
                let tt_ref = &t_trans;
                s.spawn(move || {
                    let mut buf = vec![0.0f32; n];
                    for lr in 0..take {
                        let src = &tt_ref[(r0 + lr) * n..(r0 + lr + 1) * n];
                        for c in 0..n {
                            buf[c] = src[c] as f32;
                        }
                        engine.transform_manifold(&mut buf, angles, phase_idx, false);
                        let dst = &mut sl[lr * n..(lr + 1) * n];
                        for c in 0..n {
                            dst[c] = buf[c] as f64;
                        }
                    }
                });
            }
        });

        // Symmetrize `0.5 * (H' + H'^T)` against tiny f32 rounding asymmetry
        for r in 0..n {
            for c in (r + 1)..n {
                let avg = 0.5 * (h_prime[r * n + c] + h_prime[c * n + r]);
                h_prime[r * n + c] = avg;
                h_prime[c * n + r] = avg;
            }
        }
        Self::from_spd(&h_prime, n, damp_rel, threads)
    }

    /// Saves a precomputed `ProjectiveMetric` (`uh`, `schur_imp`, `k_blocks`) to a binary cache
    /// file so multi-GPU workers reuse the exact data-free `embed_tokens` Riemannian metric.
    pub fn save_cache(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("pm.tmp");
        let f = File::create(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        let mut w = BufWriter::with_capacity(4 << 20, f);
        w.write_all(b"PM05").map_err(|e| e.to_string())?;
        w.write_all(&(self.dim as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&self.damp_rel.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&self.rmt_tau.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.k_blocks.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        for &v in &self.uh {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &v in &self.schur_imp {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for kb in &self.k_blocks {
            w.write_all(&(kb.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            for &v in kb {
                w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())?;
        drop(w);
        fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(())
    }

    /// Loads a cached `ProjectiveMetric` saved by `save_cache`.
    pub fn load_cache(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(4 << 20, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"PM05" {
            return Err("bad ProjectiveMetric cache magic".into());
        }
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let dim = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let damp_rel = f64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let rmt_tau = f64::from_le_bytes(b8);
        r.read_exact(&mut b8).map_err(|e| e.to_string())?;
        let nb = u64::from_le_bytes(b8) as usize;

        let rd_f64_vec = |rd: &mut BufReader<File>, len: usize| -> Result<Vec<f64>, String> {
            let mut raw = vec![0u8; len * 8];
            rd.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let mut out = Vec::with_capacity(len);
            for chunk in raw.chunks_exact(8) {
                out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
            }
            Ok(out)
        };
        let uh = rd_f64_vec(&mut r, dim * dim)?;
        let schur_imp = rd_f64_vec(&mut r, dim)?;
        let mut k_blocks = Vec::with_capacity(nb);
        for _ in 0..nb {
            r.read_exact(&mut b8).map_err(|e| e.to_string())?;
            let kl = u64::from_le_bytes(b8) as usize;
            k_blocks.push(rd_f64_vec(&mut r, kl)?);
        }
        Ok(Self {
            dim,
            damp_rel,
            is_identity: false,
            uh,
            u_inv: Vec::new(),
            schur_imp,
            k_blocks,
            rmt_tau,
        })
    }
}

/// Optional device accelerator for the `ATQ-05` `24D` `Lambda_24` + Helmholtz (+ Oblique) inner loop.
/// Keeps `cosmos_proj_leech24_codec` 100% pure Rust with zero GPU linkage.
pub trait Atq5LatticeAccel {
    #[allow(clippy::too_many_arguments)]
    fn quantize_flat(
        &mut self,
        work: &[f32],
        block_delta: &[f32],
        block_hg: &[f32],
        block_temp: &[f32],
        shell_entropy: &[f32],
        c_rows: usize,
        cols: usize,
        num_blocks: usize,
        g_est: f32,
        use_helmholtz: bool,
    ) -> Result<(Vec<i16>, Vec<u16>, Vec<f32>, Vec<f32>), String>;

    #[allow(clippy::too_many_arguments)]
    fn quantize_oblique(
        &mut self,
        work: &[f32],
        block_delta: &[f32],
        block_hg: &[f32],
        block_temp: &[f32],
        shell_entropy: &[f32],
        c_rows: usize,
        cols: usize,
        num_blocks: usize,
        g_loop: f32,
        damp_fb: f32,
        use_helmholtz: bool,
        stride_r: usize,
    ) -> Result<(Vec<i16>, Vec<u16>, f64, f64), String>;

    /// Returns the `dim` (`cols`) currently uploaded in VRAM for oblique projection, if any.
    fn oblique_dim(&self) -> Option<usize>;
}

/// Blocked parallel Reverse-Cholesky (`H_d = U_H * U_H^T`, upper-triangular `U_H`).
fn blocked_reverse_cholesky_par(
    h_spd: &[f64],
    n: usize,
    damp_rel: f64,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let mut diag_sum = 0.0f64;
    for i in 0..n {
        diag_sum += h_spd[i * n + i];
    }
    let damp = damp_rel.max(1.0e-9) * (diag_sum / (n as f64)).max(1.0e-12);

    // Symmetrized damped working copy `a`
    let mut a = vec![0.0f64; n * n];
    for r in 0..n {
        let rr = r * n;
        a[rr + r] = h_spd[rr + r] + damp;
        for c in (r + 1)..n {
            let v = 0.5 * (h_spd[rr + c] + h_spd[c * n + r]);
            a[rr + c] = v;
            a[c * n + r] = v;
        }
    }

    let mut uh = vec![0.0f64; n * n];
    const BS: usize = 64;
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(BS);
        let blk = k1 - k0;

        // 1) Extract & factor diagonal panel `a[k0..k1, k0..k1]` via `#![no_std]` kernel (zero extra damp)
        let mut sub_h = vec![0.0f64; blk * blk];
        for r in 0..blk {
            sub_h[r * blk..(r + 1) * blk]
                .copy_from_slice(&a[(k0 + r) * n + k0..(k0 + r) * n + k1]);
        }
        let mut sub_u = vec![0.0f64; blk * blk];
        reverse_cholesky_upper(&sub_h, blk, 0.0, &mut sub_u).map_err(|e| e.to_string())?;
        for r in 0..blk {
            uh[(k0 + r) * n + k0..(k0 + r) * n + k1]
                .copy_from_slice(&sub_u[r * blk..(r + 1) * blk]);
        }

        if k0 == 0 {
            break;
        }

        // 2) Parallel panel solve: for each row `i in 0..k0`, solve `U_H[i, k0..k1] * sub_u^T = a[i, k0..k1]`
        let mut panel = vec![0.0f64; k0 * blk];
        let nw = threads.clamp(1, 24).min(k0);
        let rpw = k0.div_ceil(nw);
        std::thread::scope(|s| {
            let mut rest: &mut [f64] = &mut panel;
            for tid in 0..nw {
                let r0 = tid * rpw;
                if r0 >= k0 {
                    break;
                }
                let take = rpw.min(k0 - r0);
                let (sl, tl) = rest.split_at_mut(take * blk);
                rest = tl;
                let a_ref = &a;
                let su_ref = &sub_u;
                s.spawn(move || {
                    for lr in 0..take {
                        let gi = r0 + lr;
                        let dst = &mut sl[lr * blk..(lr + 1) * blk];
                        let src = &a_ref[gi * n + k0..gi * n + k1];
                        // `sub_u` is upper-triangular, so `sum_{m=c..blk} dst[m] * sub_u[c, m] = src[c]`
                        for c in (0..blk).rev() {
                            let mut acc = src[c];
                            let urow = &su_ref[c * blk..(c + 1) * blk];
                            for m in (c + 1)..blk {
                                acc -= dst[m] * urow[m];
                            }
                            dst[c] = acc / urow[c];
                        }
                    }
                });
            }
        });
        for i in 0..k0 {
            uh[i * n + k0..i * n + k1].copy_from_slice(&panel[i * blk..(i + 1) * blk]);
        }

        // 3) Parallel trailing symmetric update: `a[0..k0, 0..k0] -= panel * panel^T` (upper triangle + mirror)
        std::thread::scope(|s| {
            let mut rest: &mut [f64] = &mut a[..k0 * n];
            for tid in 0..nw {
                let r0 = tid * rpw;
                if r0 >= k0 {
                    break;
                }
                let take = rpw.min(k0 - r0);
                let (sl, tl) = rest.split_at_mut(take * n);
                rest = tl;
                let p_ref = &panel;
                s.spawn(move || {
                    for lr in 0..take {
                        let gi = r0 + lr;
                        let pi = &p_ref[gi * blk..(gi + 1) * blk];
                        let row_a = &mut sl[lr * n..(lr + 1) * n];
                        for j in gi..k0 {
                            let pj = &p_ref[j * blk..(j + 1) * blk];
                            let mut dot = 0.0f64;
                            for m in 0..blk {
                                dot += pi[m] * pj[m];
                            }
                            row_a[j] -= dot;
                        }
                    }
                });
            }
        });
        for i in 0..k0 {
            for j in (i + 1)..k0 {
                a[j * n + i] = a[i * n + j];
            }
        }
        k1 = k0;
    }
    Ok(uh)
}

/// Parallel exact inverse of upper-triangular `U_H` (`U = U_H^{-1}`).
fn invert_upper_triangular_par(uh: &[f64], n: usize, threads: usize) -> Result<Vec<f64>, String> {
    let mut inv_diag = vec![0.0f64; n];
    for i in 0..n {
        let d = uh[i * n + i];
        if !d.is_finite() || d.abs() <= 1.0e-18 {
            return Err("singular upper-triangular factor".into());
        }
        inv_diag[i] = 1.0 / d;
    }

    // Store column-by-column in parallel, then scatter into row-major `u`
    let nw = threads.clamp(1, 24).min(n);
    let mut cols_out: Vec<Vec<(usize, Vec<f64>)>> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for tid in 0..nw {
            let inv_d = &inv_diag;
            hs.push(s.spawn(move || {
                let mut my_cols = Vec::new();
                // Interleaved assignment balances triangular column workload across all threads!
                let mut j = tid;
                while j < n {
                    let mut col = vec![0.0f64; j + 1];
                    col[j] = inv_d[j];
                    for i in (0..j).rev() {
                        let row_i = &uh[i * n..i * n + j + 1];
                        let mut acc = 0.0f64;
                        for m in (i + 1)..=j {
                            acc += row_i[m] * col[m];
                        }
                        col[i] = -acc * inv_d[i];
                    }
                    my_cols.push((j, col));
                    j += nw;
                }
                my_cols
            }));
        }
        for h in hs {
            cols_out.push(h.join().unwrap());
        }
    });

    let mut u = vec![0.0f64; n * n];
    for part in cols_out {
        for (j, col) in part {
            for i in 0..=j {
                u[i * n + j] = col[i];
            }
        }
    }
    Ok(u)
}

// ─────────────────────── ATQ-05 Configuration & Chunk Representation ───────────────────────

#[derive(Clone, Copy, Debug)]
pub struct Atq5CodecConfig {
    /// Base `Lambda_24` spacing (`~0.365` targets `~2.04 bpw`, `~0.268` targets `~2.50 bpw`).
    pub base_delta: f32,
    /// Base Helmholtz Free-Energy temperature multiplier (`~0.11` at `2.04 bpw`).
    pub helmholtz_lambda: f64,
    /// Conformal Cosmos metric exponent (`~0.14`).
    pub conformal_beta: f32,
    /// Conformal Riemannian water-filling strength (`0.0` = off, `0.45` = default optimal).
    pub riemannian_alpha: f64,
    /// Enable exact Block-`24D` Schur-complement Oblique Nullspace Error-Feedback Projection.
    pub enable_oblique_proj: bool,
    /// Oblique residual feedback gain (`1.0` = exact Schur projection).
    pub oblique_damping: f64,
    /// Metric regularization relative damping (`~0.02`).
    pub metric_damp_rel: f64,
    pub enable_bec: bool,
    pub use_2d_mera: bool,
    pub use_cosmos_engine: bool,
    pub engine_cfg: EngineConfig,
}

impl Atq5CodecConfig {
    pub fn principal(
        order: CompositionOrder,
        base_delta: f32,
        helmholtz_lambda: f64,
        seed: u64,
    ) -> Self {
        Self {
            base_delta,
            helmholtz_lambda,
            conformal_beta: 0.14,
            riemannian_alpha: 0.45,
            enable_oblique_proj: true,
            oblique_damping: 1.0,
            metric_damp_rel: 0.02,
            enable_bec: true,
            use_2d_mera: true,
            use_cosmos_engine: true,
            engine_cfg: EngineConfig::nominal(order, seed),
        }
    }

    pub fn flat_leech24_control(base_delta: f32) -> Self {
        Self {
            base_delta,
            helmholtz_lambda: 0.0,
            conformal_beta: 0.0,
            riemannian_alpha: 0.0,
            enable_oblique_proj: false,
            oblique_damping: 0.0,
            metric_damp_rel: 0.02,
            enable_bec: false,
            use_2d_mera: false,
            use_cosmos_engine: false,
            engine_cfg: EngineConfig {
                order: CompositionOrder::OrderA,
                base_mode: QuantumBaseMode::NoBase,
                thermal: ThermalRegime::Nominal,
                chaos: ChaosMode::Off,
                chaos_pos: ChaosPosition::Late,
                domains: DomainMask {
                    perception: false,
                    info: false,
                    immune: false,
                    bio_vein: false,
                    chemistry: false,
                    astro_virial: false,
                    mechanics: false,
                    cognition: false,
                    thermo: false,
                    petz_heal: false,
                    space_fold: false,
                    rf_dispersion: false,
                },
                seed: 1,
            },
        }
    }
}

/// One `ATQ5` compressed chunk (`rows x cols`) stored block-aligned on `24`-column `Lambda_24`
/// blocks (`num_blocks = cols.div_ceil(24)`), carrying per-block Riemannian+Cosmos step sizes
/// `block_delta_f16` so decode and streaming CPU GEMV require zero projection overhead.
#[derive(Clone, Debug)]
pub struct Atq5Chunk {
    pub start_row: usize,
    pub rows: usize,
    pub cols: usize,
    pub phase_idx: u32,
    pub flags: u32,
    pub chunk_rms_f16: u16,
    pub global_gain_f16: u16,
    pub row_angles_f16: [u16; SLOTS],
    pub col_angles_f16: [u16; SLOTS],
    pub heal_gain_f16: [u16; SLOTS],
    /// Per-`24D`-block step sizes combining Riemannian water-filling and Cosmos conformal metric.
    pub block_delta_f16: Vec<u16>,
    pub bec: BecCondensate24,
    pub rans_freqs: [u16; LEECH_EXT_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 24]>,
}

impl Atq5Chunk {
    pub fn serialize_payload(&self) -> Vec<u8> {
        let bec_bytes = self.bec.wire_bytes();
        let cap = 64
            + SLOTS * 6
            + 4
            + self.block_delta_f16.len() * 2
            + bec_bytes
            + LEECH_EXT_NUM_SYMS * 2
            + self.rans_words.len() * 4
            + self.escapes.len() * 48;
        let mut b = Vec::with_capacity(cap);
        b.extend_from_slice(&(self.start_row as u32).to_le_bytes());
        b.extend_from_slice(&(self.rows as u32).to_le_bytes());
        b.extend_from_slice(&(self.cols as u32).to_le_bytes());
        b.extend_from_slice(&self.phase_idx.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b.extend_from_slice(&self.chunk_rms_f16.to_le_bytes());
        b.extend_from_slice(&self.global_gain_f16.to_le_bytes());
        for &a in &self.row_angles_f16 {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for &a in &self.col_angles_f16 {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for &h in &self.heal_gain_f16 {
            b.extend_from_slice(&h.to_le_bytes());
        }
        b.extend_from_slice(&(self.block_delta_f16.len() as u16).to_le_bytes());
        for &d in &self.block_delta_f16 {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&(self.bec.num_modes as u16).to_le_bytes());
        if self.bec.num_modes > 0 {
            for &u in &self.bec.u_f16 {
                b.extend_from_slice(&u.to_le_bytes());
            }
            for &s in &self.bec.v_scales_f16 {
                b.extend_from_slice(&s.to_le_bytes());
            }
            for &f in &self.bec.rans_freqs {
                b.extend_from_slice(&f.to_le_bytes());
            }
            b.extend_from_slice(&self.bec.rans_state.to_le_bytes());
            b.extend_from_slice(&(self.bec.rans_words.len() as u32).to_le_bytes());
            for &w in &self.bec.rans_words {
                b.extend_from_slice(&w.to_le_bytes());
            }
            b.extend_from_slice(&(self.bec.escapes.len() as u32).to_le_bytes());
            for esc in &self.bec.escapes {
                for &v in esc {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        for &f in &self.rans_freqs {
            b.extend_from_slice(&f.to_le_bytes());
        }
        b.extend_from_slice(&self.rans_state.to_le_bytes());
        b.extend_from_slice(&(self.rans_words.len() as u32).to_le_bytes());
        for &w in &self.rans_words {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b.extend_from_slice(&(self.escapes.len() as u32).to_le_bytes());
        for esc in &self.escapes {
            for &v in esc {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        b
    }

    pub fn wire_bytes(&self) -> usize {
        17 + 24
            + SLOTS * 6
            + 2
            + self.block_delta_f16.len() * 2
            + 2
            + self.bec.wire_bytes()
            + LEECH_EXT_NUM_SYMS * 2
            + 8
            + 4
            + self.rans_words.len() * 4
            + 4
            + self.escapes.len() * 48
    }

    pub fn deserialize_payload(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Cursor::new(bytes);
        let rd_u32 = |c: &mut Cursor<&[u8]>| -> Result<u32, String> {
            let mut buf = [0u8; 4];
            c.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(buf))
        };
        let rd_u16 = |c: &mut Cursor<&[u8]>| -> Result<u16, String> {
            let mut buf = [0u8; 2];
            c.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(u16::from_le_bytes(buf))
        };
        let rd_u64 = |c: &mut Cursor<&[u8]>| -> Result<u64, String> {
            let mut buf = [0u8; 8];
            c.read_exact(&mut buf).map_err(|e| e.to_string())?;
            Ok(u64::from_le_bytes(buf))
        };

        let start_row = rd_u32(&mut r)? as usize;
        let rows = rd_u32(&mut r)? as usize;
        let cols = rd_u32(&mut r)? as usize;
        let phase_idx = rd_u32(&mut r)?;
        let flags = rd_u32(&mut r)?;
        let chunk_rms_f16 = rd_u16(&mut r)?;
        let global_gain_f16 = rd_u16(&mut r)?;

        let mut row_angles_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            row_angles_f16[i] = rd_u16(&mut r)?;
        }
        let mut col_angles_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            col_angles_f16[i] = rd_u16(&mut r)?;
        }
        let mut heal_gain_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            heal_gain_f16[i] = rd_u16(&mut r)?;
        }
        let nb = rd_u16(&mut r)? as usize;
        let mut block_delta_f16 = Vec::with_capacity(nb);
        for _ in 0..nb {
            block_delta_f16.push(rd_u16(&mut r)?);
        }

        let n_bec = rd_u16(&mut r)? as usize;
        let bec = if n_bec > 0 {
            let mut u_f16 = Vec::with_capacity(n_bec * rows);
            for _ in 0..(n_bec * rows) {
                u_f16.push(rd_u16(&mut r)?);
            }
            let mut v_scales_f16 = Vec::with_capacity(n_bec);
            for _ in 0..n_bec {
                v_scales_f16.push(rd_u16(&mut r)?);
            }
            let mut rans_freqs = [0u16; LEECH_NUM_SYMS];
            for i in 0..LEECH_NUM_SYMS {
                rans_freqs[i] = rd_u16(&mut r)?;
            }
            let rans_state = rd_u64(&mut r)?;
            let nw = rd_u32(&mut r)? as usize;
            let mut rans_words = Vec::with_capacity(nw);
            for _ in 0..nw {
                rans_words.push(rd_u32(&mut r)?);
            }
            let ne = rd_u32(&mut r)? as usize;
            let mut escapes = Vec::with_capacity(ne);
            for _ in 0..ne {
                let mut esc = [0i16; 24];
                for j in 0..24 {
                    esc[j] = rd_u16(&mut r)? as i16;
                }
                escapes.push(esc);
            }
            BecCondensate24 {
                num_modes: n_bec,
                u_f16,
                v_scales_f16,
                rans_freqs,
                rans_state,
                rans_words,
                escapes,
            }
        } else {
            BecCondensate24::default()
        };

        let mut rans_freqs = [0u16; LEECH_EXT_NUM_SYMS];
        for i in 0..LEECH_EXT_NUM_SYMS {
            rans_freqs[i] = rd_u16(&mut r)?;
        }
        let rans_state = rd_u64(&mut r)?;
        let nw = rd_u32(&mut r)? as usize;
        let mut rans_words = Vec::with_capacity(nw);
        for _ in 0..nw {
            rans_words.push(rd_u32(&mut r)?);
        }
        let ne = rd_u32(&mut r)? as usize;
        let mut escapes = Vec::with_capacity(ne);
        for _ in 0..ne {
            let mut esc = [0i16; 24];
            for j in 0..24 {
                esc[j] = rd_u16(&mut r)? as i16;
            }
            escapes.push(esc);
        }

        Ok(Self {
            start_row,
            rows,
            cols,
            phase_idx,
            flags,
            chunk_rms_f16,
            global_gain_f16,
            row_angles_f16,
            col_angles_f16,
            heal_gain_f16,
            block_delta_f16,
            bec,
            rans_freqs,
            rans_state,
            rans_words,
            escapes,
        })
    }

    /// Blind deterministic decode of one `ATQ5` chunk (`rows x cols`) with zero projection overhead.
    pub fn decode_dense(&self) -> Result<Vec<f32>, String> {
        let tbl = leech24_tables();
        let num_blocks = self.cols.div_ceil(24);
        if self.block_delta_f16.len() != num_blocks {
            return Err("ATQ5 block_delta_f16 length mismatch".into());
        }
        let total_fibers = self.rows * num_blocks;
        let items = decode_leech24_rans_ext(
            &self.rans_freqs,
            self.rans_state,
            &self.rans_words,
            total_fibers,
        )?;

        let g_gain = f16_to_f32(self.global_gain_f16);
        let chunk_rms = f16_to_f32(self.chunk_rms_f16);
        let do_fold = (self.flags & 1) != 0;
        let do_rf = (self.flags & 2) != 0;
        let do_heal = (self.flags & 8) != 0;

        let mut heal_gain = [1.0f32; SLOTS];
        let mut row_angles = [0.0f64; SLOTS];
        let mut col_angles = [0.0f64; SLOTS];
        for i in 0..SLOTS {
            row_angles[i] = f16_to_f32(self.row_angles_f16[i]) as f64;
            col_angles[i] = f16_to_f32(self.col_angles_f16[i]) as f64;
            if do_heal {
                heal_gain[i] = f16_to_f32(self.heal_gain_f16[i]);
            }
        }
        let block_delta: Vec<f32> = self.block_delta_f16.iter().map(|&h| f16_to_f32(h)).collect();

        // Items are stored in block-major order: `for b in 0..num_blocks { for r in 0..rows { ... } }`
        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut esc_pos = 0usize;
        for b in 0..num_blocks {
            let c0 = b * 24;
            let lim = (self.cols - c0).min(24);
            let col_mid = (c0 + lim / 2).min(self.cols - 1);
            let cell = ((col_mid * SLOTS) / self.cols.max(1)).min(SLOTS - 1);
            let sc = block_delta[b] * g_gain * heal_gain[cell];
            for r in 0..self.rows {
                let (sym, idx) = items[b * self.rows + r];
                let z = if (sym as usize) <= LEECH_EXT_MAX_SHELL {
                    tbl.unrank(sym as usize, idx)?
                } else {
                    if esc_pos >= self.escapes.len() {
                        return Err("ATQ5 escape list underflow".into());
                    }
                    let e = self.escapes[esc_pos];
                    esc_pos += 1;
                    let mut zi = [0i32; 24];
                    for j in 0..24 {
                        zi[j] = e[j] as i32;
                    }
                    zi
                };
                let dst = &mut out[r * self.cols + c0..r * self.cols + c0 + lim];
                for j in 0..lim {
                    dst[j] = (z[j] as f32) * sc;
                }
            }
        }

        if do_fold || do_rf {
            let mut dec_cfg = EngineConfig::nominal(CompositionOrder::OrderA, 1);
            dec_cfg.domains.space_fold = do_fold;
            dec_cfg.domains.rf_dispersion = do_rf;
            let dec_eng = CosmosEngine::new(dec_cfg);
            let phase = self.phase_idx as usize;
            // Left-unitary inverse (`Q_left^T * W'`): preserves input Riemannian metric `H` identically!
            if self.rows >= 16 {
                let mut col_buf = vec![0.0f32; self.rows];
                for c in 0..self.cols {
                    for r in 0..self.rows {
                        col_buf[r] = out[r * self.cols + c];
                    }
                    dec_eng.transform_manifold(&mut col_buf, &col_angles, phase, true);
                    for r in 0..self.rows {
                        out[r * self.cols + c] = col_buf[r];
                    }
                }
            }
        }
        for x in &mut out {
            *x *= chunk_rms;
        }
        self.bec.add_decoded_into(&mut out, self.rows, self.cols)?;
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct Atq5Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub chunks: Vec<Atq5Chunk>,
    pub diagnostics: CosmosDiagnostics,
}

impl Atq5Matrix {
    pub fn wire_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.wire_bytes()).sum()
    }
    pub fn decode_dense(&self) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for ch in &self.chunks {
            out.extend_from_slice(&ch.decode_dense()?);
        }
        Ok(out)
    }
}

// ─────────────────────── Chunk & Matrix Projective Encoding ───────────────────────

fn rank_gpu_fibers_par(
    out_z: &[i16],
    out_meta: &[u16],
    num_blocks: usize,
    c_rows: usize,
    threads: usize,
) -> (Vec<(u8, u128)>, Vec<[i16; 24]>) {
    let tbl = leech24_tables();
    let nw = threads.clamp(1, 24).min(num_blocks.max(1));
    let bpw = num_blocks.div_ceil(nw);
    let mut parts: Vec<(Vec<(u8, u128)>, Vec<[i16; 24]>)> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for tid in 0..nw {
            let bs0 = tid * bpw;
            if bs0 >= num_blocks {
                continue;
            }
            let bs1 = (bs0 + bpw).min(num_blocks);
            hs.push(s.spawn(move || {
                let f0 = bs0 * c_rows;
                let f1 = bs1 * c_rows;
                let mut items = Vec::with_capacity(f1 - f0);
                let mut escs = Vec::new();
                let mut z32 = [0i32; 24];
                for fid in f0..f1 {
                    let zs = &out_z[fid * 24..(fid + 1) * 24];
                    for j in 0..24 {
                        z32[j] = zs[j] as i32;
                    }
                    let meta = out_meta[fid];
                    let half = ((meta >> 12) & 1) as u8;
                    let mog = meta & 0x0FFF;
                    if let Some((m_u, idx)) = tbl.rank_ext(&z32, half, mog) {
                        items.push((m_u as u8, idx));
                    } else {
                        items.push((LEECH_EXT_ESCAPE_SYM as u8, 0));
                        let mut e24 = [0i16; 24];
                        e24.copy_from_slice(zs);
                        escs.push(e24);
                    }
                }
                (items, escs)
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let mut final_items = Vec::with_capacity(num_blocks * c_rows);
    let mut final_escapes = Vec::new();
    for (it, es) in parts {
        final_items.extend_from_slice(&it);
        final_escapes.extend_from_slice(&es);
    }
    (final_items, final_escapes)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_chunk_atq5_with_metric_accel(
    w_chunk: &[f32],
    start_row: usize,
    c_rows: usize,
    cols: usize,
    cfg: &Atq5CodecConfig,
    engine: &mut CosmosEngine,
    row_angles_fixed: &[f64; SLOTS],
    row_phase_fixed: usize,
    metric_folded: &ProjectiveMetric,
    threads: usize,
    mut accel: Option<&mut dyn Atq5LatticeAccel>,
) -> Result<(Atq5Chunk, Option<CosmosObservation>, f64), String> {
    if cols % 16 != 0 {
        return Err(format!("cols {cols} must be a multiple of 16"));
    }
    let tbl = leech24_tables();

    let prof = std::env::var_os("ATQ5_PROFILE").is_some();
    let t_start = std::time::Instant::now();
    let mut work = w_chunk.to_vec();
    let bec = if cfg.enable_bec && cfg.use_cosmos_engine {
        extract_bec_modes_24(&mut work, c_rows, cols, 10, threads)
    } else {
        BecCondensate24::default()
    };
    let t_bec = t_start.elapsed().as_secs_f64() * 1000.0;
    let bec_bpw = ((bec.wire_bytes() as f64) * 8.0) / ((c_rows * cols).max(1) as f64);

    let sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms_raw = (sq / ((c_rows * cols).max(1) as f64)).sqrt() as f32;
    let chunk_rms_f16 = f32_to_f16(rms_raw);
    let chunk_rms_dec = f16_to_f32(chunk_rms_f16);
    let inv_rms = if chunk_rms_dec > 1e-12 {
        1.0 / chunk_rms_dec
    } else {
        0.0
    };
    for x in &mut work {
        *x *= inv_rms;
    }

    // Evolve persistent 12-domain CosmosEngine on this chunk (including metric curvature view)
    let (obs_opt, metric_cells, fe_temp, col_angles, heal) = if cfg.use_cosmos_engine {
        let (mut va, vb) = extract_dual_views(&work, c_rows, cols);
        if !metric_folded.is_identity {
            let cell_w = (cols / SLOTS).max(1);
            for s in 0..SLOTS {
                let c0 = s * cell_w;
                let c1 = ((s + 1) * cell_w).min(cols);
                let mut m_avg = 0.0f64;
                for c in c0..c1 {
                    m_avg += metric_folded.schur_imp[c];
                }
                m_avg = (m_avg / ((c1 - c0).max(1) as f64)).max(1e-12);
                va[s] *= m_avg.powf(0.12);
            }
        }
        let obs = engine
            .step(&va, &vb)
            .map_err(|e| format!("cosmos_field_engine error: {e}"))?;
        (
            Some(obs),
            obs.conformal_metric,
            obs.free_energy_temp,
            obs.transport_angles,
            obs.heal_gain,
        )
    } else {
        (None, [1.0; SLOTS], [1.0; SLOTS], [0.0; SLOTS], [1.0; SLOTS])
    };

    let do_fold = cfg.use_cosmos_engine
        && cfg.engine_cfg.domains.space_fold
        && cfg.engine_cfg.base_mode != QuantumBaseMode::BaseOnly;
    let do_rf = cfg.use_cosmos_engine
        && cfg.engine_cfg.domains.rf_dispersion
        && cfg.engine_cfg.base_mode != QuantumBaseMode::BaseOnly;
    let do_2d_mera = do_fold && cfg.use_2d_mera && c_rows >= 16;
    let do_heal = cfg.use_cosmos_engine && cfg.engine_cfg.domains.petz_heal;

    let mut flags = 0u32;
    if do_fold {
        flags |= 1;
    }
    if do_rf {
        flags |= 2;
    }
    if do_2d_mera {
        flags |= 4;
    }
    if do_heal {
        flags |= 8;
    }

    let mut max_unitary_err = 0.0f64;
    if (do_fold || do_rf) && c_rows >= 16 {
        let pre_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let nw = threads.clamp(1, 24).min(cols.max(1));
        let cpw = cols.div_ceil(nw);
        let eng_snap = engine.clone();
        let ca_copy = col_angles;
        // Cache-blocked Left-Unitary `SpaceFold + RF Dispersion` (`W' = Q_left * W`):
        // gathers 16 adjacent columns per L1 cache line into an L1-resident `[16][c_rows]` tile,
        // runs `transform_manifold` on contiguous vectors, and writes contiguous 16-float rows!
        let mut col_parts: Vec<(usize, Vec<f32>)> = Vec::with_capacity(nw);
        let work_ref = &work;
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let c0 = tid * cpw;
                if c0 >= cols {
                    continue;
                }
                let c1 = (c0 + cpw).min(cols);
                let eng_ref = &eng_snap;
                hs.push(s.spawn(move || {
                    let take = c1 - c0;
                    let mut local = vec![0.0f32; c_rows * take];
                    const TILE: usize = 16;
                    let mut tile = vec![0.0f32; TILE * c_rows];
                    let mut lc = 0usize;
                    while lc < take {
                        let w_tile = TILE.min(take - lc);
                        let gc = c0 + lc;
                        for r in 0..c_rows {
                            let src = &work_ref[r * cols + gc..r * cols + gc + w_tile];
                            for k in 0..w_tile {
                                tile[k * c_rows + r] = src[k];
                            }
                        }
                        for k in 0..w_tile {
                            eng_ref.transform_manifold(
                                &mut tile[k * c_rows..(k + 1) * c_rows],
                                &ca_copy,
                                row_phase_fixed,
                                false,
                            );
                        }
                        for r in 0..c_rows {
                            let dst = &mut local[r * take + lc..r * take + lc + w_tile];
                            for k in 0..w_tile {
                                dst[k] = tile[k * c_rows + r];
                            }
                        }
                        lc += w_tile;
                    }
                    (c0, local)
                }));
            }
            for h in hs {
                col_parts.push(h.join().unwrap());
            }
        });
        for (c0, local) in col_parts {
            let take = local.len() / c_rows;
            for r in 0..c_rows {
                work[r * cols + c0..r * cols + c0 + take]
                    .copy_from_slice(&local[r * take..(r + 1) * take]);
            }
        }
        let post_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if pre_norm_sq > 1e-12 {
            max_unitary_err =
                ((post_norm_sq.sqrt() - pre_norm_sq.sqrt()).abs()) / pre_norm_sq.sqrt();
        }
    }
    let t_fold = t_start.elapsed().as_secs_f64() * 1000.0;

    // Per-block Conformal Riemannian Water-Filling (`block_imp[b] = mean Schur importance on block b`)
    let num_blocks = cols.div_ceil(24);
    let mut block_imp = vec![1.0f64; num_blocks];
    if !metric_folded.is_identity {
        for b in 0..num_blocks {
            let c0 = b * 24;
            let c1 = (c0 + 24).min(cols);
            let mut s = 0.0f64;
            for c in c0..c1 {
                s += metric_folded.schur_imp[c];
            }
            block_imp[b] = (s / ((c1 - c0) as f64)).max(1e-18);
        }
    }
    let mut riemann_scale = vec![1.0f64; num_blocks];
    let mut flatness_scale = 1.0f64;
    if cfg.riemannian_alpha > 0.0 && !metric_folded.is_identity {
        let kappa = riemannian_spectral_flatness(&block_imp);
        let curv_gate = ((1.0 - kappa) / 0.12).clamp(0.0, 1.0);
        let alpha_eff = cfg.riemannian_alpha * curv_gate;
        if alpha_eff > 1.0e-6 {
            conformal_riemannian_waterfill(&block_imp, alpha_eff, 0.45, 2.50, &mut riemann_scale);
        }
        flatness_scale = kappa
            .powf(0.055 * alpha_eff.clamp(0.0, 1.0))
            .clamp(0.955, 1.0);
    }

    let rate_scale = 2.0f32.powf(0.58 * (bec_bpw as f32));
    let eff_base_delta = cfg.base_delta * rate_scale * (flatness_scale as f32);
    let mut row_angles_f16 = [0u16; SLOTS];
    let mut col_angles_f16 = [0u16; SLOTS];
    let mut heal_gain_f16 = [0u16; SLOTS];
    let mut heal_dec = [1.0f64; SLOTS];
    let mut cell_temp = [cfg.helmholtz_lambda; SLOTS];
    let mut cell_cosmos_mult = [1.0f64; SLOTS];

    let t_scale = (rate_scale as f64) * (rate_scale as f64);
    for i in 0..SLOTS {
        row_angles_f16[i] = f32_to_f16(row_angles_fixed[i] as f32);
        col_angles_f16[i] = f32_to_f16(col_angles[i] as f32);
        let h_val = if do_heal { heal[i] as f32 } else { 1.0 };
        heal_gain_f16[i] = f32_to_f16(h_val);
        heal_dec[i] = f16_to_f32(heal_gain_f16[i]) as f64;
        let m_i = (metric_cells[i] as f64).clamp(0.40, 2.50);
        cell_cosmos_mult[i] = if cfg.use_cosmos_engine && cfg.conformal_beta > 0.0 {
            1.0 / m_i.powf(cfg.conformal_beta as f64)
        } else {
            1.0
        };
        cell_temp[i] = cfg.helmholtz_lambda * t_scale * fe_temp[i];
    }

    let mut block_delta_f16 = vec![0u16; num_blocks];
    let mut block_delta = vec![0.0f64; num_blocks];
    let mut block_cell = vec![0usize; num_blocks];
    for b in 0..num_blocks {
        let c0 = b * 24;
        let lim = (cols - c0).min(24);
        let col_mid = (c0 + lim / 2).min(cols - 1);
        let cell = ((col_mid * SLOTS) / cols.max(1)).min(SLOTS - 1);
        block_cell[b] = cell;
        let d_raw = (eff_base_delta as f64) * cell_cosmos_mult[cell] * riemann_scale[b];
        let d16 = f32_to_f16((d_raw as f32).clamp(0.155, 3.0));
        block_delta_f16[b] = d16;
        block_delta[b] = (f16_to_f32(d16) as f64).max(1e-5);
    }

    let mut shell_entropy = [0.0f64; LEECH_EXT_NUM_SYMS];
    shell_entropy[0] = 2.5;
    for m in 1..=LEECH_EXT_MAX_SHELL {
        shell_entropy[m] = 3.0 + tbl.log2_total[m];
    }
    shell_entropy[LEECH_EXT_ESCAPE_SYM] = 384.0;

    let use_helmholtz = cfg.helmholtz_lambda > 0.0;
    let use_oblique = cfg.enable_oblique_proj && !metric_folded.is_identity;

    let block_delta_f32: Vec<f32> = block_delta.iter().map(|&v| v as f32).collect();
    let block_hg_f32: Vec<f32> = (0..num_blocks)
        .map(|b| heal_dec[block_cell[b]] as f32)
        .collect();
    let eff_bd = eff_base_delta as f64;
    let block_temp_f32: Vec<f32> = (0..num_blocks)
        .map(|b| (cell_temp[block_cell[b]] * (block_delta[b] / eff_bd).powi(2)) as f32)
        .collect();

    // Pass 0 (fast 4x subsampled estimate of shell entropy histogram & global gain `g_est`)
    let mut g_est = 1.0f64;
    if use_helmholtz || use_oblique {
        let mut tot_cnts = [0u32; LEECH_EXT_NUM_SYMS];
        let mut swq = 0.0f64;
        let mut sqq = 0.0f64;

        if let Some(gpu) = accel.as_deref_mut() {
            let n_sub = (0..c_rows).step_by(4).count().max(1);
            let mut sub_work = Vec::with_capacity(n_sub * cols);
            for r in (0..c_rows).step_by(4) {
                sub_work.extend_from_slice(&work[r * cols..(r + 1) * cols]);
            }
            let se_f32: Vec<f32> = shell_entropy.iter().map(|&v| v as f32).collect();
            let (oz, _om, dwq_v, dqq_v) = gpu.quantize_flat(
                &sub_work,
                &block_delta_f32,
                &block_hg_f32,
                &block_temp_f32,
                &se_f32,
                n_sub,
                cols,
                num_blocks,
                1.0,
                false,
            )?;
            for b in 0..num_blocks {
                let w_imp = block_imp[b];
                let base = b * n_sub;
                for sr in 0..n_sub {
                    let fid = base + sr;
                    let zs = &oz[fid * 24..(fid + 1) * 24];
                    let mut sq_z = 0u32;
                    for &v in zs {
                        let vi = v as i32;
                        sq_z = sq_z.wrapping_add((vi * vi) as u32);
                    }
                    let sh = ((sq_z >> 4) as usize).min(LEECH_EXT_ESCAPE_SYM);
                    tot_cnts[sh] += 1;
                    swq += w_imp * (dwq_v[fid] as f64);
                    sqq += w_imp * (dqq_v[fid] as f64);
                }
            }
        } else {
            let nw = threads.clamp(1, 24).min(c_rows.max(1));
            let rpw = c_rows.div_ceil(nw);
            let work_ref = &work;
            let bd_ref = &block_delta;
            let bc_ref = &block_cell;
            let bi_ref = &block_imp;
            let mut p0_parts: Vec<([u32; LEECH_EXT_NUM_SYMS], f64, f64)> = Vec::with_capacity(nw);
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nw);
                for tid in 0..nw {
                    let r0 = tid * rpw;
                    if r0 >= c_rows {
                        continue;
                    }
                    let r1 = (r0 + rpw).min(c_rows);
                    hs.push(s.spawn(move || {
                        let mut cnts = [0u32; LEECH_EXT_NUM_SYMS];
                        let mut dwq = 0.0f64;
                        let mut dqq = 0.0f64;
                        for r in (r0..r1).step_by(4) {
                            let row = &work_ref[r * cols..(r + 1) * cols];
                            for b in 0..num_blocks {
                                let c0 = b * 24;
                                let lim = (cols - c0).min(24);
                                let delta = bd_ref[b];
                                let hg = heal_dec[bc_ref[b]];
                                let w_imp = bi_ref[b];
                                let inv_d = 1.0 / delta;
                                let mut xs = [0.0f64; 24];
                                for j in 0..lim {
                                    xs[j] = (row[c0 + j] as f64) * inv_d;
                                }
                                let (z, _, _) = nearest_leech24(xs);
                                let sh = leech24_shell_index(&z) as usize;
                                cnts[sh.min(LEECH_EXT_ESCAPE_SYM)] += 1;
                                let sc = delta * hg;
                                for j in 0..lim {
                                    let qv = (z[j] as f64) * sc;
                                    dwq += w_imp * (row[c0 + j] as f64) * qv;
                                    dqq += w_imp * qv * qv;
                                }
                            }
                        }
                        (cnts, dwq, dqq)
                    }));
                }
                for h in hs {
                    p0_parts.push(h.join().unwrap());
                }
            });
            for (c, wq, qq) in p0_parts {
                for s_i in 0..LEECH_EXT_NUM_SYMS {
                    tot_cnts[s_i] += c[s_i];
                }
                swq += wq;
                sqq += qq;
            }
        }

        let nf = tot_cnts.iter().map(|&c| c as u64).sum::<u64>().max(1) as f64;
        for m in 0..=LEECH_EXT_MAX_SHELL {
            let p = ((tot_cnts[m] as f64) / nf).max(1e-7);
            shell_entropy[m] = -p.log2() + tbl.log2_total[m];
        }
        let pe = ((tot_cnts[LEECH_EXT_ESCAPE_SYM] as f64) / nf).max(1e-7);
        shell_entropy[LEECH_EXT_ESCAPE_SYM] = -pe.log2() + 384.0;
        if sqq > 1e-12 {
            g_est = (swq / sqq).clamp(0.55, 1.65);
        }
    }
    let t_p0 = t_start.elapsed().as_secs_f64() * 1000.0;

    let se_f32: Vec<f32> = shell_entropy.iter().map(|&v| v as f32).collect();
    let mut final_items: Vec<(u8, u128)> = Vec::with_capacity(c_rows * num_blocks);
    let mut final_escapes: Vec<[i16; 24]> = Vec::new();
    let global_gain_f16: u16;

    if use_oblique {
        let g_loop = if use_helmholtz { g_est } else { 1.0 };
        let stride_r = (c_rows / 32).max(1);
        let can_gpu_oblique = cols <= 4096
            && accel
                .as_deref()
                .and_then(|g| g.oblique_dim())
                .map(|d| d == cols)
                .unwrap_or(false);

        if can_gpu_oblique {
            let gpu = accel.unwrap();
            let (out_z, out_meta, dot_wq, dot_qq) = gpu.quantize_oblique(
                &work,
                &block_delta_f32,
                &block_hg_f32,
                &block_temp_f32,
                &se_f32,
                c_rows,
                cols,
                num_blocks,
                g_loop as f32,
                cfg.oblique_damping as f32,
                use_helmholtz,
                stride_r,
            )?;
            let (items, escs) = rank_gpu_fibers_par(&out_z, &out_meta, num_blocks, c_rows, threads);
            final_items = items;
            final_escapes = escs;
            let g_mmse = if dot_qq > 1e-12 {
                (dot_wq / dot_qq).clamp(0.55, 1.65)
            } else {
                g_loop
            };
            global_gain_f16 = f32_to_f16(g_mmse as f32);
        } else {
            let mut work_f64: Vec<f64> = work.iter().map(|&v| v as f64).collect();
            let mut q_rec_f64: Vec<f64> = vec![0.0f64; c_rows * cols];
            let nw = threads.clamp(1, 24).min(c_rows.max(1));
            let rpw = c_rows.div_ceil(nw);
            let damp_fb = cfg.oblique_damping;
            let se_ref = &shell_entropy;
            let k_blocks_ref = &metric_folded.k_blocks;
            let bd_ref = &block_delta;
            let bc_ref = &block_cell;

            let mut row_parts: Vec<(usize, Vec<(u8, u128)>, Vec<Vec<[i16; 24]>>)> =
                Vec::with_capacity(nw);
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nw);
                let mut rest_w: &mut [f64] = &mut work_f64;
                let mut rest_q: &mut [f64] = &mut q_rec_f64;
                for tid in 0..nw {
                    let r0 = tid * rpw;
                    if r0 >= c_rows {
                        break;
                    }
                    let take = rpw.min(c_rows - r0);
                    let (rows_sl, tl_w) = rest_w.split_at_mut(take * cols);
                    rest_w = tl_w;
                    let (q_sl, tl_q) = rest_q.split_at_mut(take * cols);
                    rest_q = tl_q;
                    hs.push(s.spawn(move || {
                        let mut items = vec![(0u8, 0u128); num_blocks * take];
                        let mut escs: Vec<Vec<[i16; 24]>> =
                            (0..num_blocks).map(|_| Vec::new()).collect();
                        let mut x24 = [0.0f64; 24];
                        let mut err_blk = [0.0f64; 24];
                        for lr in 0..take {
                            let row = &mut rows_sl[lr * cols..(lr + 1) * cols];
                            let qrow = &mut q_sl[lr * cols..(lr + 1) * cols];
                            for b in 0..num_blocks {
                                let c0 = b * 24;
                                let c1 = (c0 + 24).min(cols);
                                let lim = c1 - c0;
                                let rem = cols - c1;
                                let delta = bd_ref[b];
                                let cell = bc_ref[b];
                                let hg = heal_dec[cell];
                                let sc_unit = delta * hg;
                                let sc_loop = sc_unit * g_loop;
                                let temp_b = cell_temp[cell] * (delta / eff_bd).powi(2);

                                for j in 0..lim {
                                    x24[j] = row[c0 + j];
                                }
                                for j in lim..24 {
                                    x24[j] = 0.0;
                                }
                                let (z, half, mog, _) = if use_helmholtz {
                                    helmholtz_relax_leech24(x24, delta, g_loop * hg, temp_b, se_ref)
                                } else {
                                    let inv_d = 1.0 / sc_loop;
                                    let mut xs = [0.0f64; 24];
                                    for j in 0..lim {
                                        xs[j] = x24[j] * inv_d;
                                    }
                                    let (z0, h0, m0) = nearest_leech24(xs);
                                    let sh0 = leech24_shell_index(&z0);
                                    (z0, h0, m0, sh0)
                                };
                                if let Some((m_u, idx)) = tbl.rank_ext(&z, half, mog) {
                                    items[b * take + lr] = (m_u as u8, idx);
                                    for j in 0..lim {
                                        qrow[c0 + j] = (z[j] as f64) * sc_unit;
                                    }
                                    if rem > 0 {
                                        for j in 0..lim {
                                            err_blk[j] = damp_fb * ((z[j] as f64) * sc_loop - x24[j]);
                                        }
                                        apply_oblique_residual_row(
                                            &mut row[c1..cols],
                                            &err_blk[..lim],
                                            &k_blocks_ref[b],
                                            lim,
                                            rem,
                                        );
                                    }
                                } else {
                                    items[b * take + lr] = (LEECH_EXT_ESCAPE_SYM as u8, 0);
                                    let mut e24 = [0i16; 24];
                                    for j in 0..24 {
                                        e24[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                                    }
                                    escs[b].push(e24);
                                    for j in 0..lim {
                                        qrow[c0 + j] = (e24[j] as f64) * sc_unit;
                                    }
                                    if rem > 0 {
                                        for j in 0..lim {
                                            err_blk[j] = damp_fb * ((e24[j] as f64) * sc_loop - x24[j]);
                                        }
                                        apply_oblique_residual_row(
                                            &mut row[c1..cols],
                                            &err_blk[..lim],
                                            &k_blocks_ref[b],
                                            lim,
                                            rem,
                                        );
                                    }
                                }
                            }
                        }
                        (take, items, escs)
                    }));
                }
                for h in hs {
                    row_parts.push(h.join().unwrap());
                }
            });
            for b in 0..num_blocks {
                for (take, items, escs) in &row_parts {
                    final_items.extend_from_slice(&items[b * *take..(b + 1) * *take]);
                    final_escapes.extend_from_slice(&escs[b]);
                }
            }

            let sample_rows: Vec<usize> = (0..c_rows).step_by(stride_r).collect();
            let uh_ref = &metric_folded.uh;
            let work_ref = &work;
            let qrec_ref = &q_rec_f64;
            let nw_g = threads.clamp(1, 24).min(sample_rows.len().max(1));
            let spw = sample_rows.len().div_ceil(nw_g);
            let mut g_parts: Vec<(f64, f64)> = Vec::with_capacity(nw_g);
            std::thread::scope(|s| {
                let mut hs = Vec::with_capacity(nw_g);
                for tid in 0..nw_g {
                    let s0 = tid * spw;
                    if s0 >= sample_rows.len() {
                        break;
                    }
                    let s1 = (s0 + spw).min(sample_rows.len());
                    let rows_slice = &sample_rows[s0..s1];
                    hs.push(s.spawn(move || {
                        let mut dwq = 0.0f64;
                        let mut dqq = 0.0f64;
                        let mut wu = vec![0.0f64; cols];
                        let mut qu = vec![0.0f64; cols];
                        for &r in rows_slice {
                            wu.fill(0.0);
                            qu.fill(0.0);
                            let wrow = &work_ref[r * cols..(r + 1) * cols];
                            let qrow = &qrec_ref[r * cols..(r + 1) * cols];
                            for i in 0..cols {
                                let wi = wrow[i] as f64;
                                let qi = qrow[i];
                                let urow = &uh_ref[i * cols..(i + 1) * cols];
                                for c in i..cols {
                                    let uic = urow[c];
                                    wu[c] += wi * uic;
                                    qu[c] += qi * uic;
                                }
                            }
                            for c in 0..cols {
                                dwq += wu[c] * qu[c];
                                dqq += qu[c] * qu[c];
                            }
                        }
                        (dwq, dqq)
                    }));
                }
                for h in hs {
                    g_parts.push(h.join().unwrap());
                }
            });
            let (dot_wq, dot_qq) = g_parts
                .into_iter()
                .fold((0.0f64, 0.0f64), |a, b| (a.0 + b.0, a.1 + b.1));
            let g_mmse = if dot_qq > 1e-12 {
                (dot_wq / dot_qq).clamp(0.55, 1.65)
            } else {
                g_loop
            };
            global_gain_f16 = f32_to_f16(g_mmse as f32);
        }
    } else if let Some(gpu) = accel {
        let (out_z, out_meta, dwq_v, dqq_v) = gpu.quantize_flat(
            &work,
            &block_delta_f32,
            &block_hg_f32,
            &block_temp_f32,
            &se_f32,
            c_rows,
            cols,
            num_blocks,
            g_est as f32,
            use_helmholtz,
        )?;
        let (items, escs) = rank_gpu_fibers_par(&out_z, &out_meta, num_blocks, c_rows, threads);
        final_items = items;
        final_escapes = escs;
        let swq: f64 = dwq_v.iter().map(|&v| v as f64).sum();
        let sqq: f64 = dqq_v.iter().map(|&v| v as f64).sum();
        let g_fin = if sqq > 1e-12 {
            (swq / sqq).clamp(0.55, 1.65)
        } else {
            1.0
        };
        global_gain_f16 = f32_to_f16(g_fin as f32);
    } else {
        let nw = threads.clamp(1, 24).min(num_blocks.max(1));
        let bpw = num_blocks.div_ceil(nw);
        let work_ref = &work;
        let bd_ref = &block_delta;
        let bc_ref = &block_cell;
        let se_ref = &shell_entropy;

        #[allow(clippy::type_complexity)]
        let mut parts: Vec<(Vec<(u8, u128)>, Vec<[i16; 24]>, f64, f64)> = Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let bs0 = tid * bpw;
                if bs0 >= num_blocks {
                    continue;
                }
                let bs1 = (bs0 + bpw).min(num_blocks);
                hs.push(s.spawn(move || {
                    let mut items = Vec::with_capacity((bs1 - bs0) * c_rows);
                    let mut escs = Vec::new();
                    let mut dwq = 0.0f64;
                    let mut dqq = 0.0f64;
                    let mut x24 = [0.0f64; 24];
                    for b in bs0..bs1 {
                        let c0 = b * 24;
                        let lim = (cols - c0).min(24);
                        let delta = bd_ref[b];
                        let cell = bc_ref[b];
                        let hg = heal_dec[cell];
                        let temp_b = cell_temp[cell] * (delta / eff_bd).powi(2);
                        let sc = delta * hg;
                        for r in 0..c_rows {
                            let row = &work_ref[r * cols..(r + 1) * cols];
                            for j in 0..lim {
                                x24[j] = row[c0 + j] as f64;
                            }
                            for j in lim..24 {
                                x24[j] = 0.0;
                            }
                            let (z, half, mog, _) = if use_helmholtz {
                                helmholtz_relax_leech24(x24, delta, g_est * hg, temp_b, se_ref)
                            } else {
                                let inv_d = 1.0 / delta;
                                let mut xs = [0.0f64; 24];
                                for j in 0..lim {
                                    xs[j] = x24[j] * inv_d;
                                }
                                let (z0, h0, m0) = nearest_leech24(xs);
                                let sh0 = leech24_shell_index(&z0);
                                (z0, h0, m0, sh0)
                            };
                            for j in 0..lim {
                                let qv = (z[j] as f64) * sc;
                                dwq += x24[j] * qv;
                                dqq += qv * qv;
                            }
                            if let Some((m_u, idx)) = tbl.rank_ext(&z, half, mog) {
                                items.push((m_u as u8, idx));
                            } else {
                                items.push((LEECH_EXT_ESCAPE_SYM as u8, 0));
                                let mut e24 = [0i16; 24];
                                for j in 0..24 {
                                    e24[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                                }
                                escs.push(e24);
                            }
                        }
                    }
                    (items, escs, dwq, dqq)
                }));
            }
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });
        let mut swq = 0.0;
        let mut sqq = 0.0;
        for (it, es, wq, qq) in parts {
            final_items.extend_from_slice(&it);
            final_escapes.extend_from_slice(&es);
            swq += wq;
            sqq += qq;
        }
        let g_fin = if sqq > 1e-12 {
            (swq / sqq).clamp(0.55, 1.65)
        } else {
            1.0
        };
        global_gain_f16 = f32_to_f16(g_fin as f32);
    }

    let t_main = t_start.elapsed().as_secs_f64() * 1000.0;
    let (rans_freqs, rans_state, rans_words) = encode_leech24_rans_ext(&final_items);
    let t_end = t_start.elapsed().as_secs_f64() * 1000.0;
    if prof && start_row == 0 {
        eprintln!(
            "[prof] {}x{} oblique={} | bec={:.2}ms fold={:.2}ms p0={:.2}ms main+rank={:.2}ms rans={:.2}ms tot={:.2}ms",
            c_rows,
            cols,
            use_oblique,
            t_bec,
            t_fold - t_bec,
            t_p0 - t_fold,
            t_main - t_p0,
            t_end - t_main,
            t_end
        );
    }
    Ok((
        Atq5Chunk {
            start_row,
            rows: c_rows,
            cols,
            phase_idx: row_phase_fixed as u32,
            flags,
            chunk_rms_f16,
            global_gain_f16,
            row_angles_f16,
            col_angles_f16,
            heal_gain_f16,
            block_delta_f16,
            bec,
            rans_freqs,
            rans_state,
            rans_words,
            escapes: final_escapes,
        },
        obs_opt,
        max_unitary_err,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_matrix_atq5(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    cfg: &Atq5CodecConfig,
    engine: &mut CosmosEngine,
    h_spd_opt: Option<&[f64]>,
    precomputed_flat_metric: Option<&ProjectiveMetric>,
    threads: usize,
) -> Result<Atq5Matrix, String> {
    encode_matrix_atq5_accel(
        name,
        w,
        rows,
        cols,
        chunk_rows,
        cfg,
        engine,
        h_spd_opt,
        precomputed_flat_metric,
        threads,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn encode_matrix_atq5_accel(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    cfg: &Atq5CodecConfig,
    engine: &mut CosmosEngine,
    h_spd_opt: Option<&[f64]>,
    precomputed_flat_metric: Option<&ProjectiveMetric>,
    threads: usize,
    mut accel: Option<&mut dyn Atq5LatticeAccel>,
) -> Result<Atq5Matrix, String> {
    if w.len() != rows * cols {
        return Err(format!("encode_matrix_atq5 {name}: shape mismatch"));
    }

    let do_fold = cfg.use_cosmos_engine
        && cfg.engine_cfg.domains.space_fold
        && cfg.engine_cfg.base_mode != QuantumBaseMode::BaseOnly;
    let do_rf = cfg.use_cosmos_engine
        && cfg.engine_cfg.domains.rf_dispersion
        && cfg.engine_cfg.base_mode != QuantumBaseMode::BaseOnly;

    let mut row_angles_fixed = [0.0f64; SLOTS];
    if cfg.use_cosmos_engine && (do_fold || do_rf) {
        let probe_rows = chunk_rows.min(rows);
        let (va0, vb0) = extract_dual_views(&w[..probe_rows * cols], probe_rows, cols);
        let mut eng_peek = engine.clone();
        if let Ok(obs0) = eng_peek.step(&va0, &vb0) {
            row_angles_fixed = obs0.transport_angles;
        }
    }
    let row_phase_fixed = 0usize;

    let owned_metric: Option<ProjectiveMetric> = if precomputed_flat_metric.is_some() {
        None
    } else if let Some(h_spd) = h_spd_opt {
        Some(ProjectiveMetric::from_spd(
            h_spd,
            cols,
            cfg.metric_damp_rel,
            threads,
        )?)
    } else {
        None
    };

    let id_metric = ProjectiveMetric::identity(cols);
    let metric_ref: &ProjectiveMetric = if let Some(ref m) = owned_metric {
        m
    } else if let Some(pm) = precomputed_flat_metric {
        pm
    } else {
        &id_metric
    };

    let mut chunks = Vec::new();
    let mut diag = CosmosDiagnostics::default();
    let mut r = 0usize;
    while r < rows {
        let cr = chunk_rows.min(rows - r);
        let sub = &w[r * cols..(r + cr) * cols];
        let accel_reborrow: Option<&mut dyn Atq5LatticeAccel> = match accel.as_mut() {
            Some(g) => Some(&mut **g),
            None => None,
        };
        let (ch, obs_opt, u_err) = encode_chunk_atq5_with_metric_accel(
            sub,
            r,
            cr,
            cols,
            cfg,
            engine,
            &row_angles_fixed,
            row_phase_fixed,
            metric_ref,
            threads,
            accel_reborrow,
        )?;
        diag.chunks_evolved += 1;
        diag.max_unitary_err = diag.max_unitary_err.max(u_err);
        diag.escape_count += ch.escapes.len();
        if let Some(obs) = obs_opt {
            diag.max_trace_err = diag.max_trace_err.max(obs.max_trace_err);
            diag.max_herm_err = diag.max_herm_err.max(obs.max_herm_err);
            diag.min_eig_seen = diag.min_eig_seen.min(obs.min_eig_seen);
            diag.max_kraus_err = diag.max_kraus_err.max(obs.max_kraus_err);
            diag.max_chem_err = diag.max_chem_err.max(obs.max_chem_err);
            diag.max_metab_err = diag.max_metab_err.max(obs.max_metab_err);
            diag.max_simplex_err = diag.max_simplex_err.max(obs.max_simplex_err);
            diag.mean_immune_alarm += obs.immune_alarm;
            diag.mean_fidelity += obs.fidelity;
            diag.mean_bath_temp += obs.bath_temp;
        }
        chunks.push(ch);
        r += cr;
    }
    if diag.chunks_evolved > 0 {
        let d = diag.chunks_evolved as f64;
        diag.mean_immune_alarm /= d;
        diag.mean_fidelity /= d;
        diag.mean_bath_temp /= d;
    }

    Ok(Atq5Matrix {
        name: name.to_string(),
        rows,
        cols,
        chunks,
        diagnostics: diag,
    })
}

// ─────────────────────── Framed CRC-64 ATQ5 Container, Verifier, & Streaming GEMV ───────────────────────

pub struct Atq5StreamWriter {
    w: BufWriter<File>,
    bytes_written: u64,
}

impl Atq5StreamWriter {
    pub fn create(path: &Path) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut hdr = Vec::with_capacity(16);
        hdr.extend_from_slice(ATQ5_MAGIC);
        hdr.extend_from_slice(&ATQ5_VERSION.to_le_bytes());
        let crc = oq::checksum(&hdr);
        hdr.extend_from_slice(&crc.to_le_bytes());
        w.write_all(&hdr).map_err(|e| e.to_string())?;
        Ok(Self {
            w,
            bytes_written: hdr.len() as u64,
        })
    }

    fn write_frame(&mut self, tag: u8, payload: &[u8]) -> Result<(), String> {
        let len = (1 + payload.len()) as u64;
        let len_b = len.to_le_bytes();
        let mut check_buf = Vec::with_capacity(8 + 1 + payload.len());
        check_buf.extend_from_slice(&len_b);
        check_buf.push(tag);
        check_buf.extend_from_slice(payload);
        let crc = oq::checksum(&check_buf);
        self.w.write_all(&check_buf).map_err(|e| e.to_string())?;
        self.w
            .write_all(&crc.to_le_bytes())
            .map_err(|e| e.to_string())?;
        self.bytes_written += (check_buf.len() + 8) as u64;
        Ok(())
    }

    pub fn write_tensor_header(&mut self, name: &str, rows: usize, cols: usize) -> Result<(), String> {
        let nb = name.as_bytes();
        let mut p = Vec::with_capacity(4 + nb.len() + 16);
        p.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        p.extend_from_slice(nb);
        p.extend_from_slice(&(rows as u64).to_le_bytes());
        p.extend_from_slice(&(cols as u64).to_le_bytes());
        self.write_frame(1, &p)
    }

    pub fn write_chunk(&mut self, ch: &Atq5Chunk) -> Result<(), String> {
        let payload = ch.serialize_payload();
        self.write_frame(2, &payload)
    }

    /// Writes a lossless raw tensor frame (`tag = 3`) for `1D` norms, routers, biases, and small non-2D tensors.
    pub fn write_raw_tensor(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        raw_bytes: &[u8],
    ) -> Result<(), String> {
        let nb = name.as_bytes();
        let db = dtype.as_bytes();
        let mut p = Vec::with_capacity(4 + nb.len() + 4 + db.len() + 4 + shape.len() * 8 + raw_bytes.len());
        p.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        p.extend_from_slice(nb);
        p.extend_from_slice(&(db.len() as u32).to_le_bytes());
        p.extend_from_slice(db);
        p.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape {
            p.extend_from_slice(&(d as u64).to_le_bytes());
        }
        p.extend_from_slice(raw_bytes);
        self.write_frame(3, &p)
    }

    pub fn finish(mut self) -> Result<u64, String> {
        self.write_frame(0xFF, &[])?;
        self.w.flush().map_err(|e| e.to_string())?;
        Ok(self.bytes_written)
    }
}

#[derive(Clone, Debug)]
pub struct Atq5VerifyReport {
    pub tensors_2d: usize,
    pub chunks_verified: usize,
    pub total_params: u64,
    pub file_bytes: u64,
    pub peak_rss_mib: f64,
}

pub fn verify_atq5_stream(path: &Path) -> Result<Atq5VerifyReport, String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ5_MAGIC {
        return Err("bad ATQ5 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ5 header CRC mismatch".into());
    }
    let mut tensors_2d = 0usize;
    let mut chunks_verified = 0usize;
    let mut total_params = 0u64;
    let mut saw_end = false;

    loop {
        let mut lb = [0u8; 8];
        if let Err(e) = r.read_exact(&mut lb) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(e.to_string());
        }
        let len = u64::from_le_bytes(lb) as usize;
        let mut body = vec![0u8; len + 8];
        r.read_exact(&mut body).map_err(|e| e.to_string())?;
        let mut check_buf = Vec::with_capacity(8 + len);
        check_buf.extend_from_slice(&lb);
        check_buf.extend_from_slice(&body[..len]);
        let stored_crc = u64::from_le_bytes(body[len..len + 8].try_into().unwrap());
        if oq::checksum(&check_buf) != stored_crc {
            return Err("ATQ5 frame CRC-64 mismatch".into());
        }
        let tag = body[0];
        let payload = &body[1..len];
        match tag {
            1 => tensors_2d += 1,
            2 => {
                let ch = Atq5Chunk::deserialize_payload(payload)?;
                let dec = ch.decode_dense()?;
                if dec.iter().any(|v| !v.is_finite()) {
                    return Err("ATQ5 decoded non-finite value".into());
                }
                chunks_verified += 1;
                total_params += (ch.rows * ch.cols) as u64;
            }
            3 => {
                // Lossless raw tensor frame (`1D` norms, biases, routers); CRC-64 already verified above.
                if payload.len() < 12 {
                    return Err("ATQ5 raw tensor frame truncated".into());
                }
            }
            0xFF => {
                saw_end = true;
                break;
            }
            other => return Err(format!("unknown ATQ5 frame tag {other}")),
        }
    }
    if !saw_end {
        return Err("ATQ5 archive truncated before EOF frame".into());
    }
    Ok(Atq5VerifyReport {
        tensors_2d,
        chunks_verified,
        total_params,
        file_bytes: meta.len(),
        peak_rss_mib: crate::atq::read_vm_hwm_mib(),
    })
}

/// Direct Out-of-Core Streaming `.atq5` CPU Batch GEMV (`y_b = W * x_b`).
/// Reads `target_tensor` chunk-by-chunk straight off disk without ever holding a full matrix in RAM.
pub fn stream_atq5_gemv_batch(
    atq5_path: &Path,
    target_tensor: &str,
    xs: &[Vec<f32>],
    threads: usize,
) -> Result<Vec<Vec<f32>>, String> {
    if xs.is_empty() {
        return Ok(Vec::new());
    }
    let f = File::open(atq5_path).map_err(|e| e.to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ5_MAGIC {
        return Err("bad ATQ5 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ5 header CRC mismatch".into());
    }

    let mut in_target = false;
    let mut found = false;
    let mut cols = 0usize;
    let mut ys: Vec<Vec<f32>> = Vec::new();
    let nw = threads.clamp(1, 24);

    loop {
        let mut lb = [0u8; 8];
        if let Err(e) = r.read_exact(&mut lb) {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                break;
            }
            return Err(e.to_string());
        }
        let len = u64::from_le_bytes(lb) as usize;
        let mut tag_b = [0u8; 1];
        r.read_exact(&mut tag_b).map_err(|e| e.to_string())?;
        let tag = tag_b[0];
        if tag == 0xFF {
            break;
        }
        if tag != 1 && !in_target {
            r.seek(SeekFrom::Current((len - 1 + 8) as i64))
                .map_err(|e| e.to_string())?;
            continue;
        }

        let mut body = vec![0u8; len + 8];
        body[0] = tag;
        r.read_exact(&mut body[1..]).map_err(|e| e.to_string())?;
        let payload = &body[1..len];

        match tag {
            1 => {
                let nlen = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                let name = std::str::from_utf8(&payload[4..4 + nlen]).map_err(|e| e.to_string())?;
                if name == target_tensor {
                    let mut check_buf = Vec::with_capacity(8 + len);
                    check_buf.extend_from_slice(&lb);
                    check_buf.extend_from_slice(&body[..len]);
                    let stored_crc = u64::from_le_bytes(body[len..len + 8].try_into().unwrap());
                    if oq::checksum(&check_buf) != stored_crc {
                        return Err("ATQ5 header frame CRC mismatch".into());
                    }
                    let rows = u64::from_le_bytes(payload[4 + nlen..12 + nlen].try_into().unwrap())
                        as usize;
                    cols = u64::from_le_bytes(payload[12 + nlen..20 + nlen].try_into().unwrap())
                        as usize;
                    for x in xs {
                        if x.len() != cols {
                            return Err(format!("ATQ5 GEMV input len {} != cols {}", x.len(), cols));
                        }
                    }
                    ys = vec![vec![0.0f32; rows]; xs.len()];
                    in_target = true;
                    found = true;
                } else {
                    if in_target {
                        break;
                    }
                    in_target = false;
                }
            }
            2 if in_target => {
                let mut check_buf = Vec::with_capacity(8 + len);
                check_buf.extend_from_slice(&lb);
                check_buf.extend_from_slice(&body[..len]);
                let stored_crc = u64::from_le_bytes(body[len..len + 8].try_into().unwrap());
                if oq::checksum(&check_buf) != stored_crc {
                    return Err("ATQ5 chunk CRC mismatch during streaming GEMV".into());
                }
                let ch = Atq5Chunk::deserialize_payload(payload)?;
                let w_sub = ch.decode_dense()?;
                let cr = ch.rows;
                let sr = ch.start_row;
                let nb = xs.len();
                let rpw = cr.div_ceil(nw.min(cr.max(1)));
                let mut batch_chunk = vec![vec![0.0f32; cr]; nb];
                std::thread::scope(|s| {
                    let mut hs = Vec::new();
                    for tid in 0..nw.min(cr.max(1)) {
                        let r0 = tid * rpw;
                        if r0 >= cr {
                            continue;
                        }
                        let r1 = (r0 + rpw).min(cr);
                        let w_ref = &w_sub;
                        hs.push(s.spawn(move || {
                            let mut local = vec![vec![0.0f32; r1 - r0]; nb];
                            for bi in 0..nb {
                                let x = &xs[bi];
                                for lr in r0..r1 {
                                    let row = &w_ref[lr * cols..(lr + 1) * cols];
                                    let mut acc = 0.0f64;
                                    for c in 0..cols {
                                        acc += (row[c] as f64) * (x[c] as f64);
                                    }
                                    local[bi][lr - r0] = acc as f32;
                                }
                            }
                            (r0, local)
                        }));
                    }
                    for h in hs {
                        let (r0, local) = h.join().unwrap();
                        for bi in 0..nb {
                            let l = local[bi].len();
                            batch_chunk[bi][r0..r0 + l].copy_from_slice(&local[bi]);
                        }
                    }
                });
                for bi in 0..nb {
                    ys[bi][sr..sr + cr].copy_from_slice(&batch_chunk[bi]);
                }
            }
            _ => {}
        }
    }

    if !found {
        return Err(format!("tensor {target_tensor} not present in ATQ5 file"));
    }
    Ok(ys)
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Fast multi-threaded `.atq5` tensor/layer extractor writing compact `ATQX` binary streams.
/// Decodes all matching `tag=2` ATQ5 chunks in parallel across `threads` CPU workers directly
/// into `BF16`, while copying `tag=3` lossless raw frames verbatim.
pub fn export_atq5_prefix(
    shard_paths: &[&Path],
    prefix: &str,
    exclude_sub: Option<&str>,
    only_experts: Option<&std::collections::HashSet<usize>>,
    out_path: &Path,
    threads: usize,
) -> Result<(usize, u64), String> {
    enum RawOrQuant {
        Raw {
            name: String,
            dtype: String,
            shape: Vec<usize>,
            bytes: Vec<u8>,
        },
        Quant {
            name: String,
            rows: usize,
            cols: usize,
            chunk_payloads: Vec<Vec<u8>>,
        },
    }

    let name_matches = |name: &str| -> bool {
        if !prefix.is_empty() && !name.starts_with(prefix) {
            return false;
        }
        if let Some(ex) = exclude_sub {
            if !ex.is_empty() && name.contains(ex) {
                return false;
            }
        }
        if let Some(allowed) = only_experts {
            if let Some(pos) = name.find(".experts.") {
                let rest = &name[pos + 9..];
                if let Some(dot) = rest.find('.') {
                    if let Ok(eid) = rest[..dot].parse::<usize>() {
                        if !allowed.contains(&eid) {
                            return false;
                        }
                    }
                }
            } else {
                // When --only-experts is passed, export ONLY those routed expert tensors.
                return false;
            }
        }
        true
    };

    let mut items: Vec<RawOrQuant> = Vec::new();
    for sp in shard_paths {
        let f = File::open(sp).map_err(|e| format!("open {}: {e}", sp.display()))?;
        let mut r = BufReader::with_capacity(2 << 20, f);
        let mut hdr = [0u8; 16];
        r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        if &hdr[..4] != ATQ5_MAGIC {
            return Err(format!("bad ATQ5 magic in {}", sp.display()));
        }

        let mut cur_quant: Option<usize> = None;
        loop {
            let mut lb = [0u8; 8];
            if let Err(e) = r.read_exact(&mut lb) {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    break;
                }
                return Err(e.to_string());
            }
            let len = u64::from_le_bytes(lb) as usize;
            let mut tag_b = [0u8; 1];
            r.read_exact(&mut tag_b).map_err(|e| e.to_string())?;
            let tag = tag_b[0];
            if tag == 0xFF {
                break;
            }
            if tag == 2 && cur_quant.is_none() {
                r.seek(SeekFrom::Current((len - 1 + 8) as i64))
                    .map_err(|e| e.to_string())?;
                continue;
            }
            let mut payload = vec![0u8; len - 1];
            r.read_exact(&mut payload).map_err(|e| e.to_string())?;
            let mut crc_b = [0u8; 8];
            r.read_exact(&mut crc_b).map_err(|e| e.to_string())?;

            match tag {
                1 => {
                    let nlen = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                    let name = String::from_utf8_lossy(&payload[4..4 + nlen]).into_owned();
                    let off = 4 + nlen;
                    let rows = u64::from_le_bytes(payload[off..off + 8].try_into().unwrap()) as usize;
                    let cols = u64::from_le_bytes(payload[off + 8..off + 16].try_into().unwrap()) as usize;
                    if name_matches(&name) {
                        items.push(RawOrQuant::Quant {
                            name,
                            rows,
                            cols,
                            chunk_payloads: Vec::new(),
                        });
                        cur_quant = Some(items.len() - 1);
                    } else {
                        cur_quant = None;
                    }
                }
                2 => {
                    if let Some(idx) = cur_quant {
                        if let RawOrQuant::Quant { chunk_payloads, .. } = &mut items[idx] {
                            chunk_payloads.push(payload);
                        }
                    }
                }
                3 => {
                    cur_quant = None;
                    let mut p = 0usize;
                    let nlen = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    let name = String::from_utf8_lossy(&payload[p..p + nlen]).into_owned();
                    p += nlen;
                    if !name_matches(&name) {
                        continue;
                    }
                    let dlen = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    let dtype = String::from_utf8_lossy(&payload[p..p + dlen]).into_owned();
                    p += dlen;
                    let nd = u32::from_le_bytes(payload[p..p + 4].try_into().unwrap()) as usize;
                    p += 4;
                    let mut shape = Vec::with_capacity(nd);
                    for _ in 0..nd {
                        shape.push(u64::from_le_bytes(payload[p..p + 8].try_into().unwrap()) as usize);
                        p += 8;
                    }
                    let bytes = payload[p..].to_vec();
                    items.push(RawOrQuant::Raw { name, dtype, shape, bytes });
                }
                _ => {
                    cur_quant = None;
                }
            }
        }
    }

    // Parallel decode all quantized tensors across `nw` CPU threads!
    let nw = threads.clamp(1, 24);
    let mut decoded_all: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(items.len());
    let mut quant_jobs: Vec<(usize, String, usize, usize, Vec<Vec<u8>>)> = Vec::new();
    for (idx, it) in items.into_iter().enumerate() {
        match it {
            RawOrQuant::Raw { name, dtype, shape, bytes } => {
                decoded_all.push((name, dtype, shape, bytes));
            }
            RawOrQuant::Quant { name, rows, cols, chunk_payloads } => {
                quant_jobs.push((idx, name, rows, cols, chunk_payloads));
            }
        }
    }

    if !quant_jobs.is_empty() {
        let n_jobs = quant_jobs.len();
        let workers = nw.min(n_jobs);
        let jobs_ref = &quant_jobs;
        let mut results: Vec<Result<(String, String, Vec<usize>, Vec<u8>), String>> = Vec::with_capacity(n_jobs);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for wid in 0..workers {
                handles.push(s.spawn(move || -> Vec<Result<(String, String, Vec<usize>, Vec<u8>), String>> {
                    let mut local = Vec::new();
                    let mut j = wid;
                    while j < n_jobs {
                        let (_, ref name, rows, cols, ref payloads) = jobs_ref[j];
                        let mut bf16_bytes = vec![0u8; rows * cols * 2];
                        let mut err_opt: Option<String> = None;
                        for pl in payloads {
                            match Atq5Chunk::deserialize_payload(pl).and_then(|ch| {
                                let sr = ch.start_row;
                                let cr = ch.rows;
                                let c = ch.cols;
                                let dec = ch.decode_dense()?;
                                Ok((sr, cr, c, dec))
                            }) {
                                Ok((sr, cr, c, dec)) => {
                                    let dst_off = sr * c * 2;
                                    for k in 0..(cr * c) {
                                        let b = f32_to_bf16_bits(dec[k]).to_le_bytes();
                                        bf16_bytes[dst_off + 2 * k] = b[0];
                                        bf16_bytes[dst_off + 2 * k + 1] = b[1];
                                    }
                                }
                                Err(e) => {
                                    err_opt = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(e) = err_opt {
                            local.push(Err(e));
                        } else {
                            local.push(Ok((name.clone(), "BF16".to_string(), vec![rows, cols], bf16_bytes)));
                        }
                        j += workers;
                    }
                    local
                }));
            }
            for h in handles {
                results.extend(h.join().unwrap());
            }
        });
        for r in results {
            decoded_all.push(r?);
        }
    }

    let out_f = File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(4 << 20, out_f);
    w.write_all(b"ATQX").map_err(|e| e.to_string())?;
    w.write_all(&(decoded_all.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    let mut total_bytes = 8u64;
    for (name, dtype, shape, bytes) in &decoded_all {
        let nb = name.as_bytes();
        let db = dtype.as_bytes();
        w.write_all(&(nb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(nb).map_err(|e| e.to_string())?;
        w.write_all(&(db.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(db).map_err(|e| e.to_string())?;
        w.write_all(&(shape.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for &d in shape {
            w.write_all(&(d as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        }
        w.write_all(&(bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(bytes).map_err(|e| e.to_string())?;
        total_bytes += (4 + nb.len() + 4 + db.len() + 4 + shape.len() * 8 + 8 + bytes.len()) as u64;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok((decoded_all.len(), total_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atq5_projective_oblique_beats_flat_leech24_and_streams_bit_exact() {
        // Construct a correlated anisotropic activation subspace (`cols = 192`, `rows = 64`)
        let rows = 64usize;
        let cols = 192usize;
        let mut seed = 0x5A5A_1234_9876_CAFEu64;
        let mut next_g = || -> f64 {
            let mut s = 0.0;
            for _ in 0..6 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s += ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            }
            s * 1.41421356237
        };

        let mut w = vec![0.0f32; rows * cols];
        for v in &mut w {
            *v = (next_g() * 0.02) as f32;
        }

        // Correlated anisotropic inputs: dense random orthogonal rotation (Householder chain,
        // completely unrelated to Hadamard / SpaceFold!) applied to exponential spectrum.
        let n_tr = 1024usize;
        let n_te = 64usize;
        let mut h = vec![0.0f64; cols * cols];
        let mut x_te: Vec<Vec<f32>> = Vec::with_capacity(n_te);
        let mut ev = vec![0.0f64; cols];
        for i in 0..cols {
            ev[i] = (-6.0 * (i as f64) / (cols as f64)).exp().sqrt();
        }
        // Build 12 independent random unit Householder reflectors for a generic dense O(192) rotation
        let mut refls: Vec<Vec<f64>> = Vec::with_capacity(12);
        for _ in 0..12 {
            let mut v = vec![0.0f64; cols];
            let mut sq = 0.0;
            for j in 0..cols {
                let g = next_g();
                v[j] = g;
                sq += g * g;
            }
            let inv_n = 1.0 / sq.sqrt();
            for x in &mut v {
                *x *= inv_n;
            }
            refls.push(v);
        }
        for t in 0..(n_tr + n_te) {
            let mut x = vec![0.0f64; cols];
            for k in 0..cols {
                x[k] = ev[k] * next_g();
            }
            for v in &refls {
                let dot: f64 = x.iter().zip(v).map(|(a, b)| a * b).sum();
                for j in 0..cols {
                    x[j] -= 2.0 * dot * v[j];
                }
            }
            if t < n_tr {
                for i in 0..cols {
                    let xi = x[i] / (n_tr as f64);
                    for j in 0..cols {
                        h[i * cols + j] += xi * x[j];
                    }
                }
            } else {
                x_te.push(x.iter().map(|&v| v as f32).collect());
            }
        }

        // Verify blocked parallel Reverse-Cholesky & parallel invert_upper_triangular match exact #![no_std]
        let pm = ProjectiveMetric::from_spd(&h, cols, 0.02, 4).unwrap();
        let mut uh_ref = vec![0.0f64; cols * cols];
        reverse_cholesky_upper(&h, cols, 0.02, &mut uh_ref).unwrap();
        let mut u_ref = vec![0.0f64; cols * cols];
        invert_upper_triangular(&uh_ref, cols, &mut u_ref).unwrap();
        let max_ch_diff = pm
            .uh
            .iter()
            .zip(&uh_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_ch_diff < 1e-11, "blocked reverse cholesky diff={max_ch_diff}");
        let max_inv_diff = pm
            .u_inv
            .iter()
            .zip(&u_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_inv_diff < 1e-11, "parallel upper inverse diff={max_inv_diff}");

        // Verify covariant_pullback exact quadratic form invariance:
        // For any `w_err`, if `w_err' = transform_manifold(w_err, false)`, then
        // `||w_err' * U_H'||^2` MUST equal `||w_err * U_H||^2`!
        let cfg_proj_chk = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.365, 0.11, 42);
        let eng_chk = CosmosEngine::new(cfg_proj_chk.engine_cfg);
        let mut ang_chk = [0.0f64; SLOTS];
        for i in 0..SLOTS {
            ang_chk[i] = 0.25 * ((i as f64) - 7.5);
        }
        let pm_cov = ProjectiveMetric::covariant_pullback(&h, cols, 0.02, &eng_chk, &ang_chk, 0, 4).unwrap();
        let mut we: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.31).sin()).collect();
        let mut we_f = we.clone();
        eng_chk.transform_manifold(&mut we_f, &ang_chk, 0, false);
        let quad_uh = |v: &[f32], uh_m: &[f64]| -> f64 {
            let mut s = 0.0;
            for c in 0..cols {
                let mut acc = 0.0;
                for i in 0..=c {
                    acc += (v[i] as f64) * uh_m[i * cols + c];
                }
                s += acc * acc;
            }
            s
        };
        let q_orig = quad_uh(&we, &pm.uh);
        let q_cov = quad_uh(&we_f, &pm_cov.uh);
        let rel_cov_err = (q_orig - q_cov).abs() / q_orig.max(1e-12);
        eprintln!("COVARIANT CHECK: q_orig={q_orig:.6}, q_cov={q_cov:.6}, rel_err={rel_cov_err:.3e}");
        assert!(rel_cov_err < 1e-4, "covariant pullback mismatch! q_orig={q_orig} q_cov={q_cov}");
        let _ = &mut we;

        // Compare Flat Leech24 vs ATQ-05 Projective Riemannian Leech24 on held-out `x_te`
        let cfg_flat = Atq5CodecConfig::flat_leech24_control(0.370);
        let cfg_proj = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.365, 0.11, 42);
        let mut eng_f = CosmosEngine::new(cfg_flat.engine_cfg);
        let mut eng_p = CosmosEngine::new(cfg_proj.engine_cfg);

        let m_flat = encode_matrix_atq5("w", &w, rows, cols, 64, &cfg_flat, &mut eng_f, None, None, 4).unwrap();
        let m_proj = encode_matrix_atq5("w", &w, rows, cols, 64, &cfg_proj, &mut eng_p, Some(&h), None, 4).unwrap();

        let wf = m_flat.decode_dense().unwrap();
        let wp = m_proj.decode_dense().unwrap();

        let eval_out_nmse = |wd: &[f32]| -> f64 {
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for x in &x_te {
                for r in 0..rows {
                    let mut yr = 0.0f64;
                    let mut yq = 0.0f64;
                    for c in 0..cols {
                        yr += (w[r * cols + c] as f64) * (x[c] as f64);
                        yq += (wd[r * cols + c] as f64) * (x[c] as f64);
                    }
                    err_sq += (yr - yq) * (yr - yq);
                    ref_sq += yr * yr;
                }
            }
            err_sq / ref_sq
        };
        let nmse_flat = eval_out_nmse(&wf);
        let nmse_proj = eval_out_nmse(&wp);
        let bpw_flat = (m_flat.wire_bytes() as f64 * 8.0) / ((rows * cols) as f64);
        let bpw_proj = (m_proj.wire_bytes() as f64 * 8.0) / ((rows * cols) as f64);
        let rd_flat = nmse_flat * 2.0f64.powf(2.0 * bpw_flat);
        let rd_proj = nmse_proj * 2.0f64.powf(2.0 * bpw_proj);
        assert!(
            nmse_proj < nmse_flat * 0.75 && rd_proj < rd_flat * 0.70,
            "expected projective RD ({rd_proj:.4}, nmse={nmse_proj:.5}) << flat RD ({rd_flat:.4}, nmse={nmse_flat:.5})"
        );

        // Verify .atq5 write -> verify -> direct streaming disk GEMV matches dense decode exact!
        let tmp = std::env::temp_dir().join("test_atq5_proj_gemv.atq5");
        let mut wr = Atq5StreamWriter::create(&tmp).unwrap();
        wr.write_tensor_header("w", rows, cols).unwrap();
        for ch in &m_proj.chunks {
            wr.write_chunk(ch).unwrap();
        }
        wr.finish().unwrap();

        let vrep = verify_atq5_stream(&tmp).unwrap();
        assert_eq!(vrep.tensors_2d, 1);
        assert_eq!(vrep.chunks_verified, m_proj.chunks.len());

        let ys_stream = stream_atq5_gemv_batch(&tmp, "w", &x_te[..4], 4).unwrap();
        let _ = fs::remove_file(&tmp);

        let mut max_diff = 0.0f32;
        for bi in 0..4 {
            for r in 0..rows {
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (wp[r * cols + c] as f64) * (x_te[bi][c] as f64);
                }
                max_diff = max_diff.max((ys_stream[bi][r] - (acc as f32)).abs());
            }
        }
        assert!(max_diff < 1e-5, "streaming ATQ5 GEMV diff={max_diff}");
    }
}
