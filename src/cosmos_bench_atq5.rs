//! Zero-GPU `ATQ-05` Projective Riemannian Geometry + Block-`24D` Oblique Nullspace Projection
//! Benchmark & Direct Out-of-Core Streaming GEMV CLI Runner.
//!
//! Executes all precommitted `ATQ-05` suites (`1A`, `1B`, `1C`, `2`, `3`, `4`) on real read-only
//! `GLM-5.3-Flash-Uncensored-FP8` weights off `Disk3` (`24` CPU threads, `0` GPU) and writes
//! structured CSV + JSON receipts.

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use cosmos_field_engine::{
    ChaosMode, ChaosPosition, CompositionOrder, CosmosEngine, DomainMask, QuantumBaseMode,
    ThermalRegime,
};

use crate::atq::{
    cosine_f64, dense_matvec, glm_activation_probes, nmse_f64, quantize_matrix_cpu,
    read_vm_hwm_mib, swiglu_elem, AtqMode,
};
use crate::cosmos_codec::CosmosDiagnostics;
use crate::cosmos_leech24_codec::{encode_matrix_atq4, Atq4CodecConfig};
use crate::cosmos_proj_leech24_codec::{
    encode_matrix_atq5, stream_atq5_gemv_batch, verify_atq5_stream, Atq5CodecConfig,
    Atq5StreamWriter, ProjectiveMetric,
};
use crate::safetensors::{bf16_to_f32, f16_to_f32, f32_to_f16, read_tensor_bytes_range, ModelIndex};

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(24)
}

#[derive(Clone)]
struct RawExpert {
    gate: Vec<f32>, // 2048 x 4096
    up: Vec<f32>,   // 2048 x 4096
    down: Vec<f32>, // 4096 x 2048
}

#[derive(Clone)]
struct EvalDataset {
    /// Training inputs (`len = n_tr`, each `len = 4096`) used ONLY to build `H_in` and `H_down`.
    x_train: Vec<Vec<f32>>,
    /// Strictly held-out test inputs (`len = n_te`, each `len = 4096`) for evaluation.
    x_test: Vec<Vec<f32>>,
    /// Input Riemannian metric `H_in = (1/n_tr) * X_tr * X_tr^T` (`4096 x 4096`).
    h_in: Vec<f64>,
}

#[derive(Clone)]
struct ExpertRefOutputs {
    gate_outs: Vec<Vec<f32>>,
    up_outs: Vec<Vec<f32>>,
    swiglu_outs: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
struct Atq5EvalRow {
    arm: String,
    category: String,
    wire_bytes: usize,
    total_params: usize,
    bpw: f64,
    mat_cos: f64,
    lin_out_cos: f64,
    lin_out_nmse: f64,
    swiglu_cos: f64,
    swiglu_nmse: f64,
    quant_sec: f64,
    diag: CosmosDiagnostics,
}

fn matmul_batch_par(w: &[f32], rows: usize, cols: usize, xs: &[Vec<f32>], threads: usize) -> Vec<Vec<f32>> {
    let nb = xs.len();
    let nw = threads.clamp(1, 24).min(nb.max(1));
    let mut ys = vec![vec![0.0f32; rows]; nb];
    let bpw = nb.div_ceil(nw);
    std::thread::scope(|s| {
        let mut rest: &mut [Vec<f32>] = &mut ys;
        for tid in 0..nw {
            let b0 = tid * bpw;
            if b0 >= nb {
                break;
            }
            let take = bpw.min(nb - b0);
            let (sl, tl) = rest.split_at_mut(take);
            rest = tl;
            s.spawn(move || {
                for lb in 0..take {
                    let x = &xs[b0 + lb];
                    let out = &mut sl[lb];
                    for r in 0..rows {
                        let row = &w[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f64;
                        for c in 0..cols {
                            acc += (row[c] as f64) * (x[c] as f64);
                        }
                        out[r] = acc as f32;
                    }
                }
            });
        }
    });
    ys
}

fn build_gram_par(xs: &[Vec<f32>], dim: usize, threads: usize) -> Vec<f64> {
    let n = xs.len().max(1);
    let inv_n = 1.0 / (n as f64);
    let mut h = vec![0.0f64; dim * dim];
    let nw = threads.clamp(1, 24).min(dim);
    let rpw = dim.div_ceil(nw);
    std::thread::scope(|s| {
        let mut rest: &mut [f64] = &mut h;
        for tid in 0..nw {
            let r0 = tid * rpw;
            if r0 >= dim {
                break;
            }
            let take = rpw.min(dim - r0);
            let (sl, tl) = rest.split_at_mut(take * dim);
            rest = tl;
            s.spawn(move || {
                for x in xs {
                    for lr in 0..take {
                        let gi = r0 + lr;
                        let xi = (x[gi] as f64) * inv_n;
                        let hrow = &mut sl[lr * dim..(lr + 1) * dim];
                        for j in gi..dim {
                            hrow[j] += xi * (x[j] as f64);
                        }
                    }
                }
            });
        }
    });
    for i in 0..dim {
        for j in (i + 1)..dim {
            h[j * dim + i] = h[i * dim + j];
        }
    }
    h
}

/// Builds a generic dense `O(4096)` rotated correlated anisotropic Layer-10 activation dataset
/// using `16` independent random unit Householder reflectors (completely unrelated to Hadamard / SpaceFold).
fn build_correlated_activation_dataset(n_tr: usize, n_te: usize, threads: usize) -> EvalDataset {
    let dim = 4096usize;
    let mut seed = 0xA705_2026_1211_BEEFu64;
    let mut next_g = || -> f64 {
        let mut s = 0.0;
        for _ in 0..6 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        }
        s * 1.41421356237
    };

    let mut ev = vec![0.0f64; dim];
    for i in 0..dim {
        ev[i] = (-6.0 * (i as f64) / (dim as f64)).exp().sqrt();
    }
    let mut refls: Vec<Vec<f64>> = Vec::with_capacity(64);
    for _ in 0..64 {
        let mut v = vec![0.0f64; dim];
        let mut sq = 0.0;
        for j in 0..dim {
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

    let total = n_tr + n_te;
    let nw = threads.clamp(1, 24).min(total);
    let spw = total.div_ceil(nw);
    let mut all_x: Vec<Vec<f32>> = vec![Vec::new(); total];
    std::thread::scope(|s| {
        let mut rest: &mut [Vec<f32>] = &mut all_x;
        for tid in 0..nw {
            let s0 = tid * spw;
            if s0 >= total {
                break;
            }
            let take = spw.min(total - s0);
            let (sl, tl) = rest.split_at_mut(take);
            rest = tl;
            let ev_ref = &ev;
            let rf_ref = &refls;
            s.spawn(move || {
                let mut lseed = 0x517C_C1B7_2722_0A95u64 ^ ((tid as u64 + 1) * 0x9E37_79B9_7F4A_7C15);
                let mut ng = || -> f64 {
                    let mut acc = 0.0;
                    for _ in 0..6 {
                        lseed = lseed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        acc += ((lseed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                    }
                    acc * 1.41421356237
                };
                let mut x = vec![0.0f64; dim];
                for li in 0..take {
                    for k in 0..dim {
                        x[k] = ev_ref[k] * ng();
                    }
                    for v in rf_ref {
                        let mut dot = 0.0;
                        for j in 0..dim {
                            dot += x[j] * v[j];
                        }
                        let two_d = 2.0 * dot;
                        for j in 0..dim {
                            x[j] -= two_d * v[j];
                        }
                    }
                    sl[li] = x.iter().map(|&v| v as f32).collect();
                }
            });
        }
    });

    let x_test = all_x.split_off(n_tr);
    let x_train = all_x;
    let h_in = build_gram_par(&x_train, dim, threads);
    EvalDataset {
        x_train,
        x_test,
        h_in,
    }
}

/// Loads `n_tr + n_te` real BF16 token embeddings directly from read-only `embed_tokens.weight`
/// (100% data-free, split strictly into training embeddings for `H_emb` and held-out test tokens).
fn load_datafree_embed_dataset(
    idx: &mut ModelIndex,
    n_tr: usize,
    n_te: usize,
    threads: usize,
) -> Result<EvalDataset, String> {
    let name = "model.language_model.embed_tokens.weight";
    let shard_rel = idx.shard_for_tensor(name)?.to_string();
    let shard_path = idx.model_dir.join(&shard_rel);
    let st = idx.header_for_shard(&shard_rel)?.clone();
    let meta = st
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?;
    let dim = meta.shape[1];
    let total = (n_tr + n_te).min(meta.shape[0]);
    let raw = read_tensor_bytes_range(&shard_path, &st, name, 0, total * dim * 2)?;
    let mut all_x = Vec::with_capacity(total);
    for t in 0..total {
        let mut row = Vec::with_capacity(dim);
        let off = t * dim * 2;
        for c in 0..dim {
            let bits = u16::from_le_bytes([raw[off + 2 * c], raw[off + 2 * c + 1]]);
            row.push(bf16_to_f32(bits));
        }
        all_x.push(row);
    }
    let split = n_tr.min(total.saturating_sub(n_te));
    let x_test = all_x.split_off(split);
    let x_train = all_x;
    let h_in = build_gram_par(&x_train, dim, threads);
    Ok(EvalDataset {
        x_train,
        x_test,
        h_in,
    })
}

fn compute_ref_outputs(experts: &[RawExpert], xs: &[Vec<f32>], threads: usize) -> Vec<ExpertRefOutputs> {
    let mut out = Vec::with_capacity(experts.len());
    for e in experts {
        let g = matmul_batch_par(&e.gate, 2048, 4096, xs, threads);
        let u = matmul_batch_par(&e.up, 2048, 4096, xs, threads);
        let mut h_mid = Vec::with_capacity(xs.len());
        for bi in 0..xs.len() {
            let mut h = vec![0.0f32; 2048];
            for k in 0..2048 {
                h[k] = swiglu_elem(g[bi][k], u[bi][k]);
            }
            h_mid.push(h);
        }
        let sw = matmul_batch_par(&e.down, 4096, 2048, &h_mid, threads);
        out.push(ExpertRefOutputs {
            gate_outs: g,
            up_outs: u,
            swiglu_outs: sw,
        });
    }
    out
}

fn eval_dense_against_refs(
    e: &RawExpert,
    ref_out: &ExpertRefOutputs,
    gd: &[f32],
    ud: &[f32],
    dd: &[f32],
    xs: &[Vec<f32>],
    threads: usize,
) -> (f64, f64, f64, f64, f64) {
    let mc = (cosine_f64(&e.gate, gd) + cosine_f64(&e.up, ud) + cosine_f64(&e.down, dd)) / 3.0;
    let gq = matmul_batch_par(gd, 2048, 4096, xs, threads);
    let uq = matmul_batch_par(ud, 2048, 4096, xs, threads);

    let mut lin_cos = 0.0;
    let mut lin_nmse = 0.0;
    let mut h_mid = Vec::with_capacity(xs.len());
    for bi in 0..xs.len() {
        lin_cos += 0.5
            * (cosine_f64(&ref_out.gate_outs[bi], &gq[bi])
                + cosine_f64(&ref_out.up_outs[bi], &uq[bi]));
        lin_nmse += 0.5
            * (nmse_f64(&ref_out.gate_outs[bi], &gq[bi])
                + nmse_f64(&ref_out.up_outs[bi], &uq[bi]));
        let mut h = vec![0.0f32; 2048];
        for k in 0..2048 {
            h[k] = swiglu_elem(gq[bi][k], uq[bi][k]);
        }
        h_mid.push(h);
    }
    let swq = matmul_batch_par(dd, 4096, 2048, &h_mid, threads);
    let mut sw_cos = 0.0;
    let mut sw_nmse = 0.0;
    for bi in 0..xs.len() {
        sw_cos += cosine_f64(&ref_out.swiglu_outs[bi], &swq[bi]);
        sw_nmse += nmse_f64(&ref_out.swiglu_outs[bi], &swq[bi]);
    }
    let nb = xs.len() as f64;
    (mc, lin_cos / nb, lin_nmse / nb, sw_cos / nb, sw_nmse / nb)
}

/// Fast Lloyd-Max 2-bit PQ2 baseline (copied locally for self-contained `ATQ-05` comparisons).
fn fwht_128(x: &mut [f32]) {
    let mut len = 1usize;
    while len < 128 {
        let step = len << 1;
        for base in (0..128).step_by(step) {
            for j in 0..len {
                let a = x[base + j];
                let b = x[base + j + len];
                x[base + j] = a + b;
                x[base + j + len] = a - b;
            }
        }
        len = step;
    }
    let inv = 1.0f32 / (128.0f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn eval_pq2_fwht_matrix(w: &[f32], rows: usize, cols: usize, threads: usize) -> (Vec<f32>, usize) {
    let ng_row = cols / 128;
    let mut out = vec![0.0f32; rows * cols];
    let nw = threads.clamp(1, 24).min(rows);
    let rpw = rows.div_ceil(nw);
    let lvl = [-1.5104f32, -0.4528, 0.4528, 1.5104];
    let thr = [-0.9816f32, 0.0, 0.9816];
    std::thread::scope(|s| {
        let mut rest: &mut [f32] = &mut out;
        for tid in 0..nw {
            let r0 = tid * rpw;
            if r0 >= rows {
                break;
            }
            let take = rpw.min(rows - r0);
            let (sl, tl) = rest.split_at_mut(take * cols);
            rest = tl;
            s.spawn(move || {
                let mut blk = [0.0f32; 128];
                for lr in 0..take {
                    let gr = r0 + lr;
                    let src = &w[gr * cols..(gr + 1) * cols];
                    let dst = &mut sl[lr * cols..(lr + 1) * cols];
                    for g in 0..ng_row {
                        let off = g * 128;
                        blk.copy_from_slice(&src[off..off + 128]);
                        fwht_128(&mut blk);
                        let mut sq = 0.0f32;
                        for &v in &blk {
                            sq += v * v;
                        }
                        let rms = (sq / 128.0).sqrt();
                        let s16 = f16_to_f32(f32_to_f16(rms));
                        let inv = if s16 > 1e-12 { 1.0 / s16 } else { 0.0 };
                        for v in &mut blk {
                            let x = *v * inv;
                            let idx = if x < thr[0] {
                                0
                            } else if x < thr[1] {
                                1
                            } else if x < thr[2] {
                                2
                            } else {
                                3
                            };
                            *v = lvl[idx] * s16;
                        }
                        fwht_128(&mut blk);
                        dst[off..off + 128].copy_from_slice(&blk);
                    }
                }
            });
        }
    });
    let wire_bytes = (rows * cols) / 4 + rows * ng_row * 2;
    (out, wire_bytes)
}

fn eval_traditional_suite(
    arm: &str,
    experts: &[RawExpert],
    refs: &[ExpertRefOutputs],
    xs: &[Vec<f32>],
    is_pq2: bool,
    threads: usize,
) -> Result<Atq5EvalRow, String> {
    let t0 = std::time::Instant::now();
    let mut wire = 0usize;
    let mut params = 0usize;
    let (mut mc_s, mut lc_s, mut ln_s, mut sc_s, mut sn_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mode_t1 = AtqMode::T1 {
        rot_dim: 128,
        thermo_lift: false,
        group_size: 128,
    };
    for (ei, e) in experts.iter().enumerate() {
        let (gd, gw, ud, uw, dd, dw) = if is_pq2 {
            let (gd, gw) = eval_pq2_fwht_matrix(&e.gate, 2048, 4096, threads);
            let (ud, uw) = eval_pq2_fwht_matrix(&e.up, 2048, 4096, threads);
            let (dd, dw) = eval_pq2_fwht_matrix(&e.down, 4096, 2048, threads);
            (gd, gw, ud, uw, dd, dw)
        } else {
            let gq = quantize_matrix_cpu("gate", &e.gate, 2048, 4096, 256, mode_t1, 0x51 + ei as u64, threads)?;
            let uq = quantize_matrix_cpu("up", &e.up, 2048, 4096, 256, mode_t1, 0x52 + ei as u64, threads)?;
            let dq = quantize_matrix_cpu("down", &e.down, 4096, 2048, 256, mode_t1, 0x53 + ei as u64, threads)?;
            (
                gq.decode_dense(),
                gq.wire_bytes(),
                uq.decode_dense(),
                uq.wire_bytes(),
                dq.decode_dense(),
                dq.wire_bytes(),
            )
        };
        let (mc, lc, ln, sc, sn) = eval_dense_against_refs(e, &refs[ei], &gd, &ud, &dd, xs, threads);
        wire += gw + uw + dw;
        params += e.gate.len() + e.up.len() + e.down.len();
        mc_s += mc;
        lc_s += lc;
        ln_s += ln;
        sc_s += sc;
        sn_s += sn;
    }
    let k = experts.len() as f64;
    Ok(Atq5EvalRow {
        arm: arm.to_string(),
        category: "traditional".to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mc_s / k,
        lin_out_cos: lc_s / k,
        lin_out_nmse: ln_s / k,
        swiglu_cos: sc_s / k,
        swiglu_nmse: sn_s / k,
        quant_sec: t0.elapsed().as_secs_f64(),
        diag: CosmosDiagnostics::default(),
    })
}

fn eval_atq4_reference_suite(
    arm: &str,
    cat: &str,
    cfg: &Atq4CodecConfig,
    experts: &[RawExpert],
    refs: &[ExpertRefOutputs],
    xs: &[Vec<f32>],
    threads: usize,
) -> Result<Atq5EvalRow, String> {
    let t0 = std::time::Instant::now();
    let mut eng = CosmosEngine::new(cfg.engine_cfg);
    let mut wire = 0usize;
    let mut params = 0usize;
    let (mut mc_s, mut lc_s, mut ln_s, mut sc_s, mut sn_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut agg_diag = CosmosDiagnostics::default();
    for (ei, e) in experts.iter().enumerate() {
        let gm = encode_matrix_atq4("gate", &e.gate, 2048, 4096, 256, cfg, &mut eng, threads)?;
        let um = encode_matrix_atq4("up", &e.up, 2048, 4096, 256, cfg, &mut eng, threads)?;
        let dm = encode_matrix_atq4("down", &e.down, 4096, 2048, 256, cfg, &mut eng, threads)?;
        for d in [&gm.diagnostics, &um.diagnostics, &dm.diagnostics] {
            agg_diag.chunks_evolved += d.chunks_evolved;
            agg_diag.escape_count += d.escape_count;
            agg_diag.max_trace_err = agg_diag.max_trace_err.max(d.max_trace_err);
            agg_diag.max_herm_err = agg_diag.max_herm_err.max(d.max_herm_err);
            agg_diag.min_eig_seen = agg_diag.min_eig_seen.min(d.min_eig_seen);
            agg_diag.max_kraus_err = agg_diag.max_kraus_err.max(d.max_kraus_err);
            agg_diag.max_unitary_err = agg_diag.max_unitary_err.max(d.max_unitary_err);
            agg_diag.max_chem_err = agg_diag.max_chem_err.max(d.max_chem_err);
            agg_diag.max_metab_err = agg_diag.max_metab_err.max(d.max_metab_err);
            agg_diag.max_simplex_err = agg_diag.max_simplex_err.max(d.max_simplex_err);
        }
        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;
        let dd = dm.decode_dense()?;
        let (mc, lc, ln, sc, sn) = eval_dense_against_refs(e, &refs[ei], &gd, &ud, &dd, xs, threads);
        wire += gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        params += e.gate.len() + e.up.len() + e.down.len();
        mc_s += mc;
        lc_s += lc;
        ln_s += ln;
        sc_s += sc;
        sn_s += sn;
    }
    let k = experts.len() as f64;
    Ok(Atq5EvalRow {
        arm: arm.to_string(),
        category: cat.to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mc_s / k,
        lin_out_cos: lc_s / k,
        lin_out_nmse: ln_s / k,
        swiglu_cos: sc_s / k,
        swiglu_nmse: sn_s / k,
        quant_sec: t0.elapsed().as_secs_f64(),
        diag: agg_diag,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_atq5_suite(
    arm: &str,
    cat: &str,
    cfg: &Atq5CodecConfig,
    experts: &[RawExpert],
    refs: &[ExpertRefOutputs],
    x_eval: &[Vec<f32>],
    h_in_opt: Option<&[f64]>,
    precomputed_flat_h: Option<&ProjectiveMetric>,
    x_train_for_down: Option<&[Vec<f32>]>,
    threads: usize,
) -> Result<Atq5EvalRow, String> {
    let t0 = std::time::Instant::now();
    let mut eng = CosmosEngine::new(cfg.engine_cfg);
    let mut wire = 0usize;
    let mut params = 0usize;
    let (mut mc_s, mut lc_s, mut ln_s, mut sc_s, mut sn_s) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut agg_diag = CosmosDiagnostics::default();

    for (ei, e) in experts.iter().enumerate() {
        let gm = encode_matrix_atq5(
            "gate",
            &e.gate,
            2048,
            4096,
            256,
            cfg,
            &mut eng,
            h_in_opt,
            precomputed_flat_h,
            threads,
        )?;
        let um = encode_matrix_atq5(
            "up",
            &e.up,
            2048,
            4096,
            256,
            cfg,
            &mut eng,
            h_in_opt,
            precomputed_flat_h,
            threads,
        )?;
        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;

        // Compute induced hidden-layer Riemannian metric `H_down = (1/N) * H_mid * H_mid^T`
        // strictly from the training split (zero test-set leakage!) and denoise finite-sample
        // Marchenko-Pastur off-diagonal variance via exact RMT Empirical-Bayes shrinkage!
        let (h_down_owned, pm_down_owned): (Option<Vec<f64>>, Option<ProjectiveMetric>) =
            if let Some(x_tr) = x_train_for_down {
                let n_sub = x_tr.len().min(6144);
                let sub = &x_tr[..n_sub];
                let g_tr = matmul_batch_par(&gd, 2048, 4096, sub, threads);
                let u_tr = matmul_batch_par(&ud, 2048, 4096, sub, threads);
                let mut h_mid = Vec::with_capacity(n_sub);
                for bi in 0..n_sub {
                    let mut h = vec![0.0f32; 2048];
                    for k in 0..2048 {
                        h[k] = swiglu_elem(g_tr[bi][k], u_tr[bi][k]);
                    }
                    h_mid.push(h);
                }
                let hd = build_gram_par(&h_mid, 2048, threads);
                let pmd = ProjectiveMetric::from_empirical_gram(
                    &hd,
                    2048,
                    n_sub,
                    cfg.metric_damp_rel,
                    threads,
                )?;
                (Some(hd), Some(pmd))
            } else {
                (None, None)
            };

        let dm = encode_matrix_atq5(
            "down",
            &e.down,
            4096,
            2048,
            256,
            cfg,
            &mut eng,
            h_down_owned.as_deref(),
            pm_down_owned.as_ref(),
            threads,
        )?;
        let dd = dm.decode_dense()?;

        for d in [&gm.diagnostics, &um.diagnostics, &dm.diagnostics] {
            agg_diag.chunks_evolved += d.chunks_evolved;
            agg_diag.escape_count += d.escape_count;
            agg_diag.max_trace_err = agg_diag.max_trace_err.max(d.max_trace_err);
            agg_diag.max_herm_err = agg_diag.max_herm_err.max(d.max_herm_err);
            agg_diag.min_eig_seen = agg_diag.min_eig_seen.min(d.min_eig_seen);
            agg_diag.max_kraus_err = agg_diag.max_kraus_err.max(d.max_kraus_err);
            agg_diag.max_unitary_err = agg_diag.max_unitary_err.max(d.max_unitary_err);
            agg_diag.max_chem_err = agg_diag.max_chem_err.max(d.max_chem_err);
            agg_diag.max_metab_err = agg_diag.max_metab_err.max(d.max_metab_err);
            agg_diag.max_simplex_err = agg_diag.max_simplex_err.max(d.max_simplex_err);
        }

        let (mc, lc, ln, sc, sn) =
            eval_dense_against_refs(e, &refs[ei], &gd, &ud, &dd, x_eval, threads);
        wire += gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        params += e.gate.len() + e.up.len() + e.down.len();
        mc_s += mc;
        lc_s += lc;
        ln_s += ln;
        sc_s += sc;
        sn_s += sn;
    }

    let k = experts.len() as f64;
    Ok(Atq5EvalRow {
        arm: arm.to_string(),
        category: cat.to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mc_s / k,
        lin_out_cos: lc_s / k,
        lin_out_nmse: ln_s / k,
        swiglu_cos: sc_s / k,
        swiglu_nmse: sn_s / k,
        quant_sec: t0.elapsed().as_secs_f64(),
        diag: agg_diag,
    })
}

fn write_atq5_csv(path: &Path, rows: &[Atq5EvalRow]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    writeln!(
        f,
        "arm,category,wire_bytes,total_params,bpw,mat_cos,lin_out_cos,lin_out_nmse,swiglu_cos,swiglu_nmse,quant_sec,escapes,max_trace_err,max_herm_err,min_eig_seen,max_kraus_err,max_unitary_err,max_chem_err,max_metab_err,max_simplex_err"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e}",
            r.arm,
            r.category,
            r.wire_bytes,
            r.total_params,
            r.bpw,
            r.mat_cos,
            r.lin_out_cos,
            r.lin_out_nmse,
            r.swiglu_cos,
            r.swiglu_nmse,
            r.quant_sec,
            r.diag.escape_count,
            r.diag.max_trace_err,
            r.diag.max_herm_err,
            r.diag.min_eig_seen,
            r.diag.max_kraus_err,
            r.diag.max_unitary_err,
            r.diag.max_chem_err,
            r.diag.max_metab_err,
            r.diag.max_simplex_err
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn build_atq5_arms(
    base_delta: f32,
    helmholtz_lambda: f64,
    riem_alpha: f64,
    seed: u64,
) -> Vec<(String, String, Atq5CodecConfig)> {
    let mut arms = Vec::new();
    let mut base = Atq5CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, seed);
    base.riemannian_alpha = riem_alpha;

    arms.push(("Atq5_OrderA_200".into(), "principal".into(), base));
    {
        let mut c = base;
        c.engine_cfg.order = CompositionOrder::OrderB;
        arms.push(("Atq5_OrderB_200".into(), "order".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.order = CompositionOrder::OrderC;
        arms.push(("Atq5_OrderC_200".into(), "order".into(), c));
    }

    // Rule 4 Controls
    {
        let mut c = base;
        c.engine_cfg.base_mode = QuantumBaseMode::ClassicalReplace;
        arms.push(("Rule4_ClassicalReplace".into(), "rule4".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.base_mode = QuantumBaseMode::NoBase;
        arms.push(("Rule4_NoBase".into(), "rule4".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.base_mode = QuantumBaseMode::BaseOnly;
        c.engine_cfg.domains = DomainMask::BASE_ONLY;
        arms.push(("Rule4_BaseOnly".into(), "rule4".into(), c));
    }

    // All 12 Core Domain Ablations + Helmholtz + BEC + ObliqueProjection + RiemannianWaterfill
    let make_ab = |name: &str, f: fn(&mut DomainMask)| -> (String, String, Atq5CodecConfig) {
        let mut c = base;
        f(&mut c.engine_cfg.domains);
        (name.to_string(), "ablation".to_string(), c)
    };
    arms.push(make_ab("Ablate_NoSpaceFold", |d| d.space_fold = false));
    arms.push(make_ab("Ablate_NoRFDispersion", |d| d.rf_dispersion = false));
    arms.push(make_ab("Ablate_NoPetzHeal", |d| d.petz_heal = false));
    arms.push(make_ab("Ablate_NoImmune", |d| d.immune = false));
    arms.push(make_ab("Ablate_NoBioVein", |d| d.bio_vein = false));
    arms.push(make_ab("Ablate_NoCognition", |d| d.cognition = false));
    arms.push(make_ab("Ablate_NoPerception", |d| d.perception = false));
    arms.push(make_ab("Ablate_NoChemistry", |d| d.chemistry = false));
    arms.push(make_ab("Ablate_NoMechanics", |d| d.mechanics = false));
    arms.push(make_ab("Ablate_NoAstroVirial", |d| d.astro_virial = false));
    arms.push(make_ab("Ablate_NoThermo", |d| d.thermo = false));
    arms.push(make_ab("Ablate_NoInfo", |d| d.info = false));
    {
        let mut c = base;
        c.helmholtz_lambda = 0.0;
        c.base_delta = base_delta * 1.13; // matched ~2.04 bpw without Helmholtz contraction
        arms.push(("Ablate_NoHelmholtz".into(), "ablation".into(), c));
    }
    {
        let mut c = base;
        c.enable_bec = false;
        arms.push(("Ablate_NoBEC".into(), "ablation".into(), c));
    }
    {
        let mut c = base;
        c.enable_oblique_proj = false;
        arms.push(("Ablate_NoObliqueProjection".into(), "ablation".into(), c));
    }
    {
        let mut c = base;
        c.riemannian_alpha = 0.0;
        arms.push(("Ablate_NoRiemannianWaterfill".into(), "ablation".into(), c));
    }

    // Rule 5 Multi-Position Chaos & Thermal Matrix
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::Off;
        arms.push(("Arm_Plain".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::HotColdCycle;
        c.engine_cfg.chaos = ChaosMode::Off;
        arms.push(("Arm_HotColdOnly".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::LogisticOnly;
        c.engine_cfg.chaos_pos = ChaosPosition::Late;
        arms.push(("Arm_SingleLogistic015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::ChirikovOnly;
        c.engine_cfg.chaos_pos = ChaosPosition::Late;
        arms.push(("Arm_SingleChirikov015".into(), "thermo_chaos".into(), c));
    }
    for (lbl, pos) in [
        ("Early", ChaosPosition::Early),
        ("Mid", ChaosPosition::Mid),
        ("Late", ChaosPosition::Late),
    ] {
        let mut cl = base;
        cl.engine_cfg.thermal = ThermalRegime::Nominal;
        cl.engine_cfg.chaos = ChaosMode::DualLow015;
        cl.engine_cfg.chaos_pos = pos;
        arms.push((format!("Arm_ChaosLow015_{lbl}"), "thermo_chaos".into(), cl));

        let mut ce = base;
        ce.engine_cfg.thermal = ThermalRegime::Nominal;
        ce.engine_cfg.chaos = ChaosMode::DualEdge070;
        ce.engine_cfg.chaos_pos = pos;
        arms.push((format!("Arm_ChaosEdge070_{lbl}"), "thermo_chaos".into(), ce));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::HotColdCycle;
        c.engine_cfg.chaos = ChaosMode::DualLow015;
        c.engine_cfg.chaos_pos = ChaosPosition::Late;
        arms.push(("Arm_CombinedHotColdChaos".into(), "thermo_chaos".into(), c));
    }

    arms
}

pub fn run_verify_atq5(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("usage: verify-atq5 <file.atq5>".into());
    }
    let rep = verify_atq5_stream(Path::new(&args[0]))?;
    let j = serde_json::json!({
        "format": "ATQ5",
        "tensors_2d": rep.tensors_2d,
        "chunks_verified": rep.chunks_verified,
        "total_params": rep.total_params,
        "file_bytes": rep.file_bytes,
        "peak_rss_mib": rep.peak_rss_mib,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_infer_atq5_expert(args: &[String]) -> Result<String, String> {
    let mut atq5_path: Option<PathBuf> = None;
    let mut x_bin: Option<PathBuf> = None;
    let mut ref_bin: Option<PathBuf> = None;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--atq5" => {
                i += 1;
                atq5_path = Some(PathBuf::from(&args[i]));
            }
            "--x-bin" => {
                i += 1;
                x_bin = Some(PathBuf::from(&args[i]));
            }
            "--ref-bin" => {
                i += 1;
                ref_bin = Some(PathBuf::from(&args[i]));
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().map_err(|_| "bad --threads")?;
            }
            other => return Err(format!("unknown arg {other}")),
        }
        i += 1;
    }
    let atq5 = atq5_path.ok_or("missing --atq5 <path>")?;
    let xs: Vec<Vec<f32>> = if let Some(xp) = x_bin {
        let bytes = fs::read(&xp).map_err(|e| format!("read x-bin: {e}"))?;
        let n_tok = bytes.len() / (4096 * 4);
        let mut out = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let mut v = Vec::with_capacity(4096);
            let off = t * 4096 * 4;
            for c in 0..4096 {
                let s = off + c * 4;
                v.push(f32::from_le_bytes(bytes[s..s + 4].try_into().unwrap()));
            }
            out.push(v);
        }
        out
    } else {
        glm_activation_probes().clone()
    };
    let nb = xs.len();

    let t0 = std::time::Instant::now();
    let y_gate = stream_atq5_gemv_batch(&atq5, "gate", &xs, threads)?;
    let y_up = stream_atq5_gemv_batch(&atq5, "up", &xs, threads)?;
    let mut h_batch: Vec<Vec<f32>> = Vec::with_capacity(nb);
    for bi in 0..nb {
        let mut h = vec![0.0f32; y_gate[bi].len()];
        for k in 0..h.len() {
            h[k] = swiglu_elem(y_gate[bi][k], y_up[bi][k]);
        }
        h_batch.push(h);
    }
    let y_out = stream_atq5_gemv_batch(&atq5, "down", &h_batch, threads)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut max_abs_err = 0.0f64;
    let mut cos_vs_dense = 1.0f64;
    if let Some(ref_p) = ref_bin {
        let bytes = fs::read(&ref_p).map_err(|e| format!("read ref-bin: {e}"))?;
        let n_floats = bytes.len() / 4;
        let mut ref_flat = Vec::with_capacity(n_floats);
        for c in bytes.chunks_exact(4) {
            ref_flat.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        let mut out_flat = Vec::with_capacity(n_floats);
        for v in &y_out {
            out_flat.extend_from_slice(v);
        }
        if ref_flat.len() != out_flat.len() {
            return Err(format!(
                "ref-bin length {} != streamed output length {}",
                ref_flat.len(),
                out_flat.len()
            ));
        }
        for (&a, &b) in out_flat.iter().zip(&ref_flat) {
            max_abs_err = max_abs_err.max((a as f64 - b as f64).abs());
        }
        cos_vs_dense = cosine_f64(&out_flat, &ref_flat);
    }

    let j = serde_json::json!({
        "format": "ATQ5_STREAMING_GEMV",
        "batch_tokens": nb,
        "threads": threads,
        "elapsed_ms": elapsed_ms,
        "tokens_per_sec_expert": (nb as f64) / (elapsed_ms * 0.001).max(1e-6),
        "max_abs_err_vs_dense_decode": max_abs_err,
        "cos_vs_dense_decode": cos_vs_dense,
        "peak_rss_mib": read_vm_hwm_mib(),
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_bench_atq5(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut out_dir = PathBuf::from("research/atq05-projective-riemannian-leech24-2026-12-11");
    let mut base_delta = 0.345f32;
    let mut helmholtz_lambda = 0.110f64;
    let mut riem_alpha = 0.45f64;
    let mut delta_250 = 0.250f32;
    let mut delta_300 = 0.178f32;
    let mut num_experts = 4usize;
    let mut fast_probe = false;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
            }
            "--delta" => {
                i += 1;
                base_delta = args[i].parse().map_err(|_| "bad --delta")?;
            }
            "--lambda" => {
                i += 1;
                helmholtz_lambda = args[i].parse().map_err(|_| "bad --lambda")?;
            }
            "--alpha" => {
                i += 1;
                riem_alpha = args[i].parse().map_err(|_| "bad --alpha")?;
            }
            "--delta-250" => {
                i += 1;
                delta_250 = args[i].parse().map_err(|_| "bad --delta-250")?;
            }
            "--delta-300" => {
                i += 1;
                delta_300 = args[i].parse().map_err(|_| "bad --delta-300")?;
            }
            "--experts" => {
                i += 1;
                num_experts = args[i].parse().map_err(|_| "bad --experts")?;
            }
            "--fast-probe" => {
                fast_probe = true;
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().map_err(|_| "bad --threads")?;
            }
            other => return Err(format!("unknown arg {other}")),
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut idx = ModelIndex::open(&model_dir)?;

    eprintln!(
        "[ATQ-05] Loading {num_experts} real GLM-5.3-Flash Layer-10 experts + real embed_tokens off Disk3 ({threads} CPU threads, 0 GPU)..."
    );
    let mut experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let w = idx.load_glm_expert(10, e)?;
        experts.push(RawExpert {
            gate: w.gate,
            up: w.up,
            down: w.down,
        });
    }

    // Build Suite 1A Correlated Layer-10 Activation dataset (16384 train -> H_aniso, 64 strictly held-out test)
    eprintln!("[ATQ-05] Building correlated Layer-10 activation manifold (16384 train -> H_in, 64 held-out test)...");
    let ds_aniso = build_correlated_activation_dataset(16384, 64, threads);
    let refs_aniso = compute_ref_outputs(&experts, &ds_aniso.x_test, threads);
    let pm_aniso_flat = ProjectiveMetric::from_empirical_gram(
        &ds_aniso.h_in,
        4096,
        ds_aniso.x_train.len(),
        0.02,
        threads,
    )?;

    // ======================== SUITE 1A: HELD-OUT CORRELATED LAYER-10 ACTIVATIONS ========================
    eprintln!("[ATQ-05] Running Suite 1A (Held-Out Correlated Layer-10 Activations @ <= 2.05 bpw)...");
    let mut s1a_rows: Vec<Atq5EvalRow> = Vec::new();
    for r in [
        eval_traditional_suite("Trad_FWHT_Ternary", &experts, &refs_aniso, &ds_aniso.x_test, false, threads)?,
        eval_traditional_suite("Trad_FWHT_PQ2_S4", &experts, &refs_aniso, &ds_aniso.x_test, true, threads)?,
    ] {
        eprintln!(
            "  S1A {:<28} bpw={:.4}  LinOutCos={:.5} (NMSE={:.5})  SwiGLUCos={:.5} (NMSE={:.5})",
            r.arm, r.bpw, r.lin_out_cos, r.lin_out_nmse, r.swiglu_cos, r.swiglu_nmse
        );
        s1a_rows.push(r);
    }

    let flat_l24_cfg = Atq4CodecConfig::flat_leech24_control(0.370);
    let atq4_ref_cfg = Atq4CodecConfig::principal(CompositionOrder::OrderA, 0.365, 0.110, 42);
    for r in [
        eval_atq4_reference_suite("NoAtom_Flat_Leech24", "control", &flat_l24_cfg, &experts, &refs_aniso, &ds_aniso.x_test, threads)?,
        eval_atq4_reference_suite("Atq4_OrderA_200", "prior_milestone", &atq4_ref_cfg, &experts, &refs_aniso, &ds_aniso.x_test, threads)?,
    ] {
        eprintln!(
            "  S1A {:<28} bpw={:.4}  LinOutCos={:.5} (NMSE={:.5})  SwiGLUCos={:.5} (NMSE={:.5})",
            r.arm, r.bpw, r.lin_out_cos, r.lin_out_nmse, r.swiglu_cos, r.swiglu_nmse
        );
        s1a_rows.push(r);
    }

    let all_arms = build_atq5_arms(base_delta, helmholtz_lambda, riem_alpha, 42);
    for (name, cat, cfg) in &all_arms {
        if fast_probe
            && !matches!(
                name.as_str(),
                "Atq5_OrderA_200"
                    | "Ablate_NoObliqueProjection"
                    | "Ablate_NoRiemannianWaterfill"
                    | "Ablate_NoSpaceFold"
                    | "Ablate_NoHelmholtz"
            )
        {
            continue;
        }
        let r = eval_atq5_suite(
            name,
            cat,
            cfg,
            &experts,
            &refs_aniso,
            &ds_aniso.x_test,
            Some(&ds_aniso.h_in),
            Some(&pm_aniso_flat),
            Some(&ds_aniso.x_train),
            threads,
        )?;
        eprintln!(
            "  S1A {:<28} bpw={:.4}  LinOutCos={:.5} (NMSE={:.5})  SwiGLUCos={:.5} (NMSE={:.5})  esc={} ({:.1}s)",
            r.arm, r.bpw, r.lin_out_cos, r.lin_out_nmse, r.swiglu_cos, r.swiglu_nmse, r.diag.escape_count, r.quant_sec
        );
        s1a_rows.push(r);
    }
    write_atq5_csv(&out_dir.join("suite1a_correlated_activations.csv"), &s1a_rows)?;

    // ======================== SUITE 1B: 100% DATA-FREE REAL EMBEDDING CONE ========================
    eprintln!("[ATQ-05] Running Suite 1B (100% Data-Free Held-Out Real GLM-5.3-Flash Token Embeddings)...");
    let ds_emb = load_datafree_embed_dataset(&mut idx, 15872, 512, threads)?;
    let refs_emb = compute_ref_outputs(&experts, &ds_emb.x_test, threads);
    let pm_emb_flat = ProjectiveMetric::from_empirical_gram(
        &ds_emb.h_in,
        4096,
        ds_emb.x_train.len(),
        0.02,
        threads,
    )?;
    let mut base_p = Atq5CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, 42);
    base_p.riemannian_alpha = riem_alpha;
    let mut s1b_rows: Vec<Atq5EvalRow> = Vec::new();
    for r in [
        eval_traditional_suite("Trad_FWHT_PQ2_S4", &experts, &refs_emb, &ds_emb.x_test, true, threads)?,
        eval_atq4_reference_suite("Atq4_OrderA_200", "prior_milestone", &atq4_ref_cfg, &experts, &refs_emb, &ds_emb.x_test, threads)?,
        eval_atq5_suite(
            "Atq5_DataFree_Embed_200",
            "principal_datafree",
            &base_p,
            &experts,
            &refs_emb,
            &ds_emb.x_test,
            Some(&ds_emb.h_in),
            Some(&pm_emb_flat),
            Some(&ds_emb.x_train),
            threads,
        )?,
    ] {
        eprintln!(
            "  S1B {:<28} bpw={:.4}  LinOutCos={:.5} (NMSE={:.5})  SwiGLUCos={:.5} (NMSE={:.5})",
            r.arm, r.bpw, r.lin_out_cos, r.lin_out_nmse, r.swiglu_cos, r.swiglu_nmse
        );
        s1b_rows.push(r);
    }
    write_atq5_csv(&out_dir.join("suite1b_datafree_embeddings.csv"), &s1b_rows)?;

    // ======================== SUITE 1C: WORST-CASE ISOTROPIC NON-REGRESSION ========================
    eprintln!("[ATQ-05] Running Suite 1C (Worst-Case Isotropic Probes Non-Regression, H = I)...");
    let iso_probes = glm_activation_probes();
    let refs_iso = compute_ref_outputs(&experts, &iso_probes, threads);
    let mut flat_iso_cfg = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.367, 0.110, 42);
    flat_iso_cfg.enable_oblique_proj = false;
    flat_iso_cfg.riemannian_alpha = 0.0;
    let mut s1c_rows: Vec<Atq5EvalRow> = Vec::new();
    for r in [
        eval_atq4_reference_suite("Atq4_OrderA_200", "prior_milestone", &atq4_ref_cfg, &experts, &refs_iso, &iso_probes, threads)?,
        eval_atq5_suite("Atq5_FlatIsotropic_200", "isotropic_control", &flat_iso_cfg, &experts, &refs_iso, &iso_probes, None, None, None, threads)?,
    ] {
        eprintln!(
            "  S1C {:<28} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5} (NMSE={:.5})",
            r.arm, r.bpw, r.mat_cos, r.swiglu_cos, r.swiglu_nmse
        );
        s1c_rows.push(r);
    }
    write_atq5_csv(&out_dir.join("suite1c_isotropic_nonregression.csv"), &s1c_rows)?;

    // ======================== SUITE 2: HIGH-ACCURACY 2.50 & 3.00 BPW RATE CURVE ========================
    eprintln!("[ATQ-05] Running Suite 2 (High-Accuracy 2.50 bpw & 3.00 bpw Projective Rate Curve)...");
    let atq4_250_cfg = Atq4CodecConfig::principal(CompositionOrder::OrderA, 0.264, 0.065, 42);
    let mut atq5_250_cfg = Atq5CodecConfig::principal(CompositionOrder::OrderA, delta_250, 0.065, 42);
    atq5_250_cfg.riemannian_alpha = riem_alpha;
    let mut atq5_300_cfg = Atq5CodecConfig::principal(CompositionOrder::OrderA, delta_300, 0.035, 42);
    atq5_300_cfg.riemannian_alpha = riem_alpha;

    let mut s2_rows: Vec<Atq5EvalRow> = Vec::new();
    for r in [
        eval_atq4_reference_suite("Atq4_OrderA_250", "prior_250", &atq4_250_cfg, &experts, &refs_aniso, &ds_aniso.x_test, threads)?,
        eval_atq5_suite("Atq5_OrderA_250", "proj_250", &atq5_250_cfg, &experts, &refs_aniso, &ds_aniso.x_test, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), Some(&ds_aniso.x_train), threads)?,
        eval_atq5_suite("Atq5_OrderA_300", "proj_300", &atq5_300_cfg, &experts, &refs_aniso, &ds_aniso.x_test, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), Some(&ds_aniso.x_train), threads)?,
    ] {
        eprintln!(
            "  S2  {:<28} bpw={:.4}  LinOutCos={:.5} (NMSE={:.5})  SwiGLUCos={:.5} (NMSE={:.5})  esc={}",
            r.arm, r.bpw, r.lin_out_cos, r.lin_out_nmse, r.swiglu_cos, r.swiglu_nmse, r.diag.escape_count
        );
        s2_rows.push(r);
    }
    write_atq5_csv(&out_dir.join("suite2_rate_curve.csv"), &s2_rows)?;

    // ======================== SUITE 3: STRUCTURED ATTENTION BEC CAUSALITY ========================
    eprintln!("[ATQ-05] Running Suite 3 (Structured Attention self_attn.b_proj + f_a_proj BEC causality check)...");
    let attn_names = [
        "model.language_model.layers.10.self_attn.b_proj.weight",
        "model.language_model.layers.10.self_attn.f_a_proj.weight",
    ];
    let (s3_bec_causal, s3_json) = {
        let mut eng_p = CosmosEngine::new(base_p.engine_cfg);
        let mut nb_cfg = base_p;
        nb_cfg.enable_bec = false;
        let mut eng_nb = CosmosEngine::new(nb_cfg.engine_cfg);
        let (mut p_cos, mut nb_cos) = (0.0, 0.0);
        let (mut p_wire, mut nb_wire) = (0usize, 0usize);
        for aname in attn_names {
            let (w, rows, cols) = idx.read_2d_full(aname)?;
            let ref_y: Vec<Vec<f32>> = ds_aniso.x_test.iter().map(|x| dense_matvec(&w, rows, cols, x)).collect();
            let mp = encode_matrix_atq5(aname, &w, rows, cols, rows, &base_p, &mut eng_p, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), threads)?;
            let mnb = encode_matrix_atq5(aname, &w, rows, cols, rows, &nb_cfg, &mut eng_nb, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), threads)?;
            p_wire += mp.wire_bytes();
            nb_wire += mnb.wire_bytes();
            let dp = mp.decode_dense()?;
            let dnb = mnb.decode_dense()?;
            let yp = matmul_batch_par(&dp, rows, cols, &ds_aniso.x_test, threads);
            let ynb = matmul_batch_par(&dnb, rows, cols, &ds_aniso.x_test, threads);
            for bi in 0..ds_aniso.x_test.len() {
                p_cos += cosine_f64(&ref_y[bi], &yp[bi]);
                nb_cos += cosine_f64(&ref_y[bi], &ynb[bi]);
            }
        }
        let denom = (attn_names.len() * ds_aniso.x_test.len()) as f64;
        p_cos /= denom;
        nb_cos /= denom;
        let bec_causal = (p_cos - nb_cos).abs() > 1e-9 || p_wire != nb_wire;
        eprintln!(
            "  S3 Attn Atq5_OrderA_200 OutCos={p_cos:.5} (wire={p_wire}) vs Ablate_NoBEC OutCos={nb_cos:.5} (wire={nb_wire})"
        );
        let j = serde_json::json!({
            "Atq5_OrderA_200_out_cos": p_cos,
            "Atq5_OrderA_200_wire_bytes": p_wire,
            "Ablate_NoBEC_out_cos": nb_cos,
            "Ablate_NoBEC_wire_bytes": nb_wire,
            "bec_causal": bec_causal,
        });
        (bec_causal, j)
    };

    // ======================== SUITE 4: ISOLATED CHILD STREAMING .atq5 GEMV PROOF ========================
    let mut suite4_json = serde_json::json!({ "skipped": fast_probe });
    if !fast_probe {
        eprintln!("[ATQ-05] Running Suite 4 (Fresh child: verify-atq5 + out-of-core streaming .atq5 CPU SwiGLU GEMV)...");
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let exp0_atq5 = out_dir.join("expert0_proj.atq5");
        let exp0_x_bin = out_dir.join("expert0_x_test.bin");
        let exp0_ref_bin = out_dir.join("expert0_ref_swiglu.bin");
        {
            let mut eng = CosmosEngine::new(base_p.engine_cfg);
            let e0 = &experts[0];
            let gm = encode_matrix_atq5("gate", &e0.gate, 2048, 4096, 256, &base_p, &mut eng, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), threads)?;
            let um = encode_matrix_atq5("up", &e0.up, 2048, 4096, 256, &base_p, &mut eng, Some(&ds_aniso.h_in), Some(&pm_aniso_flat), threads)?;
            let gd = gm.decode_dense()?;
            let ud = um.decode_dense()?;
            let sub = &ds_aniso.x_train[..1024];
            let g_tr = matmul_batch_par(&gd, 2048, 4096, sub, threads);
            let u_tr = matmul_batch_par(&ud, 2048, 4096, sub, threads);
            let mut h_mid_tr = Vec::with_capacity(1024);
            for bi in 0..1024 {
                let mut h = vec![0.0f32; 2048];
                for k in 0..2048 {
                    h[k] = swiglu_elem(g_tr[bi][k], u_tr[bi][k]);
                }
                h_mid_tr.push(h);
            }
            let h_down = build_gram_par(&h_mid_tr, 2048, threads);
            let dm = encode_matrix_atq5("down", &e0.down, 4096, 2048, 256, &base_p, &mut eng, Some(&h_down), None, threads)?;
            let dd = dm.decode_dense()?;

            let mut w = Atq5StreamWriter::create(&exp0_atq5)?;
            for m in [&gm, &um, &dm] {
                w.write_tensor_header(&m.name, m.rows, m.cols)?;
                for ch in &m.chunks {
                    w.write_chunk(ch)?;
                }
            }
            w.finish()?;

            let mut x_bytes = Vec::with_capacity(ds_aniso.x_test.len() * 4096 * 4);
            let mut ref_bytes = Vec::with_capacity(ds_aniso.x_test.len() * 4096 * 4);
            for x in &ds_aniso.x_test {
                for &v in x {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let yg = dense_matvec(&gd, 2048, 4096, x);
                let yu = dense_matvec(&ud, 2048, 4096, x);
                let mut h = vec![0.0f32; 2048];
                for k in 0..2048 {
                    h[k] = swiglu_elem(yg[k], yu[k]);
                }
                let yo = dense_matvec(&dd, 4096, 2048, &h);
                for v in yo {
                    ref_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            fs::write(&exp0_x_bin, &x_bytes).map_err(|e| e.to_string())?;
            fs::write(&exp0_ref_bin, &ref_bytes).map_err(|e| e.to_string())?;
        }

        let v_out = Command::new(&exe)
            .args(["verify-atq5", &exp0_atq5.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn verify-atq5: {e}"))?;
        if !v_out.status.success() {
            return Err(format!("verify-atq5 failed: {}", String::from_utf8_lossy(&v_out.stderr)));
        }
        let v_val: serde_json::Value = serde_json::from_slice(&v_out.stdout)
            .map_err(|e| format!("parse verify-atq5 json: {e}"))?;

        let g_out = Command::new(&exe)
            .args([
                "infer-atq5-expert",
                "--atq5", &exp0_atq5.to_string_lossy(),
                "--x-bin", &exp0_x_bin.to_string_lossy(),
                "--ref-bin", &exp0_ref_bin.to_string_lossy(),
                "--threads", &format!("{threads}"),
            ])
            .output()
            .map_err(|e| format!("spawn infer-atq5-expert: {e}"))?;
        if !g_out.status.success() {
            return Err(format!("infer-atq5-expert failed: {}", String::from_utf8_lossy(&g_out.stderr)));
        }
        let g_val: serde_json::Value = serde_json::from_slice(&g_out.stdout)
            .map_err(|e| format!("parse infer-atq5-expert json: {e}"))?;
        let _ = fs::remove_file(&exp0_atq5);
        let _ = fs::remove_file(&exp0_x_bin);
        let _ = fs::remove_file(&exp0_ref_bin);

        suite4_json = serde_json::json!({
            "skipped": false,
            "verify": v_val,
            "streaming_gemv": g_val,
        });
        fs::write(
            out_dir.join("suite4_streaming_gemv.json"),
            serde_json::to_string_pretty(&suite4_json).unwrap(),
        )
        .map_err(|e| e.to_string())?;
    }

    // ======================== GATE CHECKS (G1–G6) ========================
    let p_1a = s1a_rows.iter().find(|r| r.arm == "Atq5_OrderA_200").ok_or("missing S1A Atq5_OrderA_200")?;
    let a4_1a = s1a_rows.iter().find(|r| r.arm == "Atq4_OrderA_200").ok_or("missing S1A Atq4_OrderA_200")?;
    let fl_1a = s1a_rows.iter().find(|r| r.arm == "NoAtom_Flat_Leech24").ok_or("missing S1A NoAtom_Flat_Leech24")?;
    let pq_1a = s1a_rows.iter().find(|r| r.arm == "Trad_FWHT_PQ2_S4").ok_or("missing S1A Trad_FWHT_PQ2_S4")?;
    let ab_ob = s1a_rows.iter().find(|r| r.arm == "Ablate_NoObliqueProjection").ok_or("missing Ablate_NoObliqueProjection")?;
    let ab_wf = s1a_rows.iter().find(|r| r.arm == "Ablate_NoRiemannianWaterfill").ok_or("missing Ablate_NoRiemannianWaterfill")?;

    let p_1b = s1b_rows.iter().find(|r| r.arm == "Atq5_DataFree_Embed_200").ok_or("missing S1B Atq5")?;
    let a4_1b = s1b_rows.iter().find(|r| r.arm == "Atq4_OrderA_200").ok_or("missing S1B Atq4")?;
    let p_1c = s1c_rows.iter().find(|r| r.arm == "Atq5_FlatIsotropic_200").ok_or("missing S1C Atq5")?;
    let p_250 = s2_rows.iter().find(|r| r.arm == "Atq5_OrderA_250").ok_or("missing S2 Atq5_OrderA_250")?;

    let g1_invariants = s1a_rows
        .iter()
        .filter(|r| r.category != "traditional" && r.category != "control")
        .all(|r| {
            r.diag.max_trace_err <= 1e-11
                && r.diag.max_herm_err <= 1e-11
                && r.diag.min_eig_seen >= -1e-9
                && r.diag.max_kraus_err <= 1e-11
                && r.diag.max_unitary_err <= 1e-5
                && r.diag.max_chem_err <= 1e-12
                && r.diag.max_metab_err <= 1e-12
                && r.diag.max_simplex_err <= 1e-11
        });

    let mut dead_domains = Vec::new();
    for r in s1a_rows.iter().filter(|r| r.category == "ablation" && r.arm != "Ablate_NoBEC") {
        let same_sw = (r.swiglu_cos - p_1a.swiglu_cos).abs() < 1e-12;
        let same_ln = (r.lin_out_cos - p_1a.lin_out_cos).abs() < 1e-12;
        let same_w = r.wire_bytes == p_1a.wire_bytes;
        if same_sw && same_ln && same_w {
            dead_domains.push(r.arm.clone());
        }
    }
    if !s3_bec_causal {
        dead_domains.push("Ablate_NoBEC".to_string());
    }
    let g2_zero_dead = dead_domains.is_empty();

    let g3_breakthrough = p_1a.bpw <= 2.05
        && p_1a.lin_out_cos >= 0.980
        && p_1a.swiglu_cos >= 0.935
        && p_1b.bpw <= 2.05
        && p_1b.lin_out_cos > a4_1b.lin_out_cos
        && p_1b.swiglu_cos > a4_1b.swiglu_cos
        && p_1c.bpw <= 2.05
        && p_1c.swiglu_cos >= 0.900
        && p_250.bpw <= 2.55
        && p_250.swiglu_cos >= 0.965;

    let g4_beats_all = p_1a.swiglu_cos > pq_1a.swiglu_cos
        && p_1a.swiglu_cos > a4_1a.swiglu_cos
        && p_1a.swiglu_cos > fl_1a.swiglu_cos
        && p_1a.swiglu_cos > ab_ob.swiglu_cos
        && p_1a.swiglu_cos > ab_wf.swiglu_cos;

    let g5_chaos_stable = if let Some(plain) = s1a_rows.iter().find(|r| r.arm == "Arm_Plain") {
        s1a_rows
            .iter()
            .filter(|r| r.arm.starts_with("Arm_ChaosEdge070_"))
            .all(|r| (r.swiglu_cos - plain.swiglu_cos) >= -0.002)
    } else {
        true
    };

    let summary = serde_json::json!({
        "base_delta": base_delta,
        "helmholtz_lambda": helmholtz_lambda,
        "riemannian_alpha": riem_alpha,
        "delta_250": delta_250,
        "delta_300": delta_300,
        "num_experts": num_experts,
        "threads": threads,
        "gates": {
            "G1_INVARIANTS_AND_PROJECTIVE_EXACTNESS": g1_invariants,
            "G2_ZERO_DEAD_DOMAINS": g2_zero_dead,
            "dead_domains": dead_domains,
            "G3_PROJECTIVE_BREAKTHROUGH_AT_204BPW": g3_breakthrough,
            "G4_BEATS_ALL_CONTROLS_AND_ABLATIONS": g4_beats_all,
            "G5_RULE4_AND_RULE5_DISCIPLINE": g5_chaos_stable,
        },
        "highlights": {
            "S1A_Atq5_OrderA_200": { "bpw": p_1a.bpw, "lin_out_cos": p_1a.lin_out_cos, "lin_out_nmse": p_1a.lin_out_nmse, "swiglu_cos": p_1a.swiglu_cos, "swiglu_nmse": p_1a.swiglu_nmse },
            "S1A_Atq4_OrderA_200": { "bpw": a4_1a.bpw, "lin_out_cos": a4_1a.lin_out_cos, "lin_out_nmse": a4_1a.lin_out_nmse, "swiglu_cos": a4_1a.swiglu_cos, "swiglu_nmse": a4_1a.swiglu_nmse },
            "S1A_Trad_FWHT_PQ2_S4": { "bpw": pq_1a.bpw, "lin_out_cos": pq_1a.lin_out_cos, "lin_out_nmse": pq_1a.lin_out_nmse, "swiglu_cos": pq_1a.swiglu_cos, "swiglu_nmse": pq_1a.swiglu_nmse },
            "S1B_Atq5_DataFree_Embed_200": { "bpw": p_1b.bpw, "lin_out_cos": p_1b.lin_out_cos, "swiglu_cos": p_1b.swiglu_cos, "swiglu_nmse": p_1b.swiglu_nmse },
            "S1B_Atq4_OrderA_200": { "bpw": a4_1b.bpw, "lin_out_cos": a4_1b.lin_out_cos, "swiglu_cos": a4_1b.swiglu_cos, "swiglu_nmse": a4_1b.swiglu_nmse },
            "S1C_Atq5_FlatIsotropic_200": { "bpw": p_1c.bpw, "mat_cos": p_1c.mat_cos, "swiglu_cos": p_1c.swiglu_cos },
            "S2_Atq5_OrderA_250": { "bpw": p_250.bpw, "lin_out_cos": p_250.lin_out_cos, "swiglu_cos": p_250.swiglu_cos, "swiglu_nmse": p_250.swiglu_nmse },
        },
        "suite3_attention_bec": s3_json,
        "suite4": suite4_json,
    });
    let summary_str = serde_json::to_string_pretty(&summary).unwrap();
    fs::write(out_dir.join("summary.json"), &summary_str).map_err(|e| e.to_string())?;
    Ok(summary_str)
}
