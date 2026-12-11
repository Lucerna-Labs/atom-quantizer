//! Zero-GPU `ATQ-02` Cosmological Field & String-Theory `E_8` Benchmark & Streaming CLI Runner.
//!
//! Executes all precommitted Suites 1–4 on real `GLM-5.3-Flash-Uncensored-FP8` weights read-only
//! off `Disk3` (`0` GPU, multi-threaded CPU) and writes structured CSV + JSON receipts.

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
    build_expert_reference, cosine_f64, dense_matvec, evaluate_quantized_expert,
    glm_activation_probes, nmse_f64, quantize_matrix_cpu, read_vm_hwm_mib, swiglu_elem, AtqMode,
    ExpertReference,
};
use crate::cosmos_bw16_codec::{
    encode_matrix_atq3, stream_shard_to_atq3, verify_atq3_stream, Atq3CodecConfig,
};
use crate::cosmos_codec::{
    encode_matrix_cosmos, stream_shard_to_atq2, verify_atq2_stream, CosmosCodecConfig,
    CosmosDiagnostics,
};
use crate::cosmos_leech24_codec::{
    encode_matrix_atq4, stream_atq4_gemv_batch, stream_shard_to_atq4, verify_atq4_stream,
    Atq4CodecConfig, Atq4StreamWriter,
};
use crate::metrics;
use crate::safetensors::{f16_to_f32, f32_to_f16, ModelIndex};
use crate::{stacks, wq};

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(24)
}

#[derive(Clone, Debug)]
struct ExpertEvalRow {
    arm: String,
    category: String,
    wire_bytes: usize,
    total_params: usize,
    bpw: f64,
    mat_cos: f64,
    mat_nmse: f64,
    bidir_kl: f64,
    swiglu_cos: f64,
    swiglu_nmse: f64,
    quant_sec: f64,
    mib_per_sec: f64,
    diag: CosmosDiagnostics,
}

#[derive(Clone, Debug)]
struct AttnEvalRow {
    arm: String,
    category: String,
    wire_bytes: usize,
    total_params: usize,
    bpw: f64,
    mat_cos: f64,
    mat_nmse: f64,
    out_cos: f64,
    out_nmse: f64,
    quant_sec: f64,
}

/// Optimal 4-level Gaussian Lloyd-Max centroids (`N(0,1)`): `[-1.5104, -0.4528, +0.4528, +1.5104]`.
const LLOYD_MAX_2BIT: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const LLOYD_MID: f32 = 0.9815988;

fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Traditional 2-bit Gaussian Lloyd-Max (`PQ2_S4`) with optional FWHT rotation and `f16` group RMS.
/// Exact wire bytes = `ceil(n*2/8) + (n/group)*2 + 64` frame overhead.
fn eval_pq2_lloyd_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    group: usize,
    use_fwht: bool,
    threads: usize,
) -> (Vec<f32>, usize) {
    let nw = threads.clamp(1, 24).min(rows.max(1));
    let rpw = rows.div_ceil(nw);
    let mut parts: Vec<Vec<f32>> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for tid in 0..nw {
            let rs = tid * rpw;
            if rs >= rows {
                continue;
            }
            let re = (rs + rpw).min(rows);
            hs.push(s.spawn(move || {
                let mut out = vec![0.0f32; (re - rs) * cols];
                let mut row_buf = vec![0.0f32; cols];
                for r in rs..re {
                    row_buf.copy_from_slice(&w[r * cols..(r + 1) * cols]);
                    if use_fwht && cols.is_power_of_two() {
                        fwht_inplace(&mut row_buf);
                    }
                    let mut c = 0usize;
                    while c < cols {
                        let c1 = (c + group).min(cols);
                        let mut sq = 0.0f64;
                        for j in c..c1 {
                            sq += (row_buf[j] as f64) * (row_buf[j] as f64);
                        }
                        let rms = (sq / ((c1 - c) as f64)).sqrt() as f32;
                        let rms_q = f16_to_f32(f32_to_f16(rms));
                        if rms_q > 1e-12 {
                            let inv = 1.0 / rms_q;
                            for j in c..c1 {
                                let z = row_buf[j] * inv;
                                let idx = if z < -LLOYD_MID {
                                    0
                                } else if z < 0.0 {
                                    1
                                } else if z < LLOYD_MID {
                                    2
                                } else {
                                    3
                                };
                                row_buf[j] = LLOYD_MAX_2BIT[idx] * rms_q;
                            }
                        } else {
                            for j in c..c1 {
                                row_buf[j] = 0.0;
                            }
                        }
                        c = c1;
                    }
                    if use_fwht && cols.is_power_of_two() {
                        fwht_inplace(&mut row_buf);
                    }
                    out[(r - rs) * cols..(r - rs + 1) * cols].copy_from_slice(&row_buf);
                }
                out
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let mut rec = Vec::with_capacity(rows * cols);
    for p in parts {
        rec.extend_from_slice(&p);
    }
    let n = rows * cols;
    let n_groups = rows * cols.div_ceil(group);
    let wire_bytes = n.div_ceil(4) + n_groups * 2 + 64;
    (rec, wire_bytes)
}

fn eval_legacy_v024_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    seed: u64,
    threads: usize,
) -> (Vec<f32>, usize) {
    let nw = threads.clamp(1, 24).min(rows.max(1));
    let rpw = rows.div_ceil(nw);
    let mut parts: Vec<(Vec<f32>, usize)> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for tid in 0..nw {
            let rs = tid * rpw;
            if rs >= rows {
                continue;
            }
            let re = (rs + rpw).min(rows);
            hs.push(s.spawn(move || {
                let nr = re - rs;
                let sub = &w[rs * cols..re * cols];
                let norms = stacks::row_l2_norms(sub, nr, cols);
                let mut work = sub.to_vec();
                stacks::row_hadamard_8_apply(&mut work, nr, cols);
                let comp = wq::encode_q2_optimized(&work, seed ^ (tid as u64), None);
                let mut dec = wq::expand(&comp);
                stacks::row_hadamard_8_apply(&mut dec, nr, cols);
                let rec = stacks::preserve_row_norm(dec, &norms, nr, cols);
                let bytes = comp.packed.len() + comp.scales.len() * 4 + norms.len() * 4;
                (rec, bytes)
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let mut rec = Vec::with_capacity(rows * cols);
    let mut wire = 64usize;
    for (r, b) in parts {
        rec.extend_from_slice(&r);
        wire += b;
    }
    (rec, wire)
}

fn eval_dense_swiglu(
    rf: &ExpertReference,
    g_dec: &[f32],
    u_dec: &[f32],
    d_dec: &[f32],
    threads: usize,
) -> (f64, f64, f64, f64, f64) {
    let g_cos = cosine_f64(&rf.gate, g_dec);
    let u_cos = cosine_f64(&rf.up, u_dec);
    let d_cos = cosine_f64(&rf.down, d_dec);
    let mat_cos = (g_cos + u_cos + d_cos) / 3.0;

    let mat_nmse =
        (nmse_f64(&rf.gate, g_dec) + nmse_f64(&rf.up, u_dec) + nmse_f64(&rf.down, d_dec)) / 3.0;

    let (kf1, kr1) =
        metrics::kl_bidirectional_output(&rf.gate, g_dec, 2048, 4096, 2, 11).unwrap_or((0.0, 0.0));
    let (kf2, kr2) =
        metrics::kl_bidirectional_output(&rf.up, u_dec, 2048, 4096, 2, 29).unwrap_or((0.0, 0.0));
    let (kf3, kr3) =
        metrics::kl_bidirectional_output(&rf.down, d_dec, 4096, 2048, 2, 47).unwrap_or((0.0, 0.0));
    let bidir_kl = (0.5 * (kf1 + kr1) + 0.5 * (kf2 + kr2) + 0.5 * (kf3 + kr3)) / 3.0;

    let probes = glm_activation_probes();
    let n = probes.len();
    let nw = threads.clamp(1, 24).min(n);
    let per = n.div_ceil(nw);
    let mut parts: Vec<Vec<Vec<f32>>> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for w in 0..nw {
            let st = w * per;
            if st >= n {
                continue;
            }
            let en = (st + per).min(n);
            hs.push(s.spawn(move || {
                probes[st..en]
                    .iter()
                    .map(|x| {
                        let g = dense_matvec(g_dec, 2048, 4096, x);
                        let u = dense_matvec(u_dec, 2048, 4096, x);
                        let mut mid = vec![0.0f32; 2048];
                        for i in 0..2048 {
                            mid[i] = swiglu_elem(g[i], u[i]);
                        }
                        dense_matvec(d_dec, 4096, 2048, &mid)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let ys: Vec<Vec<f32>> = parts.into_iter().flatten().collect();
    let mut sw_cos = 0.0f64;
    let mut sw_nmse = 0.0f64;
    for pi in 0..n {
        sw_cos += cosine_f64(&rf.ref_outputs[pi], &ys[pi]);
        sw_nmse += nmse_f64(&rf.ref_outputs[pi], &ys[pi]);
    }
    (
        mat_cos,
        mat_nmse,
        bidir_kl,
        sw_cos / (n as f64),
        sw_nmse / (n as f64),
    )
}

fn eval_atq1_traditional_suite(
    arm: &str,
    mode: AtqMode,
    refs: &[ExpertReference],
    threads: usize,
) -> Result<ExpertEvalRow, String> {
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;

    for (ei, rf) in refs.iter().enumerate() {
        let seed = 0x51A0_0000u64 ^ (ei as u64);
        let t0 = std::time::Instant::now();
        let g = quantize_matrix_cpu("gate", &rf.gate, 2048, 4096, 256, mode, seed ^ 1, threads)?;
        let u = quantize_matrix_cpu("up", &rf.up, 2048, 4096, 256, mode, seed ^ 2, threads)?;
        let d = quantize_matrix_cpu("down", &rf.down, 4096, 2048, 256, mode, seed ^ 3, threads)?;
        q_sec += t0.elapsed().as_secs_f64();

        let ev = evaluate_quantized_expert(rf, &g, &u, &d, threads);
        let g_dec = g.decode_dense();
        let u_dec = u.decode_dense();
        let d_dec = d.decode_dense();
        mat_nmse_s +=
            (nmse_f64(&rf.gate, &g_dec) + nmse_f64(&rf.up, &u_dec) + nmse_f64(&rf.down, &d_dec))
                / 3.0;
        wire += g.wire_bytes() + u.wire_bytes() + d.wire_bytes();
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += (ev.gate_cos + ev.up_cos + ev.down_cos) / 3.0;
        kl_s += ev.mean_bidir_kl;
        sw_cos_s += ev.swiglu_cos;
        sw_nmse_s += ev.swiglu_nmse;
    }
    let k = refs.len() as f64;
    Ok(ExpertEvalRow {
        arm: arm.to_string(),
        category: "traditional".to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64 * 1.0) / (1048576.0 * q_sec.max(1e-6)),
        diag: CosmosDiagnostics::default(),
    })
}

fn eval_pq2_suite(
    arm: &str,
    group: usize,
    use_fwht: bool,
    refs: &[ExpertReference],
    threads: usize,
) -> ExpertEvalRow {
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;

    for rf in refs {
        let t0 = std::time::Instant::now();
        let (gd, gw) = eval_pq2_lloyd_matrix(&rf.gate, 2048, 4096, group, use_fwht, threads);
        let (ud, uw) = eval_pq2_lloyd_matrix(&rf.up, 2048, 4096, group, use_fwht, threads);
        let (dd, dw) = eval_pq2_lloyd_matrix(&rf.down, 4096, 2048, group, use_fwht, threads);
        q_sec += t0.elapsed().as_secs_f64();
        let (mc, mn, kl, sc, sn) = eval_dense_swiglu(rf, &gd, &ud, &dd, threads);
        wire += gw + uw + dw;
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += mc;
        mat_nmse_s += mn;
        kl_s += kl;
        sw_cos_s += sc;
        sw_nmse_s += sn;
    }
    let k = refs.len() as f64;
    ExpertEvalRow {
        arm: arm.to_string(),
        category: "traditional".to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64) / (1048576.0 * q_sec.max(1e-6)),
        diag: CosmosDiagnostics::default(),
    }
}

fn eval_legacy_suite(refs: &[ExpertReference], threads: usize) -> ExpertEvalRow {
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;

    for (ei, rf) in refs.iter().enumerate() {
        let seed = 0xA202_0000u64 ^ (ei as u64);
        let t0 = std::time::Instant::now();
        let (gd, gw) = eval_legacy_v024_matrix(&rf.gate, 2048, 4096, seed ^ 1, threads);
        let (ud, uw) = eval_legacy_v024_matrix(&rf.up, 2048, 4096, seed ^ 2, threads);
        let (dd, dw) = eval_legacy_v024_matrix(&rf.down, 4096, 2048, seed ^ 3, threads);
        q_sec += t0.elapsed().as_secs_f64();
        let (mc, mn, kl, sc, sn) = eval_dense_swiglu(rf, &gd, &ud, &dd, threads);
        wire += gw + uw + dw;
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += mc;
        mat_nmse_s += mn;
        kl_s += kl;
        sw_cos_s += sc;
        sw_nmse_s += sn;
    }
    let k = refs.len() as f64;
    ExpertEvalRow {
        arm: "Trad_Legacy_v024_Q2".to_string(),
        category: "traditional".to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64) / (1048576.0 * q_sec.max(1e-6)),
        diag: CosmosDiagnostics::default(),
    }
}

fn eval_cosmos_suite(
    arm: &str,
    category: &str,
    cfg: &CosmosCodecConfig,
    refs: &[ExpertReference],
    threads: usize,
) -> Result<ExpertEvalRow, String> {
    // Persistent living organism across all matrices & experts!
    let mut engine = CosmosEngine::new(cfg.engine_cfg);
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;
    let mut agg_diag = CosmosDiagnostics::default();

    for rf in refs {
        let t0 = std::time::Instant::now();
        let gm = encode_matrix_cosmos("gate", &rf.gate, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let um = encode_matrix_cosmos("up", &rf.up, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let dm = encode_matrix_cosmos("down", &rf.down, 4096, 2048, 256, cfg, &mut engine, threads)?;
        q_sec += t0.elapsed().as_secs_f64();

        for d in [&gm.diagnostics, &um.diagnostics, &dm.diagnostics] {
            agg_diag.chunks_evolved += d.chunks_evolved;
            agg_diag.max_trace_err = agg_diag.max_trace_err.max(d.max_trace_err);
            agg_diag.max_herm_err = agg_diag.max_herm_err.max(d.max_herm_err);
            agg_diag.min_eig_seen = agg_diag.min_eig_seen.min(d.min_eig_seen);
            agg_diag.max_kraus_err = agg_diag.max_kraus_err.max(d.max_kraus_err);
            agg_diag.max_unitary_err = agg_diag.max_unitary_err.max(d.max_unitary_err);
            agg_diag.max_chem_err = agg_diag.max_chem_err.max(d.max_chem_err);
            agg_diag.max_metab_err = agg_diag.max_metab_err.max(d.max_metab_err);
            agg_diag.max_simplex_err = agg_diag.max_simplex_err.max(d.max_simplex_err);
            agg_diag.escape_count += d.escape_count;
            agg_diag.mean_immune_alarm += d.mean_immune_alarm;
            agg_diag.mean_fidelity += d.mean_fidelity;
            agg_diag.mean_bath_temp += d.mean_bath_temp;
        }

        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;
        let dd = dm.decode_dense()?;
        let (mc, mn, kl, sc, sn) = eval_dense_swiglu(rf, &gd, &ud, &dd, threads);

        wire += gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += mc;
        mat_nmse_s += mn;
        kl_s += kl;
        sw_cos_s += sc;
        sw_nmse_s += sn;
    }
    let m_cnt = (refs.len() * 3).max(1) as f64;
    agg_diag.mean_immune_alarm /= m_cnt;
    agg_diag.mean_fidelity /= m_cnt;
    agg_diag.mean_bath_temp /= m_cnt;

    let k = refs.len() as f64;
    Ok(ExpertEvalRow {
        arm: arm.to_string(),
        category: category.to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64) / (1048576.0 * q_sec.max(1e-6)),
        diag: agg_diag,
    })
}

fn build_shared_expert_ref(idx: &mut ModelIndex, layer: usize, threads: usize) -> Result<ExpertReference, String> {
    let prefix = format!("model.language_model.layers.{layer}.mlp.shared_experts");
    let (gate, _, _) = idx.read_2d_full(&format!("{prefix}.gate_proj.weight"))?;
    let (up, _, _) = idx.read_2d_full(&format!("{prefix}.up_proj.weight"))?;
    let (down, _, _) = idx.read_2d_full(&format!("{prefix}.down_proj.weight"))?;
    Ok(build_expert_reference(layer, 999, gate, up, down, threads))
}

struct AttnTensorRef {
    name: String,
    w: Vec<f32>,
    rows: usize,
    cols: usize,
    ref_outs: Vec<Vec<f32>>,
}

fn eval_attn_tensors_dense(
    refs: &[AttnTensorRef],
    decs: &[(Vec<f32>, usize)],
    probes: &[Vec<f32>],
) -> (usize, usize, f64, f64, f64, f64) {
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mc = 0.0;
    let mut mn = 0.0;
    let mut oc = 0.0;
    let mut on = 0.0;
    for (r, (dec, wb)) in refs.iter().zip(decs.iter()) {
        wire += *wb;
        params += r.w.len();
        mc += cosine_f64(&r.w, dec);
        mn += nmse_f64(&r.w, dec);
        let mut t_oc = 0.0;
        let mut t_on = 0.0;
        for (pi, x) in probes.iter().enumerate() {
            let y = dense_matvec(dec, r.rows, r.cols, x);
            t_oc += cosine_f64(&r.ref_outs[pi], &y);
            t_on += nmse_f64(&r.ref_outs[pi], &y);
        }
        oc += t_oc / (probes.len() as f64);
        on += t_on / (probes.len() as f64);
    }
    let k = refs.len() as f64;
    (wire, params, mc / k, mn / k, oc / k, on / k)
}

fn write_expert_csv(path: &Path, rows: &[ExpertEvalRow]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    writeln!(
        f,
        "arm,category,wire_bytes,total_params,bpw,mat_cos,mat_nmse,bidir_kl,swiglu_cos,swiglu_nmse,quant_sec,mib_per_sec,escapes,max_trace_err,max_herm_err,min_eig_seen,max_kraus_err,max_unitary_err,max_chem_err,max_metab_err,max_simplex_err"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4},{:.2},{},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e}",
            r.arm,
            r.category,
            r.wire_bytes,
            r.total_params,
            r.bpw,
            r.mat_cos,
            r.mat_nmse,
            r.bidir_kl,
            r.swiglu_cos,
            r.swiglu_nmse,
            r.quant_sec,
            r.mib_per_sec,
            r.diag.escape_count,
            r.diag.max_trace_err,
            r.diag.max_herm_err,
            r.diag.min_eig_seen,
            r.diag.max_kraus_err,
            r.diag.max_unitary_err,
            r.diag.max_chem_err,
            r.diag.max_metab_err,
            r.diag.max_simplex_err,
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_attn_csv(path: &Path, rows: &[AttnEvalRow]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| e.to_string())?;
    writeln!(
        f,
        "arm,category,wire_bytes,total_params,bpw,mat_cos,mat_nmse,out_cos,out_nmse,quant_sec"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        writeln!(
            f,
            "{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.4}",
            r.arm,
            r.category,
            r.wire_bytes,
            r.total_params,
            r.bpw,
            r.mat_cos,
            r.mat_nmse,
            r.out_cos,
            r.out_nmse,
            r.quant_sec
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn build_ablation_arms(base_delta: f32, seed: u64) -> Vec<(String, String, CosmosCodecConfig)> {
    let mut arms = Vec::new();
    let base = CosmosCodecConfig::principal(CompositionOrder::OrderA, base_delta, seed);

    // 3 Rule-2 Orders at primary target (~2.00 bpw) + Compact (~1.75 bpw) OrderA
    arms.push(("Cosmos_OrderA_200".into(), "principal".into(), base));
    arms.push((
        "Cosmos_OrderB_200".into(),
        "order".into(),
        CosmosCodecConfig::principal(CompositionOrder::OrderB, base_delta, seed),
    ));
    arms.push((
        "Cosmos_OrderC_200".into(),
        "order".into(),
        CosmosCodecConfig::principal(CompositionOrder::OrderC, base_delta, seed),
    ));
    arms.push((
        "Cosmos_OrderA_Compact175".into(),
        "compact".into(),
        CosmosCodecConfig::principal(CompositionOrder::OrderA, base_delta * 1.20, seed),
    ));

    // Bare flat E_8 control (matched base_delta)
    arms.push((
        "NoAtom_Flat_E8".into(),
        "control".into(),
        CosmosCodecConfig::flat_e8_control(base_delta),
    ));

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

    // All 12 individual domain ablations (G2: every single one MUST have |delta| > 0)
    let make_ab = |name: &str, f: fn(&mut DomainMask)| -> (String, String, CosmosCodecConfig) {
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

    // Mandatory 4-Arm Hot & Cold vs Rule 5 Dual Chaos Matrix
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
        arms.push(("Arm_SingleLogistic015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::ChirikovOnly;
        arms.push(("Arm_SingleChirikov015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::DualLow015;
        arms.push(("Arm_ChaosLow015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::DualEdge070;
        arms.push(("Arm_ChaosEdge070".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::HotColdCycle;
        c.engine_cfg.chaos = ChaosMode::DualLow015;
        arms.push(("Arm_CombinedHotColdChaos".into(), "thermo_chaos".into(), c));
    }

    arms
}

pub fn run_quant_cosmos_shard(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut shard = "model-00031-of-00062.safetensors".to_string();
    let mut out_path = PathBuf::from("/tmp/shard31.atq2");
    let mut base_delta = 1.04f32;
    let mut chunk_rows = 256usize;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--shard" => {
                i += 1;
                shard = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--delta" => {
                i += 1;
                base_delta = args[i].parse().map_err(|_| "bad --delta")?;
            }
            "--chunk-rows" => {
                i += 1;
                chunk_rows = args[i].parse().map_err(|_| "bad --chunk-rows")?;
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().map_err(|_| "bad --threads")?;
            }
            other => return Err(format!("unknown arg {other}")),
        }
        i += 1;
    }

    let cfg = CosmosCodecConfig::principal(CompositionOrder::OrderA, base_delta, 42);
    let rep = stream_shard_to_atq2(&model_dir, &shard, &out_path, chunk_rows, &cfg, threads)?;
    let j = serde_json::json!({
        "shard_name": rep.shard_name,
        "source_bytes": rep.source_bytes,
        "out_bytes": rep.out_bytes,
        "compression_vs_fp8": (rep.source_bytes as f64) / (rep.out_bytes.max(1) as f64),
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_written": rep.chunks_written,
        "total_params": rep.total_params,
        "effective_bpw": rep.effective_bpw,
        "elapsed_sec": rep.elapsed_sec,
        "mib_per_sec": (rep.source_bytes as f64) / (1048576.0 * rep.elapsed_sec.max(1e-6)),
        "peak_rss_mib": rep.peak_rss_mib,
        "escapes": rep.diagnostics.escape_count,
        "max_trace_err": rep.diagnostics.max_trace_err,
        "max_herm_err": rep.diagnostics.max_herm_err,
        "min_eig_seen": rep.diagnostics.min_eig_seen,
        "max_kraus_err": rep.diagnostics.max_kraus_err,
        "max_unitary_err": rep.diagnostics.max_unitary_err,
        "max_chem_err": rep.diagnostics.max_chem_err,
        "max_metab_err": rep.diagnostics.max_metab_err,
        "max_simplex_err": rep.diagnostics.max_simplex_err,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_verify_cosmos(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("usage: verify-cosmos <file.atq2>".into());
    }
    let rep = verify_atq2_stream(Path::new(&args[0]))?;
    let j = serde_json::json!({
        "format": "ATQ2",
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_verified": rep.chunks_verified,
        "total_params": rep.total_params,
        "file_bytes": rep.file_bytes,
        "peak_rss_mib": rep.peak_rss_mib,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_bench_cosmos(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut out_dir = PathBuf::from("research/atq02-cosmos-discovery-2026-12-11");
    let mut base_delta = 1.04f32;
    let mut num_experts = 4usize;
    let mut skip_suite4 = false;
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
            "--experts" => {
                i += 1;
                num_experts = args[i].parse().map_err(|_| "bad --experts")?;
            }
            "--skip-suite4" => {
                skip_suite4 = true;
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
        "[ATQ-02] Loading {num_experts} real GLM-5.3-Flash layer-10 routed experts + shared expert + self_attn off Disk3 ({threads} CPU threads, 0 GPU)..."
    );
    let mut routed_refs = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let w = idx.load_glm_expert(10, e)?;
        routed_refs.push(build_expert_reference(
            w.layer, w.expert, w.gate, w.up, w.down, threads,
        ));
    }
    let shared_ref = build_shared_expert_ref(&mut idx, 10, threads)?;

    let attn_names = [
        "model.language_model.layers.10.self_attn.b_proj.weight",
        "model.language_model.layers.10.self_attn.f_a_proj.weight",
    ];
    let probes = glm_activation_probes();
    let mut attn_refs = Vec::new();
    for aname in attn_names {
        let (w, rows, cols) = idx.read_2d_full(aname)?;
        let ref_outs: Vec<Vec<f32>> = probes
            .iter()
            .map(|x| dense_matvec(&w, rows, cols, x))
            .collect();
        attn_refs.push(AttnTensorRef {
            name: aname.to_string(),
            w,
            rows,
            cols,
            ref_outs,
        });
    }

    // ======================== SUITE 1: ROUTED EXPERTS ========================
    eprintln!("[ATQ-02] Running Suite 1 (Routed Experts: 7 Traditional + NoAtom_Flat_E8 + Cosmos Orders + Rule 4 + 12 Ablations + 4-Arm Thermo/Chaos)...");
    let mut s1_rows: Vec<ExpertEvalRow> = Vec::new();

    let mode_rtn = AtqMode::T1 {
        rot_dim: 0,
        thermo_lift: false,
        group_size: 128,
    };
    let mode_fwht_t1 = AtqMode::T1 {
        rot_dim: 128,
        thermo_lift: false,
        group_size: 128,
    };
    let mode_fwht_t1r2 = AtqMode::T1Refract {
        rot_dim: 128,
        thermo_lift: false,
        group_size: 128,
        top_k: 2,
    };
    let mode_fwht_t2 = AtqMode::T2Dual {
        rot_dim: 128,
        thermo_lift: false,
        group_size: 128,
    };

    s1_rows.push(eval_atq1_traditional_suite(
        "Trad_RTN_Ternary",
        mode_rtn,
        &routed_refs,
        threads,
    )?);
    s1_rows.push(eval_atq1_traditional_suite(
        "Trad_FWHT_Ternary",
        mode_fwht_t1,
        &routed_refs,
        threads,
    )?);
    s1_rows.push(eval_atq1_traditional_suite(
        "Trad_FWHT_T1R2",
        mode_fwht_t1r2,
        &routed_refs,
        threads,
    )?);
    s1_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, &routed_refs, threads));
    s1_rows.push(eval_pq2_suite(
        "Trad_FWHT_PQ2_S4",
        128,
        true,
        &routed_refs,
        threads,
    ));
    s1_rows.push(eval_legacy_suite(&routed_refs, threads));
    s1_rows.push(eval_atq1_traditional_suite(
        "Trad_FWHT_T2",
        mode_fwht_t2,
        &routed_refs,
        threads,
    )?);

    let cosmos_arms = build_ablation_arms(base_delta, 42);
    for (name, cat, cfg) in &cosmos_arms {
        let row = eval_cosmos_suite(name, cat, cfg, &routed_refs, threads)?;
        eprintln!(
            "  S1 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  ({:.1} MiB/s)",
            row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse, row.mib_per_sec
        );
        s1_rows.push(row);
    }
    write_expert_csv(&out_dir.join("suite1_routed_experts.csv"), &s1_rows)?;

    // ======================== SUITE 2: HEAVY-TAILED SHARED EXPERT ========================
    eprintln!("[ATQ-02] Running Suite 2 (Heavy-Tailed Shared Expert, max/std = 25.05x)...");
    let shared_slice = std::slice::from_ref(&shared_ref);
    let mut s2_rows: Vec<ExpertEvalRow> = Vec::new();
    s2_rows.push(eval_atq1_traditional_suite(
        "Trad_FWHT_Ternary",
        mode_fwht_t1,
        shared_slice,
        threads,
    )?);
    s2_rows.push(eval_atq1_traditional_suite(
        "Trad_FWHT_T1R2",
        mode_fwht_t1r2,
        shared_slice,
        threads,
    )?);
    s2_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, shared_slice, threads));
    s2_rows.push(eval_pq2_suite(
        "Trad_FWHT_PQ2_S4",
        128,
        true,
        shared_slice,
        threads,
    ));
    s2_rows.push(eval_legacy_suite(shared_slice, threads));
    for (name, cat, cfg) in &cosmos_arms {
        if matches!(
            name.as_str(),
            "NoAtom_Flat_E8"
                | "Cosmos_OrderA_200"
                | "Cosmos_OrderB_200"
                | "Cosmos_OrderC_200"
                | "Cosmos_OrderA_Compact175"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoRFDispersion"
                | "Ablate_NoPetzHeal"
                | "Ablate_NoImmune"
                | "Arm_HotColdOnly"
                | "Arm_ChaosLow015"
                | "Arm_ChaosEdge070"
        ) {
            let row = eval_cosmos_suite(name, cat, cfg, shared_slice, threads)?;
            eprintln!(
                "  S2 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}",
                row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse
            );
            s2_rows.push(row);
        }
    }
    write_expert_csv(&out_dir.join("suite2_shared_expert.csv"), &s2_rows)?;

    // ======================== SUITE 3: STRUCTURED ATTENTION ========================
    eprintln!("[ATQ-02] Running Suite 3 (Structured Attention self_attn.b_proj + f_a_proj, SVD top10% = 97.6%)...");
    let mut s3_rows: Vec<AttnEvalRow> = Vec::new();
    for &(arm, mode) in &[
        ("Trad_FWHT_Ternary", mode_fwht_t1),
        ("Trad_FWHT_T1R2", mode_fwht_t1r2),
    ] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for (ai, a) in attn_refs.iter().enumerate() {
            let q = quantize_matrix_cpu(
                &a.name,
                &a.w,
                a.rows,
                a.cols,
                64,
                mode,
                0xA330u64 ^ (ai as u64),
                threads,
            )?;
            let wb = q.wire_bytes();
            decs.push((q.decode_dense(), wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(),
            category: "traditional".into(),
            wire_bytes: wire,
            total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64),
            mat_cos: mc,
            mat_nmse: mn,
            out_cos: oc,
            out_nmse: on,
            quant_sec: qsec,
        });
    }

    for &(arm, group, fwht) in &[("Trad_PQ2_S4", 64usize, false), ("Trad_FWHT_PQ2_S4", 128, true)] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for a in &attn_refs {
            decs.push(eval_pq2_lloyd_matrix(&a.w, a.rows, a.cols, group, fwht, threads));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(),
            category: "traditional".into(),
            wire_bytes: wire,
            total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64),
            mat_cos: mc,
            mat_nmse: mn,
            out_cos: oc,
            out_nmse: on,
            quant_sec: qsec,
        });
    }

    for (name, cat, cfg) in &cosmos_arms {
        if matches!(
            name.as_str(),
            "NoAtom_Flat_E8"
                | "Cosmos_OrderA_200"
                | "Cosmos_OrderB_200"
                | "Cosmos_OrderC_200"
                | "Cosmos_OrderA_Compact175"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoRFDispersion"
                | "Ablate_NoPetzHeal"
        ) {
            let t0 = std::time::Instant::now();
            let mut eng = CosmosEngine::new(cfg.engine_cfg);
            let mut decs = Vec::new();
            for a in &attn_refs {
                let m = encode_matrix_cosmos(&a.name, &a.w, a.rows, a.cols, 64, cfg, &mut eng, threads)?;
                let wb = m.wire_bytes();
                decs.push((m.decode_dense()?, wb));
            }
            let qsec = t0.elapsed().as_secs_f64();
            let (wire, params, mc, mn, oc, on) =
                eval_attn_tensors_dense(&attn_refs, &decs, &probes);
            eprintln!(
                "  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}",
                name,
                (wire as f64 * 8.0) / (params as f64),
                mc,
                oc,
                on
            );
            s3_rows.push(AttnEvalRow {
                arm: name.clone(),
                category: cat.clone(),
                wire_bytes: wire,
                total_params: params,
                bpw: (wire as f64 * 8.0) / (params as f64),
                mat_cos: mc,
                mat_nmse: mn,
                out_cos: oc,
                out_nmse: on,
                quant_sec: qsec,
            });
        }
    }
    write_attn_csv(&out_dir.join("suite3_attention.csv"), &s3_rows)?;

    // ======================== SUITE 4: ISOLATED CHILD SHARD STREAM ========================
    let mut suite4_json = serde_json::json!({ "skipped": true });
    if !skip_suite4 {
        eprintln!("[ATQ-02] Running Suite 4 (Fresh child process: stream 5.36 GB shard31 -> .atq2 + blind verify)...");
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let out_atq2 = out_dir.join("shard31_cosmos.atq2");
        let q_out = Command::new(&exe)
            .args([
                "quant-cosmos-shard",
                "--model-dir",
                &model_dir.to_string_lossy(),
                "--shard",
                "model-00031-of-00062.safetensors",
                "--out",
                &out_atq2.to_string_lossy(),
                "--delta",
                &format!("{base_delta}"),
                "--threads",
                &format!("{threads}"),
            ])
            .output()
            .map_err(|e| format!("spawn quant-cosmos-shard: {e}"))?;
        if !q_out.status.success() {
            return Err(format!(
                "quant-cosmos-shard failed: {}",
                String::from_utf8_lossy(&q_out.stderr)
            ));
        }
        let q_val: serde_json::Value = serde_json::from_slice(&q_out.stdout)
            .map_err(|e| format!("parse quant-cosmos-shard json: {e}"))?;

        let v_out = Command::new(&exe)
            .args(["verify-cosmos", &out_atq2.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn verify-cosmos: {e}"))?;
        if !v_out.status.success() {
            return Err(format!(
                "verify-cosmos failed: {}",
                String::from_utf8_lossy(&v_out.stderr)
            ));
        }
        let v_val: serde_json::Value = serde_json::from_slice(&v_out.stdout)
            .map_err(|e| format!("parse verify-cosmos json: {e}"))?;

        // Clean up the 1.3 GB temporary shard archive after verifying so Disk1 stays tidy.
        let _ = fs::remove_file(&out_atq2);

        suite4_json = serde_json::json!({
            "skipped": false,
            "quant": q_val,
            "verify": v_val,
        });
        fs::write(
            out_dir.join("suite4_shard_stream.json"),
            serde_json::to_string_pretty(&suite4_json).unwrap(),
        )
        .map_err(|e| e.to_string())?;
    }

    // ======================== GATE CHECKS (G1–G6) ========================
    let principal = s1_rows
        .iter()
        .find(|r| r.arm == "Cosmos_OrderA_200")
        .ok_or("missing Cosmos_OrderA_200")?;
    let flat_e8 = s1_rows
        .iter()
        .find(|r| r.arm == "NoAtom_Flat_E8")
        .ok_or("missing NoAtom_Flat_E8")?;
    let shared_p = s2_rows
        .iter()
        .find(|r| r.arm == "Cosmos_OrderA_200")
        .ok_or("missing shared Cosmos_OrderA_200")?;
    let attn_p = s3_rows
        .iter()
        .find(|r| r.arm == "Cosmos_OrderA_200")
        .ok_or("missing attn Cosmos_OrderA_200")?;

    let g1_invariants = s1_rows
        .iter()
        .filter(|r| r.category != "traditional" && r.arm != "NoAtom_Flat_E8")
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
    for r in s1_rows.iter().filter(|r| r.category == "ablation") {
        let same_cos = (r.swiglu_cos - principal.swiglu_cos).abs() < 1e-12;
        let same_mat = (r.mat_cos - principal.mat_cos).abs() < 1e-12;
        let same_wire = r.wire_bytes == principal.wire_bytes;
        if same_cos && same_mat && same_wire {
            dead_domains.push(r.arm.clone());
        }
    }
    let g2_zero_dead = dead_domains.is_empty();
    let g3_vs_trad = principal.bpw <= 2.05
        && principal.swiglu_cos >= 0.890
        && shared_p.swiglu_cos >= 0.900
        && attn_p.out_cos >= 0.970;
    let g4_beats_flat =
        principal.swiglu_cos > flat_e8.swiglu_cos && principal.bpw <= flat_e8.bpw + 0.02;

    let summary = serde_json::json!({
        "base_delta": base_delta,
        "num_experts": num_experts,
        "threads": threads,
        "parent_peak_rss_mib": read_vm_hwm_mib(),
        "gates": {
            "G1_INVARIANTS": g1_invariants,
            "G2_ZERO_DEAD_DOMAINS": g2_zero_dead,
            "dead_domains": dead_domains,
            "G3_JAW_DROPPING_VS_TRADITIONAL": g3_vs_trad,
            "G4_BEATS_FLAT_E8_CONTROL": g4_beats_flat,
        },
        "highlights": {
            "S1_Cosmos_OrderA_200": {
                "bpw": principal.bpw,
                "mat_cos": principal.mat_cos,
                "swiglu_cos": principal.swiglu_cos,
                "swiglu_nmse": principal.swiglu_nmse,
            },
            "S1_NoAtom_Flat_E8": {
                "bpw": flat_e8.bpw,
                "mat_cos": flat_e8.mat_cos,
                "swiglu_cos": flat_e8.swiglu_cos,
                "swiglu_nmse": flat_e8.swiglu_nmse,
            },
            "S2_Shared_Cosmos_OrderA_200": {
                "bpw": shared_p.bpw,
                "mat_cos": shared_p.mat_cos,
                "swiglu_cos": shared_p.swiglu_cos,
            },
            "S3_Attn_Cosmos_OrderA_200": {
                "bpw": attn_p.bpw,
                "mat_cos": attn_p.mat_cos,
                "out_cos": attn_p.out_cos,
            },
        },
        "suite4": suite4_json,
    });
    let summary_str = serde_json::to_string_pretty(&summary).unwrap();
    fs::write(out_dir.join("summary.json"), &summary_str).map_err(|e| e.to_string())?;
    Ok(summary_str)
}


// ─────────────────────── ATQ-03 BW16 + Helmholtz Free Energy + BEC Runner ───────────────────────

fn eval_atq3_suite(
    arm: &str,
    category: &str,
    cfg: &Atq3CodecConfig,
    refs: &[ExpertReference],
    threads: usize,
) -> Result<ExpertEvalRow, String> {
    let mut engine = CosmosEngine::new(cfg.engine_cfg);
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;
    let mut agg_diag = CosmosDiagnostics::default();

    for rf in refs {
        let t0 = std::time::Instant::now();
        let gm = encode_matrix_atq3("gate", &rf.gate, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let um = encode_matrix_atq3("up", &rf.up, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let dm = encode_matrix_atq3("down", &rf.down, 4096, 2048, 256, cfg, &mut engine, threads)?;
        q_sec += t0.elapsed().as_secs_f64();

        for d in [&gm.diagnostics, &um.diagnostics, &dm.diagnostics] {
            agg_diag.chunks_evolved += d.chunks_evolved;
            agg_diag.max_trace_err = agg_diag.max_trace_err.max(d.max_trace_err);
            agg_diag.max_herm_err = agg_diag.max_herm_err.max(d.max_herm_err);
            agg_diag.min_eig_seen = agg_diag.min_eig_seen.min(d.min_eig_seen);
            agg_diag.max_kraus_err = agg_diag.max_kraus_err.max(d.max_kraus_err);
            agg_diag.max_unitary_err = agg_diag.max_unitary_err.max(d.max_unitary_err);
            agg_diag.max_chem_err = agg_diag.max_chem_err.max(d.max_chem_err);
            agg_diag.max_metab_err = agg_diag.max_metab_err.max(d.max_metab_err);
            agg_diag.max_simplex_err = agg_diag.max_simplex_err.max(d.max_simplex_err);
            agg_diag.escape_count += d.escape_count;
            agg_diag.mean_immune_alarm += d.mean_immune_alarm;
            agg_diag.mean_fidelity += d.mean_fidelity;
            agg_diag.mean_bath_temp += d.mean_bath_temp;
        }

        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;
        let dd = dm.decode_dense()?;
        let (mc, mn, kl, sc, sn) = eval_dense_swiglu(rf, &gd, &ud, &dd, threads);

        wire += gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += mc;
        mat_nmse_s += mn;
        kl_s += kl;
        sw_cos_s += sc;
        sw_nmse_s += sn;
    }
    let m_cnt = (refs.len() * 3).max(1) as f64;
    agg_diag.mean_immune_alarm /= m_cnt;
    agg_diag.mean_fidelity /= m_cnt;
    agg_diag.mean_bath_temp /= m_cnt;

    let k = refs.len() as f64;
    Ok(ExpertEvalRow {
        arm: arm.to_string(),
        category: category.to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64) / (1048576.0 * q_sec.max(1e-6)),
        diag: agg_diag,
    })
}

fn build_atq3_arms(base_delta: f32, helmholtz_lambda: f64, seed: u64) -> Vec<(String, String, Atq3CodecConfig)> {
    let mut arms = Vec::new();
    let base = Atq3CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, seed);

    arms.push(("Atq3_OrderA_200".into(), "principal".into(), base));
    arms.push((
        "Atq3_OrderB_200".into(),
        "order".into(),
        Atq3CodecConfig::principal(CompositionOrder::OrderB, base_delta, helmholtz_lambda, seed),
    ));
    arms.push((
        "Atq3_OrderC_200".into(),
        "order".into(),
        Atq3CodecConfig::principal(CompositionOrder::OrderC, base_delta, helmholtz_lambda, seed),
    ));
    arms.push((
        "Atq3_OrderA_Compact175".into(),
        "compact".into(),
        Atq3CodecConfig::principal(CompositionOrder::OrderA, base_delta * 1.18, helmholtz_lambda * 1.25, seed),
    ));

    // Bare flat BW16 control (matched ~2.03 bpw, no Helmholtz / no BEC / no living organism)
    arms.push((
        "NoAtom_Flat_BW16".into(),
        "control".into(),
        Atq3CodecConfig::flat_bw16_control(0.625),
    ));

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

    // All 12 core domain ablations + Helmholtz ablation + BEC ablation
    let make_ab = |name: &str, f: fn(&mut DomainMask)| -> (String, String, Atq3CodecConfig) {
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
        c.base_delta = 0.625;
        arms.push(("Ablate_NoHelmholtz".into(), "ablation".into(), c));
    }
    {
        let mut c = base;
        c.enable_bec = false;
        arms.push(("Ablate_NoBEC".into(), "ablation".into(), c));
    }

    // Mandatory 4-Arm Hot & Cold vs Rule 5 Dual Chaos Matrix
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
        arms.push(("Arm_SingleLogistic015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::ChirikovOnly;
        arms.push(("Arm_SingleChirikov015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::DualLow015;
        arms.push(("Arm_ChaosLow015".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::Nominal;
        c.engine_cfg.chaos = ChaosMode::DualEdge070;
        arms.push(("Arm_ChaosEdge070".into(), "thermo_chaos".into(), c));
    }
    {
        let mut c = base;
        c.engine_cfg.thermal = ThermalRegime::HotColdCycle;
        c.engine_cfg.chaos = ChaosMode::DualLow015;
        arms.push(("Arm_CombinedHotColdChaos".into(), "thermo_chaos".into(), c));
    }

    arms
}

pub fn run_quant_atq3_shard(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut shard = "model-00031-of-00062.safetensors".to_string();
    let mut out_path = PathBuf::from("/tmp/shard31.atq3");
    let mut base_delta = 0.55f32;
    let mut helmholtz_lambda = 0.125f64;
    let mut chunk_rows = 256usize;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--shard" => {
                i += 1;
                shard = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--delta" => {
                i += 1;
                base_delta = args[i].parse().map_err(|_| "bad --delta")?;
            }
            "--lambda" => {
                i += 1;
                helmholtz_lambda = args[i].parse().map_err(|_| "bad --lambda")?;
            }
            "--chunk-rows" => {
                i += 1;
                chunk_rows = args[i].parse().map_err(|_| "bad --chunk-rows")?;
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().map_err(|_| "bad --threads")?;
            }
            other => return Err(format!("unknown arg {other}")),
        }
        i += 1;
    }

    let cfg = Atq3CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, 42);
    let rep = stream_shard_to_atq3(&model_dir, &shard, &out_path, chunk_rows, &cfg, threads)?;
    let j = serde_json::json!({
        "shard_name": rep.shard_name,
        "source_bytes": rep.source_bytes,
        "out_bytes": rep.out_bytes,
        "compression_vs_fp8": (rep.source_bytes as f64) / (rep.out_bytes.max(1) as f64),
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_written": rep.chunks_written,
        "total_params": rep.total_params,
        "effective_bpw": rep.effective_bpw,
        "elapsed_sec": rep.elapsed_sec,
        "mib_per_sec": (rep.source_bytes as f64) / (1048576.0 * rep.elapsed_sec.max(1e-6)),
        "peak_rss_mib": rep.peak_rss_mib,
        "escapes": rep.diagnostics.escape_count,
        "max_trace_err": rep.diagnostics.max_trace_err,
        "max_herm_err": rep.diagnostics.max_herm_err,
        "min_eig_seen": rep.diagnostics.min_eig_seen,
        "max_kraus_err": rep.diagnostics.max_kraus_err,
        "max_unitary_err": rep.diagnostics.max_unitary_err,
        "max_chem_err": rep.diagnostics.max_chem_err,
        "max_metab_err": rep.diagnostics.max_metab_err,
        "max_simplex_err": rep.diagnostics.max_simplex_err,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_verify_atq3(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("usage: verify-atq3 <file.atq3>".into());
    }
    let rep = verify_atq3_stream(Path::new(&args[0]))?;
    let j = serde_json::json!({
        "format": "ATQ3",
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_verified": rep.chunks_verified,
        "total_params": rep.total_params,
        "file_bytes": rep.file_bytes,
        "peak_rss_mib": rep.peak_rss_mib,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_bench_atq3(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut out_dir = PathBuf::from("research/atq03-bw16-helmholtz-bec-2026-12-11");
    let mut base_delta = 0.55f32;
    let mut helmholtz_lambda = 0.125f64;
    let mut num_experts = 4usize;
    let mut skip_suite4 = false;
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
            "--experts" => {
                i += 1;
                num_experts = args[i].parse().map_err(|_| "bad --experts")?;
            }
            "--skip-suite4" => {
                skip_suite4 = true;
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
        "[ATQ-03] Loading {num_experts} real GLM-5.3-Flash routed experts + shared expert + self_attn off Disk3 ({threads} CPU threads, 0 GPU)..."
    );
    let mut routed_refs = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let w = idx.load_glm_expert(10, e)?;
        routed_refs.push(build_expert_reference(
            w.layer, w.expert, w.gate, w.up, w.down, threads,
        ));
    }
    let shared_ref = build_shared_expert_ref(&mut idx, 10, threads)?;

    let attn_names = [
        "model.language_model.layers.10.self_attn.b_proj.weight",
        "model.language_model.layers.10.self_attn.f_a_proj.weight",
    ];
    let probes = glm_activation_probes();
    let mut attn_refs = Vec::new();
    for aname in attn_names {
        let (w, rows, cols) = idx.read_2d_full(aname)?;
        let ref_outs: Vec<Vec<f32>> = probes
            .iter()
            .map(|x| dense_matvec(&w, rows, cols, x))
            .collect();
        attn_refs.push(AttnTensorRef {
            name: aname.to_string(),
            w,
            rows,
            cols,
            ref_outs,
        });
    }

    let mode_rtn = AtqMode::T1 { rot_dim: 0, thermo_lift: false, group_size: 128 };
    let mode_fwht_t1 = AtqMode::T1 { rot_dim: 128, thermo_lift: false, group_size: 128 };
    let mode_fwht_t1r2 = AtqMode::T1Refract { rot_dim: 128, thermo_lift: false, group_size: 128, top_k: 2 };
    let mode_fwht_t2 = AtqMode::T2Dual { rot_dim: 128, thermo_lift: false, group_size: 128 };

    // ======================== SUITE 1: ROUTED EXPERTS ========================
    eprintln!("[ATQ-03] Running Suite 1 (7 Traditional + NoAtom_Flat_E8 + NoAtom_Flat_BW16 + ATQ3 Orders + Rule 4 + 14 Ablations + 4-Arm Thermo/Chaos)...");
    let mut s1_rows: Vec<ExpertEvalRow> = Vec::new();
    s1_rows.push(eval_atq1_traditional_suite("Trad_RTN_Ternary", mode_rtn, &routed_refs, threads)?);
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_Ternary", mode_fwht_t1, &routed_refs, threads)?);
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T1R2", mode_fwht_t1r2, &routed_refs, threads)?);
    s1_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, &routed_refs, threads));
    s1_rows.push(eval_pq2_suite("Trad_FWHT_PQ2_S4", 128, true, &routed_refs, threads));
    s1_rows.push(eval_legacy_suite(&routed_refs, threads));
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T2", mode_fwht_t2, &routed_refs, threads)?);

    // Matched NoAtom_Flat_E8 control (`delta=1.04`, exact ATQ-02 baseline)
    let flat_e8_cfg = CosmosCodecConfig::flat_e8_control(1.04);
    let flat_e8_s1 = eval_cosmos_suite("NoAtom_Flat_E8", "control", &flat_e8_cfg, &routed_refs, threads)?;
    eprintln!(
        "  S1 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  ({:.1} MiB/s)",
        flat_e8_s1.arm, flat_e8_s1.bpw, flat_e8_s1.mat_cos, flat_e8_s1.swiglu_cos, flat_e8_s1.swiglu_nmse, flat_e8_s1.mib_per_sec
    );
    s1_rows.push(flat_e8_s1);

    let atq3_arms = build_atq3_arms(base_delta, helmholtz_lambda, 42);
    for (name, cat, cfg) in &atq3_arms {
        let row = eval_atq3_suite(name, cat, cfg, &routed_refs, threads)?;
        eprintln!(
            "  S1 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  ({:.1} MiB/s)",
            row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse, row.mib_per_sec
        );
        s1_rows.push(row);
    }
    write_expert_csv(&out_dir.join("suite1_routed_experts.csv"), &s1_rows)?;

    // ======================== SUITE 2: HEAVY-TAILED SHARED EXPERT ========================
    eprintln!("[ATQ-03] Running Suite 2 (Heavy-Tailed Shared Expert, max/std = 25.05x)...");
    let shared_slice = std::slice::from_ref(&shared_ref);
    let mut s2_rows: Vec<ExpertEvalRow> = Vec::new();
    s2_rows.push(eval_atq1_traditional_suite("Trad_FWHT_Ternary", mode_fwht_t1, shared_slice, threads)?);
    s2_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T1R2", mode_fwht_t1r2, shared_slice, threads)?);
    s2_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, shared_slice, threads));
    s2_rows.push(eval_pq2_suite("Trad_FWHT_PQ2_S4", 128, true, shared_slice, threads));
    s2_rows.push(eval_legacy_suite(shared_slice, threads));
    let flat_e8_s2 = eval_cosmos_suite("NoAtom_Flat_E8", "control", &flat_e8_cfg, shared_slice, threads)?;
    eprintln!(
        "  S2 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}",
        flat_e8_s2.arm, flat_e8_s2.bpw, flat_e8_s2.mat_cos, flat_e8_s2.swiglu_cos, flat_e8_s2.swiglu_nmse
    );
    s2_rows.push(flat_e8_s2);

    for (name, cat, cfg) in &atq3_arms {
        if matches!(
            name.as_str(),
            "Atq3_OrderA_200"
                | "Atq3_OrderB_200"
                | "Atq3_OrderC_200"
                | "Atq3_OrderA_Compact175"
                | "NoAtom_Flat_BW16"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoHelmholtz"
                | "Ablate_NoBEC"
                | "Ablate_NoPetzHeal"
                | "Ablate_NoImmune"
                | "Arm_Plain"
                | "Arm_HotColdOnly"
                | "Arm_ChaosLow015"
                | "Arm_ChaosEdge070"
        ) {
            let row = eval_atq3_suite(name, cat, cfg, shared_slice, threads)?;
            eprintln!(
                "  S2 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}",
                row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse
            );
            s2_rows.push(row);
        }
    }
    write_expert_csv(&out_dir.join("suite2_shared_expert.csv"), &s2_rows)?;

    // ======================== SUITE 3: STRUCTURED ATTENTION ========================
    eprintln!("[ATQ-03] Running Suite 3 (Structured Attention self_attn.b_proj + f_a_proj, SVD top10% = 97.6%)...");
    let mut s3_rows: Vec<AttnEvalRow> = Vec::new();
    for &(arm, mode) in &[("Trad_FWHT_Ternary", mode_fwht_t1), ("Trad_FWHT_T1R2", mode_fwht_t1r2)] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for (ai, a) in attn_refs.iter().enumerate() {
            let q = quantize_matrix_cpu(&a.name, &a.w, a.rows, a.cols, 64, mode, 0xA330u64 ^ (ai as u64), threads)?;
            let wb = q.wire_bytes();
            decs.push((q.decode_dense(), wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(), category: "traditional".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    for &(arm, group, fwht) in &[("Trad_PQ2_S4", 64usize, false), ("Trad_FWHT_PQ2_S4", 128, true)] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for a in &attn_refs {
            decs.push(eval_pq2_lloyd_matrix(&a.w, a.rows, a.cols, group, fwht, threads));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(), category: "traditional".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    // Flat E8 control on Suite 3
    {
        let t0 = std::time::Instant::now();
        let mut eng = CosmosEngine::new(flat_e8_cfg.engine_cfg);
        let mut decs = Vec::new();
        for a in &attn_refs {
            let m = encode_matrix_cosmos(&a.name, &a.w, a.rows, a.cols, 64, &flat_e8_cfg, &mut eng, threads)?;
            let wb = m.wire_bytes();
            decs.push((m.decode_dense()?, wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        eprintln!("  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}", "NoAtom_Flat_E8", (wire as f64 * 8.0)/(params as f64), mc, oc, on);
        s3_rows.push(AttnEvalRow {
            arm: "NoAtom_Flat_E8".into(), category: "control".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    for (name, cat, cfg) in &atq3_arms {
        if matches!(
            name.as_str(),
            "Atq3_OrderA_200"
                | "Atq3_OrderB_200"
                | "Atq3_OrderC_200"
                | "Atq3_OrderA_Compact175"
                | "NoAtom_Flat_BW16"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoHelmholtz"
                | "Ablate_NoBEC"
                | "Ablate_NoPetzHeal"
        ) {
            let t0 = std::time::Instant::now();
            let mut eng = CosmosEngine::new(cfg.engine_cfg);
            let mut decs = Vec::new();
            for a in &attn_refs {
                // Note: pass chunk_rows = a.rows (64 or 128) so BEC sees the full attention matrix!
                let m = encode_matrix_atq3(&a.name, &a.w, a.rows, a.cols, a.rows, cfg, &mut eng, threads)?;
                let wb = m.wire_bytes();
                decs.push((m.decode_dense()?, wb));
            }
            let qsec = t0.elapsed().as_secs_f64();
            let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
            eprintln!(
                "  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}",
                name,
                (wire as f64 * 8.0) / (params as f64),
                mc,
                oc,
                on
            );
            s3_rows.push(AttnEvalRow {
                arm: name.clone(), category: cat.clone(), wire_bytes: wire, total_params: params,
                bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
            });
        }
    }
    write_attn_csv(&out_dir.join("suite3_attention.csv"), &s3_rows)?;

    // ======================== SUITE 4: ISOLATED CHILD SHARD STREAM ========================
    let mut suite4_json = serde_json::json!({ "skipped": true });
    if !skip_suite4 {
        eprintln!("[ATQ-03] Running Suite 4 (Fresh child process: stream 5.36 GB shard31 -> .atq3 + blind verify)...");
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let out_atq3 = out_dir.join("shard31_atq3.atq3");
        let q_out = Command::new(&exe)
            .args([
                "quant-atq3-shard",
                "--model-dir", &model_dir.to_string_lossy(),
                "--shard", "model-00031-of-00062.safetensors",
                "--out", &out_atq3.to_string_lossy(),
                "--delta", &format!("{base_delta}"),
                "--lambda", &format!("{helmholtz_lambda}"),
                "--threads", &format!("{threads}"),
            ])
            .output()
            .map_err(|e| format!("spawn quant-atq3-shard: {e}"))?;
        if !q_out.status.success() {
            return Err(format!("quant-atq3-shard failed: {}", String::from_utf8_lossy(&q_out.stderr)));
        }
        let q_val: serde_json::Value = serde_json::from_slice(&q_out.stdout)
            .map_err(|e| format!("parse quant-atq3-shard json: {e}"))?;

        let v_out = Command::new(&exe)
            .args(["verify-atq3", &out_atq3.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn verify-atq3: {e}"))?;
        if !v_out.status.success() {
            return Err(format!("verify-atq3 failed: {}", String::from_utf8_lossy(&v_out.stderr)));
        }
        let v_val: serde_json::Value = serde_json::from_slice(&v_out.stdout)
            .map_err(|e| format!("parse verify-atq3 json: {e}"))?;
        let _ = fs::remove_file(&out_atq3);

        suite4_json = serde_json::json!({ "skipped": false, "quant": q_val, "verify": v_val });
        fs::write(out_dir.join("suite4_shard_stream.json"), serde_json::to_string_pretty(&suite4_json).unwrap())
            .map_err(|e| e.to_string())?;
    }

    // ======================== GATE CHECKS (G1–G6) ========================
    let p_s1 = s1_rows.iter().find(|r| r.arm == "Atq3_OrderA_200").ok_or("missing Atq3_OrderA_200")?;
    let f_s1 = s1_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing NoAtom_Flat_E8")?;
    let p_s2 = s2_rows.iter().find(|r| r.arm == "Atq3_OrderA_200").ok_or("missing S2 Atq3_OrderA_200")?;
    let f_s2 = s2_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing S2 NoAtom_Flat_E8")?;
    let p_s3 = s3_rows.iter().find(|r| r.arm == "Atq3_OrderA_200").ok_or("missing S3 Atq3_OrderA_200")?;
    let f_s3 = s3_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing S3 NoAtom_Flat_E8")?;

    let g1_invariants = s1_rows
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
    for r in s1_rows.iter().filter(|r| r.category == "ablation" && r.arm != "Ablate_NoBEC") {
        let same_cos = (r.swiglu_cos - p_s1.swiglu_cos).abs() < 1e-12;
        let same_mat = (r.mat_cos - p_s1.mat_cos).abs() < 1e-12;
        let same_wire = r.wire_bytes == p_s1.wire_bytes;
        if same_cos && same_mat && same_wire {
            dead_domains.push(r.arm.clone());
        }
    }
    let g2_zero_dead = dead_domains.is_empty();
    let g3_vs_trad = p_s1.bpw <= 2.05
        && p_s1.swiglu_cos >= 0.890
        && p_s2.swiglu_cos >= 0.900
        && p_s3.out_cos >= 0.970;
    let g4_beats_flat = p_s1.swiglu_cos > f_s1.swiglu_cos
        && p_s1.bpw <= f_s1.bpw
        && p_s2.swiglu_cos > f_s2.swiglu_cos
        && p_s3.out_cos > f_s3.out_cos;

    let summary = serde_json::json!({
        "base_delta": base_delta,
        "helmholtz_lambda": helmholtz_lambda,
        "num_experts": num_experts,
        "threads": threads,
        "gates": {
            "G1_INVARIANTS": g1_invariants,
            "G2_ZERO_DEAD_DOMAINS": g2_zero_dead,
            "dead_domains": dead_domains,
            "G3_JAW_DROPPING_VS_TRADITIONAL": g3_vs_trad,
            "G4_BEATS_FLAT_E8_CONTROL": g4_beats_flat,
        },
        "highlights": {
            "S1_Atq3_OrderA_200": { "bpw": p_s1.bpw, "mat_cos": p_s1.mat_cos, "swiglu_cos": p_s1.swiglu_cos, "swiglu_nmse": p_s1.swiglu_nmse },
            "S1_NoAtom_Flat_E8": { "bpw": f_s1.bpw, "mat_cos": f_s1.mat_cos, "swiglu_cos": f_s1.swiglu_cos, "swiglu_nmse": f_s1.swiglu_nmse },
            "S2_Atq3_OrderA_200": { "bpw": p_s2.bpw, "mat_cos": p_s2.mat_cos, "swiglu_cos": p_s2.swiglu_cos, "swiglu_nmse": p_s2.swiglu_nmse },
            "S2_NoAtom_Flat_E8": { "bpw": f_s2.bpw, "mat_cos": f_s2.mat_cos, "swiglu_cos": f_s2.swiglu_cos, "swiglu_nmse": f_s2.swiglu_nmse },
            "S3_Atq3_OrderA_200": { "bpw": p_s3.bpw, "mat_cos": p_s3.mat_cos, "out_cos": p_s3.out_cos, "out_nmse": p_s3.out_nmse },
            "S3_NoAtom_Flat_E8": { "bpw": f_s3.bpw, "mat_cos": f_s3.mat_cos, "out_cos": f_s3.out_cos, "out_nmse": f_s3.out_nmse },
        },
        "suite4": suite4_json,
    });
    let summary_str = serde_json::to_string_pretty(&summary).unwrap();
    fs::write(out_dir.join("summary.json"), &summary_str).map_err(|e| e.to_string())?;
    Ok(summary_str)
}

// ─────────────────────── ATQ-04 24D Leech Lattice (Lambda_24) + Streaming GEMV Runner ───────────────────────

fn eval_atq4_suite(
    arm: &str,
    category: &str,
    cfg: &Atq4CodecConfig,
    refs: &[ExpertReference],
    threads: usize,
) -> Result<ExpertEvalRow, String> {
    let mut engine = CosmosEngine::new(cfg.engine_cfg);
    let mut wire = 0usize;
    let mut params = 0usize;
    let mut mat_cos_s = 0.0;
    let mut mat_nmse_s = 0.0;
    let mut kl_s = 0.0;
    let mut sw_cos_s = 0.0;
    let mut sw_nmse_s = 0.0;
    let mut q_sec = 0.0;
    let mut agg_diag = CosmosDiagnostics::default();

    for rf in refs {
        let t0 = std::time::Instant::now();
        let gm = encode_matrix_atq4("gate", &rf.gate, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let um = encode_matrix_atq4("up", &rf.up, 2048, 4096, 256, cfg, &mut engine, threads)?;
        let dm = encode_matrix_atq4("down", &rf.down, 4096, 2048, 256, cfg, &mut engine, threads)?;
        q_sec += t0.elapsed().as_secs_f64();

        for d in [&gm.diagnostics, &um.diagnostics, &dm.diagnostics] {
            agg_diag.chunks_evolved += d.chunks_evolved;
            agg_diag.max_trace_err = agg_diag.max_trace_err.max(d.max_trace_err);
            agg_diag.max_herm_err = agg_diag.max_herm_err.max(d.max_herm_err);
            agg_diag.min_eig_seen = agg_diag.min_eig_seen.min(d.min_eig_seen);
            agg_diag.max_kraus_err = agg_diag.max_kraus_err.max(d.max_kraus_err);
            agg_diag.max_unitary_err = agg_diag.max_unitary_err.max(d.max_unitary_err);
            agg_diag.max_chem_err = agg_diag.max_chem_err.max(d.max_chem_err);
            agg_diag.max_metab_err = agg_diag.max_metab_err.max(d.max_metab_err);
            agg_diag.max_simplex_err = agg_diag.max_simplex_err.max(d.max_simplex_err);
            agg_diag.escape_count += d.escape_count;
            agg_diag.mean_immune_alarm += d.mean_immune_alarm;
            agg_diag.mean_fidelity += d.mean_fidelity;
            agg_diag.mean_bath_temp += d.mean_bath_temp;
        }

        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;
        let dd = dm.decode_dense()?;
        let (mc, mn, kl, sc, sn) = eval_dense_swiglu(rf, &gd, &ud, &dd, threads);

        wire += gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        params += rf.gate.len() + rf.up.len() + rf.down.len();
        mat_cos_s += mc;
        mat_nmse_s += mn;
        kl_s += kl;
        sw_cos_s += sc;
        sw_nmse_s += sn;
    }
    let m_cnt = (refs.len() * 3).max(1) as f64;
    agg_diag.mean_immune_alarm /= m_cnt;
    agg_diag.mean_fidelity /= m_cnt;
    agg_diag.mean_bath_temp /= m_cnt;

    let k = refs.len() as f64;
    Ok(ExpertEvalRow {
        arm: arm.to_string(),
        category: category.to_string(),
        wire_bytes: wire,
        total_params: params,
        bpw: (wire as f64 * 8.0) / (params as f64),
        mat_cos: mat_cos_s / k,
        mat_nmse: mat_nmse_s / k,
        bidir_kl: kl_s / k,
        swiglu_cos: sw_cos_s / k,
        swiglu_nmse: sw_nmse_s / k,
        quant_sec: q_sec,
        mib_per_sec: (params as f64) / (1048576.0 * q_sec.max(1e-6)),
        diag: agg_diag,
    })
}

fn build_atq4_arms(
    base_delta: f32,
    helmholtz_lambda: f64,
    flat_leech_delta: f32,
    seed: u64,
) -> Vec<(String, String, Atq4CodecConfig)> {
    let mut arms = Vec::new();
    let base = Atq4CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, seed);

    arms.push(("Atq4_OrderA_200".into(), "principal".into(), base));
    arms.push((
        "Atq4_OrderB_200".into(),
        "order".into(),
        Atq4CodecConfig::principal(CompositionOrder::OrderB, base_delta, helmholtz_lambda, seed),
    ));
    arms.push((
        "Atq4_OrderC_200".into(),
        "order".into(),
        Atq4CodecConfig::principal(CompositionOrder::OrderC, base_delta, helmholtz_lambda, seed),
    ));
    arms.push((
        "Atq4_OrderA_Compact175".into(),
        "compact".into(),
        Atq4CodecConfig::principal(
            CompositionOrder::OrderA,
            base_delta * 1.18,
            helmholtz_lambda * 1.25,
            seed,
        ),
    ));

    // Bare flat Leech24 control (matched ~2.03 bpw, zero Helmholtz / zero BEC / zero living engine)
    arms.push((
        "NoAtom_Flat_Leech24".into(),
        "control".into(),
        Atq4CodecConfig::flat_leech24_control(flat_leech_delta),
    ));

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

    // All 12 core domain ablations + Helmholtz ablation + BEC ablation
    let make_ab = |name: &str, f: fn(&mut DomainMask)| -> (String, String, Atq4CodecConfig) {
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
        c.base_delta = flat_leech_delta;
        arms.push(("Ablate_NoHelmholtz".into(), "ablation".into(), c));
    }
    {
        let mut c = base;
        c.enable_bec = false;
        arms.push(("Ablate_NoBEC".into(), "ablation".into(), c));
    }

    // Mandatory 4-Arm Hot & Cold vs Rule 5 Multi-Position Dual Chaos Matrix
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
    for (pos_lbl, pos) in [
        ("Early", ChaosPosition::Early),
        ("Mid", ChaosPosition::Mid),
        ("Late", ChaosPosition::Late),
    ] {
        let mut c_low = base;
        c_low.engine_cfg.thermal = ThermalRegime::Nominal;
        c_low.engine_cfg.chaos = ChaosMode::DualLow015;
        c_low.engine_cfg.chaos_pos = pos;
        arms.push((format!("Arm_ChaosLow015_{pos_lbl}"), "thermo_chaos".into(), c_low));

        let mut c_edge = base;
        c_edge.engine_cfg.thermal = ThermalRegime::Nominal;
        c_edge.engine_cfg.chaos = ChaosMode::DualEdge070;
        c_edge.engine_cfg.chaos_pos = pos;
        arms.push((format!("Arm_ChaosEdge070_{pos_lbl}"), "thermo_chaos".into(), c_edge));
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

pub fn run_quant_atq4_shard(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut shard = "model-00031-of-00062.safetensors".to_string();
    let mut out_path = PathBuf::from("/tmp/shard31.atq4");
    let mut base_delta = 0.375f32;
    let mut helmholtz_lambda = 0.110f64;
    let mut chunk_rows = 256usize;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--shard" => {
                i += 1;
                shard = args[i].clone();
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--delta" => {
                i += 1;
                base_delta = args[i].parse().map_err(|_| "bad --delta")?;
            }
            "--lambda" => {
                i += 1;
                helmholtz_lambda = args[i].parse().map_err(|_| "bad --lambda")?;
            }
            "--chunk-rows" => {
                i += 1;
                chunk_rows = args[i].parse().map_err(|_| "bad --chunk-rows")?;
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().map_err(|_| "bad --threads")?;
            }
            other => return Err(format!("unknown arg {other}")),
        }
        i += 1;
    }

    let cfg = Atq4CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, 42);
    let rep = stream_shard_to_atq4(&model_dir, &shard, &out_path, chunk_rows, &cfg, threads)?;
    let j = serde_json::json!({
        "shard_name": rep.shard_name,
        "source_bytes": rep.source_bytes,
        "out_bytes": rep.out_bytes,
        "compression_vs_fp8": (rep.source_bytes as f64) / (rep.out_bytes.max(1) as f64),
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_written": rep.chunks_written,
        "total_params": rep.total_params,
        "effective_bpw": rep.effective_bpw,
        "elapsed_sec": rep.elapsed_sec,
        "mib_per_sec": (rep.source_bytes as f64) / (1048576.0 * rep.elapsed_sec.max(1e-6)),
        "peak_rss_mib": rep.peak_rss_mib,
        "escapes": rep.diagnostics.escape_count,
        "max_trace_err": rep.diagnostics.max_trace_err,
        "max_herm_err": rep.diagnostics.max_herm_err,
        "min_eig_seen": rep.diagnostics.min_eig_seen,
        "max_kraus_err": rep.diagnostics.max_kraus_err,
        "max_unitary_err": rep.diagnostics.max_unitary_err,
        "max_chem_err": rep.diagnostics.max_chem_err,
        "max_metab_err": rep.diagnostics.max_metab_err,
        "max_simplex_err": rep.diagnostics.max_simplex_err,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

pub fn run_verify_atq4(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("usage: verify-atq4 <file.atq4>".into());
    }
    let rep = verify_atq4_stream(Path::new(&args[0]))?;
    let j = serde_json::json!({
        "format": "ATQ4",
        "tensors_2d": rep.tensors_2d,
        "tensors_raw": rep.tensors_raw,
        "chunks_verified": rep.chunks_verified,
        "total_params": rep.total_params,
        "file_bytes": rep.file_bytes,
        "peak_rss_mib": rep.peak_rss_mib,
    });
    Ok(serde_json::to_string_pretty(&j).unwrap())
}

/// Isolated out-of-core streaming `.atq4` CPU SwiGLU expert forward pass.
/// Reads `gate`, `up`, `down` chunk-by-chunk straight off disk without ever holding a full matrix in RAM.
pub fn run_infer_atq4_expert(args: &[String]) -> Result<String, String> {
    let mut atq4_path: Option<PathBuf> = None;
    let mut ref_bin: Option<PathBuf> = None;
    let mut threads = default_threads();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--atq4" => {
                i += 1;
                atq4_path = Some(PathBuf::from(&args[i]));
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
    let atq4 = atq4_path.ok_or("missing --atq4 <path>")?;
    let probes = glm_activation_probes();
    let nb = probes.len();

    let t0 = std::time::Instant::now();
    let y_gate = stream_atq4_gemv_batch(&atq4, "gate", &probes, threads)?;
    let y_up = stream_atq4_gemv_batch(&atq4, "up", &probes, threads)?;
    let mut h_batch: Vec<Vec<f32>> = Vec::with_capacity(nb);
    for bi in 0..nb {
        let mut h = vec![0.0f32; y_gate[bi].len()];
        for k in 0..h.len() {
            h[k] = swiglu_elem(y_gate[bi][k], y_up[bi][k]);
        }
        h_batch.push(h);
    }
    let y_out = stream_atq4_gemv_batch(&atq4, "down", &h_batch, threads)?;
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
        "format": "ATQ4_STREAMING_GEMV",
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

pub fn run_bench_atq4(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut out_dir = PathBuf::from("research/atq04-leech24-bosonic-string-2026-12-11");
    let mut base_delta = 0.375f32;
    let mut helmholtz_lambda = 0.110f64;
    let mut flat_leech_delta = 0.398f32;
    let mut num_experts = 4usize;
    let mut skip_suite4 = false;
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
            "--flat-delta" => {
                i += 1;
                flat_leech_delta = args[i].parse().map_err(|_| "bad --flat-delta")?;
            }
            "--experts" => {
                i += 1;
                num_experts = args[i].parse().map_err(|_| "bad --experts")?;
            }
            "--skip-suite4" => {
                skip_suite4 = true;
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
        "[ATQ-04] Loading {num_experts} real GLM-5.3-Flash routed experts + shared expert + self_attn off Disk3 ({threads} CPU threads, 0 GPU)..."
    );
    let mut routed_refs = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let w = idx.load_glm_expert(10, e)?;
        routed_refs.push(build_expert_reference(
            w.layer, w.expert, w.gate, w.up, w.down, threads,
        ));
    }
    let shared_ref = build_shared_expert_ref(&mut idx, 10, threads)?;

    let attn_names = [
        "model.language_model.layers.10.self_attn.b_proj.weight",
        "model.language_model.layers.10.self_attn.f_a_proj.weight",
    ];
    let probes = glm_activation_probes();
    let mut attn_refs = Vec::new();
    for aname in attn_names {
        let (w, rows, cols) = idx.read_2d_full(aname)?;
        let ref_outs: Vec<Vec<f32>> = probes
            .iter()
            .map(|x| dense_matvec(&w, rows, cols, x))
            .collect();
        attn_refs.push(AttnTensorRef {
            name: aname.to_string(),
            w,
            rows,
            cols,
            ref_outs,
        });
    }

    let mode_rtn = AtqMode::T1 { rot_dim: 0, thermo_lift: false, group_size: 128 };
    let mode_fwht_t1 = AtqMode::T1 { rot_dim: 128, thermo_lift: false, group_size: 128 };
    let mode_fwht_t1r2 = AtqMode::T1Refract { rot_dim: 128, thermo_lift: false, group_size: 128, top_k: 2 };
    let mode_fwht_t2 = AtqMode::T2Dual { rot_dim: 128, thermo_lift: false, group_size: 128 };

    // ======================== SUITE 1: ROUTED EXPERTS ========================
    eprintln!("[ATQ-04] Running Suite 1 (7 Traditional + Flat E8/BW16/Leech24 + ATQ3 Ref + ATQ4 Orders + Rule 4 + 14 Ablations + Multi-Position Rule 5 Chaos)...");
    let mut s1_rows: Vec<ExpertEvalRow> = Vec::new();
    s1_rows.push(eval_atq1_traditional_suite("Trad_RTN_Ternary", mode_rtn, &routed_refs, threads)?);
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_Ternary", mode_fwht_t1, &routed_refs, threads)?);
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T1R2", mode_fwht_t1r2, &routed_refs, threads)?);
    s1_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, &routed_refs, threads));
    s1_rows.push(eval_pq2_suite("Trad_FWHT_PQ2_S4", 128, true, &routed_refs, threads));
    s1_rows.push(eval_legacy_suite(&routed_refs, threads));
    s1_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T2", mode_fwht_t2, &routed_refs, threads)?);

    // Matched bare lattice controls: Flat E8 (8D) and Flat BW16 (16D) + ATQ-03 Principal Ref
    let flat_e8_cfg = CosmosCodecConfig::flat_e8_control(1.04);
    let flat_bw16_cfg = Atq3CodecConfig::flat_bw16_control(0.625);
    let atq3_ref_cfg = Atq3CodecConfig::principal(CompositionOrder::OrderA, 0.60, 0.145, 42);

    for row in [
        eval_cosmos_suite("NoAtom_Flat_E8", "control", &flat_e8_cfg, &routed_refs, threads)?,
        eval_atq3_suite("NoAtom_Flat_BW16", "control", &flat_bw16_cfg, &routed_refs, threads)?,
        eval_atq3_suite("Atq3_OrderA_200", "prior_milestone", &atq3_ref_cfg, &routed_refs, threads)?,
    ] {
        eprintln!(
            "  S1 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  ({:.1} MiB/s)",
            row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse, row.mib_per_sec
        );
        s1_rows.push(row);
    }

    let atq4_arms = build_atq4_arms(base_delta, helmholtz_lambda, flat_leech_delta, 42);
    for (name, cat, cfg) in &atq4_arms {
        let row = eval_atq4_suite(name, cat, cfg, &routed_refs, threads)?;
        eprintln!(
            "  S1 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  esc={}  ({:.1} MiB/s)",
            row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse, row.diag.escape_count, row.mib_per_sec
        );
        s1_rows.push(row);
    }
    write_expert_csv(&out_dir.join("suite1_routed_experts.csv"), &s1_rows)?;

    // ======================== SUITE 2: HEAVY-TAILED SHARED EXPERT ========================
    eprintln!("[ATQ-04] Running Suite 2 (Heavy-Tailed Shared Expert, max/std = 25.05x)...");
    let shared_slice = std::slice::from_ref(&shared_ref);
    let mut s2_rows: Vec<ExpertEvalRow> = Vec::new();
    s2_rows.push(eval_atq1_traditional_suite("Trad_FWHT_Ternary", mode_fwht_t1, shared_slice, threads)?);
    s2_rows.push(eval_atq1_traditional_suite("Trad_FWHT_T1R2", mode_fwht_t1r2, shared_slice, threads)?);
    s2_rows.push(eval_pq2_suite("Trad_PQ2_S4", 64, false, shared_slice, threads));
    s2_rows.push(eval_pq2_suite("Trad_FWHT_PQ2_S4", 128, true, shared_slice, threads));
    s2_rows.push(eval_legacy_suite(shared_slice, threads));

    for row in [
        eval_cosmos_suite("NoAtom_Flat_E8", "control", &flat_e8_cfg, shared_slice, threads)?,
        eval_atq3_suite("NoAtom_Flat_BW16", "control", &flat_bw16_cfg, shared_slice, threads)?,
        eval_atq3_suite("Atq3_OrderA_200", "prior_milestone", &atq3_ref_cfg, shared_slice, threads)?,
    ] {
        eprintln!(
            "  S2 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}",
            row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse
        );
        s2_rows.push(row);
    }

    for (name, cat, cfg) in &atq4_arms {
        if matches!(
            name.as_str(),
            "Atq4_OrderA_200"
                | "Atq4_OrderB_200"
                | "Atq4_OrderC_200"
                | "Atq4_OrderA_Compact175"
                | "NoAtom_Flat_Leech24"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoHelmholtz"
                | "Ablate_NoBEC"
                | "Ablate_NoPetzHeal"
                | "Ablate_NoImmune"
                | "Arm_Plain"
                | "Arm_HotColdOnly"
                | "Arm_ChaosLow015_Early"
                | "Arm_ChaosLow015_Mid"
                | "Arm_ChaosLow015_Late"
                | "Arm_ChaosEdge070_Early"
                | "Arm_ChaosEdge070_Mid"
                | "Arm_ChaosEdge070_Late"
        ) {
            let row = eval_atq4_suite(name, cat, cfg, shared_slice, threads)?;
            eprintln!(
                "  S2 {:<26} bpw={:.4}  MatCos={:.5}  SwiGLUCos={:.5}  SwiGLUNMSE={:.5}  esc={}",
                row.arm, row.bpw, row.mat_cos, row.swiglu_cos, row.swiglu_nmse, row.diag.escape_count
            );
            s2_rows.push(row);
        }
    }
    write_expert_csv(&out_dir.join("suite2_shared_expert.csv"), &s2_rows)?;

    // ======================== SUITE 3: STRUCTURED ATTENTION ========================
    eprintln!("[ATQ-04] Running Suite 3 (Structured Attention self_attn.b_proj + f_a_proj, SVD top10% = 97.6%)...");
    let mut s3_rows: Vec<AttnEvalRow> = Vec::new();
    for &(arm, mode) in &[("Trad_FWHT_Ternary", mode_fwht_t1), ("Trad_FWHT_T1R2", mode_fwht_t1r2)] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for (ai, a) in attn_refs.iter().enumerate() {
            let q = quantize_matrix_cpu(&a.name, &a.w, a.rows, a.cols, 64, mode, 0xA440u64 ^ (ai as u64), threads)?;
            let wb = q.wire_bytes();
            decs.push((q.decode_dense(), wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(), category: "traditional".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    for &(arm, group, fwht) in &[("Trad_PQ2_S4", 64usize, false), ("Trad_FWHT_PQ2_S4", 128, true)] {
        let t0 = std::time::Instant::now();
        let mut decs = Vec::new();
        for a in &attn_refs {
            decs.push(eval_pq2_lloyd_matrix(&a.w, a.rows, a.cols, group, fwht, threads));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        s3_rows.push(AttnEvalRow {
            arm: arm.into(), category: "traditional".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    // Flat E8, Flat BW16, and ATQ-03 reference on Suite 3
    {
        let t0 = std::time::Instant::now();
        let mut eng = CosmosEngine::new(flat_e8_cfg.engine_cfg);
        let mut decs = Vec::new();
        for a in &attn_refs {
            let m = encode_matrix_cosmos(&a.name, &a.w, a.rows, a.cols, 64, &flat_e8_cfg, &mut eng, threads)?;
            let wb = m.wire_bytes();
            decs.push((m.decode_dense()?, wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        eprintln!("  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}", "NoAtom_Flat_E8", (wire as f64 * 8.0)/(params as f64), mc, oc, on);
        s3_rows.push(AttnEvalRow {
            arm: "NoAtom_Flat_E8".into(), category: "control".into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    for (aname, acat, acfg) in [
        ("NoAtom_Flat_BW16", "control", &flat_bw16_cfg),
        ("Atq3_OrderA_200", "prior_milestone", &atq3_ref_cfg),
    ] {
        let t0 = std::time::Instant::now();
        let mut eng = CosmosEngine::new(acfg.engine_cfg);
        let mut decs = Vec::new();
        for a in &attn_refs {
            let m = encode_matrix_atq3(&a.name, &a.w, a.rows, a.cols, a.rows, acfg, &mut eng, threads)?;
            let wb = m.wire_bytes();
            decs.push((m.decode_dense()?, wb));
        }
        let qsec = t0.elapsed().as_secs_f64();
        let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
        eprintln!("  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}", aname, (wire as f64 * 8.0)/(params as f64), mc, oc, on);
        s3_rows.push(AttnEvalRow {
            arm: aname.into(), category: acat.into(), wire_bytes: wire, total_params: params,
            bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
        });
    }
    for (name, cat, cfg) in &atq4_arms {
        if matches!(
            name.as_str(),
            "Atq4_OrderA_200"
                | "Atq4_OrderB_200"
                | "Atq4_OrderC_200"
                | "Atq4_OrderA_Compact175"
                | "NoAtom_Flat_Leech24"
                | "Ablate_NoSpaceFold"
                | "Ablate_NoHelmholtz"
                | "Ablate_NoBEC"
                | "Ablate_NoPetzHeal"
        ) {
            let t0 = std::time::Instant::now();
            let mut eng = CosmosEngine::new(cfg.engine_cfg);
            let mut decs = Vec::new();
            let mut esc_tot = 0usize;
            for a in &attn_refs {
                let m = encode_matrix_atq4(&a.name, &a.w, a.rows, a.cols, a.rows, cfg, &mut eng, threads)?;
                let wb = m.wire_bytes();
                esc_tot += m.diagnostics.escape_count;
                for ch in &m.chunks {
                    esc_tot += ch.bec.escapes.len();
                }
                decs.push((m.decode_dense()?, wb));
            }
            let qsec = t0.elapsed().as_secs_f64();
            let (wire, params, mc, mn, oc, on) = eval_attn_tensors_dense(&attn_refs, &decs, &probes);
            eprintln!(
                "  S3 {:<26} bpw={:.4}  MatCos={:.5}  OutCos={:.5}  OutNMSE={:.5}  esc={}",
                name,
                (wire as f64 * 8.0) / (params as f64),
                mc,
                oc,
                on,
                esc_tot
            );
            s3_rows.push(AttnEvalRow {
                arm: name.clone(), category: cat.clone(), wire_bytes: wire, total_params: params,
                bpw: (wire as f64 * 8.0) / (params as f64), mat_cos: mc, mat_nmse: mn, out_cos: oc, out_nmse: on, quant_sec: qsec,
            });
        }
    }
    write_attn_csv(&out_dir.join("suite3_attention.csv"), &s3_rows)?;

    // ======================== SUITE 4: ISOLATED CHILD SHARD STREAM + STREAMING GEMV ========================
    let mut suite4_json = serde_json::json!({ "skipped": true });
    if !skip_suite4 {
        eprintln!("[ATQ-04] Running Suite 4 (Fresh child: stream 5.36 GB shard31 -> .atq4 + blind verify + out-of-core streaming GEMV)...");
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let out_atq4 = out_dir.join("shard31_atq4.atq4");
        let q_out = Command::new(&exe)
            .args([
                "quant-atq4-shard",
                "--model-dir", &model_dir.to_string_lossy(),
                "--shard", "model-00031-of-00062.safetensors",
                "--out", &out_atq4.to_string_lossy(),
                "--delta", &format!("{base_delta}"),
                "--lambda", &format!("{helmholtz_lambda}"),
                "--threads", &format!("{threads}"),
            ])
            .output()
            .map_err(|e| format!("spawn quant-atq4-shard: {e}"))?;
        if !q_out.status.success() {
            return Err(format!("quant-atq4-shard failed: {}", String::from_utf8_lossy(&q_out.stderr)));
        }
        let q_val: serde_json::Value = serde_json::from_slice(&q_out.stdout)
            .map_err(|e| format!("parse quant-atq4-shard json: {e}"))?;

        let v_out = Command::new(&exe)
            .args(["verify-atq4", &out_atq4.to_string_lossy()])
            .output()
            .map_err(|e| format!("spawn verify-atq4: {e}"))?;
        if !v_out.status.success() {
            return Err(format!("verify-atq4 failed: {}", String::from_utf8_lossy(&v_out.stderr)));
        }
        let v_val: serde_json::Value = serde_json::from_slice(&v_out.stdout)
            .map_err(|e| format!("parse verify-atq4 json: {e}"))?;
        let _ = fs::remove_file(&out_atq4);

        // Direct Out-of-Core Streaming .atq4 CPU SwiGLU GEMV Proof on Real GLM-5.3-Flash Expert 0
        let exp0_atq4 = out_dir.join("expert0_stream_gemv.atq4");
        let exp0_ref_bin = out_dir.join("expert0_ref_swiglu.bin");
        {
            let p_cfg = Atq4CodecConfig::principal(CompositionOrder::OrderA, base_delta, helmholtz_lambda, 42);
            let mut eng = CosmosEngine::new(p_cfg.engine_cfg);
            let rf = &routed_refs[0];
            let gm = encode_matrix_atq4("gate", &rf.gate, 2048, 4096, 256, &p_cfg, &mut eng, threads)?;
            let um = encode_matrix_atq4("up", &rf.up, 2048, 4096, 256, &p_cfg, &mut eng, threads)?;
            let dm = encode_matrix_atq4("down", &rf.down, 4096, 2048, 256, &p_cfg, &mut eng, threads)?;

            let mut w = Atq4StreamWriter::create(&exp0_atq4)?;
            for m in [&gm, &um, &dm] {
                w.write_tensor_header(&m.name, m.rows, m.cols)?;
                for ch in &m.chunks {
                    w.write_chunk(ch)?;
                }
            }
            w.finish()?;

            let gd = gm.decode_dense()?;
            let ud = um.decode_dense()?;
            let dd = dm.decode_dense()?;
            let mut ref_bytes = Vec::with_capacity(probes.len() * 4096 * 4);
            for x in probes {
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
            fs::write(&exp0_ref_bin, &ref_bytes).map_err(|e| e.to_string())?;
        }

        let g_out = Command::new(&exe)
            .args([
                "infer-atq4-expert",
                "--atq4", &exp0_atq4.to_string_lossy(),
                "--ref-bin", &exp0_ref_bin.to_string_lossy(),
                "--threads", &format!("{threads}"),
            ])
            .output()
            .map_err(|e| format!("spawn infer-atq4-expert: {e}"))?;
        if !g_out.status.success() {
            return Err(format!("infer-atq4-expert failed: {}", String::from_utf8_lossy(&g_out.stderr)));
        }
        let g_val: serde_json::Value = serde_json::from_slice(&g_out.stdout)
            .map_err(|e| format!("parse infer-atq4-expert json: {e}"))?;
        let _ = fs::remove_file(&exp0_atq4);
        let _ = fs::remove_file(&exp0_ref_bin);

        suite4_json = serde_json::json!({
            "skipped": false,
            "quant": q_val,
            "verify": v_val,
            "streaming_gemv": g_val,
        });
        fs::write(out_dir.join("suite4_shard_stream.json"), serde_json::to_string_pretty(&suite4_json).unwrap())
            .map_err(|e| e.to_string())?;
    }

    // ======================== GATE CHECKS (G1–G6) ========================
    let p_s1 = s1_rows.iter().find(|r| r.arm == "Atq4_OrderA_200").ok_or("missing Atq4_OrderA_200")?;
    let fe8_s1 = s1_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing NoAtom_Flat_E8")?;
    let fbw_s1 = s1_rows.iter().find(|r| r.arm == "NoAtom_Flat_BW16").ok_or("missing NoAtom_Flat_BW16")?;
    let fl24_s1 = s1_rows.iter().find(|r| r.arm == "NoAtom_Flat_Leech24").ok_or("missing NoAtom_Flat_Leech24")?;
    let atq3_s1 = s1_rows.iter().find(|r| r.arm == "Atq3_OrderA_200").ok_or("missing Atq3_OrderA_200")?;

    let p_s2 = s2_rows.iter().find(|r| r.arm == "Atq4_OrderA_200").ok_or("missing S2 Atq4_OrderA_200")?;
    let fe8_s2 = s2_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing S2 NoAtom_Flat_E8")?;
    let fbw_s2 = s2_rows.iter().find(|r| r.arm == "NoAtom_Flat_BW16").ok_or("missing S2 NoAtom_Flat_BW16")?;
    let fl24_s2 = s2_rows.iter().find(|r| r.arm == "NoAtom_Flat_Leech24").ok_or("missing S2 NoAtom_Flat_Leech24")?;

    let p_s3 = s3_rows.iter().find(|r| r.arm == "Atq4_OrderA_200").ok_or("missing S3 Atq4_OrderA_200")?;
    let fe8_s3 = s3_rows.iter().find(|r| r.arm == "NoAtom_Flat_E8").ok_or("missing S3 NoAtom_Flat_E8")?;
    let fbw_s3 = s3_rows.iter().find(|r| r.arm == "NoAtom_Flat_BW16").ok_or("missing S3 NoAtom_Flat_BW16")?;
    let fl24_s3 = s3_rows.iter().find(|r| r.arm == "NoAtom_Flat_Leech24").ok_or("missing S3 NoAtom_Flat_Leech24")?;
    let ab_bec_s3 = s3_rows.iter().find(|r| r.arm == "Ablate_NoBEC").ok_or("missing S3 Ablate_NoBEC")?;

    let g1_invariants = s1_rows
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
    for r in s1_rows.iter().filter(|r| r.category == "ablation" && r.arm != "Ablate_NoBEC") {
        let same_cos = (r.swiglu_cos - p_s1.swiglu_cos).abs() < 1e-12;
        let same_mat = (r.mat_cos - p_s1.mat_cos).abs() < 1e-12;
        let same_wire = r.wire_bytes == p_s1.wire_bytes;
        if same_cos && same_mat && same_wire {
            dead_domains.push(r.arm.clone());
        }
    }
    if (ab_bec_s3.out_cos - p_s3.out_cos).abs() < 1e-12
        && (ab_bec_s3.mat_cos - p_s3.mat_cos).abs() < 1e-12
        && ab_bec_s3.wire_bytes == p_s3.wire_bytes
    {
        dead_domains.push("Ablate_NoBEC".to_string());
    }
    let g2_zero_dead = dead_domains.is_empty();
    let g3_beats_all = p_s1.bpw <= 2.05
        && p_s1.swiglu_cos >= 0.900
        && p_s1.swiglu_cos > atq3_s1.swiglu_cos
        && p_s2.swiglu_cos >= 0.910
        && p_s3.out_cos >= 0.971;
    let g4_beats_flats = p_s1.swiglu_cos > fe8_s1.swiglu_cos
        && p_s1.swiglu_cos > fbw_s1.swiglu_cos
        && p_s1.swiglu_cos > fl24_s1.swiglu_cos
        && p_s2.swiglu_cos > fe8_s2.swiglu_cos
        && p_s2.swiglu_cos > fbw_s2.swiglu_cos
        && p_s2.swiglu_cos > fl24_s2.swiglu_cos
        && p_s3.out_cos > fe8_s3.out_cos
        && p_s3.out_cos > fbw_s3.out_cos
        && p_s3.out_cos > fl24_s3.out_cos;

    let arm_plain = s1_rows.iter().find(|r| r.arm == "Arm_Plain").ok_or("missing Arm_Plain")?;
    let g5_edge_stable = s1_rows
        .iter()
        .filter(|r| r.arm.starts_with("Arm_ChaosEdge070_"))
        .all(|r| (r.swiglu_cos - arm_plain.swiglu_cos) >= -0.001);

    let summary = serde_json::json!({
        "base_delta": base_delta,
        "helmholtz_lambda": helmholtz_lambda,
        "flat_leech_delta": flat_leech_delta,
        "num_experts": num_experts,
        "threads": threads,
        "gates": {
            "G1_INVARIANTS": g1_invariants,
            "G2_ZERO_DEAD_DOMAINS": g2_zero_dead,
            "dead_domains": dead_domains,
            "G3_BEATS_ATQ03_AND_ALL_TRADITIONAL": g3_beats_all,
            "G4_BEATS_FLAT_E8_BW16_LEECH24_CONTROLS": g4_beats_flats,
            "G5_MULTI_POSITION_CHAOS_STABLE": g5_edge_stable,
        },
        "highlights": {
            "S1_Atq4_OrderA_200": { "bpw": p_s1.bpw, "mat_cos": p_s1.mat_cos, "swiglu_cos": p_s1.swiglu_cos, "swiglu_nmse": p_s1.swiglu_nmse },
            "S1_Atq3_OrderA_200": { "bpw": atq3_s1.bpw, "mat_cos": atq3_s1.mat_cos, "swiglu_cos": atq3_s1.swiglu_cos, "swiglu_nmse": atq3_s1.swiglu_nmse },
            "S1_NoAtom_Flat_Leech24": { "bpw": fl24_s1.bpw, "mat_cos": fl24_s1.mat_cos, "swiglu_cos": fl24_s1.swiglu_cos, "swiglu_nmse": fl24_s1.swiglu_nmse },
            "S1_NoAtom_Flat_BW16": { "bpw": fbw_s1.bpw, "mat_cos": fbw_s1.mat_cos, "swiglu_cos": fbw_s1.swiglu_cos, "swiglu_nmse": fbw_s1.swiglu_nmse },
            "S1_NoAtom_Flat_E8": { "bpw": fe8_s1.bpw, "mat_cos": fe8_s1.mat_cos, "swiglu_cos": fe8_s1.swiglu_cos, "swiglu_nmse": fe8_s1.swiglu_nmse },
            "S2_Atq4_OrderA_200": { "bpw": p_s2.bpw, "mat_cos": p_s2.mat_cos, "swiglu_cos": p_s2.swiglu_cos, "swiglu_nmse": p_s2.swiglu_nmse },
            "S2_NoAtom_Flat_Leech24": { "bpw": fl24_s2.bpw, "mat_cos": fl24_s2.mat_cos, "swiglu_cos": fl24_s2.swiglu_cos, "swiglu_nmse": fl24_s2.swiglu_nmse },
            "S3_Atq4_OrderA_200": { "bpw": p_s3.bpw, "mat_cos": p_s3.mat_cos, "out_cos": p_s3.out_cos, "out_nmse": p_s3.out_nmse },
            "S3_NoAtom_Flat_Leech24": { "bpw": fl24_s3.bpw, "mat_cos": fl24_s3.mat_cos, "out_cos": fl24_s3.out_cos, "out_nmse": fl24_s3.out_nmse },
        },
        "suite4": suite4_json,
    });
    let summary_str = serde_json::to_string_pretty(&summary).unwrap();
    fs::write(out_dir.join("summary.json"), &summary_str).map_err(|e| e.to_string())?;
    Ok(summary_str)
}
