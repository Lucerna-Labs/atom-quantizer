//! Streaming Multi-Shard `BF16` / `F32` GGUF -> `ATQ-05` Dual-GPU Quantizer & Weight-Geometry X-Ray.
//!
//! Reads sharded GGUF models (e.g. `Qwen3.8-Flash-Next-BF16-GGUF`, 8 shards, 176.94B params,
//! including 3D stacked expert tensors `(cols, rows, n_exp)` and giant `320M x 160` PLE tables)
//! in constant `< 64 MiB` host RAM, quantizes with exact `ATQ-05` (`RTX 5070 Ti + RTX 4060`,
//! `ZERO_CUDA_LDD = 0`), and emits per-shard `BF16` vs `ATQ-05` weight-geometry X-ray receipts!

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use cosmos_field_engine::{CompositionOrder, CosmosEngine, SLOTS};

use crate::cosmos_atq5_gpu_quant::{query_gpu_temp_c, thermal_guard, Atq5GpuContext};
use crate::cosmos_leech24_codec::extract_dual_views;
use crate::cosmos_proj_leech24_codec::{
    encode_chunk_atq5_with_metric_accel, Atq5CodecConfig, Atq5LatticeAccel, Atq5StreamWriter,
    ProjectiveMetric,
};
use crate::gguf::{self, GGML_BF16, GGML_F16, GGML_F32};

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32_local(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    let mag = if exp == 0 {
        mant * 2f32.powi(-24)
    } else if exp == 0x1f {
        if mant == 0.0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
    };
    if sign == 1 { -mag } else { mag }
}

fn read_gguf_rows_f32(
    file: &mut File,
    data_start: u64,
    tensor_offset: u64,
    ggml_type: u32,
    cols: usize,
    row_start: usize,
    row_count: usize,
) -> Result<Vec<f32>, String> {
    let elem_bytes: u64 = match ggml_type {
        GGML_F32 => 4,
        GGML_BF16 | GGML_F16 => 2,
        other => return Err(format!("unsupported GGUF type {other} for ATQ-05 row streaming")),
    };
    let byte_off = data_start + tensor_offset + (row_start as u64) * (cols as u64) * elem_bytes;
    let n_elems = row_count * cols;
    let mut raw = vec![0u8; n_elems * (elem_bytes as usize)];
    file.seek(SeekFrom::Start(byte_off))
        .map_err(|e| format!("seek {byte_off}: {e}"))?;
    file.read_exact(&mut raw)
        .map_err(|e| format!("read_exact {} bytes at {byte_off}: {e}", raw.len()))?;

    let mut out = Vec::with_capacity(n_elems);
    match ggml_type {
        GGML_F32 => {
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        GGML_BF16 => {
            for ch in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        GGML_F16 => {
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32_local(u16::from_le_bytes([ch[0], ch[1]])));
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

fn read_gguf_raw_tensor(
    file: &mut File,
    data_start: u64,
    t: &gguf::TensorInfo,
) -> Result<(String, Vec<u8>), String> {
    let (dtype, elem_bytes) = match t.ggml_type {
        GGML_F32 => ("F32".to_string(), 4usize),
        GGML_BF16 => ("BF16".to_string(), 2usize),
        GGML_F16 => ("F16".to_string(), 2usize),
        other => return Err(format!("unsupported raw GGUF type {other} on {}", t.name)),
    };
    let n_bytes = t.n_elems * elem_bytes;
    let mut raw = vec![0u8; n_bytes];
    let off = data_start + t.offset;
    file.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek raw {}: {e}", t.name))?;
    file.read_exact(&mut raw)
        .map_err(|e| format!("read raw {}: {e}", t.name))?;
    Ok((dtype, raw))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GgufTensorPolicy {
    RawLossless,
    Atq5Routed,
    Atq5HighFidelity,
}

fn classify_gguf_tensor(t: &gguf::TensorInfo) -> GgufTensorPolicy {
    if t.dims.len() < 2 || t.ggml_type == GGML_F32 {
        return GgufTensorPolicy::RawLossless;
    }
    let cols = t.dims[0];
    if cols < 24 {
        return GgufTensorPolicy::RawLossless;
    }
    let n = t.name.as_str();
    if n.contains("norm")
        || n.contains("bias")
        || n.contains("conv1d")
        || n.contains("gate_inp")
        || n.contains("_inject")
        || n.contains("ssm_a")
        || n.contains("ssm_dt")
    {
        return GgufTensorPolicy::RawLossless;
    }
    if n.contains("_exps.") || n.contains("per_layer_token_embd") {
        return GgufTensorPolicy::Atq5Routed;
    }
    GgufTensorPolicy::Atq5HighFidelity
}

fn list_gguf_shards(gguf_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut shards = Vec::new();
    for entry in fs::read_dir(gguf_dir).map_err(|e| format!("read_dir {}: {e}", gguf_dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !fname.starts_with("mmproj") {
                shards.push(p);
            }
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(format!("no .gguf shards found in {}", gguf_dir.display()));
    }
    Ok(shards)
}

fn load_or_build_gguf_embed_metric(
    shards: &[PathBuf],
    cache_path: &Path,
    threads: usize,
) -> Result<ProjectiveMetric, String> {
    if cache_path.exists() {
        eprintln!("[pm_emb] loading cached metric from {}", cache_path.display());
        return ProjectiveMetric::load_cache(cache_path);
    }
    let mut found: Option<(PathBuf, u64, gguf::TensorInfo)> = None;
    for sp in shards {
        let g = gguf::open(sp.to_str().ok_or("invalid utf8 path")?)?;
        if let Some(t) = g.tensors.iter().find(|t| t.name == "token_embd.weight") {
            found = Some((sp.clone(), g.data_start, t.clone()));
            break;
        }
    }
    let (sp, data_start, t_info) =
        found.ok_or_else(|| "token_embd.weight not found across GGUF shards".to_string())?;
    let cols = t_info.dims[0];
    let total_rows: usize = t_info.dims[1..].iter().product();
    let sample_rows = 15_872usize.min(total_rows);
    let slice_rows = 2048usize;
    let t0 = Instant::now();
    let mut f = File::open(&sp).map_err(|e| e.to_string())?;
    let mut h_gram = vec![0.0f64; cols * cols];
    let mut total_n = 0usize;
    let mut r = 0usize;

    while r < sample_rows {
        let cr = slice_rows.min(sample_rows - r);
        let buf = read_gguf_rows_f32(&mut f, data_start, t_info.offset, t_info.ggml_type, cols, r, cr)?;
        let nw = threads.clamp(1, 24).min(cols);
        let rpw = cols.div_ceil(nw);
        let buf_ref = &buf;
        let mut parts: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let i0 = tid * rpw;
                if i0 >= cols { break; }
                let i1 = (i0 + rpw).min(cols);
                hs.push(s.spawn(move || {
                    let mut loc = vec![0.0f64; (i1 - i0) * cols];
                    for row_idx in 0..cr {
                        let row = &buf_ref[row_idx * cols..(row_idx + 1) * cols];
                        for li in 0..(i1 - i0) {
                            let gi = i0 + li;
                            let vi = row[gi] as f64;
                            let dst = &mut loc[li * cols..(li + 1) * cols];
                            for j in gi..cols {
                                dst[j] += vi * (row[j] as f64);
                            }
                        }
                    }
                    (i0, i1, loc)
                }));
            }
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });
        for (i0, i1, loc) in parts {
            for li in 0..(i1 - i0) {
                let gi = i0 + li;
                for j in gi..cols {
                    h_gram[gi * cols + j] += loc[li * cols + j];
                }
            }
        }
        total_n += cr;
        r += cr;
    }

    let inv_n = 1.0 / (total_n.max(1) as f64);
    for i in 0..cols {
        h_gram[i * cols + i] *= inv_n;
        for j in (i + 1)..cols {
            let v = h_gram[i * cols + j] * inv_n;
            h_gram[i * cols + j] = v;
            h_gram[j * cols + i] = v;
        }
    }
    eprintln!(
        "[pm_emb] built {cols}x{cols} Gram from {total_n} rows of token_embd.weight in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    let pm = ProjectiveMetric::from_empirical_gram(&h_gram, cols, total_n, 0.02, threads)?;
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    pm.save_cache(cache_path)?;
    eprintln!(
        "[pm_emb] factored & cached to {} in {:.2}s (rmt_tau={:.5})",
        cache_path.display(),
        t0.elapsed().as_secs_f64(),
        pm.rmt_tau
    );
    Ok(pm)
}

#[derive(Default)]
struct XrayAccum {
    n_elems: u64,
    sum_b2: f64,
    sum_b4: f64,
    sum_q2: f64,
    sum_q4: f64,
    sum_dot: f64,
    wire_bytes: u64,
    escapes: usize,
}

impl XrayAccum {
    fn add_pair(&mut self, orig: &[f32], dec: &[f32]) {
        let n = orig.len().min(dec.len());
        self.n_elems += n as u64;
        for i in 0..n {
            let b = orig[i] as f64;
            let q = dec[i] as f64;
            let b2 = b * b;
            let q2 = q * q;
            self.sum_b2 += b2;
            self.sum_b4 += b2 * b2;
            self.sum_q2 += q2;
            self.sum_q4 += q2 * q2;
            self.sum_dot += b * q;
        }
    }

    fn to_json(&self, name: &str, dims: &[usize], policy: &str, total_params: u64) -> serde_json::Value {
        let n = self.n_elems.max(1) as f64;
        let m2_b = self.sum_b2 / n;
        let m2_q = self.sum_q2 / n;
        let rms_b = m2_b.sqrt();
        let rms_q = m2_q.sqrt();
        let cos_w = self.sum_dot / (self.sum_b2.sqrt() * self.sum_q2.sqrt()).max(1e-18);
        let kurt_b = (self.sum_b4 / n) / (m2_b * m2_b).max(1e-24) - 3.0;
        let kurt_q = (self.sum_q4 / n) / (m2_q * m2_q).max(1e-24) - 3.0;
        let bpw = (self.wire_bytes as f64 * 8.0) / (total_params.max(1) as f64);
        serde_json::json!({
            "name": name,
            "dims": dims,
            "policy": policy,
            "rms_bf16": rms_b,
            "rms_atq5": rms_q,
            "energy_ratio": rms_q / rms_b.max(1e-12),
            "cos_w": cos_w,
            "kurt_bf16": kurt_b,
            "kurt_atq5": kurt_q,
            "bpw": bpw,
            "escapes": self.escapes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_single_gguf_shard(
    shard_path: &Path,
    out_path: &Path,
    xray_path: &Path,
    pm_emb: &ProjectiveMetric,
    cfg_expert: &Atq5CodecConfig,
    cfg_hi: &Atq5CodecConfig,
    threads: usize,
    mut gpu: Option<&mut Atq5GpuContext>,
) -> Result<(u64, u64, usize, usize, usize), String> {
    let shard_name = shard_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shard.gguf");
    let src_bytes = fs::metadata(shard_path).map(|m| m.len()).unwrap_or(0);
    let g = gguf::open(shard_path.to_str().ok_or("invalid utf8 path")?)?;
    let data_start = g.data_start;
    let tensors = g.tensors;

    // Metadata-only shard (0 tensors, e.g. Shard 1): copy directly so tokenizer/metadata stay intact!
    if tensors.is_empty() {
        fs::copy(shard_path, out_path)
            .map_err(|e| format!("copy metadata shard {}: {e}", shard_path.display()))?;
        let _ = fs::write(xray_path, "[]");
        return Ok((src_bytes, src_bytes, 0, 0, 0));
    }

    let tmp_path = out_path.with_extension("atq5.tmp");
    let mut wr = Atq5StreamWriter::create(&tmp_path)?;
    let mut f = File::open(shard_path).map_err(|e| e.to_string())?;
    let mut eng_expert = CosmosEngine::new(cfg_expert.engine_cfg);
    let mut eng_hi = CosmosEngine::new(cfg_hi.engine_cfg);

    let mut n_expert = 0usize;
    let mut n_hi = 0usize;
    let mut n_raw = 0usize;
    let mut xray_entries: Vec<serde_json::Value> = Vec::new();

    for (ti, t) in tensors.iter().enumerate() {
        let policy = classify_gguf_tensor(t);
        match policy {
            GgufTensorPolicy::RawLossless => {
                let (dtype, raw) = read_gguf_raw_tensor(&mut f, data_start, t)?;
                let mut shape_rev = t.dims.clone();
                shape_rev.reverse();
                wr.write_raw_tensor(&t.name, &dtype, &shape_rev, &raw)?;
                n_raw += 1;
            }
            GgufTensorPolicy::Atq5Routed | GgufTensorPolicy::Atq5HighFidelity => {
                let cols = t.dims[0];
                let rows: usize = t.dims[1..].iter().product();
                let (cfg, eng, pol_str) = if policy == GgufTensorPolicy::Atq5Routed {
                    n_expert += 1;
                    (cfg_expert, &mut eng_expert, "routed")
                } else {
                    n_hi += 1;
                    (cfg_hi, &mut eng_hi, "high_fidelity")
                };
                let use_pm = cols == pm_emb.dim;
                let id_metric = if use_pm { None } else { Some(ProjectiveMetric::identity(cols)) };
                let metric_ref: &ProjectiveMetric = if use_pm { pm_emb } else { id_metric.as_ref().unwrap() };

                wr.write_tensor_header(&t.name, rows, cols)?;
                let do_fold = cfg.use_cosmos_engine && cfg.engine_cfg.domains.space_fold;
                let do_rf = cfg.use_cosmos_engine && cfg.engine_cfg.domains.rf_dispersion;

                // Larger row slices on narrow giant tables (e.g. `cols=160` PLE) for high GPU utilization
                let chunk_rows = if cols <= 256 { 2048usize } else { 256usize };
                let xray_stride = if rows > 65_536 { 256usize } else if rows > 8_192 { 16usize } else { 1usize };

                let mut row_angles_fixed = [0.0f64; SLOTS];
                let mut acc = XrayAccum::default();
                let mut r = 0usize;
                let mut chunk_idx = 0usize;

                while r < rows {
                    let cr = chunk_rows.min(rows - r);
                    let sub = read_gguf_rows_f32(&mut f, data_start, t.offset, t.ggml_type, cols, r, cr)?;
                    if r == 0 && cfg.use_cosmos_engine && (do_fold || do_rf) {
                        let pr = 256.min(cr);
                        let (va0, vb0) = extract_dual_views(&sub[..pr * cols], pr, cols);
                        let mut ep = eng.clone();
                        if let Ok(o0) = ep.step(&va0, &vb0) {
                            row_angles_fixed = o0.transport_angles;
                        }
                    }
                    let accel_opt: Option<&mut dyn Atq5LatticeAccel> = match gpu.as_deref_mut() {
                        Some(g) => Some(g),
                        None => None,
                    };
                    let (ch, _, _) = encode_chunk_atq5_with_metric_accel(
                        &sub,
                        r,
                        cr,
                        cols,
                        cfg,
                        eng,
                        &row_angles_fixed,
                        0,
                        metric_ref,
                        threads,
                        accel_opt,
                    )?;
                    acc.wire_bytes += ch.wire_bytes() as u64;
                    acc.escapes += ch.escapes.len();
                    if chunk_idx % xray_stride == 0 {
                        if let Ok(dec) = ch.decode_dense() {
                            acc.add_pair(&sub, &dec);
                        }
                    }
                    wr.write_chunk(&ch)?;
                    r += cr;
                    chunk_idx += 1;
                    if rows >= 100_000 && chunk_idx % 256 == 0 {
                        eprintln!(
                            "  [stream] {}: {}/{} rows ({:.1}%)",
                            t.name,
                            r,
                            rows,
                            (r as f64 * 100.0) / (rows as f64)
                        );
                    }
                }
                xray_entries.push(acc.to_json(&t.name, &t.dims, pol_str, (rows as u64) * (cols as u64)));
            }
        }
        if (ti + 1) % 40 == 0 || ti + 1 == tensors.len() {
            eprintln!("  [{shard_name}] {}/{} tensors...", ti + 1, tensors.len());
        }
    }

    let out_bytes = wr.finish()?;
    fs::rename(&tmp_path, out_path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display()))?;
    if let Ok(xj) = serde_json::to_string_pretty(&xray_entries) {
        let _ = fs::write(xray_path, xj);
    }
    Ok((src_bytes, out_bytes, n_expert, n_hi, n_raw))
}

fn write_gguf_atq5_index_if_complete(shards: &[PathBuf], out_dir: &Path) {
    let mut weight_map: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut total_atq5_bytes = 0u64;
    for sp in shards {
        let fname = sp.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let g = match gguf::open(sp.to_str().unwrap_or("")) {
            Ok(x) => x,
            Err(_) => return,
        };
        let out_name = if g.tensors.is_empty() {
            fname.to_string()
        } else {
            fname.replace(".gguf", ".atq5")
        };
        let op = out_dir.join(&out_name);
        if !op.exists() {
            return;
        }
        total_atq5_bytes += fs::metadata(&op).map(|m| m.len()).unwrap_or(0);
        for t in g.tensors {
            weight_map.insert(
                t.name,
                serde_json::json!({ "shard": out_name, "gguf_dims": t.dims, "ggml_type": t.ggml_type }),
            );
        }
    }
    let idx_json = serde_json::json!({
        "format": "ATQ5-GGUF",
        "version": 5,
        "metadata": {
            "total_size_bytes": total_atq5_bytes,
            "num_shards": shards.len(),
        },
        "weight_map": weight_map,
    });
    let out_idx = out_dir.join("model.atq5.index.json");
    if let Ok(pretty) = serde_json::to_string_pretty(&idx_json) {
        let _ = fs::write(out_idx, pretty);
    }
}

pub fn run_quantize_gguf_atq5(args: &[String]) -> Result<String, String> {
    let mut gguf_dir = PathBuf::from("/media/jesse/Disk3/Qwen3.8-Flash-Next-BF16-GGUF/BF16");
    let mut out_dir = PathBuf::from("/media/jesse/Disk3/Qwen3.8-Flash-Next-ATQ5");
    let mut gpu_id: Option<i32> = None;
    let mut shard_start: usize = 1;
    let mut shard_end: usize = usize::MAX;
    let mut threads: usize = 12;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf-dir" => {
                i += 1;
                gguf_dir = PathBuf::from(args.get(i).ok_or("--gguf-dir needs path")?);
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("--out-dir needs path")?);
            }
            "--gpu" => {
                i += 1;
                gpu_id = Some(
                    args.get(i)
                        .ok_or("--gpu needs id")?
                        .parse()
                        .map_err(|_| "invalid --gpu")?,
                );
            }
            "--shard-start" => {
                i += 1;
                shard_start = args
                    .get(i)
                    .ok_or("--shard-start needs index")?
                    .parse()
                    .map_err(|_| "invalid --shard-start")?;
            }
            "--shard-end" => {
                i += 1;
                shard_end = args
                    .get(i)
                    .ok_or("--shard-end needs index")?
                    .parse()
                    .map_err(|_| "invalid --shard-end")?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads needs int")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            other => return Err(format!("unknown quantize-gguf-atq5 arg {other}")),
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;
    let shards = list_gguf_shards(&gguf_dir)?;
    let n_shards = shards.len();
    let s0 = shard_start.max(1);
    let s1 = shard_end.min(n_shards);
    if s0 > s1 {
        return Err(format!("empty shard range {s0}..={s1} (total {n_shards})"));
    }

    let pm_cache = out_dir.join("_pm_emb.bin");
    let pm_emb = load_or_build_gguf_embed_metric(&shards, &pm_cache, threads)?;

    let mut gpu = if let Some(gid) = gpu_id {
        let mut g = Atq5GpuContext::new(gid)?;
        g.upload_oblique_metric(&pm_emb)?;
        eprintln!(
            "[quant-gguf-atq5] GPU {}: {} ready | shards {s0}..={s1} of {n_shards} | threads={threads}",
            g.device_id, g.device_name
        );
        Some(g)
    } else {
        eprintln!("[quant-gguf-atq5] CPU mode | shards {s0}..={s1} of {n_shards} | threads={threads}");
        None
    };

    let cfg_expert = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.374, 0.110, 42);
    let cfg_hi = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.242, 0.065, 42);

    let t_all = Instant::now();
    let mut done_now = 0usize;
    let mut skipped = 0usize;
    let mut total_src = 0u64;
    let mut total_out = 0u64;

    for s_idx in s0..=s1 {
        let sp = &shards[s_idx - 1];
        let fname = sp.file_name().and_then(|s| s.to_str()).unwrap_or("shard.gguf");
        let g_peek = gguf::open(sp.to_str().ok_or("invalid utf8 path")?)?;
        let out_name = if g_peek.tensors.is_empty() {
            fname.to_string()
        } else {
            fname.replace(".gguf", ".atq5")
        };
        let out_path = out_dir.join(&out_name);
        let xray_path = out_dir.join(format!("_xray_shard_{s_idx:02}.json"));
        if out_path.exists() {
            skipped += 1;
            eprintln!("[{s_idx:02}/{n_shards}] SKIP existing {out_name}");
            continue;
        }
        if let Some(gid) = gpu_id {
            thermal_guard(gid)?;
        }
        let ts = Instant::now();
        let (sb, ob, ne, nh, nr) = quantize_single_gguf_shard(
            sp,
            &out_path,
            &xray_path,
            &pm_emb,
            &cfg_expert,
            &cfg_hi,
            threads,
            gpu.as_mut(),
        )?;
        let dt = ts.elapsed().as_secs_f64();
        done_now += 1;
        total_src += sb;
        total_out += ob;
        let ratio = (sb as f64) / (ob.max(1) as f64);
        let temp_str = gpu_id
            .and_then(query_gpu_temp_c)
            .map(|t| format!("{t}C"))
            .unwrap_or_else(|| "CPU".into());
        eprintln!(
            "[{s_idx:02}/{n_shards}] DONE {out_name}: {:.2} GiB -> {:.2} GiB ({ratio:.2}x) | exp={ne} hi={nh} raw={nr} | {dt:.1}s | {temp_str}",
            sb as f64 / 1073741824.0,
            ob as f64 / 1073741824.0,
        );
    }

    write_gguf_atq5_index_if_complete(&shards, &out_dir);
    let summary = serde_json::json!({
        "gguf_dir": gguf_dir.display().to_string(),
        "out_dir": out_dir.display().to_string(),
        "gpu_id": gpu_id,
        "shard_range": [s0, s1],
        "shards_quantized": done_now,
        "shards_skipped": skipped,
        "src_gib": total_src as f64 / 1073741824.0,
        "out_gib": total_out as f64 / 1073741824.0,
        "ratio_x": (total_src as f64) / (total_out.max(1) as f64),
        "elapsed_sec": t_all.elapsed().as_secs_f64(),
    });
    Ok(serde_json::to_string_pretty(&summary).unwrap())
}
