//! Zero-GPU `ATQ1` CLI runners (`quant-safetensors` and `bench-atq`) comparing
//! high-D Thermostate ternary + QIT-Perception-Cognitive-Immune stacks against
//! legacy v0.2.4 Q2 and matched classical controls on real GLM-5.3-Flash experts.

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use qit_perception_engine::{CompositionOrder, ControlMask};

use crate::atq::{
    build_expert_reference, cosine_f64, dense_matvec, evaluate_quantized_expert,
    glm_activation_probes, nmse_f64, quantize_matrix_cpu, read_vm_hwm_mib,
    stream_quantize_model_shards_to_atq, verify_atq_stream, AdaptivePolicy, AtqMode,
    AtqStreamWriter, StackDiagnostics,
};
use crate::calibration::file_sha256;
use crate::safetensors::ModelIndex;
use crate::{metrics, stacks, wq};

const FULL_GLM53_FP8_BYTES: f64 = 328_326_771_576.0; // model.safetensors.index.json metadata.total_size
const EXPERT_RAW_FP8_BYTES: f64 = (2048 * 4096 + 2048 * 4096 + 4096 * 2048) as f64; // 25,165,824 B

fn hex_sha256(path: &Path) -> Result<String, String> {
    let digest = file_sha256(&path.to_string_lossy())?;
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push_str(&format!("{b:02x}"));
    }
    Ok(s)
}

#[derive(Clone, Debug)]
struct LegacyResult {
    wire_bytes: usize,
    gate_cos: f64,
    up_cos: f64,
    down_cos: f64,
    mean_bidir_kl: f64,
    swiglu_cos: f64,
    swiglu_nmse: f64,
    quant_sec: f64,
    gemv_sec: f64,
}

fn eval_legacy_v024_matrix(
    w: &[f32],
    rows: usize,
    cols: usize,
    seed: u64,
    threads: usize,
) -> (Vec<f32>, usize) {
    let nw = threads.clamp(1, 32).min(rows.max(1));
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
                let nr = re.saturating_sub(rs);
                if nr == 0 {
                    return (Vec::new(), 0usize);
                }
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
    let mut wire = 64usize; // OQ03 per-record framing overhead
    for (r, b) in parts {
        rec.extend_from_slice(&r);
        wire += b;
    }
    (rec, wire)
}

fn eval_legacy_v024_expert(
    rf: &crate::atq::ExpertReference,
    seed: u64,
    threads: usize,
) -> LegacyResult {
    let t0 = std::time::Instant::now();
    let (g_dec, gw) = eval_legacy_v024_matrix(&rf.gate, 2048, 4096, seed ^ 1, threads);
    let (u_dec, uw) = eval_legacy_v024_matrix(&rf.up, 2048, 4096, seed ^ 2, threads);
    let (d_dec, dw) = eval_legacy_v024_matrix(&rf.down, 4096, 2048, seed ^ 3, threads);
    let quant_sec = t0.elapsed().as_secs_f64();

    let gate_cos = wq::cosine(&rf.gate, &g_dec) as f64;
    let up_cos = wq::cosine(&rf.up, &u_dec) as f64;
    let down_cos = wq::cosine(&rf.down, &d_dec) as f64;

    let (kf1, kr1) = metrics::kl_bidirectional_output(&rf.gate, &g_dec, 2048, 4096, 2, 11)
        .unwrap_or((0.0, 0.0));
    let (kf2, kr2) =
        metrics::kl_bidirectional_output(&rf.up, &u_dec, 2048, 4096, 2, 29).unwrap_or((0.0, 0.0));
    let (kf3, kr3) = metrics::kl_bidirectional_output(&rf.down, &d_dec, 4096, 2048, 2, 47)
        .unwrap_or((0.0, 0.0));
    let mean_bidir_kl = (0.5 * (kf1 + kr1) + 0.5 * (kf2 + kr2) + 0.5 * (kf3 + kr3)) / 3.0;

    let probes = glm_activation_probes();
    let n = probes.len();
    let nw = threads.clamp(1, 32).min(n);
    let per = n.div_ceil(nw);
    let gt0 = std::time::Instant::now();
    let mut parts: Vec<Vec<Vec<f32>>> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for w in 0..nw {
            let st = w * per;
            if st >= n {
                continue;
            }
            let en = (st + per).min(n);
            let gr = &g_dec;
            let ur = &u_dec;
            let dr = &d_dec;
            hs.push(s.spawn(move || {
                probes[st..en]
                    .iter()
                    .map(|x| {
                        let g = dense_matvec(gr, 2048, 4096, x);
                        let u = dense_matvec(ur, 2048, 4096, x);
                        let mut mid = vec![0.0f32; 2048];
                        for i in 0..2048 {
                            mid[i] = crate::atq::swiglu_elem(g[i], u[i]);
                        }
                        dense_matvec(dr, 4096, 2048, &mid)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let gemv_sec = gt0.elapsed().as_secs_f64();
    let ys: Vec<Vec<f32>> = parts.into_iter().flatten().collect();

    let mut sw_cos = 0.0f64;
    let mut sw_nmse = 0.0f64;
    for pi in 0..n {
        sw_cos += cosine_f64(&rf.ref_outputs[pi], &ys[pi]);
        sw_nmse += nmse_f64(&rf.ref_outputs[pi], &ys[pi]);
    }

    LegacyResult {
        wire_bytes: gw + uw + dw,
        gate_cos,
        up_cos,
        down_cos,
        mean_bidir_kl,
        swiglu_cos: sw_cos / (n as f64),
        swiglu_nmse: sw_nmse / (n as f64),
        quant_sec,
        gemv_sec,
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(24)
}

fn parse_mode_str(
    mode_str: &str,
    rot_dim: usize,
    thermo_lift: bool,
    group_size: usize,
) -> Result<AtqMode, String> {
    match mode_str {
        "t1" => Ok(AtqMode::T1 {
            rot_dim,
            thermo_lift,
            group_size,
        }),
        "t1r1" => Ok(AtqMode::T1Refract {
            rot_dim,
            thermo_lift,
            group_size,
            top_k: 1,
        }),
        "t1r2" => Ok(AtqMode::T1Refract {
            rot_dim,
            thermo_lift,
            group_size,
            top_k: 2,
        }),
        "t2" => Ok(AtqMode::T2Dual {
            rot_dim,
            thermo_lift,
            group_size,
        }),
        "qit-smart" => Ok(AtqMode::TAdaptive {
            rot_dim,
            thermo_lift,
            group_size,
            upgrade_fraction: 0.30,
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NONE,
                dual_channel: false,
            },
        }),
        "qit-dual" => Ok(AtqMode::TAdaptive {
            rot_dim,
            thermo_lift,
            group_size,
            upgrade_fraction: 0.30,
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NONE,
                dual_channel: true,
            },
        }),
        "classical" => Ok(AtqMode::TAdaptive {
            rot_dim,
            thermo_lift,
            group_size,
            upgrade_fraction: 0.30,
            policy: AdaptivePolicy::ClassicalResidual,
        }),
        other => Err(format!("unknown ATQ1 mode '{other}'")),
    }
}

/// CLI handler for `atom-quantizer quant-safetensors ...`
pub fn run_quant_safetensors(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err(
            "usage: atom-quantizer quant-safetensors <model_dir_or_shard> --out <out.atq> [--mode t1|t1r1|t1r2|t2|qit-smart|qit-dual|classical] [--rot 256] [--thermo-lift] [--group 128] [--chunk-rows 256] [--shard <file>] [--layers 3,15,28,43] [--experts-per-layer 4] [--all] [--threads N] [--json]".into()
        );
    }
    let src = PathBuf::from(&args[0]);
    let mut out_path: Option<PathBuf> = None;
    let mut mode_str = "t1".to_string();
    let mut rot_dim = 256usize;
    let mut thermo_lift = false;
    let mut group_size = 128usize;
    let mut chunk_rows = 256usize;
    let mut shard_rel: Option<String> = None;
    let mut layers: Vec<usize> = vec![3, 15, 28, 43];
    let mut experts_per_layer = 4usize;
    let mut all_shards = false;
    let mut threads = default_threads();
    let mut json_out = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires path")?));
            }
            "--mode" => {
                i += 1;
                mode_str = args.get(i).ok_or("--mode requires value")?.clone();
            }
            "--rot" => {
                i += 1;
                rot_dim = args
                    .get(i)
                    .ok_or("--rot requires integer")?
                    .parse()
                    .map_err(|_| "bad --rot integer".to_string())?;
            }
            "--thermo-lift" => thermo_lift = true,
            "--group" => {
                i += 1;
                group_size = args
                    .get(i)
                    .ok_or("--group requires integer")?
                    .parse()
                    .map_err(|_| "bad --group integer".to_string())?;
            }
            "--chunk-rows" => {
                i += 1;
                chunk_rows = args
                    .get(i)
                    .ok_or("--chunk-rows requires integer")?
                    .parse()
                    .map_err(|_| "bad --chunk-rows integer".to_string())?;
            }
            "--shard" => {
                i += 1;
                shard_rel = Some(args.get(i).ok_or("--shard requires filename")?.clone());
            }
            "--layers" => {
                i += 1;
                let s = args.get(i).ok_or("--layers requires csv")?;
                layers = s
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse::<usize>().map_err(|_| format!("bad layer '{x}'")))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--experts-per-layer" => {
                i += 1;
                experts_per_layer = args
                    .get(i)
                    .ok_or("--experts-per-layer requires integer")?
                    .parse()
                    .map_err(|_| "bad --experts-per-layer integer".to_string())?;
            }
            "--all" => all_shards = true,
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires integer")?
                    .parse()
                    .map_err(|_| "bad --threads integer".to_string())?;
            }
            "--json" => json_out = true,
            flag => return Err(format!("unknown flag {flag}")),
        }
        i += 1;
    }

    let out_p = out_path.ok_or("--out <out.atq> is required")?;
    let mode = parse_mode_str(&mode_str, rot_dim, thermo_lift, group_size)?;

    if src.is_file() || shard_rel.is_some() || all_shards {
        let stats = if src.is_file() {
            crate::atq::stream_quantize_shard_to_atq(&src, &out_p, chunk_rows, mode, 0x2026_1211, threads)?
        } else {
            stream_quantize_model_shards_to_atq(
                &src,
                &out_p,
                chunk_rows,
                mode,
                0x2026_1211,
                threads,
                shard_rel.as_deref(),
            )?
        };
        let sha = hex_sha256(&out_p)?;
        let fp8_equiv = stats.total_params as f64;
        let mb_s = (fp8_equiv / 1_048_576.0) / stats.wall_sec.max(1e-6);
        let bpw = (stats.archive_bytes as f64 * 8.0) / (stats.total_params.max(1) as f64);
        if json_out {
            return Ok(serde_json::json!({
                "mode": mode_str,
                "rot_dim": rot_dim,
                "thermo_lift": thermo_lift,
                "group_size": group_size,
                "chunk_rows": chunk_rows,
                "threads": threads,
                "mat_2d_tensors": stats.mat_2d_tensors,
                "raw_other_tensors": stats.raw_other_tensors,
                "total_params": stats.total_params,
                "archive_bytes": stats.archive_bytes,
                "bpw": bpw,
                "peak_rss_mib": stats.peak_rss_mib,
                "wall_sec": stats.wall_sec,
                "fp8_equiv_mib_per_s": mb_s,
                "sha256": sha,
            })
            .to_string());
        }
        return Ok(format!(
            "streamed {} 2D + {} misc tensors ({} params) into {} ({:.2} MiB, {:.3} bpw, {:.2}s, {:.1} MiB/s FP8-eq, peak RSS {:.1} MiB, sha256 {})",
            stats.mat_2d_tensors,
            stats.raw_other_tensors,
            stats.total_params,
            out_p.display(),
            stats.archive_bytes as f64 / 1_048_576.0,
            bpw,
            stats.wall_sec,
            mb_s,
            stats.peak_rss_mib,
            sha
        ));
    }

    // Selected experts streaming mode
    let t0 = std::time::Instant::now();
    let mut idx = ModelIndex::open(&src)?;
    let mut writer = AtqStreamWriter::create(&out_p)?;
    let expert_ids = [0usize, 72, 144, 216];
    let mut mat_cnt = 0usize;
    let mut total_params = 0u64;

    for &layer in &layers {
        for ei in 0..experts_per_layer {
            let ex = if layer == 28 && ei == 3 {
                222
            } else {
                *expert_ids.get(ei).unwrap_or(&ei)
            };
            for proj in ["gate_proj.weight", "up_proj.weight", "down_proj.weight"] {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{ex}.{proj}");
                let (w, rows, cols) = idx.read_2d_full(&name)?;
                let t = quantize_matrix_cpu(
                    &name,
                    &w,
                    rows,
                    cols,
                    chunk_rows,
                    mode,
                    ((layer as u64) << 16) + ((ex as u64) << 4) + (mat_cnt as u64),
                    threads,
                )?;
                writer.write_in_memory_tensor(&t)?;
                total_params += (rows as u64) * (cols as u64);
                mat_cnt += 1;
            }
        }
    }
    let archive_bytes = writer.finish()?;
    let wall_sec = t0.elapsed().as_secs_f64();
    let peak = read_vm_hwm_mib();
    let sha = hex_sha256(&out_p)?;
    let bpw = (archive_bytes as f64 * 8.0) / (total_params.max(1) as f64);

    if json_out {
        Ok(serde_json::json!({
            "mode": mode_str,
            "mat_2d_tensors": mat_cnt,
            "total_params": total_params,
            "archive_bytes": archive_bytes,
            "bpw": bpw,
            "peak_rss_mib": peak,
            "wall_sec": wall_sec,
            "sha256": sha,
        })
        .to_string())
    } else {
        Ok(format!(
            "quantized {mat_cnt} matrices ({total_params} params) -> {} ({:.2} MiB, {:.3} bpw, {wall_sec:.2}s, peak RSS {peak:.1} MiB, sha256 {sha})",
            out_p.display(),
            archive_bytes as f64 / 1_048_576.0,
            bpw
        ))
    }
}

struct Suite1Arm {
    name: &'static str,
    legacy: bool,
    mode: AtqMode,
}

#[derive(Default)]
struct Suite1Accum {
    wire_bytes: usize,
    gate_cos: f64,
    up_cos: f64,
    down_cos: f64,
    bidir_kl: f64,
    swiglu_cos: f64,
    swiglu_nmse: f64,
    quant_sec: f64,
    gemv_sec: f64,
    max_pv_err: f64,
    count: usize,
}

struct Suite2Arm {
    name: &'static str,
    policy: AdaptivePolicy,
}

#[derive(Default)]
struct Suite2Accum {
    wire_bytes: usize,
    t2_groups: usize,
    ref_groups: usize,
    bidir_kl: f64,
    swiglu_cos: f64,
    swiglu_nmse: f64,
    diag: StackDiagnostics,
    count: usize,
}

fn suite1_arms() -> Vec<Suite1Arm> {
    vec![
        Suite1Arm {
            name: "Legacy_v024_RowH8_Q2",
            legacy: true,
            mode: AtqMode::T1 { rot_dim: 8, thermo_lift: false, group_size: 32 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D0_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 0, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D8_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 8, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D32_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 32, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D64_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 64, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D128_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 128, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D256_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 256, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D512_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 512, thermo_lift: false, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D128_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 128, thermo_lift: true, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D256_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 256, thermo_lift: true, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D512_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 512, thermo_lift: true, group_size: 128 },
        },
        Suite1Arm {
            name: "ATQ1_T1_D256_ThermoLift_G64",
            legacy: false,
            mode: AtqMode::T1 { rot_dim: 256, thermo_lift: true, group_size: 64 },
        },
        Suite1Arm {
            name: "ATQ1_T1R1_D256_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T1Refract { rot_dim: 256, thermo_lift: true, group_size: 128, top_k: 1 },
        },
        Suite1Arm {
            name: "ATQ1_T1R2_D256_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T1Refract { rot_dim: 256, thermo_lift: true, group_size: 128, top_k: 2 },
        },
        Suite1Arm {
            name: "ATQ1_T2_D256_ThermoLift_G128",
            legacy: false,
            mode: AtqMode::T2Dual { rot_dim: 256, thermo_lift: true, group_size: 128 },
        },
    ]
}

fn suite2_arms() -> Vec<Suite2Arm> {
    vec![
        Suite2Arm {
            name: "QitPercep_OrderA",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NONE,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "QitPercep_OrderB",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderB,
                mask: ControlMask::NONE,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "QitPercep_OrderC",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderC,
                mask: ControlMask::NONE,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "QitPercep_DualChannel_OrderA",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NONE,
                dual_channel: true,
            },
        },
        Suite2Arm {
            name: "Ablate_NoQitSandwich",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_QIT_SANDWICH,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoPetz",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_PETZ,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Control_SomaticDriftOn",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::SOMATIC_DRIFT_ON,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoPerception",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_PERCEPTION,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoCognition",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_COGNITION,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoImmune",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_IMMUNE,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoThermo",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_THERMO,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoChemistry",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_CHEMISTRY,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoMechanics",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_MECHANICS,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoInfo",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_INFO,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_NoChaos",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::NO_CHAOS,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_LogisticOnly",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::LOGISTIC_ONLY,
                dual_channel: false,
            },
        },
        Suite2Arm {
            name: "Ablate_RotorOnly",
            policy: AdaptivePolicy::QitPerception {
                order: CompositionOrder::OrderA,
                mask: ControlMask::ROTOR_ONLY,
                dual_channel: false,
            },
        },
        Suite2Arm { name: "Classical_Residual", policy: AdaptivePolicy::ClassicalResidual },
        Suite2Arm { name: "Classical_Variance", policy: AdaptivePolicy::ClassicalVariance },
        Suite2Arm { name: "Classical_DualView", policy: AdaptivePolicy::ClassicalDualView },
        Suite2Arm { name: "Null_UniformStrided", policy: AdaptivePolicy::UniformStrided },
    ]
}

/// Complete precommitted `ATQ-01` benchmark runner (`Suites 1, 2, 3, 4`).
pub fn run_bench_atq(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err(
            "usage: atom-quantizer bench-atq <model_dir> --out-dir <dir> [--threads N]".into(),
        );
    }
    let model_dir = PathBuf::from(&args[0]);
    let mut out_dir: Option<PathBuf> = None;
    let mut threads = default_threads();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("--out-dir requires path")?));
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads requires integer")?
                    .parse()
                    .map_err(|_| "bad --threads integer".to_string())?;
            }
            flag => return Err(format!("unknown flag {flag}")),
        }
        i += 1;
    }
    let out_dir = out_dir.ok_or("--out-dir <dir> is required")?;
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;

    let s1_experts: [(usize, usize); 16] = [
        (3, 0), (3, 72), (3, 144), (3, 216),
        (15, 0), (15, 72), (15, 144), (15, 216),
        (28, 0), (28, 72), (28, 144), (28, 222),
        (43, 0), (43, 72), (43, 144), (43, 216),
    ];
    let s2_experts: [(usize, usize); 4] = [(3, 0), (15, 72), (28, 222), (43, 216)];

    let mut idx = ModelIndex::open(&model_dir)?;
    let s1_defs = suite1_arms();
    let mut s1_acc: Vec<Suite1Accum> = (0..s1_defs.len()).map(|_| Suite1Accum::default()).collect();
    let s2_defs = suite2_arms();
    let mut s2_acc: Vec<Suite2Accum> = (0..s2_defs.len()).map(|_| Suite2Accum::default()).collect();

    // Prepare Suite 3 writers upfront so we write all 16/4 real experts cleanly without reloading!
    let p_t1 = out_dir.join("glm53_16experts_t1.atq");
    let p_t1r2 = out_dir.join("glm53_16experts_t1r2.atq");
    let p_t2 = out_dir.join("glm53_16experts_t2.atq");
    let p_smart = out_dir.join("glm53_4experts_qitsmart.atq");
    for p in [&p_t1, &p_t1r2, &p_t2, &p_smart] {
        if p.exists() {
            fs::remove_file(p).map_err(|e| format!("remove old {}: {e}", p.display()))?;
        }
    }
    let mut w_t1 = AtqStreamWriter::create(&p_t1)?;
    let mut w_t1r2 = AtqStreamWriter::create(&p_t1r2)?;
    let mut w_t2 = AtqStreamWriter::create(&p_t2)?;
    let mut w_smart = AtqStreamWriter::create(&p_smart)?;

    eprintln!(
        "[ATQ-01] Running Suite 1 (15 arms x 16 GLM-5.3-Flash experts = 402.6M params) + Suite 2 (21 arms x 4 experts = 100.7M params) on {threads} CPU threads..."
    );

    for (ei, &(layer, expert)) in s1_experts.iter().enumerate() {
        let ex_w = idx.load_glm_expert(layer, expert)?;
        let rf = build_expert_reference(layer, expert, ex_w.gate, ex_w.up, ex_w.down, threads);
        let in_s2 = s2_experts.contains(&(layer, expert));
        let ex_seed = 0xA700_0001u64 ^ (((layer as u64) << 16) + (expert as u64));

        for (ai, arm) in s1_defs.iter().enumerate() {
            let acc = &mut s1_acc[ai];
            acc.count += 1;
            if arm.legacy {
                let res = eval_legacy_v024_expert(&rf, ex_seed, threads);
                acc.wire_bytes += res.wire_bytes;
                acc.gate_cos += res.gate_cos;
                acc.up_cos += res.up_cos;
                acc.down_cos += res.down_cos;
                acc.bidir_kl += res.mean_bidir_kl;
                acc.swiglu_cos += res.swiglu_cos;
                acc.swiglu_nmse += res.swiglu_nmse;
                acc.quant_sec += res.quant_sec;
                acc.gemv_sec += res.gemv_sec;
            } else {
                let g_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight");
                let u_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.up_proj.weight");
                let d_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.down_proj.weight");
                let qt0 = std::time::Instant::now();
                let gt = quantize_matrix_cpu(&g_name, &rf.gate, 2048, 4096, 256, arm.mode, ex_seed ^ 11, threads)?;
                let ut = quantize_matrix_cpu(&u_name, &rf.up, 2048, 4096, 256, arm.mode, ex_seed ^ 22, threads)?;
                let dt = quantize_matrix_cpu(&d_name, &rf.down, 4096, 2048, 256, arm.mode, ex_seed ^ 33, threads)?;
                acc.quant_sec += qt0.elapsed().as_secs_f64();

                if arm.name == "ATQ1_T1_D256_ThermoLift_G128" {
                    w_t1.write_in_memory_tensor(&gt)?;
                    w_t1.write_in_memory_tensor(&ut)?;
                    w_t1.write_in_memory_tensor(&dt)?;
                } else if arm.name == "ATQ1_T1R2_D256_ThermoLift_G128" {
                    w_t1r2.write_in_memory_tensor(&gt)?;
                    w_t1r2.write_in_memory_tensor(&ut)?;
                    w_t1r2.write_in_memory_tensor(&dt)?;
                } else if arm.name == "ATQ1_T2_D256_ThermoLift_G128" {
                    w_t2.write_in_memory_tensor(&gt)?;
                    w_t2.write_in_memory_tensor(&ut)?;
                    w_t2.write_in_memory_tensor(&dt)?;
                }

                let ev = evaluate_quantized_expert(&rf, &gt, &ut, &dt, threads);
                acc.wire_bytes += gt.wire_bytes() + ut.wire_bytes() + dt.wire_bytes();
                acc.gate_cos += ev.gate_cos;
                acc.up_cos += ev.up_cos;
                acc.down_cos += ev.down_cos;
                acc.bidir_kl += ev.mean_bidir_kl;
                acc.swiglu_cos += ev.swiglu_cos;
                acc.swiglu_nmse += ev.swiglu_nmse;
                acc.gemv_sec += ev.gemv_packed_sec;
                acc.max_pv_err = acc.max_pv_err.max(ev.max_packed_vs_dense_err);
            }
        }

        if in_s2 {
            for (ai, arm) in s2_defs.iter().enumerate() {
                let acc = &mut s2_acc[ai];
                acc.count += 1;
                let mode = AtqMode::TAdaptive {
                    rot_dim: 256,
                    thermo_lift: true,
                    group_size: 128,
                    upgrade_fraction: 0.30,
                    policy: arm.policy,
                };
                let g_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight");
                let u_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.up_proj.weight");
                let d_name = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.down_proj.weight");
                let gt = quantize_matrix_cpu(&g_name, &rf.gate, 2048, 4096, 256, mode, ex_seed ^ 101, threads)?;
                let ut = quantize_matrix_cpu(&u_name, &rf.up, 2048, 4096, 256, mode, ex_seed ^ 202, threads)?;
                let dt = quantize_matrix_cpu(&d_name, &rf.down, 4096, 2048, 256, mode, ex_seed ^ 303, threads)?;

                if arm.name == "QitPercep_OrderA" {
                    w_smart.write_in_memory_tensor(&gt)?;
                    w_smart.write_in_memory_tensor(&ut)?;
                    w_smart.write_in_memory_tensor(&dt)?;
                }

                let ev = evaluate_quantized_expert(&rf, &gt, &ut, &dt, threads);
                acc.wire_bytes += gt.wire_bytes() + ut.wire_bytes() + dt.wire_bytes();
                acc.t2_groups += gt.diagnostics.t2_groups_upgraded
                    + ut.diagnostics.t2_groups_upgraded
                    + dt.diagnostics.t2_groups_upgraded;
                acc.ref_groups += gt.diagnostics.refract_groups_upgraded
                    + ut.diagnostics.refract_groups_upgraded
                    + dt.diagnostics.refract_groups_upgraded;
                acc.bidir_kl += ev.mean_bidir_kl;
                acc.swiglu_cos += ev.swiglu_cos;
                acc.swiglu_nmse += ev.swiglu_nmse;
                acc.diag.merge(&gt.diagnostics);
                acc.diag.merge(&ut.diagnostics);
                acc.diag.merge(&dt.diagnostics);
            }
        }
        eprintln!(
            "  [{:2}/16] L{layer:02}.E{expert:<3} complete (Suite2={})",
            ei + 1,
            if in_s2 { "yes" } else { "no" }
        );
    }

    w_t1.finish()?;
    w_t1r2.finish()?;
    w_t2.finish()?;
    w_smart.finish()?;

    // Write Suite 1 CSV
    let s1_csv = out_dir.join("suite1_dimension_frontier.csv");
    {
        let mut f = File::create(&s1_csv).map_err(|e| e.to_string())?;
        writeln!(
            f,
            "arm,rot_dim,thermo_lift,group_size,refract_k,bpw,ratio_vs_fp8,ratio_vs_fp32,proj_full_gib,gate_cos,up_cos,down_cos,mean_bidir_kl,swiglu_cos,swiglu_nmse,quant_ms_per_expert,quant_fp8_mib_s,proj_full_min,gemv_ms_per_expert_pass,max_packed_vs_dense_err"
        )
        .map_err(|e| e.to_string())?;
        for (ai, arm) in s1_defs.iter().enumerate() {
            let a = &s1_acc[ai];
            let n = a.count.max(1) as f64;
            let total_params = n * EXPERT_RAW_FP8_BYTES;
            let bpw = (a.wire_bytes as f64 * 8.0) / total_params;
            let r_fp8 = 8.0 / bpw;
            let r_fp32 = 32.0 / bpw;
            let proj_gib = (FULL_GLM53_FP8_BYTES / 1_073_741_824.0) * (bpw / 8.0);
            let q_ms_ex = (a.quant_sec / n) * 1000.0;
            let fp8_mibs = ((n * EXPERT_RAW_FP8_BYTES) / 1_048_576.0) / a.quant_sec.max(1e-6);
            let proj_min = ((FULL_GLM53_FP8_BYTES / 1_048_576.0) / fp8_mibs) / 60.0;
            let gemv_ms_pass = ((a.gemv_sec / n) / 32.0) * 1000.0;
            writeln!(
                f,
                "{},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.2},{:.1},{:.2},{:.3},{:.3e}",
                arm.name,
                arm.mode.rot_dim(),
                arm.mode.thermo_lift(),
                arm.mode.group_size(),
                arm.mode.refract_k(),
                bpw,
                r_fp8,
                r_fp32,
                proj_gib,
                a.gate_cos / n,
                a.up_cos / n,
                a.down_cos / n,
                a.bidir_kl / n,
                a.swiglu_cos / n,
                a.swiglu_nmse / n,
                q_ms_ex,
                fp8_mibs,
                proj_min,
                gemv_ms_pass,
                a.max_pv_err
            )
            .map_err(|e| e.to_string())?;
        }
    }

    // Write Suite 2 CSV
    let s2_csv = out_dir.join("suite2_qit_perception_controls.csv");
    {
        let cls_res_idx = s2_defs
            .iter()
            .position(|a| a.name == "Classical_Residual")
            .unwrap();
        let cls_var_idx = s2_defs
            .iter()
            .position(|a| a.name == "Classical_Variance")
            .unwrap();
        let cls_res_cos =
            s2_acc[cls_res_idx].swiglu_cos / (s2_acc[cls_res_idx].count.max(1) as f64);
        let cls_var_cos =
            s2_acc[cls_var_idx].swiglu_cos / (s2_acc[cls_var_idx].count.max(1) as f64);

        let mut f = File::create(&s2_csv).map_err(|e| e.to_string())?;
        writeln!(
            f,
            "arm,total_wire_bytes,bpw,t2_groups,refract_groups,swiglu_cos,swiglu_nmse,mean_bidir_kl,mean_fidelity,mean_mutual_info,mean_coherent_info,max_trace_err,max_herm_err,max_kraus_err,max_chem_err,max_simplex_err,delta_cos_vs_cls_var,delta_cos_vs_cls_res"
        )
        .map_err(|e| e.to_string())?;
        for (ai, arm) in s2_defs.iter().enumerate() {
            let a = &s2_acc[ai];
            let n = a.count.max(1) as f64;
            let bpw = (a.wire_bytes as f64 * 8.0) / (n * EXPERT_RAW_FP8_BYTES);
            let cos = a.swiglu_cos / n;
            writeln!(
                f,
                "{},{},{:.4},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3e},{:.3e},{:.3e},{:.3e},{:.3e},{:+.6},{:+.6}",
                arm.name,
                a.wire_bytes,
                bpw,
                a.t2_groups,
                a.ref_groups,
                cos,
                a.swiglu_nmse / n,
                a.bidir_kl / n,
                a.diag.mean_fidelity,
                a.diag.mean_mutual_info,
                a.diag.mean_coherent_info,
                a.diag.max_trace_err,
                a.diag.max_herm_err,
                a.diag.max_kraus_err,
                a.diag.max_chem_err,
                a.diag.max_simplex_err,
                cos - cls_var_cos,
                cos - cls_res_cos,
            )
            .map_err(|e| e.to_string())?;
        }
    }

    // Suite 3: Independent blind verify of all 4 real .atq archives
    eprintln!("[ATQ-01] Verifying Suite 3 .atq archives blindly...");
    let mut s3_entries = Vec::new();
    for p in [&p_t1, &p_t1r2, &p_t2, &p_smart] {
        let st = verify_atq_stream(p)?;
        let sha = hex_sha256(p)?;
        s3_entries.push(serde_json::json!({
            "file": p.file_name().unwrap().to_string_lossy(),
            "tensors": st.tensors,
            "chunks": st.chunks,
            "archive_bytes": st.archive_bytes,
            "decoded_params": st.decoded_params,
            "decoded_f32_bytes": st.decoded_f32_bytes,
            "sha256": sha,
            "crc_and_decode_verified": true,
        }));
    }
    fs::write(
        out_dir.join("suite3_roundtrip.json"),
        serde_json::to_string_pretty(&s3_entries).unwrap(),
    )
    .map_err(|e| e.to_string())?;

    // Suite 4: Uncontaminated child-process out-of-core streaming of entire 5.3 GB shard model-00031
    eprintln!("[ATQ-01] Running Suite 4 out-of-core 5.3 GB shard streaming proof via child process...");
    let shard_name = "model-00031-of-00062.safetensors";
    let shard_disk_bytes = fs::metadata(model_dir.join(shard_name))
        .map_err(|e| format!("stat {shard_name}: {e}"))?
        .len();
    let tmp_shard_atq = out_dir.join("tmp_suite4_shard31.atq");
    if tmp_shard_atq.exists() {
        fs::remove_file(&tmp_shard_atq).map_err(|e| e.to_string())?;
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let q_out = Command::new(&exe)
        .args([
            "quant-safetensors",
            model_dir.to_str().unwrap(),
            "--shard",
            shard_name,
            "--mode",
            "t1",
            "--rot",
            "256",
            "--thermo-lift",
            "--group",
            "128",
            "--chunk-rows",
            "256",
            "--threads",
            &threads.to_string(),
            "--out",
            tmp_shard_atq.to_str().unwrap(),
            "--json",
        ])
        .output()
        .map_err(|e| format!("spawn Suite 4 quant: {e}"))?;
    if !q_out.status.success() {
        let _ = fs::remove_file(&tmp_shard_atq);
        return Err(format!(
            "Suite 4 child quant failed: {}",
            String::from_utf8_lossy(&q_out.stderr)
        ));
    }
    let q_json: serde_json::Value = serde_json::from_slice(&q_out.stdout)
        .map_err(|e| format!("parse Suite 4 quant json: {e}"))?;

    let v_out = Command::new(&exe)
        .args(["verify", tmp_shard_atq.to_str().unwrap(), "--json"])
        .output()
        .map_err(|e| format!("spawn Suite 4 verify: {e}"))?;
    let _ = fs::remove_file(&tmp_shard_atq);
    if !v_out.status.success() {
        return Err(format!(
            "Suite 4 child verify failed: {}",
            String::from_utf8_lossy(&v_out.stderr)
        ));
    }
    let v_json: serde_json::Value = serde_json::from_slice(&v_out.stdout)
        .map_err(|e| format!("parse Suite 4 verify json: {e}"))?;

    let s4_json = serde_json::json!({
        "shard": shard_name,
        "raw_shard_bytes": shard_disk_bytes,
        "quant_process": q_json,
        "verify_process": v_json,
        "temp_archive_cleaned": true,
    });
    fs::write(
        out_dir.join("suite4_streaming_shard_ram.json"),
        serde_json::to_string_pretty(&s4_json).unwrap(),
    )
    .map_err(|e| e.to_string())?;

    Ok(format!(
        "ATQ-01 complete in {} (Suite 1-4 receipts written cleanly)",
        out_dir.display()
    ))
}
