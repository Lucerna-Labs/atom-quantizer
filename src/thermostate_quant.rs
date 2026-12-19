//! ATQ-07 Outer Conventional Full-Model Thermostate Quantizer & `.atq7` Archive Codec.
//!
//! Couples all `169` sites of `Qwen2.5-0.5B-Instruct` (`embed_tokens` + `24 layers x 7 linear projections`)
//! simultaneously inside the pure `#![no_std]` `model-thermostate-engine` (`crates/model-thermostate-principles`
//! + `crates/model-thermostate-engine`), applies function-preserving cross-layer gauge equilibration with
//! exact covariant Hessian pullback, anneals every `64`-weight block through a Hot -> Cold Potts Spin-Glass
//! crystallization bath under the exact Schur-reduced block Hamiltonian `S_b = L_{bb} L_{bb}^T`, writes a
//! verified CRC32 + SHA-256 bit-packed `.atq7` binary archive, and exports standard BF16 `model.safetensors`
//! via blind decode for apples-to-apples quality evaluation.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use model_thermostate_engine::{
    site_index, ChaosMode, ChaosPosition, CompositionOrder, DomainMask, EngineConfig,
    ModelThermostateEngine, QuantumBaseMode, SiteStimulus, ThermostateObservation, BOUNDARY_SITE,
    N_SHELLS, N_SITES,
};
use sha2::{Digest, Sha256};

use crate::safetensors::{
    bf16_to_f32, f16_to_f32, f32_to_f16, read_safetensors_header, read_tensor_bytes, SafeTensorsFile,
};

pub const ATQ7_MAGIC: &[u8; 8] = b"ATQ7MODL";
pub const ATQ7_FLUX_MAGIC: &[u8; 8] = b"ATQ7FLUX";
pub const GROUP_SIZE: usize = 64;

const ROLE_NAMES: [&str; 7] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320u32 & mask);
        }
    }
    !crc
}

#[inline]
fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn u64_to_unit_f32(v: u64) -> f32 {
    ((v >> 40) as f32) * (1.0 / 16777216.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmKind {
    Rtn,
    L2Opt,
    CalibGptqClassic,
    CalibGptqSmooth05,
    FullThermoDataFree,
    FullThermo {
        order: CompositionOrder,
        base_mode: QuantumBaseMode,
        chaos: ChaosMode,
        chaos_pos: ChaosPosition,
        domains: DomainMask,
        use_anneal: bool,
        use_gauge: bool,
    },
}

#[derive(Clone, Debug)]
pub struct ArmSpec {
    pub name: String,
    pub bits: u8,
    pub quant_embed: bool,
    pub kind: ArmKind,
    pub seed: u64,
}

impl ArmSpec {
    pub fn from_name(name: &str, bits: u8, quant_embed: bool) -> Result<Self, String> {
        let seed = 0xA707_2026_1219u64;
        let full = |order, base_mode, chaos, chaos_pos, domains, use_anneal, use_gauge| {
            ArmKind::FullThermo {
                order,
                base_mode,
                chaos,
                chaos_pos,
                domains,
                use_anneal,
                use_gauge,
            }
        };
        let kind = match name {
            "rtn" | "RTN" => ArmKind::Rtn,
            "l2opt" | "L2Opt" => ArmKind::L2Opt,
            "gptq-classic" | "Calib_GPTQ_Classic" => ArmKind::CalibGptqClassic,
            "gptq-smooth05" | "Calib_GPTQ_Smooth05" => ArmKind::CalibGptqSmooth05,
            "thermo-datafree" | "FullThermo_DataFree" | "FullThermoV2_DataFree" => ArmKind::FullThermoDataFree,
            "thermo-order-a" | "FullThermo_OrderA" | "FullThermoV2_OrderA_NoChaos" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "thermo-order-b" | "FullThermo_OrderB" | "FullThermoV2_OrderB_NoChaos" => full(
                CompositionOrder::OrderB,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "thermo-order-c" | "FullThermo_OrderC" | "FullThermoV2_OrderC_NoChaos" => full(
                CompositionOrder::OrderC,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule4-classical" | "Rule4_ClassicalReplace" | "Rule4V2_ClassicalReplace" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::ClassicalReplace,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule4-nobase" | "Rule4_NoBase" | "Rule4V2_NoBase" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::NoBase,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule4-baseonly" | "Rule4_BaseOnly" | "Rule4V2_BaseOnly" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::BaseOnly,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule5-logistic" | "Rule5_SingleLogistic" | "Rule5V2_SingleLogistic_Mid" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::LogisticOnly,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule5-chirikov" | "Rule5_SingleChirikov" | "Rule5V2_SingleChirikov_Mid" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::ChirikovOnly,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule5-dual-early" | "Rule5_DualChaos_Early" | "Rule5V2_DualChaos_Early" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Dual,
                ChaosPosition::Early,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule5-dual-mid" | "Rule5_DualChaos_Mid" | "Rule5V2_DualChaos_Mid" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Dual,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "rule5-dual-late" | "Rule5_DualChaos_Late" | "Rule5V2_DualChaos_Late" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Dual,
                ChaosPosition::Late,
                DomainMask::ALL,
                true,
                false,
            ),
            "ablate-no-mechanics" | "Ablate_NoMechanics" | "AblateV2_NoMechanics" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask { mechanics: false, ..DomainMask::ALL },
                true,
                false,
            ),
            "ablate-no-thermo" | "Ablate_NoThermo" | "AblateV2_NoThermo" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask { thermo: false, ..DomainMask::ALL },
                true,
                false,
            ),
            "ablate-no-info" | "Ablate_NoInfo" | "AblateV2_NoInfo" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask { info: false, ..DomainMask::ALL },
                true,
                false,
            ),
            "ablate-no-chemistry" | "Ablate_NoChemistry" | "AblateV2_NoChemistry" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask { chemistry: false, ..DomainMask::ALL },
                true,
                false,
            ),
            "ablate-no-cognition" | "Ablate_NoCognition" | "AblateV2_NoCognition" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask { cognition: false, ..DomainMask::ALL },
                true,
                false,
            ),
            "ablate-no-anneal" | "Ablate_NoAnneal_T0" | "AblateV2_NoAnneal_T0" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                false,
                false,
            ),
            "ablate-no-gauge" | "Ablate_NoGaugeCoupling" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                false,
            ),
            "legacy-smooth-gauge" => full(
                CompositionOrder::OrderA,
                QuantumBaseMode::QuantumDerived,
                ChaosMode::Off,
                ChaosPosition::Mid,
                DomainMask::ALL,
                true,
                true,
            ),
            other => return Err(format!("unknown ATQ-07/ATQ-08 arm name: {other}")),
        };
        if bits != 2 && bits != 4 {
            return Err(format!("unsupported ATQ-07 bits={bits} (expected 2 or 4)"));
        }
        Ok(Self {
            name: name.to_string(),
            bits,
            quant_embed,
            kind,
            seed,
        })
    }
}

#[derive(Clone)]
struct FluxSlot {
    #[allow(dead_code)]
    dim: usize,
    x_rms: Vec<f32>,
    #[allow(dead_code)]
    x_absmax: Vec<f32>,
    block_perm: Vec<usize>, // ascending block energy: B-1 quantizes first!
    l_lower: Vec<f32>,      // packed row-major lower triangle: row i has length i+1 at offset i*(i+1)/2
}

impl FluxSlot {
    #[inline]
    fn row_offset(i: usize) -> usize {
        (i * (i + 1)) >> 1
    }
}

struct FluxIndexEntry {
    file_offset: u64,
    dim: usize,
    n_blocks: usize,
}

struct FluxReader {
    path: PathBuf,
    entries: Vec<[FluxIndexEntry; 4]>, // 24 layers x [attn_in, attn_o, mlp_in, mlp_down]
}

impl FluxReader {
    fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open flux {}: {e}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).map_err(|e| format!("read flux magic: {e}"))?;
        if &magic != ATQ7_FLUX_MAGIC {
            return Err("invalid ATQ7FLUX magic".to_string());
        }
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr).map_err(|e| format!("read flux hdr: {e}"))?;
        let ver = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let n_layers = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let gsz = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        if ver != 1 || n_layers != N_SHELLS || gsz != GROUP_SIZE {
            return Err(format!("unexpected flux header ver={ver} layers={n_layers} g={gsz}"));
        }
        let mut entries = Vec::with_capacity(n_layers);
        for _l in 0..n_layers {
            let mut layer_entries = Vec::with_capacity(4);
            for _s in 0..4 {
                let off = f.stream_position().map_err(|e| format!("tell flux: {e}"))?;
                let mut sh = [0u8; 8];
                f.read_exact(&mut sh).map_err(|e| format!("read slot hdr: {e}"))?;
                let dim = u32::from_le_bytes([sh[0], sh[1], sh[2], sh[3]]) as usize;
                let n_blocks = u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]) as usize;
                let l_len = dim * (dim + 1) / 2;
                let skip_bytes = (dim * 4 * 2 + n_blocks * 4 + l_len * 4) as i64;
                f.seek(SeekFrom::Current(skip_bytes))
                    .map_err(|e| format!("seek flux: {e}"))?;
                layer_entries.push(FluxIndexEntry {
                    file_offset: off,
                    dim,
                    n_blocks,
                });
            }
            entries.push([
                layer_entries.remove(0),
                layer_entries.remove(0),
                layer_entries.remove(0),
                layer_entries.remove(0),
            ]);
        }
        Ok(Self {
            path: path.to_path_buf(),
            entries,
        })
    }

    fn read_slot(&self, layer: usize, slot_idx: usize) -> Result<FluxSlot, String> {
        let ent = &self.entries[layer][slot_idx];
        let mut f = File::open(&self.path).map_err(|e| format!("open flux slot: {e}"))?;
        f.seek(SeekFrom::Start(ent.file_offset + 8))
            .map_err(|e| format!("seek flux slot: {e}"))?;
        let dim = ent.dim;
        let n_blocks = ent.n_blocks;
        let l_len = dim * (dim + 1) / 2;

        let read_f32_vec = |f: &mut File, n: usize| -> Result<Vec<f32>, String> {
            let mut raw = vec![0u8; n * 4];
            f.read_exact(&mut raw).map_err(|e| format!("read f32 vec: {e}"))?;
            let mut out = Vec::with_capacity(n);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        };
        let x_rms = read_f32_vec(&mut f, dim)?;
        let x_absmax = read_f32_vec(&mut f, dim)?;
        let mut perm_raw = vec![0u8; n_blocks * 4];
        f.read_exact(&mut perm_raw).map_err(|e| format!("read perm: {e}"))?;
        let block_perm: Vec<usize> = perm_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let l_lower = read_f32_vec(&mut f, l_len)?;
        Ok(FluxSlot {
            dim,
            x_rms,
            x_absmax,
            block_perm,
            l_lower,
        })
    }

    fn read_x_rms_only(&self, layer: usize, slot_idx: usize) -> Result<Vec<f32>, String> {
        let ent = &self.entries[layer][slot_idx];
        let mut f = File::open(&self.path).map_err(|e| format!("open flux x_rms: {e}"))?;
        f.seek(SeekFrom::Start(ent.file_offset + 8))
            .map_err(|e| format!("seek flux x_rms: {e}"))?;
        let mut raw = vec![0u8; ent.dim * 4];
        f.read_exact(&mut raw).map_err(|e| format!("read x_rms: {e}"))?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

fn load_bf16_tensor_f32(path: &Path, st: &SafeTensorsFile, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let meta = st
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let raw = read_tensor_bytes(path, st, name)?;
    let vals = match meta.dtype.as_str() {
        "BF16" => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F32" => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => return Err(format!("unsupported dtype {other} for {name}")),
    };
    Ok((meta.shape.clone(), vals))
}

fn compute_tensor_stats(w: &[f32], cols: usize) -> (f64, f64, f64) {
    let n = w.len().max(1);
    let mut sum2 = 0.0f64;
    let mut max_abs = 0.0f64;
    for &v in w {
        let a = (v as f64).abs();
        sum2 += a * a;
        if a > max_abs {
            max_abs = a;
        }
    }
    let rms = (sum2 / (n as f64)).sqrt().max(1.0e-8);
    let crest = (max_abs / rms).ln_1p();

    // Sample column max spread (measures channel dynamic-range anisotropy)
    let rows = n / cols.max(1);
    let step_r = (rows / 64).max(1);
    let mut col_max = vec![1.0e-8f64; cols];
    let mut r = 0;
    while r < rows {
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let a = (row[c] as f64).abs();
            if a > col_max[c] {
                col_max[c] = a;
            }
        }
        r += step_r;
    }
    let mut c_sum = 0.0;
    let mut c_max = 0.0f64;
    for &v in &col_max {
        c_sum += v;
        if v > c_max {
            c_max = v;
        }
    }
    let col_spread = (c_max / (c_sum / (cols.max(1) as f64)).max(1.0e-8)).ln_1p();
    (rms, crest, col_spread)
}

#[derive(Clone)]
struct QuantizedTensorRecord {
    name: String,
    rows: usize,
    cols: usize,
    bits: u8,
    scales_f16: Vec<u16>,
    zeros_f16: Vec<u16>,
    packed_codes: Vec<u8>,
}

impl QuantizedTensorRecord {
    fn payload_bytes(&self) -> usize {
        self.scales_f16.len() * 2 + self.zeros_f16.len() * 2 + self.packed_codes.len()
    }

    fn decode_f32(&self) -> Vec<f32> {
        let n = self.rows * self.cols;
        let mut out = vec![0.0f32; n];
        let groups_per_row = self.cols / GROUP_SIZE;
        let mut g_idx = 0usize;
        if self.bits == 2 {
            let bytes_per_group = GROUP_SIZE / 4; // 16 bytes
            for r in 0..self.rows {
                let row_out = &mut out[r * self.cols..(r + 1) * self.cols];
                for gb in 0..groups_per_row {
                    let s = f16_to_f32(self.scales_f16[g_idx]);
                    let z = f16_to_f32(self.zeros_f16[g_idx]);
                    let c_base = g_idx * bytes_per_group;
                    let dst = &mut row_out[gb * GROUP_SIZE..(gb + 1) * GROUP_SIZE];
                    for bi in 0..bytes_per_group {
                        let byte = self.packed_codes[c_base + bi];
                        dst[bi * 4] = ((byte & 0x03) as f32) * s + z;
                        dst[bi * 4 + 1] = (((byte >> 2) & 0x03) as f32) * s + z;
                        dst[bi * 4 + 2] = (((byte >> 4) & 0x03) as f32) * s + z;
                        dst[bi * 4 + 3] = (((byte >> 6) & 0x03) as f32) * s + z;
                    }
                    g_idx += 1;
                }
            }
        } else {
            let bytes_per_group = GROUP_SIZE / 2; // 32 bytes
            for r in 0..self.rows {
                let row_out = &mut out[r * self.cols..(r + 1) * self.cols];
                for gb in 0..groups_per_row {
                    let s = f16_to_f32(self.scales_f16[g_idx]);
                    let z = f16_to_f32(self.zeros_f16[g_idx]);
                    let c_base = g_idx * bytes_per_group;
                    let dst = &mut row_out[gb * GROUP_SIZE..(gb + 1) * GROUP_SIZE];
                    for bi in 0..bytes_per_group {
                        let byte = self.packed_codes[c_base + bi];
                        dst[bi * 2] = ((byte & 0x0f) as f32) * s + z;
                        dst[bi * 2 + 1] = (((byte >> 4) & 0x0f) as f32) * s + z;
                    }
                    g_idx += 1;
                }
            }
        }
        out
    }
}

#[inline]
fn pack_group_codes(q: &[u8; GROUP_SIZE], bits: u8, dst: &mut [u8]) {
    if bits == 2 {
        for bi in 0..(GROUP_SIZE / 4) {
            dst[bi] = (q[bi * 4] & 3)
                | ((q[bi * 4 + 1] & 3) << 2)
                | ((q[bi * 4 + 2] & 3) << 4)
                | ((q[bi * 4 + 3] & 3) << 6);
        }
    } else {
        for bi in 0..(GROUP_SIZE / 2) {
            dst[bi] = (q[bi * 2] & 0x0f) | ((q[bi * 2 + 1] & 0x0f) << 4);
        }
    }
}

/// RTN & L2Opt per-group quantizer (`g = 64`), multi-threaded across rows.
fn quantize_matrix_datafree_simple(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
    use_l2_clip: bool,
) -> QuantizedTensorRecord {
    let groups_per_row = cols / GROUP_SIZE;
    let total_groups = rows * groups_per_row;
    let bytes_per_group = if bits == 2 { GROUP_SIZE / 4 } else { GROUP_SIZE / 2 };
    let qmax = ((1u32 << bits) - 1) as f32;
    let qmax_i = ((1u32 << bits) - 1) as i32;

    let mut scales_f16 = vec![0u16; total_groups];
    let mut zeros_f16 = vec![0u16; total_groups];
    let mut packed_codes = vec![0u8; total_groups * bytes_per_group];

    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(24).min(rows.max(1));
    let chunk_rows = rows.div_ceil(n_threads);

    thread::scope(|sc| {
        let mut s_rem = scales_f16.as_mut_slice();
        let mut z_rem = zeros_f16.as_mut_slice();
        let mut c_rem = packed_codes.as_mut_slice();

        for t in 0..n_threads {
            let r0 = t * chunk_rows;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(rows);
            let count_r = r1 - r0;
            let count_g = count_r * groups_per_row;
            let (s_sl, s_next) = s_rem.split_at_mut(count_g);
            let (z_sl, z_next) = z_rem.split_at_mut(count_g);
            let (c_sl, c_next) = c_rem.split_at_mut(count_g * bytes_per_group);
            s_rem = s_next;
            z_rem = z_next;
            c_rem = c_next;

            let w_sl = &w[r0 * cols..r1 * cols];
            sc.spawn(move || {
                let mut q_buf = [0u8; GROUP_SIZE];
                for r in 0..count_r {
                    let row = &w_sl[r * cols..(r + 1) * cols];
                    for gb in 0..groups_per_row {
                        let g_local = r * groups_per_row + gb;
                        let blk = &row[gb * GROUP_SIZE..(gb + 1) * GROUP_SIZE];
                        let mut wmin = f32::INFINITY;
                        let mut wmax = f32::NEG_INFINITY;
                        for &v in blk {
                            if v < wmin { wmin = v; }
                            if v > wmax { wmax = v; }
                        }
                        if !use_l2_clip {
                            let s_raw = ((wmax - wmin) / qmax).max(1.0e-7);
                            let sh_u16 = f32_to_f16(s_raw);
                            let zh_u16 = f32_to_f16(wmin);
                            let sh = f16_to_f32(sh_u16).max(1.0e-7);
                            let zh = f16_to_f32(zh_u16);
                            let inv_s = 1.0 / sh;
                            for j in 0..GROUP_SIZE {
                                q_buf[j] = ((blk[j] - zh) * inv_s).round().clamp(0.0, qmax) as u8;
                            }
                            s_sl[g_local] = sh_u16;
                            z_sl[g_local] = zh_u16;
                            pack_group_codes(
                                &q_buf,
                                bits,
                                &mut c_sl[g_local * bytes_per_group..(g_local + 1) * bytes_per_group],
                            );
                        } else {
                            let mid = 0.5 * (wmin + wmax);
                            let half = 0.5 * (wmax - wmin);
                            let mut best_err = f32::INFINITY;
                            let mut best_s = 0u16;
                            let mut best_z = 0u16;
                            let mut best_q = [0u8; GROUP_SIZE];
                            for step in 0..13 {
                                let p = 1.0 - (step as f32) * 0.04;
                                let lo = mid - p * half;
                                let hi = mid + p * half;
                                let s_raw = ((hi - lo) / qmax).max(1.0e-7);
                                let sh_u16 = f32_to_f16(s_raw);
                                let zh_u16 = f32_to_f16(lo);
                                let sh = f16_to_f32(sh_u16).max(1.0e-7);
                                let zh = f16_to_f32(zh_u16);
                                let inv_s = 1.0 / sh;
                                let mut err = 0.0f32;
                                for j in 0..GROUP_SIZE {
                                    let qi = ((blk[j] - zh) * inv_s).round().clamp(0.0, qmax) as i32;
                                    let q_cl = qi.clamp(0, qmax_i) as u8;
                                    q_buf[j] = q_cl;
                                    let d = (q_cl as f32) * sh + zh - blk[j];
                                    err += d * d;
                                }
                                if err < best_err {
                                    best_err = err;
                                    best_s = sh_u16;
                                    best_z = zh_u16;
                                    best_q = q_buf;
                                }
                            }
                            s_sl[g_local] = best_s;
                            z_sl[g_local] = best_z;
                            pack_group_codes(
                                &best_q,
                                bits,
                                &mut c_sl[g_local * bytes_per_group..(g_local + 1) * bytes_per_group],
                            );
                        }
                    }
                }
            });
        }
    });

    QuantizedTensorRecord {
        name: name.to_string(),
        rows,
        cols,
        bits,
        scales_f16,
        zeros_f16,
        packed_codes,
    }
}

#[derive(Clone, Copy)]
struct SiteThermoParams {
    anneal_t0: f32,
    cooling_rho: f32,
    schur_cond: f32,
    clip_beta: f32,
    chaos_ag_log: f32,
    chaos_ag_ch: f32,
    chaos_phase_log: f32,
    chaos_phase_ch: f32,
    use_anneal: bool,
    use_potts_opt: bool,
    site_id: usize,
    seed: u64,
}

/// Exact `64x64` upper-triangular solve: `L_{bb}^T * x = rhs`, where `l_bb` is row-major lower-triangular.
#[inline]
fn solve_lt_64(l_bb: &[[f32; GROUP_SIZE]; GROUP_SIZE], rhs: &[f32; GROUP_SIZE]) -> [f32; GROUP_SIZE] {
    let mut x = [0.0f32; GROUP_SIZE];
    for c in (0..GROUP_SIZE).rev() {
        let mut s = rhs[c];
        for k in (c + 1)..GROUP_SIZE {
            s -= l_bb[k][c] * x[k];
        }
        let diag = l_bb[c][c];
        x[c] = if diag.abs() > 1.0e-12 { s / diag } else { 0.0 };
    }
    x
}

/// Classic exact GPTQ Babai zero-temperature sequential rounding inside a `64`-weight block
/// given lower-triangular `L_{bb}` (`S_b = L_{bb} L_{bb}^T`).
#[inline]
fn quantize_block_gptq_classic(
    w_eff: &[f32; GROUP_SIZE],
    l_bb: &[[f32; GROUP_SIZE]; GROUP_SIZE],
    bits: u8,
) -> (u16, u16, [u8; GROUP_SIZE], [f32; GROUP_SIZE]) {
    let qmax = ((1u32 << bits) - 1) as f32;
    let mut wmin = f32::INFINITY;
    let mut wmax = f32::NEG_INFINITY;
    for &v in w_eff {
        if v < wmin { wmin = v; }
        if v > wmax { wmax = v; }
    }
    // Standard L2-optimal clipped grid initialization on w_eff
    let mid = 0.5 * (wmin + wmax);
    let half = 0.5 * (wmax - wmin);
    let mut best_l2 = f32::INFINITY;
    let mut best_s = f32_to_f16(((wmax - wmin) / qmax).max(1.0e-7));
    let mut best_z = f32_to_f16(wmin);
    for step in 0..10 {
        let p = 1.0 - (step as f32) * 0.05;
        let lo = mid - p * half;
        let hi = mid + p * half;
        let sh_u = f32_to_f16(((hi - lo) / qmax).max(1.0e-7));
        let zh_u = f32_to_f16(lo);
        let sh = f16_to_f32(sh_u).max(1.0e-7);
        let zh = f16_to_f32(zh_u);
        let inv_s = 1.0 / sh;
        let mut err = 0.0f32;
        for j in 0..GROUP_SIZE {
            let q = ((w_eff[j] - zh) * inv_s).round().clamp(0.0, qmax);
            let d = q * sh + zh - w_eff[j];
            err += d * d;
        }
        if err < best_l2 {
            best_l2 = err;
            best_s = sh_u;
            best_z = zh_u;
        }
    }
    let sh = f16_to_f32(best_s).max(1.0e-7);
    let zh = f16_to_f32(best_z);
    let inv_s = 1.0 / sh;

    // Exact sequential Babai/GPTQ rounding from c = 63 down to 0
    let mut q = [0u8; GROUP_SIZE];
    let mut w_hat = [0.0f32; GROUP_SIZE];
    let mut e_loc = [0.0f32; GROUP_SIZE];
    for c in (0..GROUP_SIZE).rev() {
        let mut corr = 0.0f32;
        for k in (c + 1)..GROUP_SIZE {
            corr += l_bb[k][c] * e_loc[k];
        }
        let diag = l_bb[c][c];
        let target = if diag.abs() > 1.0e-12 {
            w_eff[c] - corr / diag
        } else {
            w_eff[c]
        };
        let qc = ((target - zh) * inv_s).round().clamp(0.0, qmax) as u8;
        let wh = (qc as f32) * sh + zh;
        q[c] = qc;
        w_hat[c] = wh;
        e_loc[c] = wh - w_eff[c];
    }
    (best_s, best_z, q, w_hat)
}

/// Full-Model Thermostate V2 Hot -> Cold Potts Spin-Glass Annealing inside a `64`-weight block
/// under exact Schur-reduced Hamiltonian `S_b = L_{bb} L_{bb}^T`, with exact `f64` saddle-point
/// `(scale, zero)` re-equilibration, zero-Hamiltonian-distortion chaotic micro-tempering during Hot
/// sweeps, and full converged `T = 0` Cold quenching across a matched 2-cycle budget.
#[allow(clippy::too_many_arguments)]
fn quantize_block_thermostate_potts(
    w_eff: &[f32; GROUP_SIZE],
    l_bb: &[[f32; GROUP_SIZE]; GROUP_SIZE],
    s_b: &[[f32; GROUP_SIZE]; GROUP_SIZE],
    s1: &[f32; GROUP_SIZE],
    a22: f32,
    mean_diag_s: f32,
    bits: u8,
    params: &SiteThermoParams,
    row_id: usize,
    block_id: usize,
) -> (u16, u16, [u8; GROUP_SIZE], [f32; GROUP_SIZE]) {
    let qmax_u = (1usize << bits) - 1;
    let qmax = qmax_u as f32;

    // Precompute exact f64 Sw = S_b * w_eff, b2 = sum(Sw), wSw = dot(w_eff, Sw), s1_f64, a22_f64
    let mut sw = [0.0f32; GROUP_SIZE];
    let mut sw_f64 = [0.0f64; GROUP_SIZE];
    let mut s1_f64 = [0.0f64; GROUP_SIZE];
    let mut b2_f64 = 0.0f64;
    let mut w_sw_f64 = 0.0f64;
    let mut a22_f64 = 0.0f64;
    for i in 0..GROUP_SIZE {
        let mut acc = 0.0f64;
        let row_s = &s_b[i];
        for j in 0..GROUP_SIZE {
            acc += (row_s[j] as f64) * (w_eff[j] as f64);
        }
        sw_f64[i] = acc;
        sw[i] = acc as f32;
        s1_f64[i] = s1[i] as f64;
        b2_f64 += acc;
        w_sw_f64 += (w_eff[i] as f64) * acc;
        a22_f64 += s1_f64[i];
    }
    let _ = a22;

    // Start from clip_beta-modulated Babai/GPTQ initial crystal state
    let mut wmin = f32::INFINITY;
    let mut wmax = f32::NEG_INFINITY;
    for &v in w_eff {
        if v < wmin { wmin = v; }
        if v > wmax { wmax = v; }
    }
    let mid = 0.5 * (wmin + wmax);
    let half = 0.5 * (wmax - wmin) * params.clip_beta;
    let lo0 = mid - half;
    let hi0 = mid + half;
    let mut s_u16 = f32_to_f16(((hi0 - lo0) / qmax).max(1.0e-7));
    let mut z_u16 = f32_to_f16(lo0);
    let mut sh = f16_to_f32(s_u16).max(1.0e-7);
    let mut zh = f16_to_f32(z_u16);
    let inv_s0 = 1.0 / sh;

    let mut q = [0u8; GROUP_SIZE];
    let mut e_loc = [0.0f32; GROUP_SIZE];
    for c in (0..GROUP_SIZE).rev() {
        let mut corr = 0.0f32;
        for k in (c + 1)..GROUP_SIZE {
            corr += l_bb[k][c] * e_loc[k];
        }
        let diag = l_bb[c][c];
        let target = if diag.abs() > 1.0e-12 {
            w_eff[c] - corr / diag
        } else {
            w_eff[c]
        };
        let qc = ((target - zh) * inv_s0).round().clamp(0.0, qmax) as u8;
        q[c] = qc;
        e_loc[c] = (qc as f32) * sh + zh - w_eff[c];
    }

    // Compute initial exact f64 Sq = S_b * q
    let mut sq = [0.0f64; GROUP_SIZE];
    for i in 0..GROUP_SIZE {
        let mut acc = 0.0f64;
        let row_s = &s_b[i];
        for j in 0..GROUP_SIZE {
            acc += (row_s[j] as f64) * (q[j] as f64);
        }
        sq[i] = acc;
    }

    // Exact f64 S_b-weighted 2x2 saddle-point fit for (scale, zero) & exact f64 Hamiltonian energy
    let fit_scale_zero = |q_arr: &[u8; GROUP_SIZE], sq_arr: &[f64; GROUP_SIZE], cur_s: u16, cur_z: u16| -> (u16, u16, f64) {
        let mut a11 = 0.0f64;
        let mut a12 = 0.0f64;
        let mut b1 = 0.0f64;
        for j in 0..GROUP_SIZE {
            let qf = q_arr[j] as f64;
            a11 += qf * sq_arr[j];
            a12 += qf * s1_f64[j];
            b1 += qf * sw_f64[j];
        }
        let det = a11 * a22_f64 - a12 * a12;
        let (cand_s_u, cand_z_u) = if det > 1.0e-14 * (a11 * a22_f64).max(1.0e-20) {
            let s_opt = (a22_f64 * b1 - a12 * b2_f64) / det;
            let z_opt = (a11 * b2_f64 - a12 * b1) / det;
            if s_opt.is_finite() && z_opt.is_finite() && s_opt > 1.0e-7 && s_opt < 64.0 {
                (f32_to_f16(s_opt as f32), f32_to_f16(z_opt as f32))
            } else {
                (cur_s, cur_z)
            }
        } else {
            (cur_s, cur_z)
        };
        let cs = f16_to_f32(cand_s_u).max(1.0e-7) as f64;
        let cz = f16_to_f32(cand_z_u) as f64;
        let e = 0.5
            * (cs * cs * a11
                + 2.0 * cs * cz * a12
                + cz * cz * a22_f64
                - 2.0 * cs * b1
                - 2.0 * cz * b2_f64
                + w_sw_f64);
        (cand_s_u, cand_z_u, e)
    };

    let (init_su, init_zu, init_e) = fit_scale_zero(&q, &sq, s_u16, z_u16);
    s_u16 = init_su;
    z_u16 = init_zu;
    sh = f16_to_f32(s_u16).max(1.0e-7);
    zh = f16_to_f32(z_u16);

    let mut best_e = init_e;
    let mut best_s = s_u16;
    let mut best_z = z_u16;
    let mut best_q = q;

    let mut rng = params.seed
        ^ ((params.site_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((block_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ ((row_id as u64).wrapping_mul(0x94d0_49bb_1331_11eb));

    let n_cycles: usize = if params.use_anneal { 2 } else { 1 };
    let hot_sweeps: usize = if params.use_anneal { 3 } else { 0 };
    let max_cold_sweeps: usize = 6;
    let total_sweeps = hot_sweeps + max_cold_sweeps;

    let amp_log = (params.chaos_ag_log * 0.95).clamp(0.0, 0.32);
    let amp_ch = (params.chaos_ag_ch * 0.95).clamp(0.0, 0.32);
    let use_log = params.use_anneal && amp_log > 0.0;
    let use_ch = params.use_anneal && amp_ch > 0.0;

    // Deterministic chaotic phases seeded from the field's site phases + local (row, block) coordinates
    const TAU_F64: f64 = 6.283_185_307_179_586_476_93;
    let mut x_log = if use_log {
        let f = (params.chaos_phase_log as f64)
            + (row_id as f64) * 0.618_033_988_749_894_8
            + (block_id as f64) * 0.314_159_265_358_979_3;
        (0.05 + 0.90 * (f - f.floor())).clamp(0.05, 0.95)
    } else {
        0.5
    };
    let mut p_ch = if use_ch {
        ((params.chaos_phase_ch as f64) * 0.73 + (row_id as f64) * 0.731 + (block_id as f64) * 1.913)
            .rem_euclid(TAU_F64)
    } else {
        0.0
    };
    let mut th_ch = if use_ch {
        ((params.chaos_phase_ch as f64) + (row_id as f64) * 1.171 + (block_id as f64) * 0.531)
            .rem_euclid(TAU_F64)
    } else {
        0.0
    };

    let mut probs = [0.0f32; 16];
    let mut order_buf = [0usize; GROUP_SIZE];

    for cyc in 0..n_cycles {
        // On second cycle restart from the best T=0 quenched crystal basin seen in cycle 0
        if cyc == 1 {
            q = best_q;
            s_u16 = best_s;
            z_u16 = best_z;
            sh = f16_to_f32(s_u16).max(1.0e-7);
            zh = f16_to_f32(z_u16);
            for i in 0..GROUP_SIZE {
                let mut acc = 0.0f64;
                let row_s = &s_b[i];
                for j in 0..GROUP_SIZE {
                    acc += (row_s[j] as f64) * (q[j] as f64);
                }
                sq[i] = acc;
            }
        }

        // Cycle 0 ALWAYS locks a clean thermal Hot->Cold crystal;
        // Cycle 1 performs chaotic micro-tempering barrier escape with strict survivor protection!
        let use_log_cyc = use_log && cyc == 1;
        let use_ch_cyc = use_ch && cyc == 1;

        let cyc_scale: f32 = if cyc == 0 { 1.0 } else { 0.85 };

        // IMPORTANT: NO unquenched Hot-snapshot reset between Hot and Cold sweeps!
        // Every explored Hot basin cools continuously down to its true T=0 minimum.
        for sweep in 0..total_sweeps {
            let is_cold = sweep >= hot_sweeps;
            let e_scale = (mean_diag_s * sh * sh).max(1.0e-12);
            let temp = if is_cold {
                0.0f32
            } else {
                (params.anneal_t0 * params.cooling_rho.powi(sweep as i32) * cyc_scale * e_scale)
                    .max(1.0e-12)
            };

            if use_ch_cyc && !is_cold {
                // Super-critical Chirikov symplectic map (K = 1.80) picks an exact coprime bijection over 0..64
                p_ch = (p_ch + 1.80 * th_ch.sin()).rem_euclid(TAU_F64);
                th_ch = (th_ch + p_ch).rem_euclid(TAU_F64);
                let stride = ((th_ch.abs() * 10.0) as usize * 2 + 1) & 63;
                let offset = ((p_ch.abs() * 10.0) as usize) & 63;
                for k in 0..GROUP_SIZE {
                    order_buf[k] = (offset + k * stride) & 63;
                }
            } else if (sweep & 1) == 0 {
                for k in 0..GROUP_SIZE {
                    order_buf[k] = k;
                }
            } else {
                for k in 0..GROUP_SIZE {
                    order_buf[k] = GROUP_SIZE - 1 - k;
                }
            }

            let mut any_flip = false;
            for step_a in 0..GROUP_SIZE {
                let a = order_buf[step_a];
                let old_q = q[a] as usize;
                let g_a = ((sh as f64) * sq[a] + (zh as f64) * s1_f64[a] - sw_f64[a]) as f32;
                let s_aa = s_b[a][a];

                let new_q = if is_cold {
                    // Exact continuous optimum delta_q = -g_a / (s_aa * sh)
                    if s_aa > 1.0e-14 {
                        ((old_q as f32) - g_a / (s_aa * sh)).round().clamp(0.0, qmax) as usize
                    } else {
                        old_q
                    }
                } else {
                    // Zero-Hamiltonian-distortion chaotic micro-tempering: exact E(q) energy differences
                    let mut delta_t = 0.0f32;
                    if use_log_cyc {
                        x_log = (3.99 * x_log * (1.0 - x_log)).clamp(1.0e-6, 1.0 - 1.0e-6);
                        delta_t += amp_log * (2.0 * (x_log as f32) - 1.0);
                    }
                    if use_ch_cyc {
                        delta_t += amp_ch * (th_ch + (a as f64) * p_ch).cos() as f32;
                    }
                    let t_loc = (temp * (1.0 + delta_t).clamp(0.45, 1.55)).max(1.0e-12);
                    let inv_t = 1.0 / t_loc;

                    let mut min_de = f32::INFINITY;
                    let mut des = [0.0f32; 16];
                    for k in 0..=qmax_u {
                        let dk = ((k as i32) - (old_q as i32)) as f32 * sh;
                        let de = dk * g_a + 0.5 * s_aa * dk * dk;
                        des[k] = de;
                        if de < min_de {
                            min_de = de;
                        }
                    }
                    let mut p_sum = 0.0f32;
                    for k in 0..=qmax_u {
                        let x = -((des[k] - min_de) * inv_t).min(40.0);
                        let w = x.exp();
                        probs[k] = w;
                        p_sum += w;
                    }
                    let u = u64_to_unit_f32(splitmix64(&mut rng)) * p_sum;
                    let mut acc = 0.0f32;
                    let mut picked = qmax_u;
                    for k in 0..=qmax_u {
                        acc += probs[k];
                        if u <= acc {
                            picked = k;
                            break;
                        }
                    }
                    picked
                };

                if new_q != old_q {
                    any_flip = true;
                    let dq_f64 = ((new_q as i32) - (old_q as i32)) as f64;
                    q[a] = new_q as u8;
                    let row_a = &s_b[a];
                    for j in 0..GROUP_SIZE {
                        sq[j] += dq_f64 * (row_a[j] as f64);
                    }
                }
            }

            // Exact closed-form f64 S_b-weighted saddle-point re-equilibration of (scale, zero)
            let (ns, nz, ne) = fit_scale_zero(&q, &sq, s_u16, z_u16);
            s_u16 = ns;
            z_u16 = nz;
            sh = f16_to_f32(s_u16).max(1.0e-7);
            zh = f16_to_f32(z_u16);
            if ne < best_e {
                best_e = ne;
                best_s = s_u16;
                best_z = z_u16;
                best_q = q;
            }
            if is_cold && !any_flip {
                break;
            }
        }
    }

    let final_s = f16_to_f32(best_s).max(1.0e-7);
    let final_z = f16_to_f32(best_z);
    let mut w_hat = [0.0f32; GROUP_SIZE];
    for j in 0..GROUP_SIZE {
        w_hat[j] = (best_q[j] as f32) * final_s + final_z;
    }
    (best_s, best_z, best_q, w_hat)
}

/// Coupled full-row block-Schur + intra-block Potts/GPTQ matrix quantizer, multi-threaded across rows.
fn quantize_matrix_coupled(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
    flux: &FluxSlot,
    gauge_scale_orig: Option<&[f32]>, // s[c] such that W_scaled[:,c] = W[:,c] * s[c] and L_scaled[i,j] = L[i,j] / s_perm[i]
    params: SiteThermoParams,
) -> QuantizedTensorRecord {
    let n_blocks = cols / GROUP_SIZE;
    let total_groups = rows * n_blocks;
    let bytes_per_group = if bits == 2 { GROUP_SIZE / 4 } else { GROUP_SIZE / 2 };

    // Build permuted inverse gauge vector `inv_s_perm[i] = 1.0 / s[orig_col(i)]`
    let mut inv_s_perm = vec![1.0f32; cols];
    if let Some(gs) = gauge_scale_orig {
        for (pb, &orig_b) in flux.block_perm.iter().enumerate() {
            for j in 0..GROUP_SIZE {
                let s_val = gs[orig_b * GROUP_SIZE + j].max(1.0e-6);
                inv_s_perm[pb * GROUP_SIZE + j] = 1.0 / s_val;
            }
        }
    }

    // Precompute all B diagonal 64x64 blocks L_{bb}, S_b = L_{bb} L_{bb}^T, S1 = S_b * 1, a22, mean_diag_s
    let mut l_blocks: Vec<[[f32; GROUP_SIZE]; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut s_blocks: Vec<[[f32; GROUP_SIZE]; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut s1_blocks: Vec<[f32; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut a22_blocks: Vec<f32> = Vec::with_capacity(n_blocks);
    let mut mdiag_blocks: Vec<f32> = Vec::with_capacity(n_blocks);

    for b in 0..n_blocks {
        let base = b * GROUP_SIZE;
        let mut l_bb = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            let row_i = base + i;
            let sc_i = inv_s_perm[row_i];
            let off = FluxSlot::row_offset(row_i) + base;
            for j in 0..=i {
                l_bb[i][j] = flux.l_lower[off + j] * sc_i;
            }
        }
        // S_b = L_{bb} * L_{bb}^T (exact symmetric PSD)
        let mut s_b = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..=i {
                let mut acc = 0.0f32;
                let kmax = i.min(j);
                for k in 0..=kmax {
                    acc += l_bb[i][k] * l_bb[j][k];
                }
                s_b[i][j] = acc;
                s_b[j][i] = acc;
            }
        }
        let mut s1 = [0.0f32; GROUP_SIZE];
        let mut a22 = 0.0f32;
        let mut dsum = 0.0f32;
        for i in 0..GROUP_SIZE {
            let mut rs = 0.0f32;
            for j in 0..GROUP_SIZE {
                rs += s_b[i][j];
            }
            s1[i] = rs;
            a22 += rs;
            dsum += s_b[i][i];
        }
        l_blocks.push(l_bb);
        s_blocks.push(s_b);
        s1_blocks.push(s1);
        a22_blocks.push(a22);
        mdiag_blocks.push(dsum / (GROUP_SIZE as f32));
    }

    let mut scales_f16 = vec![0u16; total_groups];
    let mut zeros_f16 = vec![0u16; total_groups];
    let mut packed_codes = vec![0u8; total_groups * bytes_per_group];

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(24)
        .min(rows.max(1));
    let chunk_rows = rows.div_ceil(n_threads);

    let l_blocks_ref = &l_blocks;
    let s_blocks_ref = &s_blocks;
    let s1_blocks_ref = &s1_blocks;
    let a22_blocks_ref = &a22_blocks;
    let mdiag_blocks_ref = &mdiag_blocks;
    let inv_s_perm_ref = &inv_s_perm;

    thread::scope(|sc| {
        let mut s_rem = scales_f16.as_mut_slice();
        let mut z_rem = zeros_f16.as_mut_slice();
        let mut c_rem = packed_codes.as_mut_slice();

        for t in 0..n_threads {
            let r0 = t * chunk_rows;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + chunk_rows).min(rows);
            let count_r = r1 - r0;
            let count_g = count_r * n_blocks;
            let (s_sl, s_next) = s_rem.split_at_mut(count_g);
            let (z_sl, z_next) = z_rem.split_at_mut(count_g);
            let (c_sl, c_next) = c_rem.split_at_mut(count_g * bytes_per_group);
            s_rem = s_next;
            z_rem = z_next;
            c_rem = c_next;

            let w_sl = &w[r0 * cols..r1 * cols];
            sc.spawn(move || {
                // Per-thread scratch for row-wise cross-block heat accumulator u[0..cols]
                let mut u_acc = vec![0.0f32; cols];
                let mut w_orig_blk = [0.0f32; GROUP_SIZE];
                let mut w_eff_blk = [0.0f32; GROUP_SIZE];
                let mut e_blk = [0.0f32; GROUP_SIZE];

                for r in 0..count_r {
                    let row_global = r0 + r;
                    let row_w = &w_sl[r * cols..(r + 1) * cols];
                    u_acc.fill(0.0);

                    // Sweep blocks from B-1 (highest energy) down to 0
                    for pb in (0..n_blocks).rev() {
                        let orig_b = flux.block_perm[pb];
                        let orig_col = orig_b * GROUP_SIZE;
                        let p_col = pb * GROUP_SIZE;

                        for j in 0..GROUP_SIZE {
                            w_orig_blk[j] = row_w[orig_col + j];
                        }

                        // Exact triangular solve L_{bb}^T * delta_b = u_b
                        let u_blk: &[f32; GROUP_SIZE] = u_acc[p_col..p_col + GROUP_SIZE]
                            .try_into()
                            .unwrap();
                        let delta_b = solve_lt_64(&l_blocks_ref[pb], u_blk);
                        let cond = params.schur_cond;
                        for j in 0..GROUP_SIZE {
                            w_eff_blk[j] = w_orig_blk[j] - cond * delta_b[j];
                        }

                        let (su, zu, qb, w_hat) = if params.use_potts_opt {
                            quantize_block_thermostate_potts(
                                &w_eff_blk,
                                &l_blocks_ref[pb],
                                &s_blocks_ref[pb],
                                &s1_blocks_ref[pb],
                                a22_blocks_ref[pb],
                                mdiag_blocks_ref[pb],
                                bits,
                                &params,
                                row_global,
                                orig_b,
                            )
                        } else {
                            quantize_block_gptq_classic(&w_eff_blk, &l_blocks_ref[pb], bits)
                        };

                        // Store quantized group into its ORIGINAL contiguous column slot `orig_b`
                        let g_local = r * n_blocks + orig_b;
                        s_sl[g_local] = su;
                        z_sl[g_local] = zu;
                        pack_group_codes(
                            &qb,
                            bits,
                            &mut c_sl[g_local * bytes_per_group..(g_local + 1) * bytes_per_group],
                        );

                        // Conduct exact residual quantization heat `e_b = w_hat - w_orig` to blocks a < pb:
                        // u[0..p_col] += L[p_col..p_col+64, 0..p_col]^T * e_b
                        if pb > 0 {
                            for j in 0..GROUP_SIZE {
                                e_blk[j] = (w_hat[j] - w_orig_blk[j]) * inv_s_perm_ref[p_col + j];
                            }
                            for j in 0..GROUP_SIZE {
                                let ej = e_blk[j];
                                if ej == 0.0 {
                                    continue;
                                }
                                let row_idx = p_col + j;
                                let l_row = &flux.l_lower[FluxSlot::row_offset(row_idx)..FluxSlot::row_offset(row_idx) + p_col];
                                for c in 0..p_col {
                                    u_acc[c] += l_row[c] * ej;
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    QuantizedTensorRecord {
        name: name.to_string(),
        rows,
        cols,
        bits,
        scales_f16,
        zeros_f16,
        packed_codes,
    }
}

/// 100% Data-Free Full-Model Thermostate block-64 Potts annealing using intrinsic weight-Gram
/// coupling (`S_b = diag(w_col_energy)` + neighbor cosine correlation, ZERO calibration text!).
fn quantize_matrix_datafree_thermostate(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    bits: u8,
    params: SiteThermoParams,
) -> QuantizedTensorRecord {
    let n_blocks = cols / GROUP_SIZE;
    let total_groups = rows * n_blocks;
    let bytes_per_group = if bits == 2 { GROUP_SIZE / 4 } else { GROUP_SIZE / 2 };

    // Build intrinsic block-64 weight-column covariance S_b = (1/rows) W_b^T W_b (pure weights, zero text!)
    let mut l_blocks: Vec<[[f32; GROUP_SIZE]; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut s_blocks: Vec<[[f32; GROUP_SIZE]; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut s1_blocks: Vec<[f32; GROUP_SIZE]> = Vec::with_capacity(n_blocks);
    let mut a22_blocks: Vec<f32> = Vec::with_capacity(n_blocks);
    let mut mdiag_blocks: Vec<f32> = Vec::with_capacity(n_blocks);

    let step_r = (rows / 256).max(1);
    let sampled_rows = rows.div_ceil(step_r) as f32;
    for b in 0..n_blocks {
        let c0 = b * GROUP_SIZE;
        let mut s_b = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        let mut r = 0;
        while r < rows {
            let blk = &w[r * cols + c0..r * cols + c0 + GROUP_SIZE];
            for i in 0..GROUP_SIZE {
                let vi = blk[i];
                for j in 0..=i {
                    s_b[i][j] += vi * blk[j];
                }
            }
            r += step_r;
        }
        let mut dsum = 0.0f32;
        for i in 0..GROUP_SIZE {
            for j in 0..=i {
                let v = s_b[i][j] / sampled_rows;
                s_b[i][j] = v;
                s_b[j][i] = v;
            }
            dsum += s_b[i][i];
        }
        let mdiag = (dsum / (GROUP_SIZE as f32)).max(1.0e-8);
        // Strong isotropic stabilization for data-free intrinsic weight Gram
        for i in 0..GROUP_SIZE {
            for j in 0..GROUP_SIZE {
                if i == j {
                    s_b[i][j] = 0.35 * s_b[i][j] + 0.65 * mdiag;
                } else {
                    s_b[i][j] *= 0.35;
                }
            }
        }
        // Cholesky of 64x64 S_b
        let mut l_bb = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..=i {
                let mut sum = s_b[i][j];
                for k in 0..j {
                    sum -= l_bb[i][k] * l_bb[j][k];
                }
                if i == j {
                    l_bb[i][j] = sum.max(1.0e-10).sqrt();
                } else {
                    l_bb[i][j] = sum / l_bb[j][j].max(1.0e-10);
                }
            }
        }
        let mut s1 = [0.0f32; GROUP_SIZE];
        let mut a22 = 0.0f32;
        let mut ds = 0.0f32;
        for i in 0..GROUP_SIZE {
            let mut rs = 0.0f32;
            for j in 0..GROUP_SIZE {
                rs += s_b[i][j];
            }
            s1[i] = rs;
            a22 += rs;
            ds += s_b[i][i];
        }
        l_blocks.push(l_bb);
        s_blocks.push(s_b);
        s1_blocks.push(s1);
        a22_blocks.push(a22);
        mdiag_blocks.push(ds / (GROUP_SIZE as f32));
    }

    let mut scales_f16 = vec![0u16; total_groups];
    let mut zeros_f16 = vec![0u16; total_groups];
    let mut packed_codes = vec![0u8; total_groups * bytes_per_group];
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(24).min(rows.max(1));
    let chunk_rows = rows.div_ceil(n_threads);

    let l_ref = &l_blocks;
    let s_ref = &s_blocks;
    let s1_ref = &s1_blocks;
    let a22_ref = &a22_blocks;
    let md_ref = &mdiag_blocks;

    thread::scope(|sc| {
        let mut s_rem = scales_f16.as_mut_slice();
        let mut z_rem = zeros_f16.as_mut_slice();
        let mut c_rem = packed_codes.as_mut_slice();
        for t in 0..n_threads {
            let r0 = t * chunk_rows;
            if r0 >= rows { break; }
            let r1 = (r0 + chunk_rows).min(rows);
            let count_r = r1 - r0;
            let count_g = count_r * n_blocks;
            let (s_sl, s_next) = s_rem.split_at_mut(count_g);
            let (z_sl, z_next) = z_rem.split_at_mut(count_g);
            let (c_sl, c_next) = c_rem.split_at_mut(count_g * bytes_per_group);
            s_rem = s_next;
            z_rem = z_next;
            c_rem = c_next;
            let w_sl = &w[r0 * cols..r1 * cols];
            sc.spawn(move || {
                let mut w_blk = [0.0f32; GROUP_SIZE];
                for r in 0..count_r {
                    let row_w = &w_sl[r * cols..(r + 1) * cols];
                    for b in 0..n_blocks {
                        w_blk.copy_from_slice(&row_w[b * GROUP_SIZE..(b + 1) * GROUP_SIZE]);
                        let (su, zu, qb, _wh) = quantize_block_thermostate_potts(
                            &w_blk,
                            &l_ref[b],
                            &s_ref[b],
                            &s1_ref[b],
                            a22_ref[b],
                            md_ref[b],
                            bits,
                            &params,
                            r0 + r,
                            b,
                        );
                        let g_local = r * n_blocks + b;
                        s_sl[g_local] = su;
                        z_sl[g_local] = zu;
                        pack_group_codes(
                            &qb,
                            bits,
                            &mut c_sl[g_local * bytes_per_group..(g_local + 1) * bytes_per_group],
                        );
                    }
                }
            });
        }
    });

    QuantizedTensorRecord {
        name: name.to_string(),
        rows,
        cols,
        bits,
        scales_f16,
        zeros_f16,
        packed_codes,
    }
}

fn compute_gauge_scale(
    x_amp: &[f32],
    w_col_max: &[f32],
    alpha: f32,
    lo: f32,
    hi: f32,
) -> Vec<f32> {
    let dim = x_amp.len();
    let mut s = vec![1.0f32; dim];
    let mut log_sum = 0.0f64;
    for c in 0..dim {
        let xa = x_amp[c].abs().max(1.0e-5);
        let wa = w_col_max[c].abs().max(1.0e-5);
        let val = xa.powf(alpha) / wa.powf(1.0 - alpha);
        s[c] = val;
        log_sum += (val as f64).ln();
    }
    let gmean = (log_sum / (dim.max(1) as f64)).exp() as f32;
    let inv_g = 1.0 / gmean.max(1.0e-6);
    for c in 0..dim {
        s[c] = (s[c] * inv_g).clamp(lo, hi);
    }
    s
}

fn compute_col_max_union(mats: &[(&[f32], usize, usize)]) -> Vec<f32> {
    let cols = mats[0].2;
    let mut out = vec![1.0e-6f32; cols];
    for &(w, rows, c_len) in mats {
        debug_assert_eq!(c_len, cols);
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let a = row[c].abs();
                if a > out[c] {
                    out[c] = a;
                }
            }
        }
    }
    out
}

fn scale_cols_inplace(w: &mut [f32], rows: usize, cols: usize, s: &[f32]) {
    for r in 0..rows {
        let row = &mut w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] *= s[c];
        }
    }
}

fn div_rows_inplace(w: &mut [f32], rows: usize, cols: usize, s: &[f32]) {
    for r in 0..rows {
        let inv = 1.0 / s[r].max(1.0e-6);
        let row = &mut w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            row[c] *= inv;
        }
    }
}

fn write_atq7_archive(
    out_path: &Path,
    arm: &ArmSpec,
    quant_records: &[QuantizedTensorRecord],
    modified_norms: &[(String, Vec<u16>)],
) -> Result<(u64, u64, String), String> {
    let file = File::create(out_path)
        .map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let mut hasher = Sha256::new();

    let mut write_hashed = |buf: &[u8]| -> Result<(), String> {
        hasher.update(buf);
        w.write_all(buf).map_err(|e| format!("write atq7: {e}"))
    };

    write_hashed(ATQ7_MAGIC)?;
    write_hashed(&1u32.to_le_bytes())?;
    write_hashed(&[arm.bits, GROUP_SIZE as u8])?;
    let flags: u16 = if arm.quant_embed { 1 } else { 0 };
    write_hashed(&flags.to_le_bytes())?;
    write_hashed(&(quant_records.len() as u32).to_le_bytes())?;
    write_hashed(&(modified_norms.len() as u32).to_le_bytes())?;
    let name_b = arm.name.as_bytes();
    write_hashed(&(name_b.len() as u32).to_le_bytes())?;
    write_hashed(name_b)?;

    let mut total_quant_payload: u64 = 0;
    for rec in quant_records {
        let nb = rec.name.as_bytes();
        write_hashed(&(nb.len() as u32).to_le_bytes())?;
        write_hashed(nb)?;
        write_hashed(&(rec.rows as u32).to_le_bytes())?;
        write_hashed(&(rec.cols as u32).to_le_bytes())?;

        let mut payload = Vec::with_capacity(rec.payload_bytes());
        for &s in &rec.scales_f16 {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        for &z in &rec.zeros_f16 {
            payload.extend_from_slice(&z.to_le_bytes());
        }
        payload.extend_from_slice(&rec.packed_codes);
        let crc = crc32_ieee(&payload);
        total_quant_payload += payload.len() as u64;
        write_hashed(&payload)?;
        write_hashed(&crc.to_le_bytes())?;
    }

    for (name, bf16_vals) in modified_norms {
        let nb = name.as_bytes();
        write_hashed(&(nb.len() as u32).to_le_bytes())?;
        write_hashed(nb)?;
        write_hashed(&(bf16_vals.len() as u32).to_le_bytes())?;
        let mut raw = Vec::with_capacity(bf16_vals.len() * 2);
        for &b in bf16_vals {
            raw.extend_from_slice(&b.to_le_bytes());
        }
        let crc = crc32_ieee(&raw);
        write_hashed(&raw)?;
        write_hashed(&crc.to_le_bytes())?;
    }

    w.flush().map_err(|e| format!("flush atq7: {e}"))?;
    let total_bytes = fs::metadata(out_path)
        .map_err(|e| format!("stat atq7: {e}"))?
        .len();
    let sha = format!("{:x}", hasher.finalize());
    Ok((total_bytes, total_quant_payload, sha))
}

/// Blindly verify `.atq7` archive CRC32s and decode into standard BF16 `model.safetensors`.
pub fn blind_verify_and_export_safetensors(
    atq7_path: &Path,
    orig_safetensors_path: &Path,
    out_safetensors_path: &Path,
) -> Result<(usize, u64, u64), String> {
    let mut f = File::open(atq7_path)
        .map_err(|e| format!("open atq7 {}: {e}", atq7_path.display()))?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).map_err(|e| format!("read magic: {e}"))?;
    if &magic != ATQ7_MAGIC {
        return Err("bad ATQ7 magic".to_string());
    }
    let read_u32 = |f: &mut File| -> Result<u32, String> {
        let mut b = [0u8; 4];
        f.read_exact(&mut b).map_err(|e| format!("read u32: {e}"))?;
        Ok(u32::from_le_bytes(b))
    };
    let ver = read_u32(&mut f)?;
    let mut meta4 = [0u8; 4];
    f.read_exact(&mut meta4).map_err(|e| format!("read meta4: {e}"))?;
    let bits = meta4[0];
    let gsz = meta4[1] as usize;
    if ver != 1 || gsz != GROUP_SIZE || (bits != 2 && bits != 4) {
        return Err(format!("bad ATQ7 header ver={ver} bits={bits} gsz={gsz}"));
    }
    let n_quant = read_u32(&mut f)? as usize;
    let n_norms = read_u32(&mut f)? as usize;
    let arm_len = read_u32(&mut f)? as usize;
    let mut arm_buf = vec![0u8; arm_len];
    f.read_exact(&mut arm_buf).map_err(|e| format!("read arm name: {e}"))?;

    let bytes_per_group = if bits == 2 { GROUP_SIZE / 4 } else { GROUP_SIZE / 2 };
    let mut replacements: HashMap<String, Vec<u8>> = HashMap::new();
    let mut total_quant_params: u64 = 0;
    let mut total_quant_payload: u64 = 0;

    for _ in 0..n_quant {
        let nlen = read_u32(&mut f)? as usize;
        let mut nbuf = vec![0u8; nlen];
        f.read_exact(&mut nbuf).map_err(|e| format!("read tname: {e}"))?;
        let name = String::from_utf8(nbuf).map_err(|e| format!("utf8 tname: {e}"))?;
        let rows = read_u32(&mut f)? as usize;
        let cols = read_u32(&mut f)? as usize;
        let n_groups = rows * (cols / GROUP_SIZE);
        let payload_len = n_groups * 4 + n_groups * bytes_per_group;
        let mut payload = vec![0u8; payload_len];
        f.read_exact(&mut payload).map_err(|e| format!("read payload {name}: {e}"))?;
        let expected_crc = read_u32(&mut f)?;
        let actual_crc = crc32_ieee(&payload);
        if actual_crc != expected_crc {
            return Err(format!("CRC mismatch on {name}: expected {expected_crc:#x}, got {actual_crc:#x}"));
        }

        let mut scales_f16 = Vec::with_capacity(n_groups);
        let mut zeros_f16 = Vec::with_capacity(n_groups);
        for i in 0..n_groups {
            scales_f16.push(u16::from_le_bytes([payload[i * 2], payload[i * 2 + 1]]));
        }
        let z_off = n_groups * 2;
        for i in 0..n_groups {
            zeros_f16.push(u16::from_le_bytes([payload[z_off + i * 2], payload[z_off + i * 2 + 1]]));
        }
        let packed_codes = payload[n_groups * 4..].to_vec();
        let rec = QuantizedTensorRecord {
            name: name.clone(),
            rows,
            cols,
            bits,
            scales_f16,
            zeros_f16,
            packed_codes,
        };
        let dec_f32 = rec.decode_f32();
        let mut bf16_bytes = Vec::with_capacity(dec_f32.len() * 2);
        for &v in &dec_f32 {
            bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        replacements.insert(name, bf16_bytes);
        total_quant_params += (rows * cols) as u64;
        total_quant_payload += payload_len as u64;
    }

    for _ in 0..n_norms {
        let nlen = read_u32(&mut f)? as usize;
        let mut nbuf = vec![0u8; nlen];
        f.read_exact(&mut nbuf).map_err(|e| format!("read norm name: {e}"))?;
        let name = String::from_utf8(nbuf).map_err(|e| format!("utf8 norm name: {e}"))?;
        let count = read_u32(&mut f)? as usize;
        let mut raw = vec![0u8; count * 2];
        f.read_exact(&mut raw).map_err(|e| format!("read norm {name}: {e}"))?;
        let expected_crc = read_u32(&mut f)?;
        let actual_crc = crc32_ieee(&raw);
        if actual_crc != expected_crc {
            return Err(format!("CRC mismatch on norm {name}"));
        }
        replacements.insert(name, raw);
    }

    // Export clean BF16 safetensors preserving exact header/metadata & untouched tensors
    let orig_st = read_safetensors_header(orig_safetensors_path)?;
    let mut keys: Vec<String> = orig_st.tensors.keys().cloned().collect();
    keys.sort();

    let mut header_map = serde_json::Map::new();
    let mut meta_map = serde_json::Map::new();
    meta_map.insert("format".to_string(), serde_json::Value::String("pt".to_string()));
    header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta_map));

    let mut cursor: u64 = 0;
    let mut ordered_blobs: Vec<(String, Vec<u8>)> = Vec::with_capacity(keys.len());
    for k in &keys {
        let meta = &orig_st.tensors[k];
        let blob = if let Some(rep) = replacements.remove(k) {
            rep
        } else {
            read_tensor_bytes(orig_safetensors_path, &orig_st, k)?
        };
        let end = cursor + (blob.len() as u64);
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_string(), serde_json::Value::String(meta.dtype.clone()));
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(meta.shape.iter().map(|&d| serde_json::Value::from(d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![serde_json::Value::from(cursor), serde_json::Value::from(end)]),
        );
        header_map.insert(k.clone(), serde_json::Value::Object(entry));
        ordered_blobs.push((k.clone(), blob));
        cursor = end;
    }

    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))
        .map_err(|e| format!("serialize safetensors header: {e}"))?;
    let out_f = File::create(out_safetensors_path)
        .map_err(|e| format!("create {}: {e}", out_safetensors_path.display()))?;
    let mut out_w = BufWriter::with_capacity(8 * 1024 * 1024, out_f);
    out_w
        .write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("write st hdr len: {e}"))?;
    out_w
        .write_all(&hdr_bytes)
        .map_err(|e| format!("write st hdr: {e}"))?;
    for (_k, blob) in ordered_blobs {
        out_w
            .write_all(&blob)
            .map_err(|e| format!("write st blob: {e}"))?;
    }
    out_w.flush().map_err(|e| format!("flush st: {e}"))?;
    Ok((n_quant, total_quant_params, total_quant_payload))
}

#[derive(Debug)]
pub struct RunReceipt {
    pub arm_name: String,
    pub bits: u8,
    pub quant_embed: bool,
    pub elapsed_sec: f64,
    pub quant_tensors: usize,
    pub quant_params: u64,
    pub quant_payload_bytes: u64,
    pub true_bpw: f64,
    pub archive_bytes: u64,
    pub archive_sha256: String,
    pub thermo_obs: Option<ThermostateObservation>,
    pub mean_gauge_alpha: f64,
    pub mean_anneal_t0: f64,
    pub mean_schur_cond: f64,
}

/// Execute one complete ATQ-07 quantization arm end-to-end:
/// load full model -> run 169-site Atom Thermostate -> gauge equilibrate -> quantize/anneal all layers
/// -> write `.atq7` archive -> blind verify CRC32 & decode into BF16 `model.safetensors`.
pub fn run_atq07_arm(
    model_safetensors: &Path,
    flux_path: Option<&Path>,
    arm: &ArmSpec,
    out_atq7: &Path,
    out_safetensors: &Path,
) -> Result<RunReceipt, String> {
    let t0 = Instant::now();
    let st = read_safetensors_header(model_safetensors)?;
    let flux_reader = match flux_path {
        Some(p) => Some(FluxReader::open(p)?),
        None => None,
    };

    // 1) Ingest dimensionless physical stimuli across all 169 sites simultaneously
    let (thermo_obs, site_params, site_alphas): (
        Option<ThermostateObservation>,
        Vec<SiteThermoParams>,
        Vec<f32>,
    ) = match arm.kind {
        ArmKind::FullThermo { .. } | ArmKind::FullThermoDataFree => {
            let (cfg, use_anneal_flag, use_gauge_flag, datafree_mode) = match arm.kind {
                ArmKind::FullThermo {
                    order,
                    base_mode,
                    chaos,
                    chaos_pos,
                    domains,
                    use_anneal,
                    use_gauge,
                } => (
                    EngineConfig {
                        order,
                        base_mode,
                        chaos,
                        chaos_pos,
                        domains,
                        seed: arm.seed,
                        epochs: 24,
                    },
                    use_anneal,
                    use_gauge,
                    false,
                ),
                ArmKind::FullThermoDataFree => (
                    EngineConfig::principal(CompositionOrder::OrderA, arm.seed),
                    true,
                    false,
                    true,
                ),
                _ => unreachable!(),
            };

            let mut stimuli = [SiteStimulus::ZERO; N_SITES];
            // Site 0: embed_tokens boundary reservoir
            {
                let (shape, w) = load_bf16_tensor_f32(model_safetensors, &st, "model.embed_tokens.weight")?;
                let (rms, crest, spread) = compute_tensor_stats(&w, shape[1]);
                stimuli[BOUNDARY_SITE] = SiteStimulus {
                    energy_density: (rms * 18.0).clamp(0.08, 3.5),
                    dispersion: (crest * 0.45).clamp(0.08, 3.5),
                    flux_ratio: (spread * 0.65).clamp(0.08, 3.5),
                    boundary_drive: 1.40,
                };
            }

            // Sites 1..168: all 24 layers x 7 projections simultaneously ingested
            for l in 0..N_SHELLS {
                let x_rms_slots = if !datafree_mode {
                    let fr = flux_reader
                        .as_ref()
                        .ok_or_else(|| "flux_path required for flux-coupled FullThermo arm".to_string())?;
                    Some([
                        fr.read_x_rms_only(l, 0)?,
                        fr.read_x_rms_only(l, 1)?,
                        fr.read_x_rms_only(l, 2)?,
                        fr.read_x_rms_only(l, 3)?,
                    ])
                } else {
                    None
                };

                for r_idx in 0..7 {
                    let tname = format!("model.layers.{l}.{}", ROLE_NAMES[r_idx]);
                    let (shape, w) = load_bf16_tensor_f32(model_safetensors, &st, &tname)?;
                    let (rms, crest, w_spread) = compute_tensor_stats(&w, shape[1]);
                    let flux_ratio = if let Some(ref xs) = x_rms_slots {
                        let s_idx = match r_idx {
                            0..=2 => 0,
                            3 => 1,
                            4..=5 => 2,
                            _ => 3,
                        };
                        let xr = &xs[s_idx];
                        let x_mean: f64 = xr.iter().map(|&v| v as f64).sum::<f64>() / (xr.len().max(1) as f64);
                        let x_max: f64 = xr.iter().fold(0.0f64, |a, &b| a.max(b as f64));
                        let x_spread = (x_max / x_mean.max(1.0e-6)).ln_1p();
                        (x_spread / w_spread.max(0.25)).clamp(0.10, 3.80)
                    } else {
                        (w_spread * 0.85).clamp(0.10, 3.80)
                    };
                    let site = site_index(l, r_idx);
                    let vol_drive = ((shape[0] * shape[1]) as f64 / 1_000_000.0).ln_1p().clamp(0.20, 2.20);
                    stimuli[site] = SiteStimulus {
                        energy_density: (rms * 18.0).clamp(0.08, 3.5),
                        dispersion: (crest * 0.50).clamp(0.08, 3.5),
                        flux_ratio,
                        boundary_drive: vol_drive,
                    };
                }
            }

            // 2) Run the full 169-site coupled 6-domain Atom Thermostate (24 Hot -> Cold epochs!)
            let mut engine = ModelThermostateEngine::new(cfg, &stimuli);
            let obs = engine.run_trajectory(&stimuli);

            // Map pure physical field observables -> per-site gauge & annealing bath couplings
            let mut sparams = Vec::with_capacity(N_SITES);
            let mut salphas = Vec::with_capacity(N_SITES);
            for i in 0..N_SITES {
                let s = &obs.sites[i];
                // Emergent cross-layer gauge equilibration exponent from gauge potential + permeability + coherence
                let alpha = (0.48
                    + 0.22 * s.gauge_pot
                    + 0.16 * (s.permeability - 0.5)
                    + 0.10 * (s.coherence - 0.35)
                    + 0.06 * (s.salience - 0.8).clamp(-1.0, 1.0))
                    .clamp(0.18, 0.82) as f32;
                salphas.push(if use_gauge_flag { alpha } else { 0.0 });

                // Emergent Potts spin-glass bath parameters strictly from physical field state
                // (V3: fixed T_cold -> anneal_t0 sign inversion using true Hot->Cold cooling_work + crystal_gain!)
                let thermal_drive = 0.065
                    + 0.110 * s.cooling_work.clamp(0.0, 2.0)
                    + 0.095 * s.crystal_gain.clamp(0.0, 0.85)
                    + 0.045 * s.coherence.clamp(0.0, 1.0);
                let anneal_t0 = (thermal_drive
                    * (0.90 + 0.22 * s.kl_surprise.tanh())
                    * (0.92 + 0.18 * s.mech_stress.tanh())
                    * (0.94 + 0.14 * (s.salience - 0.5).clamp(-0.6, 1.2)))
                    .clamp(0.04, 0.32) as f32;
                let cooling_rho = (0.48
                    + 0.28 * s.crystal_c
                    + 0.10 * s.coherence
                    + 0.04 * (s.shannon_h - 1.0).clamp(-0.5, 0.5))
                    .clamp(0.45, 0.82) as f32;
                let schur_cond = (0.74
                    + 0.20 * s.permeability * (0.70 + 0.30 * s.coherence)
                    + 0.08 * s.mutual_info.tanh()
                    - 0.06 * s.gauge_pot.abs().tanh())
                    .clamp(0.55, 0.98) as f32;
                let clip_beta = (0.91 + 0.06 * s.crystal_gain).clamp(0.88, 0.98) as f32;
                sparams.push(SiteThermoParams {
                    anneal_t0,
                    cooling_rho,
                    schur_cond,
                    clip_beta,
                    chaos_ag_log: s.chaos_agitation_log as f32,
                    chaos_ag_ch: s.chaos_agitation_ch as f32,
                    chaos_phase_log: s.chaos_phase_log as f32,
                    chaos_phase_ch: s.chaos_phase_ch as f32,
                    use_anneal: use_anneal_flag,
                    use_potts_opt: true,
                    site_id: i,
                    seed: arm.seed,
                });
            }
            (Some(obs), sparams, salphas)
        }
        ArmKind::CalibGptqClassic | ArmKind::CalibGptqSmooth05 => {
            let alpha = if matches!(arm.kind, ArmKind::CalibGptqSmooth05) {
                0.50f32
            } else {
                0.0f32
            };
            let p = SiteThermoParams {
                anneal_t0: 0.0,
                cooling_rho: 0.5,
                schur_cond: 1.0,
                clip_beta: 1.0,
                chaos_ag_log: 0.0,
                chaos_ag_ch: 0.0,
                chaos_phase_log: 0.0,
                chaos_phase_ch: 0.0,
                use_anneal: false,
                use_potts_opt: false,
                site_id: 0,
                seed: arm.seed,
            };
            (None, vec![p; N_SITES], vec![alpha; N_SITES])
        }
        ArmKind::Rtn | ArmKind::L2Opt => {
            let p = SiteThermoParams {
                anneal_t0: 0.0,
                cooling_rho: 0.5,
                schur_cond: 0.0,
                clip_beta: 1.0,
                chaos_ag_log: 0.0,
                chaos_ag_ch: 0.0,
                chaos_phase_log: 0.0,
                chaos_phase_ch: 0.0,
                use_anneal: false,
                use_potts_opt: false,
                site_id: 0,
                seed: arm.seed,
            };
            (None, vec![p; N_SITES], vec![0.0; N_SITES])
        }
    };

    // 3) Quantize all 24 layers (168 matrices) with exact gauge equilibration & coupled spin-glass cooling
    let mut quant_records: Vec<QuantizedTensorRecord> = Vec::with_capacity(169);
    let mut modified_norms: Vec<(String, Vec<u16>)> = Vec::with_capacity(48);

    for l in 0..N_SHELLS {
        let mut layer_w: Vec<(String, usize, usize, Vec<f32>)> = Vec::with_capacity(7);
        for r_idx in 0..7 {
            let tname = format!("model.layers.{l}.{}", ROLE_NAMES[r_idx]);
            let (shape, w) = load_bf16_tensor_f32(model_safetensors, &st, &tname)?;
            layer_w.push((tname, shape[0], shape[1], w));
        }

        let in_norm_name = format!("model.layers.{l}.input_layernorm.weight");
        let post_norm_name = format!("model.layers.{l}.post_attention_layernorm.weight");
        let (_, mut in_norm) = load_bf16_tensor_f32(model_safetensors, &st, &in_norm_name)?;
        let (_, mut post_norm) = load_bf16_tensor_f32(model_safetensors, &st, &post_norm_name)?;

        let use_flux = matches!(
            arm.kind,
            ArmKind::CalibGptqClassic | ArmKind::CalibGptqSmooth05 | ArmKind::FullThermo { .. }
        );
        let flux_slots = if use_flux {
            let fr = flux_reader
                .as_ref()
                .ok_or_else(|| "flux_path required for calibrated arm".to_string())?;
            Some([
                fr.read_slot(l, 0)?,
                fr.read_slot(l, 1)?,
                fr.read_slot(l, 2)?,
                fr.read_slot(l, 3)?,
            ])
        } else {
            None
        };

        // Cross-layer function-preserving gauge equilibration (Exact covariant Hessian pullback!)
        let mut s_attn_in: Option<Vec<f32>> = None;
        let mut s_mlp_in: Option<Vec<f32>> = None;
        let mut s_mlp_down: Option<Vec<f32>> = None;

        let alpha_attn = (site_alphas[site_index(l, 0)]
            + site_alphas[site_index(l, 1)]
            + site_alphas[site_index(l, 2)])
            / 3.0;
        let alpha_mlp_in = 0.5 * (site_alphas[site_index(l, 4)] + site_alphas[site_index(l, 5)]);
        let alpha_down = site_alphas[site_index(l, 6)];

        if alpha_attn > 0.01 {
            let w_max = compute_col_max_union(&[
                (&layer_w[0].3, layer_w[0].1, layer_w[0].2),
                (&layer_w[1].3, layer_w[1].1, layer_w[1].2),
                (&layer_w[2].3, layer_w[2].1, layer_w[2].2),
            ]);
            let x_amp: Vec<f32> = if let Some(ref fs) = flux_slots {
                fs[0].x_rms.clone()
            } else {
                in_norm.iter().map(|&v| v.abs().max(1.0e-4)).collect()
            };
            let s = compute_gauge_scale(&x_amp, &w_max, alpha_attn, 0.20, 5.0);
            for c in 0..in_norm.len() {
                in_norm[c] /= s[c];
            }
            for r_idx in 0..3 {
                let rows = layer_w[r_idx].1;
                let cols = layer_w[r_idx].2;
                scale_cols_inplace(&mut layer_w[r_idx].3, rows, cols, &s);
            }
            s_attn_in = Some(s);
            modified_norms.push((in_norm_name, in_norm.iter().map(|&v| f32_to_bf16(v)).collect()));
        }

        if alpha_mlp_in > 0.01 {
            let w_max = compute_col_max_union(&[
                (&layer_w[4].3, layer_w[4].1, layer_w[4].2),
                (&layer_w[5].3, layer_w[5].1, layer_w[5].2),
            ]);
            let x_amp: Vec<f32> = if let Some(ref fs) = flux_slots {
                fs[2].x_rms.clone()
            } else {
                post_norm.iter().map(|&v| v.abs().max(1.0e-4)).collect()
            };
            let s = compute_gauge_scale(&x_amp, &w_max, alpha_mlp_in, 0.20, 5.0);
            for c in 0..post_norm.len() {
                post_norm[c] /= s[c];
            }
            for r_idx in 4..=5 {
                let rows = layer_w[r_idx].1;
                let cols = layer_w[r_idx].2;
                scale_cols_inplace(&mut layer_w[r_idx].3, rows, cols, &s);
            }
            s_mlp_in = Some(s);
            modified_norms.push((post_norm_name, post_norm.iter().map(|&v| f32_to_bf16(v)).collect()));
        }

        // Bond 3: up_proj <-> down_proj exact gauge exchange (only when flux-coupled or thermo gauge active)
        if alpha_down > 0.01 && flux_slots.is_some() {
            let fs = flux_slots.as_ref().unwrap();
            let w_max_down = compute_col_max_union(&[(&layer_w[6].3, layer_w[6].1, layer_w[6].2)]);
            // Conservative bounded coupling since up_proj is also quantized
            let s = compute_gauge_scale(&fs[3].x_rms, &w_max_down, 0.50 * alpha_down, 0.45, 2.25);
            let up_rows = layer_w[5].1;
            let up_cols = layer_w[5].2;
            div_rows_inplace(&mut layer_w[5].3, up_rows, up_cols, &s);
            let dn_rows = layer_w[6].1;
            let dn_cols = layer_w[6].2;
            scale_cols_inplace(&mut layer_w[6].3, dn_rows, dn_cols, &s);
            s_mlp_down = Some(s);
        }

        // Quantize all 7 linear matrices of layer `l`
        for r_idx in 0..7 {
            let (ref tname, rows, cols, ref w) = layer_w[r_idx];
            let site = site_index(l, r_idx);
            let rec = match arm.kind {
                ArmKind::Rtn => quantize_matrix_datafree_simple(tname, w, rows, cols, arm.bits, false),
                ArmKind::L2Opt => quantize_matrix_datafree_simple(tname, w, rows, cols, arm.bits, true),
                ArmKind::FullThermoDataFree => {
                    quantize_matrix_datafree_thermostate(tname, w, rows, cols, arm.bits, site_params[site])
                }
                ArmKind::CalibGptqClassic
                | ArmKind::CalibGptqSmooth05
                | ArmKind::FullThermo { .. } => {
                    let fs = flux_slots.as_ref().unwrap();
                    let (slot_idx, gs_opt) = match r_idx {
                        0..=2 => (0, s_attn_in.as_deref()),
                        3 => (1, None),
                        4..=5 => (2, s_mlp_in.as_deref()),
                        _ => (3, s_mlp_down.as_deref()),
                    };
                    quantize_matrix_coupled(
                        tname,
                        w,
                        rows,
                        cols,
                        arm.bits,
                        &fs[slot_idx],
                        gs_opt,
                        site_params[site],
                    )
                }
            };
            quant_records.push(rec);
        }
    }

    // Optional: quantize tied embed_tokens (Site 0) as well (4-bit all-169 check)
    if arm.quant_embed {
        let (shape, w) = load_bf16_tensor_f32(model_safetensors, &st, "model.embed_tokens.weight")?;
        let rec = match arm.kind {
            ArmKind::Rtn => quantize_matrix_datafree_simple("model.embed_tokens.weight", &w, shape[0], shape[1], arm.bits, false),
            ArmKind::L2Opt | ArmKind::CalibGptqClassic | ArmKind::CalibGptqSmooth05 => {
                quantize_matrix_datafree_simple("model.embed_tokens.weight", &w, shape[0], shape[1], arm.bits, true)
            }
            ArmKind::FullThermoDataFree | ArmKind::FullThermo { .. } => {
                quantize_matrix_datafree_thermostate(
                    "model.embed_tokens.weight",
                    &w,
                    shape[0],
                    shape[1],
                    arm.bits,
                    site_params[BOUNDARY_SITE],
                )
            }
        };
        quant_records.push(rec);
    }

    // 4) Write verified .atq7 archive and blindly decode back into BF16 model.safetensors
    if let Some(parent) = out_atq7.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    if let Some(parent) = out_safetensors.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let (archive_bytes, payload_written, archive_sha256) =
        write_atq7_archive(out_atq7, arm, &quant_records, &modified_norms)?;
    let (verified_tensors, verified_params, verified_payload) =
        blind_verify_and_export_safetensors(out_atq7, model_safetensors, out_safetensors)?;
    if verified_payload != payload_written {
        return Err(format!(
            "payload mismatch written={payload_written} vs blind_verified={verified_payload}"
        ));
    }

    let true_bpw = (verified_payload as f64) * 8.0 / (verified_params.max(1) as f64);
    let mean_alpha = site_alphas[1..].iter().map(|&v| v as f64).sum::<f64>() / 168.0;
    let mean_t0 = site_params[1..].iter().map(|p| p.anneal_t0 as f64).sum::<f64>() / 168.0;
    let mean_cond = site_params[1..].iter().map(|p| p.schur_cond as f64).sum::<f64>() / 168.0;

    Ok(RunReceipt {
        arm_name: arm.name.clone(),
        bits: arm.bits,
        quant_embed: arm.quant_embed,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        quant_tensors: verified_tensors,
        quant_params: verified_params,
        quant_payload_bytes: verified_payload,
        true_bpw,
        archive_bytes,
        archive_sha256,
        thermo_obs,
        mean_gauge_alpha: mean_alpha,
        mean_anneal_t0: mean_t0,
        mean_schur_cond: mean_cond,
    })
}

/// CLI entry point:
/// `atom-quantizer quantize-thermostate --model MODEL.safetensors --arm NAME --bits 2|4
///  --out-atq7 OUT.atq7 --out-safetensors OUT.safetensors [--flux FLUX.bin] [--quant-embed]`
pub fn run_quantize_thermostate(args: &[String]) -> Result<String, String> {
    let mut model_path: Option<PathBuf> = None;
    let mut flux_path: Option<PathBuf> = None;
    let mut arm_name: Option<String> = None;
    let mut bits: u8 = 2;
    let mut quant_embed = false;
    let mut out_atq7: Option<PathBuf> = None;
    let mut out_st: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_path = args.get(i).map(PathBuf::from);
            }
            "--flux" => {
                i += 1;
                flux_path = args.get(i).map(PathBuf::from);
            }
            "--arm" => {
                i += 1;
                arm_name = args.get(i).cloned();
            }
            "--bits" => {
                i += 1;
                bits = args
                    .get(i)
                    .and_then(|s| s.parse::<u8>().ok())
                    .ok_or_else(|| "--bits must be 2 or 4".to_string())?;
            }
            "--quant-embed" => {
                quant_embed = true;
            }
            "--out-atq7" => {
                i += 1;
                out_atq7 = args.get(i).map(PathBuf::from);
            }
            "--out-safetensors" => {
                i += 1;
                out_st = args.get(i).map(PathBuf::from);
            }
            other => return Err(format!("unknown quantize-thermostate arg: {other}")),
        }
        i += 1;
    }

    let model_p = model_path.ok_or_else(|| "--model required".to_string())?;
    let arm_n = arm_name.ok_or_else(|| "--arm required".to_string())?;
    let atq7_p = out_atq7.ok_or_else(|| "--out-atq7 required".to_string())?;
    let st_p = out_st.ok_or_else(|| "--out-safetensors required".to_string())?;

    let arm = ArmSpec::from_name(&arm_n, bits, quant_embed)?;
    let r = run_atq07_arm(&model_p, flux_path.as_deref(), &arm, &atq7_p, &st_p)?;

    let mut obj = serde_json::Map::new();
    obj.insert("arm".into(), serde_json::Value::from(r.arm_name));
    obj.insert("bits".into(), serde_json::Value::from(r.bits));
    obj.insert("quant_embed".into(), serde_json::Value::from(r.quant_embed));
    obj.insert("elapsed_sec".into(), serde_json::Value::from(r.elapsed_sec));
    obj.insert("quant_tensors".into(), serde_json::Value::from(r.quant_tensors as u64));
    obj.insert("quant_params".into(), serde_json::Value::from(r.quant_params));
    obj.insert("quant_payload_bytes".into(), serde_json::Value::from(r.quant_payload_bytes));
    obj.insert("true_bpw".into(), serde_json::Value::from(r.true_bpw));
    obj.insert("archive_bytes".into(), serde_json::Value::from(r.archive_bytes));
    obj.insert("archive_sha256".into(), serde_json::Value::from(r.archive_sha256));
    obj.insert("mean_gauge_alpha".into(), serde_json::Value::from(r.mean_gauge_alpha));
    obj.insert("mean_anneal_t0".into(), serde_json::Value::from(r.mean_anneal_t0));
    obj.insert("mean_schur_cond".into(), serde_json::Value::from(r.mean_schur_cond));
    if let Some(obs) = r.thermo_obs {
        let mut to = serde_json::Map::new();
        to.insert("epochs_run".into(), serde_json::Value::from(obs.epochs_run as u64));
        to.insert("final_mean_temp".into(), serde_json::Value::from(obs.final_mean_temp));
        to.insert("final_mean_crystal".into(), serde_json::Value::from(obs.final_mean_crystal));
        to.insert("final_mean_coherence".into(), serde_json::Value::from(obs.final_mean_coherence));
        to.insert("final_bath_energy".into(), serde_json::Value::from(obs.final_bath_energy));
        to.insert("max_trace_err".into(), serde_json::Value::from(obs.max_trace_err));
        to.insert("max_herm_err".into(), serde_json::Value::from(obs.max_herm_err));
        to.insert("min_eig_seen".into(), serde_json::Value::from(obs.min_eig_seen));
        to.insert("max_kraus_err".into(), serde_json::Value::from(obs.max_kraus_err));
        to.insert("max_energy_err".into(), serde_json::Value::from(obs.max_energy_err));
        to.insert("max_chem_err".into(), serde_json::Value::from(obs.max_chem_err));
        to.insert("max_simplex_err".into(), serde_json::Value::from(obs.max_simplex_err));
        to.insert("max_momentum_err".into(), serde_json::Value::from(obs.max_momentum_err));
        to.insert("max_chaos_mean_err".into(), serde_json::Value::from(obs.max_chaos_mean_err));
        to.insert("peak_hot_chaos_rms".into(), serde_json::Value::from(obs.peak_hot_chaos_rms));
        to.insert("final_chaos_rms".into(), serde_json::Value::from(obs.final_chaos_rms));
        obj.insert("thermo_invariants".into(), serde_json::Value::Object(to));
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(obj))
        .map_err(|e| format!("serialize receipt: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_2bit_4bit_pack_unpack_and_potts_beats_or_matches_babai() {
        // Synthetic strongly correlated 64x64 SPD matrix S_b = L L^T
        let mut l_bb = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        let mut s_b = [[0.0f32; GROUP_SIZE]; GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            l_bb[i][i] = 1.0 + 0.05 * ((i % 7) as f32);
            for j in 0..i {
                l_bb[i][j] = 0.18 * (((i * 13 + j * 7) % 11) as f32 - 5.0) / 5.0;
            }
        }
        for i in 0..GROUP_SIZE {
            for j in 0..=i {
                let mut acc = 0.0f32;
                for k in 0..=j {
                    acc += l_bb[i][k] * l_bb[j][k];
                }
                s_b[i][j] = acc;
                s_b[j][i] = acc;
            }
        }
        let mut s1 = [0.0f32; GROUP_SIZE];
        let mut a22 = 0.0f32;
        let mut dsum = 0.0f32;
        for i in 0..GROUP_SIZE {
            for j in 0..GROUP_SIZE {
                s1[i] += s_b[i][j];
            }
            a22 += s1[i];
            dsum += s_b[i][i];
        }
        let mdiag = dsum / (GROUP_SIZE as f32);
        let mut w_eff = [0.0f32; GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            w_eff[i] = ((i as f32) * 0.37).sin() * 0.8 + ((i as f32) * 1.13).cos() * 0.4;
        }
        let quad_err = |wh: &[f32; GROUP_SIZE]| -> f32 {
            let mut e = [0.0f32; GROUP_SIZE];
            for i in 0..GROUP_SIZE {
                e[i] = wh[i] - w_eff[i];
            }
            let mut tot = 0.0f32;
            for i in 0..GROUP_SIZE {
                for j in 0..GROUP_SIZE {
                    tot += e[i] * s_b[i][j] * e[j];
                }
            }
            0.5 * tot
        };

        let (_, _, _, wh_gptq) = quantize_block_gptq_classic(&w_eff, &l_bb, 2);
        let e_gptq = quad_err(&wh_gptq);

        let chaos_cases = [
            ("no_chaos", 0.0f32, 0.0f32),
            ("logistic", 0.25f32, 0.0f32),
            ("chirikov", 0.0f32, 0.25f32),
            ("dual", 0.177f32, 0.177f32),
        ];
        for &(cname, ag_log, ag_ch) in &chaos_cases {
            let params = SiteThermoParams {
                anneal_t0: 0.13,
                cooling_rho: 0.62,
                schur_cond: 0.90,
                clip_beta: 0.94,
                chaos_ag_log: ag_log,
                chaos_ag_ch: ag_ch,
                chaos_phase_log: 0.37,
                chaos_phase_ch: 1.41,
                use_anneal: true,
                use_potts_opt: true,
                site_id: 5,
                seed: 42,
            };
            let (su, zu, qb, wh_potts) = quantize_block_thermostate_potts(
                &w_eff, &l_bb, &s_b, &s1, a22, mdiag, 2, &params, 0, 0,
            );
            let e_potts = quad_err(&wh_potts);
            assert!(
                e_potts.is_finite() && e_potts <= e_gptq,
                "Potts V2 ({cname}) energy {e_potts} should beat or match Babai GPTQ {e_gptq}"
            );

            // Verify exact bit-packing round-trip
            let mut packed = [0u8; GROUP_SIZE / 4];
            pack_group_codes(&qb, 2, &mut packed);
            let rec = QuantizedTensorRecord {
                name: "t".to_string(),
                rows: 1,
                cols: GROUP_SIZE,
                bits: 2,
                scales_f16: vec![su],
                zeros_f16: vec![zu],
                packed_codes: packed.to_vec(),
            };
            let dec = rec.decode_f32();
            for j in 0..GROUP_SIZE {
                assert_eq!(dec[j], wh_potts[j]);
            }
        }
    }
}
