//! Zero-GPU High-Dimensional Thermostate Ternary Quantizer (`ATQ1`) with
//! base-3 `5-trits/byte` packing, QIT-Perception-Cognitive-Immune adaptive
//! allocation, constant-RAM chunked streaming I/O, and direct packed CPU GEMV.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use qit_perception_engine::{self as qpe, CompositionOrder, ControlMask, SLOTS};

use crate::metrics;
use crate::oq;
use crate::safetensors::{
    classify_shard_tensors, f16_to_f32, f32_to_f16, read_2d_row_chunk_from_file,
    read_safetensors_header, read_small_tensor_f32, ModelIndex,
};

pub const ATQ_MAGIC: &[u8; 4] = b"ATQ1";
pub const ATQ_VERSION: u32 = 1;
pub const GOLDEN_RATIO_FRAC: f64 = 0.618_033_988_749_894_9;
pub const SWIGLU_LIMIT: f32 = 10.0;
pub const DEFAULT_BATH_PHASE: f32 = 0.05 * 0.42;

/// Compile-time lookup table decoding every base-3 byte `0..=242` into 5 signed trits `{-1, 0, +1}`.
const fn build_trit_lut() -> [[i8; 5]; 243] {
    let mut lut = [[0i8; 5]; 243];
    let mut b = 0usize;
    while b < 243 {
        let mut x = b;
        let mut k = 0usize;
        while k < 5 {
            lut[b][k] = (x % 3) as i8 - 1;
            x /= 3;
            k += 1;
        }
        b += 1;
    }
    lut
}
pub static TRIT_LUT: [[i8; 5]; 243] = build_trit_lut();

#[inline]
pub fn pack_trits_5(trits: &[i8], out: &mut Vec<u8>) {
    out.reserve(trits.len().div_ceil(5));
    let mut i = 0;
    while i + 5 <= trits.len() {
        let b = (trits[i] + 1) as u8
            + 3 * (trits[i + 1] + 1) as u8
            + 9 * (trits[i + 2] + 1) as u8
            + 27 * (trits[i + 3] + 1) as u8
            + 81 * (trits[i + 4] + 1) as u8;
        out.push(b);
        i += 5;
    }
    if i < trits.len() {
        let mut b = 0u8;
        let mut mult = 1u8;
        for k in 0..5 {
            let t = if i + k < trits.len() {
                (trits[i + k] + 1) as u8
            } else {
                1u8 // 0 trit
            };
            b += t * mult;
            mult = mult.saturating_mul(3);
        }
        out.push(b);
    }
}

#[inline]
pub fn unpack_trits_5(packed: &[u8], count: usize, out: &mut [i8]) {
    debug_assert_eq!(out.len(), count);
    let mut i = 0usize;
    for &byte in packed {
        let row = &TRIT_LUT[byte.min(242) as usize];
        let rem = count - i;
        if rem >= 5 {
            out[i..i + 5].copy_from_slice(row);
            i += 5;
        } else {
            out[i..count].copy_from_slice(&row[..rem]);
            break;
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn build_rademacher_signs(cols: usize, seed: u64) -> Vec<f32> {
    (0..cols)
        .map(|c| {
            let h = splitmix64(seed ^ (c as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
            if (h & 1) == 0 { 1.0f32 } else { -1.0f32 }
        })
        .collect()
}

#[inline]
pub fn effective_rot_dim(requested_dim: usize, cols: usize) -> usize {
    if requested_dim == 0 || cols == 0 {
        return 0;
    }
    let mut d = 1usize;
    while (d << 1) <= requested_dim && (cols % (d << 1)) == 0 {
        d <<= 1;
    }
    if d <= 1 { 0 } else { d }
}

#[inline]
pub fn fwht_orthonormal_pow2(blk: &mut [f32]) {
    let n = blk.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let a = blk[j];
                let b = blk[j + h];
                blk[j] = a + b;
                blk[j + h] = a - b;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
    let s = 1.0f32 / (n as f32).sqrt();
    for x in blk.iter_mut() {
        *x *= s;
    }
}

#[inline]
fn givens_pair_lut(rot_dim: usize, thermo_phase: f32) -> Vec<(f32, f32)> {
    let pairs = rot_dim / 2;
    let mut sc = Vec::with_capacity(pairs);
    for m in 0..pairs {
        let angle = (2.0 * std::f64::consts::PI * ((m as f64) * GOLDEN_RATIO_FRAC).fract())
            + (thermo_phase as f64);
        let (s, c) = angle.sin_cos();
        sc.push((s as f32, c as f32));
    }
    sc
}

/// Applies High-Dimensional Thermostate Orthogonal Lift `Q * v` to one row/vector:
/// - `thermo_phase == 0.0`: `FWHT_D(signs * v)`
/// - `thermo_phase != 0.0`: `FWHT_D(G(theta_m + thermo_phase) * FWHT_D(signs * v))`
pub fn apply_thermo_dim_lift(v: &mut [f32], signs: &[f32], rot_dim: usize, thermo_phase: f32) {
    debug_assert_eq!(v.len(), signs.len());
    for c in 0..v.len() {
        v[c] *= signs[c];
    }
    if rot_dim < 2 {
        return;
    }
    let use_thermo = thermo_phase != 0.0;
    let sc = if use_thermo {
        Some(givens_pair_lut(rot_dim, thermo_phase))
    } else {
        None
    };
    for blk in v.chunks_exact_mut(rot_dim) {
        fwht_orthonormal_pow2(blk);
        if let Some(ref sc_vec) = sc {
            for (m, &(s, c)) in sc_vec.iter().enumerate() {
                let a = blk[2 * m];
                let b = blk[2 * m + 1];
                blk[2 * m] = c * a - s * b;
                blk[2 * m + 1] = s * a + c * b;
            }
            fwht_orthonormal_pow2(blk);
        }
    }
}

/// Exact adjoint inverse `Q^T * u` of `apply_thermo_dim_lift`.
pub fn invert_thermo_dim_lift(u: &mut [f32], signs: &[f32], rot_dim: usize, thermo_phase: f32) {
    debug_assert_eq!(u.len(), signs.len());
    if rot_dim >= 2 {
        let use_thermo = thermo_phase != 0.0;
        let sc = if use_thermo {
            Some(givens_pair_lut(rot_dim, thermo_phase))
        } else {
            None
        };
        for blk in u.chunks_exact_mut(rot_dim) {
            if let Some(ref sc_vec) = sc {
                fwht_orthonormal_pow2(blk);
                for (m, &(s, c)) in sc_vec.iter().enumerate() {
                    let a = blk[2 * m];
                    let b = blk[2 * m + 1];
                    blk[2 * m] = c * a + s * b;
                    blk[2 * m + 1] = -s * a + c * b;
                }
            }
            fwht_orthonormal_pow2(blk);
        }
    }
    for c in 0..u.len() {
        u[c] *= signs[c];
    }
}

/// Exact closed-form global-optimum L2 ternary solver per group (`O(G log G)`):
/// sweeps all sorted thresholds `k = 1..=G`, picks `argmax (S_k^2 / k)`,
/// quantizes `s_opt` to IEEE `f16`, and computes optimal trits against `s_dec`.
pub fn quantize_group_optimal_ternary(u: &[f32], out_trits: &mut [i8]) -> (u16, f32) {
    let g = u.len();
    debug_assert_eq!(out_trits.len(), g);
    let mut order: Vec<(f32, usize)> = u.iter().enumerate().map(|(i, &x)| (x.abs(), i)).collect();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if order[0].0 <= 0.0 {
        out_trits.fill(0);
        return (0u16, 0.0f32);
    }
    let mut acc_s = 0.0f64;
    let mut best_obj = -1.0f64;
    let mut best_k = 1usize;
    let mut best_sum = 0.0f64;
    for (idx_k, &(abs_val, _)) in order.iter().enumerate() {
        let k = idx_k + 1;
        acc_s += abs_val as f64;
        let obj = (acc_s * acc_s) / (k as f64);
        if obj > best_obj {
            best_obj = obj;
            best_k = k;
            best_sum = acc_s;
        }
    }
    let s_opt = (best_sum / (best_k as f64)) as f32;
    let s16 = f32_to_f16(s_opt);
    let s_dec = f16_to_f32(s16);
    if s_dec <= 0.0 {
        out_trits.fill(0);
        return (0u16, 0.0f32);
    }
    let thresh = 0.5 * s_dec;
    for c in 0..g {
        let v = u[c];
        out_trits[c] = if v >= thresh {
            1
        } else if v <= -thresh {
            -1
        } else {
            0
        };
    }
    (s16, s_dec)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptivePolicy {
    QitPerception {
        order: CompositionOrder,
        mask: ControlMask,
        dual_channel: bool,
    },
    ClassicalResidual,
    ClassicalVariance,
    ClassicalDualView,
    UniformStrided,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AtqMode {
    T1 {
        rot_dim: usize,
        thermo_lift: bool,
        group_size: usize,
    },
    T1Refract {
        rot_dim: usize,
        thermo_lift: bool,
        group_size: usize,
        top_k: usize,
    },
    T2Dual {
        rot_dim: usize,
        thermo_lift: bool,
        group_size: usize,
    },
    TAdaptive {
        rot_dim: usize,
        thermo_lift: bool,
        group_size: usize,
        upgrade_fraction: f64,
        policy: AdaptivePolicy,
    },
}

impl AtqMode {
    pub fn rot_dim(&self) -> usize {
        match *self {
            Self::T1 { rot_dim, .. }
            | Self::T1Refract { rot_dim, .. }
            | Self::T2Dual { rot_dim, .. }
            | Self::TAdaptive { rot_dim, .. } => rot_dim,
        }
    }

    pub fn thermo_lift(&self) -> bool {
        match *self {
            Self::T1 { thermo_lift, .. }
            | Self::T1Refract { thermo_lift, .. }
            | Self::T2Dual { thermo_lift, .. }
            | Self::TAdaptive { thermo_lift, .. } => thermo_lift,
        }
    }

    pub fn group_size(&self) -> usize {
        match *self {
            Self::T1 { group_size, .. }
            | Self::T1Refract { group_size, .. }
            | Self::T2Dual { group_size, .. }
            | Self::TAdaptive { group_size, .. } => group_size,
        }
    }

    pub fn mode_tag(&self) -> u8 {
        match self {
            Self::T1 { .. } => 0,
            Self::T1Refract { .. } => 1,
            Self::T2Dual { .. } => 2,
            Self::TAdaptive { .. } => 3,
        }
    }

    pub fn refract_k(&self) -> u8 {
        match *self {
            Self::T1Refract { top_k, .. } => top_k as u8,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StackDiagnostics {
    pub windows_evaluated: usize,
    pub mean_fidelity: f64,
    pub mean_mutual_info: f64,
    pub mean_coherent_info: f64,
    pub mean_bath_temp: f64,
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_simplex_err: f64,
    pub t2_groups_upgraded: usize,
    pub refract_groups_upgraded: usize,
}

impl StackDiagnostics {
    pub fn merge(&mut self, other: &Self) {
        let total_w = self.windows_evaluated + other.windows_evaluated;
        if total_w > 0 {
            let a = self.windows_evaluated as f64;
            let b = other.windows_evaluated as f64;
            let t = total_w as f64;
            self.mean_fidelity = (self.mean_fidelity * a + other.mean_fidelity * b) / t;
            self.mean_mutual_info = (self.mean_mutual_info * a + other.mean_mutual_info * b) / t;
            self.mean_coherent_info =
                (self.mean_coherent_info * a + other.mean_coherent_info * b) / t;
            self.mean_bath_temp = (self.mean_bath_temp * a + other.mean_bath_temp * b) / t;
        }
        self.windows_evaluated = total_w;
        self.max_trace_err = self.max_trace_err.max(other.max_trace_err);
        self.max_herm_err = self.max_herm_err.max(other.max_herm_err);
        self.max_kraus_err = self.max_kraus_err.max(other.max_kraus_err);
        self.max_chem_err = self.max_chem_err.max(other.max_chem_err);
        self.max_simplex_err = self.max_simplex_err.max(other.max_simplex_err);
        self.t2_groups_upgraded += other.t2_groups_upgraded;
        self.refract_groups_upgraded += other.refract_groups_upgraded;
    }
}

#[derive(Clone, Debug)]
pub struct AdaptiveT2Entry {
    pub group_in_chunk: u32,
    pub s2_f16: u16,
    pub trits_packed: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct AdaptiveRefractEntry {
    pub group_in_chunk: u32,
    pub items: Vec<(u8, u16)>,
}

#[derive(Clone, Debug)]
pub struct AtqChunk {
    pub start_row: usize,
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub mode_tag: u8,
    pub refract_k: u8,
    pub row_norm_fix_f16: Vec<u16>,
    pub s1_f16: Vec<u16>,
    pub trits1_packed: Vec<u8>,
    /// Present for `T1Refract`: `(rows * groups_per_row * refract_k)` of `(u8 local_idx, u16 delta_f16)`.
    pub dense_refract: Vec<(u8, u16)>,
    /// Present for `T2Dual`: `(rows * groups_per_row)` of `s2_f16`, plus dense packed Plane-2 bytes.
    pub dense_s2_f16: Vec<u16>,
    pub dense_trits2_packed: Vec<u8>,
    /// Present for `TAdaptive`: sorted by `group_in_chunk`.
    pub adapt_t2: Vec<AdaptiveT2Entry>,
    pub adapt_refract: Vec<AdaptiveRefractEntry>,
}

impl AtqChunk {
    pub fn payload_bytes_len(&self) -> usize {
        self.serialize_payload().len()
    }

    pub fn serialize_payload(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.row_norm_fix_f16.len() as u32).to_le_bytes());
        for &h in &self.row_norm_fix_f16 {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        buf.extend_from_slice(&(self.s1_f16.len() as u32).to_le_bytes());
        for &h in &self.s1_f16 {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        buf.extend_from_slice(&(self.trits1_packed.len() as u64).to_le_bytes());
        buf.extend_from_slice(&self.trits1_packed);

        match self.mode_tag {
            0 => {}
            1 => {
                buf.extend_from_slice(&(self.dense_refract.len() as u64).to_le_bytes());
                for &(idx, delta) in &self.dense_refract {
                    buf.push(idx);
                    buf.extend_from_slice(&delta.to_le_bytes());
                }
            }
            2 => {
                buf.extend_from_slice(&(self.dense_s2_f16.len() as u32).to_le_bytes());
                for &h in &self.dense_s2_f16 {
                    buf.extend_from_slice(&h.to_le_bytes());
                }
                buf.extend_from_slice(&(self.dense_trits2_packed.len() as u64).to_le_bytes());
                buf.extend_from_slice(&self.dense_trits2_packed);
            }
            3 => {
                buf.extend_from_slice(&(self.adapt_t2.len() as u32).to_le_bytes());
                for e in &self.adapt_t2 {
                    buf.extend_from_slice(&e.group_in_chunk.to_le_bytes());
                    buf.extend_from_slice(&e.s2_f16.to_le_bytes());
                    buf.extend_from_slice(&(e.trits_packed.len() as u16).to_le_bytes());
                    buf.extend_from_slice(&e.trits_packed);
                }
                buf.extend_from_slice(&(self.adapt_refract.len() as u32).to_le_bytes());
                for e in &self.adapt_refract {
                    buf.extend_from_slice(&e.group_in_chunk.to_le_bytes());
                    buf.push(e.items.len() as u8);
                    for &(idx, d) in &e.items {
                        buf.push(idx);
                        buf.extend_from_slice(&d.to_le_bytes());
                    }
                }
            }
            _ => {}
        }
        buf
    }

    pub fn deserialize_payload(
        bytes: &[u8],
        start_row: usize,
        cols: usize,
        group_size: usize,
        mode_tag: u8,
        refract_k: u8,
    ) -> Result<Self, String> {
        let mut r = Cursor::new(bytes);
        let rows = rd_u32(&mut r)? as usize;
        let n_rn = rd_u32(&mut r)? as usize;
        if n_rn != rows {
            return Err("row_norm_fix length mismatch".into());
        }
        let mut row_norm_fix_f16 = Vec::with_capacity(n_rn);
        for _ in 0..n_rn {
            row_norm_fix_f16.push(rd_u16(&mut r)?);
        }
        let n_s1 = rd_u32(&mut r)? as usize;
        let expected_groups = rows * (cols / group_size);
        if n_s1 != expected_groups {
            return Err("s1 length mismatch".into());
        }
        let mut s1_f16 = Vec::with_capacity(n_s1);
        for _ in 0..n_s1 {
            s1_f16.push(rd_u16(&mut r)?);
        }
        let t1_len = rd_u64(&mut r)? as usize;
        let expected_t1 = rows * cols.div_ceil(5);
        if t1_len != expected_t1 {
            return Err("trits1 length mismatch".into());
        }
        let mut trits1_packed = vec![0u8; t1_len];
        r.read_exact(&mut trits1_packed).map_err(|e| e.to_string())?;

        let mut dense_refract = Vec::new();
        let mut dense_s2_f16 = Vec::new();
        let mut dense_trits2_packed = Vec::new();
        let mut adapt_t2 = Vec::new();
        let mut adapt_refract = Vec::new();

        match mode_tag {
            0 => {}
            1 => {
                let n_ref = rd_u64(&mut r)? as usize;
                dense_refract.reserve(n_ref);
                for _ in 0..n_ref {
                    let idx = rd_u8(&mut r)?;
                    let d = rd_u16(&mut r)?;
                    dense_refract.push((idx, d));
                }
            }
            2 => {
                let n_s2 = rd_u32(&mut r)? as usize;
                dense_s2_f16.reserve(n_s2);
                for _ in 0..n_s2 {
                    dense_s2_f16.push(rd_u16(&mut r)?);
                }
                let t2_len = rd_u64(&mut r)? as usize;
                dense_trits2_packed.resize(t2_len, 0);
                r.read_exact(&mut dense_trits2_packed)
                    .map_err(|e| e.to_string())?;
            }
            3 => {
                let nt2 = rd_u32(&mut r)? as usize;
                adapt_t2.reserve(nt2);
                for _ in 0..nt2 {
                    let g = rd_u32(&mut r)?;
                    let s2 = rd_u16(&mut r)?;
                    let plen = rd_u16(&mut r)? as usize;
                    let mut tp = vec![0u8; plen];
                    r.read_exact(&mut tp).map_err(|e| e.to_string())?;
                    adapt_t2.push(AdaptiveT2Entry {
                        group_in_chunk: g,
                        s2_f16: s2,
                        trits_packed: tp,
                    });
                }
                let nref = rd_u32(&mut r)? as usize;
                adapt_refract.reserve(nref);
                for _ in 0..nref {
                    let g = rd_u32(&mut r)?;
                    let k = rd_u8(&mut r)? as usize;
                    let mut items = Vec::with_capacity(k);
                    for _ in 0..k {
                        let idx = rd_u8(&mut r)?;
                        let d = rd_u16(&mut r)?;
                        items.push((idx, d));
                    }
                    adapt_refract.push(AdaptiveRefractEntry {
                        group_in_chunk: g,
                        items,
                    });
                }
            }
            other => return Err(format!("unknown ATQ1 mode_tag {other}")),
        }
        if r.position() as usize != bytes.len() {
            return Err("trailing bytes in ATQ1 chunk payload".into());
        }
        Ok(Self {
            start_row,
            rows,
            cols,
            group_size,
            mode_tag,
            refract_k,
            row_norm_fix_f16,
            s1_f16,
            trits1_packed,
            dense_refract,
            dense_s2_f16,
            dense_trits2_packed,
            adapt_t2,
            adapt_refract,
        })
    }

    pub fn decode_dense_chunk(
        &self,
        signs: &[f32],
        rot_dim: usize,
        thermo_phase: f32,
    ) -> Vec<f32> {
        let gpr = self.cols / self.group_size;
        let row_t1_bytes = self.cols.div_ceil(5);
        let group_t2_bytes = self.group_size.div_ceil(5);

        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut trits_buf = vec![0i8; self.cols];
        let mut trits2_buf = vec![0i8; self.group_size];

        let mut t2_cursor = 0usize;
        let mut ref_cursor = 0usize;

        for r in 0..self.rows {
            let row_slice = &mut out[r * self.cols..(r + 1) * self.cols];
            unpack_trits_5(
                &self.trits1_packed[r * row_t1_bytes..(r + 1) * row_t1_bytes],
                self.cols,
                &mut trits_buf,
            );
            for g in 0..gpr {
                let g_idx = r * gpr + g;
                let s1 = f16_to_f32(self.s1_f16[g_idx]);
                let base = g * self.group_size;
                for c in 0..self.group_size {
                    row_slice[base + c] = s1 * (trits_buf[base + c] as f32);
                }
                match self.mode_tag {
                    1 => {
                        let k = self.refract_k as usize;
                        let off = g_idx * k;
                        for j in 0..k {
                            let (idx, df16) = self.dense_refract[off + j];
                            if (idx as usize) < self.group_size {
                                row_slice[base + idx as usize] += f16_to_f32(df16);
                            }
                        }
                    }
                    2 => {
                        let s2 = f16_to_f32(self.dense_s2_f16[g_idx]);
                        let p_off = g_idx * group_t2_bytes;
                        unpack_trits_5(
                            &self.dense_trits2_packed[p_off..p_off + group_t2_bytes],
                            self.group_size,
                            &mut trits2_buf,
                        );
                        for c in 0..self.group_size {
                            row_slice[base + c] += s2 * (trits2_buf[c] as f32);
                        }
                    }
                    3 => {
                        while t2_cursor < self.adapt_t2.len()
                            && (self.adapt_t2[t2_cursor].group_in_chunk as usize) == g_idx
                        {
                            let entry = &self.adapt_t2[t2_cursor];
                            let s2 = f16_to_f32(entry.s2_f16);
                            unpack_trits_5(&entry.trits_packed, self.group_size, &mut trits2_buf);
                            for c in 0..self.group_size {
                                row_slice[base + c] += s2 * (trits2_buf[c] as f32);
                            }
                            t2_cursor += 1;
                        }
                        while ref_cursor < self.adapt_refract.len()
                            && (self.adapt_refract[ref_cursor].group_in_chunk as usize) == g_idx
                        {
                            for &(idx, df16) in &self.adapt_refract[ref_cursor].items {
                                if (idx as usize) < self.group_size {
                                    row_slice[base + idx as usize] += f16_to_f32(df16);
                                }
                            }
                            ref_cursor += 1;
                        }
                    }
                    _ => {}
                }
            }
            invert_thermo_dim_lift(row_slice, signs, rot_dim, thermo_phase);
            let norm_fix = f16_to_f32(self.row_norm_fix_f16[r]);
            for x in row_slice.iter_mut() {
                *x *= norm_fix;
            }
        }
        out
    }

    /// Direct multiplication-free packed ternary GEMV over this chunk (`y[start_row + r]`):
    /// `x_rot` MUST already be `apply_thermo_dim_lift(x)`. Only addition/subtraction per trit!
    pub fn matvec_chunk_x_rot(&self, x_rot: &[f32], y_out: &mut [f32]) {
        let gpr = self.cols / self.group_size;
        let row_t1_bytes = self.cols.div_ceil(5);
        let group_t2_bytes = self.group_size.div_ceil(5);
        let bytes_per_group_even = self.group_size / 5;

        let mut t2_cursor = 0usize;
        let mut ref_cursor = 0usize;

        for r in 0..self.rows {
            let t1_row = &self.trits1_packed[r * row_t1_bytes..(r + 1) * row_t1_bytes];
            let mut acc_row = 0.0f64;

            // Decode plane-1 packed row bytes sequentially via static LUT (no inner multiply!).
            let mut col_idx = 0usize;
            let mut g_cur = 0usize;
            let mut g_next = self.group_size;
            let mut g_sum = 0.0f64;

            for &byte in t1_row {
                let trits = &TRIT_LUT[byte as usize];
                for k in 0..5 {
                    if col_idx >= self.cols {
                        break;
                    }
                    if col_idx == g_next {
                        acc_row += g_sum * (f16_to_f32(self.s1_f16[r * gpr + g_cur]) as f64);
                        g_cur += 1;
                        g_next += self.group_size;
                        g_sum = 0.0;
                    }
                    let t = trits[k];
                    let xv = x_rot[col_idx] as f64;
                    if t > 0 {
                        g_sum += xv;
                    } else if t < 0 {
                        g_sum -= xv;
                    }
                    col_idx += 1;
                }
            }
            if g_cur < gpr {
                acc_row += g_sum * (f16_to_f32(self.s1_f16[r * gpr + g_cur]) as f64);
            }
            let _ = bytes_per_group_even;

            for g in 0..gpr {
                let g_idx = r * gpr + g;
                let base = g * self.group_size;
                match self.mode_tag {
                    1 => {
                        let k = self.refract_k as usize;
                        let off = g_idx * k;
                        for j in 0..k {
                            let (idx, df16) = self.dense_refract[off + j];
                            if (idx as usize) < self.group_size {
                                acc_row +=
                                    (f16_to_f32(df16) as f64) * (x_rot[base + idx as usize] as f64);
                            }
                        }
                    }
                    2 => {
                        let s2 = f16_to_f32(self.dense_s2_f16[g_idx]) as f64;
                        let p_off = g_idx * group_t2_bytes;
                        let sum2 =
                            packed_group_dot_addsub(&self.dense_trits2_packed[p_off..p_off + group_t2_bytes], &x_rot[base..base + self.group_size]);
                        acc_row += s2 * sum2;
                    }
                    3 => {
                        while t2_cursor < self.adapt_t2.len()
                            && (self.adapt_t2[t2_cursor].group_in_chunk as usize) == g_idx
                        {
                            let entry = &self.adapt_t2[t2_cursor];
                            let s2 = f16_to_f32(entry.s2_f16) as f64;
                            let sum2 = packed_group_dot_addsub(
                                &entry.trits_packed,
                                &x_rot[base..base + self.group_size],
                            );
                            acc_row += s2 * sum2;
                            t2_cursor += 1;
                        }
                        while ref_cursor < self.adapt_refract.len()
                            && (self.adapt_refract[ref_cursor].group_in_chunk as usize) == g_idx
                        {
                            for &(idx, df16) in &self.adapt_refract[ref_cursor].items {
                                if (idx as usize) < self.group_size {
                                    acc_row += (f16_to_f32(df16) as f64)
                                        * (x_rot[base + idx as usize] as f64);
                                }
                            }
                            ref_cursor += 1;
                        }
                    }
                    _ => {}
                }
            }

            let nf = f16_to_f32(self.row_norm_fix_f16[r]) as f64;
            y_out[self.start_row + r] = (acc_row * nf) as f32;
        }
    }
}

#[inline]
fn packed_group_dot_addsub(packed: &[u8], x: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    let mut i = 0usize;
    for &byte in packed {
        let tr = &TRIT_LUT[byte as usize];
        for k in 0..5 {
            if i >= x.len() {
                return sum;
            }
            let t = tr[k];
            let xv = x[i] as f64;
            if t > 0 {
                sum += xv;
            } else if t < 0 {
                sum -= xv;
            }
            i += 1;
        }
    }
    sum
}

#[derive(Clone, Debug)]
pub struct AtqTensor {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub rot_dim: usize,
    pub thermo_phase: f32,
    pub rot_seed: u64,
    pub group_size: usize,
    pub mode_tag: u8,
    pub refract_k: u8,
    pub chunks: Vec<AtqChunk>,
    pub diagnostics: StackDiagnostics,
}

impl AtqTensor {
    pub fn wire_bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.payload_bytes_len() + 16).sum::<usize>() + 96
    }

    pub fn effective_bpw(&self) -> f64 {
        let elems = (self.rows * self.cols).max(1) as f64;
        (self.wire_bytes() as f64 * 8.0) / elems
    }

    pub fn decode_dense(&self) -> Vec<f32> {
        let signs = build_rademacher_signs(self.cols, self.rot_seed);
        let mut out = vec![0.0f32; self.rows * self.cols];
        for ch in &self.chunks {
            let dec = ch.decode_dense_chunk(&signs, self.rot_dim, self.thermo_phase);
            out[ch.start_row * self.cols..(ch.start_row + ch.rows) * self.cols]
                .copy_from_slice(&dec);
        }
        out
    }

    pub fn matvec_packed(&self, x: &[f32]) -> Vec<f32> {
        let signs = build_rademacher_signs(self.cols, self.rot_seed);
        let mut x_rot = x.to_vec();
        apply_thermo_dim_lift(&mut x_rot, &signs, self.rot_dim, self.thermo_phase);
        let mut y = vec![0.0f32; self.rows];
        for ch in &self.chunks {
            ch.matvec_chunk_x_rot(&x_rot, &mut y);
        }
        y
    }

    pub fn matvec_packed_batch(&self, xs: &[Vec<f32>], threads: usize) -> Vec<Vec<f32>> {
        let n = xs.len();
        if n == 0 {
            return Vec::new();
        }
        let signs = build_rademacher_signs(self.cols, self.rot_seed);
        let nw = threads.clamp(1, 32).min(n);
        let per = n.div_ceil(nw);
        let mut parts: Vec<Vec<Vec<f32>>> = Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for w in 0..nw {
                let start = w * per;
                if start >= n {
                    continue;
                }
                let end = (start + per).min(n);
                let signs_ref = &signs;
                hs.push(s.spawn(move || {
                    let mut out = Vec::with_capacity(end.saturating_sub(start));
                    let mut x_rot = vec![0.0f32; self.cols];
                    for x in &xs[start..end] {
                        x_rot.copy_from_slice(x);
                        apply_thermo_dim_lift(&mut x_rot, signs_ref, self.rot_dim, self.thermo_phase);
                        let mut y = vec![0.0f32; self.rows];
                        for ch in &self.chunks {
                            ch.matvec_chunk_x_rot(&x_rot, &mut y);
                        }
                        out.push(y);
                    }
                    out
                }));
            }
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });
        parts.into_iter().flatten().collect()
    }
}

struct GroupWork {
    raw_spike: f64,
    spec_res_rms: f64,
    s2_f16: u16,
    trits2_packed: Vec<u8>,
    refract_k4: Vec<(u8, u16)>,
}

/// Quantizes one row chunk (`c_rows x cols`) multi-threaded on CPU (`0` GPU required).
pub fn quantize_chunk_cpu(
    w_chunk: &[f32],
    start_row: usize,
    c_rows: usize,
    cols: usize,
    signs: &[f32],
    eff_rot_dim: usize,
    thermo_phase: f32,
    mode: AtqMode,
    seed: u64,
    threads: usize,
) -> Result<(AtqChunk, StackDiagnostics), String> {
    let gsize = mode.group_size();
    if cols % gsize != 0 {
        return Err(format!("cols {cols} not divisible by group_size {gsize}"));
    }
    let gpr = cols / gsize;
    let total_groups = c_rows * gpr;
    let n_threads = threads.clamp(1, 32).min(c_rows.max(1));
    let rows_per_worker = c_rows.div_ceil(n_threads);

    #[allow(clippy::type_complexity)]
    let mut row_results: Vec<(
        Vec<u16>,
        Vec<u16>,
        Vec<u8>,
        Vec<(u8, u16)>,
        Vec<u16>,
        Vec<u8>,
        Vec<GroupWork>,
    )> = Vec::with_capacity(n_threads);

    let scope_res: Result<(), String> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let r_s = tid * rows_per_worker;
            if r_s >= c_rows {
                continue;
            }
            let r_e = (r_s + rows_per_worker).min(c_rows);
            handles.push(scope.spawn(move || {
                let n_r = r_e.saturating_sub(r_s);
                let mut rnorms = Vec::with_capacity(n_r);
                let mut s1s = Vec::with_capacity(n_r * gpr);
                let mut t1_packed = Vec::with_capacity(n_r * cols.div_ceil(5));
                let mut d_ref = Vec::new();
                let mut d_s2 = Vec::new();
                let mut d_t2_p = Vec::new();
                let mut gwork = Vec::new();
                let is_adaptive = matches!(mode, AtqMode::TAdaptive { .. });
                if is_adaptive {
                    gwork.reserve(n_r * gpr);
                }

                let mut u_row = vec![0.0f32; cols];
                let mut rec_row = vec![0.0f32; cols];
                let mut trits1 = vec![0i8; gsize];
                let mut trits2 = vec![0i8; gsize];
                let mut trits_full = vec![0i8; cols];
                let mut resid_g = vec![0.0f32; gsize];

                for r in r_s..r_e {
                    let raw_row = &w_chunk[r * cols..(r + 1) * cols];
                    let orig_l2: f64 = raw_row.iter().map(|&x| (x as f64) * (x as f64)).sum();
                    let orig_l2_sqrt = orig_l2.sqrt();

                    u_row.copy_from_slice(raw_row);
                    apply_thermo_dim_lift(&mut u_row, signs, eff_rot_dim, thermo_phase);

                    for g in 0..gpr {
                        let base = g * gsize;
                        let ug = &u_row[base..base + gsize];
                        let (s1_16, s1_dec) = quantize_group_optimal_ternary(ug, &mut trits1);
                        s1s.push(s1_16);
                        trits_full[base..base + gsize].copy_from_slice(&trits1);

                        let mut res_sq = 0.0f64;
                        for c in 0..gsize {
                            let val = s1_dec * (trits1[c] as f32);
                            let res = ug[c] - val;
                            resid_g[c] = res;
                            rec_row[base + c] = val;
                            res_sq += (res as f64) * (res as f64);
                        }

                        match mode {
                            AtqMode::T1 { .. } => {}
                            AtqMode::T1Refract { top_k, .. } => {
                                let mut ord: Vec<(f32, usize)> =
                                    resid_g.iter().enumerate().map(|(i, &x)| (x.abs(), i)).collect();
                                ord.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                                for j in 0..top_k.min(gsize) {
                                    let idx = ord[j].1;
                                    let df16 = f32_to_f16(resid_g[idx]);
                                    rec_row[base + idx] += f16_to_f32(df16);
                                    d_ref.push((idx as u8, df16));
                                }
                            }
                            AtqMode::T2Dual { .. } => {
                                let (s2_16, s2_dec) =
                                    quantize_group_optimal_ternary(&resid_g, &mut trits2);
                                d_s2.push(s2_16);
                                pack_trits_5(&trits2, &mut d_t2_p);
                                for c in 0..gsize {
                                    rec_row[base + c] += s2_dec * (trits2[c] as f32);
                                }
                            }
                            AtqMode::TAdaptive { policy, .. } => {
                                let raw_g = &raw_row[base..base + gsize];
                                let mut raw_sq = 0.0f64;
                                let mut raw_max = 0.0f64;
                                for &rv in raw_g {
                                    let av = (rv as f64).abs();
                                    raw_sq += av * av;
                                    if av > raw_max {
                                        raw_max = av;
                                    }
                                }
                                let raw_rms = (raw_sq / (gsize as f64)).sqrt();
                                let raw_spike = raw_rms * (raw_max / (raw_rms + 1e-8));
                                let spec_rms = (res_sq / (gsize as f64)).sqrt();

                                let (s2_16, _) =
                                    quantize_group_optimal_ternary(&resid_g, &mut trits2);
                                let mut tp2 = Vec::with_capacity(gsize.div_ceil(5));
                                pack_trits_5(&trits2, &mut tp2);

                                let mut ref4 = Vec::new();
                                if matches!(
                                    policy,
                                    AdaptivePolicy::QitPerception {
                                        dual_channel: true,
                                        ..
                                    }
                                ) {
                                    let mut ord: Vec<(f32, usize)> = resid_g
                                        .iter()
                                        .enumerate()
                                        .map(|(i, &x)| (x.abs(), i))
                                        .collect();
                                    ord.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                                    for j in 0..4usize.min(gsize) {
                                        let idx = ord[j].1;
                                        ref4.push((idx as u8, f32_to_f16(resid_g[idx])));
                                    }
                                }

                                gwork.push(GroupWork {
                                    raw_spike,
                                    spec_res_rms: spec_rms,
                                    s2_f16: s2_16,
                                    trits2_packed: tp2,
                                    refract_k4: ref4,
                                });
                            }
                        }
                    }

                    pack_trits_5(&trits_full, &mut t1_packed);
                    let rec_l2: f64 = rec_row.iter().map(|&x| (x as f64) * (x as f64)).sum();
                    let rec_l2_sqrt = rec_l2.sqrt();
                    let fix = if rec_l2_sqrt > 1e-12 && orig_l2_sqrt > 0.0 {
                        (orig_l2_sqrt / rec_l2_sqrt).clamp(0.1, 10.0) as f32
                    } else {
                        1.0f32
                    };
                    rnorms.push(f32_to_f16(fix));
                }

                (rnorms, s1s, t1_packed, d_ref, d_s2, d_t2_p, gwork)
            }));
        }
        for h in handles {
            row_results.push(h.join().map_err(|_| "worker panicked".to_string())?);
        }
        Ok(())
    });
    scope_res?;

    let mut row_norm_fix_f16 = Vec::with_capacity(c_rows);
    let mut s1_f16 = Vec::with_capacity(total_groups);
    let mut trits1_packed = Vec::with_capacity(c_rows * cols.div_ceil(5));
    let mut dense_refract = Vec::new();
    let mut dense_s2_f16 = Vec::new();
    let mut dense_trits2_packed = Vec::new();
    let mut all_gwork = Vec::new();

    for (rn, s1, t1p, dr, ds2, dt2p, gw) in row_results {
        row_norm_fix_f16.extend_from_slice(&rn);
        s1_f16.extend_from_slice(&s1);
        trits1_packed.extend_from_slice(&t1p);
        dense_refract.extend_from_slice(&dr);
        dense_s2_f16.extend_from_slice(&ds2);
        dense_trits2_packed.extend_from_slice(&dt2p);
        all_gwork.extend(gw);
    }

    let mut diag = StackDiagnostics::default();
    let mut adapt_t2 = Vec::new();
    let mut adapt_refract = Vec::new();

    if let AtqMode::TAdaptive {
        upgrade_fraction,
        policy,
        ..
    } = mode
    {
        let m_target = ((total_groups as f64) * upgrade_fraction).round() as usize;
        let m_target = m_target.min(total_groups);

        let mut scores = vec![0.0f64; total_groups];
        let mut is_outlier_preferred = vec![false; total_groups];

        match policy {
            AdaptivePolicy::QitPerception {
                order,
                mask,
                dual_channel,
            } => {
                let mut w_idx = 0usize;
                let mut pos = 0usize;
                while pos < total_groups {
                    let end = (pos + SLOTS).min(total_groups);
                    let w_len = end - pos;
                    let mut view_a = [0.0f64; SLOTS];
                    let mut view_b = [0.0f64; SLOTS];
                    let mut sum_a = 0.0f64;
                    let mut sum_b = 0.0f64;
                    for j in 0..w_len {
                        let a = all_gwork[pos + j].raw_spike.max(1e-12);
                        let b = all_gwork[pos + j].spec_res_rms.max(1e-12);
                        view_a[j] = a;
                        view_b[j] = b;
                        sum_a += a;
                        sum_b += b * b;
                    }
                    let mean_a = (sum_a / (w_len as f64)).max(1e-12);
                    let mean_b = ((sum_b / (w_len as f64)).sqrt()).max(1e-12);
                    for j in w_len..SLOTS {
                        view_a[j] = mean_a;
                        view_b[j] = mean_b;
                    }
                    let win_err = sum_b.sqrt().max(1e-12);
                    let rep = qpe::evolve(
                        &view_a,
                        &view_b,
                        order,
                        mask,
                        3,
                        seed ^ ((w_idx as u64).wrapping_add(start_row as u64)),
                    )
                    .map_err(|e| format!("qit_perception_engine error: {e}"))?;

                    let n_before = diag.windows_evaluated as f64;
                    diag.windows_evaluated += 1;
                    let n_after = diag.windows_evaluated as f64;
                    diag.mean_fidelity = (diag.mean_fidelity * n_before + rep.fidelity) / n_after;
                    diag.mean_mutual_info =
                        (diag.mean_mutual_info * n_before + rep.mutual_info) / n_after;
                    diag.mean_coherent_info =
                        (diag.mean_coherent_info * n_before + rep.coherent_info) / n_after;
                    diag.mean_bath_temp =
                        (diag.mean_bath_temp * n_before + rep.bath_temp) / n_after;
                    diag.max_trace_err = diag.max_trace_err.max(rep.max_trace_err);
                    diag.max_herm_err = diag.max_herm_err.max(rep.max_herm_err);
                    diag.max_kraus_err = diag.max_kraus_err.max(rep.max_kraus_err);
                    diag.max_chem_err = diag.max_chem_err.max(rep.max_chem_err);
                    diag.max_simplex_err = diag.max_simplex_err.max(rep.max_simplex_err);

                    let coh_gain = 0.70 + 0.30 * rep.fidelity;
                    for j in 0..w_len {
                        let gi = pos + j;
                        scores[gi] = win_err
                            * coh_gain
                            * rep.allocation[j]
                            * (1.0 + 0.85 * rep.repair_flux[j]);
                        if dual_channel && rep.parallax[j] > 0.28 {
                            is_outlier_preferred[gi] = true;
                        }
                    }
                    pos = end;
                    w_idx += 1;
                }
            }
            AdaptivePolicy::ClassicalResidual => {
                for i in 0..total_groups {
                    scores[i] = all_gwork[i].spec_res_rms;
                }
            }
            AdaptivePolicy::ClassicalVariance => {
                for i in 0..total_groups {
                    scores[i] = all_gwork[i].raw_spike;
                }
            }
            AdaptivePolicy::ClassicalDualView => {
                for i in 0..total_groups {
                    scores[i] = all_gwork[i].raw_spike * all_gwork[i].spec_res_rms;
                }
            }
            AdaptivePolicy::UniformStrided => {
                if m_target > 0 {
                    for s in 0..m_target {
                        let gi = (s * total_groups) / m_target;
                        scores[gi] = 1.0 + ((total_groups - s) as f64) * 1e-6;
                    }
                }
            }
        }

        let mut ranked: Vec<(f64, usize)> = scores
            .iter()
            .enumerate()
            .map(|(i, &sc)| (sc, i))
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let dual_mode = matches!(
            policy,
            AdaptivePolicy::QitPerception {
                dual_channel: true,
                ..
            }
        );

        let group_p_len = gsize.div_ceil(5);
        // Each T2 entry costs 4 (u32 idx) + 2 (u16 s2) + 2 (u16 len) + 26 = 34 bytes.
        // Each Refract K=4 entry costs 4 (u32 idx) + 1 (k) + 4*3 (12) = 17 bytes.
        let t2_entry_bytes = 8 + group_p_len;
        let ref_entry_bytes = 5 + 4 * 3;
        let byte_budget = m_target * t2_entry_bytes;

        if !dual_mode {
            let mut chosen: Vec<usize> = ranked.iter().take(m_target).map(|x| x.1).collect();
            chosen.sort_unstable();
            diag.t2_groups_upgraded = chosen.len();
            for gi in chosen {
                adapt_t2.push(AdaptiveT2Entry {
                    group_in_chunk: gi as u32,
                    s2_f16: all_gwork[gi].s2_f16,
                    trits_packed: std::mem::take(&mut all_gwork[gi].trits2_packed),
                });
            }
        } else {
            let mut spent = 0usize;
            let mut chosen_t2 = Vec::new();
            let mut chosen_ref = Vec::new();
            for &(_, gi) in &ranked {
                if is_outlier_preferred[gi] {
                    if spent + ref_entry_bytes <= byte_budget {
                        spent += ref_entry_bytes;
                        chosen_ref.push(gi);
                    }
                } else if spent + t2_entry_bytes <= byte_budget {
                    spent += t2_entry_bytes;
                    chosen_t2.push(gi);
                }
                if spent + ref_entry_bytes > byte_budget {
                    break;
                }
            }
            chosen_t2.sort_unstable();
            chosen_ref.sort_unstable();
            diag.t2_groups_upgraded = chosen_t2.len();
            diag.refract_groups_upgraded = chosen_ref.len();
            for gi in chosen_t2 {
                adapt_t2.push(AdaptiveT2Entry {
                    group_in_chunk: gi as u32,
                    s2_f16: all_gwork[gi].s2_f16,
                    trits_packed: std::mem::take(&mut all_gwork[gi].trits2_packed),
                });
            }
            for gi in chosen_ref {
                adapt_refract.push(AdaptiveRefractEntry {
                    group_in_chunk: gi as u32,
                    items: std::mem::take(&mut all_gwork[gi].refract_k4),
                });
            }
        }

        // Recompute row_norm_fix_f16 cleanly with exact upgraded planes!
        let signs_l2 = 1.0f64;
        let _ = signs_l2;
        let pre_chunk = AtqChunk {
            start_row,
            rows: c_rows,
            cols,
            group_size: gsize,
            mode_tag: mode.mode_tag(),
            refract_k: mode.refract_k(),
            row_norm_fix_f16: vec![f32_to_f16(1.0); c_rows],
            s1_f16: s1_f16.clone(),
            trits1_packed: trits1_packed.clone(),
            dense_refract: Vec::new(),
            dense_s2_f16: Vec::new(),
            dense_trits2_packed: Vec::new(),
            adapt_t2: adapt_t2.clone(),
            adapt_refract: adapt_refract.clone(),
        };
        let dec_no_fix = pre_chunk.decode_dense_chunk(signs, eff_rot_dim, thermo_phase);
        for r in 0..c_rows {
            let orig_l2: f64 = w_chunk[r * cols..(r + 1) * cols]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum();
            let rec_l2: f64 = dec_no_fix[r * cols..(r + 1) * cols]
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum();
            let fix = if rec_l2 > 1e-24 && orig_l2 > 0.0 {
                (orig_l2.sqrt() / rec_l2.sqrt()).clamp(0.1, 10.0) as f32
            } else {
                1.0f32
            };
            row_norm_fix_f16[r] = f32_to_f16(fix);
        }
    }

    Ok((
        AtqChunk {
            start_row,
            rows: c_rows,
            cols,
            group_size: gsize,
            mode_tag: mode.mode_tag(),
            refract_k: mode.refract_k(),
            row_norm_fix_f16,
            s1_f16,
            trits1_packed,
            dense_refract,
            dense_s2_f16,
            dense_trits2_packed,
            adapt_t2,
            adapt_refract,
        },
        diag,
    ))
}

pub fn quantize_matrix_cpu(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    mode: AtqMode,
    seed: u64,
    threads: usize,
) -> Result<AtqTensor, String> {
    if w.len() != rows * cols {
        return Err(format!("matrix {name} len {} != {}*{}", w.len(), rows, cols));
    }
    let eff_rot = effective_rot_dim(mode.rot_dim(), cols);
    let thermo_phase = if mode.thermo_lift() {
        DEFAULT_BATH_PHASE
    } else {
        0.0
    };
    let signs = build_rademacher_signs(cols, seed);
    let ch_rows = chunk_rows.max(1);
    let mut chunks = Vec::new();
    let mut diag = StackDiagnostics::default();

    let mut r = 0usize;
    while r < rows {
        let act = (rows - r).min(ch_rows);
        let (ch, c_diag) = quantize_chunk_cpu(
            &w[r * cols..(r + act) * cols],
            r,
            act,
            cols,
            &signs,
            eff_rot,
            thermo_phase,
            mode,
            seed ^ (r as u64),
            threads,
        )?;
        diag.merge(&c_diag);
        chunks.push(ch);
        r += act;
    }

    Ok(AtqTensor {
        name: name.to_string(),
        rows,
        cols,
        rot_dim: eff_rot,
        thermo_phase,
        rot_seed: seed,
        group_size: mode.group_size(),
        mode_tag: mode.mode_tag(),
        refract_k: mode.refract_k(),
        chunks,
        diagnostics: diag,
    })
}

// ─────────────────────── Chunked Disk-to-Disk Streaming Writer & Reader ───────────────────────

fn write_framed_record(w: &mut impl Write, payload: &[u8]) -> Result<(), String> {
    let len_le = (payload.len() as u64).to_le_bytes();
    let mut buf = Vec::with_capacity(8 + payload.len());
    buf.extend_from_slice(&len_le);
    buf.extend_from_slice(payload);
    let crc = oq::checksum(&buf);
    w.write_all(&buf).map_err(|e| e.to_string())?;
    w.write_all(&crc.to_le_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

fn read_framed_record(r: &mut impl Read) -> Result<Vec<u8>, String> {
    let len = rd_u64(r)? as usize;
    if len > 512 * 1024 * 1024 {
        return Err(format!("framed ATQ1 record too large ({len} B)"));
    }
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload).map_err(|e| e.to_string())?;
    let expected_crc = rd_u64(r)?;
    let mut buf = Vec::with_capacity(8 + len);
    buf.extend_from_slice(&(len as u64).to_le_bytes());
    buf.extend_from_slice(&payload);
    let got_crc = oq::checksum(&buf);
    if got_crc != expected_crc {
        return Err(format!(
            "ATQ1 record CRC mismatch: got {got_crc:#x}, expected {expected_crc:#x}"
        ));
    }
    Ok(payload)
}

fn rd_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn rd_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}
fn rd_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn rd_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn rd_f32(r: &mut impl Read) -> Result<f32, String> {
    Ok(f32::from_bits(rd_u32(r)?))
}

#[allow(clippy::too_many_arguments)]
fn encode_tensor_header(
    name: &str,
    kind: u8,
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    num_chunks: usize,
    rot_dim: usize,
    thermo_phase: f32,
    rot_seed: u64,
    group_size: usize,
    mode_tag: u8,
    refract_k: u8,
    raw_dims: &[usize],
) -> Vec<u8> {
    let mut h = Vec::new();
    let nb = name.as_bytes();
    h.extend_from_slice(&(nb.len() as u32).to_le_bytes());
    h.extend_from_slice(nb);
    h.push(kind);
    if kind == 0 {
        h.extend_from_slice(&(rows as u32).to_le_bytes());
        h.extend_from_slice(&(cols as u32).to_le_bytes());
        h.extend_from_slice(&(chunk_rows as u32).to_le_bytes());
        h.extend_from_slice(&(num_chunks as u32).to_le_bytes());
        h.extend_from_slice(&(rot_dim as u16).to_le_bytes());
        h.extend_from_slice(&thermo_phase.to_le_bytes());
        h.extend_from_slice(&rot_seed.to_le_bytes());
        h.extend_from_slice(&(group_size as u16).to_le_bytes());
        h.push(mode_tag);
        h.push(refract_k);
    } else {
        h.push(raw_dims.len() as u8);
        for &d in raw_dims {
            h.extend_from_slice(&(d as u64).to_le_bytes());
        }
    }
    h
}

pub struct AtqStreamWriter {
    dest_path: std::path::PathBuf,
    tmp_path: std::path::PathBuf,
    writer: Option<BufWriter<File>>,
    tensor_count: u32,
}

impl AtqStreamWriter {
    pub fn create(dest_path: &Path) -> Result<Self, String> {
        if dest_path.exists() || fs::symlink_metadata(dest_path).is_ok() {
            return Err(format!(
                "refusing to overwrite existing destination {}",
                dest_path.display()
            ));
        }
        if let Some(parent) = dest_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let pid = std::process::id();
        let file_name = dest_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("out.atq");
        let tmp_path = dest_path.with_file_name(format!(".{file_name}.tmp.{pid}"));
        let f = File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, f);
        writer.write_all(ATQ_MAGIC).map_err(|e| e.to_string())?;
        writer.write_all(&ATQ_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?; // patched tensor_count
        writer.write_all(&0u64.to_le_bytes()).map_err(|e| e.to_string())?; // patched header_crc64
        Ok(Self {
            dest_path: dest_path.to_path_buf(),
            tmp_path,
            writer: Some(writer),
            tensor_count: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_2d_tensor(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        chunk_rows: usize,
        num_chunks: usize,
        rot_dim: usize,
        thermo_phase: f32,
        rot_seed: u64,
        group_size: usize,
        mode_tag: u8,
        refract_k: u8,
    ) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("writer closed")?;
        let hdr = encode_tensor_header(
            name,
            0,
            rows,
            cols,
            chunk_rows,
            num_chunks,
            rot_dim,
            thermo_phase,
            rot_seed,
            group_size,
            mode_tag,
            refract_k,
            &[],
        );
        write_framed_record(w, &hdr)?;
        self.tensor_count += 1;
        Ok(())
    }

    pub fn write_chunk(&mut self, chunk: &AtqChunk) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("writer closed")?;
        let payload = chunk.serialize_payload();
        write_framed_record(w, &payload)
    }

    pub fn write_raw_tensor(
        &mut self,
        name: &str,
        dims: &[usize],
        data: &[f32],
    ) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("writer closed")?;
        let hdr = encode_tensor_header(name, 1, 0, 0, 0, 1, 0, 0.0, 0, 0, 0, 0, dims);
        write_framed_record(w, &hdr)?;
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        write_framed_record(w, &raw)?;
        self.tensor_count += 1;
        Ok(())
    }

    pub fn write_in_memory_tensor(&mut self, t: &AtqTensor) -> Result<(), String> {
        let ch_rows = t.chunks.first().map(|c| c.rows).unwrap_or(t.rows);
        self.begin_2d_tensor(
            &t.name,
            t.rows,
            t.cols,
            ch_rows,
            t.chunks.len(),
            t.rot_dim,
            t.thermo_phase,
            t.rot_seed,
            t.group_size,
            t.mode_tag,
            t.refract_k,
        )?;
        for c in &t.chunks {
            self.write_chunk(c)?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64, String> {
        let mut w = self.writer.take().ok_or("writer already finished")?;
        w.flush().map_err(|e| e.to_string())?;
        let mut f = w.into_inner().map_err(|e| e.to_string())?;
        let end_pos = f.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;

        let mut hdr_prefix = [0u8; 12];
        hdr_prefix[0..4].copy_from_slice(ATQ_MAGIC);
        hdr_prefix[4..8].copy_from_slice(&ATQ_VERSION.to_le_bytes());
        hdr_prefix[8..12].copy_from_slice(&self.tensor_count.to_le_bytes());
        let crc = oq::checksum(&hdr_prefix);

        f.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
        f.write_all(&self.tensor_count.to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(&crc.to_le_bytes()).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
        drop(f);

        if self.dest_path.exists() {
            let _ = fs::remove_file(&self.tmp_path);
            return Err("destination appeared before atomic rename".into());
        }
        fs::rename(&self.tmp_path, &self.dest_path).map_err(|e| e.to_string())?;
        Ok(end_pos)
    }
}

impl Drop for AtqStreamWriter {
    fn drop(&mut self) {
        if self.writer.is_some() {
            self.writer.take();
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

#[derive(Clone, Debug)]
pub struct AtqVerifyStats {
    pub tensors: usize,
    pub chunks: usize,
    pub archive_bytes: u64,
    pub decoded_params: u64,
    pub decoded_f32_bytes: u64,
    pub raw_f32_tensors: usize,
}

/// Checks if a path starts with the `ATQ1` magic bytes.
pub fn is_atq_file(path: &Path) -> Result<bool, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut m = [0u8; 4];
    match f.read_exact(&mut m) {
        Ok(()) => Ok(&m == ATQ_MAGIC),
        Err(_) => Ok(false),
    }
}

/// Blind streaming verification (`O(chunk_rows)` memory): checks every CRC-64,
/// decodes every row chunk into finite `f32` values without original weights,
/// and drops chunk RAM immediately.
pub fn verify_atq_stream(path: &Path) -> Result<AtqVerifyStats, String> {
    let meta = fs::metadata(path).map_err(|e| e.to_string())?;
    let file_len = meta.len();
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);

    let mut hdr_prefix = [0u8; 12];
    r.read_exact(&mut hdr_prefix).map_err(|e| e.to_string())?;
    if &hdr_prefix[0..4] != ATQ_MAGIC {
        return Err("bad ATQ1 magic".into());
    }
    let ver = u32::from_le_bytes(hdr_prefix[4..8].try_into().unwrap());
    if ver != ATQ_VERSION {
        return Err(format!("unsupported ATQ1 version {ver}"));
    }
    let tensor_count = u32::from_le_bytes(hdr_prefix[8..12].try_into().unwrap()) as usize;
    let hdr_crc = rd_u64(&mut r)?;
    if oq::checksum(&hdr_prefix) != hdr_crc {
        return Err("ATQ1 header CRC mismatch".into());
    }

    let mut total_chunks = 0usize;
    let mut decoded_params = 0u64;
    let mut raw_f32_tensors = 0usize;

    for _ in 0..tensor_count {
        let th_bytes = read_framed_record(&mut r)?;
        let mut tr = Cursor::new(&th_bytes);
        let nlen = rd_u32(&mut tr)? as usize;
        let mut nb = vec![0u8; nlen];
        tr.read_exact(&mut nb).map_err(|e| e.to_string())?;
        let name = String::from_utf8(nb).map_err(|e| e.to_string())?;
        let kind = rd_u8(&mut tr)?;
        if kind == 1 {
            let rank = rd_u8(&mut tr)? as usize;
            let mut elems = 1u64;
            for _ in 0..rank {
                elems *= rd_u64(&mut tr)?;
            }
            if tr.position() as usize != th_bytes.len() {
                return Err(format!("trailing bytes in raw header {name}"));
            }
            let payload = read_framed_record(&mut r)?;
            if payload.len() != (elems as usize) * 4 {
                return Err(format!("raw tensor {name} size mismatch"));
            }
            for ch in payload.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                if !v.is_finite() {
                    return Err(format!("nonfinite value in raw tensor {name}"));
                }
            }
            decoded_params += elems;
            raw_f32_tensors += 1;
            total_chunks += 1;
        } else if kind == 0 {
            let rows = rd_u32(&mut tr)? as usize;
            let cols = rd_u32(&mut tr)? as usize;
            let _chunk_rows = rd_u32(&mut tr)? as usize;
            let num_chunks = rd_u32(&mut tr)? as usize;
            let rot_dim = rd_u16(&mut tr)? as usize;
            let thermo_phase = rd_f32(&mut tr)?;
            let rot_seed = rd_u64(&mut tr)?;
            let group_size = rd_u16(&mut tr)? as usize;
            let mode_tag = rd_u8(&mut tr)?;
            let refract_k = rd_u8(&mut tr)?;
            if tr.position() as usize != th_bytes.len() {
                return Err(format!("trailing bytes in tensor header {name}"));
            }
            let signs = build_rademacher_signs(cols, rot_seed);
            let mut seen_rows = 0usize;
            for _ in 0..num_chunks {
                let cp = read_framed_record(&mut r)?;
                let ch = AtqChunk::deserialize_payload(
                    &cp,
                    seen_rows,
                    cols,
                    group_size,
                    mode_tag,
                    refract_k,
                )?;
                let dec = ch.decode_dense_chunk(&signs, rot_dim, thermo_phase);
                if dec.iter().any(|x| !x.is_finite()) {
                    return Err(format!("nonfinite decoded weights in {name}"));
                }
                seen_rows += ch.rows;
                total_chunks += 1;
            }
            if seen_rows != rows {
                return Err(format!(
                    "tensor {name} row count mismatch: decoded {seen_rows}, expected {rows}"
                ));
            }
            decoded_params += (rows as u64) * (cols as u64);
        } else {
            return Err(format!("unknown tensor kind {kind} in {name}"));
        }
    }

    let pos = r.stream_position().map_err(|e| e.to_string())?;
    if pos != file_len {
        return Err(format!(
            "ATQ1 trailing bytes at end of archive: pos={pos}, len={file_len}"
        ));
    }

    Ok(AtqVerifyStats {
        tensors: tensor_count,
        chunks: total_chunks,
        archive_bytes: file_len,
        decoded_params,
        decoded_f32_bytes: decoded_params * 4,
        raw_f32_tensors,
    })
}

pub fn read_atq_file(path: &Path) -> Result<Vec<AtqTensor>, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);
    let mut hdr_prefix = [0u8; 12];
    r.read_exact(&mut hdr_prefix).map_err(|e| e.to_string())?;
    if &hdr_prefix[0..4] != ATQ_MAGIC {
        return Err("bad ATQ1 magic".into());
    }
    let tensor_count = u32::from_le_bytes(hdr_prefix[8..12].try_into().unwrap()) as usize;
    let hdr_crc = rd_u64(&mut r)?;
    if oq::checksum(&hdr_prefix) != hdr_crc {
        return Err("ATQ1 header CRC mismatch".into());
    }
    let mut out = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let th_bytes = read_framed_record(&mut r)?;
        let mut tr = Cursor::new(&th_bytes);
        let nlen = rd_u32(&mut tr)? as usize;
        let mut nb = vec![0u8; nlen];
        tr.read_exact(&mut nb).map_err(|e| e.to_string())?;
        let name = String::from_utf8(nb).map_err(|e| e.to_string())?;
        let kind = rd_u8(&mut tr)?;
        if kind == 1 {
            let rank = rd_u8(&mut tr)? as usize;
            for _ in 0..rank {
                let _ = rd_u64(&mut tr)?;
            }
            let _ = read_framed_record(&mut r)?;
            continue;
        }
        let rows = rd_u32(&mut tr)? as usize;
        let cols = rd_u32(&mut tr)? as usize;
        let _chunk_rows = rd_u32(&mut tr)? as usize;
        let num_chunks = rd_u32(&mut tr)? as usize;
        let rot_dim = rd_u16(&mut tr)? as usize;
        let thermo_phase = rd_f32(&mut tr)?;
        let rot_seed = rd_u64(&mut tr)?;
        let group_size = rd_u16(&mut tr)? as usize;
        let mode_tag = rd_u8(&mut tr)?;
        let refract_k = rd_u8(&mut tr)?;

        let mut chunks = Vec::with_capacity(num_chunks);
        let mut seen = 0usize;
        for _ in 0..num_chunks {
            let cp = read_framed_record(&mut r)?;
            let ch = AtqChunk::deserialize_payload(&cp, seen, cols, group_size, mode_tag, refract_k)?;
            seen += ch.rows;
            chunks.push(ch);
        }
        out.push(AtqTensor {
            name,
            rows,
            cols,
            rot_dim,
            thermo_phase,
            rot_seed,
            group_size,
            mode_tag,
            refract_k,
            chunks,
            diagnostics: StackDiagnostics::default(),
        });
    }
    Ok(out)
}

pub fn write_atq_tensors(path: &Path, tensors: &[AtqTensor]) -> Result<u64, String> {
    let mut w = AtqStreamWriter::create(path)?;
    for t in tensors {
        w.write_in_memory_tensor(t)?;
    }
    w.finish()
}

// ─────────────────────── Streaming Shard / Model Quantization Pipeline ───────────────────────

#[derive(Clone, Debug)]
pub struct StreamingShardStats {
    pub mat_2d_tensors: usize,
    pub raw_other_tensors: usize,
    pub total_params: u64,
    pub archive_bytes: u64,
    pub peak_rss_mib: f64,
    pub wall_sec: f64,
}

/// Streams ONE entire `.safetensors` shard from disk in bounded `chunk_rows` slices
/// straight to an `.atq` archive on disk using constant `O(chunk_rows)` RAM!
pub fn stream_quantize_shard_to_atq(
    shard_path: &Path,
    out_atq: &Path,
    chunk_rows: usize,
    mode: AtqMode,
    seed: u64,
    threads: usize,
) -> Result<StreamingShardStats, String> {
    let t0 = std::time::Instant::now();
    let hdr = read_safetensors_header(shard_path)?;
    let (mats, others) = classify_shard_tensors(&hdr);
    let mut writer = AtqStreamWriter::create(out_atq)?;
    let ch_rows = chunk_rows.max(1);
    let mut total_params = 0u64;

    for (ti, name) in mats.iter().enumerate() {
        let meta = hdr.tensors.get(name).unwrap();
        let rows = meta.shape[0];
        let cols = meta.shape[1];
        let dtype = meta.dtype.clone();
        let eff_rot = effective_rot_dim(mode.rot_dim(), cols);
        let thermo_phase = if mode.thermo_lift() && eff_rot >= 2 {
            DEFAULT_BATH_PHASE
        } else {
            0.0
        };
        let t_seed = seed ^ splitmix64(ti as u64 + 1);
        let signs = build_rademacher_signs(cols, t_seed);
        let num_chunks = rows.div_ceil(ch_rows);
        writer.begin_2d_tensor(
            name,
            rows,
            cols,
            ch_rows,
            num_chunks,
            eff_rot,
            thermo_phase,
            t_seed,
            mode.group_size(),
            mode.mode_tag(),
            mode.refract_k(),
        )?;
        let mut r = 0usize;
        while r < rows {
            let act = (rows - r).min(ch_rows);
            let (chunk_f32, _, _) = read_2d_row_chunk_from_file(
                shard_path.parent().unwrap_or_else(|| Path::new(".")),
                shard_path,
                &hdr,
                None,
                name,
                rows,
                cols,
                &dtype,
                r,
                act,
            )?;
            let (atq_ch, _) = quantize_chunk_cpu(
                &chunk_f32,
                r,
                act,
                cols,
                &signs,
                eff_rot,
                thermo_phase,
                mode,
                t_seed ^ (r as u64),
                threads,
            )?;
            writer.write_chunk(&atq_ch)?;
            r += act;
        }
        total_params += (rows as u64) * (cols as u64);
    }

    for name in &others {
        let (vals, shape) = read_small_tensor_f32(shard_path, &hdr, name)?;
        writer.write_raw_tensor(name, &shape, &vals)?;
        total_params += vals.len() as u64;
    }

    let archive_bytes = writer.finish()?;
    Ok(StreamingShardStats {
        mat_2d_tensors: mats.len(),
        raw_other_tensors: others.len(),
        total_params,
        archive_bytes,
        peak_rss_mib: read_vm_hwm_mib(),
        wall_sec: t0.elapsed().as_secs_f64(),
    })
}

pub fn stream_quantize_model_shards_to_atq(
    model_dir: &Path,
    out_atq: &Path,
    chunk_rows: usize,
    mode: AtqMode,
    seed: u64,
    threads: usize,
    shard_filter: Option<&str>,
) -> Result<StreamingShardStats, String> {
    if let Some(sf) = shard_filter {
        let sp = model_dir.join(sf);
        return stream_quantize_shard_to_atq(&sp, out_atq, chunk_rows, mode, seed, threads);
    }
    let t0 = std::time::Instant::now();
    let idx = ModelIndex::open(model_dir)?;
    let shards: BTreeSet<String> = idx.weight_map.values().cloned().collect();
    let mut writer = AtqStreamWriter::create(out_atq)?;
    let ch_rows = chunk_rows.max(1);
    let mut mat_cnt = 0usize;
    let mut raw_cnt = 0usize;
    let mut total_params = 0u64;

    for (si, shard_rel) in shards.iter().enumerate() {
        let sp = model_dir.join(shard_rel);
        let hdr = read_safetensors_header(&sp)?;
        let (mats, others) = classify_shard_tensors(&hdr);
        for (ti, name) in mats.iter().enumerate() {
            let meta = hdr.tensors.get(name).unwrap();
            let rows = meta.shape[0];
            let cols = meta.shape[1];
            let dtype = meta.dtype.clone();
            let eff_rot = effective_rot_dim(mode.rot_dim(), cols);
            let thermo_phase = if mode.thermo_lift() && eff_rot >= 2 {
                DEFAULT_BATH_PHASE
            } else {
                0.0
            };
            let t_seed = seed ^ splitmix64(((si as u64) << 16) + ti as u64 + 1);
            let signs = build_rademacher_signs(cols, t_seed);
            let num_chunks = rows.div_ceil(ch_rows);
            writer.begin_2d_tensor(
                name,
                rows,
                cols,
                ch_rows,
                num_chunks,
                eff_rot,
                thermo_phase,
                t_seed,
                mode.group_size(),
                mode.mode_tag(),
                mode.refract_k(),
            )?;
            let mut r = 0usize;
            while r < rows {
                let act = (rows - r).min(ch_rows);
                let (chunk_f32, _, _) = read_2d_row_chunk_from_file(
                    model_dir,
                    &sp,
                    &hdr,
                    None,
                    name,
                    rows,
                    cols,
                    &dtype,
                    r,
                    act,
                )?;
                let (atq_ch, _) = quantize_chunk_cpu(
                    &chunk_f32,
                    r,
                    act,
                    cols,
                    &signs,
                    eff_rot,
                    thermo_phase,
                    mode,
                    t_seed ^ (r as u64),
                    threads,
                )?;
                writer.write_chunk(&atq_ch)?;
                r += act;
            }
            total_params += (rows as u64) * (cols as u64);
            mat_cnt += 1;
        }
        for name in &others {
            let (vals, shape) = read_small_tensor_f32(&sp, &hdr, name)?;
            writer.write_raw_tensor(name, &shape, &vals)?;
            total_params += vals.len() as u64;
            raw_cnt += 1;
        }
    }
    let archive_bytes = writer.finish()?;
    Ok(StreamingShardStats {
        mat_2d_tensors: mat_cnt,
        raw_other_tensors: raw_cnt,
        total_params,
        archive_bytes,
        peak_rss_mib: read_vm_hwm_mib(),
        wall_sec: t0.elapsed().as_secs_f64(),
    })
}

/// Reads ground-truth OS peak RSS (`VmHWM:` in MiB) from `/proc/self/status`.
pub fn read_vm_hwm_mib() -> f64 {
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb_str = rest.trim().trim_end_matches("kB").trim();
                if let Ok(kb) = kb_str.parse::<f64>() {
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}

// ─────────────────────── Cascaded SwiGLU Evaluator & Activation Probes ───────────────────────

#[inline]
pub fn swiglu_elem(g: f32, u: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + (-g).clamp(-30.0, 30.0).exp());
    (g * sig * u).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
}

pub fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

pub fn nmse_f64(ref_v: &[f32], cand_v: &[f32]) -> f64 {
    let mut err = 0.0f64;
    let mut norm = 0.0f64;
    for (&r, &c) in ref_v.iter().zip(cand_v.iter()) {
        let d = (r as f64) - (c as f64);
        err += d * d;
        norm += (r as f64) * (r as f64);
    }
    err / norm.max(1e-18)
}

pub fn dense_matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

/// Deterministic real-scale `32`-probe activation set in `R^4096` (`rms = 1.0`,
/// mixing Gaussian background + realistic heavy-tailed outlier channels).
pub fn glm_activation_probes() -> &'static Vec<Vec<f32>> {
    static PROBES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    PROBES.get_or_init(|| {
        let dim = 4096usize;
        let mut out = Vec::with_capacity(32);
        for p in 0..32usize {
            let mut s = 0x5eed_0001u64 ^ splitmix64(p as u64 + 17);
            let mut v = Vec::with_capacity(dim);
            let mut i = 0;
            while i < dim {
                s = splitmix64(s);
                let u1 = (((s >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-9);
                s = splitmix64(s);
                let u2 = ((s >> 11) as f64) / ((1u64 << 53) as f64);
                let r = (-2.0 * u1.ln()).sqrt();
                let th = std::f64::consts::TAU * u2;
                v.push((r * th.cos()) as f32);
                if i + 1 < dim {
                    v.push((r * th.sin()) as f32);
                }
                i += 2;
            }
            // Inject sparse realistic outlier spikes (~2% of channels) before RMS=1 normalization.
            for k in (0..dim).step_by(53) {
                let idx = (k + p * 19) % dim;
                v[idx] *= 4.5;
            }
            let rms = ((v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()) / (dim as f64))
                .sqrt();
            let inv = (1.0 / rms) as f32;
            for x in &mut v {
                *x *= inv;
            }
            out.push(v);
        }
        out
    })
}

#[derive(Clone, Debug)]
pub struct SwigluEvalReport {
    pub gate_cos: f64,
    pub up_cos: f64,
    pub down_cos: f64,
    pub mean_bidir_kl: f64,
    pub swiglu_cos: f64,
    pub swiglu_nmse: f64,
    pub gemv_packed_sec: f64,
    pub max_packed_vs_dense_err: f64,
}

#[derive(Clone, Debug)]
pub struct ExpertReference {
    pub layer: usize,
    pub expert: usize,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub ref_outputs: Vec<Vec<f32>>,
}

pub fn build_expert_reference(
    layer: usize,
    expert: usize,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    threads: usize,
) -> ExpertReference {
    let probes = glm_activation_probes();
    let n = probes.len();
    let nw = threads.clamp(1, 32).min(n);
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
            let g_ref = &gate;
            let u_ref = &up;
            let d_ref = &down;
            hs.push(s.spawn(move || {
                probes[st..en]
                    .iter()
                    .map(|x| {
                        let g = dense_matvec(g_ref, 2048, 4096, x);
                        let u = dense_matvec(u_ref, 2048, 4096, x);
                        let mut mid = vec![0.0f32; 2048];
                        for i in 0..2048 {
                            mid[i] = swiglu_elem(g[i], u[i]);
                        }
                        dense_matvec(d_ref, 4096, 2048, &mid)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });
    let ref_outputs: Vec<Vec<f32>> = parts.into_iter().flatten().collect();
    ExpertReference {
        layer,
        expert,
        gate,
        up,
        down,
        ref_outputs,
    }
}

pub fn evaluate_quantized_expert(
    rf: &ExpertReference,
    gate_t: &AtqTensor,
    up_t: &AtqTensor,
    down_t: &AtqTensor,
    threads: usize,
) -> SwigluEvalReport {
    let g_dec = gate_t.decode_dense();
    let u_dec = up_t.decode_dense();
    let d_dec = down_t.decode_dense();

    let gate_cos = crate::wq::cosine(&rf.gate, &g_dec) as f64;
    let up_cos = crate::wq::cosine(&rf.up, &u_dec) as f64;
    let down_cos = crate::wq::cosine(&rf.down, &d_dec) as f64;

    let (kf1, kr1) = metrics::kl_bidirectional_output(&rf.gate, &g_dec, 2048, 4096, 2, 11)
        .unwrap_or((0.0, 0.0));
    let (kf2, kr2) =
        metrics::kl_bidirectional_output(&rf.up, &u_dec, 2048, 4096, 2, 29).unwrap_or((0.0, 0.0));
    let (kf3, kr3) = metrics::kl_bidirectional_output(&rf.down, &d_dec, 4096, 2048, 2, 47)
        .unwrap_or((0.0, 0.0));
    let mean_bidir_kl = (0.5 * (kf1 + kr1) + 0.5 * (kf2 + kr2) + 0.5 * (kf3 + kr3)) / 3.0;

    let probes = glm_activation_probes();
    let gemv_t0 = std::time::Instant::now();
    let gs = gate_t.matvec_packed_batch(probes, threads);
    let us = up_t.matvec_packed_batch(probes, threads);
    let mut mids = Vec::with_capacity(probes.len());
    for pi in 0..probes.len() {
        let mut mid = vec![0.0f32; 2048];
        for i in 0..2048 {
            mid[i] = swiglu_elem(gs[pi][i], us[pi][i]);
        }
        mids.push(mid);
    }
    let ys = down_t.matvec_packed_batch(&mids, threads);
    let gemv_packed_sec = gemv_t0.elapsed().as_secs_f64(); // batch 32 wall sec on N threads

    // Packed vs dense numerical parity on probe 0
    let mut max_pv_err = 0.0f64;
    let x0 = &probes[0];
    let g_d0 = dense_matvec(&g_dec, 2048, 4096, x0);
    let u_d0 = dense_matvec(&u_dec, 2048, 4096, x0);
    let mut mid_d0 = vec![0.0f32; 2048];
    for i in 0..2048 {
        max_pv_err = max_pv_err
            .max(((gs[0][i] - g_d0[i]).abs()) as f64)
            .max(((us[0][i] - u_d0[i]).abs()) as f64);
        mid_d0[i] = swiglu_elem(g_d0[i], u_d0[i]);
    }
    let y_d0 = dense_matvec(&d_dec, 4096, 2048, &mid_d0);
    for i in 0..4096 {
        max_pv_err = max_pv_err.max(((ys[0][i] - y_d0[i]).abs()) as f64);
    }

    let mut sw_cos_acc = 0.0f64;
    let mut sw_nmse_acc = 0.0f64;
    for pi in 0..probes.len() {
        sw_cos_acc += cosine_f64(&rf.ref_outputs[pi], &ys[pi]);
        sw_nmse_acc += nmse_f64(&rf.ref_outputs[pi], &ys[pi]);
    }

    SwigluEvalReport {
        gate_cos,
        up_cos,
        down_cos,
        mean_bidir_kl,
        swiglu_cos: sw_cos_acc / (probes.len() as f64),
        swiglu_nmse: sw_nmse_acc / (probes.len() as f64),
        gemv_packed_sec,
        max_packed_vs_dense_err: max_pv_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wq;

    #[test]
    fn trit_lut_round_trips_all_243_and_unaligned_lengths() {
        for b in 0..=242u8 {
            let tr = TRIT_LUT[b as usize];
            let mut packed = Vec::new();
            pack_trits_5(&tr, &mut packed);
            assert_eq!(packed, vec![b]);
            let mut out = [0i8; 5];
            unpack_trits_5(&packed, 5, &mut out);
            assert_eq!(out, tr);
        }
        for len in [1usize, 3, 7, 128, 256, 513] {
            let tr: Vec<i8> = (0..len).map(|i| ((i % 3) as i8) - 1).collect();
            let mut p = Vec::new();
            pack_trits_5(&tr, &mut p);
            let mut dec = vec![0i8; len];
            unpack_trits_5(&p, len, &mut dec);
            assert_eq!(dec, tr);
        }
    }

    #[test]
    fn high_d_thermo_lift_roundtrip_and_parseval_exact_across_all_dims() {
        let cols = 512;
        let signs = build_rademacher_signs(cols, 999);
        let orig: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.13).sin() + if i == 17 { 5.0 } else { 0.0 })
            .collect();
        let orig_l2: f64 = orig.iter().map(|&x| (x as f64) * (x as f64)).sum();

        for &dim in &[8usize, 32, 64, 128, 256, 512] {
            for &phase in &[0.0f32, DEFAULT_BATH_PHASE] {
                let mut v = orig.clone();
                apply_thermo_dim_lift(&mut v, &signs, dim, phase);
                let l2_mid: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
                assert!(
                    (l2_mid - orig_l2).abs() / orig_l2 < 1e-5,
                    "Parseval mismatch at dim={dim} phase={phase}"
                );
                invert_thermo_dim_lift(&mut v, &signs, dim, phase);
                let max_err = orig
                    .iter()
                    .zip(&v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "roundtrip err={max_err} at dim={dim} phase={phase}"
                );
            }
        }
    }

    #[test]
    fn optimal_ternary_matches_or_beats_wq_q2_on_gaussian_and_heavy_tailed() {
        let mut s = 0x1234_5678_u64;
        let mut g = Vec::with_capacity(128);
        for i in 0..128 {
            s = splitmix64(s);
            let mut val = (((s >> 40) as f32) / 16777216.0 - 0.5) * 0.2;
            if i == 11 || i == 99 {
                val *= 8.0;
            }
            g.push(val);
        }
        let mut mse_opt = 0.0f64;
        for blk in g.chunks_exact(32) {
            let mut trits = [0i8; 32];
            let (_s16, sdec) = quantize_group_optimal_ternary(blk, &mut trits);
            mse_opt += blk
                .iter()
                .zip(&trits)
                .map(|(&w, &t)| ((w - sdec * (t as f32)) as f64).powi(2))
                .sum::<f64>();
        }

        let leg = wq::encode_q2_optimized(&g, 1, None);
        let leg_rec = wq::expand(&leg);
        let mse_leg: f64 = g
            .iter()
            .zip(&leg_rec)
            .map(|(&w, &r)| ((w - r) as f64).powi(2))
            .sum();
        assert!(
            mse_opt <= mse_leg + 1e-6,
            "opt={mse_opt} > legacy={mse_leg}"
        );
    }

    #[test]
    fn packed_gemv_matches_dense_across_all_modes_and_thermo_lift() {
        let rows = 64usize;
        let cols = 256usize;
        let mut s = 0xCAFE_BABEu64;
        let mut w = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            s = splitmix64(s);
            let mut v = (((s >> 40) as f32) / 16777216.0 - 0.5) * 0.1;
            if i % 97 == 0 {
                v *= 6.0;
            }
            w.push(v);
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.19).cos()).collect();

        let modes = [
            AtqMode::T1 { rot_dim: 256, thermo_lift: false, group_size: 128 },
            AtqMode::T1 { rot_dim: 256, thermo_lift: true, group_size: 128 },
            AtqMode::T1Refract { rot_dim: 256, thermo_lift: true, group_size: 128, top_k: 2 },
            AtqMode::T2Dual { rot_dim: 256, thermo_lift: true, group_size: 128 },
            AtqMode::TAdaptive {
                rot_dim: 256,
                thermo_lift: true,
                group_size: 128,
                upgrade_fraction: 0.30,
                policy: AdaptivePolicy::QitPerception {
                    order: CompositionOrder::OrderA,
                    mask: ControlMask::NONE,
                    dual_channel: false,
                },
            },
            AtqMode::TAdaptive {
                rot_dim: 256,
                thermo_lift: true,
                group_size: 128,
                upgrade_fraction: 0.30,
                policy: AdaptivePolicy::QitPerception {
                    order: CompositionOrder::OrderA,
                    mask: ControlMask::NONE,
                    dual_channel: true,
                },
            },
        ];

        for mode in modes {
            let t = quantize_matrix_cpu("test.weight", &w, rows, cols, 32, mode, 42, 4).unwrap();
            let wd = t.decode_dense();
            let yd = dense_matvec(&wd, rows, cols, &x);
            let yp = t.matvec_packed(&x);
            let err = yd
                .iter()
                .zip(&yp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "packed vs dense err={err} on mode {mode:?}");
        }
    }

    #[test]
    fn stream_write_and_verify_round_trip_with_crc_tamper_detection() {
        let dir = std::env::temp_dir().join(format!("atq1_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.atq");

        let rows = 64usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 100) as f32 - 50.0) * 0.002)
            .collect();
        let t = quantize_matrix_cpu(
            "blk.0.w",
            &w,
            rows,
            cols,
            32,
            AtqMode::TAdaptive {
                rot_dim: 256,
                thermo_lift: true,
                group_size: 128,
                upgrade_fraction: 0.30,
                policy: AdaptivePolicy::QitPerception {
                    order: CompositionOrder::OrderA,
                    mask: ControlMask::NONE,
                    dual_channel: true,
                },
            },
            7,
            2,
        )
        .unwrap();

        let mut writer = AtqStreamWriter::create(&path).unwrap();
        writer.write_in_memory_tensor(&t).unwrap();
        writer.write_raw_tensor("norm.w", &[16], &[1.0f32; 16]).unwrap();
        let bytes = writer.finish().unwrap();
        assert!(bytes > 0);
        assert!(is_atq_file(&path).unwrap());

        let stats = verify_atq_stream(&path).unwrap();
        assert_eq!(stats.tensors, 2);
        assert_eq!(stats.chunks, 3);
        assert_eq!(stats.raw_f32_tensors, 1);

        // Refuses overwrite
        assert!(AtqStreamWriter::create(&path).is_err());

        // Single bit flip in payload MUST fail CRC verification!
        let mut raw = fs::read(&path).unwrap();
        let flip_idx = raw.len() - 12;
        raw[flip_idx] ^= 0x01;
        let bad = dir.join("tampered.atq");
        fs::write(&bad, &raw).unwrap();
        assert!(verify_atq_stream(&bad).is_err());

        let mut bad_raw = raw;
        let _ = &mut bad_raw;
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn matvec_packed_batch_handles_thread_count_above_half_probes() {
        let rows = 32usize;
        let cols = 128usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13) % 79) as f32 - 39.0) * 0.005)
            .collect();
        let t = quantize_matrix_cpu(
            "batch.w",
            &w,
            rows,
            cols,
            16,
            AtqMode::T1 { rot_dim: 128, thermo_lift: true, group_size: 128 },
            9,
            24,
        )
        .unwrap();
        let xs: Vec<Vec<f32>> = (0..32)
            .map(|p| (0..cols).map(|c| ((c + p) as f32 * 0.1).sin()).collect())
            .collect();
        let ys = t.matvec_packed_batch(&xs, 24);
        assert_eq!(ys.len(), 32);
        let single0 = t.matvec_packed(&xs[0]);
        assert_eq!(ys[0], single0);
        let single31 = t.matvec_packed(&xs[31]);
        assert_eq!(ys[31], single31);
    }
}
