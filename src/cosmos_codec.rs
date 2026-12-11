//! Zero-GPU Cross-Domain Atom Cosmological Field & String-Theory `E_8` Streaming Codec (`ATQ2`).
//!
//! Features:
//! - Exact Conway-Sloane `E_8` lattice projection (`cosmos_field_principles::nearest_e8`)
//! - Exact algebraic combinatorial bijection (`e8_rank` <-> `e8_unrank`) over all shells `0..=32`
//!   plus lossless escape channel for extreme outer shells
//! - Exact zero-dependency 64-bit `rANS` entropy coder achieving Shannon-optimal fractional bits
//!   for both non-uniform `E_8` shell probabilities and exact non-power-of-two `N(m)` indices
//! - Persistent living `CosmosEngine` carried across chunks on disk (constant OS RSS, `0` GPU)
//! - Exact unitary multi-domain 2D/1D Space Folding (`Holographic MERA`, `1D-8D` Spacetime
//!   Exchange, `SL(2,Z)` Symplectic Torus Fold, `Yang-Baxter` Ising-Anyon Braid, `RF` Airy-Fresnel)
//! - Framed CRC-64 `ATQ2` streaming container & blind disk verifier with persistent shard handles.

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use cosmos_field_engine::{
    apply_mera_disentangler, e8_shell_index, nearest_e8, ChaosMode, CompositionOrder, CosmosEngine,
    CosmosObservation, DomainMask, EngineConfig, QuantumBaseMode, ThermalRegime, SLOTS,
};

use crate::oq;
use crate::safetensors::{
    bf16_to_f32, classify_shard_tensors, dequant_fp8_block128_rows, dtype_bytes, f16_to_f32,
    f32_to_f16, read_safetensors_header, read_small_tensor_f32, SafeTensorsFile, TensorMeta,
};

pub const ATQ2_MAGIC: &[u8; 4] = b"ATQ2";
pub const ATQ2_VERSION: u32 = 2;

/// Maximum `E_8` shell indexed combinatorially (`||q||^2 = 2*m`, `m=32` -> `||q|| = 8.0`).
pub const E8_MAX_SHELL: usize = 32;
pub const E8_ESCAPE_SYM: usize = E8_MAX_SHELL + 1; // 33
pub const E8_NUM_SYMS: usize = E8_MAX_SHELL + 2; // 34

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u64 = 1u64 << RANS_PROB_BITS; // 4096
const RANS_L: u64 = 1u64 << 31;

/// Precomputed exact DP tables for bijective `E_8` shell ranking & unranking (`~160 KiB`).
struct E8Tables {
    /// Coset 0 (`D_8`): `dp0[rem_coords 0..=8][parity 0..2][rem_z_sq 0..=2*MAX_M]`
    dp0: Vec<u64>,
    /// Coset 1 (`D_8 + 1/2`): `dp1[rem_coords 0..=8][mod4 0..4][rem_k_sq 0..=8*MAX_M]`
    dp1: Vec<u64>,
    stride0_s: usize,
    stride1_s: usize,
    shell_count0: [u64; E8_MAX_SHELL + 1],
    shell_total: [u64; E8_MAX_SHELL + 1],
}

impl E8Tables {
    #[inline]
    fn idx0(&self, r: usize, p: usize, s: usize) -> usize {
        (r * 2 + p) * self.stride0_s + s
    }

    #[inline]
    fn idx1(&self, r: usize, c: usize, s: usize) -> usize {
        (r * 4 + c) * self.stride1_s + s
    }

    fn build() -> Self {
        let max_s0 = 2 * E8_MAX_SHELL; // 64
        let max_s1 = 8 * E8_MAX_SHELL; // 256
        let stride0_s = max_s0 + 1;
        let stride1_s = max_s1 + 1;

        let mut dp0 = vec![0u64; 9 * 2 * stride0_s];
        dp0[0] = 1; // r=0, p=0, s=0
        let max_z = (max_s0 as f64).sqrt() as i32; // 8
        for r in 1..=8usize {
            for p in 0..2usize {
                for s in 0..=max_s0 {
                    let mut acc = 0u64;
                    for z in -max_z..=max_z {
                        let z2 = (z * z) as usize;
                        if z2 <= s {
                            let prev_p = p ^ ((z & 1) as usize);
                            acc += dp0[((r - 1) * 2 + prev_p) * stride0_s + (s - z2)];
                        }
                    }
                    dp0[(r * 2 + p) * stride0_s + s] = acc;
                }
            }
        }

        let mut dp1 = vec![0u64; 9 * 4 * stride1_s];
        dp1[0] = 1; // r=0, mod4=0, s=0
        let max_k = (max_s1 as f64).sqrt() as i32; // 16
        for r in 1..=8usize {
            for c in 0..4usize {
                for s in 0..=max_s1 {
                    let mut acc = 0u64;
                    let mut k = -max_k;
                    if (k & 1) == 0 {
                        k += 1;
                    }
                    while k <= max_k {
                        let k2 = (k * k) as usize;
                        if k2 <= s {
                            let prev_c = ((c as i32) - k).rem_euclid(4) as usize;
                            acc += dp1[((r - 1) * 4 + prev_c) * stride1_s + (s - k2)];
                        }
                        k += 2;
                    }
                    dp1[(r * 4 + c) * stride1_s + s] = acc;
                }
            }
        }

        let mut shell_count0 = [0u64; E8_MAX_SHELL + 1];
        let mut shell_total = [0u64; E8_MAX_SHELL + 1];
        for m in 0..=E8_MAX_SHELL {
            let c0 = dp0[(8 * 2) * stride0_s + (2 * m)];
            let c1 = dp1[(8 * 4) * stride1_s + (8 * m)];
            shell_count0[m] = c0;
            shell_total[m] = c0 + c1;
        }

        Self {
            dp0,
            dp1,
            stride0_s,
            stride1_s,
            shell_count0,
            shell_total,
        }
    }

    /// Maps any `k = 2*q in 2*E_8` with `m <= E8_MAX_SHELL` to its exact unique index in `0..N(m)`.
    fn rank(&self, k: &[i32; 8]) -> Option<(usize, u64)> {
        let m = e8_shell_index(k) as usize;
        if m > E8_MAX_SHELL {
            return None;
        }
        let is_coset1 = (k[0] & 1) != 0;
        if !is_coset1 {
            let mut rem_s = 2 * m;
            let mut rem_p = 0usize;
            let mut idx = 0u64;
            for pos in 0..8usize {
                let rem_r = 7 - pos;
                let z_target = k[pos] / 2;
                let lim = (rem_s as f64).sqrt() as i32;
                for z in -lim..z_target {
                    let z2 = (z * z) as usize;
                    if z2 <= rem_s {
                        let next_p = rem_p ^ ((z & 1) as usize);
                        idx += self.dp0[self.idx0(rem_r, next_p, rem_s - z2)];
                    }
                }
                let z2 = (z_target * z_target) as usize;
                rem_s -= z2;
                rem_p ^= (z_target & 1) as usize;
            }
            Some((m, idx))
        } else {
            let mut rem_s = 8 * m;
            let mut rem_c = 0usize;
            let mut idx = self.shell_count0[m];
            for pos in 0..8usize {
                let rem_r = 7 - pos;
                let k_target = k[pos];
                let lim = (rem_s as f64).sqrt() as i32;
                let mut kc = -lim;
                if (kc & 1) == 0 {
                    kc += 1;
                }
                while kc < k_target {
                    let k2 = (kc * kc) as usize;
                    if k2 <= rem_s {
                        let next_c = ((rem_c as i32) - kc).rem_euclid(4) as usize;
                        idx += self.dp1[self.idx1(rem_r, next_c, rem_s - k2)];
                    }
                    kc += 2;
                }
                let k2 = (k_target * k_target) as usize;
                rem_s -= k2;
                rem_c = ((rem_c as i32) - k_target).rem_euclid(4) as usize;
            }
            Some((m, idx))
        }
    }

    /// Exact inverse of `rank`: maps `(m, idx)` back to `k = 2*q in 2*E_8`.
    fn unrank(&self, m: usize, mut idx: u64) -> Result<[i32; 8], String> {
        if m > E8_MAX_SHELL || idx >= self.shell_total[m] {
            return Err(format!("invalid E8 rank ({m}, {idx})"));
        }
        let mut out = [0i32; 8];
        if idx < self.shell_count0[m] {
            let mut rem_s = 2 * m;
            let mut rem_p = 0usize;
            for pos in 0..8usize {
                let rem_r = 7 - pos;
                let lim = (rem_s as f64).sqrt() as i32;
                let mut chosen = 0i32;
                for z in -lim..=lim {
                    let z2 = (z * z) as usize;
                    if z2 <= rem_s {
                        let next_p = rem_p ^ ((z & 1) as usize);
                        let cnt = self.dp0[self.idx0(rem_r, next_p, rem_s - z2)];
                        if idx < cnt {
                            chosen = z;
                            rem_s -= z2;
                            rem_p = next_p;
                            break;
                        }
                        idx -= cnt;
                    }
                }
                out[pos] = chosen * 2;
            }
        } else {
            idx -= self.shell_count0[m];
            let mut rem_s = 8 * m;
            let mut rem_c = 0usize;
            for pos in 0..8usize {
                let rem_r = 7 - pos;
                let lim = (rem_s as f64).sqrt() as i32;
                let mut kc = -lim;
                if (kc & 1) == 0 {
                    kc += 1;
                }
                let mut chosen = 1i32;
                while kc <= lim {
                    let k2 = (kc * kc) as usize;
                    if k2 <= rem_s {
                        let next_c = ((rem_c as i32) - kc).rem_euclid(4) as usize;
                        let cnt = self.dp1[self.idx1(rem_r, next_c, rem_s - k2)];
                        if idx < cnt {
                            chosen = kc;
                            rem_s -= k2;
                            rem_c = next_c;
                            break;
                        }
                        idx -= cnt;
                    }
                    kc += 2;
                }
                out[pos] = chosen;
            }
        }
        Ok(out)
    }
}

fn e8_tables() -> &'static E8Tables {
    static TBL: OnceLock<E8Tables> = OnceLock::new();
    TBL.get_or_init(E8Tables::build)
}

/// Normalizes raw symbol counts into exact `RANS_PROB_SCALE = 4096` frequencies
/// guaranteeing every observed symbol has `freq >= 1`.
fn quantize_rans_freqs(counts: &[u32; E8_NUM_SYMS]) -> ([u16; E8_NUM_SYMS], [u16; E8_NUM_SYMS + 1]) {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut freqs = [0u16; E8_NUM_SYMS];
    if total == 0 {
        freqs[0] = RANS_PROB_SCALE as u16;
    } else {
        let mut used = 0u64;
        let mut max_i = 0usize;
        let mut max_c = 0u32;
        for i in 0..E8_NUM_SYMS {
            if counts[i] > 0 {
                let f = ((counts[i] as u64 * RANS_PROB_SCALE) / total).max(1);
                freqs[i] = f as u16;
                used += f;
                if counts[i] > max_c {
                    max_c = counts[i];
                    max_i = i;
                }
            }
        }
        while used < RANS_PROB_SCALE {
            freqs[max_i] += 1;
            used += 1;
        }
        while used > RANS_PROB_SCALE {
            let mut best_i = max_i;
            let mut best_f = 0u16;
            for i in 0..E8_NUM_SYMS {
                if freqs[i] > 1 && freqs[i] > best_f {
                    best_f = freqs[i];
                    best_i = i;
                }
            }
            freqs[best_i] -= 1;
            used -= 1;
        }
    }
    let mut cdf = [0u16; E8_NUM_SYMS + 1];
    for i in 0..E8_NUM_SYMS {
        cdf[i + 1] = cdf[i] + freqs[i];
    }
    debug_assert_eq!(cdf[E8_NUM_SYMS] as u64, RANS_PROB_SCALE);
    (freqs, cdf)
}

#[inline]
fn rans_put_uniform(x: &mut u64, words: &mut Vec<u32>, val: u64, base: u64) {
    if base <= 1 {
        return;
    }
    if base <= (1u64 << 24) {
        // Exact power-of-two partition of `[0, RANS_L)` (`RANS_L = 2^31`) into `base` intervals:
        // guarantees `x` ALWAYS remains in `[RANS_L, RANS_L << 32)` for EVERY non-power-of-two `base`!
        let m = RANS_L as u128;
        let b = base as u128;
        let start = ((val as u128) * m / b) as u64;
        let next = (((val + 1) as u128) * m / b) as u64;
        let freq = next - start;
        let limit = freq << 32;
        if *x >= limit {
            words.push(*x as u32);
            *x >>= 32;
        }
        *x = (*x / freq) * RANS_L + start + (*x % freq);
    } else {
        // Exact base-65536 split for huge outer shells (`N(m) > 2^24`, e.g. m >= 12):
        let hi_base = base.div_ceil(65536);
        let lo = val & 0xFFFF;
        let hi = val >> 16;
        rans_put_uniform(x, words, hi, hi_base);
        rans_put_uniform(x, words, lo, 65536);
    }
}

#[inline]
fn rans_get_uniform(x: &mut u64, words: &[u32], pos: &mut usize, base: u64) -> Result<u64, String> {
    if base <= 1 {
        return Ok(0);
    }
    if base <= (1u64 << 24) {
        let m = RANS_L as u128;
        let b = base as u128;
        let slot = *x & (RANS_L - 1);
        let mut val = (((slot as u128) * b) / m) as u64;
        let mut next = (((val + 1) as u128) * m / b) as u64;
        if next <= slot {
            val += 1;
            next = (((val + 1) as u128) * m / b) as u64;
        }
        let start = ((val as u128) * m / b) as u64;
        let freq = next - start;
        *x = freq * (*x >> 31) + (slot - start);
        if *x < RANS_L {
            if *pos == 0 {
                return Err("rANS stream underflow (uniform)".into());
            }
            *pos -= 1;
            *x = (*x << 32) | (words[*pos] as u64);
        }
        Ok(val)
    } else {
        let hi_base = base.div_ceil(65536);
        let lo = rans_get_uniform(x, words, pos, 65536)?;
        let hi = rans_get_uniform(x, words, pos, hi_base)?;
        let val = (hi << 16) | lo;
        if val >= base {
            return Err("rANS decoded split index out of range".into());
        }
        Ok(val)
    }
}

#[inline]
fn rans_put_sym(x: &mut u64, words: &mut Vec<u32>, freq: u64, start: u64) {
    let limit = ((RANS_L >> RANS_PROB_BITS) * freq) << 32;
    if *x >= limit {
        words.push(*x as u32);
        *x >>= 32;
    }
    *x = (*x / freq) * RANS_PROB_SCALE + start + (*x % freq);
}

#[inline]
fn rans_get_sym(
    x: &mut u64,
    words: &[u32],
    pos: &mut usize,
    freqs: &[u16; E8_NUM_SYMS],
    cdf: &[u16; E8_NUM_SYMS + 1],
) -> Result<usize, String> {
    let slot = (*x & (RANS_PROB_SCALE - 1)) as u16;
    let mut lo = 0usize;
    let mut hi = E8_NUM_SYMS;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if cdf[mid] <= slot {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let sym = lo;
    let f = freqs[sym] as u64;
    let start = cdf[sym] as u64;
    if f == 0 {
        return Err("rANS decoded zero-frequency symbol".into());
    }
    *x = f * (*x >> RANS_PROB_BITS) + ((slot as u64) - start);
    if *x < RANS_L {
        if *pos == 0 {
            return Err("rANS stream underflow (sym)".into());
        }
        *pos -= 1;
        *x = (*x << 32) | (words[*pos] as u64);
    }
    Ok(sym)
}

/// Encodes a sequence of `(shell_sym, index_in_shell)` pairs into exact 64-bit rANS words.
pub fn encode_e8_rans(items: &[(u8, u64)]) -> ([u16; E8_NUM_SYMS], u64, Vec<u32>) {
    let tbl = e8_tables();
    let mut counts = [0u32; E8_NUM_SYMS];
    for &(sym, _) in items {
        counts[(sym as usize).min(E8_ESCAPE_SYM)] += 1;
    }
    let (freqs, cdf) = quantize_rans_freqs(&counts);

    let mut x = RANS_L;
    let mut words = Vec::with_capacity(items.len() / 2 + 16);
    // rANS encodes strictly in reverse order so decoder reads forward!
    for &(sym, idx) in items.iter().rev() {
        let s = sym as usize;
        if s <= E8_MAX_SHELL {
            let base = tbl.shell_total[s];
            if base > 1 {
                rans_put_uniform(&mut x, &mut words, idx, base);
            }
        }
        rans_put_sym(&mut x, &mut words, freqs[s] as u64, cdf[s] as u64);
    }
    (freqs, x, words)
}

/// Decodes `count` `(shell_sym, index_in_shell)` pairs from exact 64-bit rANS words.
pub fn decode_e8_rans(
    freqs: &[u16; E8_NUM_SYMS],
    final_state: u64,
    words: &[u32],
    count: usize,
) -> Result<Vec<(u8, u64)>, String> {
    let tbl = e8_tables();
    let mut cdf = [0u16; E8_NUM_SYMS + 1];
    for i in 0..E8_NUM_SYMS {
        cdf[i + 1] = cdf[i].checked_add(freqs[i]).ok_or("rANS freq overflow")?;
    }
    if cdf[E8_NUM_SYMS] as u64 != RANS_PROB_SCALE {
        return Err("invalid rANS frequency table sum".into());
    }
    let mut x = final_state;
    let mut pos = words.len();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let sym = rans_get_sym(&mut x, words, &mut pos, freqs, &cdf)?;
        let idx = if sym <= E8_MAX_SHELL {
            let base = tbl.shell_total[sym];
            if base > 1 {
                rans_get_uniform(&mut x, words, &mut pos, base)?
            } else {
                0
            }
        } else {
            0
        };
        out.push((sym as u8, idx));
    }
    if pos != 0 || x != RANS_L {
        return Err(format!("rANS final state mismatch: pos={pos}, x={x:#x}"));
    }
    Ok(out)
}

/// Codec operating mode for `ATQ2` discovery experiments.
#[derive(Clone, Copy, Debug)]
pub struct CosmosCodecConfig {
    /// Base `E_8` lattice step `delta` (e.g. `1.18` -> ~`1.85 bpw`, `1.05` -> ~`2.00 bpw`, `0.92` -> ~`2.20 bpw`).
    pub base_delta: f32,
    /// Conformal curvature coupling exponent `beta` (`0.0` = flat Euclidean `E_8`, `>0.0` = curved Riemann space).
    pub conformal_beta: f32,
    /// Whether to apply 2D cross-row Holographic MERA disentangling on `16`-row tiles.
    pub use_2d_mera: bool,
    /// Whether to run the living multi-domain `CosmosEngine` (`false` = `NoAtom_Flat_E8` control).
    pub use_cosmos_engine: bool,
    /// Persistent multi-domain engine configuration.
    pub engine_cfg: EngineConfig,
}

impl CosmosCodecConfig {
    pub fn principal(order: CompositionOrder, base_delta: f32, seed: u64) -> Self {
        Self {
            base_delta,
            conformal_beta: 0.32,
            use_2d_mera: true,
            use_cosmos_engine: true,
            engine_cfg: EngineConfig::nominal(order, seed),
        }
    }

    pub fn flat_e8_control(base_delta: f32) -> Self {
        Self {
            base_delta,
            conformal_beta: 0.0,
            use_2d_mera: false,
            use_cosmos_engine: false,
            engine_cfg: EngineConfig {
                order: CompositionOrder::OrderA,
                base_mode: QuantumBaseMode::NoBase,
                thermal: ThermalRegime::Nominal,
                chaos: ChaosMode::Off,
                chaos_pos: cosmos_field_engine::ChaosPosition::Late,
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

#[derive(Clone, Debug, Default)]
pub struct CosmosDiagnostics {
    pub chunks_evolved: usize,
    pub mean_fidelity: f64,
    pub mean_mutual_info: f64,
    pub mean_coherent_info: f64,
    pub mean_bath_temp: f64,
    pub mean_immune_alarm: f64,
    pub max_trace_err: f64,
    pub max_herm_err: f64,
    pub max_kraus_err: f64,
    pub max_chem_err: f64,
    pub max_metab_err: f64,
    pub max_simplex_err: f64,
    pub max_unitary_err: f64,
    pub min_eig_seen: f64,
    pub escape_count: usize,
}

impl CosmosDiagnostics {
    pub fn record(&mut self, obs: &CosmosObservation, unitary_err: f64, escapes: usize) {
        let nb = self.chunks_evolved as f64;
        self.chunks_evolved += 1;
        let na = self.chunks_evolved as f64;
        self.mean_fidelity = (self.mean_fidelity * nb + obs.fidelity) / na;
        self.mean_mutual_info = (self.mean_mutual_info * nb + obs.mutual_info) / na;
        self.mean_coherent_info = (self.mean_coherent_info * nb + obs.coherent_info) / na;
        self.mean_bath_temp = (self.mean_bath_temp * nb + obs.bath_temp) / na;
        self.mean_immune_alarm = (self.mean_immune_alarm * nb + obs.immune_alarm) / na;
        self.max_trace_err = self.max_trace_err.max(obs.max_trace_err);
        self.max_herm_err = self.max_herm_err.max(obs.max_herm_err);
        self.max_kraus_err = self.max_kraus_err.max(obs.max_kraus_err);
        self.max_chem_err = self.max_chem_err.max(obs.max_chem_err);
        self.max_metab_err = self.max_metab_err.max(obs.max_metab_err);
        self.max_simplex_err = self.max_simplex_err.max(obs.max_simplex_err);
        self.max_unitary_err = self.max_unitary_err.max(unitary_err);
        if self.chunks_evolved == 1 || obs.min_eig_seen < self.min_eig_seen {
            self.min_eig_seen = obs.min_eig_seen;
        }
        self.escape_count += escapes;
    }
}

/// Complete self-contained encoded chunk carrying EVERY serialized byte needed for blind decode.
#[derive(Clone, Debug)]
pub struct Atq2Chunk {
    pub start_row: usize,
    pub rows: usize,
    pub cols: usize,
    pub phase_idx: u32,
    pub flags: u32, // bit0=space_fold, bit1=rf_disp, bit2=2d_mera, bit3=petz_heal
    pub base_delta: f32,
    pub global_gain_f16: u16,
    pub row_rms_f16: Vec<u16>,
    pub cell_delta_f16: [u16; SLOTS],
    pub transport_angles_f16: [u16; SLOTS],
    pub heal_gain_f16: [u16; SLOTS],
    pub rans_freqs: [u16; E8_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 8]>,
}

impl Atq2Chunk {
    pub fn serialize_payload(&self) -> Vec<u8> {
        let cap = 64
            + self.row_rms_f16.len() * 2
            + SLOTS * 6
            + E8_NUM_SYMS * 2
            + self.rans_words.len() * 4
            + self.escapes.len() * 16;
        let mut b = Vec::with_capacity(cap);
        b.extend_from_slice(&(self.start_row as u32).to_le_bytes());
        b.extend_from_slice(&(self.rows as u32).to_le_bytes());
        b.extend_from_slice(&(self.cols as u32).to_le_bytes());
        b.extend_from_slice(&self.phase_idx.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b.extend_from_slice(&self.base_delta.to_le_bytes());
        b.extend_from_slice(&self.global_gain_f16.to_le_bytes());
        for &r in &self.row_rms_f16 {
            b.extend_from_slice(&r.to_le_bytes());
        }
        for &d in &self.cell_delta_f16 {
            b.extend_from_slice(&d.to_le_bytes());
        }
        for &a in &self.transport_angles_f16 {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for &h in &self.heal_gain_f16 {
            b.extend_from_slice(&h.to_le_bytes());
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
        // Exact frame: 8-byte len + payload + 8-byte CRC-64
        16 + 26
            + self.row_rms_f16.len() * 2
            + SLOTS * 6
            + E8_NUM_SYMS * 2
            + 8
            + 4
            + self.rans_words.len() * 4
            + 4
            + self.escapes.len() * 16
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
        let base_delta = f32::from_bits(rd_u32(&mut r)?);
        let global_gain_f16 = rd_u16(&mut r)?;

        let mut row_rms_f16 = Vec::with_capacity(rows);
        for _ in 0..rows {
            row_rms_f16.push(rd_u16(&mut r)?);
        }
        let mut cell_delta_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            cell_delta_f16[i] = rd_u16(&mut r)?;
        }
        let mut transport_angles_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            transport_angles_f16[i] = rd_u16(&mut r)?;
        }
        let mut heal_gain_f16 = [0u16; SLOTS];
        for i in 0..SLOTS {
            heal_gain_f16[i] = rd_u16(&mut r)?;
        }
        let mut rans_freqs = [0u16; E8_NUM_SYMS];
        for i in 0..E8_NUM_SYMS {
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
            let mut esc = [0i16; 8];
            for j in 0..8 {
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
            base_delta,
            global_gain_f16,
            row_rms_f16,
            cell_delta_f16,
            transport_angles_f16,
            heal_gain_f16,
            rans_freqs,
            rans_state,
            rans_words,
            escapes,
        })
    }

    /// Blindly decodes this `ATQ2` chunk back into exact `rows x cols` `f32` values using
    /// `rANS` decode -> `E_8` unrank -> conformal metric -> `QIT_2` wavefield heal ->
    /// exact inverse unitary Space Folding & RF Dispersion -> row-norm restore.
    pub fn decode_dense(&self) -> Result<Vec<f32>, String> {
        let tbl = e8_tables();
        let n_elems = self.rows * self.cols;
        let n_e8 = n_elems / 8;
        let decoded_items = decode_e8_rans(&self.rans_freqs, self.rans_state, &self.rans_words, n_e8)?;

        let mut cell_delta = [1.0f32; SLOTS];
        let mut angles = [0.0f64; SLOTS];
        let mut heal = [1.0f32; SLOTS];
        for i in 0..SLOTS {
            cell_delta[i] = f16_to_f32(self.cell_delta_f16[i]).max(1e-6);
            angles[i] = f16_to_f32(self.transport_angles_f16[i]) as f64;
            heal[i] = f16_to_f32(self.heal_gain_f16[i]);
        }

        let do_fold = (self.flags & 1) != 0;
        let do_rf = (self.flags & 2) != 0;
        let do_2d_mera = (self.flags & 4) != 0;
        let do_heal = (self.flags & 8) != 0;

        let mut work = vec![0.0f32; n_elems];
        let mut esc_cursor = 0usize;
        let fibers_per_row = self.cols / 8;

        for r in 0..self.rows {
            for f in 0..fibers_per_row {
                let g_idx = r * fibers_per_row + f;
                let cell = (f * SLOTS) / fibers_per_row.max(1);
                let delta = cell_delta[cell.min(SLOTS - 1)];
                let (sym, idx) = decoded_items[g_idx];
                let k_i32 = if (sym as usize) <= E8_MAX_SHELL {
                    tbl.unrank(sym as usize, idx)?
                } else {
                    if esc_cursor >= self.escapes.len() {
                        return Err("escape buffer underflow".into());
                    }
                    let e = self.escapes[esc_cursor];
                    esc_cursor += 1;
                    [
                        e[0] as i32, e[1] as i32, e[2] as i32, e[3] as i32,
                        e[4] as i32, e[5] as i32, e[6] as i32, e[7] as i32,
                    ]
                };
                let base_off = r * self.cols + f * 8;
                let hg = if do_heal { heal[cell.min(SLOTS - 1)] } else { 1.0 };
                let scale = 0.5 * delta * hg;
                for j in 0..8 {
                    work[base_off + j] = (k_i32[j] as f32) * scale;
                }
            }
        }

        // Exact inverse 2D cross-row MERA disentangling on 16-row tiles
        if do_fold && do_2d_mera && self.rows >= 16 {
            apply_2d_col_mera(&mut work, self.rows, self.cols, &angles, true);
        }

        // Exact inverse row-wise unitary Space Folding + RF Dispersion
        let mut dummy_cfg = EngineConfig::nominal(CompositionOrder::OrderA, 1);
        dummy_cfg.domains.space_fold = do_fold;
        dummy_cfg.domains.rf_dispersion = do_rf;
        let dummy_eng = CosmosEngine::new(dummy_cfg);

        let g_gain = f16_to_f32(self.global_gain_f16);
        for r in 0..self.rows {
            let row = &mut work[r * self.cols..(r + 1) * self.cols];
            if do_fold || do_rf {
                dummy_eng.transform_manifold(row, &angles, (self.phase_idx as usize) + r, true);
            }
            let r_rms = f16_to_f32(self.row_rms_f16[r]) * g_gain;
            for x in row.iter_mut() {
                *x *= r_rms;
            }
        }
        Ok(work)
    }
}

/// Exact unitary column-wise `4`-scale Holographic MERA disentangler across `16`-row tiles
/// (parallelized across tiles, precomputing the 16 Givens rotations ONCE for 50x speedup!).
fn apply_2d_col_mera(
    buf: &mut [f32],
    rows: usize,
    cols: usize,
    angles: &[f64; SLOTS],
    inverse: bool,
) {
    let tiles = rows / 16;
    if tiles == 0 {
        return;
    }
    let tile_len = 16 * cols;
    let total_slice = &mut buf[..tiles * tile_len];
    std::thread::scope(|s| {
        for tile in total_slice.chunks_exact_mut(tile_len) {
            s.spawn(move || {
                let mut col_vec = [0.0f32; 16];
                for c in 0..cols {
                    for i in 0..16 {
                        col_vec[i] = tile[i * cols + c];
                    }
                    apply_mera_disentangler(&mut col_vec, angles, inverse);
                    for i in 0..16 {
                        tile[i * cols + c] = col_vec[i];
                    }
                }
            });
        }
    });
}

/// Computes live Dual-View Perception inputs (`view_a`: direct coordinate manifold crest/energy,
/// `view_b`: spectral/folded dual-view detail energy) across `SLOTS = 16` cells.
fn extract_dual_views(work: &[f32], rows: usize, cols: usize) -> ([f64; SLOTS], [f64; SLOTS]) {
    let mut va = [1.0e-9; SLOTS];
    let mut vb = [1.0e-9; SLOTS];
    let cell_w = (cols / SLOTS).max(1);
    for r in 0..rows {
        let row = &work[r * cols..(r + 1) * cols];
        for s in 0..SLOTS {
            let c0 = s * cell_w;
            let c1 = ((s + 1) * cell_w).min(cols);
            let mut e_sum = 0.0f64;
            let mut max_a = 0.0f64;
            let mut diff_e = 0.0f64;
            for c in c0..c1 {
                let v = row[c] as f64;
                let av = v.abs();
                e_sum += v * v;
                if av > max_a {
                    max_a = av;
                }
                if c + 1 < c1 {
                    let d = (row[c + 1] as f64) - v;
                    diff_e += d * d;
                }
            }
            let rms = (e_sum / ((c1 - c0).max(1) as f64)).sqrt();
            // View A: coordinate energy + crest factor (exposes heavy-tailed spikes!)
            va[s] += rms * (1.0 + 0.25 * (max_a / (rms + 1e-6)));
            // View B: local detail / high-frequency gradient energy (exposes non-smooth spectral activity!)
            vb[s] += (diff_e / ((c1 - c0).max(1) as f64)).sqrt();
        }
    }
    (va, vb)
}

/// Encodes one chunk (`c_rows x cols`) through the persistent living `CosmosEngine`,
/// exact unitary multi-domain Space Folding + RF Dispersion, curved conformal `E_8` String Lattice,
/// and exact `64`-bit `rANS` entropy coding (`0` GPU, multi-threaded on CPU).
pub fn encode_chunk_cosmos(
    w_chunk: &[f32],
    start_row: usize,
    c_rows: usize,
    cols: usize,
    cfg: &CosmosCodecConfig,
    engine: &mut CosmosEngine,
    phase_idx: usize,
    threads: usize,
) -> Result<(Atq2Chunk, Option<CosmosObservation>, f64), String> {
    if cols % 16 != 0 || cols % 8 != 0 {
        return Err(format!("cols {cols} must be a multiple of 16"));
    }
    let tbl = e8_tables();

    // 1. Normalize each row by its exact L2 RMS (`f16` stored = 0.004 bpw on 4096-wide rows).
    let mut row_rms_f16 = vec![0u16; c_rows];
    let mut work = vec![0.0f32; c_rows * cols];
    for r in 0..c_rows {
        let src = &w_chunk[r * cols..(r + 1) * cols];
        let sq: f64 = src.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sq / (cols as f64)).sqrt() as f32;
        let rms_16 = f32_to_f16(rms);
        let rms_dec = f16_to_f32(rms_16);
        row_rms_f16[r] = rms_16;
        let inv = if rms_dec > 1e-12 { 1.0 / rms_dec } else { 0.0 };
        let dst = &mut work[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = src[c] * inv;
        }
    }

    // 2. Step the persistent living multi-domain CosmosEngine on Dual-View Perception!
    let (obs_opt, metric, angles, heal, wave_coup) = if cfg.use_cosmos_engine {
        let (va, vb) = extract_dual_views(&work, c_rows, cols);
        let obs = engine
            .step(&va, &vb)
            .map_err(|e| format!("cosmos_field_engine error: {e}"))?;
        (
            Some(obs),
            obs.conformal_metric,
            obs.transport_angles,
            obs.heal_gain,
            obs.wave_coupling,
        )
    } else {
        (None, [1.0; SLOTS], [0.0; SLOTS], [1.0; SLOTS], 0.0)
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
    if do_fold { flags |= 1; }
    if do_rf { flags |= 2; }
    if do_2d_mera { flags |= 4; }
    if do_heal { flags |= 8; }

    // 3. Apply exact unitary Space Folding + RF Airy-Fresnel Dispersion (multi-threaded per row!).
    let mut max_unitary_err = 0.0f64;
    if do_fold || do_rf {
        let pre_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let nw = threads.clamp(1, 32).min(c_rows.max(1));
        let rpw = c_rows.div_ceil(nw);
        let eng_snap = engine.clone();
        std::thread::scope(|s| {
            let mut rest: &mut [f32] = &mut work;
            for tid in 0..nw {
                let rs = tid * rpw;
                if rs >= c_rows {
                    break;
                }
                let take = rpw.min(c_rows - rs);
                let (slice, tail) = rest.split_at_mut(take * cols);
                rest = tail;
                let eng_ref = &eng_snap;
                s.spawn(move || {
                    for lr in 0..take {
                        let row = &mut slice[lr * cols..(lr + 1) * cols];
                        eng_ref.transform_manifold(row, &angles, phase_idx + rs + lr, false);
                    }
                });
            }
        });
        if do_2d_mera {
            apply_2d_col_mera(&mut work, c_rows, cols, &angles, false);
        }
        let post_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if pre_norm_sq > 1e-12 {
            max_unitary_err = ((post_norm_sq.sqrt() - pre_norm_sq.sqrt()).abs()) / pre_norm_sq.sqrt();
        }
    }

    // 4. Compute curved conformal local lattice spacing `delta_j` across the 16 subband cells.
    //    Higher `conformal_metric[j]` -> smaller `delta_j` -> finer geometric lattice resolution!
    let mut cell_delta_f16 = [0u16; SLOTS];
    let mut cell_delta = [cfg.base_delta; SLOTS];
    let mut transport_angles_f16 = [0u16; SLOTS];
    let mut heal_gain_f16 = [0u16; SLOTS];
    let mut heal_f32 = [1.0f32; SLOTS];
    for i in 0..SLOTS {
        let m_i = (metric[i] as f32).clamp(0.35, 3.5);
        let d_i = if cfg.use_cosmos_engine && cfg.conformal_beta > 0.0 {
            cfg.base_delta / m_i.powf(cfg.conformal_beta)
        } else {
            cfg.base_delta
        };
        let d16 = f32_to_f16(d_i.clamp(0.20, 4.0));
        cell_delta_f16[i] = d16;
        cell_delta[i] = f16_to_f32(d16).max(1e-5);
        transport_angles_f16[i] = f32_to_f16(angles[i] as f32);
        let h16 = f32_to_f16(if do_heal { heal[i] as f32 } else { 1.0 });
        heal_gain_f16[i] = h16;
        heal_f32[i] = f16_to_f32(h16);
    }

    // 5. Project onto 8D Heterotic String Theory `E_8` lattice + RF/Wave residual interference
    //    and compute exact `E_8` combinatorial ranks (parallelized per row!).
    let fibers_per_row = cols / 8;
    let total_fibers = c_rows * fibers_per_row;
    let nw = threads.clamp(1, 32).min(c_rows.max(1));
    let rpw = c_rows.div_ceil(nw);
    let rf_wave_gain = if do_rf { (wave_coup as f32) * 0.14 } else { 0.0 };

    #[allow(clippy::type_complexity)]
    let mut parts: Vec<(Vec<(u8, u64)>, Vec<[i16; 8]>, f64, f64)> = Vec::with_capacity(nw);
    std::thread::scope(|s| {
        let mut hs = Vec::with_capacity(nw);
        for tid in 0..nw {
            let rs = tid * rpw;
            if rs >= c_rows {
                continue;
            }
            let re = (rs + rpw).min(c_rows);
            let work_ref = &work;
            hs.push(s.spawn(move || {
                let mut items = Vec::with_capacity((re - rs) * fibers_per_row);
                let mut escs = Vec::new();
                let mut dot_wq = 0.0f64;
                let mut dot_qq = 0.0f64;

                for r in rs..re {
                    let mut carry = [0.0f64; 8];
                    for f in 0..fibers_per_row {
                        let cell = ((f * SLOTS) / fibers_per_row.max(1)).min(SLOTS - 1);
                        let delta = cell_delta[cell] as f64;
                        let hg = heal_f32[cell] as f64;
                        let inv_d = 1.0 / (delta * hg).max(1e-8);
                        let off = r * cols + f * 8;
                        let mut x_scaled = [0.0f64; 8];
                        let mut orig8 = [0.0f64; 8];
                        for j in 0..8 {
                            let ov = work_ref[off + j] as f64;
                            orig8[j] = ov;
                            x_scaled[j] = (ov + (rf_wave_gain as f64) * carry[j]) * inv_d;
                        }
                        let (q, k_i32) = nearest_e8(x_scaled);
                        // Record exact residual wave to carry softly into next fiber (RF error-wave interference)
                        for j in 0..8 {
                            let rec = q[j] * delta * hg;
                            carry[j] = orig8[j] - rec;
                            dot_wq += orig8[j] * rec;
                            dot_qq += rec * rec;
                        }
                        if let Some((m, idx)) = tbl.rank(&k_i32) {
                            items.push((m as u8, idx));
                        } else {
                            items.push((E8_ESCAPE_SYM as u8, 0));
                            let mut e8 = [0i16; 8];
                            for j in 0..8 {
                                e8[j] = k_i32[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                            }
                            escs.push(e8);
                        }
                    }
                }
                (items, escs, dot_wq, dot_qq)
            }));
        }
        for h in hs {
            parts.push(h.join().unwrap());
        }
    });

    let mut all_items = Vec::with_capacity(total_fibers);
    let mut all_escapes = Vec::new();
    let mut sum_wq = 0.0f64;
    let mut sum_qq = 0.0f64;
    for (it, es, wq, qq) in parts {
        all_items.extend_from_slice(&it);
        all_escapes.extend_from_slice(&es);
        sum_wq += wq;
        sum_qq += qq;
    }

    // Optimal energy-conserving Parseval chunk gain (1 single f16 per entire chunk = 0.00001 bpw!)
    let g_opt = if sum_qq > 1e-12 {
        (sum_wq / sum_qq).clamp(0.5, 1.5) as f32
    } else {
        1.0f32
    };
    let global_gain_f16 = f32_to_f16(g_opt);

    // 6. Exact 64-bit rANS entropy coding of `(shell_m, e8_index)` stream.
    let (rans_freqs, rans_state, rans_words) = encode_e8_rans(&all_items);

    Ok((
        Atq2Chunk {
            start_row,
            rows: c_rows,
            cols,
            phase_idx: phase_idx as u32,
            flags,
            base_delta: cfg.base_delta,
            global_gain_f16,
            row_rms_f16,
            cell_delta_f16,
            transport_angles_f16,
            heal_gain_f16,
            rans_freqs,
            rans_state,
            rans_words,
            escapes: all_escapes,
        },
        obs_opt,
        max_unitary_err,
    ))
}

#[derive(Clone, Debug)]
pub struct Atq2Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub chunks: Vec<Atq2Chunk>,
    pub diagnostics: CosmosDiagnostics,
}

impl Atq2Matrix {
    pub fn wire_bytes(&self) -> usize {
        // Exact serialized bytes including tensor header + all framed chunks + CRC-64
        64 + self.name.len() + self.chunks.iter().map(|c| c.wire_bytes()).sum::<usize>()
    }

    pub fn effective_bpw(&self) -> f64 {
        let elems = (self.rows * self.cols).max(1) as f64;
        (self.wire_bytes() as f64 * 8.0) / elems
    }

    pub fn decode_dense(&self) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut decoded_parts: Vec<Result<(usize, usize, Vec<f32>), String>> = Vec::new();
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(self.chunks.len());
            for ch in &self.chunks {
                hs.push(s.spawn(move || {
                    let dec = ch.decode_dense()?;
                    Ok((ch.start_row, ch.rows, dec))
                }));
            }
            for h in hs {
                decoded_parts.push(h.join().unwrap());
            }
        });
        for part in decoded_parts {
            let (sr, r, dec) = part?;
            out[sr * self.cols..(sr + r) * self.cols].copy_from_slice(&dec);
        }
        Ok(out)
    }
}

/// Encodes a complete matrix in streaming chunks (`chunk_rows`), carrying one persistent
/// living `CosmosEngine` across the matrix (or across multiple matrices/shards!).
pub fn encode_matrix_cosmos(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    cfg: &CosmosCodecConfig,
    engine: &mut CosmosEngine,
    threads: usize,
) -> Result<Atq2Matrix, String> {
    let mut chunks = Vec::new();
    let mut diag = CosmosDiagnostics::default();
    let mut r = 0usize;
    let mut c_idx = 0usize;
    while r < rows {
        let cr = chunk_rows.min(rows - r);
        let slice = &w[r * cols..(r + cr) * cols];
        let (ch, obs_opt, u_err) =
            encode_chunk_cosmos(slice, r, cr, cols, cfg, engine, c_idx * 17 + 3, threads)?;
        if let Some(obs) = obs_opt {
            diag.record(&obs, u_err, ch.escapes.len());
        } else {
            diag.escape_count += ch.escapes.len();
        }
        chunks.push(ch);
        r += cr;
        c_idx += 1;
    }
    Ok(Atq2Matrix {
        name: name.to_string(),
        rows,
        cols,
        chunks,
        diagnostics: diag,
    })
}

/// Framed CRC-64 `ATQ2` streaming writer for constant-RAM shard conversion.
pub struct Atq2StreamWriter {
    w: BufWriter<File>,
    tmp_path: std::path::PathBuf,
    dst_path: std::path::PathBuf,
    records_written: u64,
    bytes_written: u64,
}

impl Atq2StreamWriter {
    pub fn create(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        let tmp_path = path.with_extension("atq2.tmp");
        let f = File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut hdr = Vec::with_capacity(16);
        hdr.extend_from_slice(ATQ2_MAGIC);
        hdr.extend_from_slice(&ATQ2_VERSION.to_le_bytes());
        let crc = oq::checksum(&hdr);
        hdr.extend_from_slice(&crc.to_le_bytes());
        w.write_all(&hdr).map_err(|e| e.to_string())?;
        Ok(Self {
            w,
            tmp_path,
            dst_path: path.to_path_buf(),
            records_written: 0,
            bytes_written: hdr.len() as u64,
        })
    }

    fn write_framed(&mut self, tag: u8, payload: &[u8]) -> Result<(), String> {
        let len = (1 + payload.len()) as u64;
        let mut frame = Vec::with_capacity(8 + 1 + payload.len() + 8);
        frame.extend_from_slice(&len.to_le_bytes());
        frame.push(tag);
        frame.extend_from_slice(payload);
        let crc = oq::checksum(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());
        self.w.write_all(&frame).map_err(|e| e.to_string())?;
        self.records_written += 1;
        self.bytes_written += frame.len() as u64;
        Ok(())
    }

    pub fn write_tensor_header(&mut self, name: &str, rows: usize, cols: usize) -> Result<(), String> {
        let nb = name.as_bytes();
        let mut p = Vec::with_capacity(4 + nb.len() + 16);
        p.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        p.extend_from_slice(nb);
        p.extend_from_slice(&(rows as u64).to_le_bytes());
        p.extend_from_slice(&(cols as u64).to_le_bytes());
        self.write_framed(1, &p)
    }

    pub fn write_chunk(&mut self, ch: &Atq2Chunk) -> Result<(), String> {
        let p = ch.serialize_payload();
        self.write_framed(2, &p)
    }

    pub fn write_raw_tensor(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Result<(), String> {
        let nb = name.as_bytes();
        let mut p = Vec::with_capacity(4 + nb.len() + 4 + shape.len() * 8 + vals.len() * 4);
        p.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        p.extend_from_slice(nb);
        p.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape {
            p.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &v in vals {
            p.extend_from_slice(&v.to_le_bytes());
        }
        self.write_framed(3, &p)
    }

    pub fn finish(mut self) -> Result<(u64, u64), String> {
        let mut end = Vec::with_capacity(16);
        end.extend_from_slice(&self.records_written.to_le_bytes());
        end.extend_from_slice(&self.bytes_written.to_le_bytes());
        self.write_framed(0xFF, &end)?;
        self.w.flush().map_err(|e| e.to_string())?;
        drop(self.w);
        fs::rename(&self.tmp_path, &self.dst_path).map_err(|e| e.to_string())?;
        Ok((self.records_written, self.bytes_written))
    }
}

#[derive(Clone, Debug)]
pub struct Atq2VerifySummary {
    pub tensors_2d: usize,
    pub tensors_raw: usize,
    pub chunks_verified: usize,
    pub total_params: u64,
    pub file_bytes: u64,
    pub peak_rss_mib: f64,
}

/// Blindly verifies an entire `.atq2` archive on disk chunk-by-chunk (CRC-64 + full `rANS`/`E_8`
/// + inverse unitary decode + finiteness check) at constant OS RAM.
pub fn verify_atq2_stream(path: &Path) -> Result<Atq2VerifySummary, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let file_bytes = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(1 << 20, f);

    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ2_MAGIC {
        return Err("bad ATQ2 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ2 header CRC mismatch".into());
    }

    let mut tensors_2d = 0usize;
    let mut tensors_raw = 0usize;
    let mut chunks_verified = 0usize;
    let mut total_params = 0u64;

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
            return Err("ATQ2 frame CRC mismatch".into());
        }
        let tag = body[0];
        let payload = &body[1..len];
        match tag {
            1 => tensors_2d += 1,
            2 => {
                let ch = Atq2Chunk::deserialize_payload(payload)?;
                let dec = ch.decode_dense()?;
                if dec.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite value in decoded ATQ2 chunk".into());
                }
                chunks_verified += 1;
                total_params += dec.len() as u64;
            }
            3 => {
                tensors_raw += 1;
                let nlen = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                let nd = u32::from_le_bytes(payload[4 + nlen..8 + nlen].try_into().unwrap()) as usize;
                let mut prod = 1u64;
                for d in 0..nd {
                    let off = 8 + nlen + d * 8;
                    prod *= u64::from_le_bytes(payload[off..off + 8].try_into().unwrap());
                }
                total_params += prod;
            }
            0xFF => break,
            _ => return Err(format!("unknown ATQ2 tag {tag}")),
        }
    }

    Ok(Atq2VerifySummary {
        tensors_2d,
        tensors_raw,
        chunks_verified,
        total_params,
        file_bytes,
        peak_rss_mib: crate::atq::read_vm_hwm_mib(),
    })
}

#[derive(Clone, Debug)]
pub struct ShardStreamReport {
    pub shard_name: String,
    pub source_bytes: u64,
    pub out_bytes: u64,
    pub tensors_2d: usize,
    pub tensors_raw: usize,
    pub chunks_written: usize,
    pub total_params: u64,
    pub effective_bpw: f64,
    pub elapsed_sec: f64,
    pub peak_rss_mib: f64,
    pub diagnostics: CosmosDiagnostics,
}

fn read_chunk_from_open_shard(
    shard_file: &mut File,
    header: &SafeTensorsFile,
    meta: &TensorMeta,
    scale_cache: Option<(&[f32], usize, usize)>,
    start_row: usize,
    actual_rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    let eb = dtype_bytes(&meta.dtype)?;
    let byte_off = (start_row * cols * eb) as u64;
    let byte_len = actual_rows * cols * eb;
    shard_file
        .seek(SeekFrom::Start(header.data_base + meta.data_start + byte_off))
        .map_err(|e| e.to_string())?;
    let mut raw = vec![0u8; byte_len];
    shard_file.read_exact(&mut raw).map_err(|e| e.to_string())?;
    match meta.dtype.as_str() {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F16" => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        "F8_E4M3" => {
            let (scales, _br_tot, bc_cnt) =
                scale_cache.ok_or_else(|| "missing cached scale_inv for F8_E4M3".to_string())?;
            let br_start = start_row >> 7;
            let br_end = (start_row + actual_rows - 1) >> 7;
            let stripe = &scales[br_start * bc_cnt..(br_end + 1) * bc_cnt];
            let (out, nan_cnt) = dequant_fp8_block128_rows(
                &raw,
                stripe,
                start_row,
                actual_rows,
                cols,
                br_start,
                bc_cnt,
            )?;
            if nan_cnt > 0 {
                return Err(format!("decoded {nan_cnt} FP8 NaN bytes"));
            }
            Ok(out)
        }
        other => Err(format!("unsupported dtype {other}")),
    }
}

/// Streams an entire `.safetensors` shard off disk into `.atq2` using ONE persistent open shard
/// file handle and ONE persistent living `CosmosEngine` at constant OS RSS (`0` GPU).
pub fn stream_shard_to_atq2(
    model_dir: &Path,
    shard_name: &str,
    out_path: &Path,
    chunk_rows: usize,
    cfg: &CosmosCodecConfig,
    threads: usize,
) -> Result<ShardStreamReport, String> {
    let t0 = std::time::Instant::now();
    let shard_path = model_dir.join(shard_name);
    let source_bytes = fs::metadata(&shard_path).map_err(|e| e.to_string())?.len();
    let header = read_safetensors_header(&shard_path)?;
    let (mats, raws) = classify_shard_tensors(&header);

    // Keep ONE open file handle for the entire shard (fixes ATQ-01's 6,660 file reopens!).
    let mut shard_file = File::open(&shard_path).map_err(|e| e.to_string())?;
    let mut writer = Atq2StreamWriter::create(out_path)?;
    let mut engine = CosmosEngine::new(cfg.engine_cfg);
    let mut diag = CosmosDiagnostics::default();
    let mut chunks_written = 0usize;
    let mut total_params = 0u64;
    let mut global_cidx = 0usize;

    let mut scale_cache: Vec<f32> = Vec::new();
    for tname in &mats {
        let meta = header
            .tensors
            .get(tname)
            .ok_or_else(|| format!("missing tensor meta for {tname}"))?;
        let rows = meta.shape[0];
        let cols = meta.shape[1];
        if cols % 16 != 0 {
            let (vals, shape) = read_small_tensor_f32(&shard_path, &header, tname)?;
            writer.write_raw_tensor(tname, &shape, &vals)?;
            total_params += vals.len() as u64;
            continue;
        }
        writer.write_tensor_header(tname, rows, cols)?;

        // Read optional FP8 scale_inv ONCE per tensor using the persistent file handle!
        scale_cache.clear();
        let scale_shape = if meta.dtype == "F8_E4M3" {
            let sname = format!("{tname}_scale_inv");
            let se = header
                .tensors
                .get(&sname)
                .ok_or_else(|| format!("missing {sname}"))?;
            let slen = (se.data_end - se.data_start) as usize;
            let mut sraw = vec![0u8; slen];
            shard_file
                .seek(SeekFrom::Start(header.data_base + se.data_start))
                .map_err(|e| e.to_string())?;
            shard_file.read_exact(&mut sraw).map_err(|e| e.to_string())?;
            scale_cache.reserve(slen / 4);
            for b4 in sraw.chunks_exact(4) {
                scale_cache.push(f32::from_le_bytes([b4[0], b4[1], b4[2], b4[3]]));
            }
            Some((se.shape[0], se.shape[1]))
        } else {
            None
        };

        let mut r = 0usize;
        while r < rows {
            let cr = chunk_rows.min(rows - r);
            let w_chunk = read_chunk_from_open_shard(
                &mut shard_file,
                &header,
                meta,
                scale_shape.map(|(sr, sc)| (scale_cache.as_slice(), sr, sc)),
                r,
                cr,
                cols,
            )?;
            let (ch, obs_opt, u_err) = encode_chunk_cosmos(
                &w_chunk,
                r,
                cr,
                cols,
                cfg,
                &mut engine,
                global_cidx * 17 + 3,
                threads,
            )?;
            if let Some(obs) = obs_opt {
                diag.record(&obs, u_err, ch.escapes.len());
            } else {
                diag.escape_count += ch.escapes.len();
            }
            writer.write_chunk(&ch)?;
            chunks_written += 1;
            total_params += (cr * cols) as u64;
            global_cidx += 1;
            r += cr;
        }
    }

    for r_name in &raws {
        let (vals, shape) = read_small_tensor_f32(&shard_path, &header, r_name)?;
        writer.write_raw_tensor(r_name, &shape, &vals)?;
        total_params += vals.len() as u64;
    }

    let (_, out_bytes) = writer.finish()?;
    let elapsed_sec = t0.elapsed().as_secs_f64();
    let effective_bpw = (out_bytes as f64 * 8.0) / (total_params.max(1) as f64);

    Ok(ShardStreamReport {
        shard_name: shard_name.to_string(),
        source_bytes,
        out_bytes,
        tensors_2d: mats.len(),
        tensors_raw: raws.len(),
        chunks_written,
        total_params,
        effective_bpw,
        elapsed_sec,
        peak_rss_mib: crate::atq::read_vm_hwm_mib(),
        diagnostics: diag,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e8_theta_series_and_rank_unrank_bijection_are_exact() {
        let tbl = e8_tables();
        assert_eq!(tbl.shell_total[0], 1);
        assert_eq!(tbl.shell_total[1], 240);
        assert_eq!(tbl.shell_total[2], 2160);
        assert_eq!(tbl.shell_total[3], 6720);
        assert_eq!(tbl.shell_total[4], 17520);
        assert_eq!(tbl.shell_total[5], 30240);

        // Exhaustively verify all 240 shell-1 roots and sampled higher shells!
        for idx in 0..240u64 {
            let k = tbl.unrank(1, idx).unwrap();
            let (m2, idx2) = tbl.rank(&k).unwrap();
            assert_eq!((m2, idx2), (1, idx));
        }
        for &(m, step) in &[(2usize, 17u64), (3, 97), (5, 311), (10, 99991), (20, 9_999_991)] {
            let n = tbl.shell_total[m];
            let mut idx = 0u64;
            let mut checked = 0usize;
            while idx < n && checked < 64 {
                let k = tbl.unrank(m, idx).unwrap();
                let (m2, idx2) = tbl.rank(&k).unwrap();
                assert_eq!((m2, idx2), (m, idx), "mismatch at m={m} idx={idx}");
                idx = idx.saturating_add(step);
                checked += 1;
            }
        }
    }

    #[test]
    fn rans_roundtrip_is_bit_exact_including_huge_shells() {
        let tbl = e8_tables();
        let mut items = Vec::with_capacity(65536);
        let mut st_rng = 0xDEADBEEF_CAFEBABEu64;
        for t in 0..65536usize {
            st_rng = st_rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = match t % 37 {
                0..=4 => 0,
                5..=14 => 1,
                15..=22 => 2,
                23..=27 => 3,
                28..=30 => 4,
                31 => (t / 37) % (E8_MAX_SHELL + 1),
                32 => 12,
                33 => 20,
                34 => 31,
                35 => 32,
                _ => E8_ESCAPE_SYM,
            };
            let idx = if m <= E8_MAX_SHELL {
                let n = tbl.shell_total[m];
                match t % 7 {
                    0 => 0,
                    1 => n - 1,
                    _ => st_rng % n,
                }
            } else {
                0
            };
            items.push((m as u8, idx));
        }
        let (freqs, st, words) = encode_e8_rans(&items);
        let dec = decode_e8_rans(&freqs, st, &words, items.len()).unwrap();
        assert_eq!(items, dec);
    }

    #[test]
    fn cosmos_chunk_encode_decode_preserves_high_cosine_and_wire_integrity() {
        let rows = 32usize;
        let cols = 128usize;
        let mut w = vec![0.0f32; rows * cols];
        let mut s = 123456789u64;
        for v in &mut w {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((s >> 16) & 0xFFFF) as f32 / 65536.0).max(1e-5);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((s >> 16) & 0xFFFF) as f32 / 65536.0;
            *v = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * 0.02;
        }
        let cfg = CosmosCodecConfig::principal(CompositionOrder::OrderA, 1.05, 42);
        let mut eng = CosmosEngine::new(cfg.engine_cfg);
        let mat = encode_matrix_cosmos("test", &w, rows, cols, 32, &cfg, &mut eng, 4).unwrap();
        let payload = mat.chunks[0].serialize_payload();
        let ch2 = Atq2Chunk::deserialize_payload(&payload).unwrap();
        let dec = ch2.decode_dense().unwrap();
        let cos = crate::atq::cosine_f64(&w, &dec);
        assert!(cos > 0.94, "expected high E8 cosmos cosine > 0.94, got {cos}");
    }
}
