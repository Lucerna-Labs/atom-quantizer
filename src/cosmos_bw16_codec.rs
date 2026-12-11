//! Zero-GPU `ATQ-03` `16D` Barnes-Wall Lattice (`Lambda_16`) + Thermodynamic Helmholtz Free-Energy
//! Relaxation + Bose-Einstein Condensate (`BEC`) + Cross-Domain Atom Streaming Codec (`ATQ3`).
//!
//! Features:
//! - Exact `[16, 5, 8]` Reed-Muller `Lambda_16` (`BW16`) nearest-point & Helmholtz free-energy
//!   relaxation (`cosmos_field_principles::{nearest_bw16, helmholtz_relax_bw16}`)
//! - Exact `u128` DP combinatorial bijection (`bw16_rank` <-> `bw16_unrank`) over shells `0..=48`
//!   (`||z||^2 = 4*m`, Conway-Sloane theta series `1, 0, 4320, 61440, 522720, ...`)
//! - Exact zero-dependency `64`-bit `rANS` entropy coder supporting arbitrary `u128` shell cardinalities
//! - Pure Random-Matrix Marchenko-Pastur Bose-Einstein Condensate (`BEC`) macroscopic mode separation
//! - Persistent living `CosmosEngine` (`free_energy_temp`, `conformal_metric`, `transport_angles`,
//!   `heal_gain`, `wave_coupling`) carried across chunks/tensors/shards at constant OS RSS (`0` GPU)
//! - Framed CRC-64 `ATQ3` streaming container & blind disk verifier with single open shard handle.

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use cosmos_field_engine::{
    apply_mera_disentangler, bw16_shell_index, helmholtz_relax_bw16,
    marchenko_pastur_bec_threshold, nearest_bw16, ChaosMode, CompositionOrder, CosmosEngine,
    CosmosObservation, DomainMask, EngineConfig, QuantumBaseMode, ThermalRegime, RM16_CODEWORDS,
    SLOTS,
};

use crate::cosmos_codec::CosmosDiagnostics;
use crate::oq;
use crate::safetensors::{
    bf16_to_f32, classify_shard_tensors, dequant_fp8_block128_rows, dtype_bytes, f16_to_f32,
    f32_to_f16, read_safetensors_header, read_small_tensor_f32, SafeTensorsFile, TensorMeta,
};

pub const ATQ3_MAGIC: &[u8; 4] = b"ATQ3";
pub const ATQ3_VERSION: u32 = 3;

/// Maximum `BW16` shell indexed combinatorially (`||z||^2 = 4*m`, `m=48` -> `||z|| = 13.86`).
pub const BW16_MAX_SHELL: usize = 48;
pub const BW16_ESCAPE_SYM: usize = BW16_MAX_SHELL + 1; // 49
pub const BW16_NUM_SYMS: usize = BW16_MAX_SHELL + 2; // 50

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u64 = 1u64 << RANS_PROB_BITS; // 4096
const RANS_L: u64 = 1u64 << 31;

/// Precomputed exact `u128` DP tables for bijective `16D` Barnes-Wall `Lambda_16` ranking/unranking.
struct Bw16Tables {
    /// Even coords `z_i = 2*a_i`: `dp_e[r 0..=16][p 0..2][s 0..=MAX_M]` where `sum(a_i^2) = s`.
    dp_e: Vec<u128>,
    /// Odd coords `z_i = 2*a_i + 1`: `dp_o[r 0..=16][p 0..2][s 0..=4*MAX_M]` where `sum((2*a_i+1)^2) = s`.
    dp_o: Vec<u128>,
    stride_e: usize,
    stride_o: usize,
    count_c0: [u128; BW16_MAX_SHELL + 1],
    count_c16: [u128; BW16_MAX_SHELL + 1],
    count_c8_one: [u128; BW16_MAX_SHELL + 1],
    shell_total: [u128; BW16_MAX_SHELL + 1],
    log2_total: [f64; BW16_MAX_SHELL + 1],
    /// Precomputed even/odd coordinate indices for each of the 30 weight-8 cosets.
    w8_pos_e: [[u8; 8]; 30],
    w8_pos_o: [[u8; 8]; 30],
    coset_to_w8_ord: [i8; 32],
}

impl Bw16Tables {
    #[inline]
    fn ie(&self, r: usize, p: usize, s: usize) -> usize {
        (r * 2 + p) * self.stride_e + s
    }

    #[inline]
    fn io(&self, r: usize, p: usize, s: usize) -> usize {
        (r * 2 + p) * self.stride_o + s
    }

    fn build() -> Self {
        let max_se = BW16_MAX_SHELL;
        let max_so = 4 * BW16_MAX_SHELL;
        let stride_e = max_se + 1;
        let stride_o = max_so + 1;

        let mut dp_e = vec![0u128; 17 * 2 * stride_e];
        dp_e[0] = 1;
        let max_a = (max_se as f64).sqrt() as i32;
        for r in 1..=16usize {
            for p in 0..2usize {
                for s in 0..=max_se {
                    let mut acc = 0u128;
                    for a in -max_a..=max_a {
                        let a2 = (a * a) as usize;
                        if a2 <= s {
                            let prev_p = p ^ ((a & 1) as usize);
                            acc += dp_e[((r - 1) * 2 + prev_p) * stride_e + (s - a2)];
                        }
                    }
                    dp_e[(r * 2 + p) * stride_e + s] = acc;
                }
            }
        }

        let mut dp_o = vec![0u128; 17 * 2 * stride_o];
        dp_o[0] = 1;
        let max_v = (max_so as f64).sqrt() as i32;
        for r in 1..=16usize {
            for p in 0..2usize {
                for s in 0..=max_so {
                    let mut acc = 0u128;
                    let mut a = -(max_v / 2) - 1;
                    while 2 * a + 1 <= max_v {
                        let v = 2 * a + 1;
                        let v2 = (v * v) as usize;
                        if v2 <= s {
                            let prev_p = p ^ ((a & 1) as usize);
                            acc += dp_o[((r - 1) * 2 + prev_p) * stride_o + (s - v2)];
                        }
                        a += 1;
                    }
                    dp_o[(r * 2 + p) * stride_o + s] = acc;
                }
            }
        }

        let mut count_c0 = [0u128; BW16_MAX_SHELL + 1];
        let mut count_c16 = [0u128; BW16_MAX_SHELL + 1];
        let mut count_c8_one = [0u128; BW16_MAX_SHELL + 1];
        let mut shell_total = [0u128; BW16_MAX_SHELL + 1];
        let mut log2_total = [0.0f64; BW16_MAX_SHELL + 1];

        for m in 0..=BW16_MAX_SHELL {
            let c0 = dp_e[(16 * 2) * stride_e + m];
            let c16 = dp_o[(16 * 2) * stride_o + 4 * m];
            let mut c8 = 0u128;
            for se in 0..=m {
                let so = 4 * (m - se);
                c8 += dp_e[(8 * 2) * stride_e + se] * dp_o[(8 * 2) * stride_o + so]
                    + dp_e[(8 * 2 + 1) * stride_e + se] * dp_o[(8 * 2 + 1) * stride_o + so];
            }
            count_c0[m] = c0;
            count_c16[m] = c16;
            count_c8_one[m] = c8;
            let tot = c0 + c16 + 30 * c8;
            shell_total[m] = tot;
            log2_total[m] = if tot > 1 { (tot as f64).log2() } else { 0.0 };
        }

        let mut w8_pos_e = [[0u8; 8]; 30];
        let mut w8_pos_o = [[0u8; 8]; 30];
        let mut coset_to_w8_ord = [-1i8; 32];
        let mut ord = 0usize;
        for k in 0..32usize {
            if k == 0 || k == 16 {
                continue;
            }
            coset_to_w8_ord[k] = ord as i8;
            let mut ie = 0usize;
            let mut io = 0usize;
            for i in 0..16usize {
                if RM16_CODEWORDS[k][i] == 0 {
                    w8_pos_e[ord][ie] = i as u8;
                    ie += 1;
                } else {
                    w8_pos_o[ord][io] = i as u8;
                    io += 1;
                }
            }
            ord += 1;
        }

        Self {
            dp_e,
            dp_o,
            stride_e,
            stride_o,
            count_c0,
            count_c16,
            count_c8_one,
            shell_total,
            log2_total,
            w8_pos_e,
            w8_pos_o,
            coset_to_w8_ord,
        }
    }

    fn rank_even_slice(&self, a_vals: &[i32], mut rem_s: usize, mut rem_p: usize) -> u128 {
        let len = a_vals.len();
        let mut idx = 0u128;
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let target = a_vals[pos];
            let lim = (rem_s as f64).sqrt() as i32;
            for a in -lim..target {
                let a2 = (a * a) as usize;
                if a2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    idx += self.dp_e[self.ie(rem_r, np, rem_s - a2)];
                }
            }
            rem_s -= (target * target) as usize;
            rem_p ^= (target & 1) as usize;
        }
        idx
    }

    fn unrank_even_slice(&self, len: usize, mut rem_s: usize, mut rem_p: usize, mut idx: u128, out: &mut [i32]) {
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let lim = (rem_s as f64).sqrt() as i32;
            let mut chosen = 0i32;
            for a in -lim..=lim {
                let a2 = (a * a) as usize;
                if a2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    let cnt = self.dp_e[self.ie(rem_r, np, rem_s - a2)];
                    if idx < cnt {
                        chosen = a;
                        rem_s -= a2;
                        rem_p = np;
                        break;
                    }
                    idx -= cnt;
                }
            }
            out[pos] = chosen;
        }
    }

    fn rank_odd_slice(&self, a_vals: &[i32], mut rem_s: usize, mut rem_p: usize) -> u128 {
        let len = a_vals.len();
        let mut idx = 0u128;
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let target = a_vals[pos];
            let lim_v = (rem_s as f64).sqrt() as i32;
            let mut a = -(lim_v / 2) - 1;
            while a < target {
                let v = 2 * a + 1;
                let v2 = (v * v) as usize;
                if v2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    idx += self.dp_o[self.io(rem_r, np, rem_s - v2)];
                }
                a += 1;
            }
            let tv = 2 * target + 1;
            rem_s -= (tv * tv) as usize;
            rem_p ^= (target & 1) as usize;
        }
        idx
    }

    fn unrank_odd_slice(&self, len: usize, mut rem_s: usize, mut rem_p: usize, mut idx: u128, out: &mut [i32]) {
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let lim_v = (rem_s as f64).sqrt() as i32;
            let mut chosen = 0i32;
            let mut a = -(lim_v / 2) - 1;
            while 2 * a + 1 <= lim_v {
                let v = 2 * a + 1;
                let v2 = (v * v) as usize;
                if v2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    let cnt = self.dp_o[self.io(rem_r, np, rem_s - v2)];
                    if idx < cnt {
                        chosen = a;
                        rem_s -= v2;
                        rem_p = np;
                        break;
                    }
                    idx -= cnt;
                }
                a += 1;
            }
            out[pos] = chosen;
        }
    }

    /// Maps any `(z, coset_k)` in `Lambda_16` with `m <= BW16_MAX_SHELL` to its exact unique index in `0..N_bw(m)`.
    fn rank(&self, z: &[i32; 16], coset_k: u8) -> Option<(usize, u128)> {
        let m = bw16_shell_index(z) as usize;
        if m > BW16_MAX_SHELL {
            return None;
        }
        if coset_k == 0 {
            let mut a = [0i32; 16];
            for i in 0..16 {
                a[i] = z[i] >> 1;
            }
            return Some((m, self.rank_even_slice(&a, m, 0)));
        }
        if coset_k == 16 {
            let mut a = [0i32; 16];
            for i in 0..16 {
                a[i] = (z[i] - 1) >> 1;
            }
            return Some((m, self.count_c0[m] + self.rank_odd_slice(&a, 4 * m, 0)));
        }
        let ord = self.coset_to_w8_ord[coset_k as usize] as usize;
        let mut ae = [0i32; 8];
        let mut ao = [0i32; 8];
        let mut my_se = 0usize;
        let mut my_pe = 0usize;
        for j in 0..8 {
            let v = z[self.w8_pos_e[ord][j] as usize] >> 1;
            ae[j] = v;
            my_se += (v * v) as usize;
            my_pe ^= (v & 1) as usize;
        }
        for j in 0..8 {
            let v = (z[self.w8_pos_o[ord][j] as usize] - 1) >> 1;
            ao[j] = v;
        }
        let my_so = 4 * (m - my_se);
        let mut idx = self.count_c0[m] + self.count_c16[m] + (ord as u128) * self.count_c8_one[m];
        for se in 0..my_se {
            let so = 4 * (m - se);
            idx += self.dp_e[self.ie(8, 0, se)] * self.dp_o[self.io(8, 0, so)]
                + self.dp_e[self.ie(8, 1, se)] * self.dp_o[self.io(8, 1, so)];
        }
        if my_pe == 1 {
            idx += self.dp_e[self.ie(8, 0, my_se)] * self.dp_o[self.io(8, 0, my_so)];
        }
        let re = self.rank_even_slice(&ae, my_se, my_pe);
        let ro = self.rank_odd_slice(&ao, my_so, my_pe);
        let stride_o_cnt = self.dp_o[self.io(8, my_pe, my_so)];
        idx += re * stride_o_cnt + ro;
        Some((m, idx))
    }

    /// Exact inverse of `rank`: maps `(m, idx)` back to `z in Lambda_16`.
    fn unrank(&self, m: usize, mut idx: u128) -> Result<[i32; 16], String> {
        if m > BW16_MAX_SHELL || idx >= self.shell_total[m] {
            return Err(format!("invalid BW16 shell {m} idx {idx}"));
        }
        if idx < self.count_c0[m] {
            let mut a = [0i32; 16];
            self.unrank_even_slice(16, m, 0, idx, &mut a);
            let mut z = [0i32; 16];
            for i in 0..16 {
                z[i] = a[i] * 2;
            }
            return Ok(z);
        }
        idx -= self.count_c0[m];
        if idx < self.count_c16[m] {
            let mut a = [0i32; 16];
            self.unrank_odd_slice(16, 4 * m, 0, idx, &mut a);
            let mut z = [0i32; 16];
            for i in 0..16 {
                z[i] = a[i] * 2 + 1;
            }
            return Ok(z);
        }
        idx -= self.count_c16[m];
        let c8 = self.count_c8_one[m];
        let ord = (idx / c8) as usize;
        idx %= c8;
        let mut chosen_se = 0usize;
        let mut chosen_pe = 0usize;
        'outer: for se in 0..=m {
            let so = 4 * (m - se);
            for pe in 0..2usize {
                let cnt = self.dp_e[self.ie(8, pe, se)] * self.dp_o[self.io(8, pe, so)];
                if idx < cnt {
                    chosen_se = se;
                    chosen_pe = pe;
                    break 'outer;
                }
                idx -= cnt;
            }
        }
        let so = 4 * (m - chosen_se);
        let stride_o_cnt = self.dp_o[self.io(8, chosen_pe, so)];
        let re = idx / stride_o_cnt;
        let ro = idx % stride_o_cnt;
        let mut ae = [0i32; 8];
        let mut ao = [0i32; 8];
        self.unrank_even_slice(8, chosen_se, chosen_pe, re, &mut ae);
        self.unrank_odd_slice(8, so, chosen_pe, ro, &mut ao);
        let mut z = [0i32; 16];
        for j in 0..8 {
            z[self.w8_pos_e[ord][j] as usize] = ae[j] * 2;
            z[self.w8_pos_o[ord][j] as usize] = ao[j] * 2 + 1;
        }
        Ok(z)
    }
}

fn bw16_tables() -> &'static Bw16Tables {
    static TBL: OnceLock<Bw16Tables> = OnceLock::new();
    TBL.get_or_init(Bw16Tables::build)
}

// ─────────────────────── Exact 64-bit rANS supporting arbitrary u128 bases ───────────────────────

fn quantize_bw16_freqs(counts: &[u32; BW16_NUM_SYMS]) -> ([u16; BW16_NUM_SYMS], [u16; BW16_NUM_SYMS + 1]) {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut freqs = [0u16; BW16_NUM_SYMS];
    if total == 0 {
        freqs[0] = RANS_PROB_SCALE as u16;
    } else {
        let mut used = 0u64;
        let mut max_i = 0usize;
        let mut max_c = 0u32;
        for i in 0..BW16_NUM_SYMS {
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
            for i in 0..BW16_NUM_SYMS {
                if freqs[i] > 1 && freqs[i] > best_f {
                    best_f = freqs[i];
                    best_i = i;
                }
            }
            freqs[best_i] -= 1;
            used -= 1;
        }
    }
    let mut cdf = [0u16; BW16_NUM_SYMS + 1];
    for i in 0..BW16_NUM_SYMS {
        cdf[i + 1] = cdf[i] + freqs[i];
    }
    (freqs, cdf)
}

#[inline]
fn rans_put_u128(x: &mut u64, words: &mut Vec<u32>, val: u128, base: u128) {
    if base <= 1 {
        return;
    }
    if base <= (1u128 << 24) {
        let m = RANS_L as u128;
        let start = (val * m / base) as u64;
        let next = ((val + 1) * m / base) as u64;
        let freq = next - start;
        let limit = freq << 32;
        if *x >= limit {
            words.push(*x as u32);
            *x >>= 32;
        }
        *x = (*x / freq) * RANS_L + start + (*x % freq);
    } else {
        let hi_base = base.div_ceil(65536);
        let lo = val & 0xFFFF;
        let hi = val >> 16;
        rans_put_u128(x, words, hi, hi_base);
        rans_put_u128(x, words, lo, 65536);
    }
}

#[inline]
fn rans_get_u128(x: &mut u64, words: &[u32], pos: &mut usize, base: u128) -> Result<u128, String> {
    if base <= 1 {
        return Ok(0);
    }
    if base <= (1u128 << 24) {
        let m = RANS_L as u128;
        let slot = (*x & (RANS_L - 1)) as u128;
        let mut val = (slot * base) / m;
        let mut next = ((val + 1) * m) / base;
        if next <= slot {
            val += 1;
            next = ((val + 1) * m) / base;
        }
        let start = (val * m) / base;
        let freq = (next - start) as u64;
        *x = freq * (*x >> 31) + ((slot - start) as u64);
        if *x < RANS_L {
            if *pos == 0 {
                return Err("BW16 rANS stream underflow (u128)".into());
            }
            *pos -= 1;
            *x = (*x << 32) | (words[*pos] as u64);
        }
        Ok(val)
    } else {
        let hi_base = base.div_ceil(65536);
        let lo = rans_get_u128(x, words, pos, 65536)?;
        let hi = rans_get_u128(x, words, pos, hi_base)?;
        let val = (hi << 16) | lo;
        if val >= base {
            return Err("BW16 rANS split u128 out of range".into());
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
    freqs: &[u16; BW16_NUM_SYMS],
    cdf: &[u16; BW16_NUM_SYMS + 1],
) -> Result<usize, String> {
    let slot = (*x & (RANS_PROB_SCALE - 1)) as u16;
    let mut lo = 0usize;
    let mut hi = BW16_NUM_SYMS;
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
        return Err("BW16 rANS zero-freq symbol".into());
    }
    *x = f * (*x >> RANS_PROB_BITS) + ((slot as u64) - start);
    if *x < RANS_L {
        if *pos == 0 {
            return Err("BW16 rANS stream underflow (sym)".into());
        }
        *pos -= 1;
        *x = (*x << 32) | (words[*pos] as u64);
    }
    Ok(sym)
}

pub fn encode_bw16_rans(items: &[(u8, u128)]) -> ([u16; BW16_NUM_SYMS], u64, Vec<u32>) {
    let tbl = bw16_tables();
    let mut counts = [0u32; BW16_NUM_SYMS];
    for &(sym, _) in items {
        counts[(sym as usize).min(BW16_ESCAPE_SYM)] += 1;
    }
    let (freqs, cdf) = quantize_bw16_freqs(&counts);
    let mut x = RANS_L;
    let mut words = Vec::with_capacity(items.len() + 16);
    for &(sym, idx) in items.iter().rev() {
        let s = sym as usize;
        if s <= BW16_MAX_SHELL {
            let base = tbl.shell_total[s];
            if base > 1 {
                rans_put_u128(&mut x, &mut words, idx, base);
            }
        }
        rans_put_sym(&mut x, &mut words, freqs[s] as u64, cdf[s] as u64);
    }
    (freqs, x, words)
}

pub fn decode_bw16_rans(
    freqs: &[u16; BW16_NUM_SYMS],
    final_state: u64,
    words: &[u32],
    count: usize,
) -> Result<Vec<(u8, u128)>, String> {
    let tbl = bw16_tables();
    let mut cdf = [0u16; BW16_NUM_SYMS + 1];
    for i in 0..BW16_NUM_SYMS {
        cdf[i + 1] = cdf[i].checked_add(freqs[i]).ok_or("BW16 rANS freq overflow")?;
    }
    if cdf[BW16_NUM_SYMS] as u64 != RANS_PROB_SCALE {
        return Err("invalid BW16 rANS freq table sum".into());
    }
    let mut x = final_state;
    let mut pos = words.len();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let s = rans_get_sym(&mut x, words, &mut pos, freqs, &cdf)?;
        let idx = if s <= BW16_MAX_SHELL {
            let base = tbl.shell_total[s];
            if base > 1 {
                rans_get_u128(&mut x, words, &mut pos, base)?
            } else {
                0
            }
        } else {
            0
        };
        out.push((s as u8, idx));
    }
    if pos != 0 || x != RANS_L {
        return Err(format!("BW16 rANS final state mismatch: pos={pos}, x={x:#x}"));
    }
    Ok(out)
}

// ─────────────────────── Bose-Einstein Condensate (BEC) Ground-State Modes ───────────────────────

const BEC_V_DELTA: f64 = 0.45;

/// Shared `BW16` + `rANS` block holding all `k_bec` macroscopic Bose-Einstein Condensate modes
/// in one joint frequency table (eliminates per-mode `rANS` header overhead!).
#[derive(Clone, Debug)]
pub struct BecCondensate {
    pub num_modes: usize,
    pub u_f16: Vec<u16>,         // num_modes * c_rows
    pub v_scales_f16: Vec<u16>,  // num_modes
    pub rans_freqs: [u16; BW16_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 16]>,
}

impl Default for BecCondensate {
    fn default() -> Self {
        Self {
            num_modes: 0,
            u_f16: Vec::new(),
            v_scales_f16: Vec::new(),
            rans_freqs: [0u16; BW16_NUM_SYMS],
            rans_state: 0,
            rans_words: Vec::new(),
            escapes: Vec::new(),
        }
    }
}

impl BecCondensate {
    pub fn wire_bytes(&self) -> usize {
        if self.num_modes == 0 {
            return 0;
        }
        self.u_f16.len() * 2
            + self.v_scales_f16.len() * 2
            + BW16_NUM_SYMS * 2
            + 8
            + 4
            + self.rans_words.len() * 4
            + 4
            + self.escapes.len() * 32
    }

    pub fn add_decoded_into(&self, work: &mut [f32], rows: usize, cols: usize) -> Result<(), String> {
        if self.num_modes == 0 {
            return Ok(());
        }
        let tbl = bw16_tables();
        let fibers_per_mode = cols / 16;
        let total_items = self.num_modes * fibers_per_mode;
        let items = decode_bw16_rans(&self.rans_freqs, self.rans_state, &self.rans_words, total_items)?;
        let mut esc_c = 0usize;
        let mut v_buf = vec![0.0f32; cols];
        for m in 0..self.num_modes {
            let scale = f16_to_f32(self.v_scales_f16[m]);
            for f in 0..fibers_per_mode {
                let (sym, idx) = items[m * fibers_per_mode + f];
                let z = if (sym as usize) <= BW16_MAX_SHELL {
                    tbl.unrank(sym as usize, idx)?
                } else {
                    if esc_c >= self.escapes.len() {
                        return Err("BEC BW16 escape underflow".into());
                    }
                    let e = self.escapes[esc_c];
                    esc_c += 1;
                    let mut zi = [0i32; 16];
                    for j in 0..16 {
                        zi[j] = e[j] as i32;
                    }
                    zi
                };
                for j in 0..16 {
                    v_buf[f * 16 + j] = (z[j] as f32) * scale;
                }
            }
            let u_off = m * rows;
            for r in 0..rows {
                let ur = f16_to_f32(self.u_f16[u_off + r]);
                let row = &mut work[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    row[c] += ur * v_buf[c];
                }
            }
        }
        Ok(())
    }
}

/// Exact cyclic Jacobi eigensolver for small symmetric `n x n` Gram matrices (`n <= 128`).
/// Returns eigenvalues sorted descending alongside their exact orthonormal eigenvectors.
fn jacobi_sym_desc(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..10 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-11 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut evals = Vec::with_capacity(n);
    let mut evecs = Vec::with_capacity(n);
    for idx in order {
        evals.push(a[idx * n + idx]);
        let mut col = Vec::with_capacity(n);
        for r in 0..n {
            col.push(v[r * n + idx]);
        }
        evecs.push(col);
    }
    (evals, evecs)
}

/// Extracts macroscopic Bose-Einstein Condensate eigenmodes whose eigenvalue exceeds the
/// exact Marchenko-Pastur critical bulk edge `1.5 * (1 + sqrt(rows/cols))^2 * mean_ev`.
/// Uses exact cyclic Jacobi for `rows <= 128` (exact convergence on closely spaced attention modes!)
/// and fast matrix-free subspace iteration for larger chunks (`rows > 128`).
fn extract_bec_modes(
    residual: &mut [f32],
    rows: usize,
    cols: usize,
    max_modes: usize,
    threads: usize,
) -> BecCondensate {
    if rows < 32 || cols < 128 || max_modes == 0 {
        return BecCondensate::default();
    }
    let cap_k = max_modes.min(rows / 6).min(10);
    if cap_k == 0 {
        return BecCondensate::default();
    }

    let total_sq: f64 = residual.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let mean_ev = total_sq / ((rows * cols) as f64);
    if mean_ev <= 1e-18 {
        return BecCondensate::default();
    }
    let crit_ev = marchenko_pastur_bec_threshold(rows, cols, mean_ev);

    let mut chosen_us: Vec<Vec<f64>> = Vec::new();
    if rows <= 128 {
        // Exact `rows x rows` symmetric Gram matrix `G = (R R^T) / cols` + exact Jacobi!
        let mut gram = vec![0.0f64; rows * rows];
        let inv_c = 1.0 / (cols as f64);
        for i in 0..rows {
            let ri = &residual[i * cols..(i + 1) * cols];
            for j in i..rows {
                let rj = &residual[j * cols..(j + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc += (ri[c] as f64) * (rj[c] as f64);
                }
                let val = acc * inv_c;
                gram[i * rows + j] = val;
                gram[j * rows + i] = val;
            }
        }
        let (evals, evecs) = jacobi_sym_desc(gram, rows);
        for k in 0..cap_k {
            if evals[k] > crit_ev {
                chosen_us.push(evecs[k].clone());
            } else {
                break;
            }
        }
    } else {
        // Fast matrix-free power iteration for large chunks (exits immediately on random experts!)
        let nw = threads.clamp(1, 24).min(rows);
        for m_idx in 0..cap_k {
            let mut u = vec![0.0f64; rows];
            for r in 0..rows {
                u[r] = (((r as f64) * 0.731 + (m_idx as f64) * 1.913 + 0.37).sin()) + 0.13;
            }
            for pu in &chosen_us {
                let d: f64 = u.iter().zip(pu).map(|(a, b)| a * b).sum();
                for r in 0..rows {
                    u[r] -= d * pu[r];
                }
            }
            let mut un = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if un <= 1e-12 {
                break;
            }
            for x in &mut u {
                *x /= un;
            }
            let mut ev = 0.0f64;
            let mut v = vec![0.0f64; cols];
            let iters = if m_idx == 0 { 10 } else { 14 };
            for _ in 0..iters {
                for x in &mut v {
                    *x = 0.0;
                }
                let rpw = rows.div_ceil(nw);
                let mut v_parts: Vec<Vec<f64>> = Vec::with_capacity(nw);
                std::thread::scope(|s| {
                    let mut hs = Vec::with_capacity(nw);
                    for tid in 0..nw {
                        let rs = tid * rpw;
                        if rs >= rows {
                            continue;
                        }
                        let re = (rs + rpw).min(rows);
                        let r_ref = &*residual;
                        let u_ref = &u;
                        hs.push(s.spawn(move || {
                            let mut lv = vec![0.0f64; cols];
                            for r in rs..re {
                                let ur = u_ref[r];
                                let row = &r_ref[r * cols..(r + 1) * cols];
                                for c in 0..cols {
                                    lv[c] += ur * (row[c] as f64);
                                }
                            }
                            lv
                        }));
                    }
                    for h in hs {
                        v_parts.push(h.join().unwrap());
                    }
                });
                for vp in v_parts {
                    for c in 0..cols {
                        v[c] += vp[c];
                    }
                }
                let mut u_new = vec![0.0f64; rows];
                let inv_c = 1.0 / (cols as f64);
                std::thread::scope(|s| {
                    let mut rest: &mut [f64] = &mut u_new;
                    for tid in 0..nw {
                        let rs = tid * rpw;
                        if rs >= rows {
                            break;
                        }
                        let take = rpw.min(rows - rs);
                        let (sl, tl) = rest.split_at_mut(take);
                        rest = tl;
                        let r_ref = &*residual;
                        let v_ref = &v;
                        s.spawn(move || {
                            for lr in 0..take {
                                let row = &r_ref[(rs + lr) * cols..(rs + lr + 1) * cols];
                                let mut acc = 0.0f64;
                                for c in 0..cols {
                                    acc += (row[c] as f64) * v_ref[c];
                                }
                                sl[lr] = acc * inv_c;
                            }
                        });
                    }
                });
                for pu in &chosen_us {
                    let d: f64 = u_new.iter().zip(pu).map(|(a, b)| a * b).sum();
                    for r in 0..rows {
                        u_new[r] -= d * pu[r];
                    }
                }
                ev = u_new.iter().zip(&u).map(|(a, b)| a * b).sum::<f64>();
                un = u_new.iter().map(|x| x * x).sum::<f64>().sqrt();
                if un <= 1e-12 {
                    ev = 0.0;
                    break;
                }
                for r in 0..rows {
                    u[r] = u_new[r] / un;
                }
            }
            if ev <= crit_ev {
                break;
            }
            chosen_us.push(u);
        }
    }

    if chosen_us.is_empty() {
        return BecCondensate::default();
    }

    let tbl = bw16_tables();
    let n_bw16 = cols / 16;
    let num_modes = chosen_us.len();
    let mut u_f16_all = Vec::with_capacity(num_modes * rows);
    let mut v_scales_f16 = Vec::with_capacity(num_modes);
    let mut all_v_items = Vec::with_capacity(num_modes * n_bw16);
    let mut all_v_escapes = Vec::new();

    for u in &chosen_us {
        let u_f16: Vec<u16> = u.iter().map(|&x| f32_to_f16(x as f32)).collect();
        let u_dec: Vec<f32> = u_f16.iter().map(|&h| f16_to_f32(h)).collect();
        let u_dec_sq: f64 = u_dec.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let inv_u_sq = if u_dec_sq > 1e-12 { 1.0 / u_dec_sq } else { 1.0 };

        let mut v_exact = vec![0.0f64; cols];
        for r in 0..rows {
            let ur = (u_dec[r] as f64) * inv_u_sq;
            let row = &residual[r * cols..(r + 1) * cols];
            for c in 0..cols {
                v_exact[c] += ur * (row[c] as f64);
            }
        }

        let v_rms = (v_exact.iter().map(|x| x * x).sum::<f64>() / (cols.max(1) as f64)).sqrt();
        let d_raw = (v_rms * BEC_V_DELTA).max(1e-12);
        let inv_d = 1.0 / d_raw;
        let mut zs_all = Vec::with_capacity(n_bw16);
        let mut dot_vq = 0.0f64;
        let mut dot_qq = 0.0f64;
        for f in 0..n_bw16 {
            let mut xs = [0.0f64; 16];
            for j in 0..16 {
                xs[j] = v_exact[f * 16 + j] * inv_d;
            }
            let (z, k_coset) = nearest_bw16(xs);
            for j in 0..16 {
                let qv = z[j] as f64;
                dot_vq += v_exact[f * 16 + j] * qv;
                dot_qq += qv * qv;
            }
            if let Some((m_u, idx)) = tbl.rank(&z, k_coset) {
                all_v_items.push((m_u as u8, idx));
            } else {
                all_v_items.push((BW16_ESCAPE_SYM as u8, 0));
                let mut e16 = [0i16; 16];
                for j in 0..16 {
                    e16[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                }
                all_v_escapes.push(e16);
            }
            zs_all.push(z);
        }
        let s_opt = if dot_qq > 1e-12 {
            (dot_vq / dot_qq) as f32
        } else {
            d_raw as f32
        };
        let s16 = f32_to_f16(s_opt);
        let s_dec = f16_to_f32(s16);
        let mut v_dec = vec![0.0f32; cols];
        for f in 0..n_bw16 {
            let z = zs_all[f];
            for j in 0..16 {
                v_dec[f * 16 + j] = (z[j] as f32) * s_dec;
            }
        }
        for r in 0..rows {
            let ur = u_dec[r];
            let row = &mut residual[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] -= ur * v_dec[c];
            }
        }
        u_f16_all.extend_from_slice(&u_f16);
        v_scales_f16.push(s16);
    }

    let (rans_freqs, rans_state, rans_words) = encode_bw16_rans(&all_v_items);
    BecCondensate {
        num_modes,
        u_f16: u_f16_all,
        v_scales_f16,
        rans_freqs,
        rans_state,
        rans_words,
        escapes: all_v_escapes,
    }
}

// ─────────────────────── ATQ-03 Configuration & Chunk Representation ───────────────────────

#[derive(Clone, Copy, Debug)]
pub struct Atq3CodecConfig {
    /// Base `BW16` lattice spacing (`~0.55` targets `~2.00 bpw` with Helmholtz relaxation).
    pub base_delta: f32,
    /// Base Helmholtz Free-Energy temperature multiplier (`~0.125` for `BW16` at `2.00 bpw`).
    pub helmholtz_lambda: f64,
    /// Conformal metric exponent modulating local lattice spacing across the 16 cells.
    pub conformal_beta: f32,
    /// Enable Marchenko-Pastur Bose-Einstein Condensate ground-state mode extraction.
    pub enable_bec: bool,
    /// Enable 2D column-wise Holographic MERA disentangling on 16-row tiles.
    pub use_2d_mera: bool,
    /// Enable persistent multi-domain `CosmosEngine`.
    pub use_cosmos_engine: bool,
    pub engine_cfg: EngineConfig,
}

impl Atq3CodecConfig {
    pub fn principal(order: CompositionOrder, base_delta: f32, helmholtz_lambda: f64, seed: u64) -> Self {
        Self {
            base_delta,
            helmholtz_lambda,
            conformal_beta: 0.16,
            enable_bec: true,
            use_2d_mera: true,
            use_cosmos_engine: true,
            engine_cfg: EngineConfig::nominal(order, seed),
        }
    }

    pub fn flat_bw16_control(base_delta: f32) -> Self {
        Self {
            base_delta,
            helmholtz_lambda: 0.0,
            conformal_beta: 0.0,
            enable_bec: false,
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

#[derive(Clone, Debug)]
pub struct Atq3Chunk {
    pub start_row: usize,
    pub rows: usize,
    pub cols: usize,
    pub phase_idx: u32,
    pub flags: u32,
    pub chunk_rms_f16: u16,
    pub global_gain_f16: u16,
    pub cell_delta_f16: [u16; SLOTS],
    pub transport_angles_f16: [u16; SLOTS],
    pub heal_gain_f16: [u16; SLOTS],
    pub bec: BecCondensate,
    pub rans_freqs: [u16; BW16_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 16]>,
}

impl Atq3Chunk {
    pub fn serialize_payload(&self) -> Vec<u8> {
        let bec_bytes = self.bec.wire_bytes();
        let cap = 64
            + SLOTS * 6
            + 4
            + bec_bytes
            + BW16_NUM_SYMS * 2
            + self.rans_words.len() * 4
            + self.escapes.len() * 32;
        let mut b = Vec::with_capacity(cap);
        b.extend_from_slice(&(self.start_row as u32).to_le_bytes());
        b.extend_from_slice(&(self.rows as u32).to_le_bytes());
        b.extend_from_slice(&(self.cols as u32).to_le_bytes());
        b.extend_from_slice(&self.phase_idx.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b.extend_from_slice(&self.chunk_rms_f16.to_le_bytes());
        b.extend_from_slice(&self.global_gain_f16.to_le_bytes());
        for &d in &self.cell_delta_f16 {
            b.extend_from_slice(&d.to_le_bytes());
        }
        for &a in &self.transport_angles_f16 {
            b.extend_from_slice(&a.to_le_bytes());
        }
        for &h in &self.heal_gain_f16 {
            b.extend_from_slice(&h.to_le_bytes());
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
        let bec_bytes = self.bec.wire_bytes();
        // 8-byte len + 1-byte tag + payload + 8-byte CRC-64
        17 + 24
            + SLOTS * 6
            + 2
            + bec_bytes
            + BW16_NUM_SYMS * 2
            + 8
            + 4
            + self.rans_words.len() * 4
            + 4
            + self.escapes.len() * 32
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
            let mut rans_freqs = [0u16; BW16_NUM_SYMS];
            for i in 0..BW16_NUM_SYMS {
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
                let mut esc = [0i16; 16];
                for j in 0..16 {
                    esc[j] = rd_u16(&mut r)? as i16;
                }
                escapes.push(esc);
            }
            BecCondensate {
                num_modes: n_bec,
                u_f16,
                v_scales_f16,
                rans_freqs,
                rans_state,
                rans_words,
                escapes,
            }
        } else {
            BecCondensate::default()
        };

        let mut rans_freqs = [0u16; BW16_NUM_SYMS];
        for i in 0..BW16_NUM_SYMS {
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
            let mut esc = [0i16; 16];
            for j in 0..16 {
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
            cell_delta_f16,
            transport_angles_f16,
            heal_gain_f16,
            bec,
            rans_freqs,
            rans_state,
            rans_words,
            escapes,
        })
    }

    pub fn decode_dense(&self) -> Result<Vec<f32>, String> {
        let tbl = bw16_tables();
        let n_elems = self.rows * self.cols;
        let n_bw16 = n_elems / 16;
        let decoded_items =
            decode_bw16_rans(&self.rans_freqs, self.rans_state, &self.rans_words, n_bw16)?;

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
        let fibers_per_row = self.cols / 16;
        let g_gain = f16_to_f32(self.global_gain_f16);

        for r in 0..self.rows {
            for f in 0..fibers_per_row {
                let g_idx = r * fibers_per_row + f;
                let cell = ((f * SLOTS) / fibers_per_row.max(1)).min(SLOTS - 1);
                let delta = cell_delta[cell];
                let hg = if do_heal { heal[cell] } else { 1.0 };
                let (sym, idx) = decoded_items[g_idx];
                let z = if (sym as usize) <= BW16_MAX_SHELL {
                    tbl.unrank(sym as usize, idx)?
                } else {
                    if esc_cursor >= self.escapes.len() {
                        return Err("BW16 escape buffer underflow".into());
                    }
                    let e = self.escapes[esc_cursor];
                    esc_cursor += 1;
                    let mut zi = [0i32; 16];
                    for j in 0..16 {
                        zi[j] = e[j] as i32;
                    }
                    zi
                };
                let scale = delta * g_gain * hg;
                let off = r * self.cols + f * 16;
                for j in 0..16 {
                    work[off + j] = (z[j] as f32) * scale;
                }
            }
        }

        if do_fold && do_2d_mera && self.rows >= 16 {
            apply_2d_col_mera_par(&mut work, self.rows, self.cols, &angles, true);
        }

        let mut dummy_cfg = EngineConfig::nominal(CompositionOrder::OrderA, 1);
        dummy_cfg.domains.space_fold = do_fold;
        dummy_cfg.domains.rf_dispersion = do_rf;
        let dummy_eng = CosmosEngine::new(dummy_cfg);

        let chunk_rms = f16_to_f32(self.chunk_rms_f16);
        for r in 0..self.rows {
            let row = &mut work[r * self.cols..(r + 1) * self.cols];
            if do_fold || do_rf {
                dummy_eng.transform_manifold(row, &angles, (self.phase_idx as usize) + r, true);
            }
            for x in row.iter_mut() {
                *x *= chunk_rms;
            }
        }

        // Re-add exact Bose-Einstein Condensate ground-state modes!
        self.bec.add_decoded_into(&mut work, self.rows, self.cols)?;

        Ok(work)
    }
}

fn apply_2d_col_mera_par(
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
            va[s] += rms * (1.0 + 0.25 * (max_a / (rms + 1e-6)));
            vb[s] += (diff_e / ((c1 - c0).max(1) as f64)).sqrt();
        }
    }
    (va, vb)
}

/// Encodes one chunk (`c_rows x cols`) through:
/// 1. Marchenko-Pastur Bose-Einstein Condensate (`BEC`) macroscopic mode separation,
/// 2. Unified chunk water-filling RMS scaling,
/// 3. Persistent living multi-domain `CosmosEngine` step (`conformal_metric`, `free_energy_temp`,
///    `transport_angles`, `heal_gain`),
/// 4. Exact unitary 2D/1D Space Folding & RF Airy-Fresnel Dispersion on the thermal bulk,
/// 5. 2-iteration Thermodynamic Helmholtz Free-Energy `16D` Barnes-Wall `Lambda_16` relaxation,
/// 6. Exact `u128` combinatorial ranking + `64`-bit `rANS` entropy coding (`0` GPU, 24 threads).
pub fn encode_chunk_atq3(
    w_chunk: &[f32],
    start_row: usize,
    c_rows: usize,
    cols: usize,
    cfg: &Atq3CodecConfig,
    engine: &mut CosmosEngine,
    phase_idx: usize,
    threads: usize,
) -> Result<(Atq3Chunk, Option<CosmosObservation>, f64), String> {
    if cols % 16 != 0 {
        return Err(format!("cols {cols} must be a multiple of 16"));
    }
    let tbl = bw16_tables();

    // 1. Copy chunk & extract macroscopic Bose-Einstein Condensate ground-state modes (if enabled).
    let mut work = w_chunk.to_vec();
    let bec = if cfg.enable_bec && cfg.use_cosmos_engine {
        extract_bec_modes(&mut work, c_rows, cols, 10, threads)
    } else {
        BecCondensate::default()
    };
    let bec_bits = (bec.wire_bytes() as f64) * 8.0;
    let bec_bpw = bec_bits / ((c_rows * cols).max(1) as f64);

    // 2. Unified chunk RMS water-filling scale (preserves natural energy hierarchy across rows!).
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

    // 3. Step persistent living multi-domain CosmosEngine on Dual-View Perception.
    let (obs_opt, metric, fe_temp, angles, heal) = if cfg.use_cosmos_engine {
        let (va, vb) = extract_dual_views(&work, c_rows, cols);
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
    if do_fold { flags |= 1; }
    if do_rf { flags |= 2; }
    if do_2d_mera { flags |= 4; }
    if do_heal { flags |= 8; }

    // 4. Exact unitary Space Folding + RF Airy-Fresnel Dispersion on the thermal bulk residual.
    let mut max_unitary_err = 0.0f64;
    if do_fold || do_rf {
        let pre_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let nw = threads.clamp(1, 24).min(c_rows.max(1));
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
            apply_2d_col_mera_par(&mut work, c_rows, cols, &angles, false);
        }
        let post_norm_sq: f64 = work.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if pre_norm_sq > 1e-12 {
            max_unitary_err =
                ((post_norm_sq.sqrt() - pre_norm_sq.sqrt()).abs()) / pre_norm_sq.sqrt();
        }
    }

    // 5. Compute conformal local `BW16` spacing + rate-budgeted adjustment when BEC modes are present.
    let rate_scale = 2.0f32.powf(0.60 * (bec_bpw as f32));
    let eff_base_delta = cfg.base_delta * rate_scale;
    let mut cell_delta_f16 = [0u16; SLOTS];
    let mut cell_delta = [eff_base_delta; SLOTS];
    let mut transport_angles_f16 = [0u16; SLOTS];
    let mut heal_gain_f16 = [0u16; SLOTS];
    let mut cell_temp = [cfg.helmholtz_lambda; SLOTS];

    for i in 0..SLOTS {
        let m_i = (metric[i] as f32).clamp(0.40, 2.50);
        let d_i = if cfg.use_cosmos_engine && cfg.conformal_beta > 0.0 {
            eff_base_delta / m_i.powf(cfg.conformal_beta)
        } else {
            eff_base_delta
        };
        let d16 = f32_to_f16(d_i.clamp(0.18, 3.0));
        cell_delta_f16[i] = d16;
        cell_delta[i] = f16_to_f32(d16).max(1e-5);
        transport_angles_f16[i] = f32_to_f16(angles[i] as f32);
        let h_val = if do_heal { heal[i] as f32 } else { 1.0 };
        heal_gain_f16[i] = f32_to_f16(h_val);
        // Scale local Helmholtz free-energy temperature with living Thermostate field & BEC shift
        let t_scale = (rate_scale as f64) * (rate_scale as f64);
        cell_temp[i] = cfg.helmholtz_lambda * t_scale * fe_temp[i];
    }

    // 6. 2-iteration Thermodynamic Helmholtz Free-Energy Relaxation on `16D` Barnes-Wall `Lambda_16`!
    let fibers_per_row = cols / 16;
    let total_fibers = c_rows * fibers_per_row;
    let nw = threads.clamp(1, 24).min(c_rows.max(1));
    let rpw = c_rows.div_ceil(nw);

    let mut shell_entropy = [0.0f64; BW16_NUM_SYMS];
    shell_entropy[0] = 2.5;
    for m in 1..=BW16_MAX_SHELL {
        shell_entropy[m] = 3.0 + tbl.log2_total[m];
    }
    shell_entropy[BW16_ESCAPE_SYM] = 256.0;

    let use_helmholtz = cfg.helmholtz_lambda > 0.0;
    let n_iters = if use_helmholtz { 2 } else { 1 };
    let mut g_est = 1.0f64;
    let mut final_items: Vec<(u8, u128)> = Vec::new();
    let mut final_escapes: Vec<[i16; 16]> = Vec::new();

    for iter in 0..n_iters {
        let is_last = iter + 1 == n_iters;
        let se_ref = &shell_entropy;
        let work_ref = &work;

        #[allow(clippy::type_complexity)]
        let mut parts: Vec<(Vec<(u8, u128)>, Vec<[i16; 16]>, [u32; BW16_NUM_SYMS], f64, f64)> =
            Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let rs = tid * rpw;
                if rs >= c_rows {
                    continue;
                }
                let re = (rs + rpw).min(c_rows);
                hs.push(s.spawn(move || {
                    let mut items = if is_last {
                        Vec::with_capacity((re - rs) * fibers_per_row)
                    } else {
                        Vec::new()
                    };
                    let mut escs = Vec::new();
                    let mut cnts = [0u32; BW16_NUM_SYMS];
                    let mut dwq = 0.0f64;
                    let mut dqq = 0.0f64;

                    for r in rs..re {
                        for f in 0..fibers_per_row {
                            let cell = ((f * SLOTS) / fibers_per_row.max(1)).min(SLOTS - 1);
                            let delta = cell_delta[cell] as f64;
                            let hg = if do_heal {
                                f16_to_f32(heal_gain_f16[cell]) as f64
                            } else {
                                1.0
                            };
                            let off = r * cols + f * 16;
                            let mut x16 = [0.0f64; 16];
                            for j in 0..16 {
                                x16[j] = work_ref[off + j] as f64;
                            }
                            let (z, k_coset, m_sh) = if use_helmholtz && is_last {
                                helmholtz_relax_bw16(
                                    x16,
                                    delta,
                                    g_est * hg,
                                    cell_temp[cell],
                                    se_ref,
                                )
                            } else {
                                let inv_d = 1.0 / delta.max(1e-12);
                                let mut xs = [0.0f64; 16];
                                for j in 0..16 {
                                    xs[j] = x16[j] * inv_d;
                                }
                                let (z0, k0) = nearest_bw16(xs);
                                let m0 = bw16_shell_index(&z0);
                                (z0, k0, m0)
                            };
                            let sc = delta * hg;
                            for j in 0..16 {
                                let qv = (z[j] as f64) * sc;
                                dwq += x16[j] * qv;
                                dqq += qv * qv;
                            }
                            let sym = if (m_sh as usize) <= BW16_MAX_SHELL {
                                m_sh as usize
                            } else {
                                BW16_ESCAPE_SYM
                            };
                            cnts[sym] += 1;
                            if is_last {
                                if let Some((m_u, idx)) = tbl.rank(&z, k_coset) {
                                    items.push((m_u as u8, idx));
                                } else {
                                    items.push((BW16_ESCAPE_SYM as u8, 0));
                                    let mut e16 = [0i16; 16];
                                    for j in 0..16 {
                                        e16[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                                    }
                                    escs.push(e16);
                                }
                            }
                        }
                    }
                    (items, escs, cnts, dwq, dqq)
                }));
            }
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });

        let mut total_cnts = [0u32; BW16_NUM_SYMS];
        let mut sum_wq = 0.0;
        let mut sum_qq = 0.0;
        if is_last {
            final_items = Vec::with_capacity(total_fibers);
            final_escapes = Vec::new();
        }
        for (it, es, cnts, dwq, dqq) in parts {
            for s_i in 0..BW16_NUM_SYMS {
                total_cnts[s_i] += cnts[s_i];
            }
            sum_wq += dwq;
            sum_qq += dqq;
            if is_last {
                final_items.extend_from_slice(&it);
                final_escapes.extend_from_slice(&es);
            }
        }
        g_est = if sum_qq > 1e-12 {
            (sum_wq / sum_qq).clamp(0.55, 1.65)
        } else {
            1.0
        };
        if !is_last {
            let nf = total_fibers.max(1) as f64;
            for m in 0..=BW16_MAX_SHELL {
                let p = ((total_cnts[m] as f64) / nf).max(1e-7);
                shell_entropy[m] = -p.log2() + tbl.log2_total[m];
            }
            let pe = ((total_cnts[BW16_ESCAPE_SYM] as f64) / nf).max(1e-7);
            shell_entropy[BW16_ESCAPE_SYM] = -pe.log2() + 256.0;
        }
    }

    let global_gain_f16 = f32_to_f16(g_est as f32);
    let (rans_freqs, rans_state, rans_words) = encode_bw16_rans(&final_items);

    Ok((
        Atq3Chunk {
            start_row,
            rows: c_rows,
            cols,
            phase_idx: phase_idx as u32,
            flags,
            chunk_rms_f16,
            global_gain_f16,
            cell_delta_f16,
            transport_angles_f16,
            heal_gain_f16,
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

#[derive(Clone, Debug)]
pub struct Atq3Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub chunks: Vec<Atq3Chunk>,
    pub diagnostics: CosmosDiagnostics,
}

impl Atq3Matrix {
    pub fn wire_bytes(&self) -> usize {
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

pub fn encode_matrix_atq3(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    cfg: &Atq3CodecConfig,
    engine: &mut CosmosEngine,
    threads: usize,
) -> Result<Atq3Matrix, String> {
    let mut chunks = Vec::new();
    let mut diag = CosmosDiagnostics::default();
    let mut r = 0usize;
    let mut c_idx = 0usize;
    while r < rows {
        let cr = chunk_rows.min(rows - r);
        let slice = &w[r * cols..(r + cr) * cols];
        let (ch, obs_opt, u_err) =
            encode_chunk_atq3(slice, r, cr, cols, cfg, engine, c_idx * 13 + 5, threads)?;
        if let Some(obs) = obs_opt {
            diag.record(&obs, u_err, ch.escapes.len());
        } else {
            diag.escape_count += ch.escapes.len();
        }
        chunks.push(ch);
        r += cr;
        c_idx += 1;
    }
    Ok(Atq3Matrix {
        name: name.to_string(),
        rows,
        cols,
        chunks,
        diagnostics: diag,
    })
}

// ─────────────────────── Framed CRC-64 ATQ3 Streaming Container & Verifier ───────────────────────

pub struct Atq3StreamWriter {
    tmp_path: std::path::PathBuf,
    dst_path: std::path::PathBuf,
    w: BufWriter<File>,
    records_written: u64,
    bytes_written: u64,
}

impl Atq3StreamWriter {
    pub fn create(dst_path: &Path) -> Result<Self, String> {
        let tmp_path = dst_path.with_extension("atq3.tmp");
        let f = File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(ATQ3_MAGIC);
        hdr[4..8].copy_from_slice(&ATQ3_VERSION.to_le_bytes());
        let crc = oq::checksum(&hdr[..8]);
        hdr[8..16].copy_from_slice(&crc.to_le_bytes());
        w.write_all(&hdr).map_err(|e| e.to_string())?;
        Ok(Self {
            tmp_path,
            dst_path: dst_path.to_path_buf(),
            w,
            records_written: 0,
            bytes_written: 16,
        })
    }

    fn write_framed(&mut self, tag: u8, payload: &[u8]) -> Result<(), String> {
        let total_len = (1 + payload.len()) as u64;
        let len_le = total_len.to_le_bytes();
        let mut crc_buf = Vec::with_capacity(9 + payload.len());
        crc_buf.extend_from_slice(&len_le);
        crc_buf.push(tag);
        crc_buf.extend_from_slice(payload);
        let crc = oq::checksum(&crc_buf);
        self.w.write_all(&crc_buf).map_err(|e| e.to_string())?;
        self.w.write_all(&crc.to_le_bytes()).map_err(|e| e.to_string())?;
        self.records_written += 1;
        self.bytes_written += (crc_buf.len() + 8) as u64;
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

    pub fn write_chunk(&mut self, ch: &Atq3Chunk) -> Result<(), String> {
        let payload = ch.serialize_payload();
        self.write_framed(2, &payload)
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
pub struct Atq3VerifySummary {
    pub tensors_2d: usize,
    pub tensors_raw: usize,
    pub chunks_verified: usize,
    pub total_params: u64,
    pub file_bytes: u64,
    pub peak_rss_mib: f64,
}

pub fn verify_atq3_stream(path: &Path) -> Result<Atq3VerifySummary, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let file_bytes = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(1 << 20, f);

    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ3_MAGIC {
        return Err("bad ATQ3 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ3 header CRC mismatch".into());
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
            return Err("ATQ3 frame CRC mismatch".into());
        }
        let tag = body[0];
        let payload = &body[1..len];
        match tag {
            1 => tensors_2d += 1,
            2 => {
                let ch = Atq3Chunk::deserialize_payload(payload)?;
                let dec = ch.decode_dense()?;
                if dec.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite value in decoded ATQ3 chunk".into());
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
            _ => return Err(format!("unknown ATQ3 tag {tag}")),
        }
    }

    Ok(Atq3VerifySummary {
        tensors_2d,
        tensors_raw,
        chunks_verified,
        total_params,
        file_bytes,
        peak_rss_mib: crate::atq::read_vm_hwm_mib(),
    })
}

fn read_chunk_open(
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
                scale_cache.ok_or_else(|| "missing cached scale_inv".to_string())?;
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

pub fn stream_shard_to_atq3(
    model_dir: &Path,
    shard_name: &str,
    out_path: &Path,
    chunk_rows: usize,
    cfg: &Atq3CodecConfig,
    threads: usize,
) -> Result<crate::cosmos_codec::ShardStreamReport, String> {
    let t0 = std::time::Instant::now();
    let shard_path = model_dir.join(shard_name);
    let source_bytes = fs::metadata(&shard_path).map_err(|e| e.to_string())?.len();
    let header = read_safetensors_header(&shard_path)?;
    let (mats, raws) = classify_shard_tensors(&header);

    let mut shard_file = File::open(&shard_path).map_err(|e| e.to_string())?;
    let mut writer = Atq3StreamWriter::create(out_path)?;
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
            .ok_or_else(|| format!("missing tensor {tname}"))?;
        let rows = meta.shape[0];
        let cols = meta.shape[1];
        if cols % 16 != 0 {
            let (vals, shape) = read_small_tensor_f32(&shard_path, &header, tname)?;
            writer.write_raw_tensor(tname, &shape, &vals)?;
            total_params += vals.len() as u64;
            continue;
        }
        writer.write_tensor_header(tname, rows, cols)?;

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
            let w_chunk = read_chunk_open(
                &mut shard_file,
                &header,
                meta,
                scale_shape.map(|(sr, sc)| (scale_cache.as_slice(), sr, sc)),
                r,
                cr,
                cols,
            )?;
            let (ch, obs_opt, u_err) = encode_chunk_atq3(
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

    Ok(crate::cosmos_codec::ShardStreamReport {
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
    fn bw16_theta_series_and_u128_rank_unrank_bijection_are_exact() {
        let tbl = bw16_tables();
        assert_eq!(tbl.shell_total[0], 1);
        assert_eq!(tbl.shell_total[1], 0);
        assert_eq!(tbl.shell_total[2], 4320);
        assert_eq!(tbl.shell_total[3], 61440);
        assert_eq!(tbl.shell_total[4], 522720);
        assert_eq!(tbl.shell_total[5], 2211840);
        assert_eq!(tbl.shell_total[6], 8960640);

        // Exhaustively verify all 4,320 shell-2 roots of Lambda_16!
        for idx in 0..4320u128 {
            let z = tbl.unrank(2, idx).unwrap();
            let (_, k) = nearest_bw16(z.map(|v| v as f64));
            let (m2, idx2) = tbl.rank(&z, k).unwrap();
            assert_eq!((m2, idx2), (2, idx), "mismatch at m=2 idx={idx}");
        }
        // Verify boundaries & interior samples up to m=48 (u128 > 2^70)!
        for &m in &[3usize, 4, 6, 12, 24, 36, 48] {
            let n = tbl.shell_total[m];
            let probes = [0u128, 1, n / 7, n / 3, n / 2, n - 2, n - 1];
            for &idx in &probes {
                let z = tbl.unrank(m, idx).unwrap();
                let (_, k) = nearest_bw16(z.map(|v| v as f64));
                let (m2, idx2) = tbl.rank(&z, k).unwrap();
                assert_eq!((m2, idx2), (m, idx), "mismatch at m={m} idx={idx}");
            }
        }
    }

    #[test]
    fn bw16_u128_rans_roundtrip_is_bit_exact_up_to_shell_48() {
        let tbl = bw16_tables();
        let mut items = Vec::with_capacity(16384);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for t in 0..16384usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = match t % 23 {
                0..=2 => 0,
                3..=8 => 2,
                9..=13 => 3,
                14..=16 => 5,
                17 => 12,
                18 => 24,
                19 => 36,
                20 => 47,
                21 => 48,
                _ => BW16_ESCAPE_SYM,
            };
            let idx = if m <= BW16_MAX_SHELL {
                let n = tbl.shell_total[m];
                match t % 5 {
                    0 => 0,
                    1 => n - 1,
                    _ => ((rng as u128) | ((rng.rotate_left(17) as u128) << 64)) % n,
                }
            } else {
                0
            };
            items.push((m as u8, idx));
        }
        let (freqs, st, words) = encode_bw16_rans(&items);
        let dec = decode_bw16_rans(&freqs, st, &words, items.len()).unwrap();
        assert_eq!(items, dec);
    }

    #[test]
    fn atq3_chunk_with_bec_and_helmholtz_bw16_roundtrips_high_cosine() {
        let rows = 64usize;
        let cols = 256usize;
        let mut w = vec![0.0f32; rows * cols];
        let mut s = 987654321u64;
        for r in 0..rows {
            for c in 0..cols {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (((s >> 16) & 0xFFFF) as f32 / 65536.0).max(1e-5);
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = ((s >> 16) & 0xFFFF) as f32 / 65536.0;
                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                // Inject a macroscopic rank-2 BEC mode + Gaussian bulk!
                let bec = 1.6 * ((r as f32) * 0.17).sin() * ((c as f32) * 0.09).cos()
                    + 1.2 * ((r as f32) * 0.31).cos() * ((c as f32) * 0.13).sin();
                w[r * cols + c] = 0.02 * (g + bec);
            }
        }
        let cfg = Atq3CodecConfig::principal(CompositionOrder::OrderA, 0.55, 0.125, 42);
        let mut eng = CosmosEngine::new(cfg.engine_cfg);
        let mat = encode_matrix_atq3("bec_test", &w, rows, cols, 64, &cfg, &mut eng, 4).unwrap();
        assert!(mat.chunks[0].bec.num_modes > 0, "expected BEC to extract macroscopic modes");
        let payload = mat.chunks[0].serialize_payload();
        let ch2 = Atq3Chunk::deserialize_payload(&payload).unwrap();
        let dec = ch2.decode_dense().unwrap();
        let cos = crate::atq::cosine_f64(&w, &dec);
        assert!(cos > 0.965, "expected ATQ3 BEC+BW16 cosine > 0.965, got {cos}");
    }
}
