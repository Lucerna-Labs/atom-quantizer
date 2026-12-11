//! Shared `24D` Bosonic String Theory Leech Lattice (`Lambda_24`) combinatorial ranking tables,
//! `64`-bit `rANS` entropy coder, Marchenko-Pastur `BEC` extractor, and dual-view extractor used
//! by `ATQ-05` (`cosmos_proj_leech24_codec`).
//!
//! NOTE: `ATQ-04` itself is **RETIRED** (superseded by `ATQ-05` Projective Riemannian `Lambda_24`).
//! The legacy `ATQ-04` matrix encoder stays solely as a historical prior-milestone control inside
//! `bench-atq5` and regression unit tests; all `ATQ-04` CLI subcommands are retired.

#![allow(clippy::needless_range_loop)]

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::OnceLock;

use cosmos_field_engine::{
    apply_mera_disentangler, golay_codeword_from_mog, helmholtz_relax_leech24, leech24_shell_index,
    marchenko_pastur_bec_threshold, nearest_leech24, ChaosMode, ChaosPosition, CompositionOrder,
    CosmosEngine, CosmosObservation, DomainMask, EngineConfig, QuantumBaseMode, ThermalRegime,
    SLOTS,
};

use crate::cosmos_codec::CosmosDiagnostics;
use crate::oq;
use crate::safetensors::{
    bf16_to_f32, classify_shard_tensors, dequant_fp8_block128_rows, dtype_bytes, f16_to_f32,
    f32_to_f16, read_safetensors_header, read_small_tensor_f32, SafeTensorsFile, TensorMeta,
};

pub const ATQ4_MAGIC: &[u8; 4] = b"ATQ4";
pub const ATQ4_VERSION: u32 = 4;

/// Maximum `Lambda_24` shell indexed combinatorially for `ATQ4` (`||z||^2 = 16*m`, `m=48` -> `||z|| = 27.71`).
pub const LEECH_MAX_SHELL: usize = 48;
pub const LEECH_ESCAPE_SYM: usize = LEECH_MAX_SHELL + 1; // 49
pub const LEECH_NUM_SYMS: usize = LEECH_MAX_SHELL + 2; // 50

/// Extended `Lambda_24` shell ceiling for `ATQ5` projective / high-rate (`m=128` -> `||z|| = 45.25`, `83.6 < 128` bits).
pub const LEECH_EXT_MAX_SHELL: usize = 128;
pub const LEECH_EXT_ESCAPE_SYM: usize = LEECH_EXT_MAX_SHELL + 1; // 129
pub const LEECH_EXT_NUM_SYMS: usize = LEECH_EXT_MAX_SHELL + 2; // 130

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u64 = 1u64 << RANS_PROB_BITS; // 4096
const RANS_L: u64 = 1u64 << 31;

/// Exact 5 Golay Hamming-support classes `[0, 8, 12, 16, 24]` with multiplicities `[1, 759, 2576, 759, 1]`.
const GOLAY_W_CLASSES: [usize; 5] = [0, 8, 12, 16, 24];
const GOLAY_W_MULT: [u128; 5] = [1, 759, 2576, 759, 1];

/// Precomputed exact `u128` DP tables for bijective `24D` Leech Lattice `Lambda_24` ranking/unranking.
pub(crate) struct Leech24Tables {
    /// `dp[res 0..4]` flattened as `[r 0..=24][p 0..2][s 0..=16*EXT_MAX_M]`.
    dp: [Vec<u128>; 4],
    stride_s: usize,
    /// Per-shell count for ONE Golay codeword of class `wc in 0..5` in half `h in 0..2`.
    count_one: [[[u128; LEECH_EXT_MAX_SHELL + 1]; 5]; 2],
    shell_total: [u128; LEECH_EXT_MAX_SHELL + 1],
    pub(crate) log2_total: [f64; LEECH_EXT_MAX_SHELL + 1],
    /// Exact O(1) bidirectional mapping between `mog_idx12 in 0..4096` and `(w_class 0..5, ord_in_class)`.
    mog_to_class_ord: [(u8, u16); 4096],
    class_ord_to_mog: [Vec<u16>; 5],
}

impl Leech24Tables {
    #[inline]
    fn idx(&self, r: usize, p: usize, s: usize) -> usize {
        (r * 2 + p) * self.stride_s + s
    }

    fn build() -> Self {
        let max_s = 16 * LEECH_EXT_MAX_SHELL; // 2048
        let stride_s = max_s + 1;
        let max_z = (max_s as f64).sqrt() as i32 + 1;

        let mut dp: [Vec<u128>; 4] = [
            vec![0u128; 25 * 2 * stride_s],
            vec![0u128; 25 * 2 * stride_s],
            vec![0u128; 25 * 2 * stride_s],
            vec![0u128; 25 * 2 * stride_s],
        ];
        for res in 0..4usize {
            dp[res][0] = 1;
            let ri = res as i32;
            for r in 1..=24usize {
                for p in 0..2usize {
                    for s in 0..=max_s {
                        let mut acc = 0u128;
                        let mut a = -(max_z / 4) - 2;
                        while 4 * a + ri <= max_z {
                            let z = 4 * a + ri;
                            let z2 = (z * z) as usize;
                            if z2 <= s {
                                let prev_p = p ^ ((a & 1) as usize);
                                acc += dp[res][((r - 1) * 2 + prev_p) * stride_s + (s - z2)];
                            }
                            a += 1;
                        }
                        dp[res][(r * 2 + p) * stride_s + s] = acc;
                    }
                }
            }
        }

        let mut count_one = [[[0u128; LEECH_EXT_MAX_SHELL + 1]; 5]; 2];
        let mut shell_total = [0u128; LEECH_EXT_MAX_SHELL + 1];
        let mut log2_total = [0.0f64; LEECH_EXT_MAX_SHELL + 1];

        for m in 0..=LEECH_EXT_MAX_SHELL {
            let s_tot = 16 * m;
            let mut tot = 0u128;
            for wc in 0..5usize {
                let w = GOLAY_W_CLASSES[wc];
                let n0 = 24 - w;
                // Even half: sum(a)%2 == 0, res0 = 0 (z^2 multiple of 16), res1 = 2
                let mut ce = 0u128;
                let mut s0 = 0usize;
                while s0 <= s_tot {
                    let s2 = s_tot - s0;
                    ce += dp[0][(n0 * 2) * stride_s + s0] * dp[2][(w * 2) * stride_s + s2]
                        + dp[0][(n0 * 2 + 1) * stride_s + s0] * dp[2][(w * 2 + 1) * stride_s + s2];
                    s0 += 16;
                }
                // Odd half: sum(a)%2 == 1, res0 = 1, res1 = 3
                let mut co = 0u128;
                for s1 in 0..=s_tot {
                    let s3 = s_tot - s1;
                    co += dp[1][(n0 * 2) * stride_s + s1] * dp[3][(w * 2 + 1) * stride_s + s3]
                        + dp[1][(n0 * 2 + 1) * stride_s + s1] * dp[3][(w * 2) * stride_s + s3];
                }
                count_one[0][wc][m] = ce;
                count_one[1][wc][m] = co;
                tot += GOLAY_W_MULT[wc] * (ce + co);
            }
            shell_total[m] = tot;
            log2_total[m] = if tot > 1 { (tot as f64).log2() } else { 0.0 };
        }

        let mut mog_to_class_ord = [(0u8, 0u16); 4096];
        let mut class_ord_to_mog: [Vec<u16>; 5] = [
            Vec::with_capacity(1),
            Vec::with_capacity(759),
            Vec::with_capacity(2576),
            Vec::with_capacity(759),
            Vec::with_capacity(1),
        ];
        for mog in 0..4096u16 {
            let cw = golay_codeword_from_mog(mog);
            let w: usize = cw.iter().map(|&b| b as usize).sum();
            let wc = match w {
                0 => 0,
                8 => 1,
                12 => 2,
                16 => 3,
                24 => 4,
                _ => unreachable!("invalid Golay codeword Hamming count"),
            };
            let ord = class_ord_to_mog[wc].len() as u16;
            class_ord_to_mog[wc].push(mog);
            mog_to_class_ord[mog as usize] = (wc as u8, ord);
        }

        Self {
            dp,
            stride_s,
            count_one,
            shell_total,
            log2_total,
            mog_to_class_ord,
            class_ord_to_mog,
        }
    }

    fn rank_res_slice(&self, res: usize, a_vals: &[i32], mut rem_s: usize, mut rem_p: usize) -> u128 {
        let len = a_vals.len();
        let ri = res as i32;
        let dp = &self.dp[res];
        let mut idx = 0u128;
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let target_a = a_vals[pos];
            let lim_z = (rem_s as f64).sqrt() as i32 + 1;
            let mut a = -(lim_z / 4) - 2;
            while a < target_a {
                let z = 4 * a + ri;
                let z2 = (z * z) as usize;
                if z2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    idx += dp[self.idx(rem_r, np, rem_s - z2)];
                }
                a += 1;
            }
            let tz = 4 * target_a + ri;
            rem_s -= (tz * tz) as usize;
            rem_p ^= (target_a & 1) as usize;
        }
        idx
    }

    fn unrank_res_slice(
        &self,
        res: usize,
        len: usize,
        mut rem_s: usize,
        mut rem_p: usize,
        mut idx: u128,
        out_a: &mut [i32],
    ) {
        let ri = res as i32;
        let dp = &self.dp[res];
        for pos in 0..len {
            let rem_r = len - 1 - pos;
            let lim_z = (rem_s as f64).sqrt() as i32 + 1;
            let mut chosen = 0i32;
            let mut a = -(lim_z / 4) - 2;
            while 4 * a + ri <= lim_z {
                let z = 4 * a + ri;
                let z2 = (z * z) as usize;
                if z2 <= rem_s {
                    let np = rem_p ^ ((a & 1) as usize);
                    let cnt = dp[self.idx(rem_r, np, rem_s - z2)];
                    if idx < cnt {
                        chosen = a;
                        rem_s -= z2;
                        rem_p = np;
                        break;
                    }
                    idx -= cnt;
                }
                a += 1;
            }
            out_a[pos] = chosen;
        }
    }

    /// Maps any `(z, half, mog_idx12)` in `Lambda_24` with `m <= LEECH_MAX_SHELL` to its exact
    /// unique index in `0..N_leech(m)`.
    pub(crate) fn rank(&self, z: &[i32; 24], half: u8, mog_idx12: u16) -> Option<(usize, u128)> {
        self.rank_with_limit(z, half, mog_idx12, LEECH_MAX_SHELL)
    }

    pub(crate) fn rank_ext(&self, z: &[i32; 24], half: u8, mog_idx12: u16) -> Option<(usize, u128)> {
        self.rank_with_limit(z, half, mog_idx12, LEECH_EXT_MAX_SHELL)
    }

    fn rank_with_limit(
        &self,
        z: &[i32; 24],
        half: u8,
        mog_idx12: u16,
        max_shell: usize,
    ) -> Option<(usize, u128)> {
        let m = leech24_shell_index(z) as usize;
        if m > max_shell {
            return None;
        }
        let h = half as usize;
        let s_tot = 16 * m;
        let (wc_u8, ord_u16) = self.mog_to_class_ord[mog_idx12 as usize];
        let my_wc = wc_u8 as usize;
        let my_ord = ord_u16 as u128;

        // Lexicographic order: half `0` (classes `0..5`), then half `1` (classes `0..5`)
        let mut idx = 0u128;
        for hh in 0..2usize {
            for wc in 0..5usize {
                if hh == h && wc == my_wc {
                    idx += my_ord * self.count_one[hh][wc][m];
                    break;
                }
                idx += GOLAY_W_MULT[wc] * self.count_one[hh][wc][m];
            }
            if hh == h {
                break;
            }
        }

        let cw = golay_codeword_from_mog(mog_idx12);
        let r0 = h;
        let r1 = h + 2;
        let req_par = h; // 0 for even half, 1 for odd half
        let mut a0_buf = [0i32; 24];
        let mut a1_buf = [0i32; 24];
        let mut n0 = 0usize;
        let mut n1 = 0usize;
        let mut my_s0 = 0usize;
        let mut my_p0 = 0usize;

        for i in 0..24 {
            if cw[i] == 0 {
                let a = (z[i] - (r0 as i32)) >> 2;
                a0_buf[n0] = a;
                n0 += 1;
                my_s0 += (z[i] * z[i]) as usize;
                my_p0 ^= (a & 1) as usize;
            } else {
                let a = (z[i] - (r1 as i32)) >> 2;
                a1_buf[n1] = a;
                n1 += 1;
            }
        }
        let my_s1 = s_tot - my_s0;
        let my_p1 = req_par ^ my_p0;

        let step = if h == 0 { 16usize } else { 1usize };
        let mut s0 = 0usize;
        while s0 < my_s0 {
            let s1 = s_tot - s0;
            for p0 in 0..2usize {
                let p1 = req_par ^ p0;
                idx += self.dp[r0][self.idx(n0, p0, s0)] * self.dp[r1][self.idx(n1, p1, s1)];
            }
            s0 += step;
        }
        if my_p0 == 1 {
            idx += self.dp[r0][self.idx(n0, 0, my_s0)]
                * self.dp[r1][self.idx(n1, req_par, my_s1)];
        }

        let rk0 = self.rank_res_slice(r0, &a0_buf[..n0], my_s0, my_p0);
        let rk1 = self.rank_res_slice(r1, &a1_buf[..n1], my_s1, my_p1);
        let cnt1 = self.dp[r1][self.idx(n1, my_p1, my_s1)];
        idx += rk0 * cnt1 + rk1;
        Some((m, idx))
    }

    /// Exact inverse of `rank`: maps `(m, idx)` back to `z in Lambda_24`.
    pub(crate) fn unrank(&self, m: usize, mut idx: u128) -> Result<[i32; 24], String> {
        if m > LEECH_EXT_MAX_SHELL || idx >= self.shell_total[m] {
            return Err(format!("invalid Leech24 shell {m} idx {idx}"));
        }
        let s_tot = 16 * m;
        let mut chosen_h = 0usize;
        let mut chosen_wc = 0usize;
        'find_hw: for hh in 0..2usize {
            for wc in 0..5usize {
                let block = GOLAY_W_MULT[wc] * self.count_one[hh][wc][m];
                if idx < block {
                    chosen_h = hh;
                    chosen_wc = wc;
                    break 'find_hw;
                }
                idx -= block;
            }
        }
        let c1 = self.count_one[chosen_h][chosen_wc][m];
        let ord = (idx / c1) as usize;
        idx %= c1;
        let mog_idx12 = self.class_ord_to_mog[chosen_wc][ord];
        let cw = golay_codeword_from_mog(mog_idx12);

        let w = GOLAY_W_CLASSES[chosen_wc];
        let n0 = 24 - w;
        let n1 = w;
        let r0 = chosen_h;
        let r1 = chosen_h + 2;
        let req_par = chosen_h;
        let step = if chosen_h == 0 { 16usize } else { 1usize };

        let mut chosen_s0 = 0usize;
        let mut chosen_p0 = 0usize;
        'find_sp: for s0_k in 0..=(s_tot / step) {
            let s0 = s0_k * step;
            let s1 = s_tot - s0;
            for p0 in 0..2usize {
                let p1 = req_par ^ p0;
                let cnt = self.dp[r0][self.idx(n0, p0, s0)] * self.dp[r1][self.idx(n1, p1, s1)];
                if idx < cnt {
                    chosen_s0 = s0;
                    chosen_p0 = p0;
                    break 'find_sp;
                }
                idx -= cnt;
            }
        }
        let chosen_s1 = s_tot - chosen_s0;
        let chosen_p1 = req_par ^ chosen_p0;
        let cnt1 = self.dp[r1][self.idx(n1, chosen_p1, chosen_s1)];
        let rk0 = idx / cnt1;
        let rk1 = idx % cnt1;

        let mut a0_buf = [0i32; 24];
        let mut a1_buf = [0i32; 24];
        self.unrank_res_slice(r0, n0, chosen_s0, chosen_p0, rk0, &mut a0_buf[..n0]);
        self.unrank_res_slice(r1, n1, chosen_s1, chosen_p1, rk1, &mut a1_buf[..n1]);

        let mut z = [0i32; 24];
        let mut i0 = 0usize;
        let mut i1 = 0usize;
        for i in 0..24 {
            if cw[i] == 0 {
                z[i] = 4 * a0_buf[i0] + (r0 as i32);
                i0 += 1;
            } else {
                z[i] = 4 * a1_buf[i1] + (r1 as i32);
                i1 += 1;
            }
        }
        Ok(z)
    }
}

pub(crate) fn leech24_tables() -> &'static Leech24Tables {
    static TBL: OnceLock<Leech24Tables> = OnceLock::new();
    TBL.get_or_init(Leech24Tables::build)
}

// ─────────────────────── Exact 64-bit rANS supporting arbitrary u128 bases ───────────────────────

fn quantize_leech_freqs(
    counts: &[u32; LEECH_NUM_SYMS],
) -> ([u16; LEECH_NUM_SYMS], [u16; LEECH_NUM_SYMS + 1]) {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut freqs = [0u16; LEECH_NUM_SYMS];
    if total == 0 {
        freqs[0] = RANS_PROB_SCALE as u16;
    } else {
        let mut used = 0u64;
        let mut max_i = 0usize;
        let mut max_c = 0u32;
        for i in 0..LEECH_NUM_SYMS {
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
            for i in 0..LEECH_NUM_SYMS {
                if freqs[i] > 1 && freqs[i] > best_f {
                    best_f = freqs[i];
                    best_i = i;
                }
            }
            freqs[best_i] -= 1;
            used -= 1;
        }
    }
    let mut cdf = [0u16; LEECH_NUM_SYMS + 1];
    for i in 0..LEECH_NUM_SYMS {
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
                return Err("Leech24 rANS stream underflow (u128)".into());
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
            return Err("Leech24 rANS split u128 out of range".into());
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
    freqs: &[u16; LEECH_NUM_SYMS],
    cdf: &[u16; LEECH_NUM_SYMS + 1],
) -> Result<usize, String> {
    let slot = (*x & (RANS_PROB_SCALE - 1)) as u16;
    let mut lo = 0usize;
    let mut hi = LEECH_NUM_SYMS;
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
        return Err("Leech24 rANS zero-freq symbol".into());
    }
    *x = f * (*x >> RANS_PROB_BITS) + ((slot as u64) - start);
    if *x < RANS_L {
        if *pos == 0 {
            return Err("Leech24 rANS stream underflow (sym)".into());
        }
        *pos -= 1;
        *x = (*x << 32) | (words[*pos] as u64);
    }
    Ok(sym)
}

pub fn encode_leech24_rans(items: &[(u8, u128)]) -> ([u16; LEECH_NUM_SYMS], u64, Vec<u32>) {
    let tbl = leech24_tables();
    let mut counts = [0u32; LEECH_NUM_SYMS];
    for &(sym, _) in items {
        counts[(sym as usize).min(LEECH_ESCAPE_SYM)] += 1;
    }
    let (freqs, cdf) = quantize_leech_freqs(&counts);
    let mut x = RANS_L;
    let mut words = Vec::with_capacity(items.len() * 2 + 16);
    for &(sym, idx) in items.iter().rev() {
        let s = sym as usize;
        if s <= LEECH_MAX_SHELL {
            let base = tbl.shell_total[s];
            if base > 1 {
                rans_put_u128(&mut x, &mut words, idx, base);
            }
        }
        rans_put_sym(&mut x, &mut words, freqs[s] as u64, cdf[s] as u64);
    }
    (freqs, x, words)
}

pub fn decode_leech24_rans(
    freqs: &[u16; LEECH_NUM_SYMS],
    final_state: u64,
    words: &[u32],
    count: usize,
) -> Result<Vec<(u8, u128)>, String> {
    let tbl = leech24_tables();
    let mut cdf = [0u16; LEECH_NUM_SYMS + 1];
    for i in 0..LEECH_NUM_SYMS {
        cdf[i + 1] = cdf[i].checked_add(freqs[i]).ok_or("Leech24 rANS freq overflow")?;
    }
    if cdf[LEECH_NUM_SYMS] as u64 != RANS_PROB_SCALE {
        return Err("invalid Leech24 rANS freq table sum".into());
    }
    let mut x = final_state;
    let mut pos = words.len();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let s = rans_get_sym(&mut x, words, &mut pos, freqs, &cdf)?;
        let idx = if s <= LEECH_MAX_SHELL {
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
        return Err(format!("Leech24 rANS final state mismatch: pos={pos}, x={x:#x}"));
    }
    Ok(out)
}

pub fn encode_leech24_rans_ext(
    items: &[(u8, u128)],
) -> ([u16; LEECH_EXT_NUM_SYMS], u64, Vec<u32>) {
    let tbl = leech24_tables();
    let mut counts = [0u32; LEECH_EXT_NUM_SYMS];
    for &(sym, _) in items {
        counts[(sym as usize).min(LEECH_EXT_ESCAPE_SYM)] += 1;
    }
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let mut freqs = [0u16; LEECH_EXT_NUM_SYMS];
    if total == 0 {
        freqs[0] = RANS_PROB_SCALE as u16;
    } else {
        let mut used = 0u64;
        let mut max_i = 0usize;
        let mut max_c = 0u32;
        for i in 0..LEECH_EXT_NUM_SYMS {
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
            for i in 0..LEECH_EXT_NUM_SYMS {
                if freqs[i] > 1 && freqs[i] > best_f {
                    best_f = freqs[i];
                    best_i = i;
                }
            }
            freqs[best_i] -= 1;
            used -= 1;
        }
    }
    let mut cdf = [0u16; LEECH_EXT_NUM_SYMS + 1];
    for i in 0..LEECH_EXT_NUM_SYMS {
        cdf[i + 1] = cdf[i] + freqs[i];
    }
    let mut x = RANS_L;
    let mut words = Vec::with_capacity(items.len() * 2 + 16);
    for &(sym, idx) in items.iter().rev() {
        let s = sym as usize;
        if s <= LEECH_EXT_MAX_SHELL {
            let base = tbl.shell_total[s];
            if base > 1 {
                rans_put_u128(&mut x, &mut words, idx, base);
            }
        }
        rans_put_sym(&mut x, &mut words, freqs[s] as u64, cdf[s] as u64);
    }
    (freqs, x, words)
}

pub fn decode_leech24_rans_ext(
    freqs: &[u16; LEECH_EXT_NUM_SYMS],
    final_state: u64,
    words: &[u32],
    count: usize,
) -> Result<Vec<(u8, u128)>, String> {
    let tbl = leech24_tables();
    let mut cdf = [0u16; LEECH_EXT_NUM_SYMS + 1];
    for i in 0..LEECH_EXT_NUM_SYMS {
        cdf[i + 1] = cdf[i]
            .checked_add(freqs[i])
            .ok_or("Leech24 ext rANS freq overflow")?;
    }
    if cdf[LEECH_EXT_NUM_SYMS] as u64 != RANS_PROB_SCALE {
        return Err("invalid Leech24 ext rANS freq table sum".into());
    }
    let mut x = final_state;
    let mut pos = words.len();
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let slot = (x & (RANS_PROB_SCALE - 1)) as u16;
        let mut lo = 0usize;
        let mut hi = LEECH_EXT_NUM_SYMS;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if cdf[mid] <= slot {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s = lo;
        let f = freqs[s] as u64;
        let start = cdf[s] as u64;
        if f == 0 {
            return Err("Leech24 ext rANS zero-freq symbol".into());
        }
        x = f * (x >> RANS_PROB_BITS) + ((slot as u64) - start);
        if x < RANS_L {
            if pos == 0 {
                return Err("Leech24 ext rANS underflow".into());
            }
            pos -= 1;
            x = (x << 32) | (words[pos] as u64);
        }
        let idx = if s <= LEECH_EXT_MAX_SHELL {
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
        return Err(format!(
            "Leech24 ext rANS final state mismatch: pos={pos}, x={x:#x}"
        ));
    }
    Ok(out)
}

// ─────────────────────── Bose-Einstein Condensate (BEC) Encoded in Lambda_24 ───────────────────────

const BEC24_V_DELTA: f64 = 0.29;

#[derive(Clone, Debug)]
pub struct BecCondensate24 {
    pub num_modes: usize,
    pub u_f16: Vec<u16>,
    pub v_scales_f16: Vec<u16>,
    pub rans_freqs: [u16; LEECH_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 24]>,
}

impl Default for BecCondensate24 {
    fn default() -> Self {
        Self {
            num_modes: 0,
            u_f16: Vec::new(),
            v_scales_f16: Vec::new(),
            rans_freqs: [0u16; LEECH_NUM_SYMS],
            rans_state: 0,
            rans_words: Vec::new(),
            escapes: Vec::new(),
        }
    }
}

impl BecCondensate24 {
    pub fn wire_bytes(&self) -> usize {
        if self.num_modes == 0 {
            return 0;
        }
        self.u_f16.len() * 2
            + self.v_scales_f16.len() * 2
            + LEECH_NUM_SYMS * 2
            + 8
            + 4
            + self.rans_words.len() * 4
            + 4
            + self.escapes.len() * 48
    }

    pub fn add_decoded_into(&self, work: &mut [f32], rows: usize, cols: usize) -> Result<(), String> {
        if self.num_modes == 0 {
            return Ok(());
        }
        let tbl = leech24_tables();
        let fibers_per_mode = cols.div_ceil(24);
        let total_items = self.num_modes * fibers_per_mode;
        let items =
            decode_leech24_rans(&self.rans_freqs, self.rans_state, &self.rans_words, total_items)?;
        let mut esc_c = 0usize;
        let mut v_buf = vec![0.0f32; cols];
        for m in 0..self.num_modes {
            let scale = f16_to_f32(self.v_scales_f16[m]);
            for f in 0..fibers_per_mode {
                let (sym, idx) = items[m * fibers_per_mode + f];
                let z = if (sym as usize) <= LEECH_MAX_SHELL {
                    tbl.unrank(sym as usize, idx)?
                } else {
                    if esc_c >= self.escapes.len() {
                        return Err("BEC24 escape underflow".into());
                    }
                    let e = self.escapes[esc_c];
                    esc_c += 1;
                    let mut zi = [0i32; 24];
                    for j in 0..24 {
                        zi[j] = e[j] as i32;
                    }
                    zi
                };
                let base = f * 24;
                let lim = (cols - base).min(24);
                for j in 0..lim {
                    v_buf[base + j] = (z[j] as f32) * scale;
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

pub(crate) fn extract_bec_modes_24(
    residual: &mut [f32],
    rows: usize,
    cols: usize,
    max_modes: usize,
    threads: usize,
) -> BecCondensate24 {
    if rows < 32 || cols < 128 || max_modes == 0 {
        return BecCondensate24::default();
    }
    let cap_k = max_modes.min(rows / 6).min(10);
    if cap_k == 0 {
        return BecCondensate24::default();
    }
    let total_sq: f64 = residual.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let mean_ev = total_sq / ((rows * cols) as f64);
    if mean_ev <= 1e-18 {
        return BecCondensate24::default();
    }
    let crit_ev = marchenko_pastur_bec_threshold(rows, cols, mean_ev);

    let mut chosen_us: Vec<Vec<f64>> = Vec::new();
    if rows <= 128 {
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
            let use_par = nw > 1 && rows * cols >= 65_536;
            let mut u_new = vec![0.0f64; rows];
            let inv_c = 1.0 / (cols as f64);
            for _ in 0..iters {
                v.fill(0.0);
                if use_par {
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
                } else {
                    for r in 0..rows {
                        let ur = u[r];
                        let row = &residual[r * cols..(r + 1) * cols];
                        for c in 0..cols {
                            v[c] += ur * (row[c] as f64);
                        }
                    }
                    for r in 0..rows {
                        let row = &residual[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f64;
                        for c in 0..cols {
                            acc += (row[c] as f64) * v[c];
                        }
                        u_new[r] = acc * inv_c;
                    }
                }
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
        return BecCondensate24::default();
    }

    let tbl = leech24_tables();
    let fibers_per_mode = cols.div_ceil(24);
    let num_modes = chosen_us.len();
    let mut u_f16_all = Vec::with_capacity(num_modes * rows);
    let mut v_scales_f16 = Vec::with_capacity(num_modes);
    let mut all_v_items = Vec::with_capacity(num_modes * fibers_per_mode);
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
        let d_raw = (v_rms * BEC24_V_DELTA).max(1e-12);
        let inv_d = 1.0 / d_raw;
        let mut zs_all = Vec::with_capacity(fibers_per_mode);
        let mut dot_vq = 0.0f64;
        let mut dot_qq = 0.0f64;
        for f in 0..fibers_per_mode {
            let base = f * 24;
            let lim = (cols - base).min(24);
            let mut xs = [0.0f64; 24];
            for j in 0..lim {
                xs[j] = v_exact[base + j] * inv_d;
            }
            let (z, half, mog) = nearest_leech24(xs);
            for j in 0..lim {
                let qv = z[j] as f64;
                dot_vq += v_exact[base + j] * qv;
                dot_qq += qv * qv;
            }
            if let Some((m_u, idx)) = tbl.rank(&z, half, mog) {
                all_v_items.push((m_u as u8, idx));
            } else {
                all_v_items.push((LEECH_ESCAPE_SYM as u8, 0));
                let mut e24 = [0i16; 24];
                for j in 0..24 {
                    e24[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                }
                all_v_escapes.push(e24);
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
        for f in 0..fibers_per_mode {
            let base = f * 24;
            let lim = (cols - base).min(24);
            let z = zs_all[f];
            for j in 0..lim {
                v_dec[base + j] = (z[j] as f32) * s_dec;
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

    let (rans_freqs, rans_state, rans_words) = encode_leech24_rans(&all_v_items);
    BecCondensate24 {
        num_modes,
        u_f16: u_f16_all,
        v_scales_f16,
        rans_freqs,
        rans_state,
        rans_words,
        escapes: all_v_escapes,
    }
}

// ─────────────────────── ATQ-04 Configuration & Chunk Representation ───────────────────────

#[derive(Clone, Copy, Debug)]
pub struct Atq4CodecConfig {
    /// Base `Lambda_24` spacing (`~0.375` targets `~2.03 bpw` with Helmholtz relaxation).
    pub base_delta: f32,
    /// Base Helmholtz Free-Energy temperature multiplier (`~0.11` for `Lambda_24` at `2.03 bpw`).
    pub helmholtz_lambda: f64,
    pub conformal_beta: f32,
    pub enable_bec: bool,
    pub use_2d_mera: bool,
    pub use_cosmos_engine: bool,
    pub engine_cfg: EngineConfig,
}

impl Atq4CodecConfig {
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

#[derive(Clone, Debug)]
pub struct Atq4Chunk {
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
    pub bec: BecCondensate24,
    pub rans_freqs: [u16; LEECH_NUM_SYMS],
    pub rans_state: u64,
    pub rans_words: Vec<u32>,
    pub escapes: Vec<[i16; 24]>,
}

impl Atq4Chunk {
    pub fn serialize_payload(&self) -> Vec<u8> {
        let bec_bytes = self.bec.wire_bytes();
        let cap = 64
            + SLOTS * 6
            + 4
            + bec_bytes
            + LEECH_NUM_SYMS * 2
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
        17 + 24
            + SLOTS * 6
            + 2
            + bec_bytes
            + LEECH_NUM_SYMS * 2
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
        let tbl = leech24_tables();
        let n_elems = self.rows * self.cols;
        let n_fibers = n_elems.div_ceil(24);
        let decoded_items =
            decode_leech24_rans(&self.rans_freqs, self.rans_state, &self.rans_words, n_fibers)?;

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
        let g_gain = f16_to_f32(self.global_gain_f16);

        for f in 0..n_fibers {
            let base = f * 24;
            let col_mid = (base + 12) % self.cols;
            let cell = ((col_mid * SLOTS) / self.cols.max(1)).min(SLOTS - 1);
            let delta = cell_delta[cell];
            let hg = if do_heal { heal[cell] } else { 1.0 };
            let (sym, idx) = decoded_items[f];
            let z = if (sym as usize) <= LEECH_MAX_SHELL {
                tbl.unrank(sym as usize, idx)?
            } else {
                if esc_cursor >= self.escapes.len() {
                    return Err("Leech24 escape buffer underflow".into());
                }
                let e = self.escapes[esc_cursor];
                esc_cursor += 1;
                let mut zi = [0i32; 24];
                for j in 0..24 {
                    zi[j] = e[j] as i32;
                }
                zi
            };
            let scale = delta * g_gain * hg;
            let lim = (n_elems - base).min(24);
            for j in 0..lim {
                work[base + j] = (z[j] as f32) * scale;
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

        self.bec.add_decoded_into(&mut work, self.rows, self.cols)?;
        Ok(work)
    }
}

pub(crate) fn apply_2d_col_mera_par(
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

pub(crate) fn extract_dual_views(work: &[f32], rows: usize, cols: usize) -> ([f64; SLOTS], [f64; SLOTS]) {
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
/// 1. Marchenko-Pastur Bose-Einstein Condensate (`BEC`) encoded inside `Lambda_24`,
/// 2. Unified chunk water-filling RMS scaling,
/// 3. Persistent living multi-domain `CosmosEngine` step,
/// 4. Exact unitary 2D/1D Space Folding + RF Airy-Fresnel Dispersion,
/// 5. 2-pass Thermodynamic Helmholtz Free-Energy `24D` Bosonic String Leech `Lambda_24` relaxation,
/// 6. Exact `u128` combinatorial ranking + `64`-bit `rANS` entropy coding (`0` GPU, 24 threads).
pub fn encode_chunk_atq4(
    w_chunk: &[f32],
    start_row: usize,
    c_rows: usize,
    cols: usize,
    cfg: &Atq4CodecConfig,
    engine: &mut CosmosEngine,
    phase_idx: usize,
    threads: usize,
) -> Result<(Atq4Chunk, Option<CosmosObservation>, f64), String> {
    if cols % 16 != 0 {
        return Err(format!("cols {cols} must be a multiple of 16"));
    }
    let tbl = leech24_tables();

    let mut work = w_chunk.to_vec();
    let bec = if cfg.enable_bec && cfg.use_cosmos_engine {
        extract_bec_modes_24(&mut work, c_rows, cols, 10, threads)
    } else {
        BecCondensate24::default()
    };
    let bec_bits = (bec.wire_bytes() as f64) * 8.0;
    let bec_bpw = bec_bits / ((c_rows * cols).max(1) as f64);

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

    let rate_scale = 2.0f32.powf(0.58 * (bec_bpw as f32));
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
        let d16 = f32_to_f16(d_i.clamp(0.12, 2.5));
        cell_delta_f16[i] = d16;
        cell_delta[i] = f16_to_f32(d16).max(1e-5);
        transport_angles_f16[i] = f32_to_f16(angles[i] as f32);
        let h_val = if do_heal { heal[i] as f32 } else { 1.0 };
        heal_gain_f16[i] = f32_to_f16(h_val);
        let t_scale = (rate_scale as f64) * (rate_scale as f64);
        cell_temp[i] = cfg.helmholtz_lambda * t_scale * fe_temp[i];
    }

    let n_elems = c_rows * cols;
    let total_fibers = n_elems.div_ceil(24);
    let nw = threads.clamp(1, 24).min(total_fibers.max(1));
    let fpw = total_fibers.div_ceil(nw);

    let mut shell_entropy = [0.0f64; LEECH_NUM_SYMS];
    shell_entropy[0] = 2.5;
    for m in 1..=LEECH_MAX_SHELL {
        shell_entropy[m] = 3.0 + tbl.log2_total[m];
    }
    shell_entropy[LEECH_ESCAPE_SYM] = 384.0;

    let use_helmholtz = cfg.helmholtz_lambda > 0.0;
    let n_iters = if use_helmholtz { 2 } else { 1 };
    let mut g_est = 1.0f64;
    let mut final_items: Vec<(u8, u128)> = Vec::new();
    let mut final_escapes: Vec<[i16; 24]> = Vec::new();

    for iter in 0..n_iters {
        let is_last = iter + 1 == n_iters;
        let se_ref = &shell_entropy;
        let work_ref = &work;

        #[allow(clippy::type_complexity)]
        let mut parts: Vec<(Vec<(u8, u128)>, Vec<[i16; 24]>, [u32; LEECH_NUM_SYMS], f64, f64)> =
            Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let fs = tid * fpw;
                if fs >= total_fibers {
                    continue;
                }
                let fe = (fs + fpw).min(total_fibers);
                hs.push(s.spawn(move || {
                    let mut items = if is_last {
                        Vec::with_capacity(fe - fs)
                    } else {
                        Vec::new()
                    };
                    let mut escs = Vec::new();
                    let mut cnts = [0u32; LEECH_NUM_SYMS];
                    let mut dwq = 0.0f64;
                    let mut dqq = 0.0f64;

                    let step_f = if is_last { 1 } else { 4 };
                    for f in (fs..fe).step_by(step_f) {
                        let base = f * 24;
                        let col_mid = (base + 12) % cols;
                        let cell = ((col_mid * SLOTS) / cols.max(1)).min(SLOTS - 1);
                        let delta = cell_delta[cell] as f64;
                        let hg = if do_heal {
                            f16_to_f32(heal_gain_f16[cell]) as f64
                        } else {
                            1.0
                        };
                        let lim = (n_elems - base).min(24);
                        let mut x24 = [0.0f64; 24];
                        for j in 0..lim {
                            x24[j] = work_ref[base + j] as f64;
                        }
                        let (z, half, mog, m_sh) = if use_helmholtz && is_last {
                            helmholtz_relax_leech24(x24, delta, g_est * hg, cell_temp[cell], se_ref)
                        } else {
                            let inv_d = 1.0 / delta.max(1e-12);
                            let mut xs = [0.0f64; 24];
                            for j in 0..24 {
                                xs[j] = x24[j] * inv_d;
                            }
                            let (z0, h0, m0_idx) = nearest_leech24(xs);
                            let sh0 = leech24_shell_index(&z0);
                            (z0, h0, m0_idx, sh0)
                        };
                        let sc = delta * hg;
                        for j in 0..lim {
                            let qv = (z[j] as f64) * sc;
                            dwq += x24[j] * qv;
                            dqq += qv * qv;
                        }
                        let sym = if (m_sh as usize) <= LEECH_MAX_SHELL {
                            m_sh as usize
                        } else {
                            LEECH_ESCAPE_SYM
                        };
                        cnts[sym] += 1;
                        if is_last {
                            if let Some((m_u, idx)) = tbl.rank(&z, half, mog) {
                                items.push((m_u as u8, idx));
                            } else {
                                items.push((LEECH_ESCAPE_SYM as u8, 0));
                                let mut e24 = [0i16; 24];
                                for j in 0..24 {
                                    e24[j] = z[j].clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                                }
                                escs.push(e24);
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

        let mut total_cnts = [0u32; LEECH_NUM_SYMS];
        let mut sum_wq = 0.0;
        let mut sum_qq = 0.0;
        if is_last {
            final_items = Vec::with_capacity(total_fibers);
            final_escapes = Vec::new();
        }
        for (it, es, cnts, dwq, dqq) in parts {
            for s_i in 0..LEECH_NUM_SYMS {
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
            let nf = total_cnts.iter().map(|&c| c as u64).sum::<u64>().max(1) as f64;
            for m in 0..=LEECH_MAX_SHELL {
                let p = ((total_cnts[m] as f64) / nf).max(1e-7);
                shell_entropy[m] = -p.log2() + tbl.log2_total[m];
            }
            let pe = ((total_cnts[LEECH_ESCAPE_SYM] as f64) / nf).max(1e-7);
            shell_entropy[LEECH_ESCAPE_SYM] = -pe.log2() + 384.0;
        }
    }

    let global_gain_f16 = f32_to_f16(g_est as f32);
    let (rans_freqs, rans_state, rans_words) = encode_leech24_rans(&final_items);

    Ok((
        Atq4Chunk {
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
pub struct Atq4Matrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub chunks: Vec<Atq4Chunk>,
    pub diagnostics: CosmosDiagnostics,
}

impl Atq4Matrix {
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

pub fn encode_matrix_atq4(
    name: &str,
    w: &[f32],
    rows: usize,
    cols: usize,
    chunk_rows: usize,
    cfg: &Atq4CodecConfig,
    engine: &mut CosmosEngine,
    threads: usize,
) -> Result<Atq4Matrix, String> {
    let mut chunks = Vec::new();
    let mut diag = CosmosDiagnostics::default();
    let mut r = 0usize;
    let mut c_idx = 0usize;
    while r < rows {
        let cr = chunk_rows.min(rows - r);
        let slice = &w[r * cols..(r + cr) * cols];
        let (ch, obs_opt, u_err) =
            encode_chunk_atq4(slice, r, cr, cols, cfg, engine, c_idx * 13 + 5, threads)?;
        if let Some(obs) = obs_opt {
            diag.record(&obs, u_err, ch.escapes.len());
        } else {
            diag.escape_count += ch.escapes.len();
        }
        chunks.push(ch);
        r += cr;
        c_idx += 1;
    }
    Ok(Atq4Matrix {
        name: name.to_string(),
        rows,
        cols,
        chunks,
        diagnostics: diag,
    })
}

// ─────────────────────── Framed CRC-64 ATQ4 Streaming Container, Verifier & Direct GEMV ───────────────────────

pub struct Atq4StreamWriter {
    tmp_path: std::path::PathBuf,
    dst_path: std::path::PathBuf,
    w: BufWriter<File>,
    records_written: u64,
    bytes_written: u64,
}

impl Atq4StreamWriter {
    pub fn create(dst_path: &Path) -> Result<Self, String> {
        let tmp_path = dst_path.with_extension("atq4.tmp");
        let f = File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut hdr = [0u8; 16];
        hdr[..4].copy_from_slice(ATQ4_MAGIC);
        hdr[4..8].copy_from_slice(&ATQ4_VERSION.to_le_bytes());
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

    pub fn write_chunk(&mut self, ch: &Atq4Chunk) -> Result<(), String> {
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
pub struct Atq4VerifySummary {
    pub tensors_2d: usize,
    pub tensors_raw: usize,
    pub chunks_verified: usize,
    pub total_params: u64,
    pub file_bytes: u64,
    pub peak_rss_mib: f64,
}

pub fn verify_atq4_stream(path: &Path) -> Result<Atq4VerifySummary, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let file_bytes = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(1 << 20, f);

    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ4_MAGIC {
        return Err("bad ATQ4 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ4 header CRC mismatch".into());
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
            return Err("ATQ4 frame CRC mismatch".into());
        }
        let tag = body[0];
        let payload = &body[1..len];
        match tag {
            1 => tensors_2d += 1,
            2 => {
                let ch = Atq4Chunk::deserialize_payload(payload)?;
                let dec = ch.decode_dense()?;
                if dec.iter().any(|x| !x.is_finite()) {
                    return Err("nonfinite value in decoded ATQ4 chunk".into());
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
            _ => return Err(format!("unknown ATQ4 tag {tag}")),
        }
    }

    Ok(Atq4VerifySummary {
        tensors_2d,
        tensors_raw,
        chunks_verified,
        total_params,
        file_bytes,
        peak_rss_mib: crate::atq::read_vm_hwm_mib(),
    })
}

/// Direct Out-of-Core Streaming `.atq4` CPU GEMV:
/// Streams a target 2D matrix `tensor_name` chunk-by-chunk straight off disk without ever
/// materializing the full weight matrix in RAM (`<= 32 MiB` peak OS RSS, `0` GPU), verifying
/// every frame CRC-64 and computing `Y[b] = W * X[b]` across an entire batch of input vectors `xs`.
pub fn stream_atq4_gemv_batch(
    path: &Path,
    target_tensor: &str,
    xs: &[Vec<f32>],
    threads: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, f);

    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[..4] != ATQ4_MAGIC {
        return Err("bad ATQ4 magic".into());
    }
    let crc = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    if oq::checksum(&hdr[..8]) != crc {
        return Err("ATQ4 header CRC mismatch".into());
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
                        return Err("ATQ4 header frame CRC mismatch".into());
                    }
                    let rows = u64::from_le_bytes(payload[4 + nlen..12 + nlen].try_into().unwrap())
                        as usize;
                    cols = u64::from_le_bytes(payload[12 + nlen..20 + nlen].try_into().unwrap())
                        as usize;
                    for x in xs {
                        if x.len() != cols {
                            return Err(format!("GEMV input len {} != cols {}", x.len(), cols));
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
                    return Err("ATQ4 chunk CRC mismatch during streaming GEMV".into());
                }
                let ch = Atq4Chunk::deserialize_payload(payload)?;
                let w_sub = ch.decode_dense()?;
                let cr = ch.rows;
                let sr = ch.start_row;
                let rpw = cr.div_ceil(nw.min(cr.max(1)));
                let nb = xs.len();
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
                            let len_l = local[bi].len();
                            batch_chunk[bi][r0..r0 + len_l].copy_from_slice(&local[bi]);
                        }
                    }
                });
                for bi in 0..nb {
                    ys[bi][sr..sr + cr].copy_from_slice(&batch_chunk[bi]);
                }
            }
            0xFF => break,
            _ => {}
        }
    }

    if !found {
        return Err(format!("tensor {target_tensor} not present in ATQ4 file"));
    }
    Ok(ys)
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

pub fn stream_shard_to_atq4(
    model_dir: &Path,
    shard_name: &str,
    out_path: &Path,
    chunk_rows: usize,
    cfg: &Atq4CodecConfig,
    threads: usize,
) -> Result<crate::cosmos_codec::ShardStreamReport, String> {
    let t0 = std::time::Instant::now();
    let shard_path = model_dir.join(shard_name);
    let source_bytes = fs::metadata(&shard_path).map_err(|e| e.to_string())?.len();
    let header = read_safetensors_header(&shard_path)?;
    let (mats, raws) = classify_shard_tensors(&header);

    let mut shard_file = File::open(&shard_path).map_err(|e| e.to_string())?;
    let mut writer = Atq4StreamWriter::create(out_path)?;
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
            let (ch, obs_opt, u_err) = encode_chunk_atq4(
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
    fn leech24_conway_sloane_theta_series_and_u128_bijection_are_exact() {
        let tbl = leech24_tables();
        assert_eq!(tbl.shell_total[0], 1);
        assert_eq!(tbl.shell_total[1], 0);
        assert_eq!(tbl.shell_total[2], 196_560);
        assert_eq!(tbl.shell_total[3], 16_773_120);
        assert_eq!(tbl.shell_total[4], 398_034_000);
        assert_eq!(tbl.shell_total[5], 4_629_381_120);
        assert_eq!(tbl.shell_total[6], 34_417_656_000);

        // Verify bijection across boundaries and interior samples from m=2 up to m=48 (> 2^68)!
        for &m in &[2usize, 3, 4, 5, 8, 16, 32, 48] {
            let n = tbl.shell_total[m];
            let probes = [
                0u128,
                1,
                1103,
                1104,
                98_255,
                98_256,
                n / 7,
                n / 3,
                n / 2,
                (n * 3) / 4,
                n - 2,
                n - 1,
            ];
            for &idx in &probes {
                if idx >= n {
                    continue;
                }
                let z = tbl.unrank(m, idx).unwrap();
                let (_, half, mog) = nearest_leech24(z.map(|v| v as f64));
                let (m2, idx2) = tbl.rank(&z, half, mog).unwrap();
                assert_eq!((m2, idx2), (m, idx), "mismatch at m={m} idx={idx}");
            }
        }
    }

    #[test]
    fn leech24_u128_rans_and_streaming_disk_gemv_match_dense_exact() {
        let tbl = leech24_tables();
        let mut items = Vec::with_capacity(8192);
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for t in 0..8192usize {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let m = match t % 19 {
                0..=1 => 0,
                2..=5 => 2,
                6..=9 => 3,
                10..=12 => 5,
                13 => 10,
                14 => 20,
                15 => 35,
                16 => 47,
                17 => 48,
                _ => LEECH_ESCAPE_SYM,
            };
            let idx = if m <= LEECH_MAX_SHELL {
                let n = tbl.shell_total[m];
                match t % 5 {
                    0 => 0,
                    1 => n - 1,
                    _ => ((rng as u128) | ((rng.rotate_left(19) as u128) << 64)) % n,
                }
            } else {
                0
            };
            items.push((m as u8, idx));
        }
        let (freqs, st, words) = encode_leech24_rans(&items);
        let dec = decode_leech24_rans(&freqs, st, &words, items.len()).unwrap();
        assert_eq!(items, dec);

        // End-to-end streaming disk write -> blind verify -> direct out-of-core GEMV vs dense!
        let rows = 64usize;
        let cols = 256usize;
        let mut w = vec![0.0f32; rows * cols];
        let mut s = 42424242u64;
        for r in 0..rows {
            for c in 0..cols {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (((s >> 16) & 0xFFFF) as f32 / 65536.0).max(1e-5);
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = ((s >> 16) & 0xFFFF) as f32 / 65536.0;
                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                let bec = 1.8 * ((r as f32) * 0.19).sin() * ((c as f32) * 0.11).cos();
                w[r * cols + c] = 0.02 * (g + bec);
            }
        }
        let cfg = Atq4CodecConfig::principal(CompositionOrder::OrderA, 0.36, 0.105, 42);
        let mut eng = CosmosEngine::new(cfg.engine_cfg);
        let mat = encode_matrix_atq4("test_proj", &w, rows, cols, 32, &cfg, &mut eng, 4).unwrap();
        let dec_dense = mat.decode_dense().unwrap();
        let cos = crate::atq::cosine_f64(&w, &dec_dense);
        assert!(cos > 0.965, "expected Leech24 cosine > 0.965, got {cos}");

        let tmp_file = std::env::temp_dir().join("atom_atq4_gemv_test.atq4");
        let mut wr = Atq4StreamWriter::create(&tmp_file).unwrap();
        wr.write_tensor_header("test_proj", rows, cols).unwrap();
        for ch in &mat.chunks {
            wr.write_chunk(ch).unwrap();
        }
        wr.finish().unwrap();

        let ver = verify_atq4_stream(&tmp_file).unwrap();
        assert_eq!(ver.tensors_2d, 1);
        assert_eq!(ver.chunks_verified, 2);

        let x0: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.13).sin()).collect();
        let y_stream = stream_atq4_gemv_batch(&tmp_file, "test_proj", &[x0.clone()], 4).unwrap();
        let y_dense = crate::atq::dense_matvec(&dec_dense, rows, cols, &x0);
        let max_err = y_stream[0]
            .iter()
            .zip(&y_dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let _ = fs::remove_file(&tmp_file);
        assert!(max_err < 1e-5, "streaming GEMV diverged from dense: max_err={max_err}");
    }
}
