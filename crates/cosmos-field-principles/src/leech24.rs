//! Pure `#![no_std]` `24D` Bosonic String Theory Leech Lattice (`Lambda_24`) exact geometry:
//! - Exact `[6, 3, 4]` Hexacode `H_6` over `GF(4)`
//! - Exact `4 x 6` Miracle Octad Generator (`MOG`) generating all `4,096` codewords of the
//!   `[24, 12, 8]` Extended Binary Golay Code `G_24`
//! - Exact prefix-tree `64`-word Hexacode Maximum-Likelihood nearest-point decoder `nearest_leech24`
//!   (mathematically identical to exhaustive search over all `8,192` cosets of `Lambda_24`)
//! - Exact Thermodynamic Helmholtz Free-Energy `Lambda_24` relaxation `helmholtz_relax_leech24`.

#![allow(clippy::needless_range_loop)]

use crate::math::rint_f64;

/// Exact `GF(4)` multiplication table on `{0, 1, 2=w, 3=w^2}` (addition is XOR).
const GF4_MUL: [[u8; 4]; 4] = [
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
];

/// `MOG_COL_PAT[col_par][gf4_sym][top_bit]` -> exact `4`-bit column pattern `(b0, b1, b2, b3)`
/// where `b0 ^ b1 ^ b2 ^ b3 == col_par`, `(b1*1) ^ (b2*2) ^ (b3*3) == gf4_sym`, and `b0 == top_bit`.
pub const MOG_COL_PAT: [[[[u8; 4]; 2]; 4]; 2] = [
    // col_par == 0 (even column parity)
    [
        [[0, 0, 0, 0], [1, 1, 1, 1]], // sym 0
        [[0, 0, 1, 1], [1, 1, 0, 0]], // sym 1
        [[0, 1, 0, 1], [1, 0, 1, 0]], // sym 2
        [[0, 1, 1, 0], [1, 0, 0, 1]], // sym 3
    ],
    // col_par == 1 (odd column parity)
    [
        [[0, 1, 1, 1], [1, 0, 0, 0]], // sym 0
        [[0, 1, 0, 0], [1, 0, 1, 1]], // sym 1
        [[0, 0, 1, 0], [1, 1, 0, 1]], // sym 2
        [[0, 0, 0, 1], [1, 1, 1, 0]], // sym 3
    ],
];

/// Computes the `3` parity symbols `(h3, h4, h5)` of the `[6, 3, 4]` Hexacode word
/// `(a, b, c, h3, h4, h5)` from information triple `(a, b, c) in 0..4`.
#[inline]
pub const fn hexacode_tail(a: u8, b: u8, c: u8) -> [u8; 3] {
    let h3 = a ^ b ^ c;
    let h4 = GF4_MUL[a as usize][3] ^ GF4_MUL[b as usize][2] ^ c;
    let h5 = GF4_MUL[a as usize][2] ^ GF4_MUL[b as usize][3] ^ c;
    [h3, h4, h5]
}

/// Reconstructs the exact `24`-bit Extended Binary Golay codeword `G_24` from its `12`-bit MOG index:
/// `mog_idx12 = (col_par << 11) | (hex_idx << 5) | top_mask5` (`0..4096`),
/// where `hex_idx = (a << 4) | (b << 2) | c` and `top_mask5` holds top bits for columns `0..5`.
#[inline]
pub fn golay_codeword_from_mog(mog_idx12: u16) -> [u8; 24] {
    let cp = ((mog_idx12 >> 11) & 1) as usize;
    let hex_idx = ((mog_idx12 >> 5) & 63) as u8;
    let a = (hex_idx >> 4) & 3;
    let b = (hex_idx >> 2) & 3;
    let c = hex_idx & 3;
    let tail = hexacode_tail(a, b, c);
    let syms = [a, b, c, tail[0], tail[1], tail[2]];

    let mut tbs = [0usize; 6];
    let mut par = 0usize;
    for j in 0..5 {
        let tb = ((mog_idx12 >> j) & 1) as usize;
        tbs[j] = tb;
        par ^= tb;
    }
    tbs[5] = cp ^ par;

    let mut cw = [0u8; 24];
    for j in 0..6 {
        let pat = MOG_COL_PAT[cp][syms[j] as usize][tbs[j]];
        let off = j * 4;
        cw[off] = pat[0];
        cw[off + 1] = pat[1];
        cw[off + 2] = pat[2];
        cw[off + 3] = pat[3];
    }
    cw
}

/// Exact integer shell index `m = ||z||^2 / 16` for any `z in Lambda_24` (`m = 0, 2, 3, 4, ...`).
#[inline]
pub fn leech24_shell_index(z: &[i32; 24]) -> u32 {
    let mut s = 0u64;
    for &zi in z {
        let v = zi as i64;
        s += (v * v) as u64;
    }
    (s / 16) as u32
}

/// One 4-state Viterbi step across a single `4`-coordinate MOG column:
/// state encoding `st = (top_bit_parity << 1) | a_sum_parity` (`0..4`).
#[inline(always)]
fn viterbi_step4(dp: [f32; 4], cd: &[[f32; 2]; 2]) -> [f32; 4] {
    let c00 = cd[0][0];
    let c01 = cd[0][1];
    let c10 = cd[1][0];
    let c11 = cd[1][1];

    let n0 = (dp[0] + c00)
        .min(dp[1] + c01)
        .min(dp[2] + c10)
        .min(dp[3] + c11);
    let n1 = (dp[0] + c01)
        .min(dp[1] + c00)
        .min(dp[2] + c11)
        .min(dp[3] + c10);
    let n2 = (dp[0] + c10)
        .min(dp[1] + c11)
        .min(dp[2] + c00)
        .min(dp[3] + c01);
    let n3 = (dp[0] + c11)
        .min(dp[1] + c10)
        .min(dp[2] + c01)
        .min(dp[3] + c00);
    [n0, n1, n2, n3]
}

/// Exact prefix-tree `64`-word Hexacode MOG Maximum-Likelihood decoder for the `24D` Bosonic
/// String Theory Leech Lattice `Lambda_24` (`100%` exact over all `8,192` cosets).
///
/// Returns `(z: [i32; 24], half: u8, mog_idx12: u16)` where:
/// - `half = 0` (even half-lattice, `sum(z) == 0 mod 8`) or `1` (odd half-lattice, `sum(z) == 4 mod 8`),
/// - `mog_idx12 in 0..4096` uniquely identifies the Golay codeword `c = ((z - half) / 2) mod 2 in G_24`.
#[inline]
pub fn nearest_leech24(x: [f64; 24]) -> ([i32; 24], u8, u16) {
    const INF: f32 = 1.0e30;

    let mut best_d = INF;
    let mut best_half = 0u8;
    let mut best_cp = 0usize;
    let mut best_abc = (0usize, 0usize, 0usize);

    // Save per-half coordinate tables so we reconstruct ONLY the single winning 24D vector at the end!
    let mut saved_z0 = [[0i32; 24]; 2];
    let mut saved_z0_alt = [[0i32; 24]; 2];
    let mut saved_z1 = [[0i32; 24]; 2];
    let mut saved_z1_alt = [[0i32; 24]; 2];
    let mut saved_col_d = [[[[[[INF; 2]; 2]; 4]; 2]; 6]; 2];
    let mut saved_col_fl = [[[[[[4u8; 2]; 2]; 4]; 2]; 6]; 2];

    for half in 0..2usize {
        let r0 = half as i32;
        let r1 = (half + 2) as i32;
        let mut a0_p = [0usize; 24];
        let mut a1_p = [0usize; 24];
        let mut d0 = [0.0f32; 24];
        let mut df0 = [0.0f32; 24];
        let mut d1 = [0.0f32; 24];
        let mut df1 = [0.0f32; 24];

        for i in 0..24 {
            let xi = x[i];
            let a0 = rint_f64((xi - (r0 as f64)) * 0.25) as i32;
            let z0v = 4 * a0 + r0;
            let z0a = if xi >= (z0v as f64) { z0v + 4 } else { z0v - 4 };
            let e0 = (xi - (z0v as f64)) as f32;
            let e0a = (xi - (z0a as f64)) as f32;
            saved_z0[half][i] = z0v;
            saved_z0_alt[half][i] = z0a;
            a0_p[i] = (a0 & 1) as usize;
            d0[i] = e0 * e0;
            df0[i] = e0a * e0a - d0[i];

            let a1 = rint_f64((xi - (r1 as f64)) * 0.25) as i32;
            let z1v = 4 * a1 + r1;
            let z1a = if xi >= (z1v as f64) { z1v + 4 } else { z1v - 4 };
            let e1 = (xi - (z1v as f64)) as f32;
            let e1a = (xi - (z1a as f64)) as f32;
            saved_z1[half][i] = z1v;
            saved_z1_alt[half][i] = z1a;
            a1_p[i] = (a1 & 1) as usize;
            d1[i] = e1 * e1;
            df1[i] = e1a * e1a - d1[i];
        }

        // Precompute exact 4-coord column costs for both a-parities (0 and 1).
        for j in 0..6 {
            let off = j * 4;
            for cp in 0..2 {
                for sym in 0..4 {
                    for tb in 0..2 {
                        let pat = MOG_COL_PAT[cp][sym][tb];
                        let mut db = 0.0f32;
                        let mut ap = 0usize;
                        let mut min_df = INF;
                        let mut min_i = 0u8;
                        for i in 0..4 {
                            let ci = off + i;
                            if pat[i] == 0 {
                                db += d0[ci];
                                ap ^= a0_p[ci];
                                if df0[ci] < min_df {
                                    min_df = df0[ci];
                                    min_i = i as u8;
                                }
                            } else {
                                db += d1[ci];
                                ap ^= a1_p[ci];
                                if df1[ci] < min_df {
                                    min_df = df1[ci];
                                    min_i = i as u8;
                                }
                            }
                        }
                        saved_col_d[half][j][cp][sym][tb][ap] = db;
                        saved_col_fl[half][j][cp][sym][tb][ap] = 4;
                        saved_col_d[half][j][cp][sym][tb][ap ^ 1] = db + min_df;
                        saved_col_fl[half][j][cp][sym][tb][ap ^ 1] = min_i;
                    }
                }
            }
        }

        // Prefix-tree Viterbi search across all 64 Hexacode words with exact branch-and-bound pruning.
        let cd_h = &saved_col_d[half];
        for cp in 0..2 {
            let final_st = (cp << 1) | half;
            // Exact per-column minimum lower bounds & greedy warm-start for tight `best_d`.
            let mut col_min = [INF; 6];
            let mut best_sym = [0usize; 3];
            for j in 0..6 {
                let mut cm = INF;
                let mut bs = 0usize;
                for sym in 0..4 {
                    let t = &cd_h[j][cp][sym];
                    let m0 = t[0][0].min(t[0][1]);
                    let m1 = t[1][0].min(t[1][1]);
                    let ms = m0.min(m1);
                    if ms < cm {
                        cm = ms;
                        bs = sym;
                    }
                }
                col_min[j] = cm;
                if j < 3 {
                    best_sym[j] = bs;
                }
            }
            let rem4 = col_min[5];
            let rem3 = rem4 + col_min[4];
            let rem2 = rem3 + col_min[3];
            let rem1 = rem2 + col_min[2];
            let rem0 = rem1 + col_min[1];
            let total_lb = rem0 + col_min[0];
            if total_lb >= best_d {
                continue;
            }

            // Greedy warm-start evaluates the most likely Hexacode word first to tighten `best_d`.
            {
                let (ga, gb, gc) = (best_sym[0], best_sym[1], best_sym[2]);
                let gtail = hexacode_tail(ga as u8, gb as u8, gc as u8);
                let g0 = viterbi_step4([0.0, INF, INF, INF], &cd_h[0][cp][ga]);
                let g1 = viterbi_step4(g0, &cd_h[1][cp][gb]);
                let g2 = viterbi_step4(g1, &cd_h[2][cp][gc]);
                let g3 = viterbi_step4(g2, &cd_h[3][cp][gtail[0] as usize]);
                let g4 = viterbi_step4(g3, &cd_h[4][cp][gtail[1] as usize]);
                let g5 = viterbi_step4(g4, &cd_h[5][cp][gtail[2] as usize]);
                let gdist = g5[final_st];
                if gdist < best_d {
                    best_d = gdist;
                    best_half = half as u8;
                    best_cp = cp;
                    best_abc = (ga, gb, gc);
                }
            }

            for a in 0..4usize {
                let dp0 = viterbi_step4([0.0, INF, INF, INF], &cd_h[0][cp][a]);
                let m0 = dp0[0].min(dp0[1]).min(dp0[2].min(dp0[3]));
                if m0 + rem0 >= best_d {
                    continue;
                }
                for b in 0..4usize {
                    let dp1 = viterbi_step4(dp0, &cd_h[1][cp][b]);
                    let m1 = dp1[0].min(dp1[1]).min(dp1[2].min(dp1[3]));
                    if m1 + rem1 >= best_d {
                        continue;
                    }
                    for c in 0..4usize {
                        let dp2 = viterbi_step4(dp1, &cd_h[2][cp][c]);
                        let m2 = dp2[0].min(dp2[1]).min(dp2[2].min(dp2[3]));
                        if m2 + rem2 >= best_d {
                            continue;
                        }
                        let tail = hexacode_tail(a as u8, b as u8, c as u8);
                        let dp3 = viterbi_step4(dp2, &cd_h[3][cp][tail[0] as usize]);
                        let m3 = dp3[0].min(dp3[1]).min(dp3[2].min(dp3[3]));
                        if m3 + rem3 >= best_d {
                            continue;
                        }
                        let dp4 = viterbi_step4(dp3, &cd_h[4][cp][tail[1] as usize]);
                        let m4 = dp4[0].min(dp4[1]).min(dp4[2].min(dp4[3]));
                        if m4 + rem4 >= best_d {
                            continue;
                        }
                        let dp5 = viterbi_step4(dp4, &cd_h[5][cp][tail[2] as usize]);
                        let dist = dp5[final_st];
                        if dist < best_d {
                            best_d = dist;
                            best_half = half as u8;
                            best_cp = cp;
                            best_abc = (a, b, c);
                        }
                    }
                }
            }
        }
    }

    // Reconstruct the single winning exact 24D vector & its 12-bit MOG Golay index!
    let half = best_half as usize;
    let cp = best_cp;
    let (a, b, c) = best_abc;
    let tail = hexacode_tail(a as u8, b as u8, c as u8);
    let syms = [a, b, c, tail[0] as usize, tail[1] as usize, tail[2] as usize];

    let mut dp = [0.0f32, INF, INF, INF];
    let mut back_st = [[0usize; 4]; 6];
    let mut back_tb = [[0usize; 4]; 6];
    let mut back_ap = [[0usize; 4]; 6];

    for j in 0..6 {
        let mut ndp = [INF; 4];
        let cd_j = &saved_col_d[half][j][cp][syms[j]];
        for st in 0..4 {
            let base = dp[st];
            if base >= INF * 0.5 {
                continue;
            }
            let st_t = st >> 1;
            let st_a = st & 1;
            for tb in 0..2 {
                let nt = st_t ^ tb;
                for ap in 0..2 {
                    let na = st_a ^ ap;
                    let nst = (nt << 1) | na;
                    let cand = base + cd_j[tb][ap];
                    if cand < ndp[nst] {
                        ndp[nst] = cand;
                        back_st[j][nst] = st;
                        back_tb[j][nst] = tb;
                        back_ap[j][nst] = ap;
                    }
                }
            }
        }
        dp = ndp;
    }

    let mut z = [0i32; 24];
    let mut top_mask5 = 0u16;
    let mut st = (cp << 1) | half;
    for j in (0..6).rev() {
        let tb = back_tb[j][st];
        let ap = back_ap[j][st];
        if j < 5 && tb == 1 {
            top_mask5 |= 1u16 << j;
        }
        let pat = MOG_COL_PAT[cp][syms[j]][tb];
        let fl = saved_col_fl[half][j][cp][syms[j]][tb][ap] as usize;
        let off = j * 4;
        for i in 0..4 {
            let ci = off + i;
            z[ci] = if i == fl {
                if pat[i] == 0 {
                    saved_z0_alt[half][ci]
                } else {
                    saved_z1_alt[half][ci]
                }
            } else if pat[i] == 0 {
                saved_z0[half][ci]
            } else {
                saved_z1[half][ci]
            };
        }
        st = back_st[j][st];
    }

    let hex_idx = ((a as u16) << 4) | ((b as u16) << 2) | (c as u16);
    let mog_idx12 = ((cp as u16) << 11) | (hex_idx << 5) | top_mask5;
    (z, best_half, mog_idx12)
}

/// Exact Thermodynamic Helmholtz Free-Energy Relaxation over `Lambda_24` radial neighborhoods:
/// minimizes `F(z) = ||x - g * delta * z||^2 + temp_eff * S(m(z))` across the vacuum state `0`
/// and radial contraction lattice points (`alpha in {1.0, 0.88, 0.75, 0.58}`).
#[inline]
pub fn helmholtz_relax_leech24(
    x: [f64; 24],
    delta: f64,
    gain: f64,
    temp_eff: f64,
    shell_entropy: &[f64],
) -> ([i32; 24], u8, u16, u32) {
    let max_m = shell_entropy.len().saturating_sub(2);
    let esc_idx = shell_entropy.len() - 1;
    let inv_d = 1.0 / delta.max(1.0e-12);
    let step = gain * delta;

    // Vacuum state `z = 0` (`m = 0`, even half, Golay zero codeword `mog_idx12 = 0`)
    let mut norm_sq = 0.0;
    for i in 0..24 {
        norm_sq += x[i] * x[i];
    }
    let mut best_z = [0i32; 24];
    let mut best_half = 0u8;
    let mut best_mog = 0u16;
    let mut best_m = 0u32;
    let mut best_f = norm_sq + temp_eff * shell_entropy[0];

    let alphas: [f64; 4] = [1.0, 0.88, 0.75, 0.58];
    let mut xs = [0.0f64; 24];
    for &a in &alphas {
        let sc = a * inv_d;
        for i in 0..24 {
            xs[i] = x[i] * sc;
        }
        let (z, half, mog) = nearest_leech24(xs);
        let m = leech24_shell_index(&z);
        let mut e = 0.0;
        for i in 0..24 {
            let diff = x[i] - step * (z[i] as f64);
            e += diff * diff;
        }
        let s_idx = if (m as usize) <= max_m { m as usize } else { esc_idx };
        let f_val = e + temp_eff * shell_entropy[s_idx];
        if f_val < best_f {
            best_f = f_val;
            best_z = z;
            best_half = half;
            best_mog = mog;
            best_m = m;
        }
    }
    (best_z, best_half, best_mog, best_m)
}
