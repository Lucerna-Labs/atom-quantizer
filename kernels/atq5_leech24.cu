// Exact GPU Conway-Sloane 24D Bosonic String Leech Lattice (Lambda_24) +
// Helmholtz Free-Energy Relaxation + On-Chip Shared-Memory Oblique Nullspace Projection.
// Compiled to PTX (`compute_89`, JIT-compatible with both Ada RTX 4060 & Blackwell RTX 5070 Ti)
// and loaded dynamically via `dlopen("libcuda.so.1")` so `atom-quantizer` keeps `ZERO_CUDA_LDD=0`.

#include <stdint.h>

__device__ __constant__ uint8_t d_MOG_COL_PAT[2][4][2][4] = {
    {
        {{0, 0, 0, 0}, {1, 1, 1, 1}},
        {{0, 0, 1, 1}, {1, 1, 0, 0}},
        {{0, 1, 0, 1}, {1, 0, 1, 0}},
        {{0, 1, 1, 0}, {1, 0, 0, 1}},
    },
    {
        {{0, 1, 1, 1}, {1, 0, 0, 0}},
        {{0, 1, 0, 0}, {1, 0, 1, 1}},
        {{0, 0, 1, 0}, {1, 1, 0, 1}},
        {{0, 0, 0, 1}, {1, 1, 1, 0}},
    }
};

__device__ __constant__ uint8_t d_GF4_MUL[4][4] = {
    {0, 0, 0, 0},
    {0, 1, 2, 3},
    {0, 2, 3, 1},
    {0, 3, 1, 2}
};

__device__ __forceinline__ void hex_tail(uint8_t a, uint8_t b, uint8_t c, uint8_t &h3, uint8_t &h4, uint8_t &h5) {
    h3 = a ^ b ^ c;
    h4 = d_GF4_MUL[a][3] ^ d_GF4_MUL[b][2] ^ c;
    h5 = d_GF4_MUL[a][2] ^ d_GF4_MUL[b][3] ^ c;
}

__device__ __forceinline__ void viterbi_step4(
    float dp0, float dp1, float dp2, float dp3,
    float c00, float c01, float c10, float c11,
    float &n0, float &n1, float &n2, float &n3
) {
    n0 = fminf(fminf(dp0 + c00, dp1 + c01), fminf(dp2 + c10, dp3 + c11));
    n1 = fminf(fminf(dp0 + c01, dp1 + c00), fminf(dp2 + c11, dp3 + c10));
    n2 = fminf(fminf(dp0 + c10, dp1 + c11), fminf(dp2 + c00, dp3 + c01));
    n3 = fminf(fminf(dp0 + c11, dp1 + c10), fminf(dp2 + c01, dp3 + c00));
}

// Single-thread exact Conway-Sloane MOG nearest_leech24 (used by flat/non-oblique kernel)
__device__ void nearest_leech24_dev(const float x[24], int32_t z_out[24], uint8_t &half_out, uint16_t &mog_out) {
    const float INF = 1.0e30f;
    float best_d = INF;
    int best_half = 0;
    int best_cp = 0;
    int best_a = 0, best_b = 0, best_c = 0;

    int32_t saved_z0[2][24], saved_z0a[2][24], saved_z1[2][24], saved_z1a[2][24];
    float saved_cd[2][6][2][4][2][2];
    uint8_t saved_fl[2][6][2][4][2][2];

    for (int half = 0; half < 2; ++half) {
        int r0 = half;
        int r1 = half + 2;
        uint8_t a0_p[24], a1_p[24];
        float d0[24], df0[24], d1[24], df1[24];
        for (int i = 0; i < 24; ++i) {
            float xi = x[i];
            int a0 = (int)nearbyintf((xi - (float)r0) * 0.25f);
            int z0v = 4 * a0 + r0;
            int z0a = (xi >= (float)z0v) ? (z0v + 4) : (z0v - 4);
            float e0 = xi - (float)z0v;
            float e0a = xi - (float)z0a;
            saved_z0[half][i] = z0v;
            saved_z0a[half][i] = z0a;
            a0_p[i] = (uint8_t)(a0 & 1);
            d0[i] = e0 * e0;
            df0[i] = e0a * e0a - d0[i];

            int a1 = (int)nearbyintf((xi - (float)r1) * 0.25f);
            int z1v = 4 * a1 + r1;
            int z1a = (xi >= (float)z1v) ? (z1v + 4) : (z1v - 4);
            float e1 = xi - (float)z1v;
            float e1a = xi - (float)z1a;
            saved_z1[half][i] = z1v;
            saved_z1a[half][i] = z1a;
            a1_p[i] = (uint8_t)(a1 & 1);
            d1[i] = e1 * e1;
            df1[i] = e1a * e1a - d1[i];
        }

        for (int j = 0; j < 6; ++j) {
            int off = j * 4;
            for (int cp = 0; cp < 2; ++cp) {
                for (int sym = 0; sym < 4; ++sym) {
                    for (int tb = 0; tb < 2; ++tb) {
                        float db = 0.0f;
                        int ap = 0;
                        float min_df = INF;
                        uint8_t min_i = 0;
                        for (int i = 0; i < 4; ++i) {
                            int ci = off + i;
                            uint8_t bit = d_MOG_COL_PAT[cp][sym][tb][i];
                            if (bit == 0) {
                                db += d0[ci];
                                ap ^= a0_p[ci];
                                if (df0[ci] < min_df) { min_df = df0[ci]; min_i = (uint8_t)i; }
                            } else {
                                db += d1[ci];
                                ap ^= a1_p[ci];
                                if (df1[ci] < min_df) { min_df = df1[ci]; min_i = (uint8_t)i; }
                            }
                        }
                        saved_cd[half][j][cp][sym][tb][ap] = db;
                        saved_fl[half][j][cp][sym][tb][ap] = 4;
                        saved_cd[half][j][cp][sym][tb][ap ^ 1] = db + min_df;
                        saved_fl[half][j][cp][sym][tb][ap ^ 1] = min_i;
                    }
                }
            }
        }

        for (int cp = 0; cp < 2; ++cp) {
            int final_st = (cp << 1) | half;
            float col_min[6];
            int best_sym[3] = {0, 0, 0};
            for (int j = 0; j < 6; ++j) {
                float cm = INF;
                int bs = 0;
                for (int sym = 0; sym < 4; ++sym) {
                    float m0 = fminf(saved_cd[half][j][cp][sym][0][0], saved_cd[half][j][cp][sym][0][1]);
                    float m1 = fminf(saved_cd[half][j][cp][sym][1][0], saved_cd[half][j][cp][sym][1][1]);
                    float ms = fminf(m0, m1);
                    if (ms < cm) { cm = ms; bs = sym; }
                }
                col_min[j] = cm;
                if (j < 3) best_sym[j] = bs;
            }
            float rem4 = col_min[5];
            float rem3 = rem4 + col_min[4];
            float rem2 = rem3 + col_min[3];
            float rem1 = rem2 + col_min[2];
            float rem0 = rem1 + col_min[1];
            if (rem0 + col_min[0] >= best_d) continue;

            // Warm start
            {
                uint8_t h3, h4, h5;
                hex_tail(best_sym[0], best_sym[1], best_sym[2], h3, h4, h5);
                int sy[6] = {best_sym[0], best_sym[1], best_sym[2], h3, h4, h5};
                float g0 = 0.0f, g1 = INF, g2 = INF, g3 = INF;
                for (int j = 0; j < 6; ++j) {
                    float t0, t1, t2, t3;
                    viterbi_step4(g0, g1, g2, g3,
                        saved_cd[half][j][cp][sy[j]][0][0], saved_cd[half][j][cp][sy[j]][0][1],
                        saved_cd[half][j][cp][sy[j]][1][0], saved_cd[half][j][cp][sy[j]][1][1],
                        t0, t1, t2, t3);
                    g0 = t0; g1 = t1; g2 = t2; g3 = t3;
                }
                float gd = (final_st == 0) ? g0 : (final_st == 1) ? g1 : (final_st == 2) ? g2 : g3;
                if (gd < best_d) {
                    best_d = gd; best_half = half; best_cp = cp;
                    best_a = best_sym[0]; best_b = best_sym[1]; best_c = best_sym[2];
                }
            }

            for (int a = 0; a < 4; ++a) {
                float d00, d01, d02, d03;
                viterbi_step4(0.0f, INF, INF, INF,
                    saved_cd[half][0][cp][a][0][0], saved_cd[half][0][cp][a][0][1],
                    saved_cd[half][0][cp][a][1][0], saved_cd[half][0][cp][a][1][1],
                    d00, d01, d02, d03);
                if (fminf(fminf(d00, d01), fminf(d02, d03)) + rem0 >= best_d) continue;
                for (int b = 0; b < 4; ++b) {
                    float d10, d11, d12, d13;
                    viterbi_step4(d00, d01, d02, d03,
                        saved_cd[half][1][cp][b][0][0], saved_cd[half][1][cp][b][0][1],
                        saved_cd[half][1][cp][b][1][0], saved_cd[half][1][cp][b][1][1],
                        d10, d11, d12, d13);
                    if (fminf(fminf(d10, d11), fminf(d12, d13)) + rem1 >= best_d) continue;
                    for (int c = 0; c < 4; ++c) {
                        float d20, d21, d22, d23;
                        viterbi_step4(d10, d11, d12, d13,
                            saved_cd[half][2][cp][c][0][0], saved_cd[half][2][cp][c][0][1],
                            saved_cd[half][2][cp][c][1][0], saved_cd[half][2][cp][c][1][1],
                            d20, d21, d22, d23);
                        if (fminf(fminf(d20, d21), fminf(d22, d23)) + rem2 >= best_d) continue;
                        uint8_t h3, h4, h5;
                        hex_tail(a, b, c, h3, h4, h5);
                        float d30, d31, d32, d33;
                        viterbi_step4(d20, d21, d22, d23,
                            saved_cd[half][3][cp][h3][0][0], saved_cd[half][3][cp][h3][0][1],
                            saved_cd[half][3][cp][h3][1][0], saved_cd[half][3][cp][h3][1][1],
                            d30, d31, d32, d33);
                        if (fminf(fminf(d30, d31), fminf(d32, d33)) + rem3 >= best_d) continue;
                        float d40, d41, d42, d43;
                        viterbi_step4(d30, d31, d32, d33,
                            saved_cd[half][4][cp][h4][0][0], saved_cd[half][4][cp][h4][0][1],
                            saved_cd[half][4][cp][h4][1][0], saved_cd[half][4][cp][h4][1][1],
                            d40, d41, d42, d43);
                        if (fminf(fminf(d40, d41), fminf(d42, d43)) + rem4 >= best_d) continue;
                        float d50, d51, d52, d53;
                        viterbi_step4(d40, d41, d42, d43,
                            saved_cd[half][5][cp][h5][0][0], saved_cd[half][5][cp][h5][0][1],
                            saved_cd[half][5][cp][h5][1][0], saved_cd[half][5][cp][h5][1][1],
                            d50, d51, d52, d53);
                        float dist = (final_st == 0) ? d50 : (final_st == 1) ? d51 : (final_st == 2) ? d52 : d53;
                        if (dist < best_d) {
                            best_d = dist; best_half = half; best_cp = cp;
                            best_a = a; best_b = b; best_c = c;
                        }
                    }
                }
            }
        }
    }

    // Backtrack single winner
    uint8_t h3, h4, h5;
    hex_tail(best_a, best_b, best_c, h3, h4, h5);
    int syms[6] = {best_a, best_b, best_c, h3, h4, h5};
    float dp[4] = {0.0f, INF, INF, INF};
    uint8_t back_st[6][4], back_tb[6][4], back_ap[6][4];
    for (int j = 0; j < 6; ++j) {
        float ndp[4] = {INF, INF, INF, INF};
        for (int st = 0; st < 4; ++st) {
            if (dp[st] >= INF * 0.5f) continue;
            int st_t = st >> 1, st_a = st & 1;
            for (int tb = 0; tb < 2; ++tb) {
                int nt = st_t ^ tb;
                for (int ap = 0; ap < 2; ++ap) {
                    int nst = (nt << 1) | (st_a ^ ap);
                    float cand = dp[st] + saved_cd[best_half][j][best_cp][syms[j]][tb][ap];
                    if (cand < ndp[nst]) {
                        ndp[nst] = cand;
                        back_st[j][nst] = (uint8_t)st;
                        back_tb[j][nst] = (uint8_t)tb;
                        back_ap[j][nst] = (uint8_t)ap;
                    }
                }
            }
        }
        for (int s = 0; s < 4; ++s) dp[s] = ndp[s];
    }

    uint16_t top_mask5 = 0;
    int st = (best_cp << 1) | best_half;
    for (int j = 5; j >= 0; --j) {
        int tb = back_tb[j][st];
        int ap = back_ap[j][st];
        if (j < 5 && tb == 1) top_mask5 |= (uint16_t)(1u << j);
        int fl = saved_fl[best_half][j][best_cp][syms[j]][tb][ap];
        int off = j * 4;
        for (int i = 0; i < 4; ++i) {
            int ci = off + i;
            uint8_t bit = d_MOG_COL_PAT[best_cp][syms[j]][tb][i];
            if (i == fl) {
                z_out[ci] = (bit == 0) ? saved_z0a[best_half][ci] : saved_z1a[best_half][ci];
            } else {
                z_out[ci] = (bit == 0) ? saved_z0[best_half][ci] : saved_z1[best_half][ci];
            }
        }
        st = back_st[j][st];
    }
    half_out = (uint8_t)best_half;
    uint16_t hex_idx = (uint16_t)((best_a << 4) | (best_b << 2) | best_c);
    mog_out = (uint16_t)((best_cp << 11) | (hex_idx << 5) | top_mask5);
}

// Kernel 1: Non-oblique Helmholtz Leech24 quantizer (1 thread = 1 24D fiber, block-major output)
extern "C" __global__ void atq5_leech24_flat_kernel(
    const float* __restrict__ work,          // c_rows * cols
    const float* __restrict__ block_delta,   // num_blocks
    const float* __restrict__ block_hg,      // num_blocks
    const float* __restrict__ block_temp,    // num_blocks
    const float* __restrict__ shell_entropy, // 130
    int c_rows,
    int cols,
    int num_blocks,
    float g_est,
    int use_helmholtz,
    int16_t* __restrict__ out_z,             // (num_blocks * c_rows) * 24
    uint16_t* __restrict__ out_meta,         // (num_blocks * c_rows): (half << 12) | mog
    float* __restrict__ out_dwq,             // (num_blocks * c_rows)
    float* __restrict__ out_dqq              // (num_blocks * c_rows)
) {
    int fid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_blocks * c_rows;
    if (fid >= total) return;

    int b = fid / c_rows;
    int r = fid % c_rows;
    int c0 = b * 24;
    int lim = cols - c0;
    if (lim > 24) lim = 24;

    float x24[24];
    const float* row = work + (size_t)r * cols + c0;
    float norm_sq = 0.0f;
    for (int j = 0; j < lim; ++j) {
        x24[j] = row[j];
        norm_sq += x24[j] * x24[j];
    }
    for (int j = lim; j < 24; ++j) x24[j] = 0.0f;

    float delta = block_delta[b];
    float hg = block_hg[b];
    float temp_b = block_temp[b];
    float inv_d = 1.0f / fmaxf(delta, 1.0e-12f);
    float sc = delta * hg;

    int32_t best_z[24];
    uint8_t best_half = 0;
    uint16_t best_mog = 0;

    if (use_helmholtz) {
        float step = g_est * sc;
        for (int j = 0; j < 24; ++j) best_z[j] = 0;
        float best_f = norm_sq + temp_b * shell_entropy[0];
        const float alphas[4] = {1.0f, 0.88f, 0.75f, 0.58f};
        for (int ai = 0; ai < 4; ++ai) {
            float xs[24];
            float s_a = alphas[ai] * inv_d;
            for (int j = 0; j < 24; ++j) xs[j] = x24[j] * s_a;
            int32_t z[24];
            uint8_t hf;
            uint16_t mg;
            nearest_leech24_dev(xs, z, hf, mg);
            uint32_t sq = 0;
            float e = 0.0f;
            for (int j = 0; j < 24; ++j) {
                sq += (uint32_t)(z[j] * z[j]);
                float diff = x24[j] - step * (float)z[j];
                e += diff * diff;
            }
            uint32_t m = sq >> 4;
            int s_idx = (m <= 128u) ? (int)m : 129;
            float fv = e + temp_b * shell_entropy[s_idx];
            if (fv < best_f) {
                best_f = fv;
                best_half = hf;
                best_mog = mg;
                for (int j = 0; j < 24; ++j) best_z[j] = z[j];
            }
        }
    } else {
        float xs[24];
        for (int j = 0; j < 24; ++j) xs[j] = x24[j] * inv_d;
        nearest_leech24_dev(xs, best_z, best_half, best_mog);
    }

    float dwq = 0.0f, dqq = 0.0f;
    for (int j = 0; j < lim; ++j) {
        float qv = (float)best_z[j] * sc;
        dwq += x24[j] * qv;
        dqq += qv * qv;
    }
    int16_t* dst_z = out_z + (size_t)fid * 24;
    for (int j = 0; j < 24; ++j) {
        int32_t v = best_z[j];
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        dst_z[j] = (int16_t)v;
    }
    out_meta[fid] = (uint16_t)(((uint16_t)best_half << 12) | (best_mog & 0x0FFFu));
    out_dwq[fid] = dwq;
    out_dqq[fid] = dqq;
}

// Kernel 2: Oblique Nullspace Projection + 128-thread parallel MOG Helmholtz Leech24!
// Launch: grid = (c_rows, 1, 1), block = (128, 1, 1), cols <= 4096.
extern "C" __global__ void atq5_leech24_oblique_kernel(
    const float* __restrict__ work,          // c_rows * cols
    const float* __restrict__ k_flat,        // flattened f32 K_b tables
    const uint64_t* __restrict__ k_offsets,  // num_blocks offsets into k_flat
    const float* __restrict__ block_delta,   // num_blocks
    const float* __restrict__ block_hg,      // num_blocks
    const float* __restrict__ block_temp,    // num_blocks
    const float* __restrict__ shell_entropy, // 130
    int c_rows,
    int cols,
    int num_blocks,
    float g_loop,
    float damp_fb,
    int use_helmholtz,
    int16_t* __restrict__ out_z,             // (num_blocks * c_rows) * 24
    uint16_t* __restrict__ out_meta,         // (num_blocks * c_rows)
    float* __restrict__ out_qrec             // c_rows * cols (for exact g_mmse)
) {
    const float INF = 1.0e30f;
    int r = blockIdx.x;
    if (r >= c_rows) return;
    int tid = threadIdx.x;

    __shared__ float s_row[4096];
    __shared__ float s_x24[24];
    __shared__ float s_err[24];
    __shared__ int32_t s_z0[2][24], s_z0a[2][24], s_z1[2][24], s_z1a[2][24];
    __shared__ uint8_t s_a0p[2][24], s_a1p[2][24];
    __shared__ float s_d0[2][24], s_df0[2][24], s_d1[2][24], s_df1[2][24];
    __shared__ float s_cd[2][6][2][4][2][2];
    __shared__ uint8_t s_fl[2][6][2][4][2][2];
    __shared__ float s_cand_d[128];
    __shared__ uint8_t s_cand_hf[128];
    __shared__ int s_cand_idx[128];

    // Load entire row into on-chip shared memory ONCE for all 171 blocks!
    const float* w_in = work + (size_t)r * cols;
    for (int c = tid; c < cols; c += 128) {
        s_row[c] = w_in[c];
    }
    __syncthreads();

    const float alphas[4] = {1.0f, 0.88f, 0.75f, 0.58f};
    int n_scales = use_helmholtz ? 4 : 1;

    for (int b = 0; b < num_blocks; ++b) {
        int c0 = b * 24;
        int c1 = c0 + 24;
        if (c1 > cols) c1 = cols;
        int lim = c1 - c0;
        int rem = cols - c1;

        if (tid < 24) {
            s_x24[tid] = (tid < lim) ? s_row[c0 + tid] : 0.0f;
        }
        __syncthreads();

        float delta = block_delta[b];
        float hg = block_hg[b];
        float temp_b = block_temp[b];
        float sc_unit = delta * hg;
        float sc_loop = sc_unit * g_loop;
        float inv_d = use_helmholtz ? (1.0f / fmaxf(delta, 1.0e-12f)) : (1.0f / fmaxf(sc_loop, 1.0e-12f));

        int32_t best_z[24];
        uint8_t best_half = 0;
        uint16_t best_mog = 0;
        float best_f = INF;

        if (tid == 0) {
            float nsq = 0.0f;
            for (int j = 0; j < 24; ++j) {
                best_z[j] = 0;
                nsq += s_x24[j] * s_x24[j];
            }
            if (use_helmholtz) {
                best_f = nsq + temp_b * shell_entropy[0];
            }
        }

        for (int ai = 0; ai < n_scales; ++ai) {
            float s_a = alphas[ai] * inv_d;

            // 1) 48 threads compute per-coordinate lattice candidates for both halves
            if (tid < 48) {
                int half = tid / 24;
                int i = tid % 24;
                int r0 = half;
                int r1 = half + 2;
                float xi = s_x24[i] * s_a;

                int a0 = (int)nearbyintf((xi - (float)r0) * 0.25f);
                int z0v = 4 * a0 + r0;
                int z0a = (xi >= (float)z0v) ? (z0v + 4) : (z0v - 4);
                float e0 = xi - (float)z0v;
                float e0a = xi - (float)z0a;
                s_z0[half][i] = z0v;
                s_z0a[half][i] = z0a;
                s_a0p[half][i] = (uint8_t)(a0 & 1);
                s_d0[half][i] = e0 * e0;
                s_df0[half][i] = e0a * e0a - e0 * e0;

                int a1 = (int)nearbyintf((xi - (float)r1) * 0.25f);
                int z1v = 4 * a1 + r1;
                int z1a = (xi >= (float)z1v) ? (z1v + 4) : (z1v - 4);
                float e1 = xi - (float)z1v;
                float e1a = xi - (float)z1a;
                s_z1[half][i] = z1v;
                s_z1a[half][i] = z1a;
                s_a1p[half][i] = (uint8_t)(a1 & 1);
                s_d1[half][i] = e1 * e1;
                s_df1[half][i] = e1a * e1a - e1 * e1;
            }
            __syncthreads();

            // 2) 96 threads compute all (half, j, cp, sym) column tables in parallel
            if (tid < 96) {
                int half = tid / 48;
                int rem48 = tid % 48;
                int j = rem48 / 8;
                int cp = (rem48 % 8) / 4;
                int sym = rem48 % 4;
                int off = j * 4;
                for (int tb = 0; tb < 2; ++tb) {
                    float db = 0.0f;
                    int ap = 0;
                    float min_df = INF;
                    uint8_t min_i = 0;
                    for (int i = 0; i < 4; ++i) {
                        int ci = off + i;
                        uint8_t bit = d_MOG_COL_PAT[cp][sym][tb][i];
                        if (bit == 0) {
                            db += s_d0[half][ci];
                            ap ^= s_a0p[half][ci];
                            if (s_df0[half][ci] < min_df) { min_df = s_df0[half][ci]; min_i = (uint8_t)i; }
                        } else {
                            db += s_d1[half][ci];
                            ap ^= s_a1p[half][ci];
                            if (s_df1[half][ci] < min_df) { min_df = s_df1[half][ci]; min_i = (uint8_t)i; }
                        }
                    }
                    s_cd[half][j][cp][sym][tb][ap] = db;
                    s_fl[half][j][cp][sym][tb][ap] = 4;
                    s_cd[half][j][cp][sym][tb][ap ^ 1] = db + min_df;
                    s_fl[half][j][cp][sym][tb][ap ^ 1] = min_i;
                }
            }
            __syncthreads();

            // 3) ALL 128 threads evaluate all 128 (cp, hex) candidates for both halves in parallel!
            {
                int cp = tid >> 6;
                int hex = tid & 63;
                uint8_t a = (uint8_t)((hex >> 4) & 3);
                uint8_t bb = (uint8_t)((hex >> 2) & 3);
                uint8_t cc = (uint8_t)(hex & 3);
                uint8_t h3, h4, h5;
                hex_tail(a, bb, cc, h3, h4, h5);
                int sy[6] = {a, bb, cc, h3, h4, h5};

                float best_local = INF;
                uint8_t local_hf = 0;
                for (int half = 0; half < 2; ++half) {
                    float g0 = 0.0f, g1 = INF, g2 = INF, g3 = INF;
                    for (int j = 0; j < 6; ++j) {
                        float t0, t1, t2, t3;
                        viterbi_step4(g0, g1, g2, g3,
                            s_cd[half][j][cp][sy[j]][0][0], s_cd[half][j][cp][sy[j]][0][1],
                            s_cd[half][j][cp][sy[j]][1][0], s_cd[half][j][cp][sy[j]][1][1],
                            t0, t1, t2, t3);
                        g0 = t0; g1 = t1; g2 = t2; g3 = t3;
                    }
                    int fst = (cp << 1) | half;
                    float dist = (fst == 0) ? g0 : (fst == 1) ? g1 : (fst == 2) ? g2 : g3;
                    if (dist < best_local) {
                        best_local = dist;
                        local_hf = (uint8_t)half;
                    }
                }
                s_cand_d[tid] = best_local;
                s_cand_hf[tid] = local_hf;
                s_cand_idx[tid] = tid;
            }
            __syncthreads();

            // 4) 7-step parallel argmin reduction across all 128 candidates
            for (int stride = 64; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    if (s_cand_d[tid + stride] < s_cand_d[tid]) {
                        s_cand_d[tid] = s_cand_d[tid + stride];
                        s_cand_hf[tid] = s_cand_hf[tid + stride];
                        s_cand_idx[tid] = s_cand_idx[tid + stride];
                    }
                }
                __syncthreads();
            }

            // 5) Thread 0 reconstructs the single winning 24D vector & updates Helmholtz free energy
            if (tid == 0) {
                int w_idx = s_cand_idx[0];
                int w_cp = w_idx >> 6;
                int w_hex = w_idx & 63;
                int w_hf = s_cand_hf[0];
                uint8_t a = (uint8_t)((w_hex >> 4) & 3);
                uint8_t bb = (uint8_t)((w_hex >> 2) & 3);
                uint8_t cc = (uint8_t)(w_hex & 3);
                uint8_t h3, h4, h5;
                hex_tail(a, bb, cc, h3, h4, h5);
                int syms[6] = {a, bb, cc, h3, h4, h5};

                float dp[4] = {0.0f, INF, INF, INF};
                uint8_t back_st[6][4], back_tb[6][4], back_ap[6][4];
                for (int j = 0; j < 6; ++j) {
                    float ndp[4] = {INF, INF, INF, INF};
                    for (int st = 0; st < 4; ++st) {
                        if (dp[st] >= INF * 0.5f) continue;
                        int st_t = st >> 1, st_a = st & 1;
                        for (int tb = 0; tb < 2; ++tb) {
                            int nt = st_t ^ tb;
                            for (int ap = 0; ap < 2; ++ap) {
                                int nst = (nt << 1) | (st_a ^ ap);
                                float cand = dp[st] + s_cd[w_hf][j][w_cp][syms[j]][tb][ap];
                                if (cand < ndp[nst]) {
                                    ndp[nst] = cand;
                                    back_st[j][nst] = (uint8_t)st;
                                    back_tb[j][nst] = (uint8_t)tb;
                                    back_ap[j][nst] = (uint8_t)ap;
                                }
                            }
                        }
                    }
                    for (int s = 0; s < 4; ++s) dp[s] = ndp[s];
                }

                int32_t z[24];
                uint16_t top_mask5 = 0;
                int st = (w_cp << 1) | w_hf;
                for (int j = 5; j >= 0; --j) {
                    int tb = back_tb[j][st];
                    int ap = back_ap[j][st];
                    if (j < 5 && tb == 1) top_mask5 |= (uint16_t)(1u << j);
                    int fl = s_fl[w_hf][j][w_cp][syms[j]][tb][ap];
                    int off = j * 4;
                    for (int i = 0; i < 4; ++i) {
                        int ci = off + i;
                        uint8_t bit = d_MOG_COL_PAT[w_cp][syms[j]][tb][i];
                        if (i == fl) {
                            z[ci] = (bit == 0) ? s_z0a[w_hf][ci] : s_z1a[w_hf][ci];
                        } else {
                            z[ci] = (bit == 0) ? s_z0[w_hf][ci] : s_z1[w_hf][ci];
                        }
                    }
                    st = back_st[j][st];
                }
                uint16_t mg = (uint16_t)((w_cp << 11) | (w_hex << 5) | top_mask5);
                if (use_helmholtz) {
                    uint32_t sq = 0;
                    float e = 0.0f;
                    for (int j = 0; j < 24; ++j) {
                        sq += (uint32_t)(z[j] * z[j]);
                        float diff = s_x24[j] - sc_loop * (float)z[j];
                        e += diff * diff;
                    }
                    uint32_t m = sq >> 4;
                    int s_idx = (m <= 128u) ? (int)m : 129;
                    float fv = e + temp_b * shell_entropy[s_idx];
                    if (fv < best_f) {
                        best_f = fv;
                        best_half = (uint8_t)w_hf;
                        best_mog = mg;
                        for (int j = 0; j < 24; ++j) best_z[j] = z[j];
                    }
                } else {
                    best_half = (uint8_t)w_hf;
                    best_mog = mg;
                    for (int j = 0; j < 24; ++j) best_z[j] = z[j];
                }
            }
            __syncthreads();
        }

        // Write outputs + prepare oblique error vector `s_err[0..lim]`
        if (tid == 0) {
            int fid = b * c_rows + r;
            int16_t* dst_z = out_z + (size_t)fid * 24;
            float* qrow = out_qrec + (size_t)r * cols + c0;
            for (int j = 0; j < 24; ++j) {
                int32_t v = best_z[j];
                if (v < -32768) v = -32768;
                if (v > 32767) v = 32767;
                dst_z[j] = (int16_t)v;
                if (j < lim) {
                    qrow[j] = (float)v * sc_unit;
                    s_err[j] = damp_fb * ((float)v * sc_loop - s_x24[j]);
                }
            }
            out_meta[fid] = (uint16_t)(((uint16_t)best_half << 12) | (best_mog & 0x0FFFu));
        }
        __syncthreads();

        // Coalesced 128-thread on-chip shared-memory Oblique Nullspace Residual Update!
        if (rem > 0) {
            const float* kb = k_flat + k_offsets[b];
            for (int c = tid; c < rem; c += 128) {
                float acc = 0.0f;
                for (int j = 0; j < lim; ++j) {
                    acc = fmaf(s_err[j], kb[(size_t)j * rem + c], acc);
                }
                s_row[c1 + c] += acc;
            }
            __syncthreads();
        }
    }
}

// Kernel 3: Exact Riemannian-metric MMSE scalar gain `g_mmse = <W U_H, Q U_H> / ||Q U_H||^2`
// Runs directly on device-resident `work`, `out_qrec`, and `uh` (row-major upper-triangular `cols x cols`).
// Launch: grid = (n_samp, 1, 1), block = (256, 1, 1). Outputs `out_dots[2 * s_idx + {0,1}] = {dwq, dqq}`.
extern "C" __global__ void atq5_g_mmse_uh_kernel(
    const float* __restrict__ work,      // c_rows * cols
    const float* __restrict__ qrec,      // c_rows * cols
    const float* __restrict__ uh,        // cols * cols (row-major upper-triangular)
    int c_rows,
    int cols,
    int stride_r,
    int n_samp,
    double* __restrict__ out_dots        // 2 * n_samp: [dwq, dqq] per sampled row
) {
    int s_idx = blockIdx.x;
    if (s_idx >= n_samp) return;
    int r = s_idx * stride_r;
    if (r >= c_rows) return;
    int tid = threadIdx.x;

    __shared__ float s_w[4096];
    __shared__ float s_q[4096];
    __shared__ double s_dwq[256];
    __shared__ double s_dqq[256];

    const float* wrow = work + (size_t)r * cols;
    const float* qrow = qrec + (size_t)r * cols;
    for (int c = tid; c < cols; c += 256) {
        s_w[c] = wrow[c];
        s_q[c] = qrow[c];
    }
    __syncthreads();

    double my_dwq = 0.0;
    double my_dqq = 0.0;
    // Iterate column chunks of 256 so all 32 threads in a warp access coalesced `uh[i * cols + c]`.
    for (int c_base = 0; c_base < cols; c_base += 256) {
        int c = c_base + tid;
        int c_hi = c_base + 255;
        if (c_hi >= cols) c_hi = cols - 1;
        if (c < cols) {
            float wu = 0.0f;
            float qu = 0.0f;
            for (int i = 0; i <= c; ++i) {
                float uic = uh[(size_t)i * cols + c];
                wu = fmaf(s_w[i], uic, wu);
                qu = fmaf(s_q[i], uic, qu);
            }
            my_dwq += (double)wu * (double)qu;
            my_dqq += (double)qu * (double)qu;
        }
    }

    s_dwq[tid] = my_dwq;
    s_dqq[tid] = my_dqq;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_dwq[tid] += s_dwq[tid + stride];
            s_dqq[tid] += s_dqq[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_dots[2 * s_idx] = s_dwq[0];
        out_dots[2 * s_idx + 1] = s_dqq[0];
    }
}
