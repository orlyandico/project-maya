// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4k_gemm_p4_i8.h - Pascal (sm_6x) tiled dp4a GEMM for prompts' IQ3_S experts (MAYA_NC_P4_IQ3_PREFILL).
//
// Port of v1's moe_iq_tiled_dp4a_kernel (#1870). A block computes 64 rows of one expert for the columns of one tile; a
// thread keeps 4 rows x PN columns in registers over the whole dot product. The dot product goes in slices of 64 values:
// the weights are decoded to int8 once a tile, and the slices are staged in two buffers, the next one read into
// registers before the current one is computed, so there is one barrier a slice. IQ3_S has one scale per 32 values, so
// 32 values are 8 dp4a and one multiply-add.
//
// The activations are int8 codes (q4k_quantf, P = 1), so the result is not the canonical GEMM's. Column c reads row
// cols[c] / x_div of the codes. n_in is a multiple of 256 (IQ3_S blocks). Compiled only in gpu/q4g_p4.cu.

#pragma once

#include "q4k_gemm_p4.h"
#include "q4k_gemvf.h"

constexpr int q4k_gemm_p4_i8_rows = 64;
constexpr int q4k_gemm_p4_i8_sw   = 20;  // words a staged row: 64 codes, and 4 of padding against bank conflicts

template <int PN> constexpr size_t q4k_gemm_p4_i8_lds() {
    return (size_t) 2 * (q4k_gemm_p4_i8_rows + 16 * PN) * (q4k_gemm_p4_i8_sw + 2) * 4 + 512 * 4;
}

// Only the tiles with min_c <= columns <= 16 PN are computed.
template <int PN>
Q4_DEV void q4k_gemm_p4_i8(const q4_item & it, unsigned char * lds, const q4a_mm & a, const float * xq, int ldq, int x_div,
                           int min_c) {
    constexpr int BM = q4k_gemm_p4_i8_rows, RM = BM / 16, BN = 16 * PN, SW = q4k_gemm_p4_i8_sw;
    const int ti = (int) it.by();
    if (ti >= a.n_tiles) {
        return;
    }
    const int e_id = a.tiles[3 * ti + 0], col0 = a.tiles[3 * ti + 1], ncol = a.tiles[3 * ti + 2];
    if (e_id < 0 || e_id >= a.max_experts || col0 < 0 || ncol < min_c || ncol > BN ||
        (int64_t) col0 + (int64_t) ncol > (int64_t) a.T) {
        return;
    }
    const uint8_t * base = q4d_expert(a.w, e_id);
    if (base == nullptr) {
        return;
    }
    uint32_t * const sw  = reinterpret_cast<uint32_t *>(lds);  // [2][BM][SW], [2][BN][SW], [2][BM][2], [2][BN][2], [512]
    uint32_t * const sx  = sw + 2 * BM * SW;
    float * const    swd = reinterpret_cast<float *>(sx + 2 * BN * SW);
    float * const    sxd = swd + 2 * BM * 2;
    uint32_t * const tab = reinterpret_cast<uint32_t *>(sxd + 2 * BN * 2);
    const int        tid = it.tid(), tx = tid & 15, ty = tid >> 4;
    for (int j = tid; j < 512; j += q4k_gemm_p4_nt) {
        tab[j] = mq::grids.threeRows512[j];
    }
    q4_sync(it);

    const int row0 = (int) it.bx() * BM, n_out = a.w.n_out, nb = a.w.n_in >> 5, nst = a.w.n_in >> 6;
    // this thread stages 8 weights (group tid & 7 of the slice) of two rows, 16 codes of a column, and a column's scale
    const int g = tid & 7;
    auto      x_row = [&](int c) -> const float * {
        if (c >= ncol) {
            return nullptr;
        }
        const int slot = a.cols[col0 + c], lim = a.max_slots > 0 ? a.max_slots : a.T;
        return slot >= 0 && slot < lim ? xq + (int64_t) (slot / x_div) * ldq : nullptr;
    };
    const float * const xc = x_row(tid >> 2);
    const float * const xs = x_row(tid >> 1);
    uint32_t            rq[2], rm[2];  // scale and grid indices; high bits, signs and scale codes
    q4f_w4              rx  = {{0u, 0u, 0u, 0u}};
    float               rxd = 0.0f;
    auto                fetch = [&](int st) {
        const int t = 2 * (st & 3) + (g >> 2), l = g & 3;  // the 32-value sub-block, and 8 values of it
        Q4_UNROLL
        for (int p = 0; p < 2; ++p) {
            const int row = row0 + (tid >> 3) + 32 * p;
            rq[p] = rm[p] = 0u;
            if (row < n_out) {
                const uint8_t * b = base + (uint64_t) row * a.w.row_bytes + (uint64_t) (st >> 2) * 110u;
                rq[p] = q4k_gemm_p4_u16(b) | (q4k_gemm_p4_u16(b + 2 + 8 * t + 2 * l) << 16);
                rm[p] = (uint32_t) __ldg(b + 66 + t) | ((uint32_t) __ldg(b + 74 + 4 * t + l) << 8) |
                        ((((uint32_t) __ldg(b + 106 + (t >> 1)) >> (4 * (t & 1))) & 15u) << 16);
            }
        }
        if (xc != nullptr) {
            rx = q4f_ldc16(reinterpret_cast<const int *>(xc) + 16 * st + 4 * (tid & 3));
        }
        if (xs != nullptr) {
            rxd = q4f_ldc(xs + 8 * nb + 2 * st + (tid & 1));
        }
    };
    auto store = [&](int buf) {
        const int l = g & 3;
        Q4_UNROLL
        for (int p = 0; p < 2; ++p) {
            const int      r  = (tid >> 3) + 32 * p;
            const uint32_t q  = rq[p] >> 16, hb = rm[p] & 255u, sg = (rm[p] >> 8) & 255u;
            uint32_t *     to = sw + (buf * BM + r) * SW + 2 * g;
            to[0] = q4f_signed4(tab[(q & 255u) | ((hb << (8 - 2 * l)) & 256u)], sg);
            to[1] = q4f_signed4(tab[(q >> 8) | ((hb << (7 - 2 * l)) & 256u)], sg >> 4);
            if (l == 0) {
                swd[(buf * BM + r) * 2 + (g >> 2)] = q4d_f16(rq[p] & 0xffffu) * (float) (int) (1u + 2u * (rm[p] >> 16));
            }
        }
        if (tid < BN * 4) {
            q4f_st16(sx + (buf * BN + (tid >> 2)) * SW + 4 * (tid & 3), rx);
        }
        if (tid < BN * 2) {
            sxd[buf * BN * 2 + tid] = rxd;
        }
    };

    const bool busy = ty * PN < ncol;  // this thread has a column to compute (it stages for the others either way)
    float      acc[RM][PN];
    Q4_UNROLL
    for (int r = 0; r < RM; ++r) {
        Q4_UNROLL
        for (int c = 0; c < PN; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    fetch(0);
    store(0);
    q4_sync(it);
    for (int st = 0; st < nst; ++st) {
        const int buf = st & 1;
        if (st + 1 < nst) {
            fetch(st + 1);
        }
        if (busy) {
            Q4_UNROLL
            for (int b = 0; b < 2; ++b) {
                int dot[RM][PN];
                Q4_UNROLL
                for (int h = 0; h < 2; ++h) {
                    q4f_w4 wv[RM], xv[PN];
                    Q4_UNROLL
                    for (int r = 0; r < RM; ++r) {
                        wv[r] = q4f_ld16(sw + (buf * BM + tx + 16 * r) * SW + 8 * b + 4 * h);
                    }
                    Q4_UNROLL
                    for (int c = 0; c < PN; ++c) {
                        xv[c] = q4f_ld16(sx + (buf * BN + ty * PN + c) * SW + 8 * b + 4 * h);
                    }
                    Q4_UNROLL
                    for (int r = 0; r < RM; ++r) {
                        Q4_UNROLL
                        for (int c = 0; c < PN; ++c) {
                            int d = h == 0 ? 0 : dot[r][c];
                            Q4_UNROLL
                            for (int k = 0; k < 4; ++k) {
                                d = q4_dp4a((int) wv[r].v[k], (int) xv[c].v[k], d);
                            }
                            dot[r][c] = d;
                        }
                    }
                }
                Q4_UNROLL
                for (int r = 0; r < RM; ++r) {
                    const float wd = swd[(buf * BM + tx + 16 * r) * 2 + b];
                    Q4_UNROLL
                    for (int c = 0; c < PN; ++c) {
                        acc[r][c] = q4_fma(wd * sxd[(buf * BN + ty * PN + c) * 2 + b], (float) dot[r][c], acc[r][c]);
                    }
                }
            }
        }
        if (st + 1 < nst) {
            store(buf ^ 1);
        }
        q4_sync(it);
    }
    Q4_UNROLL
    for (int c = 0; c < PN; ++c) {
        if (ty * PN + c < ncol) {
            Q4_UNROLL
            for (int r = 0; r < RM; ++r) {
                if (row0 + tx + 16 * r < n_out) {
                    q4k_mm_store<q4::T_IQ3_S>(a, row0 + tx + 16 * r, col0 + ty * PN + c, acc[r][c]);
                }
            }
        }
    }
}
