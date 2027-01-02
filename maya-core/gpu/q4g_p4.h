// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_p4.h - Host interface for Pascal (sm_61..69) dedicated CUDA kernel compilation unit (gpu/q4g_p4.cu).
// Compiled ONLY for sm_6x architectures via cmake/maya-core.cmake so sm_70..120 cubins emit zero Pascal code
// and remain byte-identical to non-Pascal builds.
// Uses host argument records and void* streams so gpu/q4g_p4_stub.cpp compiles as pure C++ across CUDA, HIP,
// and MSVC /W4 /WX without pulling device headers. Under Q4_GPU_EMU, inline no-ops satisfy standalone EMU tests.

#pragma once

#include <cstdint>

#include "q4a_attn.h"
#include "q4a_mm.h"

struct q4a_fitq_p4_gemm;
struct q4a_i8g128_imma_gemm;
struct q4a_i8g128_imma_hc_mix4;

#if defined(Q4_GPU_EMU)

inline bool q4g_p4_compiled() { return false; }
inline bool q4g_p4_cur_dev() { return false; }

inline bool q4g_p4_fitq_dense_mm(void *, const q4a_fitq_p4_gemm &, int32_t, int32_t) { return false; }
inline bool q4g_p4_fitq_grouped_mm(void *, const q4a_mm &, const int32_t *, const float *, const int32_t *,
                                   int32_t, int32_t, float *, uint64_t) { return false; }

inline bool q4g_p4_i8g128_mm(void *, const q4a_i8g128_imma_gemm &) { return false; }
inline bool q4g_p4_i8g128_hc_mix4(void *, const q4a_i8g128_imma_hc_mix4 &) { return false; }
inline bool q4g_p4_i8g128_f32x_mm(void *, const q4a_mm &) { return false; }

inline bool q4g_p4_attn_pf(void *, const q4a_attn &) { return false; }
inline bool q4g_p4_attn_dec(void *, const q4a_attn &) { return false; }
inline bool q4g_p4_qsa_score(void *, const q4a_qsa_sel &, unsigned, unsigned) { return false; }
inline bool q4g_p4_qsa_score_dec(void *, const q4a_qsa_sel &, int32_t) { return false; }
inline bool q4g_p4_argmax_rows(void *, const float *, int32_t, int32_t, void *, int32_t *) { return false; }
inline bool q4g_p4_fitq_mm_bp4(void *, const q4a_mm &, float *, uint64_t, int32_t, float, void *, bool) { return false; }
inline bool q4g_p4_gemm(void *, const q4a_mm &) { return false; }
inline bool q4g_p4_gemv_q8(void *, const q4a_mm *, int, int) { return false; }
inline bool q4g_p4_gemm_i8_ok(const q4a_mm &) { return false; }
inline void q4g_p4_gemm_i8(void *, const q4a_mm &, const float *, int32_t, int32_t) {}

#else

bool q4g_p4_compiled();
bool q4g_p4_cur_dev();

bool q4g_p4_fitq_dense_mm(void * s, const q4a_fitq_p4_gemm & pa, int32_t n_slabs, int32_t n_nt);
bool q4g_p4_fitq_grouped_mm(void * s, const q4a_mm & a, const int32_t * xq, const float * x_scale,
                            const int32_t * x_sum, int32_t t0, int32_t bt, float * stage_buf, uint64_t stage_floats);

bool q4g_p4_i8g128_mm(void * s, const q4a_i8g128_imma_gemm & ga);
bool q4g_p4_i8g128_hc_mix4(void * s, const q4a_i8g128_imma_hc_mix4 & ma);
bool q4g_p4_i8g128_f32x_mm(void * s, const q4a_mm & a);

bool q4g_p4_attn_pf(void * s, const q4a_attn & a);
bool q4g_p4_attn_dec(void * s, const q4a_attn & a);
bool q4g_p4_qsa_score(void * s, const q4a_qsa_sel & a, unsigned gx, unsigned gy);
bool q4g_p4_qsa_score_dec(void * s, const q4a_qsa_sel & a, int32_t max_pools);
bool q4g_p4_argmax_rows(void * s, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                        int32_t * out_dev);
bool q4g_p4_fitq_mm_bp4(void * s, const q4a_mm & a, float * scratch, uint64_t scratch_floats, int32_t full_n_out,
                        float max_lo_n2, void * ctrl_dev, bool do_argmax);
// q4g_gemm's result bit for bit, for prompts (gpu/q4k_gemm_p4.h); false: nothing was launched, run the canonical kernel.
bool q4g_p4_gemm(void * s, const q4a_mm & a);
// q4k_gemvf_direct_q8_r2's results for 1 to 4 Q8_0 matrices in one launch (gpu/q4k_gemv_p4.h); false as above.
bool q4g_p4_gemv_q8(void * s, const q4a_mm * a, int n, int prec);
// Grouped IQ3_S experts on int8 activations (gpu/q4k_gemm_p4_i8.h; not the canonical bits): xq holds rows of ldq floats
// of q4g_quant_fast's codes at prec 1, and column c reads row cols[c] / x_div. Launch only what _ok accepts.
bool q4g_p4_gemm_i8_ok(const q4a_mm & a);
void q4g_p4_gemm_i8(void * s, const q4a_mm & a, const float * xq, int32_t ldq, int32_t x_div);

#endif
