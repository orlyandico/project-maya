// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/GPU_DESIGN.md
//
// MAYA_NC_P4_IQ3_PREFILL=1 (gpu/q4k_gemm_p4_i8.h): NemoChonk's two expert products of a prompt, against the canonical
// kernels. Int8 activations move the results a little (a wrong scale or index moves them far more), so the bound is on
// the relative squared error. Pascal only: on other GPUs the setting does nothing.

#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4a_nc.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kExperts = 9, kTopK = 3;

void run(q4_dev_ops &canon, q4_dev_ops &fast, int n_in, int n_out, int T, bool down, std::mt19937_64 &rng) {
    const size_t rb = static_cast<size_t>(q4::row_bytes(q4::T_IQ3_S, n_in));
    std::vector<uint8_t> w(rb * static_cast<size_t>(n_out) * kExperts);
    for (uint8_t &b : w) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < w.size(); i += 110) w[i + 1] = 0x10;  // the FP16 scale: about 2^-11
    const size_t slots = static_cast<size_t>(T) * kTopK, x_rows = down ? slots : static_cast<size_t>(T);
    std::normal_distribution<float> normal(0.0f, 0.3f);
    std::vector<float> x(x_rows * static_cast<size_t>(n_in)), score(slots);
    for (float &v : x) v = normal(rng);
    for (float &v : score) v = normal(rng) + 1.0f;
    std::vector<int32_t> sel(slots);
    for (size_t t = 0; t < static_cast<size_t>(T); ++t) {  // expert 0 takes every token, 1 half, the others few
        sel[kTopK * t] = 0;
        sel[kTopK * t + 1] = t % 2 == 0 ? 1 : 2 + static_cast<int32_t>(rng() % 3);
        sel[kTopK * t + 2] = 5 + static_cast<int32_t>(rng() % 4);
    }
    std::vector<float> y[2];
    for (int k = 0; k < 2; ++k) {
        q4_dev_ops &be = k == 0 ? canon : fast;
        q4_launch l{};
        l.queue = q4_queue_compute;
        l.mode.fast = l.mode.any_fast = l.mode.prompt_fast = k == 1;
        std::vector<void *> mem;
        auto up = [&](const void *p, size_t n) {
            void *d = be.alloc(0, n, q4_mem::device);
            mem.push_back(d);
            be.copy(l, d, p, n);
            return d;
        };
        y[k].assign((down ? static_cast<size_t>(T) : slots) * static_cast<size_t>(n_out), 0.0f);
        q4a_nc a{};
        a.op = down ? q4_nc_moe_w2_accum : q4_nc_moe_w1_sqrelu;
        a.mode = k;
        a.T = T;
        a.top_k = kTopK;
        a.n_expert = kExperts;
        a.clamp_scale = 1e6f;
        a.w_d.data = static_cast<uint8_t *>(up(w.data(), w.size()));
        a.w_d.row_bytes = rb;
        a.w_d.expert_stride = rb * static_cast<size_t>(n_out);
        a.w_d.type = q4::T_IQ3_S;
        a.w_d.n_in = n_in;
        a.w_d.n_out = n_out;
        a.x = static_cast<float *>(up(x.data(), x.size() * 4));
        a.sel_idx = static_cast<int32_t *>(up(sel.data(), sel.size() * 4));
        a.scores = static_cast<float *>(up(score.data(), score.size() * 4));
        float *dy = static_cast<float *>(up(y[k].data(), y[k].size() * 4));
        a.out = dy;
        be.nc_ext(l, a);
        be.copy(l, y[k].data(), dy, y[k].size() * 4);
        be.sync(l);
        for (void *p : mem) be.release(0, p, q4_mem::device);
    }
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < y[0].size(); ++i) {
        const double d = static_cast<double>(y[1][i]) - static_cast<double>(y[0][i]);
        err += d * d;
        ref += static_cast<double>(y[0][i]) * static_cast<double>(y[0][i]);
    }
    const double rel = err / ref;
    std::printf("  %-4s n_in %4d n_out %4d T %3d: relative squared error %.2e\n", down ? "down" : "up", n_in, n_out, T, rel);
    // FP32 kernels differ by rounding only (below 1e-9): above it, the int8 kernel ran
    if (!(rel > 1e-9 && rel < 5e-4)) throw std::runtime_error("outside the int8 kernel's error range");
}

}  // namespace

int main() {
    try {
#if defined(_WIN32)
        _putenv_s("MAYA_NC_P4_IQ3_PREFILL", "1");
#else
        setenv("MAYA_NC_P4_IQ3_PREFILL", "1", 1);
#endif
        const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
        const auto devs = ops ? q4::probe_backend(ops) : std::vector<q4_dev_info>{};
        for (size_t d = 0; d < devs.size(); ++d) {
            if (devs[d].backend != "cuda" || devs[d].cc < 61 || devs[d].cc >= 70) continue;
            std::printf("%s\n", devs[d].name.c_str());
            q4::gpu_backend_options o{};
            o.devices = {static_cast<int>(d)};
            o.repeatable = true;
            auto canon = q4::open_backend(ops, o);
            o.repeatable = false;
            auto fast = q4::open_backend(ops, o);
            std::mt19937_64 rng(7);
            for (bool down : {false, true}) {
                run(*canon, *fast, 768, 200, 150, down, rng);
                run(*canon, *fast, 1024, 64, 33, down, rng);
                run(*canon, *fast, 2048, 1030, 9, down, rng);
            }
            std::printf("q4_test_nc_p4_i8: ALL PASSED\n");
            return 0;
        }
        std::printf("SKIP q4_test_nc_p4_i8: no Pascal GPU\n");
        return 77;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "q4_test_nc_p4_i8 FAIL: %s\n", e.what());
        return 1;
    }
}
