// sk_router_bench.hip.cpp — standalone microbench for the MoE router top-k kernels (no model needed).
//
// Builds against hy4_kernels.hip.h alone. Verifies k_router_topk_w64 is BIT-IDENTICAL to the
// k_router_topk_w32 reference on random logits (multiple T), then times both on the GPU that
// hipSetDevice picks. This is the pre-banked measurement for opt/gfx906-router-wave64: it runs on
// any single card (the 16 GB bank is fine) and needs no .strata weights.
//
// build (gfx906): hipcc --offload-arch=gfx906 -DSTRATA_HIP_GFX906=1 -std=c++17 -I<run-dir> sk_router_bench.hip.cpp -o sk_router_bench
// usage:          ./sk_router_bench [T1 T2 ...] [--iters N]     (default T = 1 8 64 512, iters = 200)
#include "hy4_kernels.hip.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <hip/hip_runtime.h>

using namespace hy4;

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "hip: %s @%d\n", hipGetErrorString(e_), __LINE__); exit(1); } } while (0)

static void bench_one(int T, int iters, const float* d_lg, const float* d_bias, int32_t* d_i32, float* d_f32) {
    std::vector<float> h((size_t)T * 512);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float)((i * 1103515245u + 12345u) % 997u) / 997.0f * 6.0f - 3.0f;  // deterministic pseudo-logits
    CK(hipMemcpy((void*)d_lg, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice));
    std::vector<float> bias(512);
    for (int i = 0; i < 512; ++i) bias[i] = (float)((i * 2654435761u) % 131u) / 131.0f;
    CK(hipMemcpy((void*)d_bias, bias.data(), 512 * sizeof(float), hipMemcpyHostToDevice));

    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float ms_w32 = 0.f, ms_w64 = 0.f;

    for (int rep = 0; rep < 2; ++rep) {  // rep 0: w32 reference (+ keep result), rep 1: w64 (+ compare)
        const bool w64 = rep == 1;
        if (!w64) CK(hipMemsetAsync(d_i32, 0, (size_t)T * 16 * sizeof(int32_t)));
        CK(hipMemsetAsync(d_f32, 0, (size_t)T * 16 * sizeof(float)));
        hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, (hipStream_t)0, d_lg, d_bias, d_i32, d_f32, 16, 2.5f, (const uint4*)nullptr, (uint4*)nullptr);  // rec stays null: rec writes dereference ex_layer (engine invariant: both or neither)
        CK(hipDeviceSynchronize());
        CK(hipEventRecord(e0));
        for (int it = 0; it < iters; ++it)
            hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, (hipStream_t)0, d_lg, d_bias, d_i32, d_f32, 16, 2.5f, (const uint4*)nullptr, (uint4*)nullptr);  // rec stays null: rec writes dereference ex_layer (engine invariant: both or neither)
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms_w32, e0, e1));
        std::vector<int32_t> idx_ref((size_t)T * 16);
        std::vector<float> w_ref((size_t)T * 16);
        CK(hipMemcpy(idx_ref.data(), d_i32, idx_ref.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        CK(hipMemcpy(w_ref.data(), d_f32, w_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (!w64) continue;

        CK(hipMemsetAsync(d_i32, 0xAA, (size_t)T * 16 * sizeof(int32_t)));
        CK(hipMemsetAsync(d_f32, 0xAA, (size_t)T * 16 * sizeof(float)));
        hipLaunchKernelGGL(k_router_topk_w64, dim3((T + 1) >> 1), dim3(64), 0, (hipStream_t)0, d_lg, d_bias, d_i32, d_f32, 16, 2.5f, T, (const uint4*)nullptr, (uint4*)nullptr);
        CK(hipDeviceSynchronize());
        std::vector<int32_t> idx((size_t)T * 16);
        std::vector<float> w((size_t)T * 16);
        CK(hipMemcpy(idx.data(), d_i32, idx.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        CK(hipMemcpy(w.data(), d_f32, w.size() * sizeof(float), hipMemcpyDeviceToHost));
        size_t bad_idx = 0, bad_w = 0;
        for (size_t i = 0; i < idx.size(); ++i) if (idx[i] != idx_ref[i]) ++bad_idx;
        for (size_t i = 0; i < w.size(); ++i) if (memcmp(&w[i], &w_ref[i], 4) != 0) ++bad_w;  // bit-identical, incl. -0.0 patterns
        CK(hipEventRecord(e0));
        for (int it = 0; it < iters; ++it)
            hipLaunchKernelGGL(k_router_topk_w64, dim3((T + 1) >> 1), dim3(64), 0, (hipStream_t)0, d_lg, d_bias, d_i32, d_f32, 16, 2.5f, T, (const uint4*)nullptr, (uint4*)nullptr);
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms_w64, e0, e1));
        printf("T=%-5d w32 %8.3fus/iter   w64 %8.3fus/iter   speedup %5.2fx   bit-identical: idx %s, w %s\n", T, ms_w32 * 1000.f / iters, ms_w64 * 1000.f / iters,
               ms_w32 / (ms_w64 > 0.f ? ms_w64 : 1e-6f), bad_idx == 0 ? "OK" : "DIFF", bad_w == 0 ? "OK" : "DIFF");
        if (bad_idx || bad_w) exit(2);
    }
    CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
}

int main(int argc, char** argv) {
    int ts[16], nt = 0, iters = 200;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (nt < 16) ts[nt++] = atoi(argv[i]);
    }
    if (!nt) { ts[0] = 1; ts[1] = 8; ts[2] = 64; ts[3] = 512; nt = 4; }
    float* d_lg; float* d_bias; int32_t* d_i32; float* d_f32;
    CK(hipMalloc((void**)&d_lg, (size_t)4096 * 512 * sizeof(float)));  // T <= 4096
    CK(hipMalloc((void**)&d_bias, 512 * sizeof(float)));
    CK(hipMalloc((void**)&d_i32, (size_t)4096 * 16 * sizeof(int32_t)));
    CK(hipMalloc((void**)&d_f32, (size_t)4096 * 16 * sizeof(float)));
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("router_topk microbench on %s (wave %d), %d iters\n", p.name, p.warpSize, iters);
    for (int i = 0; i < nt; ++i) if (ts[i] >= 1 && ts[i] <= 4096) bench_one(ts[i], iters, d_lg, d_bias, d_i32, d_f32);
    printf("done\n");
    return 0;
}
