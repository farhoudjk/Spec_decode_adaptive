// Time to run missing gpt-oss experts (4-bit MXFP4) on the CPU with llama.cpp's ggml kernels.
// One call = one MoE layer: x experts, t tokens each: up + gate (2880x2880), SwiGLU, down (2880x2880), all 4-bit.
// Every repeat uses other experts from a pool, so weights come from memory, not from cache.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <string>
#include <cstring>

static const int D = 2880;

int main(int argc, char ** argv) {
    const int threads = atoi(argv[1]);
    const bool repack = atoi(argv[2]) != 0;
    const int pool = argc > 3 ? atoi(argv[3]) : 128;  // experts per tensor
    ggml_cpu_init();
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, threads);
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    if (repack) {
        auto dev = ggml_backend_get_device(be);
        auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        auto list = get ? get(dev) : nullptr;
        if (list && list[0]) { while (list[1]) ++list; buft = list[0]; }  // last one = generic repack
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 64, nullptr, true };
    ggml_context * wc = ggml_init(ip);
    ggml_tensor * W[3];
    std::vector<std::vector<uint8_t>> raw(3);
    std::mt19937 rng(0);
    std::normal_distribution<float> nd(0, 0.02f);
    std::vector<float> f((size_t) D * D);
    for (int i = 0; i < 3; i++) W[i] = ggml_new_tensor_3d(wc, GGML_TYPE_MXFP4, D, D, pool);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
    const size_t one = ggml_row_size(GGML_TYPE_MXFP4, D) * D;
    std::vector<std::vector<float>> ref(3);
    for (int i = 0; i < 3; i++) {
        raw[i].resize(one * pool);
        for (auto & v : f) v = nd(rng);
        ggml_quantize_chunk(GGML_TYPE_MXFP4, f.data(), raw[i].data(), 0, D, D, nullptr);
        ref[i].resize((size_t) D * D);
        ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(raw[i].data(), ref[i].data(), (int64_t) D * D);
        for (int e = 1; e < pool; e++) memcpy(raw[i].data() + e * one, raw[i].data(), one);
        ggml_backend_tensor_set(W[i], raw[i].data(), 0, raw[i].size());
        raw[i].clear(); raw[i].shrink_to_fit();
    }
    fprintf(stderr, "buffer %s, %.1f MB per expert, threads %d\n", ggml_backend_buft_name(buft), 3 * one / 1e6, threads);
    std::vector<int> order(pool);
    for (int i = 0; i < pool; i++) order[i] = i;
    printf("[");
    bool first = true;
    for (int x : {1, 2, 4, 8, 16, 32, 64}) for (int t : {1, 2, 4, 8, 16, 32}) {
        if (x > pool || x * t > 1024) continue;
        const int m = x * t;
        std::vector<uint8_t> mem(ggml_tensor_overhead() * 64 + ggml_graph_overhead());
        ggml_init_params gp = { mem.size(), mem.data(), true };
        ggml_context * c = ggml_init(gp);
        ggml_tensor * in = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, 1, m);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, m);
        ggml_tensor * gate = ggml_mul_mat_id(c, W[0], in, ids), * up = ggml_mul_mat_id(c, W[1], in, ids);
        ggml_tensor * act = ggml_swiglu_oai(c, gate, up, 1.702f, 7.0f);
        ggml_tensor * out = ggml_mul_mat_id(c, W[2], act, ids);
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_build_forward_expand(g, out);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> xin((size_t) D * m);
        std::normal_distribution<float> n1(0, 1);
        for (auto & v : xin) v = n1(rng);
        ggml_backend_tensor_set(in, xin.data(), 0, xin.size() * 4);
        std::vector<double> ms;
        const int reps = 24;
        for (int r = 0; r < reps; r++) {
            std::shuffle(order.begin(), order.end(), rng);
            std::vector<int32_t> id(m);
            for (int k = 0; k < m; k++) id[k] = order[k % x];
            ggml_backend_tensor_set(ids, id.data(), 0, m * 4);
            auto a = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, g);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        double err = 0;
        if (x == 1 && t == 1) {  // against plain float arithmetic on the dequantized weights
            std::vector<float> y(D), h(D), z(D);
            ggml_backend_tensor_get(out, y.data(), 0, D * 4);
            for (int i = 0; i < D; i++) {
                double p = 0, q = 0;
                for (int j = 0; j < D; j++) { p += ref[0][(size_t) i * D + j] * xin[j]; q += ref[1][(size_t) i * D + j] * xin[j]; }
                p = std::min(p, 7.0); q = std::max(-7.0, std::min(q, 7.0));
                h[i] = p / (1 + std::exp(-1.702 * p)) * (q + 1);
            }
            double num = 0, den = 0;
            for (int i = 0; i < D; i++) { double s = 0; for (int j = 0; j < D; j++) s += ref[2][(size_t) i * D + j] * h[j]; num += (s - y[i]) * (s - y[i]); den += s * s; }
            err = std::sqrt(num / den);
        }
        std::vector<double> u(ms.begin() + 4, ms.end()); std::sort(u.begin(), u.end());
        printf("%s{\"x\": %d, \"t\": %d, \"ms\": %.4f, \"p90\": %.4f, \"err\": %.4f}", first ? "" : ",\n", x, t, u[u.size() / 2], u[u.size() * 9 / 10], err);
        first = false; fflush(stdout);
        ggml_backend_buffer_free(b); ggml_free(c);
    }
    printf("]\n");
    ggml_backend_buffer_free(wb);
}
