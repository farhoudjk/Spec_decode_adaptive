// One expert layer whose weights are in RAM: CPU alone, GPU alone (copy the used experts, then compute), and both together.
// Test 2: sizes and weight format come from the loads file (gpt-oss-20b or Qwen3-30B-A3B). Weights are random, loads are recorded.
// Five ways: CPU alone, GPU alone, both (balanced split), both with a fixed token limit, both with a random choice of experts.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
using std::vector;
static const int ME = 128;                 // most experts per layer
static int D, FF, E, K; static ggml_type WT;  // token width, inner width, experts, experts per token, weight format
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAILED: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

struct Weights { ggml_context * ctx; ggml_backend_buffer_t buf; ggml_tensor * t[3]; };  // gate, up, down
static Weights make_weights(ggml_backend_buffer_type_t buft) {
    ggml_init_params p = {ggml_tensor_overhead() * 8, nullptr, true};
    Weights w; w.ctx = ggml_init(p);
    for (int m = 0; m < 3; m++) w.t[m] = ggml_new_tensor_3d(w.ctx, WT, m < 2 ? D : FF, m < 2 ? FF : D, E);
    w.buf = ggml_backend_alloc_ctx_tensors_from_buft(w.ctx, buft);
    CHECK(w.buf);
    ggml_backend_buffer_set_usage(w.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return w;
}
struct Side {
    ggml_backend_t be; ggml_gallocr_t ga; ggml_context * ctx = nullptr; ggml_cgraph * gf = nullptr;
    ggml_tensor *x, *rows, *ids, *out;
    vector<int32_t> vrows, vids;
    vector<uint8_t> mem = vector<uint8_t>(ggml_tensor_overhead() * 64 + ggml_graph_overhead());
    // tokens x (D x T) -> outputs of the pairs (token, expert) in vrows/vids
    void build(const Weights & w, int T) {
        const int P = vrows.size();
        ggml_init_params p = {mem.size(), mem.data(), true};
        if (ctx) ggml_free(ctx);
        ctx = ggml_init(p);
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T); rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P); ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, P);
        ggml_set_input(x); ggml_set_input(rows); ggml_set_input(ids);
        ggml_tensor * c = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x, rows), D, 1, P);
        ggml_tensor * g = ggml_silu(ctx, ggml_mul_mat_id(ctx, w.t[0], c, ids));
        ggml_tensor * u = ggml_mul_mat_id(ctx, w.t[1], c, ids);
        out = ggml_mul_mat_id(ctx, w.t[2], ggml_mul(ctx, u, g), ids);
        ggml_set_output(out);
        gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, out);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
    }
};
struct Bench {
    ggml_backend_t cpu, gpu; Side c, g;
    vector<Weights> plain, repack; Weights slot;
    bool has_repack = false, use_repack = false, own_thread = false; double launch = 0; int layers, cur = 0;
    ggml_backend_buffer_t hostbuf; float * host_x, * host_out; ggml_context * xctx; ggml_tensor * gx, * gout;  // tokens and CPU results on the GPU
    ggml_backend_buffer_t xbuf;
    vector<float> last;   // result of the last run, if asked for
    double run(const int * nc, const int * ng, bool keep) {
        int P = 0, pc = 0, pg = 0;
        for (int e = 0; e < E; e++) { pc += nc[e]; pg += ng[e]; }
        P = pc + pg; const int T = std::max(1, P / K);
        c.vrows.clear(); c.vids.clear(); g.vrows.clear(); g.vids.clear();
        const int L = cur; cur = (cur + 1) % layers;
        int k = 0;
        for (int e = 0; e < E; e++) for (int i = 0; i < nc[e] + ng[e]; i++, k++) {
            Side & s = i < nc[e] ? c : g; s.vrows.push_back(k % T); s.vids.push_back(e);
        }
        ggml_backend_synchronize(gpu);
        const double t0 = now();
        if (pc) { ggml_backend_tensor_get_async(gpu, gx, host_x, 0, size_t(T) * D * 4); ggml_backend_synchronize(gpu); }  // the CPU needs the tokens
        std::thread worker;
        auto start_gpu = [&]() {
            const double t1 = now(); const Weights & w = plain[L];
            for (int m = 0; m < 3; m++) for (int e = 0; e < E; e++) if (ng[e]) {   // neighbours in one copy, as llama.cpp does
                int f = e; while (f + 1 < E && ng[f + 1]) f++;
                const size_t sz = w.t[m]->nb[2];
                ggml_backend_tensor_set_async(gpu, slot.t[m], (const char *) w.t[m]->data + e * sz, e * sz, (f - e + 1) * sz); e = f;
            }
            g.build(slot, T);
            ggml_backend_tensor_copy_async(gpu, gpu, gx_view(T), g.x);
            ggml_backend_tensor_set_async(gpu, g.rows, g.vrows.data(), 0, pg * 4);
            ggml_backend_tensor_set_async(gpu, g.ids, g.vids.data(), 0, pg * 4);
            CHECK(ggml_backend_graph_compute_async(gpu, g.gf) == GGML_STATUS_SUCCESS);
            launch = now() - t1;
        };
        if (pg) { if (own_thread && pc) worker = std::thread(start_gpu); else start_gpu(); }
        if (pc) {
            c.build(use_repack ? repack[L] : plain[L], T);
            memcpy(c.x->data, host_x, size_t(T) * D * 4);
            memcpy(c.rows->data, c.vrows.data(), pc * 4); memcpy(c.ids->data, c.vids.data(), pc * 4);
            CHECK(ggml_backend_graph_compute(cpu, c.gf) == GGML_STATUS_SUCCESS);
            memcpy(host_out, c.out->data, size_t(pc) * D * 4);
            if (worker.joinable()) worker.join();
            ggml_backend_tensor_set_async(gpu, gout, host_out, 0, size_t(pc) * D * 4);
        }
        ggml_backend_synchronize(gpu);
        const double ms = now() - t0;
        if (keep) {   // pairs in order of expert, CPU part and GPU part put together
            vector<float> a(size_t(pc) * D), b(size_t(pg) * D);
            if (pc) memcpy(a.data(), host_out, a.size() * 4);
            if (pg) ggml_backend_tensor_get(g.out, b.data(), 0, b.size() * 4);
            last.clear(); size_t ia = 0, ib = 0;
            for (int e = 0; e < E; e++) {
                last.insert(last.end(), a.begin() + ia, a.begin() + ia + size_t(nc[e]) * D); ia += size_t(nc[e]) * D;
                last.insert(last.end(), b.begin() + ib, b.begin() + ib + size_t(ng[e]) * D); ib += size_t(ng[e]) * D;
            }
        }
        return ms;
    }
    ggml_context * vctx = nullptr; vector<uint8_t> vmem = vector<uint8_t>(ggml_tensor_overhead() * 4);
    ggml_tensor * gx_view(int T) {
        ggml_init_params p = {vmem.size(), vmem.data(), true}; if (vctx) ggml_free(vctx); vctx = ggml_init(p);
        ggml_tensor * v = ggml_view_2d(vctx, gx, D, T, gx->nb[1], 0); CHECK(ggml_backend_view_init(v) == GGML_STATUS_SUCCESS); return v;
    }
};
static const int NONE[ME] = {0};
static int sum(const int * a) { return std::accumulate(a, a + E, 0); }
static int used(const int * a) { return std::count_if(a, a + E, [](int v) { return v > 0; }); }
// least squares with 3 terms (1, experts, tokens); negative terms are dropped
static vector<double> fit(const vector<vector<double>> & X, const vector<double> & y) {
    vector<int> on = {0, 1, 2};
    while (true) {
        const int n = on.size(); vector<vector<double>> A(n, vector<double>(n + 1, 0));
        for (size_t r = 0; r < y.size(); r++) for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) A[i][j] += X[r][on[i]] * X[r][on[j]] / (y[r] * y[r]); A[i][n] += X[r][on[i]] / y[r]; }
        for (int i = 0; i < n; i++) { int p = i; for (int r = i; r < n; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r; std::swap(A[i], A[p]);
            for (int r = 0; r < n; r++) if (r != i) { double f = A[r][i] / A[i][i]; for (int k = i; k <= n; k++) A[r][k] -= f * A[i][k]; } }
        vector<double> b(3, 0); int worst = -1;
        for (int i = 0; i < n; i++) { b[on[i]] = A[i][n] / A[i][i]; if (b[on[i]] < 0 && (worst < 0 || b[on[i]] < b[on[worst]])) worst = i; }
        if (worst < 0 || n == 1) return b;
        on.erase(on.begin() + worst);
    }
}
int main(int argc, char ** argv) {
    CHECK(argc >= 3);
    const char * mode = argv[1]; const int layers = atoi(argv[2]); const int nt_max = argc > 3 ? atoi(argv[3]) : 1000;
    const bool fake = getenv("FAKE_GPU") != nullptr;   // only to test this program on a machine without a GPU
    ggml_backend_load_all();
    int hdr[8];   // width, inner width, experts, experts per token, format, settings, loads per setting, unused
    FILE * lf = fopen("loads.bin", "rb"); CHECK(lf); { char mg[4]; CHECK(fread(mg, 1, 4, lf) == 4 && !memcmp(mg, "LD02", 4) && fread(hdr, 4, 8, lf) == 8); }
    D = hdr[0]; FF = hdr[1]; E = hdr[2]; K = hdr[3]; WT = hdr[4] ? GGML_TYPE_Q4_K : GGML_TYPE_MXFP4; CHECK(E <= ME);
    printf("Layer: %d experts, %d per token, %d x %d, %s\n", E, K, D, FF, ggml_type_name(WT));
    Bench b; b.layers = layers;
    ggml_backend_dev_t gd = fake ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gd) { printf("No GPU found by the program.\n"); return 1; }
    ggml_backend_dev_t cd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    b.gpu = ggml_backend_dev_init(gd, nullptr); b.cpu = ggml_backend_dev_init(cd, nullptr); CHECK(b.gpu && b.cpu);
    printf("GPU: %s%s\n", ggml_backend_dev_description(gd), fake ? "  (PRETEND GPU, NUMBERS MEAN NOTHING)" : "");
    printf("CPU: %s, AVX512 %d, VNNI %d\n", ggml_backend_dev_description(cd), ggml_cpu_has_avx512(), ggml_cpu_has_avx512_vnni());
    ggml_backend_buffer_type_t pin = fake ? ggml_backend_cpu_buffer_type() : ggml_backend_dev_host_buffer_type(gd); CHECK(pin);
    b.c.be = b.cpu; b.g.be = b.gpu;
    b.c.ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type()); b.g.ga = ggml_gallocr_new(ggml_backend_dev_buffer_type(gd));
    std::mt19937 rng(7);
    // weights in RAM: random 4-bit codes, one scale byte per 32 values
    for (int l = 0; l < layers; l++) {
        Weights w = make_weights(pin);
        for (auto * t : w.t) { uint8_t * p = (uint8_t *) t->data; const size_t n = ggml_nbytes(t);
            if (WT == GGML_TYPE_Q4_K) { CHECK(n % 144 == 0); for (size_t i = 0; i < n; i += 144) { const float d = 1e-4f * (1 + (rng() & 3)); const ggml_fp16_t h[2] = {ggml_fp32_to_fp16(d), ggml_fp32_to_fp16(7.5f * d)}; memcpy(p + i, h, 4); for (int j = 4; j < 144; j += 4) { uint32_t r = rng(); memcpy(p + i + j, &r, 4); } } continue; }
            CHECK(n % 17 == 0);
            for (size_t i = 0; i < n; i += 17) { p[i] = 118 + (rng() & 3); for (int j = 0; j < 4; j++) { uint32_t r = rng(); memcpy(p + i + 1 + 4 * j, &r, 4); } } }
        b.plain.push_back(w);
    }
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cd), "ggml_backend_dev_get_extra_bufts");
    if (fn) for (ggml_backend_buffer_type_t * p = fn(cd); p && *p; p++) if (std::string(ggml_backend_buft_name(*p)).find("REPACK") != std::string::npos) {
        ggml_init_params q = {ggml_tensor_overhead() * 8, nullptr, true}; ggml_context * tc = ggml_init(q);
        Weights w = make_weights(*p);
        ggml_tensor * a = ggml_new_tensor_3d(tc, GGML_TYPE_F32, D, 1, 4), * i = ggml_new_tensor_2d(tc, GGML_TYPE_I32, 1, 4), * o = ggml_mul_mat_id(tc, w.t[0], a, i);
        b.has_repack = w.t[0]->extra && ggml_backend_dev_supports_op(cd, o);
        ggml_free(tc); ggml_backend_buffer_free(w.buf); ggml_free(w.ctx);
        if (b.has_repack) for (int l = 0; l < layers; l++) { Weights r = make_weights(*p); for (int m = 0; m < 3; m++) ggml_backend_tensor_set(r.t[m], b.plain[l].t[m]->data, 0, ggml_nbytes(r.t[m])); b.repack.push_back(r); }
        break;
    }
    b.slot = make_weights(ggml_backend_dev_buffer_type(gd));
    const int TM = 256, PM = K * TM, MAIN = 18;   // MAIN: 16 requests, 3 drafts
    { ggml_init_params p = {ggml_tensor_overhead() * 4, nullptr, true}; b.xctx = ggml_init(p);
      b.gx = ggml_new_tensor_2d(b.xctx, GGML_TYPE_F32, D, TM); b.gout = ggml_new_tensor_2d(b.xctx, GGML_TYPE_F32, D, PM);
      b.xbuf = ggml_backend_alloc_ctx_tensors_from_buft(b.xctx, ggml_backend_dev_buffer_type(gd)); CHECK(b.xbuf);
      b.hostbuf = ggml_backend_buft_alloc_buffer(pin, size_t(TM + PM + 8) * D * 4); CHECK(b.hostbuf);
      b.host_x = (float *) ggml_backend_buffer_get_base(b.hostbuf); b.host_out = b.host_x + size_t(TM) * D;
      vector<float> v(size_t(TM) * D); std::normal_distribution<float> nd; for (auto & f : v) f = nd(rng); ggml_backend_tensor_set(b.gx, v.data(), 0, v.size() * 4); }
    // reserve the largest graph on both sides, so that no run pays for memory allocation
    for (Side * s : {&b.c, &b.g}) { for (int i = 0; i < PM; i++) { s->vrows.push_back(i % TM); s->vids.push_back(i % E); } s->build(s == &b.g ? b.slot : b.plain[0], TM); }
    const double emb = (b.plain[0].t[0]->nb[2] + b.plain[0].t[1]->nb[2] + b.plain[0].t[2]->nb[2]) / 1e6;
    // copy speed
    { vector<double> v; for (int r = 0; r < 8; r++) { ggml_backend_synchronize(b.gpu); double t = now(); for (int m = 0; m < 3; m++) ggml_backend_tensor_set_async(b.gpu, b.slot.t[m], b.plain[r % layers].t[m]->data, 0, ggml_nbytes(b.slot.t[m])); ggml_backend_synchronize(b.gpu); v.push_back(now() - t); }
      std::sort(v.begin(), v.end()); printf("One expert: %.1f MB in 4-bit. Copy RAM -> GPU: %.1f GB/s, %.2f ms per expert\n", emb, E * emb / v[4], v[4] / E); }
    // loads
    struct Conf { int n, k; vector<vector<uint16_t>> r; }; vector<Conf> conf; const int per = hdr[6];
    for (int i = 0; i < hdr[5]; i++) { Conf q; CHECK(fread(&q.n, 4, 1, lf) == 1 && fread(&q.k, 4, 1, lf) == 1); q.r.assign(per, vector<uint16_t>(E)); for (auto & r : q.r) CHECK(fread(r.data(), 2, E, lf) == size_t(E)); conf.push_back(q); } fclose(lf);
    CHECK(conf.size() == 24 && conf[MAIN].n == 16 && conf[MAIN].k == 4);
    auto all = [&](const vector<uint16_t> & r, int * a) { for (int e = 0; e < E; e++) a[e] = r[e]; };
    const int NC = 60, NT = per - NC; int a[ME];
    // threads and weight format for the CPU: the fastest on calibration loads, then used everywhere
    vector<int> th; { const char * s = getenv("THREADS"); std::string q = s ? s : "4"; for (char * p = strtok(&q[0], " "); p; p = strtok(nullptr, " ")) th.push_back(atoi(p)); }
    double best = 1e9; int bt = 0; bool br = false;
    for (int t : th) for (int rp = 0; rp <= (b.has_repack ? 1 : 0); rp++) {
        ggml_backend_cpu_set_n_threads(b.cpu, t); if (fake) ggml_backend_cpu_set_n_threads(b.gpu, t);
        b.use_repack = rp; double s = 0; const int m = !strcmp(mode, "check") ? 6 : 24;
        for (int i = -4; i < m; i++) { all(conf[MAIN].r[NT + (i + 4) % NC], a); double v = b.run(a, NONE, false); if (i >= 0) s += v / m; }
        printf("CPU alone, 16 requests with 3 drafts, %2d threads, %s weights: %6.1f ms per layer\n", t, rp ? "repacked" : "plain   ", s);
        if (s < best) { best = s; bt = t; br = rp; }
    }
    ggml_backend_cpu_set_n_threads(b.cpu, bt); if (fake) ggml_backend_cpu_set_n_threads(b.gpu, bt); b.use_repack = br;
    printf("Chosen for all CPU work: %d threads, %s weights\n", bt, br ? "repacked" : "plain");
    if (!strcmp(mode, "check")) { all(conf[MAIN].r[NT], a); for (int i = 0; i < 5; i++) b.run(NONE, a, false); double s = 0; for (int i = 0; i < 6; i++) { all(conf[MAIN].r[NT + i], a); s += b.run(NONE, a, false) / 6; } printf("GPU alone (copy, then compute), same loads:                        %6.1f ms per layer\nMACHINE CHECK OK\n", s); return 0; }
    // calibration, on loads that the test does not use: time = c0 + c1 * experts + c2 * tokens
    vector<vector<double>> Xc, Xg; vector<double> yc, yg;
    for (int warm = 0; warm < 2; warm++) for (auto & q : conf) if (q.n * std::max(q.k, 1) <= 64) for (int i = 0; i < 20; i++) {
        all(q.r[NT + i % NC], a); int sub[ME]; const int keep = 1 + rng() % 4;     // also parts of a load, as in the split
        for (int e = 0; e < E; e++) sub[e] = int(rng() % 4) < keep ? a[e] : 0;
        if (!sum(sub)) continue;
        double tc = b.run(sub, NONE, false), tg = b.run(NONE, sub, false);
        if (warm) { vector<double> x = {1, double(used(sub)), double(sum(sub))}; Xc.push_back(x); yc.push_back(tc); Xg.push_back(x); yg.push_back(tg); }
    }
    const vector<double> fc = fit(Xc, yc), fg = fit(Xg, yg);
    printf("CPU time  = %.2f ms + %.3f per expert + %.4f per token\nGPU time  = %.2f ms + %.3f per expert + %.4f per token (copy included)\n", fc[0], fc[1], fc[2], fg[0], fg[1], fg[2]);
    if (fc[2] > fg[2]) printf("The bus (copy) beats the taxi (CPU) from about %.1f tokens per expert\n", std::max(0.0, (fg[1] - fc[1]) / (fc[2] - fg[2])));
    // rule 0: least used experts go to the CPU, border where both sides end together (our split)
    // rule 1: experts with few tokens go to the CPU, always the same limit: the number of tokens from which a copy is cheaper
    // rule 2: as rule 0, but the experts for the CPU are picked at random
    const double limit = fc[2] > fg[2] ? (fg[1] - fc[1]) / (fc[2] - fg[2]) : 1e9;
    auto split = [&](const int * tot, int * nc, int * ng, int rule = 0) {
        int o[ME]; std::iota(o, o + E, 0); if (rule == 2) std::shuffle(o, o + E, rng);
        std::stable_sort(o, o + E, [&](int x, int y) { return rule == 2 ? (tot[x] > 0) < (tot[y] > 0) : tot[x] < tot[y]; });
        int z = E - used(tot), u = used(tot), P = sum(tot), bi = 0, s = 0; double bv = 1e18;
        for (int i = 0; i <= u; i++) { if (i) s += tot[o[z + i - 1]];
            double v = std::max(i ? fc[0] + fc[1] * i + fc[2] * s : 0, i < u ? fg[0] + fg[1] * (u - i) + fg[2] * (P - s) : 0); if (v < bv) { bv = v; bi = i; } }
        if (rule == 1) for (bi = 0; bi < u && tot[o[z + bi]] <= limit; bi++) {}
        for (int e = 0; e < E; e++) nc[e] = 0, ng[e] = tot[e];
        for (int i = 0; i < bi; i++) { nc[o[z + i]] = tot[o[z + i]]; ng[o[z + i]] = 0; }
        return bv;
    };
    // start the GPU part directly or from its own thread: the faster one on calibration loads
    { double v[2] = {0, 0}, la = 0; const int m = 40;
      for (int i = -4; i < m; i++) for (int w = 0; w < 2; w++) { all(conf[MAIN].r[NT + (i + 4) % NC], a); int nc[ME], ng[ME]; split(a, nc, ng); b.own_thread = w; double x = b.run(nc, ng, false); if (i >= 0) { v[w] += x / m; if (!w) { la += b.launch / m; } } }
      b.own_thread = v[1] < v[0]; printf("Both together, GPU started directly %.1f ms (starting takes %.1f ms), from its own thread %.1f ms -> %s\n", v[0], la, v[1], b.own_thread ? "own thread" : "directly"); }
    // all ways must give the same result
    double err = 0; for (int i = 0; i < 6; i++) { all(conf[i * 4].r[NT + i], a); int nc[ME], ng[ME]; split(a, nc, ng); const int L = b.cur;
        b.run(a, NONE, true); vector<float> r = b.last; for (int way = 0; way < 2; way++) { b.cur = L; b.run(way ? nc : NONE, way ? ng : a, true); double d = 0, s = 0; CHECK(r.size() == b.last.size()); for (size_t j = 0; j < r.size(); j++) { d += pow(double(r[j]) - b.last[j], 2); s += double(r[j]) * r[j]; } err = std::max(err, sqrt(d / s)); } b.cur = 0; }
    printf("Largest difference between the results of the three ways: %.3f%%\n", 100 * err); CHECK(err < 0.03);
    FILE * f = fopen("results.csv", "w"); CHECK(f); fprintf(f, "requests,size,sample,cpu_ms,gpu_ms,balanced_ms,limit_ms,random_ms,predicted_ms,experts,balanced_on_cpu,limit_on_cpu,random_on_cpu,tokens,balanced_tokens_on_cpu\n");
    const int n = std::min(NT, nt_max);
    printf("\nms per layer, mean of %d loads\nrequests drafts |  CPU alone  GPU alone |  balanced  fixed limit  random choice | balanced against: best alone, limit, random\n", n);
    for (auto & q : conf) {
        double m[5] = {0};
        for (int i = 0; i < n; i++) {
            all(q.r[i], a); double t[5], pred = 0; int oc[3], tc = 0;
            for (int j = 0; j < 5; j++) { const int w = (i + j) % 5;
                if (w == 0) t[0] = b.run(a, NONE, false); else if (w == 1) t[1] = b.run(NONE, a, false);
                else { int nc[ME], ng[ME]; const double t0 = now(); const double v = split(a, nc, ng, w - 2); const double dec = now() - t0; t[w] = dec + b.run(nc, ng, false); oc[w - 2] = used(nc); if (w == 2) { pred = v; tc = sum(nc); } } }
            for (int w = 0; w < 5; w++) m[w] += t[w] / n;
            fprintf(f, "%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d,%d,%d\n", q.n, q.k, i, t[0], t[1], t[2], t[3], t[4], pred, used(a), oc[0], oc[1], oc[2], sum(a), tc);
        }
        printf("%8d %6d | %10.2f %10.2f | %9.2f %12.2f %14.2f | %+17.0f%% %+5.0f%% %+6.0f%%\n", q.n, std::max(0, q.k - 1), m[0], m[1], m[2], m[3], m[4], 100 * (std::min(m[0], m[1]) / m[2] - 1), 100 * (m[3] / m[2] - 1), 100 * (m[4] / m[2] - 1));
        fflush(stdout); fflush(f);
    }
    fclose(f); return 0;
}
