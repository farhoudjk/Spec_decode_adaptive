#!/usr/bin/env bash
# CPU + GPU test for experts in RAM. One file, no model download, no data leaves the machine.
#   bash cpu_gpu_test.sh check    machine check only
#   bash cpu_gpu_test.sh          machine check, then the test
# Everything goes to ~/cpu_gpu_test. Send back result.txt and split_results.csv from there.
set -euo pipefail
MODE="${1:-full}"; DIR="$HOME/cpu_gpu_test"; mkdir -p "$DIR"; cd "$DIR"
exec > >(tee result.txt) 2>&1
export PATH="$PATH:/usr/local/cuda/bin"
FAKE="${FAKE_GPU:-}"
echo "== Machine =="; date
grep -m1 "model name" /proc/cpuinfo | sed 's/.*: /CPU: /'
CORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l); VCPU=$(nproc); [ "$CORES" -le "$VCPU" ] || CORES=$VCPU
RAM=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "Real cores: $CORES, vCPUs: $VCPU, free RAM: ${RAM} GB, free disk: $(df -BG --output=avail . | tail -1 | tr -d ' ')"
if [ -z "$FAKE" ]; then
  command -v nvidia-smi >/dev/null || { echo "STOP: nvidia-smi not found, so the GPU driver is not installed."; exit 1; }
  nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.width.max --format=csv
fi
MISSING=""
for t in git cmake g++ python3; do command -v $t >/dev/null || MISSING="$MISSING $t"; done
[ -n "$FAKE" ] || command -v nvcc >/dev/null || MISSING="$MISSING nvcc"
if [ -n "$MISSING" ]; then
  echo "STOP: missing tools:$MISSING"
  echo "For git, cmake, g++, python3:  sudo apt-get update && sudo apt-get install -y git cmake g++ python3"
  echo "nvcc comes with the CUDA toolkit. Send me this output before you install it."; exit 1
fi
cmake --version | head -1; g++ --version | head -1; [ -n "$FAKE" ] || nvcc --version | grep release
[ "$RAM" -ge 6 ] || { echo "STOP: needs at least 6 GB of free RAM."; exit 1; }
LAYERS=2; [ "$RAM" -lt 12 ] || LAYERS=4

echo; echo "== Building (a few minutes) =="
if [ ! -d llama.cpp/.git ]; then git init -q llama.cpp; git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp; fi
git -C llama.cpp fetch -q --depth 1 origin tag b13729 --no-tags; git -C llama.cpp checkout -q b13729
[ "$(git -C llama.cpp rev-parse --short=7 HEAD)" = a730967 ] || { echo "STOP: wrong engine version"; exit 1; }
cat > split_bench.cpp <<'EOF_CPP'
// One expert layer whose weights are in RAM: CPU alone, GPU alone (copy the used experts, then compute), and both together.
// Weights: 32 experts of gpt-oss-20b's size in its 4-bit format (random values). Loads: recorded from gpt-oss-20b.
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
static const int D = 2880, E = 32;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAILED: %s (line %d)\n", #x, __LINE__); exit(1); } } while (0)

struct Weights { ggml_context * ctx; ggml_backend_buffer_t buf; ggml_tensor * t[3]; };  // gate, up, down
static Weights make_weights(ggml_backend_buffer_type_t buft) {
    ggml_init_params p = {ggml_tensor_overhead() * 8, nullptr, true};
    Weights w; w.ctx = ggml_init(p);
    for (auto & t : w.t) t = ggml_new_tensor_3d(w.ctx, GGML_TYPE_MXFP4, D, D, E);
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
struct Sample { int cpu[E], gpu[E]; };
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
        P = pc + pg; const int T = std::max(1, P / 4);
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
static const int NONE[E] = {0};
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
        for (auto * t : w.t) { uint8_t * p = (uint8_t *) t->data; const size_t n = ggml_nbytes(t); CHECK(n % 17 == 0);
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
    const int TM = 128, PM = 4 * TM;
    { ggml_init_params p = {ggml_tensor_overhead() * 4, nullptr, true}; b.xctx = ggml_init(p);
      b.gx = ggml_new_tensor_2d(b.xctx, GGML_TYPE_F32, D, TM); b.gout = ggml_new_tensor_2d(b.xctx, GGML_TYPE_F32, D, PM);
      b.xbuf = ggml_backend_alloc_ctx_tensors_from_buft(b.xctx, ggml_backend_dev_buffer_type(gd)); CHECK(b.xbuf);
      b.hostbuf = ggml_backend_buft_alloc_buffer(pin, size_t(TM + PM + 8) * D * 4); CHECK(b.hostbuf);
      b.host_x = (float *) ggml_backend_buffer_get_base(b.hostbuf); b.host_out = b.host_x + size_t(TM) * D;
      vector<float> v(size_t(TM) * D); std::normal_distribution<float> nd; for (auto & f : v) f = nd(rng); ggml_backend_tensor_set(b.gx, v.data(), 0, v.size() * 4); }
    // reserve the largest graph on both sides, so that no run pays for memory allocation
    for (Side * s : {&b.c, &b.g}) { for (int i = 0; i < PM; i++) { s->vrows.push_back(i % TM); s->vids.push_back(i % E); } s->build(s == &b.g ? b.slot : b.plain[0], TM); }
    const double emb = 3.0 * b.plain[0].t[0]->nb[2] / 1e6;
    // copy speed
    { vector<double> v; for (int r = 0; r < 8; r++) { ggml_backend_synchronize(b.gpu); double t = now(); for (int m = 0; m < 3; m++) ggml_backend_tensor_set_async(b.gpu, b.slot.t[m], b.plain[r % layers].t[m]->data, 0, ggml_nbytes(b.slot.t[m])); ggml_backend_synchronize(b.gpu); v.push_back(now() - t); }
      std::sort(v.begin(), v.end()); printf("One expert: %.1f MB in 4-bit. Copy RAM -> GPU: %.1f GB/s, %.2f ms per expert\n", emb, E * emb / v[4], v[4] / E); }
    // loads
    struct Conf { int n, k; vector<vector<uint8_t>> r; }; vector<Conf> conf; int per = 0;
    { FILE * f = fopen("loads.bin", "rb"); CHECK(f); char mg[4]; int nc; CHECK(fread(mg, 1, 4, f) == 4 && !memcmp(mg, "LOAD", 4) && fread(&nc, 4, 1, f) == 1 && fread(&per, 4, 1, f) == 1);
      for (int i = 0; i < nc; i++) { Conf q; CHECK(fread(&q.n, 4, 1, f) == 1 && fread(&q.k, 4, 1, f) == 1); q.r.assign(per, vector<uint8_t>(2 * E)); for (auto & r : q.r) CHECK(fread(r.data(), 1, 2 * E, f) == size_t(2 * E)); conf.push_back(q); } fclose(f); }
    auto all = [&](const vector<uint8_t> & r, int * a) { for (int e = 0; e < E; e++) a[e] = r[e]; };
    const int NC = 60, NT = per - NC; int a[E];
    // threads and weight format for the CPU: the fastest on calibration loads, then used everywhere
    vector<int> th; { const char * s = getenv("THREADS"); std::string q = s ? s : "4"; for (char * p = strtok(&q[0], " "); p; p = strtok(nullptr, " ")) th.push_back(atoi(p)); }
    double best = 1e9; int bt = 0; bool br = false;
    for (int t : th) for (int rp = 0; rp <= (b.has_repack ? 1 : 0); rp++) {
        ggml_backend_cpu_set_n_threads(b.cpu, t); if (fake) ggml_backend_cpu_set_n_threads(b.gpu, t);
        b.use_repack = rp; double s = 0; const int m = !strcmp(mode, "check") ? 6 : 24;
        for (int i = -4; i < m; i++) { all(conf[10].r[NT + (i + 4) % NC], a); double v = b.run(a, NONE, false); if (i >= 0) s += v / m; }
        printf("CPU alone, 16 requests with 3 drafts, %2d threads, %s weights: %6.1f ms per layer\n", t, rp ? "repacked" : "plain   ", s);
        if (s < best) { best = s; bt = t; br = rp; }
    }
    ggml_backend_cpu_set_n_threads(b.cpu, bt); if (fake) ggml_backend_cpu_set_n_threads(b.gpu, bt); b.use_repack = br;
    printf("Chosen for all CPU work: %d threads, %s weights\n", bt, br ? "repacked" : "plain");
    if (!strcmp(mode, "check")) { all(conf[10].r[NT], a); for (int i = 0; i < 5; i++) b.run(NONE, a, false); double s = 0; for (int i = 0; i < 6; i++) { all(conf[10].r[NT + i], a); s += b.run(NONE, a, false) / 6; } printf("GPU alone (copy, then compute), same loads:                        %6.1f ms per layer\nMACHINE CHECK OK\n", s); return 0; }
    // calibration, on loads that the test does not use: time = c0 + c1 * experts + c2 * tokens
    vector<vector<double>> Xc, Xg; vector<double> yc, yg;
    for (int warm = 0; warm < 2; warm++) for (auto & q : conf) for (int i = 0; i < 20; i++) {
        all(q.r[NT + i % NC], a); int sub[E]; const int keep = 1 + rng() % 4;     // also parts of a load, as in the split
        for (int e = 0; e < E; e++) sub[e] = int(rng() % 4) < keep ? a[e] : 0;
        if (!sum(sub)) continue;
        double tc = b.run(sub, NONE, false), tg = b.run(NONE, sub, false);
        if (warm) { vector<double> x = {1, double(used(sub)), double(sum(sub))}; Xc.push_back(x); yc.push_back(tc); Xg.push_back(x); yg.push_back(tg); }
    }
    const vector<double> fc = fit(Xc, yc), fg = fit(Xg, yg);
    printf("CPU time  = %.2f ms + %.3f per expert + %.4f per token\nGPU time  = %.2f ms + %.3f per expert + %.4f per token (copy included)\n", fc[0], fc[1], fc[2], fg[0], fg[1], fg[2]);
    if (fc[2] > fg[2]) printf("The bus (copy) beats the taxi (CPU) from about %.1f tokens per expert\n", std::max(0.0, (fg[1] - fc[1]) / (fc[2] - fg[2])));
    auto split = [&](const int * tot, int * nc, int * ng) {     // least used experts go to the CPU, border where both should end together
        int o[E]; std::iota(o, o + E, 0); std::sort(o, o + E, [&](int x, int y) { return tot[x] < tot[y]; });
        int z = E - used(tot), u = used(tot), P = sum(tot), bi = 0, s = 0; double bv = 1e18;
        for (int i = 0; i <= u; i++) { if (i) s += tot[o[z + i - 1]];
            double v = std::max(i ? fc[0] + fc[1] * i + fc[2] * s : 0, i < u ? fg[0] + fg[1] * (u - i) + fg[2] * (P - s) : 0); if (v < bv) { bv = v; bi = i; } }
        for (int e = 0; e < E; e++) nc[e] = 0, ng[e] = tot[e];
        for (int i = 0; i < bi; i++) { nc[o[z + i]] = tot[o[z + i]]; ng[o[z + i]] = 0; }
        return bv;
    };
    // start the GPU part directly or from its own thread: the faster one on calibration loads
    { double v[2] = {0, 0}, la = 0; const int m = 40;
      for (int i = -4; i < m; i++) for (int w = 0; w < 2; w++) { all(conf[10].r[NT + (i + 4) % NC], a); int nc[E], ng[E]; split(a, nc, ng); b.own_thread = w; double x = b.run(nc, ng, false); if (i >= 0) { v[w] += x / m; if (!w) { la += b.launch / m; } } }
      b.own_thread = v[1] < v[0]; printf("Both together, GPU started directly %.1f ms (starting takes %.1f ms), from its own thread %.1f ms -> %s\n", v[0], la, v[1], b.own_thread ? "own thread" : "directly"); }
    // all ways must give the same result
    double err = 0; for (int i = 0; i < 6; i++) { all(conf[i * 2].r[NT + i], a); int nc[E], ng[E]; split(a, nc, ng); const int L = b.cur;
        b.run(a, NONE, true); vector<float> r = b.last; for (int way = 0; way < 2; way++) { b.cur = L; b.run(way ? nc : NONE, way ? ng : a, true); double d = 0, s = 0; CHECK(r.size() == b.last.size()); for (size_t j = 0; j < r.size(); j++) { d += pow(double(r[j]) - b.last[j], 2); s += double(r[j]) * r[j]; } err = std::max(err, sqrt(d / s)); } b.cur = 0; }
    printf("Largest difference between the results of the three ways: %.3f%%\n", 100 * err); CHECK(err < 0.03);
    FILE * f = fopen("split_results.csv", "w"); CHECK(f); fprintf(f, "requests,size,sample,cpu_ms,gpu_ms,both_ms,two_requests_ms,predicted_both_ms,experts,experts_on_cpu,tokens,tokens_on_cpu\n");
    printf("\nms per layer (mean of up to %d real loads)\nrequests drafts |  CPU alone  GPU alone | both together  gain [95%% interval]        | 2 requests on CPU | experts on CPU\n", NT);
    const char * verdict = nullptr; char vb[200];
    for (auto & q : conf) {
        const int n = std::min(NT, nt_max); vector<vector<double>> t(5, vector<double>(n)); double ec = 0, eu = 0;
        for (int i = 0; i < n; i++) {
            all(q.r[i], a); int nc[E], ng[E], lo[E], hi[E]; double t0 = now(); t[4][i] = split(a, nc, ng); const double dec = now() - t0;
            for (int e = 0; e < E; e++) { lo[e] = q.r[i][E + e]; hi[e] = a[e] - lo[e]; }
            ec += used(nc); eu += used(a);
            for (int j = 0; j < 4; j++) { int w = (i + j) % 4; if (w == 0) t[0][i] = b.run(a, NONE, false); else if (w == 1) t[1][i] = b.run(NONE, a, false); else if (w == 2) t[2][i] = dec + b.run(nc, ng, false); else t[3][i] = q.n > 2 ? b.run(lo, hi, false) : 0; }
            fprintf(f, "%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%d\n", q.n, q.k, i, t[0][i], t[1][i], t[2][i], t[3][i], t[4][i], used(a), used(nc), sum(a), sum(nc));
        }
        double m[4]; for (int w = 0; w < 4; w++) m[w] = std::accumulate(t[w].begin(), t[w].end(), 0.0) / n;
        const int bw = m[0] < m[1] ? 0 : 1; const double gain = m[bw] / m[2] - 1; vector<double> bs(2000);
        for (auto & v : bs) { double x = 0, y = 0; for (int i = 0; i < n; i++) { int j = rng() % n; x += t[bw][j]; y += t[2][j]; } v = x / y - 1; } std::sort(bs.begin(), bs.end());
        char two[16]; if (q.n > 2) snprintf(two, 16, "%9.1f", m[3]); else snprintf(two, 16, "        -");
        printf("%8d %6d | %10.1f %10.1f | %13.1f %+5.0f%% [%+.0f%%, %+.0f%%]%*s | %s         | %.0f of %.0f\n", q.n, std::max(0, q.k - 1), m[0], m[1], m[2], 100 * gain, 100 * bs[50], 100 * bs[1949], 6, "", two, ec / n, eu / n);
        fflush(stdout);
        if (q.n == 16 && q.k == 4) { verdict = gain >= 0.25 ? "PASS" : "FAIL"; snprintf(vb, 200, "Rule fixed before the run: with 16 requests and 3 drafts, both together is at least 25%% faster\nthan the better of CPU alone and GPU alone. Result: %+.0f%% -> %s", 100 * gain, verdict); }
    }
    fclose(f); printf("\n%s\n", vb); return 0;
}
EOF_CPP
cat > CMakeLists.txt <<'EOF_CM'
cmake_minimum_required(VERSION 3.18)
project(split_bench C CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(${GGML_DIR} ggml)
add_executable(split_bench split_bench.cpp)
target_link_libraries(split_bench PRIVATE ggml)
EOF_CM
python3 -I -c 'import sys,base64,zlib; open("loads.bin","wb").write(zlib.decompress(base64.b64decode(sys.stdin.read())))' <<'EOF_B64'
eNqsvW2SLTmOJUYAdL83Il5mVXXXyEY2GmkD2sSY6afMtP/dyIkvAnQ6eV9mZ1dX5YsT736400ng
4ODg//3//tf/86uU8n9DKdd/+j/5D3D/0QZPP4DwP/AZDvl1YPKzBe7fBh4/0DMOk38bf2uFT/8B
f1vY4/B0IR+udMbh4QPD7NZN8PG+6u9MPvcch9tdhIfr94TDw/UxdI0/LIjdgll8uekn3eG3FT9Z
cc84wPphWuEAz99j8slhuWph9YvP+OP1hc/wvByenvxnHKZ3ZLJeP7iL+eVhj99eDDa7IqzvV1nv
ODBZXbB8/Jb44/MFm+cTHj8RbD4xPD7PT7+0wOHhQj/93vPiA1itikccynSz/Rh/vj3wIQ5Py+JD
PG/n09u9wmH+reAzHDbLAj5YNouAAbY4rB+dLf4X3jLh0w0ZYLLlzvHnKMN+b4eX8nxWbXF4DIr8
rZf4018qz5szbHf2ybLZn9XTCw6/hcP6fWb4OpiGssMfHkzYxFmPGQA8RuULHCbxwfQUgsX+B0+x
2QYHWK/sHR4v5uMOsMIfg72P8eE0Xj2u8HhwPb3TFp/uifAxDvPjFT7DYf33tvjfTj+ewxrYhD3T
BwxWke0DDouT7BP8KSx5Om6XG/zvrR14jK7mW8UMXyS4exygLIOrLb6JoHf4ZMOH1bO2SM3heWta
4OCn/HNWt6UuHqMV2OLzAx4e1th6eUJZR/XP+NOJBJ/gsLpbH+BzQunh0IbVU/yX89/HQ/kj/Lba
l8TVMw7Lz7rBdyHtMw6wzupX+G1J7JYULJ+hp1NrgQOsXmmHQ3kO8+ADPF4QWBMBq5jgKfCGLQ4r
zmixbmGbTMBDFj7g8JyHQfkAn9yZx6QH1rzt7eZ88GeYhSLjlYHNXRsuFvwevmTEtjjcdyt4fhru
D//jIoBP8HWQB1t8jM5gzZ5s9tXlcfmMw/zGw4f4f0X8mX99RTNPcHjmTbc4lPWRvcFhzUxu8X1Y
vcYX+cRH+JSpgrJmsmDCET1+vR0+D2rgt/FlLrbCYfNhYPthh9/fxKuwCNAA1ocSrIoDf4f/ftju
tvh/EYM/nmrwOQ7PJPlH+OT5gt/EYRk7rPFPE+1N1elvXcI9GbLG4cYpPxNwq3rYNKNf47/NNa4f
mwXn8oj/7oJ7wOEv3gtYsXKwxX+H69isnXV5f4s/PSM7fBpHLWn/z0qSt58847BhYmDL1EwfFygf
4jlCXHKvW3HGfNeBfRV5+2jC5xnJY5gCC/Z5VWzf4dtcboHD32ThxmL5gruAHWu0lSmtOKpPdsdl
UgDzo26Fw5KIhh0Ou0roBp9GZfA5/nf5457Tw5oXAvhAM7aoFi7wv1j5npYhYLXF7shr2DBFsM6C
NwX5Jf7wUMBn+O3xgufTZcdrzdf9Cv+Lf+1GTj0f7yv87/HPvyEV/Py0+s1VDAvFyR4H2OT2S/y3
uDZYavkedvkdPnm+1gksrMW7j+TkAw4zKvljHJZCsz3+9EDBb+B/V7+x4OPLDncN5/KZhA+lx7DO
bGY4LCn/PX67UlDWG+Rur1rttLCiM+ds6RaHzWvD/r3/HgcO64LhGv+78dPDkQyf4k9il9vFesBh
zWLDDr9tK8/XfhcIP+9Ma3wq+12Xp2D3vWdPMaw3vbhSYK3wBlhEdk/8++Zpe6RadvhnN2mLz5O7
D/G/xx58xpMtcViR0x/g9/NiQeg/yEvhufpWNtHFrE4BH+GwPNBhi//d9fM7pcYFxf5bmv9HDeQi
VFzjf5M/eg5qPsHnkcTv4asYcYevqriwx//qvgVLlmRFk8CDFBa24rpN1Qxgs8h2ZdNPu86WtcKV
+g3mddhHKVzZ4b9Zad6dn2uRzxSHNdO6w/+r4t99U9kz/le1J9MIH9an314htTrAVwosWErXnvDV
gQof4I96+s/+DJu+uD3+9xSMM1oHfheHdaftDodPivOr2wUfKAJ2vOI6X97iM05qlVLBBwvWDvkV
vtLFQdnjGxUD7HEou+L6pjj/N/P3pHJeHG+wicF+48B6jgi3b7JThJaHkti25DnXTv4e/htR01Jr
vBcrAfxXEHerhON+0MFy+16+zQ6fJxjwAf5pn/6zDnG60yxVwNuevGWXCTxKuWAVO+8y7M2+9Ig/
fLVnoRl8JHooi1QQPgmEPj9VnpObhVa7bBpWfq9+/SRVhy3+2/0usBUP/qaeD5bilj2+Cq3hc3wi
J12IWLbt6LDJ2OAjEvPz6vZsn4TNPgtlQ3A8+Bh82Hr50YYMG3HjDv+bxMtDN3L5HJ9FJ7OHCPaK
lU1jPCwVdsu4elemvWki1y0GO6nXb5Sw/rpmalUBhHX9c/qp/mr8ue7h3+F/d/38pU17FUD8xf61
JWsCn4m4/5r+vxTk/8VnOgthixd/HX95HP/KDtdfwfAn/ByHzIfh3KjkGU/kHj4ESzs83F6M74t7
HONP82rFjjzjMOIQrhPs8L4QcXqy7fDxC+VPiPABbhcV+hkDt5u/wjNZAHBPuZf4HQGYV3CnOMSb
Me5aH+D2FXH4vjBcgjk+/JT/J36tHT4/lDDcnh3uT7X/0vieKxxvNzp/2x2e/owP8cYOf4hZcbZT
DfjzEhvO3wc85JaQNpa7AniKz55uuCm4lzj006CMG+sWx3BncHJq7fD+U3jouNzhMDtM+OB6Skki
3lcolvszucfjBuVXGId3XeA5IsH+reAzvD9SePuKn+AAMNU4YFcBLvF8OW73Fff4rEhx1w4/4+M+
lxIP3OOzVAFw3qV9xyehSHqfHV5uCV18U/wID1sJ3J6bDZ53l7tEYIdnehSGuBu2+K0dZDh6d3jK
mII711119IwPS/G246xx18lO8kzc4pCebVio8+b4w4l4/RE/xdNTNWnw2+CTVgYcQuclPkSI8Vvi
RzhEbQHcJcw7PC0sgFm3yhKHcRcbaKwdHgPs2761wwGgrJiZHW672DzSwfIBPiQkAPAolprgcFc8
Qc4X1vh4CAHOylg7POTVOG1becJhWANjm88OT9E8zMQdG3y4kLiQhE1xOx/HvzRGkA+4W7M9yEJ3
eMxCx4gGPsP1kMXnhbnDU6Z9z093OM5eGGcnxxwPG9lwYxE+wR/tWDBEng/4zVhyOLI/wYdcB2KM
uMNvzxqO8eUaHyO1WxFug+OsMh9+uMPvezI+LLJnHOa9xQif4TikW2OissNvuw3khGONw5Ou17bt
NT6JKWKaU3b4bI/GMs3CVjhAeku43bxHHG7bSLae2+GzgG3y2Z9xmJgDxgrlDp9QDfjg1TLBx0wf
H9vHnnDAZ9kfbHF88HnGIdF9wifxcT7wPsDhHrPBPUOe48/54Wc4zHJJHGWiz/gYleJEybLCJ5qE
uGfAZ/gsH4ur/Bn3ywQTXqZ8gOeMCsK6+hQfTvXZw7vDc6aD96/8jMNd3gDxX3f4jNW7kV5LHKeb
1PwYnOH6dC0s+9c43BkKmFGYD/hMngAAU+LkCb/VZyDkOxt8Hh9MtN9TfFpVCnvMDr9FVvjYtv+A
38KaIS/e4JNedMiR5RKPTyLgTEeyxsu8VAkzEmWKw6QgBw912mccH3a3Pd53dFw0sj7ic01pJDvW
+ISUx0nes8Pv+wuUOekw4HCj2MPHGtjnOZ4iA3zQqT/is9oA3AYZLPB7rp+Tpx1+O1/w6dh4xDOr
CLM2qGd8sgZg7tE5xWE4Dm/xygb374BPOukNfmu5SXThHp8S7UkmsMPDIoU7xf8BrkEFllW9a4Gr
TgAe60dL/G7FhbfC5QqflIaHUtEOlyW5qn8t8CFNARj4ih1+l3bDeLivcHjwugP91Dt8WmsPW/cO
vzFhYa+DT/ChUvBU/9nhM4tWwAel94Df9A1T06xHHOG58Rx2ONwiVZgQeM/4qMDCW5F0jU82R5zl
v094fgpxHvMt8Bm1hFMZ6RzPQQKMUd4enyV1phTCz/GJQgznzeN3HKeMP5RP8ZtAEO4aoBWOz4U+
3OOYWpRwrvV5xB+rm759bnB8bHrBxA494WWoZE+si1f4tM44ZksLHCYqhaHHd4ljVJVNU6Q1nsLL
udxqjY+pTShYwSc43BbxIv+545gy8Jtgd4vfS1N3tniN5++JN8Zkh8OjPuAzHJ+6AnTh7HB4GhOB
j2OAEl7mCiOY7YF3HJwTvGuEoO8ZjziOSfxwwu7wCbE9k4g843mjxnmNdoXn8gAM+/0nONyOklG/
ssanWjqYbRkTHCYcJ8xMhB/wkSmHW81oh8sCmZVnYY/DhFzKZP0an1udwbjhPeNw4wBiclF2eN6N
4NZouMNzbpKeDfwMBxiq+nAvD67wu85zTFjXuD0U8DyKa4FjDlJvHRs7/G5HDKngscMHeRTey2Y7
PJ7LN5YWdvjfrX8/dWtiFFh9jMNt+X+EzxoUYB6wjDjc6tpTfnPBj5bZTgvTLpUpPttnYTh/V3hU
2t9OXNjhMOtWw6z1XuEzfhDKo9T5AZ9dJLiXyWb4QPMHuhBnhsoP+CRFhgW/niLKuUgGh5LHAx43
BHxsQl/iA6+OZRp4PuKzgxGfMt8ZPhFip3u/wW8qBJSosHyKQ2KF4WlsxQMO84YoXNVfbnnFeItv
dbZHfO3QjPgBDvhUkfMmsSU+hFQ4uepr/KE2N236uOEwKo3gnjSs8bEWMgZca7z8vf6d+I3gSau3
wOE+cPKWrazwaXEH7gLgBd4vD5bFlPZHfFicONOw7PCZVB3Lk4lXwHORBGYOPEv8ruK8t619gP8t
/c99xAPgxPv1Ace5JMW/7Q6frFac1Vd3OMTn+mlM7hRP0fzE6W+FQ4GxsDqpHi1wLE86CJh1+OBs
SEvXaeDcCuAZH6uQsFTKT3GcN1fCQ850w58O+qXm2XB8ljXDvHHkLjuGsZVl0kO0wu89D7Pt7xnH
2XmMI8P3iEMq1sCk6rjCcU5wh8h+jd+iAhw0RmscJxtRTjLW+HQvh9v2vcIBxt1l0uTyiMPkit0W
zwL/m/2P5V4Ius3cWeNYHv2F4vs+4PegFu/J+gKXKPKez+KHOM7O8LC97/ExOZ/p0p7xodAIk7xn
iSNMI9r01Zd4edQ4+XG3wuFpMM3oFfGM31vc4N4Z84T/1+iHs0zy1tu/wMf9/Lbb7fDBHwQfsmxY
n3k4O1ZzCfYRB3yegAEf4KVMq4qAU4OQKR5IDZgwg2sc7j4Y+GSBBfOul3tWialSssEBsjLlFvY8
4/dsMTcn7PBZZQ03nb14q03AgwEWwA4fCgFPorslnhYozrs6nnCAecumN95t8DGoRSwLBcAUT0nc
dFDOAsf7e8CscvOEA4xb1LDcN/itNp0O29/A/yr/edurcOq38ohPVXm4UBNNlyCkej/ODHbmONwK
03m26g5/ksPjxH/hGe/UxkPt9hFv/1JjYozp+9UylBmecb0ZJO9KaZ8MhPsDjiFXycJ4VKpqh9s7
VP9kUV+xwyGV+ChcO4p/esavf0nxjf44xC073NcZQmLnh36hOd5eMUQ01Ku3/pCtcSx6U9rPyc9a
iBqgFc4vVu2u1Dv1sMb1pxhXo68v+ARPK5kswc8E3zOO3awLokwA+7GzxHWvlajGjxdMd26N30ui
JE8FIexxyNcl33KCD3C5r5Ae7d5qu8PvEVm1j1t55W/wTnehLTOr72Cmw+a4P2QDc95Qgj0Oob8I
EktvIecOxwqDXEGfNF19a7yvZhCRFdjz9SmuZoV1ohHAssdToEehtErxIz7jvTGYbKOAQfy1wYkv
MU3siWR97XDEGPbYT4IEY4VD5HfDxSF+RmCL3xvq/cTCsE094minyPWSVO6zNnd42CAoW83Yr69x
8GM1tqRaCyXADq9PPINc9brD+V9tZVTwq5s2rR0+887E9tr1Exzk4vTqLFAm6Td4p8mxeqSAo+Lo
AYfweCdZq16eHe5Jpi9y2VRpcHt8wvtJpLtK7SsWyh6Pt6BOrv0Wz32OmKg3KHWL99qarhL9uqNi
8REHjBWaKPlG2OP2lA/9+r48djhvB7XHovWu2FvjPT6KWVH+tRVOo7Vr1+gg7HH08wDH8ggfmDs8
lBWx14kg/2eB1/iMp90e9Yuu8R4V1pKvT7hcKzw1w2hlXYMEujXLTPD7DbODt8aLtcAlKg9Fs5pf
dodj+iN1A1+6Xag7DvZbEK4L2Mfb4ym4jmpb1KN6g8PQq46+acsuvcXliKeQK1MKejY4hd8MZ7V/
7x1eCUbmAWKDyw7PZRlKOgsE37gecX0MvV0DQ4kdeqfGAif1oxh9L+3Gb3DKgUnoG5HPvsM1HrbH
Ouo+3WhlgYN/FN2nKLUH4w6PMR6lVBPSqfeEk98ouK2q/uw+4w9297WHDjs80Xy61v3Ix49wimEU
xZyV9rgey3eCVbPDHd5DFKDo/O3p3w4Pz6j8O3UJJX2C90J5NctAgNlUnAmetCzYqSGEe5fVHHeh
jEWVGIUHOzxGqLqnR50i7HGy/cEy1EEtssYRXXA6KbpcYdoGh/F01CiVUr11hXsrKXqbU9pg1nhP
xCgmqXS3733CdX3XiToC+yPyjOPEDR84uws84QKH7kiCQSyKELP3RxwCm4hBmg092tvhQehFedVV
L3M/4qGTamiSRAp/9RmHSFJpPhotBjc4pCgOaswuiocOz3iO5Wuwr6kTHdsEBxz86hCTi8oGB1dJ
QIzWjCEsOxxDWGrGd70GEg6QRzxq/XA00cAdbrdFf1pzXaOH6094jsb8CynRbWfEMz5K6yj8Llob
zgJPYlOl+OnWRviM262AoLrqcm8sH+BZzUa9YEH3ETY3HG7TOCQyRIr1/hVuu4M+G3gX163w8CcK
t7vSXbUwx2HoM6OwyEYZzATvv1IzK1xGJc0cl41dUh2aqvV2uKyLW8dSTf5PSxwx54c4MDYbPBcB
qPNjeOOJ7niq1Fqy3o9H2OJ+Z9EDsqhT2+Fh8Dw5t373q1/hddb0Jp+U9rgW9izSo7tD0RovvkFB
duoDSnnCIw4UH5PaiZNELzzjdkkxcCV+iXCPW5h/M0wiz5oWOBiR4OkSJvX8Dpc1Qv3WENyu7xLv
obERY5hGCOzwu7Bei+JQ4SMcfZn0NKuEAGODk9+VELDfDsZnvBenuvYay0g1LnCog6DDnxz8CI8c
cea8PsGhRwc9WykpzdriZfgd7zOAnmMucBq6Dqrt9bl0OccthMAkD4/J8g73QLLEnNZ/Z4f7hlyj
SoYGCdAjDj2vhphtaqkYdni/lHFaGY463kccUkcvJ8cYKy1bnHKQUWPdssAeB9tDQ54ZP+wG14tT
M7E0pB0bHEa3DdIvHe78E97nLEAX6qCm+mlOwxyX3PammuxR9gb3ZCKk5/z1MFtmPeGZAqlJdEIf
4BBrSdC17THOWOF+sEC01dRrRbjFcTBVQxqMOjc4BKq/OwZG+f4aN2awRok0ZZe4Ne4HpT0vMPJT
S9yoUSwDsebUwxr3SkT8jphimw2uVZ1ImAy+xWucRI8wmbpoS2WNV6N5KYWEFM67ZxyiHp/cu74X
PzZ40GL4YwUpANvgJi4w2wmtWAAOs4SecN8gB2NEsCaHNR4Iil7t7XnnFg/sIuRAqUM7nPcHgthz
k6ZO7vBQpYW0RfXwZIGjnAWVpgMad3jghmowHckE6AJH8O0Qy2C1LtHLGo9aWyqBHIGhd/YBJ4Bk
UQKYGpZgh/eIrM6m5tQtTsYhdp1G6q7Y4ZLeJ1kZJnJ5jYOtYkj9OVYqKTs8dbYj5vZJGDrfZ/iY
H4Kd+hBJ30cc7IRT104aJ7hu8OlcZM0woI7Nz484hq1U2Zab/mWOQ1jSkXdGV4uu8VRhqrZPyP52
U6vfcQz17JwfeR/CErc7hLnqiSXKnHd4/6g1iAYrwM1La4J7gGyhtjwvkLXwTzjcaBQTetO043fE
Oy0y6pMh51gLHKCGl5+MOtjhlkgYWY+552CNw8SjElV38AmeYvpQ1wvP7BKPlgFIuWiyx+vQGkQm
8QAYBS5TnHIzSCz2M1Gzw03WTbf2HN9rl7iTYkHW75Ip+BQXhW/JbieQcr4nnEJfQFRqW6C7w03b
4jaVAFkYs8NrdnjGkaHe4VHT1Dixu4/7BicYAuJBGbDE75bMvdcQqBe7nvCZXhJigW2Dk4piOy+d
E9sdDoPJoZREMXlerfBZR62tcaxhv37AU0ceenJhKlnY4eS7PJUuMAj1tg0+anBpeC53eIhloto7
xns7vH87TF6bOP6NJ1z+zbeVOt7jNV4Hns6y0voRjrcRIyHIwyC7esD10QCg+8xf7I/OM45GZ93n
ZFbv3lngRaUQ6L+S541vcMydrpH2JPCndIXXMh8X0jIu37Yf8Ro1ldkgD5W7WOLDPUaNjgZ6bI1j
J/IxC1U/wyms0tySEvVXz3iJrC6a1BjHjW6Kp10Z+xaPo2XuA46D24ocD5CG1axwyecTSxxdinGH
96oW9cBotNHY4P109yOV0oO2xGlGGijfTx/gmuFoYo25dxn2uFwiRBy39W7VvMRjHd5innanb5LJ
KT74VFASJt99LGZ4dtzqaUe15G+Fk+QyFOXmQ5/SEvdyChpXB7cZpiu822GDp/N4Mzp6xuPFBcBM
sYea3xMe6kPBHgzlmISyxavTsZT2V3JqZ42nj0lVH9eZneMDjqNdRpenSrPqGocwHSJM3bZDFnZ4
EOhAknpAD3CX+EBVYZjwOPqXP+FYaqTSbn1Faxy8QfCm3e/v+4wPwq7aN1n6BKeuTOiXKZ9xS9zr
W9nTrXNWGxyylXYae964rx3eX7LGsRqu/N/hMHjBAPZ3BMCyxzuzGk5JHHvQnvCkZ4Cga4RoW/GM
49COBL1ohuUD3OuQkKxNIU3QWOD6qhCOi+R3vcPTeWyGBPVGcO5wT3Jc30NQbjaIUxwQcxkz+vvQ
Dq+g9Mh9frsozDY4FsyOxUPCscPDJq98yKTBdIVDbq7y/hiKVtcL3FWalB5mGH18djiEHhvMExt2
+HUvEXtb5d14c4HDYPdA5MLIj/AeJCOUoUMJP8DRu8kgjwjq0fUSD9b+4Pk8jH0tKzz6olNM7nCY
4DbFx/7e7LhZt3gM56RSNubtOzzrY4li4WqPQ54NaYKa2D++xENBvPrDQXcXsCfcohrK8waCXnqD
m0QIUi+VV7+3eBKiUy7PU++/e8JvA4YCQQKIexxygchVN5BmmT7joUEE7w2htMM9laqxVAah226N
lxJd0cFVErExYIlDj2uy00qvni3xHgcOaRbWxFw+4P1j1mRtiDcP1jmuJHDfLWg0Ktzgg7t4TSqn
fo0WuDiUBC8gGA7ANR6kZFqoAspOw2tck1RIHj8wJFvPOOahEK5oMpuUDd5+9JZD8Yhx3svcXw4/
Mpe4MbPvnq6eXaWJuMM5zz+hu6qAaS7QtNtr3GUhh7z+0dKmPsB0h4dbWcE6DWr7kKXYf29xPl1e
fZc7VX0aeJ8nXDortGOoXp8Owhxv5KxhiRc87cAkwBpSBbtta/zkLA1qF/h2brrduR1OgN1TjXqH
+iHarbLD5QVPEcdeyyvoCwPtvsL5eurhrHEK1iO4nW1w7k7lq9Pva4WYAK9wWVhnCT16h19weQCW
OMPgfMipkidrFNriFfSK6J5P1Y4q/Aj32j6ySA2RtZUQ+tx3OMkO8aLRG0lFyhtcFVpIemCzvRDw
m0nX9QZ/t1SpfSKCwdZN9p4dztX1bq4ii1XWzfW5jx1+6M7mUBca8ZO3w9tPKyjNi2IcBJ4nwR6X
f45+UU9Zbq/2p2OLE8dEKKtMlzRSVwHvcP7n3f7wjkfnO0VLCxzNTyYqXt7K0ojZ1BK3jjaz+qrd
6+L6nwN2OGlqX5N1LYJoJPWrLnD9TG/7UL6uDoqus884Ve8TV4kHcwdtzSJ+gMuOpNrkw69udf5z
jRsv1x7tU17/iITBDudNSX7wtuV4vnMKtcKvvd2brVynREb+wrHDnVdvTwRqcaBRj9ST1RUuiyS0
FKq1Jp3+d5f46bbvh9RkyNk3squ/wil0Z9mPgOPFQ7nuNW7XV2G52e/oN7jGD/lO2d/+DZZs0Q6X
Gwov/mHf2s/EpCzwax2++0K8Hu4DQrjZvugal9QokEqHFLjbHw4wKnOBexwHorInibRq0v+t8Lcd
EbLJ0jnIa9Y4WaqCLvMHub/SqrjD/bHmDem0LI+SSmOBk2q9+YuBFqu76gl3uO3v6hd58rmI2alh
hWM3ReotGkhWATh3eOXFSdbjocL0w+mfHc63hivc5E3r6PwEV1DXeIvngKSubjY5XeFHO/ytIUb7
YOfozsKb5hqnWBut5vApzROkHZwr3MqL2NVCKGEar47XDid/IK3ozdafTt3ucC2JyyWpSu5ZnmLR
2hIP2hSUYJE/9Znin2dc4lk731GjOxTVA2zx6iXmUxh/kHQfXXS0wVF5IQoMPelfQ75SSxxbShQJ
kerWy29Jvde4D52GM+Ts4pF5cBvAGrdkuC2JlzxSR/Yo2OGyGb0lGJW/McQPK7z3Zr0sRDos3j16
M+cCl1Tm1ZcT+cFSaIu362KMprzoUdLglh0un/Et0kaIPOGrt1k940dv1TKPD7RuI+AAaY2DhgQc
2VU+FOPFPXb4i6kMCp5AtbtTcsK+xvnf30psUmpWv94Lt/iVAB6WJ72HzmR5kzVerV2K+THoClv5
Ie5wD+BAi9LyfJNcslp2OGplEYUiPNz3G6lLYJc4uhpcXAFqMIyALR7yQzpsl36bb/IeP6K5eu8M
vlYGX+hjh7dvBC6UUaOXtk+rXmyH94ZwIRPb8uJ9+0A+fHc4ld4nzmluex99Tznl1vi1Q5NQ3ISQ
h2UeapO9xHkRHF2hRuCKQZXxrnFUpty6BbVwoLoh2uJKZ10P+as+5u8LnPQgqt7eghCO3brDNaQU
kkzf8jiz08QSj51gxZaLMl7lqFtczCI5GOJQF3v7FGrf2wp/97wm1OhJsp7rXXa4p6i8KF9GdBwh
utvgRkWeXVZ6tK2aBueCOU4mR6kxxXuB3eUdXiStls448L6zitZEscFRFaoXlfIK1QnjF7e4CQSC
YIop/vbcKD+5xNtLK9FirXK836ModrY49f4eW2qc4sMhv7nDq6wPAAtKvF54qPJijQvHi2CX8jTT
1n7nl3gNs+bZZxn1eH5DLF8+4n13lLEHXe171OK05TNeQyUcLNkUi4Wj2/c/411lGbqNSb22Tgl+
1/ip1Vgh9MC9fk3zucbRO6MlL1T3d7UuKh/heKB57aTJySgRzhK3OCbqQ055Ys9gNb/AnZ9NjI3b
Pm5w0Ca3wzar1u18dpXeDrcL8Q6UMp1xBM8Gr9oVRO5vAXyxzLRqh/v3ecdcsbZM94TyCQ4qZmv9
JYd36x1dgLrB+SEPry83OvLHSxx8WyJlqnqITnWHH/xEe257xMaDykHKGg/rApTbskBbH7Y1TkfJ
1ZjTOh45csAd/oZwZTBUZHXL3OHaoyh+RJyfi9KHugBuiddi1vyHS3you0/RDod2psPr1pL70jah
PW6VoJaqEAFakQ0h6nWfcDNaM69rbNwoouU6W9wtpq3RrJErLpilusOrKOOOYFV9hIHduMMtCbrq
bBCeZowTq5a4F+Q8vjaLWFnrG1y+22F2dcwzdHrUYp9nnFfn6QWFYY/VIGuBXy/5MnuY4u0ZRn3V
D/B2HV7WI8NkTU2zZ9e4bgTvtD/yFYbY5fCIU38i0fniWtXpn3fZJW4vKK9+cqW5ZK+KHV7ZJzJ0
andxwLnFwYVKIms2uVU9j+7fs8Ddzw7cqoiazCNMbVviqHq8s/d9I/qwCimUrXDvpOJOw0OUqpUG
ie8CbxU86vHgefMqXOPA9W20xezmiLpT4g4n9SoB5mpAaIUwIGGHhwNJhCZwdsW/56DPOHa7Jem2
sC4bEq3CDndtikXJaEk5p6qww82Y3ol2b7hq1AuWPS66JghdIUdRrYeOXlnhp0WWZJyC5thgGoc1
rlvctY5TnvxOIvwF/nf1S1wcwzTu1E1bXqy8WOOdhYAX3+aXaL9tBtkODy1RGtG1v3IaYUI7vFvJ
apm8hSTk8tnXDu+bE5lW7rpRrFzi9/4Ab1ye5ycY/FqAl/kaN1F0cNRFoU1b5f0jvPZOdRC32lY1
UdvNHW5kxNFF5kwRRtfiNc4hkFWmzuCVSeB9Qs946f05h3vtgfU3n+VDvFNqHh5e//XuNO8jrvEs
L7Bq4vUKHh/ucGH35aFCXfFNMkF9fNYK5+RI9Nz8D5lrhhVeNrjEpqiXpKhYSrZHMKn7Avettfot
hh4i1rLHr0wELJE3oQqU3gK2xtum/PJ2r+JutfrHc4ebuvhVw+AETC71G9zMfYWf4u3p8GmBxxZX
g0KjNkzQo3sPbHHzGWAy7bReIREGa3V7hQ/d8DZotcoSp9ceh67y5kP56L4hHDGscVd11iNI2ph3
Z6Zoh/Pj/JJImI48ntaEsyu8Qte52uPFYhNV7O3wfoFZTaGboikcsGzx9qfTRkZUsEkhYKffBufv
QFUdS4Aj6tidsMPvbh52yta2v5UtLrI8lVkEoS6ESGOFA1p0SPfApWmXNngYpgRyfUkbLaGPW1jh
pwTVdI6N+1rwXuNwQG8TkWPR2y34dNvgFh/rTvKS/BAHs4UV/pJHEd/l/vn2uF6KyvkJaK2bwtyz
DZ7ksSQ8G91WzQ6XWp63RLTVgsmH4xF/QTGFBur6iM61tMP7aV56it34oiNYVa9xUJaby7Uo/wrR
pn2Nh1YHhAOhB6Wyz65x6oOhgCO6zlJLG/gGZxaS+o0Omiilatb4EcRUXJi8glvZHwH6nX/G7R52
tQ+IpjKEXSscELrPABF3fFjXvlQXNnjfIiTE0atudbcdHiSK1YJL0KtEPT9b4yXx04exY0kBvsDf
YSc/fVg5+Mpd4WIsUr1ZDrQ6iuiSkSVetC0GTpE1H7dGqzVe+5QgUFUU9UnLUPa4xrZKy0Jxtx9+
UnZ4b9SuUm8VyQlhrB8vcdQ2HWPmLOat1eeXrnDgXVX6ETixJSUdfGzWEtf5DPSGvqt0015xDFrh
V0NamFIDuj+azWDd494XeIDbFrNiIyknH/HG58ABeczyAVba2uKFk2lT9NRgeqkVrh3O6amJjNoa
6+63qnve4PJkkMhTmKmm0sPsPd62txe/+pkkRWfYHp9x6AZtwrUQuPmkRN9rvH096YhIM9E1ZuL/
2eBvbyui0lmWbvW1xuWla5jMA7bhF10lS9xaiQ+Vy4DUN8L4tzUuF0VqVHHCAQj5hjtc+8pI1skR
PEbOrj5c4RrgmqgH3dzZ+6/XuOczJHIv0vms3n60we3LHBoParpSo+HMDpegRlfmi2/We/ARfMZf
fDPISs1OtFS9ThvcbWE1MvDpa69o/vGMFyssd42DKHs7a7nCUTlKAC1OV+stc4v/Jc4ChIrdWgxj
70mrL6/xGt19zbePf3KYTnGJe3+FJUmurwVM/RcPuIuRVBDlNT2SWt0OR9d3v3TSN+ruBtbguMRl
HzwttDeDiP6+WxyTpFpLFFqhhC0OJU3zbQzHCa5v0Uh3gb/yKAWyqsupla0dDkYuY2vxrMGrSisH
Gzx409ERoktp0dnjoGpy6pNPZWeqNgFpjfPaPHWbrsFj3B7xHW7T7cGKdcKpW9/jDld1sMazUuoi
n/djZg7PuMkaSOO6122+9hpH7LeIvyS3rJG1SGzxq5QBoZImqb7Yr8nt3+Cn9zi+Os2PfZvd4d0t
D1SMC5KagwQbWxx9YpM2Sorczswqd3gfadwWxcv0gYj9qFjiWpZmJwTyaILTPTQjiBVuW3KVDaoa
PVDSiNlnvEJFn42A3a/UxibvcIDksyD3qWpk8LIKyTNufYXVeEp6DzYha1zFNdVCOdcF+PG7xvXT
gbFVxQpuZydeljjanCFOFIoKijr9tcHJ2/hMKxm+qkjNljgiqpm71KqomytKs9gGN4tBWV2cptZg
tFN3eHU+9yjODqOZzgLs8DDp64W9wV9Kj/2EWOB8Gtbgsy+dwV4eWuMEpmEkX5b6yKvlxRrX0CA6
LvPzDTYCdYeLLJJD86MMxo3cvrLDVZhSSe4mWYUtGVg94lBtOpyUePjnRlkBbHElskSmwcyY9ZzV
fmwscPMy1L544soE9emFO9yL22JQoV1NpXbftzXeZQV6yEuQ3BrX89zEB7woNx4GXJszxCm7/BpH
1zOQ2WaGURdH3eG6iXY2+7AjoyjlssZDhMUb0lsbJV+jj/ADjvpsyJlO1BNOk62ucXXa1+J+9SPH
CdoNfhQyKoE0sOxRKd/qNa66RHyH1ULoQ4Bwh4uDjggsfVwIkFm873FAH8rC3ZigLYuWJm5w0g4x
GREObvap8e65wzkVt71C9oZL2wZJ97TCVYx6hpDsMHKLCm5x29I1U3uZVCPSvSu85vk8Lu6B6KKG
BQb/yT4dORqOwYAThAAvG/iOE6LjqA+hWND1wqMteLcULLfZZODOtxg8Mm8zhJMHYTCLDr6QwarQ
Cn2YZoKnl+vOsNHCTCMHDObZaYBLqDFhzGzT7FIM2Tzc7Pejlx36qPvw+cN1HpxtYwkQS59cEy22
IN6Xbog4uMhCN+X1sDkMronL5ObxDdDnNMSxYDCZJQA3W0TIsw2i8Rv2NwfMpqODVbTdYAhjm3KV
vmQcb/cRwGfSQVCXQxg9mb33higdbmMeycyCqa+rpOodhoD5aQyDeWmaSg/5hoZnCHEQFUC4LMnv
GbKzXiSTIF5L+5iUvcPTnpFna/orRPNKTOslTEeD0Ym32zxCmPIb/OghPRdp7aCr8sLMtTBEEMtt
EEfcD6Bf+T74CCdbBcCw45a4I8Wuv6BcTJcMStomhgXVRcLun5yHekB8EvvmRWk3TcOOIdz+YfBc
2j77thx643CYIjyYvOMw0CqeNUhpcHjcwCGeFoOdPdiUvL57plMCyjhBL9lKa5siwP1yDXO8xl1E
N8Bo4o3jLYc8Hy4/gz6qGAP3DbdpglCGKdu9QJ8vMPkHx+n0izCPHrovb03jqsx0oMAwwxaGxxl9
8hIkz/W888HgWZKDD/Axw73ZuwyG1hgGKM9mdfTpFdh9aEvW+0VbcshL1w8j30x8qcH9rsE4oyzc
N+jjv3D07+4HZNylEeKgD4Bx7lGIDcYjOA49dJ9s77gt45UKJ8jwNuHv9oFbyTUdwgSOMCRVt04a
LXjLfa9JZ1O0BIB0ImnTVRjYM5y58T2GUeuAcVoe3UeeA0yiiOB4rH3v4yyLtNHltweMg1Mhhmc0
fOkhQA+O5GmAAtz2/37czvYw0zqGMwhuk9ogzZQdn+U+sBQg9o/lKcph/m46/22zpHhjh28L4zGq
zcgaeEEQbdwizORBj+OgVQoHMKY0pcvu46aXp4GDjyopw7QpTH9tNoSxz5agwe0aghEyjB86bonQ
xzwMY2S0BfN2Bk+uDuSnGYbwF4axsIDjgDCIM6fQh6diGW913hT7xNJeWqEC4xSksN9BgdshCuFw
NYkZTsL1+L73swAwXgsIO8sYCgLklUjhiEDPfW/7YzweYZiqFEaLyGcnuH3/NCQJc+ZaACl+vJyq
5qcO8grEAvHR9jAcMnc2hK7DuFxZZP3WQcFbvlYSvwDeWROnGqWTP/SipocHhiED/cmkYWIgDJ8e
hknckCkFhDDl5v609LoO5rwiT+eUu4/jOZvPQohm635Hu9YSUiIOt/lmweOLbqcZ9TH0OIzjTDFa
P69LZNhhyG/H2Vn5mcB8UmN4dslXAdx2UA+O9UiCNKwSyu1+h4x0mMnpqwDG096sD3FIOIZ5UT1k
6QNqIaWHw4l63xF9twYIQTOVCe8S2BC4zx4HhPuVDpsV5OgVS851eqsnQGpWz+dOOL0I7/m53Y/Q
azXMJ4MCebigBOBDdhkPkBSphEuH/mEhnSIQZRsFhs0t7d468x6GETfx9J+t3oADhgk0+WEeHBOH
MQLQp8aERwVTnNTZnWEH9mgJII0mMNLa+RMYAhe4PcmIFvgh3FZn0HGOJ09PXrouFvog0oiXyWkY
ijWWemAITNO+CRP+MyUfYSfEEsZw3VdMoD/N2gbjUTFwpCl0hGEslM+sDiQblNToheOAzLQFW+ri
/rDDIxqj6JFWHs4vGDxCJgEE5gH3kGhIgB4P3NK7EG0NHJB/IpWm9mGDQ6pwC2PjcBSIyfeYKI5v
FT8YxmlR8XNiPIVwRj97rIGIUG5BNsxYNLg/iJ7Ah4r9cNDe5z+FkwVLIt56Mge3lANi+KOGXOH4
tMMnjN1JcR0M2WxJRQJ9+LHc2b/49eG+n/voa30A09iyMRmEYUY3dpfvPuT8HiOFlQdp2mLg/3OY
Gs5InAWvtivVjlDapWHg7uO6H0N4CnWPkenFRAJhTgQhPocQ6jlUxs0WbkSoOwlD3zQhTk0tQTs8
KSPlyeqYQoLbiQFYhhHuYKNuESfPFsL4FMMQPkG0bC1dmDB61c4G8LirZRg2F7lvupEfefH3ZAGH
hAfBDbBSuRHGLCAUw8LNQRfqwPTEA8gZJfVtMNRK+h4A00yyD3TGdEvilKQ8/RWGTa+TjpNHByCc
ZCOHOP6ods6xhIHTMCFAI5uSfwSYy8DDRO3wDphvJ+X9Tfnn8HgMSw/zN8VYHIMwvihwhzCJh5zx
DE8X9qWKIVu/77vFlVyBkQWM2T3CWOyASWQWOEzwDT99iVwVK0P2lWj1zB7GGvik/IrD2NjirtV4
Y31T3R3wTiINYxshzP+GW8AYiKewx2OYYp7W48j+wbhP+kKJmQmMs5CH3QByIplHw0Vm/VYHymd1
ZLAwjS3NJU8Yc+8U0va9KswehEkICWNZN7lswTiLfYiEb6e/ByAwFOwhT/27B4IhnAjxTD/nZuWm
knDrhB+/UP80VGZDyCGvA0CnviOlUPIuDGVWGhuSFaNpbGw8jPnywGlCEq/oqId40ObCJQDcKwL5
lSN/Uiebd8zWMX407MwxxpUPd50M5hIywPB5UO17xw8bT2KzpME+VLkXZQHi0QW3Cn6mssxZFVTY
OH6evPvCLYgPJ5Q/d4A9is4XGnPGE7bQOB6dYvSM95ot5nm38fXi9OibZgFyOgbkDwqkczFmxXDL
RNKtClwJpcCIRqlBmT7LcrPTvQ0ClBy2DtlUcZdGGEJkyPXhCffSo7zA4mMQAg2xI9yqb2EDxGDw
W9zsJ2eIQ0revz1CX8KQvwX00d8TPtj1lFYzudeW+hMAWJ7+QZ9w3HtsYSQrAVIamOr1qVdI1Y2Z
fxklA7lEB4EluU19v5G+cTOFlPeq0rvPUb4xV8F+/CZQEME3TTY9uBVP44LEEKESxoWDt6Ixzni4
0h9B/RcnFm/bUNTspP2LAuWL5a51AJhVMLwAapwfQK6PZN5l8gzbmYfpaUk0zo04TXsopNXl1VCE
Msl+ckQZnk0E74zU/R+G2GM8x6Gk0DsLAGMRbU5he5MH5EcaVQYKw9+C2WkfxCKQ6+MuBYMbWzqe
TT3+CvETZN3jcJRirGeA/16POvKxmevf+YlEIxpoCHBzSAd32VXu5oScbCHCqICFu2ggLIyUv1N6
6eGbp8HGBUK6PQxvTvvQpBqZme5auuFnJoNSEehWhsyvG0qqkFoZ4F53COaOUHM+ED8/Lvir8Ohh
Z8boRiJDIlHS6kBIpaZ+eMOogBgSEChR4TXQszY45EaEDvR5p7kgSAIzyzkQDjcnKgzFSBfljQPs
xywolmuS0SQEFRmUcducpEW9WAce0iNMpSKJAs9RtHamxlzjpp8sCHcqC5N2A9N2XqakFwwnKiaq
wqq2ecMbBQRpPdewrNEH1d/567GaKC36w3KQhU/ZcOmW98QvEPK3HCQhPmmdI659kcVGfgGMdxtH
HUiqH1OgpDAVOQFvz+9QfgQIY5V7HdAjGoAyFRP0aDYdmt3/PxJUj4XLWHAzBTSMxxbc9q2MY1pc
1Bcj3RYfjL9dfM7IsCtjVHHOOI+8uWE/8IdTK5OdOTsao2jj/sk2RbzVicbIRc+twOdEdhNKpiDv
e1kQhFhfDYaZTSlkukeu6cbSsHvDk34AMjEJXndIG0AULQyKw/AHGj4pBNXmLdQYpOhxG4zqTbAH
aaIfy7kg+iSMPmj7FjXm64R3JQJGl3NMhbHb+Zspa1MZ+njJ4JMQBZOzEM6f+BCEhicYZ9LlcASP
pRv7S5B1apg+7qR2F5tMwslnc6sGAVSu/kAejRFmheGMpYL88AQ1L8TIGErfhMpNLT0KwqL2gaDL
P+Ic+iFZuH0RFg1SF43cUufMeE3EBx6HetZC99udmlkwqZKSzfUzbYqTF+rjwv2XKQpC7xt2Ku3B
KE8G//QEs8oPDElWn2V6i4/RV9eEufNwK3/F2k2zyqzjCm9LD0LjTTw+8dZoBw+7QG++8rtBoxQY
Co6V5ZRNQG9a1E9U00KBWw0Rb60nXf+JsSVq7BcYQ2CbF9yrAEOYOUm/YcjqY/W4vzjRw1kT1ivl
W+MxDARt14S7THszOeOd9q3Ulwhlcu576aj7xNhpircuwnvvQ7GZMEO60SMKLHMiPAkrU05l7uOA
d9623PJkN4qK5DINeSreI6B0Ckay3t0+oNzX6yTvjnayJUU9nVOEedE3EE6xbyQSuQjjRnyXoqdG
zX6kQsw84ek5jPwN4K2OibgSUoUbHuIYCoX8sXljSJ36cjP1ftKNh+UGcKcMcwaHgT+Nuslb8Rky
/xqmE4eJd3CvG+CsfwmzNgj8omWpPEzkZDA8muYqU3tEcItbUiNRMDggyG0XNNC7OO1gsGA9xMCQ
z+uxWQbuSrwgZwP1W896PRifJBgaOKMCOGfHlMRyMAkhcyatq7CW/LFutGVs543igZD49a6MqXw6
MoE+2zafMN19bDjqYi1MW68ARtFi3BfgXo24MXvYR0ZDLjTP9i0YUhUnw2M1HW7HD5SR2QxJaha4
YaF5BpM3fDf5Sif7IJgb+ZNhA4jla0oiN8CbXC+tLzDGpTNVWWxPMJVtF0hFBbjHyrWMSz0ddynA
p9D74G0/49WGMtQwkmwQShgXi8O2ddcax9IjpI7etDuH3qYy3498mC70gD2kVRDP3+ntcwFCgVtb
KmaVyC2PwltdyUq6cEtYYOz3Tt+IEndrviWr/kHIkQx4vSbZU4TNBSYKphLsDZ2Ij+ENwtiycKsD
FzczAkhUQohMsv8DDPqJ2IySNkyX9MJ9B0jnIBVTrLuo9IFxuqew6Te6yw8ATJ74HGx2ohaSSrVr
QAAGF4IylV3U4KnqhCYNQq2n+vWgX7XbQaVMGphv3ZCBsY36nUHGDoO4fuiIRJ91MnQu3lqd70XA
SLwlCOnWYZgVWzFAgCQ6N1UBTCincttmhlaxaOgwzx/7DTDeE/tIxxxtINz6X2CUREKyF0YY9IaQ
aw1wiyZqitaoh8NjrXHUcg+OFP12kz0gNOds4VbZ6e4CGOMSgFsFAu6qPuj6w4H5w1yvxdmeiMnT
BHqdJaQXANMW9r7qIHUrZZUFzHLXXuKB2KicXWOgx3AAE9+HNC4SMek3YKxzDpFAVHCEjq/M+yPc
WjcGHaZvv5CE/e5RDfAQtiteU/kVbmQ8pvLr3HkAul9C1LFH9wOYdHAG5RSW1OQMcVY3DNrR6W1I
PKkMT7z1bWTqDzvphOKVYuI1UINgsiMphHYQjqeUMjprRChrlyfsimHZ0BIH3m0IMc5GGZaLRJYs
dg2bW+nU+OwHjZv4bBcfjGGPms0NOXAIo4bcnsQrGmxkmb+Rvs9RrJ4OM0mdmW6QWhaiRH6I8emW
X7qTBP5haiBidIQ6aTJWbU2GxtjI6LUi5pGUk+LZSnqpuysP4o3HDIfzy1rY+fMcMvEgZcphrRHG
kTigJIAtfbXrB6i9Qoghzug9anJjkb9xTYeczo8jtcQZ+SzsRF+nP44ozq56KQjyHLXE0bLmgkI8
x7ZzOsIdxMo489WEQSMK/TmWqw1VZqx2p3sfI+uBOd4ERuxQp3OPdZEcUclufw/6PFzKiYh2PoF6
9hFQ9FaCwLF1twvbnyr2RJxfATsbBSX2QmD0eHDxBJbiw815kR8A5t4YDxTfyKvNMA1rn7qXDECN
mg5yUQX0QmPYVq4xFYel4yZlsWvWcgsM9x1qjoLcbMVkP2x+K4+OLVEKOifE+1mgww6F/tSeQJmY
6D2aJTHr6CYNKT7ksSE8H5PHHiDeur90Cg/gYG/Un+rTRK1YUXcDijiG+fMeB0rl2g3/QOwnrUFV
krroAdDNHkqfRasbAZD3xbFTNo66fYytqd25ULxS1bf2+gDHcJpb4K8pb9LOkddBQWYEIHlhtfZO
UAo6mdRYcrjL+avEAVBHcoOi/lmolCFdhBoMN5XHrWZbmebp9StBtqVW7T7ycAIrFVclIwSNB4yu
iyae1n4Hvd5yFlIo7hVXAsO96Bkahy6zZ96wSJubaIhDzHAw9T03g3efNoJeHO8kEBi1MBoo+Au1
9gNUt9VXtpvo5sNaXqApm1HRFXSVJx/V5OpWwhQYWR4hvyEfWtaWIWaFyiu6H6b6CNh0UXVtNuGQ
PLw8AaimhgKKkRxGl6RqZqftwfVhGTTLIyBXDtS+Dc155XRHB1RlEvY1kxpsMahm8UBv50Ob0Ond
EMboQiQ/w3qu3UKNwsyRZr0c2zpzAKqZu86GBTQB9AleT7HoE4MtRMEY8ALPJzpcxN8fTTdVq7qB
Ya5FhpDWh3vLnCqbmiQhFSa9YlBGulYJVYgLvaKkc285HkhhcGRlrVFHXv8QFQ7I7e+OchjIReyu
T4kOfUMP5f19dF6xzL2c4M6/HMUfiRrYmUPCSicrcGiuq33En3uwggw9PVOZIPNxHJqVW4Mc3/Kq
N5pDOTyG0w1zSITOuPNxqe0o5egbl42qMKL2rmjFEnkwHd0isRPTskGOGNa+1cww0WqSwoD33unl
ryckosKllBDii/BwgHbkIrz6So+hr5PWdTR6Qj5AzZERzoIlTYGGqNPlpdl1c3pA8IRj8OnvElpS
rtcgxO5pewign2ItfkGX31JwdQGvmwVG7VrzlYKOQuedEfWIs8Lo2jFKpi5/dipHv6+1YKqYojjR
3+rasu34ZMniz4I4IbUFhZgZTkjyb813xLZajtAQ7lXrh4HY3NnLl+hNgDqh0abFNdfumltL865L
3aGZIjVp0zqxihSAhqYzcMYs7a2H8dC6b1ae4B4XfJSNacJtfUSk/40IPufDaY5KsUcgykp65Yz6
jzn7R3ekkylWmJSiyQQq+YyddlEPkrl1Yf1DXP/oFTv0jYY019CkGsguFUWKP6iHbblWtfyVvZtT
kuBr16M10NluhUZCTYLf4k9ktQ9eS1wqFAtELh0kcbhH6usdfW5NSL9xcDLBoAA7E1uvS1gs588b
j5N9f/nyoR2xpoU+/H2os2Sd/8Ao2e+092FXUZOxKIIJA60H9q190mrtJBzvUMgVoZ/pEFw7exmI
vAPbx2OSTP2TSCSp7/qmQ3Z3zzjUwx5GnRTWlVwmT4jyMRxIPD7urUqGzIfRaEETtYfkOlGZt3di
4OROmxYUZiZECRd27h0OKqnyx99JiwI16OAhrrlu900yng+FbkKffdSNdXtdAsMl9zq6a/bauXfo
rooQByH1qI0GsRh5/UbnLfM6qbbhVAxWmLUkjwowrsUny6NH1O0/Z68LBGlXwYFk0GqZRZ06QrOW
zL70ggnECWmgexGon1OXdaDNPQnlZwwlG4gNA9UU4TJxRUktdHN8LLnJ0q9/tf1ccyiVo7T9Pz40
gy8aBZ8KjXcPn1NyzU+ioWgDYSCFTfhMTuQcwoEyNsJVYRwv0DsL4qaB/hxVHbmFzrdQ1zOF2Lnr
ADD0TqJFFPXwAYkYIjXHEW9SE47aZadGt7/SD3tQN0WzuweDitGYvbMLcNADKFMJdoezkJaFvPZs
+ItCsntAzJXRsswcR4bzRtkVnWEB8iTr+kHHIc9JsOj52qr04la0TAynPizV2VrArGgkT8F4YlwN
YXTA42g4j4RdxFVL5Gir3i8MfV3Rk6gYX288Hdkcjeq8+RGVYBgqRBilbTxnxdkSngGnw7PioY2j
Fl1eqmriTcFXC8hGcKLuLONAhKDeEMqOo1DPJP3S1m7ShOWuj+NEB21uCXUPO8sVT92eMJwgOOpV
qr4xf4IzFDcwNJagfVochShYg/ryDCI6YdRzSzCl5klhjnlUIh6RoqxDgRmdHQinOAWtKSj/4lte
WzRHGZqJ8T6yBfzi6JBGNB41mmOVPMNAGFdhPyhUnNrlNhq7qr46Cx0H8sWl/2isQpt4RS5PQRiq
m8bpYq6qy7B7czaolh+etz5zK4xh5yOYnWMStPthKPfiezVGoT5E61r+P9s/uXroU4AJem0lHCWh
rYSnBKfJW9XyZg0E+9h7SIa9oQWF78URbzNhlWGGPVrCpI/oM2p84qOeL4cq0eqRd/lAaEIoQGv1
mWRIuA3Nhi6o6PUHffpqtqqIJlImhj6UgMIeXaUKNIUuPz319eYcYFFEaqLAaE/Rs+9QH7LMQf6W
BESHzgMd24B9FjTEZoPa95VXtSjhvKuobZKe01pX/Bp/TWn8dw/yKVHKFGJBn0fVTvFaQnUOdey0
t9VhlmZj950MViEkD6CeCUijhYgsNgzOJ2FMNlMtiD2g4bl/oxQ2+nv6w/DmWfEUduhcrKgFRoPM
aLjSc0Cez1yd4ArKN/sLNSnewAkIGXmuz4IduETRu4dKZKN91dQSXbAlbmMtQJWQfmw4cv1kjZmN
JMyHDIBHGD1dYl0Ze480P3lnOhZIHg9tAzwwDRUPVs/eNqPppsZN2kjd9qWoVe5WQ5hGDZlhCvUT
kF/LMr8D7paYxnfa5ah96ilVDAMEY5N0jSX38M/hahCSbaBa+13sh+rmkoVyZ371O3fIeSyUk63x
CnmOFg0MDhFE1x85upjCq5AEj9B7HpRqh1Bbk3tX5ed6EtJgOt2Jd/CikhxfJgTtTwuSBZOROQmF
Q4vs2hFRe81D4gU844qTNZLShppPMZturqwbFo3lrPw1eGx51bo/G6dcm9q2/EMPGRh0ulYnymRQ
77HVoLpKMKnkDd0sRMD/KX3MJhMAKBNWg6lXbCVTMmXsr9PqydGfED4JUA/K2p2yhy5C7DZOLpnj
aIAJZjOkp6yFsz7z2HeCvAYlEC/eUNvJV9uv8SaKR6cvKLihkItJCEc/1GRyWS3sdx8WzUBaFQVV
RYNZ8OyT/noIAnJ2MeMJymd4nOwJfTgLbqP9wMZrm3BJT8xao9k/eCobPZP6FRUSiGOj6u+bH2Do
jvPBR5HLhK9eba9y7GJgiIaJMqHZ22t3WsIS+hhz/Si1DfYyX9gC/SQkmSQBdD5ZpgmTRRSfYNIU
pxZdcvIiNx/cGgblBQ6GRALXzaBcLWWFwRIDvxIbxZg07fQ66tBh9EuPJZkxW+baLYbByRy0mb/K
VtNgRGRynGEcGw8NrZ7TWu3Dj0rUyWAwNABhX/Ok4qH2PcnuPYYUuyS/qqEnoOohXvUE87pzDcPC
SjdHgcR+6FRkspoLOO1vFR5MbT7RqlrSSrQMQfVXgF5/zF3IFN1hEb0Bwu6Isu8EXlULTj8QtFBd
wGEF+96CIJOXUcvjvT8mmb5AMC+m0L9afcwxYXcFA8jSu9JnJoClYH3mxuGSbjpuIy1DAMIbRtvi
2w9eh2t28kAgE5OEORtDU6i5n/OaJnQPF1PDwiA/CBmh8p8gh6/RYa0YjfeJlfGvhLYx7fgQ5ZdG
w0IheKYYvDWCwxBaJel0/QuChaMQ4gPVlKZI3Of9me97L+lZQNNqqxZyw2wcVEtTg7il95PywsZa
YksiFkiuOOgzTPmJRGEYCSn2l1LM9nGYzOLTB41Wk+KCDH2GofIKqQCG0YIVKuYQ+UBjzyr2/qCh
cczn2SPfKDS5J4UGLSEqoxlk7JzQ1hulimXV1c7vIJZQsAkcWgnK8d6yovo/QCtw27/G0SbYBUU6
dgQ886dgR9803LxhYPIeC61Q2OfkyZrjQ7c2CqbeOhYoKBhqimYPb3nyuh+FSqCxboBhiHSqZVcL
Qa2ADiYnPkpyGErO5nnwwqv9htW/KHS206T+hYPTKONXxP6OF+lIEQKkPmHoU16DgYMc/S0DA18Z
sZfA0kvMXf+HZ5HdCNJjrKolhNiYhFmgHp4nWR+oUyCvO1LHcxKDcMUSTv7QGPl81xYcVkPE5GoW
sgpywYalOmidlcIM1+xpnm6nJl9gPWAWUiknraLmIITDYPbUVTw23d1LgdgzHqQwHCpNJ7XPRDa8
RzV09pTW6Iw8eEOGQi7JBoCs2sTYVainmWWjiHfnFp1B/Uocx0uW0wmRikqeqdhDE40oCYI4sJUt
aqQb+mxY6DJ2yDPgMPZGXFv/od/0xHsfFYQxQ2Ryd5uBJ4kHqhUpUe+TDFqSPukRRXVWeS15+x9g
HLHSucZym8rlRQ3hvzQuOSWhjKQRxZ70nqdKkIXd+RWRej8qUjCkgmDxnlqoRbGuqVMNqQkqXRZY
sEy+cLQOHo+CV6JJLPniWZomaau6FlFlX2RnbY1ERUXrpsHRsdCFIoe9eR85Vu0hoixmKdFopp9B
h2WbcibXGt6FRrlKUm8LDV4R3Qe0JMFSNcF3qNfDwOUrbY1CxYiUnrMRmM2md9zDoJYxQj1yt6IW
Pt1IhnDsZuztjppMIkkFoarcObHNpgft4psyxOI2/5FpY5IZADA6kUaZYk9OhBCoUSoi0nshNWAy
Bd4YE+jiL6tXo6koCpXYGNn3nNxbimEOMbLs9PDuu57lepMnBuloT2Tl/K4h6j1T90PNnkAlNs3X
vq4k3MOaPIXD0MPeQ4PDwLj239Ue0mp1fApebGEDp6gEQV2z1O9rRW9lRvd0pewhHSeWeXnpFLYJ
I6cXZgsml6EoC/PWsnbkI9fPNYaEbCJjHjPYbyhJ9ZXkwTAbP3e2RW+QgTiHdmzPRJYcVmMxeshR
e0s9ekR2awV+mf4XPRhK7jXUHffKMJrR2lSO3JKKcih35TiNTajgerIeVjKvU52QMy1Z6t2g/jEk
x6vQNammBiDjO2r0N4dk9dH5cMuY+WvjIdXjZHITbCQxl29Prn10XT95RVfI3jpYG2D2ZUNdavb8
2dI/7r3ZhHlqbFAit9Oj2vQ27M0ptUv2ESeGGJ3m4X2I2mfo1k6D6omTgpu9j5K21PN3fsfDpU/9
yuAsng8yZTPUFNl+64bJ00gRgpTLpy3589qu/MuVziIfxtAwhkkDCCGkxd5yxHljlUoVJv12mBBW
bVq399kdevJQ0GqT1qZ9eaaZjEb6Q7WBM9ZHozsQFp9v1oVniENbvkaJ/NBS6f282glew/4N0ek4
bEx4m455bYQn9Masu2tqdWUNHYS9r4mfIyM5TYQT7aQIsgUNSIHKiEiyXJpMg0MIyYwlVbEZJ7Bs
3Qz4ySoeBEPFMw+XtwqWKEAsgjnicA4hmzA2MOJgAyoVONSUQRlTRLWBi/tP9LUFiGnEoV1QfZNn
VpmMzqL7THZTPrLkx/gYCF1ycmAe/cDFwefGNJug/62VF6UarH+ypv47SFP45AYY28fvj2RFOE2N
AwkLBXIZQgtYZ1Qq6ll81fBcLJ+k0350Uhdvy9tz6clXdrVG7MEqMyvX5KSwooik7lhCNqAPcDdH
hZIJRejtTsaScv0cpc4Ig4bfy9aBe9fj58QwjOEsHlFCGA7juEszq+YrIiI7xkkzNdaPMTFHFkIR
BIFuBW9mb2qsYSBob4nBEhqa0Mpo3IZP1NcbDQZn/t2jz5I3eh/dB1NfsNbuzQ4lU5eykmoPMWuQ
uVSRMgH1qaK5YGUntdWvu5LCg5Pazc267ULwVQEToKK3ImrPrR1QCMHMC/vkXkyGQmRVfOdg+fAi
oDIOSfEqQ+hr5x57knSjD3Uwf2cYRqJnXOunvhxtlyU7uM6oFqCY8LsUiNTIxHWvPv6M+kilaIfY
p4Bij1POfjNe2vZdhq4X28Koz96wJldla414JxusRNEdHYP7T+iuBJOgScMOh9xgdXrI8zZi6axT
03JmvCCQdRV9ngRE0hu687lVTqtp9M4u/IzOeTX0csT+WzCBqDbe6Pbt5hzVp5TQ3cDcL+Yh78hH
ZfWSNfoDFvT70S28pPFM3K90RgsX6aRN/YJ5lk+v78h5rV1pHLnQmYwAKREgmJX34MGSKN/sUTpk
H67D7PjY1AdOnZrGoOUeB4XTsqbBhdA9PryXEHtNqoJtQkpOE1Ac/B1sG3on4uH1CsI+Rbh3hhMO
+w8MlkAhwxfSv2oACUJk4G3wrY8nIVv4ZM/Cy/sJ3QkGwkDKPu8h23XCYUG3Kmksi64lTaW+zRoj
FxGrEw7XTgGtegCD5353v3HLY5J9UtcIkfcWWr0YgUZruEAgkesCVAlWfWGgbwGRx8qt2VxiUfES
9ggGIdjTIXW70sBjdgLlUMKbSnTAJjKdJwXharYAQy3YsAg/uD+A+QrZ8UG+/40DEfQDys5rkfMJ
Q/5ZMDVT1XQSkHA+EEaBWpO0VY1dwAmTDPToxDDnn3BaxFKHvktwOjLPE3j1Mx4ruAjSey4Cj9tL
+kpUgPJMrpYiNyXQpBZ6B19PnHokhqJTdgdh0GKk8T8IeY4zWDESYj2eOmWkRbvT0i8sQyUusO5M
1qn+H1UtpZf4iEOVus/X7a42nwDQ7ctI4NIzMnuU6DaJwiVjfIhQv8NcDAhfvIbf7RKqEkWkV8lD
og46Wk5MJ5n7U7XeNG/wEm1vaGfFzr18txd9vbgZCupbrijVOGqM6zN8pcjUZgi/XAX2vo6fHxW/
g60tdJkw8yRHsfHjximI4Qhx1Nk6BxuPRUKpNR6sgnMo3rPPOn9rtWTW9nrnd5GTs+mvRcx+/fzk
CjtntoFpVoeJblPCV6R9eM2c6bxu7dnXkd7gw/WGlYuMWv+BL41OmYmW/rdKX9/YuVssMfzhF3hR
V6OyEPOq5cqVoHb1tbjw7tQJdasq1m6qZEg4tO/23ke7enyP/C3xG72fGEglfqEzD0/Ugx+48fOb
bxy8DglKXoF6eoX2FlTluqp2SbX/9H4zmQ3KwlUldHsm/9ZuiZ5ratCBP+UbXTr8Lq939uO8Ls7Z
SdXa4mcNodoZykY2be+4ZCF0igobjuK7CpJp0zjtpjDcUvTXL90ZXy0baEKuSqe4uviZooS/tRlL
2HZpDr6Y1fppX0ZzxreYCKkOtJfS0DkGArSuiGv16Llwyp4oXMC1HuGLu0TOkkbMqwpTOrDadnA9
8NyzwA/3xWWLgKal50IxkPUuCrFTu1EsoAmdr7/0U1K70KutyddPLx6d2c6ar3htPQvHwYH8Ic9K
bU/ZKeHvybynSt51N61i9Wc0B+Af5Qt5K77ueh8uRRb5nqd8wiAEtfYn44nE7ebLGmDaTSPQn7w8
eDz6vOZDuE9T7fP5z+0D1xZwPT/Sld5WRi0uWFVxBlFXGZqUA9s1v5o53kwVvyW5052insqotm0B
bR/Fzojyw9zUZtoHIFY+dP0E29p7e/NCNYVBCdsmf2Z68RWVG/A6g2rklGt0aEed0XWOo7jPXTv+
tR9JE4huTwfHktenR6PQTeiPJiIFyyfaGr5uQR9H2HyVzvYb14eRNOroxtoag3LI3g67sy1gCeKM
w71KeSffgaokpweu9l/1dOpAejihrUKNJ5jY533oehpekS9UpsO47UYAsPjm660NFGrs1/bfbw1N
meWryfiPj+XTvs1bdhgpcKIoGK6/wYcxkS12Y8ylLi3OUX2SO1M4bVf6ZiOpKivwWsF+egoe/k12
dWnApbfsIVcP4yl7CIm+qsrCgup9TjW6q7XT8fodIJscz7sKtofuqmhwM10WnqOW7FEuHqg2Ho8X
ktRBDuGjSP0psEszeAWdnv1FofP11KiVz3UHXi2iqa+XkHOQ4tD2rV4ic/YeSWN6WwRxRQzX2d/O
zpaQXRuKyymsLQqVZTHNG528n76KSGGureGlDSlspWBM5NFrgof1R8i+IVIL6d7jgPJacsxmNUHG
G618jl41qzb8WH+JxQ6gZoI/VR5yQtnLjiQ8BE401MkApH9b9CPEJShexSfT8coNvLVeBN6fR2b9
IQ1Y8GKnEyF/amt9q+Z5drCanLoHhGSMTl7wO1y/9K1RHV47eQsZzxLEzS99sCUSRssqvf3j/BKp
zvuCrZDX9jMzQjhVtXeERvBqdLHkSYfqVa+TtLEpHDdVvrDelmQB5+H9RIBKpLQXfXHEIM9XlTds
4WR7Vl7VHTyop3ASCFSlUs8WK2DbhlmTeYWfh1WITje4EEYcATA0pXl9q8UJrDk+2wPYwtUXUxyv
KD23QgNIrY+fVNklWsH3lIeibVx6caXFh0PL3sdSh3bjtqAO2RjA+mDg6+CT5vpEzOqQTU23fNei
L1Afsrf+/DRDoCuEpXexU9lz9AOC8ftZzPdQH10hga+dnNtjub2bHUVtBxJxSFWzQGUrWsh7XaYq
IQlIG/artWLau0Y5o1aiXupY4DvhP20j+rNwFoMnJf7L4/B3e4mjdHXyCdbp0Y7fP+SQ/pETwESA
3VXklPd8Wae8Yn+25/VHd1aOoV8lziN8c2mYQm2gdiUj2a50KIHfluxXlfDlm7pGCYP7UNUCR8uU
XmIeekiNnphaPdpTe3KHh2kZo6WKvP+h3gPlH21x/5Lyb+H795OYhjeHXeQt7mANuXxF6Uoi5cF+
syUj2l4jBFEhN0AFsWw0xz7SKOhoxy5nj6DP/7XwpBFPCyG+Aq1Ocgr9b30gwtiVdz1f3BCmL2et
XsYhvTH03OpeeLJguZ1cP7LHcTsKKSPujUbXlXl3HZ4Jp3m3aw88CX9Hqv0QM7Iq9IF05JIGkmbe
pV9FyM+vKmx2tYTzLd+46pU7au/z6Q4LdnmqpOunRXBXFHF9Iroe3l/Rha0bcQhvcUgLEGgts63t
P9oFIHzJlT60QwM93j6DpbGaV5ORtddXfrGuR/aeloexxVrYr5irqVbyqR4ZvvUJPdqmzRFRlf3n
5e9XixtA65P3kv3nFAvaQ+pYnES/tS5tDhzi7gCaqnNykcbB1fa9xUnvumY/otRD781QO2/UktcR
7CRdCdg24Jc5sbyblvZsO/U71gGrUS1H7VahR4s9rqPv+vkvPSh9PPPrqBprVBfA1VBaqdVqtrz3
tOeIF0Zj88UQ6Tgg5L+c2Jtqwcqk8mHaqn+123XK04ui44dACSLTAdWbKlB1h9xBUjjiV+Hk8eJz
nUMR8TezNM2NjgicHcfzaDVsFO/LQxJjPimqnHaHyl28oZO6jYmFBlV049cHeLfT8CA599+p9s8b
zPsIfurXXvdqgvV20LWL18Kl6y+55XU1UrOG1Kt2gzCxS2/5KseT7Yk+pfulrZajnehy8U7zn3Lj
pSBt4+X9ap9BA4O2XDl5+A69eqV6kdeOovajdlI2Pkraz7iNRW/6yXZKarRA1r8pbKNVzTSv/qMd
rXKAqL/BlwSyb/JuCyIIzXRaSD7O9lT/8+AYvHv2vizVFYviNyYX7GLmV+I8C5yMXUugxZ7QKEcS
3lFic/RxOYRO9aORxky4sDaN+4/hBBHkX7fhdcRB63rbzL+yJRzt1Vv8XFU9yPm+pHY2LeAbS79K
oj+Ps6ahJUwcqfIRX6UmUd/iY1LRnUrk4be6uJovC/P3NoLvJDMQumTwmsu/a1dwktdfUKoc7etw
6stXq3V4vBHUkxTb616p2NkdDnTOgpUVxKq+hWPnSyIvZl/oxdIQkfbLu3NPKvnIKwTvzLNxmP/Q
akdbSCecPpL51OD3bdK/Q7imKPBo9NcVfLMFhAgfX7K1HEwTWpMq9rlZykUcanV0+viCawN7HbLD
HG8ba4jBhKzlprK3WwBFfHhzQit20u1mHXr9xVVUpaY2HMA98FRAXZX/FQu098G/S427IfCJr2BT
Fms1z2w9yLhmDHLf2sl1KcsODdoOCdiBbL6V5Y1g0SV56e2P4vz/V9OViz1ed604XGfAm617VKnl
bCsVvPjusJIXuTnydKsR/vVavI3ZDCuY7nhV86cWIUvLBZmMF8oSCSnZAYhvhA9se4HsmnT06OT6
M1uiNQ7SMhMvqh7WFK/fgl6nGLDJ/WgxAFZ1dhdPSuuMBRt7YF1UzfMdTrPCZ0rrzY7++HrZLAvA
JBo9JXw1oTjVLgZtppVt7Z7cCNt46BMAs2i9as8VD5nQ8+RacydIJw/zLC/lHE5+gLgiU0FHAlDp
bVHt+38xR3BoQwTKztCYMyVrrQQDXdMHJiJTNzteqLx+ji8hyc9Dt031djGfOLKxINUlNdc3PLSe
wxmrCnpbSsmxDYKVob3DFK1uXdWB/JDiEh8TFX40LW/hqWwgNSj3aqnd3OoKaN4Xa4HiPvA6vMOx
ajn2ehxNp6j8A6Ri6JXmNeMw4LyTWRuUsPvQa/wdWsDAq6EVrfTxeilLK8bHVawmrnyGkxSuzmC3
QnBTR20d0wOihX9/6uteF/uXaFqxV9ddJ8T36+jjRwDcO/i4jmx9zv745jPG609KCztjd5y9aaoF
fFUs0/m3jsqcFR6ipFRW1xvxEJXGqDZghvmn9vzKQ9E2r7ZXtE2N0BcrmSgHzfzMPCdbqfKX0jvf
h65OZl56z4p1RciIAqaYbYJea6FkHkWokCpLRB6Wt9hcg/XbezVfdyTuEq16ardre9W/GhFKKPyw
kq3oBpBHtZoFmGuCBFtQ9T8XCVel1eF61bOidYyQuybrHBKOiDjq5vOiscbE52Rbi6ShEcc+oBIl
wi4Y7lMBpA9ehpmU44cNKI5D9Buv4qq0aiYNgF1Xa9vyKfnjlzNPX3xfDssfRZDTFcKHReUtbOWU
DdSE5xcxQwWmnq2aJtgHfmnFCjt/BqAWbm0reF+H33Wg63l1QGDO+MkRVtkicTIPykMzEzo4xUG1
YDyrj+vWZF9nhShTcygV0mivtuDeTGFb0fQLbMLGEVQF3Q+eQLRmHDi3DYAriD/qyqGS6i8Xf6tV
8hEKUqS8qAmEWIV1ZW5vmeZzaPkGvAlUOm1s+JMoBJrbC7Vi98FaupNvJRb0ea4SH5Kf0KCCf8ss
eHOpjQZVeWU7FF+HFD4t91R3ajTvWqp6D79YhH8I5aq2/1qv5+ficMk1yZXE6IrbDn06usr1QG5s
uT7T12GjtGIbiRrNNp6IwtcrP1q+afHnd9CcHtVlQG5yUENf4LXl0xdqQnL6F74+tjLU3yg1D9OU
m/mdKSSPg5+8gy9KJYnzOajm0KJxIL3VxLsARLnKhNxLq4DX2pZH9eDyslKyUrrCPoosdlKTPnfY
jrCDXuoKK5Ux3rwPCbMg9Hlb+zMfdEwwQZXun/bX3xxSc9WzbTOcx4sWn0xkqrSY7qR4oojWC99p
lqfwh/qWFEO9iIy+RDeSVL+N87TBea0OwGQ2MnlxraGrPG1sUU+7xe1EBH8S/3Pgrbpz7ui7aiLc
p9E4daJsCCo0koVExPv89cwdqidXmdBP1WobB6WS0Ec9g42M4+jyrMSalTdfnFMny0qvDLN4wlxY
/NYVnjK9qYXVJPlr40peLRRRJhhJbFHc5BlUHW3CKAt54Zvk9xr9ebITIKZKIb+DRGDau481zKN8
t3X2Qu95/ykH7yHdp4D6nAORAungusasfVtSzhv2tQW2b/0WfZaw5dE4hoTUI01631eKK1VY1w+8
pbApO3+V9z2CKLVmozFUF7pGRLVN/Ghxc6uAQ5y5JMIn3uTRdbJCyNSWc0k80oxJQKQXrGVULSJY
tw24z55NPSIu2rSXeylLie1H14I6qu9zZBMfqlm95F7R8iUhXEvArwIQi8u9x9n69HS8EXDF0Hom
21tzIYtO7masPJevWpgamigPNXovOq9Dv8/Bgn/lEA5b3XhIfvY6a2x6dg96tS669teqO05VhqdK
Rvl9SMDyTWEwKXV976EdU9L4Rcr0ttO/PUpffA6DzNMIjhYqLCbxyeWT89SnqxxfGhIh1/bkS+Lp
DYVdbXnaaEW1ikCO4aCtgUN02FKVkjCxySqrSSgPb8zp7rniwdC2+hahvoQ0UBcMqVepOxMKgx4N
doC++L5eV5u+paP0C6z/iD/LqbaL2iwZFm6/pmDF43a5rwigieHEwKNiHxcFUi09yZxv8xyqqvLA
81u/bDtUJP/xZBNtcg8Yayk1h3+21fPHqY6YIPRh+OfNj0jtzhGhQYYrVe0qX2GPlAfbU8jb58HF
LB9bfFpnNZhzAnC5+1R+BaV4+kKN7VB1tIerxcQnHs0PkCkXseqgptlpT/zBnXStpCO9bFJmBqve
qLGkuMVL4fc0V12T/rds6q0Hz68aPAb6sFawXIwj15fw6SLAOlG3T0lBdO27tl48v82jVNjI9ljw
jaiyTrBdv7YkWiIg01h8KpXY3BmpisqDEfM9wiK2jFhK6Y2clY6u3q7Y42YhxeBbQtu3ROv11Zth
37xNVVA3abRoMzTlo1Su+dY3mecpuabwpe2pfJFaROs3DQ7oNi/j4kBe2qktWAsp6o8ERyL5qdFB
SYqYVZsFwVrIOI//g+u3UFVdBeidqJINas0J0dtx207YCBj23b5W8YukNoIHqAuF9DqpbgCdE9Qc
5Bv4tv+oCNRqBfIAgFRn0rCz8PlB1hzqJsV6q0N2++sHJ6tx0UJo8D5TFytzoE68xI7GvjMRQ6LG
qKdbReucFEKrgkjbhixI0Y4SH76g/n/Xax6iEcI+EEW7i5Q+cKsJrlG5hwKxFq+92/eX9c/bVayu
oeSgwrOCN7ENRXMU03KfFjeZmwIzldTiIQSj9srUoI1/FM1VY87e0t3ydR0MiN5ziD4Z4fTi30Xc
NXpTCIN21GhbvBD9p3kuEp+/NXpE9aaMgzfgP5lkY75eyEHTq2rcpXJVMHsEU5Cd0nL17rbhrfpf
T5V8vLAE0063TuHSrohMeK23iL/RCN8cCOChgYY8Ie6TqF07qOZFTo683tp3hcCyBZYxtn1Vjx33
yUab08fvZ+6mLVIimZor1iwkdQ1gorFb1huB58ZNIIpzJE0HqN2wQ/0DibUdB+c6EOwJu7GSBWXX
vXvpFnsxH42xrqiD7GroFNG2QBT6jmry/r52wX/EeeTvVg87vf27/cVXrMWTtK6o+3EV/cxxZQ9H
JbBgXxzidLSolQjCcDjxWfgqKjT91oGbB5e2pE71UocKCp5KGAbWH6xwPjUru3jPprizUFCSYJAy
nN4CM5k1o/CDff9tGvUfohMRwSVv4IjdeEz0UGQt+xydH5XjgqOVZl6mVC9o4o16SCs2H2E+IjWw
AhyDttXzepmLUT2ssCRhKvb5HMIiVhe3YNV1yiuzSQ+pisi+iirkLO61AKr4094SNAfNRhLxXsoh
c2O/Dil1Nxql9rBXjXKrj6zi8+TtfegtO/lC4xauNInD4q7fY3rR63cqUGD6XVpZ2pWTuLqVQ1jD
X63ar3JVkWoVM7b1mQT/aN/kRy8bx5nfxSvGpv+hGqbHkQ2aJmFjigRNzOYBcQJyXcqqDSyle/xq
bx2YV+3ZOJ92G4Q8IhGja60MqjZX25RI6gOjTTZ6HdstfBBJYGXexY5XPeSxN6hV5w/7cPfroftD
Y3B3e6GiRkYnCKvgv41hfoOkShfLyCIHjluuU0gidx5Fg1JRVN5CuuYgTS+E96l2L0IFcBCu6lFW
a1Tq7j2y8ZEqiSUl5TYXZvyuOkhbP6L6Nfwgt2qvZksZm5kqi7hbonhy1n3dspOnASD1OYGqjgaR
9FGcoyNVSpQApnxL4CTmFO3/v0zWpoIz7alB8lO4bfBHC0Gu8FeGX4g8Ww2Iq4310QVgnrdGTuLh
xShhFM4qDVStkUrZOIjt71V7GlAcG7QO+eayKV+6LzlfX2qNQTriz3nro59BnL5UN+OVaoPoIFkQ
05IAci8B0NDJjVva0uUnGFjmzFH1VYGr5u1wSnFFJQE6KQzVMaOYXWWrULNMlPvRW8PJoZItzijk
mQRzkC5dj4NWzrfJF8JlvJpu5TikbHFEb0sRPbJAT71GeD9qiS9rUDiDbGxEJW84PiQzI2XFJZMN
Xe5SCPvVbusfujC/TomFa7cqkUY/xU/qPXztEXoTy+RfX0WV4KZSUS0iSZlH8n+zMvGWctmjZfAK
sw/tf1/gqeGhOlSKHoAv8FEkh0bH/BzxgV1RHFPrcXBLnxsoWSBts5ZUvHRA2+SPL9ms/gHRZlNs
4vgqq8XFC5IzMF7LVsbX8do4mYkUBTlU2R99QrApgLAbzsiGfLboX0nhV5sMpNKGg89i0UD0ln8M
7kRwdC765ACjdQCoE2S7tq9e+a9WQKpWy2804qkTT/mi8QWvLLCr7IV3VDd8NlMglYNLGavV+b9A
bdxf1VqduLOzqrFQBQyLySZNYGyvf0vQouqnS3XblBjUPQdYylYxemHazlIPba0TSx7OnQ+Szorr
M1DtEziE8AUw6wa9LRdF3pRff35z6HaG2TTumcLK6CrcX1iGvaX1razQWUR1Xl9fFaPztU/fVfKg
VjfyZPmStGEWXkwv7eiXZSDZsBbBDx29GeaMyvPbbvuXSo2la6NSdzPlOZH0CpNWMM3nfjfegAW/
Unb9adswRuNuzSu8mxKq4S/RNZ3atXaImJp3qi5Y8TjCyp/oU1muX3hdK/zgntn2VaBgNx5/mcFB
1eajs6TRttoJ+SVc7Kvp7S4p08tk+m6o2889FvxY+sDCJhb7lZMPIWkVq1KfbvVL6uO0j96HrKdZ
i6/wfNujIgeY0NJaom3ht2pn+vRTi9/JItnWBHuK3vqXT2WR51s72zmjsEmLPdER3wPSXjBOQL8t
2Tsade9z7N3R5ax9JFWVPFTKU1z2bOlfuxMoldqfOAevWvn7FPpXZ5ZXESHrLoVSzORRqPUkcGsi
m5pe+qhGFJn2eZBpyogLQcdbvdi0xZniHMoqTWC1e2MhaS384l5ZckNV9QEV4yBWVksKFzRYal3p
I7IQ4WQVy3lahmCd5Ica7ggZWGsfsfFyP6smPuKyDEk5jmM0I12VfRPa26J5CYg4pLvSTi2rcppl
Hlp4aP8FhanNLt9BJXtZ/yfllirlI/gTjuh9/g4GCpwJv3w5nkZutyzuS1YRa+he9pmp+zlKhKWp
h5WleaclaRm6vkCVx+D0Bm0pIaC625jyrkZbvj+tk/Raj99tfZ3CO9sJcFrXi2j0uodyextNmtqq
++EmOjn0hVqsXu4PsQv0CXQybJBI2vKbZqYFZte7HzzKTdt21CuULJDg1Q9aAG49c62PtHirxMlK
zlYIEx9mj2DMAlkvhcQ3Jy921GtSGwOtA0BQFKHFpzlCcgdBdJuQFshLy/d1i94nF/FAVYm6Y3dP
yypurbybsp6rtSpw0fooZkMrTPulxvNKoVtrhKntLSriPr9DTTe46e118nNwkNkregRs473Jjd/b
ByUzsW+0WTvGmXxmLTrogQxuHkV9qkjtnmiNAH8ZJ1FZTd6W+Z9hNkAPIdvzKfqMVrRrToJcknpr
ZMxPoeR+Nh7z0NC2i6+PYHL6qtpkc+0/rXqMVW3xNGL2/pezyjfAbubeHhmuePTRN62QfYozXvts
2jzRLaFO4WU0izjVY5OpqtZDdIgIUsi5aMurBYrDbYdMgcSB6lvnh7EAq32Attl9hcmxapWgQdpR
wpyGlvaVn9N7y7+uXRRryfXqVL+Gw1hh2VZlZZxNcXByLC0+6EcfW6yDGXXIsRpek5T4OAT9Opxn
rU0IdfSGQzLRANhw7kp9vBv3PcvcwPNqHeHrQH2ud+kTKaB1elsQJX+/mQww++uJ8utQJ3sWhugk
14DrdHSwGZInZyIotFg95MZpC8aLrOKlPJY5aqpm6SWCBrVIuNb8L66YVynU0kHesKqz+twnzY21
pHDK5IPc7S/bH4/z1IkW6nN+eM4JxTivos0CHCn8cegbfZs8xkzXZQd3BvSEYDrOmwC7LzBdLnVI
6c2Flxl9ibku7yBxUMpZQcq7vCu82MELWzx/krV7IIUZMKL9Jj3WmMCQD3ftmmY61ZbGxbgdr2Aa
X7SxF1w/oFdDjADRSnmthi36mZM1nBimDoiK00azoKg6X009xgFYFZ2Q2FFxo2tVbt0eV8Dg3yqT
f1ulhcMZahsjP/qS+jR/lepmgEo7oOY+pqIXjuFsUskWgVh2qawDiIJUG5yrVzG9exh0B5HMU8TL
Gtv/iKWSOKBI7lajSeSra0JEG32FnVUEdNKLeqCplsxWV5tPxJTDDbWqtYUB6wCaKo95u4v8PEm+
gY/6BQrW7OIhoCkPsYbwABujwDTCSWdv/aixk7xq/1W1cti3Goq0neAHrT4FUH3LljiNq81AwcSJ
f+NaKG/XbPJXaBxyC2YP79h2CSt6w7O4l9dv4QWoqJVfi4AvPkMjJBVLdZt93cP7rLFS/9Rk5Ofb
xoNwRODWq6fJYE7nTn2O6sGUfOOAXnyOkQ04EB2ZXmQ+VmyCoZw5qMyeaAzEaYBz0BaAi7z5DNbB
R+SfrXlEDTXb9WLGVc/EVxORXtsSnzumWjGc4w+fTnS4uLUW6TvnKbqaJX1/URxUZBYsTqHV1rAk
hVlJi863XMEqxXHwibkWLOvMa6KuJ+fX/UPUjlKEpRf0fk/USM2EwkWzS7RjCNjOoz3tlfWbIKZY
hSVQxUacyA6K2KdZ+7hL9lw56OfdHromoLkCqMuL6Lvdul/teGkkV+PW5ZxgHUfTa4DwtMKKXFoV
No1pi/77z+YmcF4iAFaz/JKn9JCGzEawMuPB5YWXCkSIRTtXvFu//9l0QGcrY+ClQqXWin2qy2L7
/9db7OmZb2mCHQkSr33juFKH6863gtn7eP20zbM9yterUVNTt/2hkk5+ancCZXqllJ9a0n99uv/J
XQd/IDfvvn605+hFZkfwBwd8/HR8t4brZEz2n+U/vsr/eOsm0S7LV/n109PIFheVX6fjnC5L2efr
B7/YMqEVvi4tVT3+xfX8N4sNrsvwLqR6fmCFspTttY5y7fZ/XtHTm59MOn/eJ7OQb2y5/MVO8Rkn
TcwiTGXOobk9SZ1Rj7UfzRi+/mwf8p9wXvVY+DaPUWYjX0J3nfyKXCrm0vdl1VFbr/zBKU9rofh1
PUjNxUBaqn4O9soi3YxOefBRtOatOv9PDlT/fb3Sf4fGJtEvYYf+qXqj72Jl9j8kO1JnmkM6tlsX
03f583114v6pzzp351yKtuu+vtSg6qsVhs/SJ7W1Sntt9fHjh4/yVghunVP/Fw9VpX+1S/M6z+7o
qo0m/5AOinerqJzKJJ54VYCO+n09jdfLfH21eOI4mhCv/Uezlrar85FE3LCLbAFlwcRPu6b/2aQI
0ip4Xc2j/LuFZf+W3Ui6lM9kJP1H+yLXEwaNRYNG3sPrG77bLb881Jow6biWk7STiNT/ErYLeXeF
adwwDpZI/c/WyPzPU2oAR8ugflorvPEHF81w3b/W5nOaYfnbdDn1m9sn/31dnl9S+rxuZuHI4sXE
OMcXjdktZhb2o11tvKP9ef3vf0hs+W6f8pcszau9iLs4/qMlRS8fpd6yCd0E29UGdZD8P1ox9n9/
S0D2amTev+Wza+7BddY/Xj7TCaTywRvjq5Xhm/bg/GcT8nz/XL2nbKVzcHNxS1i0dfDNdfdTjhyh
0dpTcv6SSiB7ilybKbMi+Mc/udMMZPuxJvTjel5khN91r0BbNF9fEgZeV+jXJSm+3uIfhe3N/uBe
UuY0xXT7Kq6xTuAtJipnN+h4X1f468pHmUM+//t1lPy0ZfOvnnkdLcuWXI7+1BIwy7apCambbUH7
om/6erXl/AJuYW4xBqqHNPfUXRt0463l+GxX7V8tdLueoi8u27Sk9vqL/zqYHLkKA/TdWhxZpKOs
ZxHLEZbmkHPuv65Q6j95aV136ed/u77FN7qPAsnlfVkGdu1OjeOsUrKu/EmZyfhqRZSronytnev5
Py9S9QtUyXg4d9Q6Htl/6Lw2yZe02P4HpxdEv/5V8H9wViLRy4+2TX2LhRO0Y/5HuxqkIPXdSHRo
PijH6/rI18tY6NDOiPpvZpp5L23NabIH99kE+Ov64tf1+W9tF/pXEf1+I7RlW/46xF8GGs/HW7r2
hkokebzkv9v29X/y/v1LQorrMzD/js2fgKsiwoh8nWrhbtUsnv13/OufIGzYLya2rq0bX/9N+wTb
zf/+pZW0t3v10x9aXru+0xcfZdy9e73tz38ch258b3izHVjV2i1XwS+HKhl03zLca33hz3n8eb3t
61/Mzn+xMZA4TJwoF/5gzu3F0U0r2Ry9D+mbu4eumONX+U8SRVSTxF6kxPUoSEfRmwONylr111t9
Lw6rkbQD9F+NXGjrrhEw31VD3ItKON+NXJBrpzHx+abaXUVf7/+ftDdblltZksWQE+ZCDWsiuccz
dp/WlakluybdJ/3/Z8ndIxJIVLFND32GvUkurlpVQCIzwsOHYeA1T9hh0joYyQYLpJgoA8sSPUJy
Q8TBG8tSJWZupsFFmrstvFfKwPjAB9t4Ce6HjjCHy47jLZo8ZeE0yxbIYcaVY/2HS9/jJAsLf86F
fQF3F3YLB4GZVTW/rlp/0f8wDuTyE/SBhwF3ehWeHGd3QotafqkeR1E2j0UNfTD+M5vnhSfZhn9j
BarZXScXOriBp+GJFG8ORqMpE4l8xDCxOnDosTibugubhjEO4lPH5MudBab5CDqfNiv4jec4UNuh
5zfEcVITjjqwT3N0+gv3XEiLhaqLw5LpsiiKwEa/Qhz4PHW3iMsyZfd35lwwXSatVCPaTd0YDv6T
nqHxyuKdk0jp9rKWEJa9WuyFS0hMi8SvZ0+DpE2bNyGJdzDH66CT3Gg13NgXLpGE507GZjydLXJF
X9/9GXvSLQRbXfDfNGJDG4V1V4F8KN/MIlKEchKFjigZO1NQOeHg5/xZn3HBEEhHYrlcQtXSOU90
NAEToS2spzFbZznKyzKpyFrxUbGbJcExa79IpJMPykEvqwYyNTRyENR319FEFuY0TljH+KzJkBVl
62yLHXxCtUbWgXssu67hgHph6ldDB3lccVdn1y4yMqowNgnZ9a8y+JBlrgFifCf8IDg0B5QTKJoT
BBRipKL96NMU6iCBVYDxE+kxKGpelMUoVgxOqjfuMpsbLWlLpjyTTeFiMjkbru54lKSL4tyOm03u
xN/A9hR4jNDHhR40uNe0iMi5QuiqBPpiSnCrHzdqrfGDRun5PQ79MUquCCLMosl07rtcvZ0l3i0+
d0lmuIhHf9OObicbHskV1ywvazCeM+0V484w5y3QMsVzDB/SJC3FUDsbwmefhKnxSF+7rYjdspuS
WIfKIbmFMBQ8eRe4FnbSX0X3mEUpR6EjHk2+WqZNVXZWud7BbNPgajTJEw+Xmp5zizb8b11643Nd
W/iJXx8P+gRefjJWn7rUjXszDh7WotjxfESMTai37W+0ht8SU3J1VSDv2eNa/yCV5LFUVzxW80nv
1XH0K9fQ7PZIzjuvvbmKN/xvDY9KdR+/AhugUucYmkJPh9FLmlz2idfH7rPwjo4ECXoNOFb8Js8o
p3H4kE4+BL/0GisGCR5zL79Z/CEKkDLawuyxYfEoKaONKdeskr/fM10oKxwlO9Slm4Mb4mB7yd1X
kQiGJdXS3XjejFUoLARnqF/n9d/pdew2NFfFShsL8YcLtYna5/qohjtV22wZ5/LQcXOInhVQGaO0
cHng3pWWiW0+SpDRJN7GWOAm2Gs+K4dm6oyyzxJQ8cUP+XCFYRsEg1LX3IvOna0xXo2w01v9tGOo
UaNfQ/Fov8GCBfVvEvTQLSge57GPtSvt1YRlZ/QEjkpwaftBibZYzEvY2N5GPvdU524Yapa4263h
+e7d6UC0PdnsJO2fNIJjW3DtHqaI0EO+JaPzR0n/+CMnrsfdjWA0SUvP7ofzd1bEYPNO2HkK9z9e
P6wV4czqG6LeFg9QinQ8cW0SBCwPTm1kIO/znOQDZYy2VKOY7NdDNI8es1vxJ3Tpllv3zfH9lZX+
dVBdvfO8sSRXf34HfaDc1e9eULDgpZdOU7B+nhzsQxVSRlGUJjet11ik1MhUO7TVq6Kt/1U/erSa
sixaaNXfmuX7ajxLQ95k01upTXzbPwYhsbL9SCjk+u9baC3/rpXHQNYCbfuula2xdOtqHMRFlNjp
YvP89c2O6NEwdn7dOCyzFXFj2m0Ar4Y4Tp2PND75oLOeuIsSnZy2kaqd6WL6b27rbORYDq6yzmP9
FMMHTXRYLCz9W7SJtzuAW+rCUFVFE0R3uubvJhBSN3W3wTHu2MSLtHI3HY36MxBDSdVHEE+iCU/U
sqJ+G0Y8s90yCZ7pUcxQIR5ky2Bm0UX8eNMqxGQWW4ElcnyIz9ett5nrMhLnMGNs6xDCZNv+MFaX
0+BDNfZbaVgMmcIbVb06FtQT46CY2Oy0fOsWelHdslRbFuFhIkxwCJUD0LNCwT7UY+3xVafROs6y
U3NIauahOtnkjEauarG2bCuKfxUHT77hMGNZ9sgiq6olrWQGGl32gxOUxp6MW77eiM31vZeRwtQb
H1Y24wS0rOmWLFTin1gTiHh92NQOZmO10s0EWJbhYgs//qBLbjNWbojFhiJmXUWojTeGJQOYlIU2
cFxcM8RsA0tuieSMFl36fVydeg2whcIDKWZbPcmpvrvy0V4MKx8n1uBSrWabF+gxJJrgvHN8x8Kn
cuTBb2iuVuwlTfijgoZsmLklldjyMILbs7H6Ex4yTY5/jvcLrsV71HM/7uF8doH49d56udB3tVnC
wXORFidQR7pi3YiJn++bsc+GKloXoiMwXOOgSzkIhebVxqoFm1KZAGez7iMq/f1gPmYrMN2wnBaj
dfrasXVTpzhurBcfQYj2vaIF2spMxzTxXi4GpKqeR5kxrGYP+8bgB7ZvEvTNqwm3RmmruCfNxmqY
jNphHqcaomtXAvkjouIPF3l49ayATSFRXaup6SpUTYjpG7P7vAKi6Gk5EEcMG+ikTHwXzRsWhsyo
4uByT2JyFlnBOjFz+MyZOfYbfFIN3rFVJtZwSbqcNLKBuJbocZUSO6jmjubtrjlvjwuwzDxaAO+N
U74IFBkMgxDwjuNjMNcYPi+zDQVN/cEbexm5Mi86kvAYFjVGIqtwDjBeRs2weyGXapRyDE1+Nho2
lmsLLSCIss+6MaPNZzYBRkWWQtKZG2Lfdw6c8RWB+OJKU/eKRZtYFaD8IakwcQ46imGCfY4GddmE
La4ATJ5h3MlH9y1336s5cSbWvGzTYVk3kZtyOQZiaCf6vtQqGF+h80NR9X0RIRSvMAn10c7cy5ZW
bm12cNtj4S5EqBSKyLgqVUdmKgzmeLHJzippvq4Vpw3X3FndJKrcFAWwaDh4wYNPIzhDq7isx2n2
aUG2+icdAVZSIKBcWyiYRcm2oGbOeaH5+WwU66BMCjkhsH7TgJb2djbijraOAt951/3Cp/gdUwCB
aiT81PmJsfm0v2zOfdb0YzRUGDMmLqcMFIxDn2liE4Qtq6eXZghupa45uRq+YvhFfX5KeedtZslL
3vdWgkiwwimNDj8miatVRGeZ7ZlwKjudFaMz7H8fvKLXmQfcGsrmFbYeEe33s81/zBUqjbFm02jH
vfr+g5J15EfVyP9hLBk+brPvPzjUBhM6Bdu7cNzkq430BtaNaL5GNjPsMEYuXNz82U6qEmz4riGD
WS8EP81Z+/1i9RtB4SUO6AJUJ0w2Me+9fhuK80+nXJ2R+plzQ5IYC/sDgAy9Kpwwj4kHsVAKmzar
3ySHTYxfPE6j++Bf2JgQW8RjcDV0ZfWD/W72Cvq6fMWdRTN6xYEhEx/xJLzpTk47deA0UBmWi5Hp
ah3ZS6+ggBtuZUJZKQBCXfPgnoOWcurp6J2xm8ZBg8AdmPWRTRAJQRNc153kNy5QupgO2jeF1xNF
n+IbB33Gceo7j0AY3YWRe8CYbTQ6LzPdAGYrqDIL+DBcRH8so3kxyeOm8tiWGrdqPrPzjKuD+34Z
HFwss/W5KAF58mqxZfswtnHvTGfUFCzTMu8zPXQmvu7IDgOl34j+qyzGrnGWh/jBZl9Dn5sQ3HTt
4evnIlIs1i8IEar6RoN5Rz9ph+LE675UBLqX6o0XcCZvCvD2QBoG0SSsoEx2SzRTPRN2p+LpX9GS
LkYU9D3Lc5yfAwzk8S/kaghsD8lE8aqaucV2xvzqprAHj4+DEMZNpsV0DRiB3Hi9OmKNXIx/P1bW
AZdvjREi5noBVE0NOcj4/ZXnRy7yReZkNHMeaxGVOj0u0Xy6Xc9ngl++V8UTcVOeLlhFay9rWQJI
ePE4VP8KXjn2dJ6RIlaXUxR/5SX+Mfn8jsvtzTiI7qh7ZbO2lD1NrLjhFb6OU6rfxlm+C+LtAIcl
XLWaoIQUcZQUkwIOauRx2aNk8MYJpwFv5YQKmPUFCz9fhTHzWOjNsCfPPq9gyyTENdVZ8lXMHeLe
N16ImG49pytJuFvkU+H+P/xW1hCD0bGMw80vjGOa8xomjg+UAMKTS9CCGOms89AWBtWktmVPRg0T
2zSvVC4TbGNZ94G3nCZxITR3wBPWSx9TjCc9GQifg6thgD9nCfcI+Wk8hPXMH7Rko3NOLjoRlcLd
ynPnHX8m0Jm8JEaJwW2rx+sUbiXYSIfZiCmm3qiRaqMAHDG1BsWo4O5s5joy8oEkSQGGepnIQpYO
N0v6IlMot0HN9sGMyaHTEIUDKh488ZjC5cRylBSA5PRxSv0szozLlqwBAhmqxAA6MUMCn3qh/S9c
DXD6aKYmLSjmQkZmlMhVTQcwJ2MoRR1t5C71gxrHkYQwvJsrvaAS57Q8D0X0720UIdUhLrrRQmke
N3I0Hi7c9JE6Fi+S6BceLkkmQOrUiYTKn5nng3kBF3ukJmBWeAtkC0yG8GKYQXTPBC7cx3kJNk5Q
nZe/7Iw2MjaBHxIxko+yuiYcvAsdCYrmC6ZFc+RVdD4angWx2Yprevv8Q/shTt93FpPj7vS6GomP
MLBG3HmuogajtY5kW45WlRaRqgjcLabJ78esiUV2J2dT9cphSJKATO0EVi+W7CzeBmeLSXsWhnI8
WEdeCAEX5uNiJrtcP0WLQWSCjEue5YGtSdeD1XdcVvfISEZ5s69bQkLS5qzn37o5krgW8Auc5zSh
kxveu7Jnq/PRX3YSrMY1cXU+YrgNakWK/GPIoeAykuPEfFUST3KPN4EN8nXqu2otVYTFko0/CXVh
HdyX0uNluPKm1Xj0dQYjdjm6Ku0lQ7X3TbPqP76zGW0rHkYx52ZnfOKGV5505HnjYirtz5gwo/rh
sp5WQUt0dQfzoJgIlU+y5jgxqDy1eCEykoLnc7EZxw3k2cjOOaFfH6jNliUd6sFJlvriTIjh3Cu5
b/fhwuXY8Jzc5UCOjX8gECpBIVHLwVzkkmma2D5ic8pGYDbXQ2O9rHGpTuEoOoLMFIBgs9S5zgpG
c2WTPfPW+NuAs/ecx1Vdmx7dKwhU2NIEV37Ummeuw3R+aCJDprDu1ZyOxLUFCV1ZBAxsIcl2ypbW
FI3jyV8DrC3SORl7lbX8xI0PNKnEc//BZ3WOWk98W4u+RVCNJvx9DW/YByO4nzfiSaPEE6KpXrNN
6fEkk0kolWROtelKVs9pJTnVOHSf0WRiGFRiYrkN3SeWWuX7uCNLNgxzEPJKNzgdaJwfcdGkEXUg
7siKr8/9rjtna6WnF4u8V4ZEtmAgj2uQfp2tBq4Yjvx+dR3CFz3UhjpiN8/+XrCK6xRqMCXgrhU6
XBw9xQCtsbvzi3fN1yjlyZNRYat5lQIXw1Q5u3j9jZeCTAQWHsvFJTKZeZCLVxmxgnvDMFZ5KbFi
bLVscTjeWWL1HOyxJxTC8SLT8HQP8meu4XG98TdjcX8ADVbZYabxM1+xnko2bmkePPbKcWp0tmrA
3FaFjvOAfvFiwi94pdYNI9urWeEMqja158+VsTxzP11qpiIvyKeWoanOplvQsQFMkdXIyk5hq+Zk
ugXmbaxzJdoUm7394klCIC+LfzinSySXkPhfZwDs6CmJVn9zpmX4aZkVXEnlKvqCuyCZpJXXmyC2
iKtULPl8NGw6urkxbgG2DnzjQBzYUFEeT2+DZT4O4sIUs2hKR4JkMSshO5s4QetsftCt3Cp/MFyg
ZjcYyFsneVIWzWY8Wow/2fVXDZ0C+axjTwoohY7jh51UJnDjxR5li5AtHrYbqxFTLx25eaz1lwkn
fcZToCHmNUqg5mae2ZBruhxPVv9yj5zGhTXu5jxdTTtw6WaiLbggtyS6nbhHsSb3kHvn7HvWHNg8
Z9WDePVNnLiNpxhADPPx5CngTgyW/ZVm6UZrzI356IzdgyUmZtXxJjs2bkjfDye7ZNIO0SG0ErLx
X0BAy282ilnvC2meco8alDFlj3/1QeonJiW5St0pPRPpJUW+WmwZ2XeP/H6xhbA0oukAzUULb4lG
QamaoOHjAbSh6oq3dy2mOgJpGsB/L9hr8VGpzJlqokyQUllvb8HmwZmPcF2MnWQoLP4sG+DRDt7i
aXrClTx5W0xMQm7RCRWB+Q+/ZZJ+se8EmnuTh8hK1F3T8RO25IQYQ++lPF/4ca58bjwCDTxI8HyL
UaJ42d0ntMx1cCiJqsvhwtKj7QMeuAmS4T9no1vIGIX5xlhvpEKpB2gMReX9PkmtR0QNjwK26KUX
rIVqduTzeB36mvxjhAEn7utwtMYjofTAw0GqFjYK7l1+2Tjg24LSHHnmFA1eR6OrGKkJhwe3lis5
66PbZyeyb8Jycb5RMslun4fq/6qDxL1UZ8Yd3zzzhyGLYJzw7uHw+0gmCibVwL2sZDaYzCcmLNFZ
cFjLWPDvvDDbYCrG4WbuitnKCz7auvbyqshkh3iUVTaM7YEadpg1e+c3Os9sHIL5euJ5XYMKDq6Y
XN1NufsX1Bl8WpVj0xnZFvsnjwVO1zkdNo6XoLai9txkTiKikuxWDBYvD/nBx3dtDaB+BEIjzKGt
jrP2GlN0SrmMr/u0JBtEhGkR4l7IruYYhkQENERG3HYSljITmEHWV7FJuJnfDLU4SdbJFDZh/Szh
NhMtnaoSo1TvHDa8POx6bjdc+dGqOfwErB68DL7QM17txmfloiJiMtFm77lDprGcDK+aOK3eDGPx
g3AY2F4ChZxEUr240fluXCDBGI/WgZ3RjeVKMl8czB4X37V4Wy6TKvHlCHc3lXN19OsFhj/4sjc8
YHnTgzl04H0NLrbTNumWVtl86QbehV1Jj//+orN8IJEwXSMKwJt5a4yuPFurZ4K+Gdv36B7uqIM2
elHhQeXXQEbswl1FGmsmiX+GYHoG0TB6mRO5GyP/SFjKxpq4Vw6Otjpy6eErhr1g1Nd7X7PRswEG
+VZJXIrbPg0eVAEY4Mp6A6iX+Il3eQQfzgc2o6bPjCxDxF8B5DCVaApUNFGcM2Xwr7kvSh8gSbLw
HD0xSldXXkuwvDdtlazhUCr2wGIL/Y9wTAPVoTxHVp7SrWTBgp7mFRmUKI3oRabD1osN8SNrTkoO
OS4CvkXIq+2a7KmXaGqW4IldkTmkQzEboEgDBRzlFNKKK1LEY6CpkNMBs01OU3RRaSAlFfytnvUL
/uROwhPr0tmGFvKR0tzf6pc1u3x17nan/U58dM/Bud9XihZYgIVl/3qthoj/G5fk+Dq4X4W/i2DS
shYGBMHTUQ7hQTQ9C/UgmEhYNA8hVDmtdkh+kC9Sa35zfc2FRfl307w52eXCvW47vARF6U2VzGzB
U/lyoSI5yUYN+2+6ozC4hKrjlEeheH/cq0b5HwULG0e7rxcilyZeg8cNjAPRhptCJe3rFn1l0n2K
71m+j5v6PDBY8sNgupv5v93MGLKfgo02beM0MoUfhlYeompAZ3TXIF0bwszNjJvFMpoNMwuDxXKe
nIFvB9IsMI29erqZI0DmyBGgseH8wLTMII6QUbLWlSA/301f9zJL0/3SpjMCb+/iJ8+E3kkjbndj
LM5sKyUMjaUq9im26ZhfCsFYVq5yy3HlFHTrzLKx2DOgCU6QQYY1xIPpuxeh/P1GIJCr/QL625Xo
mgfPmw9Pll5f5QxOkUGVlIE7n8WszpYHp445SxMWjxy4sZhwZlEXTazbvm5WR7h9Pl8ax0UnJBl6
n57jmuUgYLaW0WYXuqGb8wdY5wwjnzRgD9ogQR+O2od6jiLZRBl4JyZF8IgM87vGpO7O+m3Dp1y8
uV+oYY4KFqM2b4keQ18N3TWzdDk1I9PGgOnvRf4bZs+A3ZP9ecKb6tUVLxJ+7EEk1ZqFc0TgNQ9z
aR016R03PkEo+e7mUdI7VuZsEQKOuiVj9qMyOgty5FPMWnfkOLGXkSenMlUym7yFUiAo92t+fVGG
CGuO1c9XkmZwIIgIPY4qykit63I1XpVcXHisxmJoV0nYzBwbgzTFKglXj2BxnMABGm1gzC09mDmw
HCFkykdse7hIK/KBu/ww28u76Xo+TLssSxmiDNIfmAzYMXyREoo4KBe2ya5fMxEYGoiSpyldolOH
NdLdDbxZW2bRsLkr3Bi35JmTm0ItsawumufdB3kd957ze3CIPBPC5L7xGxEGjvmxd0OQSAuP7KW+
lfyjCV3HYqEvuatC1hW84awNdqaLFuot+aXE0QSuN9dFWXUhPagbJRkIMt7Icg0MU5TMilWLhJ1o
ajmnuF6SNqNYo6Nk12KifA0FsNWgRooYVk3ZKnIqQ1mXOkhZZA3tQd8avCjvwk0ryjhoGsRtmFAf
VX7c44b+InHMxcxMvJ3s3DSU921SPYK+AP+TGQcGCwvPbbYbgJP4KEMMqAmIMHvBEcFMk6JZAiaZ
rmFSSAb80O32ZFDQUsd/20gTojZXfsNHfqhlzLM4AQ0jK+4L9dJdVTkghYwTNcohuVhcjbI0BfDx
90UNbzD8Y2FnpBaZJCyxM2aQylmNsbmXr4kBGb3HklneqoZXvZSwHPOJIhtNZwJQOK/84ddZwIHw
jOI63uROJwbLaxIFyiE7rdXXN2NAGCeITdwGCTitWdXuPr6dobXcLvWwUHFJGSTOshuOAoxNCtlK
fI89t1WRNYVjsQYaZdnt4cyUrWJiREUU+iee/hv9MHxAKtiGNUaUiMky77pYByka3klNfOX+4z64
fF1QSWgHt62dZYZd9AZjfX5JH03B04nxZ+9cCxO1wB05jJXyNeFDLLtpQjb6/7BMh48XhySDGmiq
rRa1s6S2rcBtSMDr3KJvtNOvi27Vt9YIaiWNSgqLSyVDR8Uyp2umOA48CZtEatTp/iY2NZJnPGfq
IGvnSaPOC+1cOdpg+cvnAM/AMogNpps4ig0zuROnGbgUtwX4cD3E8tbl73IXMpHHreLUlm1MjgXY
s3H3uOJrRtQ/OFfTauL3nncDl1L89mieOuL/9ZWyMprVpB89V04HyFiWZqInFLAabW3RfkeXN4eq
kgM3xdMdix1x5jF+sS6MQ+MtiJyNZfO1+xjKZ86Ngyal35qaTZ//LWDjvfl8CN3VlZOb4Qhr0Ex7
3D3JCOuXYIzGkQ36JB9ZNo/4ArbDJDYEl7bKnZyccobPGZIcflTdy5GIS2JmSXVbTaCFBmPs3ibt
+d4/amsahiqe5sWavIaz8+0xmNk2FvpCsKEsxnytLOXB3zmW5CLkoLjBBUekN0sYmOWKMrIaBGQz
Psz4vjcihsXU8ATpLeW3L27SQz4OjQrQ9aO2APOD2C2aip4U9lBjxLM8+a3qFsrL+S/PgE+qxICg
UDVoSe2kFEhZybHzeCFXS4rBfWiSqyU6F/k7f7rl/mHdkzZ+m63a4bM1cyuS34tZDbOnMddveR+Y
HitBBIP5/spjNhA4J2lABZvteXwsR1WqFAYZbBerpnilVZQYLiNV44nn2Sh8CcU47n6f3PvX3M5C
qTlPMWo6gPt4M6tcwjFjXmXIkNP2ZZijTwAsICoIDdRPn8cmYdwK2e/mkdfHO4cvqnEb/mrSXqqq
Z+LX5R4kIQsWKT7yNih48mJwiRYa9hbK4xQGN4zmPjP6anJKSXkIRyKwKxL3TQzrh3um9+RfSBZp
Wo8UxLSizK96W93CjWXgwvp5MreWNUk6Inxum20N9zbsdd9qTf7dRIZWTFev/zeFR0/sZYN65M1g
78kLrcW7AM9tYzE4WNpN0dM93jhdDmR9kLkDccec3RrXLEgmHaPZAkiFxD+0B/FpBPeYyOugMArc
DtgwljA4jqNUbDFPSqq5ljTewdxPXFB0ZmDC4VJTsAfoHb/EpsLDodpQUakSTL4lsxA8JjyTJ84O
E4U4RNFmSYLZtFCGAnMH3lTy1myjt1kkUUk9ltyzQBAdSQRZRCVIxpB7H9WrkUo1Kho4Wc5zDaCV
coS8NjNxubDAvhtFi88JRIHF1OSPqp8yn7PqfWJTenEwaVNA2AtrgizFSVqsaZgMxcseE6gpaPKo
mV4IY/WQUh/0JWl9SShAcGaNtgrMU8vOr94wv9lbsYqDEjsCTJgpabdrC7ybqpV11lonkVdzZiI7
dZop20HzwRskN73LeACabH6dqJnKVIap3dwiz+JFBtljuxm4IeTKoFhhV4F/6vm+kwxTqlKNosCs
pEJ50wTNVFLa48miFSNbmB7dW1+j+XgvttT4yA5EiJeaSqHE1MEV9MiLlueL3CKgHwZ5YeZeKrQD
1zmYSsiMibmarcg0qJ6lNZB/kguSQA7eoZltMT1cR7D4ep3N7kXrms9gRkYxl72Ue3daH1TX6wwE
AE1FaHxyfcfBeVp4fmU90u4LzQ6k45GLZ3CSjpZEFaz3aaPOs7itm9Ihc3AepYpflkUgfl34Ht5E
JTdU7aYCv/AyseCRQezsmTsu+k67MX/PAfhXJIdhN2w1eXWIqL/t0ByCWeV1u2/MIDL7RLIH9Coo
GPsZhZWIvbKs0IS4XHpPYeBGKvaNZ+t50NmYbYaMV5EfDwlwF45rc383fPdqBgo1FI8kMR3oJovD
1yd1NvSP4ELg+GI0q3hFaub37DijdNRmvOvopSyHV+xX40BxK/eWkSMkKupEnMTLQFJMezCJxYqN
rVI8wqlobcQPtJKBP1jCujQJE4mDw8U5DDh8jM1TE1WHwbwEsbIuapmklseWciHxKho9i8ro4NV6
r/axFwYgw+3OFMq8llcmkEVu9KSM5PvqB+udBdVoQs8gPFc/e61JZqOMvnF4g2g3soBwX3q8lU+j
1+Muc8ZBYlxXavGpSYqx+kL2OOGLn1+XjRvVZlPm96pVDSYbNP6rXMvUjF20kjjPsiguzvHfaD40
EKNdJbOZar6xi9km024Ua6jl3KZenGNw7Bpc3OOEcWIYjep6Oypg2RFY77vY18VjWYsZQuEyyEB1
Bo984XmfaQVQLAjT3POld+CGOronG9fWbce0VABxo5O+UW6v7ihjgGU4bHXbcMPTPy5mtcLRKY1c
QjU+y6dvDTXi4fxSvEDuPYy1M5rwNscaO7o7OtdctqMAc5PxQc40s3tvl263wKONUvuz4vNP1mNO
El622B6zzDRTLz5osWbAHT/16Ydr2Fz2vHvz789m0ln9REPzHWH/l+e6iAscLSuY9bl8AT1IK3mI
58t7bi5pUOxzSG6ROpg5bcz7kKz9u+ePEC0D0oThKtTzXCP+rKN3DHP/xhDOV8AK5ejOlsEszfRp
IrXRwv5Pnz80F2I3eHXX5cmD5+Lai5TSNX7c7fsPsfkkNqUxFzkJg6PEQ8R5GCoR2jcbzy7y1ZS7
hOozKMiKqz6ZajR3QzwFCx5W7PU+jmb3rMcyqM9IHv5OIlGqqpvQPAPPHygZNEvvFE8yTnVL3iXo
+/pr/ukuh73tq3bXB2U7ibbXN3ml58d2T3iuv164UCbn65uRqwLV618K5xCX482H6o9JukdRxgmH
e5Nxtw6+3fG4tP+y9R+1xSuRSCvWbqCGXscbbe9jYzFa/zUGc90kAWxSFI5hjcPzim8yWqu1pWde
0c6MT6A2L6m2kmfnHnFSoV0B1c2oBM9NV3eSTa4jN9YS0/N+FY8l3/6B+sTFooujTM3MH3ds3+p+
I2P7CeqhyFmSG+kHSaBCab4/np7/dlNJyXQJ2YywxfIxrDmabeORH3reO+ylJuKoFkB7hKcPnm1s
1qrx5fhoVhFPxaQMp9h7VIi5jJTY7PthTxDfX2L31awZb2Tkb/YCg+f/vSyb0Cyg4NHY2ahOvaGG
/IPkeSKElE+bZrMS6z/N70LpHUkpbiE5S5PFX5qbzx7C04c3ekk0txVFkiqJVAZkeqV0uBacz4Cw
78S95pCTgtnF9BdzSyehpbe3p85p9/GnWo54lWeoFIzB8iCGJs+5foIjEWn/82JWtdnsyFOqnp+S
ih8qruMC7uvB9yJqtviJ7VGUmWA0HWqIzRvfP8R5OWmnq8QksdVlxdo7x/v54Wl2vT0oxzJblMxA
NpyF09EoyTO0Y7vjPt//QSWZjlEPYA6yfTS0N5bQPZ0gNVurbkipMjxCsmB0ixCUK2pJ7ZZ77J3N
buqD3GzBd7OiiLn+Uw7x6e36Tz0diRbKLmqgGDZqGdhrCv39yV+vd6N+iSi7Mll1ry2tL7r+zhvt
eNo5XpZiuDQ7EolDGhqlLVTX8/D0JsLp9lmMFQs4lRvmTUCy4h5qeexfp1epHv2WUKckENFUWJ0r
usycFtt3GprSxX9XKrkxOltmsHQOwZWpj+G5Ag7xdIQOFi43GoCg16VQyIvCPY4+NnciPu8Hcphw
62RNuNw1sfRHEMa5bD3qKLekdXYESUOmme3HmsDxfPA3uzH54NnLZuVhWrSbq02DJ2WeN65zNS9d
swW1KE5W6GMK8ohnExXa1JJ4+gjBc0plLWFhFUaTs/Quy46O7c79WgSra7UIO076o1R/qtqYaVxC
PN3984U41ZbymTSPB9JlgwyuQ3t+t6uv2VUsNkI+uEKRRYl23+Kc0ulTn6suu5ZSbrKrDFJGm9dt
DVA1ckJ3rgGfzh9+3p3YwgKqk4beEx/CTw4ff3TC3tJt3b7ViuvsxEVO9dLL2jkdRjXXbzWshP4g
aVAlaxbzMb6WL/FnOyp5jWaxzbdMEr7sMpb2k742AjrjO/MsYNkfFwuX1tYfQnhZ9fFlC9WVkHRT
/pcambKTSbvz92nziU8LmXc/aM6upHQPymYVaoHyfTi1jedKZI9kVpirqQbC6PPiOMT6YO2RSE/H
f81KKXv2HshBxWtZda+5++kR0uwpdnjyn2msuY326S3/9ty2nGu4ePTMSbsGXqUXSG0Bfukne1cI
py5YpFanD4w8drIyoJOOvxTOG8Zx3eP5JhA4VL/uPAeUc0MOJ/jidAvqieThoZ6Ko7LR0hLMPzTn
+LTwQniqBy1RYXBYvKhfNGa+xn/p3D3u2+75WQ5mdeWWWzaBNrbm/LP+oan/Wb/k3VVSBms2pRZD
0jh7x6nXhddPMoo8LUlLtgwebcnRt4gSzsfV87db9zwpvbg70gdMtWpyrpeW69iKbRYRPE8uaQhk
gRRWQ+3pde3+vwM61j9YSq7oITnW1OYgY4kYY3p90zWPLVQtH4sliy7LYlHGPcshDs/l20sXIVqd
UZvVe3oBn62ErBOH9u4399KarCjJeRwcjlECiJ/tuRxvNnY/uxElVoBXMlGZHClTg/Py3SvjuQcJ
DRhUZHWk1SZjjl1jlzx+84jzOa/C9mhMGuT5W72UYFHC3dReu+PpDefXyJZmZ5ir5s+S/pdTnlu7
5cW2GpDAT3WvNYORUhfV0ymFc/3zXMwHFS2GzXPEnmqSSVRMuJlnPj3vP7memqzZ+WHJw0mufnvo
a0W62r2svjETJ2m0EPz5hRJDaazp+fzqaj3TtmHKMqoRP6TuSq2kKsJjqkOz6YXn916qbayRK+UA
2FvGgzItn7eMcyEWXB5k0wk6wYU8+mUY/ah/2rqfkDCp0zTYTrYFOYxoiS+VAh+7V/DBhvJV0m6x
48ayM9ktD5Q9OuLcAjaAqjl8WwQykZdsubMqrKYutWVfCOcexEYq7DkGyyoPnqAVZq8EjvP/jB4e
74g8e5Gr6TuvXczYluatEc54XQvi1Ze03UKuzVQ4iuyjPC3TZcQXvPIJAe1FD4vJ6W5uw2gkm1Lj
jJ8XT7OLaKInr4niscbkGpnU1cIinjbs0000gqSKZ38hFXBZfEtzUH7C3cPTGhgtuoSUmeITprFm
aJt5yvneP30WMxzOMsxIZhoU/EHokkWbHQ1j91KFV0v06dopiXf/z63bWcfHMXmuYIO7McufvbME
N3pwGltSRv3W3J7mLeHpNMrqvwy/kmKOtcvetbXzk2bLbzqZ2ZsPnXjZUXPdClniNkf3+eMfh6CF
qqhTmlVA4pksvSdWxnP9E3Zb8PbKSOFsI/hiShNzHG37l3BGfU6IluDKwaRBwYxqHMUrR90c4usk
gqV/b5TE4LnkKnyFyYHOkGIXXrDa0P2knqL+cajJyaCfkNeWT/3Lf1G/GTfeXF2jCN8e6pstN+Kp
az9WY2wX06L1g28dOSXsu/q+n+d3e6jYAR97HrDAAl53hTvzV6HJs2zL//jUh0zmETKwDLQQIy/K
PUM27N96Pnzj/pqB8TGyV/LtL7t5VwOyn7e+dlMmFdCTQmQsY3GRxnlq8Mv48/2HO0/uLDXE4u6j
+7Uo5DrGc+n4fDdkT0C5ivN8rOKerRTI5UBNYvcyfrSZfTDzZMWHy4fVpDaGwaa1uVbxJziksFO1
CjF76SvYvJdjYQ0P61660OMU5pSUB2cJYiYWJZmxmo4137H7ydEVamGhQmX0sFHzqtH0SvOgIZ2m
xi/1q5otiRY6p1iPwSwzlPtXcvdf4CfHbmLOrL0+svoWC0FVMk5KNQPz9YOfmok+KBfcNmne+k6G
ZPF0ZsW2gDlOdO2cvaktoo8uLV02Ks+4fcfPpaM9FRwYy/nDJJDyZtYXBneAfYVN9//zoFcmRIyW
qhIsnqvYPK5mAnb/xRRB4oU4mj2ArNxHy3CL5veoR/t0+MSnlSD+rh9vUbZTNkbMcqd7KmH3+uOY
4+hzJzMVyDUgWmm2jgT9BH1vQKRYvMnqzXLSWrrBAKXYbFXxvHiP9ai306tsDuSKiy+fbKp2PP7H
+RnOfVh0o3nVD0RxcjgSSMOwnn768zLQN0mZW7zhk6B8sk0h7WbjT/B3g2qa1SWhOuVBUPY0yTfU
Rz0/gZzO+79di0lUY1r3dibB8ML1J/v/qZknw8tEs57pE/3gVik7muDzPPw/7yihmMZE7irp6Kgt
fGIfAIefTGAMBArScVSrFB7+Ivzmxoct/HyIbZubrAt9kk32XlG2MQWMJ5LDU9V9VCCsdUl2KJ7b
qQ88RYuxSa69eTk8ju1D/Afx+owyykpA02dX3TSYU3h6lmsYhgIIitHLFMc59JYr4XGOZ9ZN6F5O
UkoHk3G8DO+hU0aoVOHT6gvd03ZmtNpsOnH/KTkYGWbILi5/Gd0cA4BiHh2d5d8ypsks3uIY9uX9
gvk1R4KDVVlmA6lm5RoWWyRF/cnm2VzU3u0FLWCgrl+ljJczgPG09vwV5VGrMZas8bKofs68id2e
BBzC8+Sw4lf8maOYE7GG3nN0yUFs9gjb8Iz+NkWpBHJi8R5xxhYiKQL6FF9g46dONHtxlcypjuWQ
fBVNaZWfa552nuc1phpVNxzl8IuAdDSxXuyfu6/zGEWFkXJQzRtulOlwlNVSsLv3AoI0xZCpYy0y
enTVfxp2ZIMGps2c+KkCcXKfdA6ir+upA6k31hTwuGf3xhfwd9+/TaMrNY1KpmwgFHvXIXXP48eX
eXiheN/cFaKJs23ns3jgcC5cz1vHsZxXeqtNxuu31AhikrGdtcfmip3O7y5a7CykK9EGIJqiaQ4b
TzyX8PwEe/9fUWrxX2cnZzv1aX65YGcsTxZbBpzQ710MDNlwajmkU7sXnm7AvgatfxTHMlk+vRlg
7z6cTzOP0OBHnZs1GY8KHhHlaJuiESND+Mn45EA1yVON0clCQoyz59Vki2Vt8YOns0heUtfgk2Sf
ZcweCX/UeD9h0R3VqLlRsXhSsTeYXECG46laph6VzCt+K2vmoqGpQoZEyNPJnau10usZusPSsmCP
vlHSYJJVoBD8IbwivW0H6+iz7A5MVmHzf3XhmqoVk+Gfxk2vcEaNduq9E7Z8BeutDMAPzejqFQ+y
lL7MAC27wyznuBGekMP4BPuExglgrLsF1SWG2yafyg3Pbzl2T5QIs5SOljETVAyL/lvj088/76mN
jIYgJeM4d2KfWKiFTBma+3/aspsWlh/d5wSS8OfQ1ehB33/CT+a+7VDGhpSdybe0+hXepJ5ieV7u
BxpW8TvRn8wex/3lzbrBfKuHc/v7fBRQyDEkc6c2WaE2Pb1YMFH8Gf8Nz1iMRBY1q1P+s2zecjK5
VHnF+rsK8h5FSDI2dpTxQp+NkKE2qn8dX5zeTpSjivXZSsYaNA9V7sTgdUb4KYe2/nwaLyp52uyj
XLUZfXKcmrSGdu3Edh6rEKziCkFKdbts/P2uq5lSL2OPnU5YxJ7LZq0YSRs1FqNnb6cnxkZ4JpRg
tXCpK+zFXQIUMxr2Kir8rP5qjgJzZpk6t+zgLyf6lMYuvKBNewN0XAFFyNvIgNQHhTeIPtrtObcn
BDOci3H57PTSRYQ6qg/ZQ8lpB/uT5v90JLHYnByoyUUifBmcu1PmU7/6cpLF2ipYJ+EFHaGPMvhw
/f8Hf4CVVpeOC5J0/ijzcd6byJ9u/z6/EteKlB/xXrK53kZ3ve9OG8VzNVwN5mw9KXJktqmZWUif
CcixO+5pcwddk1009hSWO7jYK/jR/lx4HoOVGslHsHLx38j8CRtp7prpcTw1HaGZiRa1qmbVKBGy
iKSS1TVJbgdmdcJf/DUv/LujZcl3bspm6b0/wz9Pp5cbVHYWDT7IW8ZytLgeUwkvt32ntFeEOJix
pGgcPE30PryO7rsn+n/sXqswVK3YKSe395Gupk8xn1rnp/d/4I+eMizDdlkd9AKBOc4YSvcC2p9Y
Ez7iGSympjMien3LbAFzOv3k8PTkmUSILgri4e4R92NvIGIVHz1Xzc38TpMXSwZTF6TUxuQEOlf8
n8/cM55Z7Ckxk5Ni807V/2geSKX6qe7gaMPspnGKkHzezFxk/+A5ev15rvvDC4uzdrm3m2Oq3Sv7
302En+snnmCywRJfyuIeTYEvt+kcntuWZ0TDeq06/0maQlERrnKkf+Ivh5etUIzRwe6Bq1ikqnIs
ZXgWP8VzJWD6Rrl0q37q9Q4ou7bU36b0b+bYzc2YKPJQCeF6dd722fqcmA8Cc3gCoeu/kg2xQ+/u
hkmk76D+G3dvfF10JyA7WhayCR9HoRg+BSWp14cooQs/6fxcJx+df0T1L+de2Ye+snGPzXYdf7aV
mikugYoi/n9IlrDdmfykJT2Fn30KkX2jj/slGtM6ynI4pxrjfMGed8CgqVe0IDnH8UgBlg1pNM37
K3H9pYvrybxQtcs1zHCGPITwdNqG8DqJ5IrRtLoSDUidzsFlKTGF8qIaeBIA7cczHQGDdT7zoGlg
bPQfL/yZ065AM2olc9WSlvF2P52fveDQstgx23LspIvlFPORSLEBf57KjngUQnovkyIBUjJzniJJ
ueWvn/qX0IVXPnJWjqSdZCWJAFZT/1xE9jSxaX5nZL0x1CXcMf5d7Olo/pkpnKe/4aUglDmNvIYE
P5hZLz99Hxoov2FvnUl84l0rYIfJB0Gke1EyckoHVTo8EZcbFLD0nlQZxB9z6YHHZJio8Qw/h/Pt
GIvBpEw+8MAD6wCD0ji7hgH+UoXa1R1ZtGef9xSLyfKoc+Fnsa3ZXsqJbEP2YNb2hSRm8a7imEI4
fvpJ8djeRZ23xN+ixeyRAiEvCTMlSk/cpRcKCnkSfPKL+6ip92UBKv66my+9VsBhl88YSapIgEjh
G5fyED3yOp2IHuHczAW3CMjR0Wa+hr5LHvsWNxfOANJPtnLtPzhGlkoWTApdYydf/8SB0p9Tz5S8
ZBgaN31xqA33LvGFtxFPrWj9yspDdE3GwRTqOaWn0UcDO50Y1EQ6VG8yfVHGBtrDzDO7e3qVEF5B
VD3jKl7wX9O/ME/EP1Dsnh7+JzGZLTGlHo2eGCHgbczHs//T0eneASRjjdJyOmrZiALK65TzmbYT
nqUslhHnI6xgNHT1XZ6zK0ZSOI+an699kTFrLx1ftBewzE8TQQ/hVIA+n562/crfNpJ9kRZ5bpdu
T+89o9fhJyK+IivkjoZ2DV6zPE9rYvjZz2feijOfjX9lQujs9yj28dRovapZNG+ZXbRucbc6RJ3Y
f5CKw0/ICKp29fyKBaFJNmf+1or7LP55YvQsJRp0BPIpjtp3os8lNZYIT8yp7kkA7T3uKIse86wz
6mux8LXpaX7wzISOdM917bFyFVX/5Gg2Byk9z87i8zYS96mLZjCD9LOm/g7ezTzpv5838mTyY8TW
asPsZTNlsTnPnO3wquZNnWEl5uolJFZE2l4khhBeZ0e+pEK7oW5mTk1DM2xh4yGtjmeu0OutTJZO
RrqLebEF05ArPHhvtsJL/Xmspj6YK6aRCGM/OK4/hUYn8zS8aQFV0l7mYEYSZVSei8DssOPfz9P2
M/9KMyefn9rf4CjB3Ey6n55fJwHOYhte1tMu6a3GUHgDc2y2z9Mg5em1lFOh/WrQDEmlg7Xy8QUx
PE3Tgpn6++zTaPvJnye0L+lnAt5XAdbUedT0ybWGf3L7WfvTTIGjNdS9D3FSzRiKgzlfjy+kg/gE
x3gwl8UDWqylSWAY0Z5CfKF8hSf+VxDXJvjEQtMUXgM19XKD6n6igWwiSaP6jmyFc/SEFbe6Ntuw
EF5nME8qGnk0cvpCF0xz6TG75hfW1vkUM5gi2OyeJAI+hdH0sMUms0f1fIZT6/zaktKLvE/NmdEi
XsQiS3146TnC0/wgq1wWgViWf2KAio0qYsELfaBpXXzCPtrEQHFDg7j0hr41EEZo5i/xPH/nGZsU
JW/iFTkISMZtcU6vy/YsJFJMkhn8cC/yUBPRiJ/0b88HeagGbdFiOskAl4xEBGqLW3htQZ+FHFE0
q9kTHjTKiGYz2zXy8eZDnwpJiR46E6upgFHjGpNZ9T3xh8/Qe6jjxyCyqzxQ5TGXo5nXpZCf+TI/
8Z8Q3UhoR5BPpYUMDuYEU15EV+f920BDu/+umxTww6F6sMzOn/CHjmKaY3oDq8WhvFhsmiChHJ4f
lfbU2Iu5VIExmW6IQqOclUQTy0MBEroXJLCZqizuRUCPMXloeHjO+fmN3ROPWZoXlalS3dJzgv5P
VvqoBs1P9L0XCbD+ubJin/vKJlMgeEjHkD++oKjPF3SWhbGzx+knLGL6z/0vmo8QPZ7WppY+tJR2
31TQOYXwE/JH2445cdayPXuJmYoVYl0J6bXjjechYLGMwi7Fsp9sKWZjZSfZ8YbTsn86UAbj3lcy
wJQ8dNT8aHJ47jvDSzdvkhWnvEblvNimFHKlAT8BRy2XmmKJYFbxvXNQicclF7V151nfmQTnf2jX
T7oZmhZE+aBHT045P+8vJ1F9zWQqbmMAMnxTLt+WrtD9lLznu1LS+1cJ1wfLeI7K/4nO/jp1ofFl
Ad52T03aYhGynHATPrQW5EKd6OiTmpLNNdk+LawMs0u8koR9xV+5ucc5noHS26eOSzyKsNTyR+oL
wwyybENSEVQExJCMDx9WjRHG6D+43QJTLd9VJj20DCK9MHnu8BwjsQTY2k3+Wk/a13iwEtLBTL1q
3+oz49tvkYmuRU3s3J+nGHnnP1aFBq0qJ70R4kHzlZ6syPQVDpqNole/w+mdBzVJm4mMMG+KqMPe
feEzvBoHklm/qZrhhzoUPhAF/XpF7DB+Af9nWKmZ7eyFTEahuY4mtdfsqY8jVY/mhwhi0+i4ZxJd
sayna0l+R87lb21BtFn2PQXnJE7B23IikZRPA0z94wyLWlMS7kmKJzqFA/F1Eo0sCtFx8WqXjSpK
vHdLaT7ue8W+dh27p3pdmSPxOdjBzVAp/GPuDxW2erJ4zN8bed4iGj3z5OiheOdgGIlIg4j8GswH
j5Q9OMHxXMrAux8gWmHIGS3xGPIl23Gic8wn1OXbJ0DxyZfFbuRmloUJwTjXmdbGo2wnuxzP214y
tsTRoCk2PQ4GWJb4OwoSvA+thCmZM1fbS+ZmT67JAmYEgELoHtzA685808SK/nE+BOIBPaXjgOtp
+i0H6tLT3BDxy8wZQ09cpqaISfVbTzg0NgA20X3PCRL5Q4gAxTB84K48xi6eyj/ju4XQkpLw6MON
kz62An7hQ4osqyAbLewHWyOdD7sT1r6pYAelkA9Da7zAyP4BloUyOU+axMbiGG54suSLB4cPPoRc
5oWDWz4BrEWYy4VvHqeTZitUQ/h9BiWrqH7CC2RlzyEPM8ljUagsnJ0uhwboOMEbgye/nFdBPqlH
utR1RDZrRjBU6M51UFUdSu+7v6slK5wQ1J2JoSfwAMW9nyUP5ivcjoIrHWfIUQlrZA9DWvBGHqQU
j1I2bBGjzN5qaf+k/v6feDFROR54P6vSaoO31AhmWRcZDNyfT89Kn6xjZ/p3YafDJAVpNOFDm25A
JjrFzKVlInR+lNQTxUXTMu6U0z9v32XmDUBGmcrg2ZLXGwTdqaGpfUvj2C+yYVcC08Vk/YLRgQcM
9dwL4Ti88mlPuwDBA+oDBOfBt7c694KZRJYddQTRnQFgf4U8M/kP3pt02USuiabXUvVgKU+d3+0Q
wyufQ0nTuFSLE06HkSasiHWGE7Oe/e3Jx8T1/fvPR341qY9UsLOGZjADQnlpJKRiGgGM6cUBJcbj
EDL39cE2IZyfVya99zODyfBHayrx7CCQfHZxlNdMEadpANyvxRoF/IRvh3++SCHLGNvlczxCXuGy
hsRP4fcNtDFNyKCQMxC+sLglxAGjxuPcP6Lpe3l+Mt420KoVYRRgk3DzRq5kmkpLf4rNTNw9VezV
FzrqvnmGEhyI7oiFiMOpifVarNbu+77CZ+ZO7x+CGNixL+ZVDzYscz7j6hd872fT/mu7tJdBOSVs
+eJGF1MUwIPUXNOqGV08a2bCocj3l0Xk1Q0r/SrnMuaJpWLHysBH0nJI9+rjTOIwU2GmnHF2jExE
Zjpt/kbXSiTcp+D5xOq1chI+yL083OXnbhml2AhHSfG6vDbzlwZUOOwlV/aMcVZ8Z84rv7eXha7o
9HA3boHL+EKrZa73Ku2I/LVXBLoq9AvZpBqEVSnVMZIJO/5c14Tc8mR2e1kKox/SOg97/td5EmXY
TTw+A967GL9kXhWGCBemqdOZEoOltbSNW+xaJpUFQvLhG6SdUdAsQPALvMGRUMM3Pit0N+xorNF2
Q7MWpN7uGRi+BotU1FgQ8bBMXAc/b9nlVCG9stC56zLMASX7mC16DF0NY/X6SSTcyxAaAluzh9b2
iXVifMhBJ8pA6ZYsPC/A0hnfdTOlWTt3PQgUmgAoq4N1I1LlQaHC/hkGrYlhokdMl060iXBIu0I9
wDNJ5w8NlRnoiiTwgRnSs+fpdYccOe5Eyrif5NhjI2Ov/viu4uDaNDmHVu44BfITKy2xfmXB0jPI
ibFA6kkZE5TG0jIIQjhJCL2kGUVVZXgXKLQRidbD0qvIstiwS+jaFuzs48alqLotSYmMNLz3qMd/
woXMRRDDsfYaSWEIrvjVakxEyxjG0W1KcE8zYyZ7+gJs8ey7HOIBg0T3sWApwFQuJhlANwhz7KiD
nwtq2p6kL7Frvc3wQMMH/JpExSCOsBSoOTi9D8vVEm/d3+BUvR9+LvLhLSThbooivMjOAwGLyFOj
vGk6Na2mcOhOFJOJASeFq75Xul1kIYjjeDVqSx8qaSScRnn7NZg7S7++kExLAgzMOxHNi9qx7yol
sFZ+JwGZr+FVFIa7fPRJXULkndbGxShB28F2bAdnOy4as9IWjLRN8Ql5DVh9d4b0Ynl8a9Z/S91N
vgux6jXplywoaUC1YOEyuJTsmrWPz7rp0Ohx9Bj16BhQeGXu21ywdDOjDQ5TDPPU9I37N8bQXEp2
jApQwXcM8zpt3PyDREnTnJ+GlzGGdNrDsWvkmWmHF+K/gxDZgnAfjYJy6nYzh9RUvY1EX7yHPnyK
9Ab/8kcHC/1Jace865Ov/bSb1nUnaRkxr6E3v5cswCYvNPSlrqbvp5TT/qA/m0m4nTT196v5wF1o
anOxOcCFiRQVYN13P338M5NmpRUKsNdVAcZRk0y0sVFBqJOwzfgyxI/xJO/H89tbHiMyHB8Mk08q
JLpq43d0zRpcxIZVjG4R6AnZYz0puKh/guHv9NNBnpxf4u7wja4bsS0HAFdjmZBGECTGD9IwrLOp
eooGYUepdkzPQziP995xAfjw2yjgA8/DjTPs9YxdhEN82LlGH637RgLFRChZkTjYEhbGkwA+MZF+
2BHY+MQLUyCECg4keiDDvTBEkxP4XlEaKTtW4dBBOuvRdhtu3GW0Wx/Vd2JCCidykMbQisBzQ11v
ae/Mm2TSAZpgrkMcIvwjObjijnh86rkDDkcd7ihhUjDLTfIztBH3u6KsUtzd+s88voo/1D/quV4R
TEzwj0MUxZldYmqGo9H9WY7Zw17ZD0gdCLz9jFro8rK4+GKjFm9uj59UmbPdYfwIA+pV0efDbO32
AOgEh/+kHBZFTsezECQ0wySj+7PQuqpeUEo0GTlMFszb5VhAh6HgsY3rdL3JxRYXYDYmu7x4OF6M
j4ngSmwnAPFQA8f6UCGAAQuwoF7itnFRioPlzmRFvzrinOKrGxb+faFvL2MXWfQlxID1vRuDM4kh
LQfpK+4su3aQtQC7yJYUydb/gruOvqGo3BlHc3k+YYDxRAM20d2Ne/0Vn4KhNvj5OMMnsdrzfuNS
V+1Bn0pqPnd3XynYzNGOIuCaHfHKAc/QPdnB7BNJBxFyAHWIuywCldAxoOkj+NQxiUOLOZ6lZ+lo
R3PDRfkmwLeU4dGl9zjLnFn4czrTcBy8aaDYQuk+idwMb6LxBfx8JpXzAEJ6EwW2K+ioK21GEuUZ
hGcXSWJ9fmOCWM9MF4b05LZmD5bneOAnTZoCm6WRF4yjmylcsX8hEitZpsir8WSOx0pkmxC/SH39
sK2FFvrkkpAZZzkWoZZNLfIRDtLuwE6DYy/c/Y1cirnIRnJwH8N2x8nP388KFinYPUM5SaKkhS0D
yopyILNJbHLYT5HnYSrzVrhVzIpxNxOvyHWLNgIgxGUnV4Z4jiNwVuF8jwwO/p0LdFFeFNMdY8sy
aq5fDE+DwFqHkMj0CK4G/7YBlyFBjgv7v8Bvc7sFd3ehgIBAIckjmTgtFzmi1TeSj9lJPLnbYM1u
nPoRgiMOt84oIRNBcLSSilDs0iuPMh5FkHiY6Z3Uy0gmdETv4Hmd6CHL3bgKoRn9no2AgbWM7DMG
VM1sZfDUM9NrUBIz+se2aUyhO7VjkluPHN0R7wOAUtg/sQoGBScxOcas0eKOgXrFctjQWzLcBypH
ZCJK0qr8bcIok1NR9uK7wi/hmRfEPGcsoFnUG+K/b4EY5Nwd558VLLGpH7yqonP9Q6kt2ErxIzcO
UFj3FomJb6eRzzE/PAZYPZMRC12nidZEsmlBJysDMXA5I/kVOEdC7GV5z71HIbCFJrBKqsUrXXFB
om0Au4dlbDaiCqswyHOwiGD8rHXjBIWQNHAdNlaSxqYz8yG1DYA4IKgYRN3ERbsC8gH0gOfY2ISp
e94/HQqq++CDqbdd9yd/OdjN2RSWmF1lf+DW+UWSE8T/GvKsUPekSNYeUZ7RgbfkhlaH6dPhP1j7
LyCogBsuuHYPl20tHKbZGVou6fDCSK9aZjsKiiz/CRk9ZgbSRwW5kcQxvDqfp30h+pq8k8qtIDzG
KObL6vX+PXkuiudFNKhZ+xTxDr1Tiolyg/FTvOYTg0FzNG53bOgDprR8kVV+RKjvf10qoI3i46O0
GuhYc3n2fWw/1lig3K0iVMrt1bKLUA+u1t4eu2XsdmeHsHcQeOAToTOADoSbwzgphogS+pj33JSw
j0FCaHWQCPzKJGySxpXowoF7MYOZiioObqRTn05eWNE/emqIoSjxFJ0ZRVwaV/bvaPs1ncgKyjs5
wVs53Uw1MC3EtndVxDwfJXLqaQPUy0eL86Owc+DjsyUhz7lO839sHYuL+DG3W0inSGW7aCLrZgrx
RYwnjJDJlbQs06OCNK5iEej9jd1YSaE74wXH2WcoyhaJ9gOGxbcIcaf6DT292QjErTsrTo/4EZ+S
cMvfNsaLSgwNQJfYoSI6SVBJ+9TmSYhfDyPU2oouIvUQ2ANecObU2qa5mAnEs++F+0SfVc38KO8t
CfNPt3X4wwKBPf+8awL59q4wuZfiRf5BCye3CwcItve7j3xb/unljkmCeD9cexo4KgCijPSWQu2O
EnQ66s6DOXUEU2CfUnqwrFQHiaeGYnAUCsOraMmNGqexIdv5NLzybyS83mWeQSpdiZY3nd76Y0x/
VhDuIyQ6h400ssCwgG9jIAOHSsgwQyHWD0fheHLi8LbcVuKYHlJBYPC3omti+CiD/mLFX0Od9uoJ
TCdPfZH2Bo6wFktiYk0xJTpBoTFqG8jTea1d1CL3IsNDw5VxLlJ/o/a6k5JFPpoT+p2vv1fizfNr
jCEFI18k6MbVf8f8ieUMNsbwWr2d6zfLWL9HO4RRP24D5H84RInJxZpjlNvRddO+84yYMwM4k7CG
aZGKBZug5fGW0FVTi7DXbydC20rbA+zAmGAV2U9OluCxWsTw3IhnQjh7sblrOx+Zm/i+qDxRRoEJ
syivOykbu/UcctbJQYtM3DdHHjW5kPlVZhAAAB+XXkqwrJtq23Y8SHmh7srssLLcl3FepXW0nZKh
pOxhyUi9HHqRcIyyDyScwfMZVao1KbOovBx6TiwG821ooaauUfLXkGYAZDLslXS4xK+BQby4JclS
cFsC8e4YEuwuxK7q9yLO341+EDLeRRV3wzGm/tHHZzYBPnlQH5a204T83hxW5scyWTLKR1GIoCIt
Gu1wI0zzNhAHLa93MPEXNg/s3D0HAuPVwnzCbnT+ZEGbD/wzYIDIZdf3mPdMD5Gg+2zVfbt9hX0K
29jScNWK8c6bOVH6jjTgPFii7BBO/fu+mmodaNyJkcc2MXyiqMNqb5Xzx9IPdd9J4ZQFtdsBzL08
kxNlA6g5RQCZzNBqGQTFnD2cDiqVvYclMMKM84sJbcPE8XtOri3FzvTWTg/is58CI1cwI9GjTh4j
RueZXoqDItX6YcmnvjnUAX4X9w1VF/I78ZJfipmvSMD6Ee1obeqveDSMTf0l8wogLqqAo/xLcXrF
2zBroPIVGtlKA4BVEI1dFg4r4q1UsfApwkSPceIB4ehpHPeu5RTGVenotrMn9I+E98ay3oCfkFBp
9pJ4FM/O/bm57/4wYe3Hd3Ngwfg2ScWLjWwhFrd445aOnj20Oj4RPbNy5BeqYMi5YhWMDmS77LVf
7NpIL59m1znCKgo/Wn4AlkxzyuReWjQGGfXLMQHOXXjJUdL4lsct9upF/IdkueWzJO3dfQsvA+B2
jETZy5zNCQjJ9+iGb0wvm2TCKylG2Mddpq2K4czIlQMffooKnYUqYJRUmYOoUVS83WusaZ7izsSV
bhjTnpET581c3Sks6zG7pJrYdSA2qjhxBypDn87zMVODT+fZgOlH7heiLxGojObiZxeMuG/+zuLh
fXhj2cgSFAcZ6+Eru4dowepVbHSijbSlKPkbHTJsP31zHhkoPW+pnBSkufXBPZCBDqemXODB3aAC
BUUXPsRoUcUSGcdwzi+LZyoFKGYW/ov6G6AzdxPw39gt8emfTJFZMefwtA1KAYCfNBGAEANr1Ogh
4hJ2XPzz2Tew28Ntm33oQu+ygRnwTNWOlzoyvIxVllP5AvHM/dJvAXheyBabgmpF05De+ClILHQC
W2xVvLHV1Nl9eCPQ9efYfKzf+Yet3K1rPGXcPtKuX+L0W0l8iLQD4zFZngHmsex5L1170fdrH/ZZ
zMgEIw5auAnSPxdP0ywhDqggwxhDeHaOqEdv3IEEcldwAQZ0crJOyqDUaE9q8dPWPShWIoN56F5Y
NbLz5gji7mk0ONBJ4qmLNb5ef/3re7c88Is/zMXPpdl1yk6Bjv293LU4zJnCExjhyYuQIiCUD0sj
n7Tgx3TML+t1axEU7HRAbkm9lJUiUWiwsYCEM1md9Iuxsd73e95aAXFeMYOqGghb0TQ4WjTnpPoP
1+cWf6IB88wOo88q+4pKaGavqx4llXTFkuTs7xEOqmeD4B5+LszOZhEoDz63cE5iYOJYG6YpNCYi
R3zPUUYt9L2RgmMj2xz/L+YjkkY0ojEfrVfujgHC8SCMF7MwEhWSpg4X7oYEz8pwqzY4TQFZ2csV
h4g88gBaT5zgcnJYWLTLimkyacrul7tP3A4GRLRH8YPn5ZXqn1EA5or6l+WLZ/PtMSHdMX7dcyjU
KV555KJw7C+oaKQkT5oExPuTjjU/WbtlUuYnCjAB3N+JVs2r31mJGNyL2hbNmcxopdks430gv+Nm
vncDWYyderoiKtKhumgNEePZEuWBFXSVEJHv8DvQoxsnAXP7/J7MZ+12Jg4ZKDphkho+/zfSgUGA
j3Lnz885bNF9oZtpZGWBYtXfzfk5BUbK4zZiI/h+ogrtXVM6dvVNsTtXxfBi8jdojCdcSGaC88mI
I8TQnf1dQLjAX8cRjs2Tr4sfmwfFqGMWwGje0Ni2OnbQMMg4ZWNyDPrHsql05ZbB4mgTT8b4d/VD
tykeNUFko2RKOQ4r+UsoBEZHGQvH91vDFdrts0KjqEL79iM6qV5v9ZuBBvMmeOyiQN0nF6uwF8+e
XPDBTefbaDambH4wUJEEtRy06wNHPjnLsXrh+HgOd5uHUQdEN0OaCs+OP8TuBPrVm6CsUuJv8rzv
JeZeRw1jwu0hLWLLe4mnMAyv4Sf1729EAlDxoehaFf+KEkbsrqlp1k4Ssur6RecSMo/7sRfyivuO
FrDDFJ3Dg7nfS8bWursBpLj67uo2E4mL+LlCs9duXOULGboTgyDkp0RbvZPvfF6/DboMlML23Vtu
R/7H9U9tI20UJ+x/sxsWAgvjMYot+EFhEWU15/HBwd2sRyLAglGuMZTuAH7DipP6YFyihTG3JUjT
QVcc7caquaf8InsIF3eTVapYrKOpXrDTBhJ3Sg2IUkOWc8yYZ2LWgKA4C7NwxByPLBGve8PJCIky
1MJ3HCm4oPP4ONAJA/XEW/QUd4vmSM9WTNnuwcyjs79xv9XnJ/7DbXcTtEAqQdj7lhc/DiMMDQPd
Kil5Hhc0UIHXn6ModIFDc6dTHf6EJhSZg891EAOQkz9leWGeyyKGIzDz2AknK2dX8+w6uI399jVJ
c+bGFgQENSopl3h82mZ82G7mI/feFdovBpGNjK4YmCYgWWbfH5OHuuuk5uMnuhfmKPAWNxVnEIae
Mx9EPsZAcuNzZrFfyHjM8QcC1gPFV6z60TSTT831DGwA3YT/vNisxNZekpTv8aPBrn8LCr/4PjRk
pxP4GeJpGj9znWzCL1aO7HCi3zuF4c6xxoic4KN9fBPqJDGnW6QROchrKyeQEwW9EodO5Tir485g
OKVD688xtFYOF3q4W+T8+kIN0MFcTs+j91QtFoLif5ibMfHAh/4DtQR00Hz8ZqoIw8kILsZmE6uk
8sxPjmUzpyuYHxeOYDj93evfg3kVY/eUDefXEhUTKLC0pKMn6jtthVi731r+2CEGz4c6Hd1/mRT9
ofAh/b7IjxUnCZZGOOmnagm9l9/ivU6Zs7JblpX4YhIr0jcxBBvTKf8ods8aQCJmeHRB2qMjV2Db
3rEDxOdHXU5H4xjOAuRaQ9oX+OM+xeujiUpBKy5L2xTNA+jtSfbsTNSjpbXQy0/2m2I90v+RO+9d
h1N/Pc6veJIDVyS1WPSFaJv4F0ZoJqZj+7bNpRFz22YYWi68OcWYYz3u/lC+SUumCbLG4a1s2ayu
94XjF2TSAIAwCwbwuIIzhja93PHRjGeZpD7ZnsadRmfvCELdnlvlLOtZrkQOwPn89JospXCoL3fw
en9jAF9Wofx0A0fxCMUMQfUyXWUwt1MVGuZw2Jk0uiCZrXv3LiBfxpUiD4BIRyZ3rEd0OoEIhyFb
xU82gNZW2uMbt254lNLV9sHwkhSeffl0Z9EmDkox5LYZJobhKpdjkD9Iac46F7GFA0rudjIwY28e
okJhJ71xjK90lHvbO6Ujefh0Q6aJ+Asnhil/LQM1sfZ2F/8AzZrJoQHRdQ8H1T4A/gaKkQagiQA/
CkHgbpJD4ElEXqu3vQErePoz524DhB+Fklusu8QkueIhHrF+3NAd/OmjmQX01r/zPY1MdBlE6M48
A7AMPo+wjScfg1QpkNOYKBqjD1RhB40BNAuBjhpmTFFjOGJjq4/ZeaahKYGcs6X146GN8odzERyh
Hyf+WGjmX6GSSNAu5odZXmH/IPkDiKbMtDEUcYQ7nimcsdkEsHrjKteMsXAAuhD16+Vgw6s5HkaT
sbFhbjZVzJ9GOahQc4PhAR5f7KFyQ5rNW6+NQo0NAKp/DCpREskOFHKzhZxxRadiIdSP1OiX2uSl
ui6+5pW415uGxXFaLFplPQiHdl7HJhLhZCdSBu29mdYVaNgC9SCjFLkglufhKBtCd/a0iPvOLhv3
34xMyAHGL0Fzv+jj+e6wyd5JVPv2E6Ok9xzUzaINEDWh9BZb4MPSNCrYELqTqbbL4Veyn6EAQqmj
SVqehVrHq6iBYT1mNvHkwl3njyw7BlbAxEpn4J6oBPB2Ei+LKJztt8aDv1bXwoj5EfHzTplFmbsm
xhm96vap79t67xij7RSCSNI4Vt2FWa4UUEq6H+zdEBlawsnA6yT/j2bVjyqRlAsoT4V2YBHgHkwM
YcQgdwy74OW0aVUwmW9uDUpy7cHbxHHIQOqeflzj7HEa7dNfuVunTTWENwkWIB7Dqr1z+MYNTF6a
O0xjE4QWO6v8aX6Umd4DvQzpqLwu156FiQDQMwNj30edQYDrj1nx7Mkp6a4E7klnb1xz2rftvfh8
BsBDr/o5s+rE7rm4BWovE9y8uug0xdf00oMHfCUH6d7bbpbZtY/3cHgYNvh/8FW0fwmAxWqBt6NG
JwNHYShH16t7e3dt+9ys/tyQUd9pWvA1mps3h+/hOtAL5vig6Uk9vOPfJYi1RDs4XHL8ZPyTaCYV
FfPYxxN22DCnapjTRAhG94326Qtpg6Qid9Pd7Fifckt2/GrnQAw8OeXkghJsuWSCj9j8ewGQuem2
ggkwnxTtUqn15KuMptBkFiBvJp6ByxLfDvua9OI+xaNnZt0BmhTez8ajj24AhHOlTZr6li1aNUj7
7NmNMRLV0h/8NQSXPY++UV24UvYO8O2gfsRGjy6ah+JjgnKzxZ/s8ztWBdf/j/iTEDOfn1oGL1Fb
9N10L8Sqn9n0rIOA6BFP73iKDncQIjUgtrwmB5+WXHToQASHD84uUANQ+0ntCDQ2tagwrgU0Ijuq
gk4UkNqWsLQy/xi60yh8dyC40cFCPuZkfGIGORWd3uPkbtrHS3QnE6J0sBAh4EDl8akgcPlYD+Ha
ywR27M566R3G2CmBmNXiZ3P+zkaAY9+ZnYgzbOfv5xTunb+2P4VQKlF4RdIr1VF4ZMhikZitxlK3
+o18GFql+vwv5G9lDbs0CaDnwswzGCBYic/hbaEiL/YKNCG6zWSN9AZi4dOjaJkvEk/35jEZzzbk
sdEPQr0wUsGi7I5CDA8TxWyhNtiGYwgtbzeeghgsfanoLWe2gMAu6CHP7k2FU+Yx3BDeDgJK5RTF
jfF9ht9SRjpxeBSlmpAV2hZPHpgxPse4TRxbJ+6huOjpniQBnIPLXUOtf1oPobO5FVrmIZrlKnr3
FfP7REOIIln+1J1046dpqr2lmSpznH+8kompshdibz7fhabu5H4fnqJpAiWfESI1Rj72lB7wKeDe
fJF0iLK6ZtbUNDD7Xbmodn0X9YmEEY2x8eU7y2RImuOOfZ89wSt7F2Iz3GzMsLIicX03ShPdXPAE
fYSGfP8SpMeuF3vumxrYKOrRW5QhbaECKkTpH2oao+vvwlOwFnoNQbwMorhcCz1g4EZENeH0HIMY
ogcEHPrLkYU/YNpVP2rkio8u4IYzhic05J0p8jwITDdfnW+ArfngfSeJ722gGP1+/QucocDNWKfD
CGFw7ooOjz50rah0CP9TUthpfPx71/+DOlScqpztfTiZeaxGAtmj3uuSBGoJK4YHqaOkrYwj+BRf
0FG/xfgnafRj3QLLsRv2Ktt8NLkFjtzW7cZaeomPBUDg7Q4aGArK+aKq+JifWdatwibdyh7o+6WA
vrGMW3mglA7vNIZAPzPOU7kM0oIEP7fFva1uTg6kxEf4xp73nWfWnfRnOkMNH1dM9EjM+GcDG9ZB
fLKsditDfmAZf4G/CST/Tt+sH0XGBh/djfgs+UjOAfdlMwSPDvCkoHGE6DTHL6hQHsJ+uvSRb6ii
MJVDSf+nZK12CB00CKeQ8lXu+ZOOFZ+0pNlkRRZgBDZ8PW6K8/lnqklPx8pNJh4zGGLFrnvFng/S
6AxH+ftvsDLZUNyjJeMw7yM4V9PPzxKrks+8yum+d/uG3v/Wf+s5S/+B9/uYqM2FL0xXPp3sa5Yw
lYgRdmZQXMpQ3tYRNjRUtEtEP95j9/WmQ//r6o24IfkHplCSp8k9wl9Ae11lmoIW4DdoN6EDu9LK
qr/elHMbGi+SztPO3M7GbES7f++WH90PzMwmfF48R4+43fotGg3fwm4tnrgCI/UcxP8hYL/cmfvw
hmV8/SV/YQZwg6QL1+dz6w/OlGGpGk/ucjSe9PcFmG35An48z+lPjALx7LwvnEYWVoeHCWSu6SfR
isc6yUpmgnLtfiXsDilJ+R1A9mOcsbH8763+cFdOim+VDJUEcPw2gM1znb/LtQ7qXxTk3S+LntZv
72nX/u3u2Dl21csm5Qdm39xm/qCU6IvaofFy/52+Andx1CtoO1hf6+S54zDTG0Pvh9PvL3osQUb5
62cYPi84V7q/tf6VezjMKLaJuTmC9DPlX9EDspNXKjS60jt60pKWeRv+pr/ah2YOKXbn3sjC/yL9
wXMsDV+cxr2zkuvi7932zs/5Y6fgejXe2ygn+vqPv0AB3fd/wY++DhPIo/F9pQAVAwxwCubylXbn
pGg2LMHs570aS3Zb/jrQ829ageD98QhvMIT6YhtMZKN14suaE5k7mj9BDyjxyLp9i99Qxl3G9Z0Z
8Uv++qVTtGud+JYGPbPAY3Vp4Xv83PCv33Cx3y+dSoBPcEjfBgUzzt/83M5NIact2Pdgua/cu7/2
SmSYH790vz267UEpM2/5mlr7Va3VbKJWW9D88h9YunkrwJ7/ina4//FHNI/mX1d2FDvlMnWevBq9
GLYtzDTV/yNQxv3o7z+6/m+Y6OEpkrnht+EYEAlTyl0bsXMsqb90P0CEW4KSGfJ/Yh753v3adX89
UuNyt4dzxLH2JKz+Vrx5FK9f4xtqkrT9isoaIAbYQNtIk6zawBcDdLM3MNUMFBd7XB4XTG3vigDA
7CKXP8DCw6G2XtzHTFbhfWMdt08TjOv6l/DjLfxrMgPnZcLpc31gM+0rla8obC3se146BMUfof9F
hnGZgNYjfzxo/7SE9U/6uQkgyma4G04jTV1S0590+V8BE8A/YUmU7+AT9923+LgBEUNTHn3YGfaI
e3s/e3fx1hMEIudmnmHdEN4+5nKjp+ey3D+SSEbhgAQt6NKp5Pwa2L8RG8coOQ237j9Sf9UkaqW1
Z/jt7FsW5fhom4D5+j1WqXiw8K8jKDhlXm7y0lmG6/LWi8d7lPKaqpjFdVFPj4MKVJuEpTKg1lki
GCzvG940WFSMRIvlR9z7CBXrySMr6o4CpdMFqg20YngdQOHr+N4/+jRdAKqFy5g+gzsXhcrnyfUE
sSylvwMEmG+feGhn5XIA/g/hbzd6wsbxpvVn3g5dOihZKe9A/jBOcxm20t/LB5ZvWjbygOfpcSn0
4Ri0VRrwm6oHqPmX2YZ4767f+Di/dzdsvo9x+aAfz5zuP8zOR9baKgFCPLm4WUXC8fWc0a3+H1ze
HzcKWH4FAwz9FGfzVw+NrXm/NpJJOyRMD4gZdifwDFnnjwTe4m2mtch9zOO69mouPYPYoPVud2IT
xwxnNIjgn1h7OLG3BBrRZ8+BSPzRrQ+KwN6tnztmqYPvO57g5t710N7fun8QzosYRP0G95h7T1bj
/2z4XgedcCg16aC4SuUvJACFdfgxdr/8CI+xv24EJrtlp0nZ8is6PEPjxn7P/ZXF8o2T+/eNtPZt
xqZyw3q6rJ2LAjqTpaXdltWqEexp142WbzMViOV2CeU29OMdzy4YORccwb11/rFOQPZRoAV/xO79
Rg/e9CtKpdtCJAw/Gl3YG0qyGW3Vr+7orMC0Rg+YKw3sTyyw3zl16co7JhLhV6x9fOmzG0Sh+yMd
8nfxuHL0kAyPyvzG8MHxH9hffwBLWkr4nmUp8ENW9cNHrtCDg+Ah7CeRXlgx0Ch0gKI9VlrpYTta
/4FJyl+IavytuX9x52Tz0LMXwP34ARwL8scFWMJlyOsjDCvKQbLRvjb6QKVWv5N9BK4TzrKKacRB
Jz/8s/v85QNOEgtAEDyM4Bclt3Gr1UK2oIBQvQQjiZ7/vf6FUocH9k42kb+j6Btvn46Z/QqKzPju
xAk7uv29+Lfam3qE6QoJSegxwZ0ef6COWyZwAEBgBTnlYlHDydNhFJZns8R86EC39C/4/+laL2Ae
gFOGkXBf2BKkH/qoQ10Dh4grWGRQhPQIF2ULZBNjhnrbwF2FrG+Er8zHhXS2fEiPZBdaU/dit5cR
4ff0dg1/oPMpb3rmLuGjT9cSKg8yajiVPC43toz+68I5Fqmf6wj/0Xy9T/EH6shhvczvsYQWB6ts
kCw2mK2nogDJ5fNKFcWcHgvexG8wJwE18bG+EQcJ+4IR7FpNqEzfET6inHRROn6QUsrrRkPhT+qK
3sLbI9dHJYVdfBC7mnSs+VHX/Rry791fZxXP3fUTx9n6TzIputYvolQSULEIK//qB2nHEM7jkX0D
mLgRDkAJgxHcLxMVAU3IVfCcGleGa+uEhdz78mNGHX/TycKpWP+vawd1OZjEaE09tCMe0WA6v5wJ
GNZ5Io72ieO2bJqrdI88X79QSYMi2f3DblZq+1+FRfqyQONCA80UP4BFTUAjUXReeO5hG/j3Nehe
x4O9E71oDcHfP3+RZyz2v/MnvN9JyXtblscH96/Q3/emN++224QXQ67SeOyRMN8mAxob1+X2y3iD
FwWk7Hc6efb3BkQXr5VLp+Hw4IBKwzccXv0XLUeWkdYH7/MGTjF6+uuDROggc6/G+vVYPmpwODT8
N9SY3+Ffik/9YH/R88GDQ0X+THvrlYx6GY95gJpr6A/Whcf8bzjKP/46/ED5i5EK+DDAoNYmxVPW
8kNMB6lX7+EB5vjY30bMHsowzNN1uKAOGmltfCNBKSkpI7oUMDUWUtYR3zeI8HHPlvgBR7z8hZuI
tmHGIRauOdaTz9PaK75plphJPpwJ7gMr7MihSFvZ/6Yrnh3+H33N/ebvM6bQAij2SwUhbwveOnfx
mf4vC7CrSz8MV8yTRvC6L+pXwmFApKLRrKCtnK2++2v3Fxrg5Pky/QOoyVthzuH/3YJ+pVZPTEst
HmS8zVeOAD4wNVlNOz4AyZ2/wVGCevC/Nab3R+It6ZO2lYL0UMCjua13KiHHhEIQ9/MNUqgNV/UW
q6F/b+2OLkPIRyOiTbjYOPkvygaZx/In+7+ZRsD/q8Efwj7QVEqtdpGCxguDuELHbquyhv6rC/8P
qwaMYv8MP0Sqyg11O6c9Zk4r+q9XPL8Ruw/M4EGDhX0W1KvkR3cfv1OHXBrdQKi5rbUV4+SUA/A/
SADF1Pn7Pdx/JzX8slAexGTpPXVZ3Zn7SVeKEYodME4vMO7p57tAWfSQP/CzL99o8Q8fJheipRBO
TXjcj9//Zv97B22pYPfu8U5mML+6GxBUQPlQVt/Qc36Lvu9WvMCLCQ9tRadfsG6m/g7MrCMCDvIE
Suju6x1ffoOjvZtfpEaGlKolDQuPAKwWBJBhwvwTVdM8vaEAHpeNlsw3zhFSV2cPtuubt6en3oX8
rbwxhPoTB9LnJuFDeqRpXXDy0UXiu+171kLv9oWpeqmH/AXEs4QvLEBsnPHto5vhyTcRPOFmOP7S
NwTEpLl+bH2ogZ6m/I/AJwrsF6if/wZCnsYTP66cY/5Z2atV/zJUP+OKf2J2VlBs/gd/e3+npuyj
3y44fR4k8hholysCIXZ33/jKw64kzssbsZ73GLf7O4CjhQ8lTe3XdTXR726an41XosTRzgNv8KbT
NnxiDodd540kissNszBoMJf3OLr5h8F9nm+VazcpMHe8XLDvYqtfSSD6gSX3AS8W/uR31OR1eLF/
YHfzsOGUTqANbOM8fdxX+sh/4k5sveKs72hnb2rbk562I43jsOZI3T/RMOLyfzEJHrr1VeZlmAGg
Nf8dmGqXU6PjkVXSQcLRoizXbwD74aUAB6cx/APEsDtuAh9FnN/fOt8tTA7h7J5Y0VsoOO4WJ86N
C5VfugBN+8sEbc62vNPYLx6kK92H4Bmth6Xmj4g94EHa4Af98H77KCpw028j3dW9ahanLflQ0x6l
skuhUb0DwSIjb8moGn4M8/zVZdRzNBjz9qX4J06dCYx8kkoiGRG76/fw18l8py/v4bfu8pd8qS62
+rC9JcenzounvPM4+gsx0D+RB4HDhEfd+P3vZDC/gdYeptqy7/Oj2v/YXiK3nPDvEeflv7Bk6buL
3fi9+7HQXCwMFX/K+dBiJINA026pOXb/mMkEzv2Pt+7PRwSEDXcZjqA/8g4AOGlTMbm7JxblioBr
cPD2mPmCBDvPH5e3MixLWRiHUG51w3YHeN68XGdCXIOA69/KD1JfHgoFyIx0ud3BAO6HbZIOTztA
akwYXaQtbOq9bIxvgZIsAHGiJwgE+Hn4ATtw8gn/mioRZHcut3PXbcSA0v2Ct3olAwakhfkXyBhm
DMaZ5BGu29ztWl771qJ+KlcnMnpopQeokPcFAx+qX3HJYYbXfaIaQWu2XZ2pmrTFNfS5rj6/8TsA
NxTqH3d4TpQF3kuJInaA4N+iepvscWEpPhlBksDMjg1i0Wl+Y2jAlN7gKzBc31aaCSzjXT4+DtPG
vfbsKxUai+ATFQe2MNzt+/CBxbjBimEhkS5dt6sYNpWybEnhcSd0yegNyQnpGv+6AKj5VJ1KLjKG
Ucz1m0Dp+greaVi6daNFMhAWFfY7OoiFYaa4epc7Vs01XT8JRabhttk3h/bbWItm97WKqDDyL/j9
1KN41GqZw58o3DYO5FA/zqmOSsIu1coewaitHbqh9XGHhBYu8JH6tyVdcQPvv8qH8zoraTh1h37O
J2GlllX/zf73gxEmEd/3BUX/nW+z0EX2gWoAB+L7tjtoB4fr7RxwKZ4P5X50X5/d/7b59jQB0Nl+
ne6eAmQnYPJ04noMmoKKWDqxN1g+grRUhukyfpsx0B1XJjFNmGGFxjjZs4qz6+o7y1Ekb+oLvI33
tKUfANK/wM2YASEwymHqDx2DWleV2mk31Arpv1t/JkxKsN+gW76DvJMBn47Q0GPtoSVbMZ0/4sPJ
9c6hIvd2FFlx2nf/SeI+IKjtj279EdFHY/jNTeZtqlNjhyGKBy37Vdm5Sf/EIPsPtCA0gezS/5nX
+BsIAIcOuxxC9Gjzi7Faen+ABZJQK2DoRUrUj4eVG/nXVaay1bK1spL2UbbPUWDgAvc2ghfQsi6/
QYc3p/eRBojdbb66Te7OPvGxXYXTM8N7tvDHAjYbKWNFOvoeTT0uARZl/LN22qnZB91UUPYMqHOx
XYTynjF3uL5BP5Km7QPnOLVpj3SvltnD4d0RYt6VEUJo8v8V81f3j7tsoWmiM3V/HQMVpvM+JrL5
rx9E+0DfTc3+Gf+Suv93tTqJdNrufzEDKhysz8D53mGE0O3+SjNQ34za5Z3xTUtcLiAgXdcL5Fh9
vy1EdFTtxepiaek4DZFvCL/fb7jOvFLY7clcCr9febURznW9dhaNvjtixGok7qaUKk7/Ht5+6f5t
7sxM/BYA5n/D4b97x6h+zbV8Kzsr0+ofYr7rhob/77jI5evLpzW/c5y4+Y4tg/U6/Pcxsg4kOs2i
Ir5CO/FbpoZjmaZf0f/ehgHX819hNy8OXT2E45gPBdJA/AcDHDw/yxts0Nb5DUg2wPNxvb1dhlQd
HPymGTPP3pKP0H/Qs/oxoOH/F6djP747tPvbBEBo8vpNVWh/Wv+2tXzHah00v9v0fjB4iPHz2onP
v9FHJuqkjG2aWNgd+sg2nMuvsD7KP9xYCvveZQaXsSz3LzzFyjYNXThlG6bg1t4Ai5QYARkbhnbD
D9jIbChki4Cfx/htSVWEpmrQD489yjiZje5/Jvj2/x2Lpmd2SsY58G8TCVl1PspkkdaC1iZKWh3v
JL7iAJi672VKty2sN/of0MMeWM/8y/4Czkc+wGx9DNCG5/Q7/hAOUn33Pggt/u1/wB4lMpyJ9Xc6
5e74+N7fDf5eecODlX5BY/B4kP4O/gz88N7Qx6KkYv2fPKx9PzUEwbqnYZlHCCABmWcQICDAyJcH
VI0gE009HQ3o5+CtpkMHMbsNqc9w8w3aT/BXe8AosC6Ytu+kUM8cAiLWAA4zsUJvPvwv3TFLp/8/
NoyCSfM/+fvfHlxw9/my3LrxM7q7SQh17dmn7jniq8XA58L5KeRr3X1FalsB9QXrObN82nC2l7yL
OCyjOO0mphYZPA6/wLABNgLDBcq78PWxwNCV4F3hOUBLltwy70tXX8Q9Oi9o+QotJC9g7ICQCP8A
bMLYiaHEuMbbxbNnDLM99ER+cEE2hMYr/4uhh99JBA0kr4/YvyDoAYELNouEPcau5WKSqrmfxyPG
dLSMYBTnGP8Dpz6O4C9CJ9s4+Yil2/fqbPevuIOe7ILw+//IsOL6NzYsd24vGOVgM9z6ej7b/p+i
T67tW/0WPnCCAR37DS91vfPwwKEN5O9zvevI+MNB94OLbM1m748z9v0u/D3RiRVGZqjRf6F6nmPV
9we37d9T6wNq80c7/uzGQoS8gAEJyPUt3Rbk5txhZIytEwNEEmRT2vn2bsRvhBM3mNYxMLJM+PXe
/XMhGo2fsOIM+Xaf37sp7X5RfKHScE9znchcZgoQb3xhoZ4YXeLpX6/zcEcdty7dkVtpANzeBRdV
RMBflnK/dl/kstNS4P9r7TubJEmO7EJlpNaZlaV1te6eme5Rq/UCBxA4ALyj4Y48CjPyvvIn8K/z
uUdkdS+/NmEGw+5gt7o6M4T78ycoz7EqyIAdWj7iz6kxOEick+EkJ73yJsBLN1nvmRrlAMqjnaKC
xvFHzPDijLR4vI2/gCNnW+9bEJGJxqyh/ZrJntzkF6QGwGQ+bXToK0/rXRjsOMx1niQEn5QYVMQ5
lB8ggqDoqwOaXIQVLEWzgAceynOvGDZU5zhNd64Af87lJsJFMePfjtyLVZYTFd6WaGo4mN28uD/G
GfxIj91i16Hwm+L3tbTogV1iEodsCGwG4X302aXuWX7tZsFuQ3H4tbqk6FMMItq5iLbgUsEDrqYg
vST4jYspBSZ5PYb2RQgYSiWxWY1s7EAvFI9zYhpVZpMFTDXkGYNw0euSB2ly9NajhhlTZlgPxSj9
UXiFeZfB2CsGGzGgENDYSyN81LNycP6ZFEiHAxbng847jGuoiAb+nYAJsgtI0D+eGYFkufQLI1Qt
XvDy0Zmg/TdzQ5pGMNhrmglNNGyFL150LM9UZJeOJ1zaAJYotnqK+anCaxTRYmBqlQxWiFgk/NxB
ndr9nDPraazpW2Ua0LYzW3csxQQjfkDfNAd3Eu6YUT6uczd5Oh+ggR//UfhWBevB0hYI4AT4ia4L
RzCJQTD+iMDEclzXET7lnHNzFuSBqQHNCRAz/FjogEEmxsWDV5s1JmxzYMLJy9gbeS5BeRpMSSNA
LS32KGI/AVkhUQyFt+SLCz0FOvK05vPbx4n5FIUXsayG4odrfQ2mmV7wr0n9VodmEAy+CPqAJbf8
oXPsfhYOnSWtAR1eJ7Cl4L0pzIZQ3MwRBGLAiEVxMaL344ExZpB6Lo6m1EF6Sozfdg3pH/sY5YOM
6CrInNuN8vevsxRwGnyPwKLKSXLUq1ztNwUK7rjCzsfxNdOUMXcu+Z6N/P3wL3Lh86+c/7YFZu8R
UccmUYfLBzLgsEU1F2nbTMLoZfqY9G0re65yJYMvhmEpHe0U4lUnjPUHLZKJprjOqRrfqxe0e79s
NKcvuh4q6IDczEWK+A3AiLi/JriNsS4WKixxgpG93rhxlL8zRuaJ+0iU7RYEWDQ7SQPoPgDoCjw4
i2P865lyrY6v+pSTZogzjZv3FMY/0KCgkEh6g4MkxyDLxgUcNS2KWfouPjNs7LnGw8TNFMFjgg8/
Kp4Of4JjtEQxqPqCPsjkaesATOnPf8btxmrWl1HAi0wxo+dIZ3EO1NQE+FfxAmb4pmXwIryNXdnd
mRWcS2kiS8EHhuZgOBJC7D+5QdVzIEMLwWvIixvEGfuh1x+OfGC5Q8ONMjOjREG4V0NWgq/Nj6gr
yI5cGX9j6TE1dzwVGQR5Lf+TFlM2JSsbun9nKRw1FqYGBCUIeq/kb3xLHJiuHJzqNWo5XjjC/1Dt
Yd5v86JOMgjYclLxggOV+gwj/gxGvXkGKUdTUnqtYUTcFfqVZ+Dw4aG3NstluCB2xNmx2/cLfPAb
VwXwr9QQ7IrhBxULGdGngadavEYA2rhP5NExFl44Hzjw2Hj8Fu+7XGr2bSAvEPyrDXk4R7o7kLaK
cU/t+LfqN0Y8nj9JAVy47Mk3n5ZhQ3TCELgljNjw3UiGo882QC5zTsozl8pVtViig1ygfsu5nIEl
AerXaR2hhvYmePT6rSsY9RgqfVanAqUK4CBDPgbQYNQI40PThFjDQIGE15x9bBUvOzeaDM7iRkdk
Fg+y6eQdyU87FsLH4oCGwEgRnnfNy/6RcTu/nELyf6DksCArCpQRiW3RR4LNG2d9U0SBPut4tDTi
nCrnYiCxKBq6PQNOI8fA8wMKf+DYGV17MYhFgS+4xhGq9XRu9UxCDZK6wJcNQ/h4YRo84D3UKCrw
5CGjzmu+uh1+LccIDXnuKMjvF0PnQrjEkrRIMUupgy7Axj0QOzUaZWwv1IBUfHtGIwQW+PgLjptE
y4zYjx3AILKXF9OUXEjnbkz2LGIPRwKpg1NR+pVokyAeyADWg8tXIoeOTsC8CCkVlD21HP9Bny1U
nF+lW4bEFYcJhwk7u6Yk5TqhEUhiswa0BmJ3jEgn89HHh++4r8wDRedG+hUUbcCugVygs9mCuorG
s2tLNQbhcgUvjU9QPNvbwCj4lfVPhJEPjEDTqEnmNPdNSMkeF+jEDRIhjc8RZFdi/WzBqc6B3q/l
/0ygFbNQ7gyy4hFfQFt5DlSSzMzxFpUvIM61qNJjkBC/xdpGqLyNbjG0JA4e6v94AXl9Q6tVbOtR
SUpvfUwFeZ6BBsT/AssOLuJZNIUURWcbFFRkphLR5a8maiRKSc89kiP31H2AphsMR/UFfWBLcwRV
gYDYChpqm5n+f1KbuWvjY5TrMdQscVyh/wl1m60BzIUlfRkwifAAQ67gHeORA8PdOpRnP2f6qwNe
/pFsT0nLFyZyQdRTinBlab0g/YYyo2noyGN61sNiRcUF8GcLCk9EvKUdVvYURRURd1rwYlzoHev8
1IvcIc8fclsLD6oXU1mQByVZWacrTBRXFMVwevbN18/UR1LHjp0gqHZBCfPvGF/3njxUhrmv2DbU
cqQMUkmeI3sOwIhcuPof/0TUkuEKOd/YfgFP9CRDUQ0wTk0DjiFTWp3Fl0b6pcRrEv/HBKNONGMz
AH5JzoFKYBCEYYc4wgLn4swBrlK+zA5gPo872cMBb59M11pyga0LimSs4pZ4hSlFKRZj3xl4CIR3
/4t6BJGBeTpJUeiVmtx/4EaC4W1lUtwgEFPn4qw6UC9TyLR281PQ7jF4r2moAdJbOasw98hT5LBT
KgMOZjYUP3O9HYSr3SDY/VVNcYkRaHfkBGff42t3kcrwWUiFtsyUek79dSNLz0fwE/UeZ0+YJ+DB
FRSfAiI+4EtUUTFS+SCoa1zfo8/gs/T208abukfkmDTFwEyS5JqymEGIK0FJx51eTdXpPH+Xv4mf
YhSRomY1c4TKKoVsLex0S/6zi4TEE6BQFdrnmCgrz3NUt45GGckODoYZut8p8C/JucQoxScxWfNF
ZE7kcAstfuNoprwfHTlIvbJ+BtyD49Ki3cNNFO5DhHh0soWqH2AkJ0mMLZ+LSnJOCGbs54TzLr3T
USbek+Y6JhtD3DTXMcI4fYyz75nNCLo7/xBfgL32/GnFHB0QENOYwKKsh5tFbKqCAtBl1+R81bzI
4eSF4ML9HCJPQwQjb8kRBfsFzJngYGucvQDF8CbHHK/Ar9+Rhq3G5aRfix8mALCx6LBxyzQJj5jB
haXqUHuBgh6Ls5m3I/+OcyDjZo/MY6xKCuArcQ1lQYXwRUzToF7BnkRZ7cZxTn8r5blycl/BMThQ
qVdA/ULwOEvyrkLni9lLGhfgc2YBj2edBld7I1P1XIDQH792/v5a/KoDWGQkYTZVmOqmAe2Isoiw
NZEFKuNL9fz+pPIY1As7/EDm8Eq24P9AbxymURUNUC1TRWU5RrQ4Gwe6bSc58EWctZS6KVD0UGCJ
LDQdd5CzGDKRiQBCTEDAVfI5uWbMcFJMwHLAGP9eGGGtxKFzLXFWQY1Rr4Lymabupt7PfgLWyT/5
K6wQ3xbRQYOhH/14FGDgfSWo31Y52VP4X0CPNBrHWeVHz0dj3ZFKC/xZWwSVNn3GAY4oR4OgMl5z
wht/DI+Q50R67RZ1lA4eP5k0LfrHKa0fydbezXn+qs7dN3cC/vxWZEC4JwcrmK9hZprHEMOQE7Qq
rkiASD5ufABo82zIo/nXCMWYp6azCRN10ETWoHFJgA95LqMJ+fOd+z7rQ+f4kFfPoUwFmY2swdTA
VcsPBdVzWEL9AwlbXKul458op4B6GcPjYyDgwdBT+UbmFW2rsJcMkI8aKGqG8tVZEvsKjn4TK0cK
iXdBQaE2geV3EqYT0k7T2wFpTKKajtDbgs12tq4aO1Fv/uLKaPwEkghl5KbfEGIWtlkAPgT4UyaZ
UB6TPFuWa+6Eg7MTHZUBOOd3FEIEEXRLE/dNDRORCEU9BjNuRuiVXy7wVLv8K/1sZryQARr1CJBJ
Q/wXHGNoOiXVv1SUVaU5ew/p0Q5LynNPBXoQzAIz1CsreqxZXefEgoxyJCPQfVybl56XTv83Gvty
a4agkqghE0kKYZPJJdHQLNmCgropqx05NHj89tkKdeRyEZgK/nmG0hFAT4rBNbwvJgDwMAOGAgrL
QD27jTsWu//i/hqk7xFHObgigGCbaAHzVJ1VJIDILT4OhHg7xsfxncePQAt/iY02Po2aoVWNBnCp
KI9+krODlQwgAdFlOqYuSY84PmfajRkX+CXuRNqKSxx8mhPYZS2PyKTyONVZvP0spdTPARM4YTs6
e2H9o1f8bJs8BXs0Vv20yOQLExB93oCceMFCZvHq+SNoK5T5kqS4MC0byKoV0IQKBzn0L3WlznQR
LV6Eoo3rB8UueY2Rl1SWVgCiyjwHI05RrGreRUadRb9ipJ95MIDOFKJcZADc4EKAogmjRywdXKRw
I8YwGCrgKJ8qr9Ya59fKJ0dLPxUI+XjYUQQpFJTgP4ZrjJLCCOHatC+DM/vSNSCMBtkX5ip5EOYV
KfWgXyBeD3wjKlhY1TNNn41ccrbJe/YBFIHDn9XZB2kgrmwWIMr3Aodf1FYe2ZqRoLr0aBWBL+7I
PPPAXcY5ZqwAHGE/Tqtj20F/Ay4Rgu3AK8Q9U6lx/2lxttUjaerZ2w6TSlyiB3ytltKPM2KekbV1
xMu1u/TnlLf+8jnqZyM+CQvFbEGfVFLkhZ6h81Gsp10c6HSgSDdPZ3o2AXRzP1eSabbLvICIXuAQ
N/GcOMy4dsCmpFjN8DxlcK0f8/FfBJG5wwgPqcbxj6YH6nG0ceEMpjYDETrux95Zvwz+VmdRYihe
6x+CuqFpY+IwYA4JNW8P+l2DBCgyx4MIqfHHlDrnQXkNuufvqdfq72I52AiEQRtWGIDmbQXoG1Mf
uFCmNKfPpE9g96+Mo9JfWGnAqlO2Cd55LTOmNZOYg1BsipKE/r3QDJ3qlzY+7P8ycsi7kCLYd2CP
93B9QwmNXwfcqYD4Jyh/N26fh+I8u3+hyCP4DthnFGWUp9uCQKPqZQFTsJJCDVLaNskYQO8iKHwb
xz/cnZ9dTeGbGBej1seqR4wJIWrkZBwmCJMKlW8/ztlTjnfpTgXlSaFT2c3lTez+QWBeC9HMbffs
TsAWAME5w4M4JKMKM0N+BWQ78P2nZifv0cmhpago20nFgELNS+GGYL/YcyCq8loirfZMfUuj2U6E
N/CUgHQ/oTeVR79NsbTGVQ7KRfcIsi6H7GYH9YWkUichPheE41gRJGKv7Jq/cCifOdzefsI/FXzN
NfnEZKAKUsEpgungv/EeeaLkI2XO5lfWO1mY33g3UKMrKwBXA0WXIPoi2PWUQkIZmFcv4Stj/NQz
Ms/Z0By/RjZyg5ijbMQkGnfZBj1tr7rfzH8lj9B9GzFuBdIt9JbEKhxkoPJlQoESNboowi9qy0m/
+jmJwo5UtLMChP7oBm9MrMF2ov1qAOLJIVKl42Y4qoV2Iy8TPFtRu6eAfyo0PdhXmEAoim/HOAss
7JT6z3LAOO5svjYWI8/TNOpmwRnBJsDJZYD36mt8AKCIZQZSDZx5UO+q37gIOrtYdwtbh00ROHUX
Qr70jvYKKZhyzB+uYo4g1Of6QZ/1B0qO/BH3veg+u0CFDAPamICMyPToPjGAwsuM/OL1MDIhN+7y
VeMSrnwlt5WfMbRaqnAjwTkbDqVW63C+JngobxdLPLjMPO8EwDbkFm1cZUofd9lgvWQW0pVZPKxl
2E17sOdQQyfzq21YJ97RPmDeCtuWu8mEYstJ4i1BBfokxBdMCoyrWyHfR33wRym+xT/1xv3eYx8T
8EVCl1MsOC8Yt+a7CjjUFLPUK+CX4a4Pkm6r4h5DsMdWTkvxLDwiKN47jJHtCi3fQH6AEiGNvwL7
4Zh2yb4y2xyYRpiuIMcOG/1keQITeg1q5BzhOS+Fl0XCfDXxE5rRVm+qTSk+HvVmSDaXYPGAGey2
HuuhKfsMbDsUGwEHlbntEcR9scuSSb8Eo2BhusP8PrJDY7JHpEIBG9IO+yHgzOFOQejkQ9Yd7A/E
/hzIPXGXb6ZSr6s27ogAGxx2q3BI+L5WTstLATP4ycrTWNikAr1/HkZdnm2291ll424AHynfl9N6
AktwVMZ8XwWEBEdEv+RqntwOObwCdzBQNzAWZhswSNLOXta1NreLcrCJPgwHCKy89ZH1ZS+X34Fx
VE66lHW/2nV62Gwvatw/4T36qmNhiN9lMBA9sGsRJVVE0RmH9lRyAkL1HXE3xS+oZ9/BvGI1R18N
EYe1PZdYw0/MXMLzZyo9R6RI38hy8kOy0/UnMF5g/bCG/u8ina6jKi5K++ZbzKfAhiaqKE0d7bOx
qwv6Y6c7Y3YtdEglbv5gVa7ghLMsJ3kFYLqOF+vLvM2cYwD383xvaRcaRd8gNMaPpL9S9gfxO3i/
kW5ocit+EJN/wrmUyWe7ndLVjQFTsinEwZ8RV11WIkZ4L+Ik7cJ/wyU8bOV6gUqwj2pDHGneq9Z5
11DKKmHmdAzEnl0I5TSO+/9E62Q3ARVEvs+mw1pUVyhybsKx+Uu9hIHGKWTY66ThgdoQ5KSJeDEr
2plMT5e93uIyzXbd4gH9GB8ejrpNRx6b/jIpCBVNSEJB+VQMyZyEc9C9Z5+7DF3wfDvH5glWS6g8
8P69bpYOwphPcjcUJaCQTpWkg4j8T/Qnh7eYyMrLYug3on/AtjvEHip1xoDkuCrIHw6PwjrbQrzk
pIdc+IYe9fYKD9/eRE2Ox/A9/uCOL19ORXX/Pms68fgCxzGlQ/VLO1HRvFqI4PdoXJOnd8yWU/UX
E0zCsQwj5vFjATlDlNB7GZHiBv9b0N+br5AoMMhNcXmphtu8KaOqBAcfhPTYNSyRO78M4TKRa6cC
Z56+MmphvuvkwTxxplgF8DBe9YRvFvU6/BxQAUGEEJ4pS2fGxNuAR4v2bujQSke3yN+Jm+hvmSr6
vdwv0JeWYUHDOKckihi0I0CGCn8+/bg4ETcqbOv9BEqMTUDsBhhqBtndIq66yK438oKvPMCHgVtv
ns4YcFOIIyQs6qYKi6aOj81j2IbRsASzpZwVXZ1DhglrFIrac4ME63T/7t4xjFBL89r9+8G+bRBl
8YgDdH9S1Emot0E67EDjx4Qt+Rw4+zXtsz9YzUPHUehKoHy/7TE3Tt+DiDlgnIFyzBzAKbueYLIE
durXgfWS32B0vuGuljMU6P64AZPrWzkBByG/BhArP9oc3ivBG7k+El35ie7/YKxdFCXHWkeFMs7N
54guqI7/go2xznMzy8whhwdhGF2DDq8WxZfsmeFiTZQzdJNyNCTHksgCfq/foPWfqKa+2ojf74L9
Lq7vSzqu6mTUHLh+JBZMbk2JNex+mW4Cx620Wgu9LSfJX6IgLU76fQcnSXTXyvryibYN+cYaDvAQ
xDqQLqoECGDUo9r9mo63t1d1DyVB20+XprzDqtufW2fj++CY+36KQc94/+UtbhwgEMl2/S5AuVHB
RyHINk2bz5JJME0dDk8ELya/Sp7foVej+4s+tzQ1AJPJ6oBfMe/02xoyvjeLHnQKe2r3LOflkE9v
xkn+7DTrpf1DSW7iTifvUbPhh+EemmBL98H7XKvlNSwlj2o+pYBf7Z3DpOudSd6lYldb8lOckpPi
R/WmBBVJkADy1zAznyNw+P40rlqioYRjqBoFFzlYNAN/15rv0L+gjsLktTQfg2yJz70VV5cBnv69
IV3C2UFZwv018lQ6528ZT9oKJjZdMm0OaVfGm3lch0Xb9W0eTDELYtIWwEJKzGE0z8VcGePcvlHh
LGHiVmCQYxZrcuQlIKZuH3cLSBwC8QdKmnJwsbsxvJY2NY6XkxeTuIYT1QmvHRYQf8BIw57k+wZz
iAaMfAjEnGEPhW2z+7giBSiNNgK3nTBCWq4o0x5e3GL57pQvTbdZmPyE1XtnK0sCXjvOMqnRYexi
HIhpPesWCO+KnyCFaa7JQ1zEWwgxj3MgCRir/8BUCJpck2mz968lt0XX2qLrQ93zrUQWXJ0u5SyX
X1QFyD92KVYLqrS+cJV66I1syD2aXj/RB9zTiNMBdeeiGvpiOlnbeFsv0iictcXUZrDEoQfPCSQ0
uNPOud1xMOnFYmluhjwnKzMt1/Me7qf7izaeImErnhez2xKObMFIgzcxnZeBGuPBlSKm72vv3wdd
yUn3JT59CfXwtBDzKRRoGqxU02Vp8sjLxzBmbJwg2/G4eQiC9B4IV238iep//Pnh1GGk8RRNlzsp
HghgcuV66rvWkOE0Djtz69faNqyraWH1oj6uJkFenY6R3qyRiw2AEX3YlsNSqOZT7k2yz7VWIw86
ivtJtIT0s94UuxqvbNsNAAX7ul5lwUD0bMVuDUbz8SU5dY8meNq4OebJrjDBfwsfjXWTh/OjaLYA
USxlk8Lhq/9zwE2o9YdgwFZI8kxpge5bfdBvZFxnK6F32PHpt194huA9UPRwT/88cQho9zNAHZ0V
6C741XbXmyyp8mo2AJDJr7DGMQSmlNPooIYj9WyEKjksjM50HhaPXuQBylU4xyRtfJh+CNo4nmyQ
qZLO8rZowChrM3rJfF1YqgGMDxnkXU0fprPmd3EC570o3INBHH/awsuhvMWjHy4pKBLgVOKLbZaC
pVw60OMwziJ5tsUccGjBYlwl+7ku10lnuyTBIG263aaLyE0+FLulUNi99Qp4xTNyept382aPKNDF
VSVtXB9BDAQpM5hl+qJOmg2tEXbc0m6Oa72M0vBtgoYsX0HJBBeoySyO52EwPz60cVk12QLufkVY
08iU85qJi2JoTqU4cFE5Xy+5gwYZTAywXzbR1VQEi6GKlsCzq2h+sSVCgRl1OwFveX6AjEJQIWXQ
MwIrMhjdRVUzaUxRDVd2lkcqGZr1cV3EZIztfXBZCmgDTwbEFyJt4Wv73wsRnvDelsn1PWYyBGzI
G0y1tkdstit5XFvmLXE81Uhe0cbzyAwVdrQ6v9P5N+I/UKATXsj0UnwrLn/WgwhfAGjlmfijXf+i
3FxvoxZfQYimNsDThT51s0lWoJ8JP/2OeKAZzixnumh4vwcuYpNS42k8Rl1xsOovehhmzK9r5MLb
R1BndpjgAEEPr0x9JSkTnm4qFGJn+ZxxGBICKNGzVrMY/HV9HC7CGku5s2nYrNscggoArIQpBxxX
GZFKyzuwOP8eTa5ye9l9gUdjdqLHt7muJ0MaV5hjHv4AEi5JxGnJap66qBGJIwUlKTxpuIUzuGzv
wYSgicEXhxjT0G1dD1Mx+QJl28zZHWufLBsx8BKwGZSxvqx8My9P8F27vQGPvMqWYLXNYxNNjZ5l
RTOlQ5NROIoWYDcBxySn3YBfTB30lxCiYeFDM4TJz+eqTBq5Wk4oDnW+zjnWb6TAaMqOIbsRB83x
G4UEdH3ZFl3TniZgMZgv0emvctxG1FvgMOSyk6mY2o456qFH4ZDlrPBbDsNNJDay5x2VtxMT/gm4
YABQ4ja4p+VObB7tnTP5XbCu0x3DE9i2W32ojqDt5dPoKq2U2S8wTSyiTbWNKsUzc6YM8czcTcDo
C1GUjpGPsgyi4g94S5+QwQQT00sETIWx+haPVk/DR/73mE9jnSe8t8OInBNSGG500Z/I/P59mK2H
t+USfGhomWDoIIdD65TvxoN5qHe4bgsdpQMAjHjt/ZXQhfRfirIX/xNc7BATXbix9urvmZ5mZLLt
wG4qXaoXaVqiHHnw+SGF6q3o83VxGy6yeL+AJ1Ex7Ycij3swmaTzgKZHRWFfzsWFKimnKQAK/QnQ
zBY2kqS565ZzbdZyNluj602Gmwll8o48TLYfZ+p/ID3Aq/XS5AcEeq7ziwNk1zgjK30JR4irC/iq
XKnlgjo+x+Pz83DJqDhXFEo6bR3ezqO4FHdJBTIaOMz53+I+eYtnJ/4ozqkzHLnqfbTKcRYbizeT
wH4Sf6ZQRKuyiVpchXe4r8EkpGyK4D0d+ZF7d+wgZA3PEr0TqAjfazXNbpfQwVxEGKnDwglJSD/s
UUjCV2+JASUtmsI5VjwnE0fe1gKoe2oyUtuwY+Z2ml4KfZHvm7dafI/v9+DyYIMxzYzZX9SYRg5/
oObyQ3Chk013EPJn/FH7/tblidv3DUhGuccLwDByfyXSkZoa80fCcuJ9BOJ3MqCTgP0SbtJ3oCWc
9nDzOsjllfW6BVo2XH8ws8lRatG+hs6mWHwjbuVTUuOU7BLR/WonxZsAHL4vx+cfs3mj8VpMF93A
c7yTmL1BhQAnly36qa5cr9Fal5PoDz9Rzh+d0DpyI/9RUUNbFwyV1LGbs4VeQHoOrAqMxNUNyjHd
NjsTbbBWj/meqhXi9AkugWjHGaeNMV4WBPfT42GaNvGyJ/IETjh7haJp+YTFPhf7XvtCky4Nz92k
g4gFQjTDLVQDz8thvUU5Uk7stgd79GrXFkUTFfOVaTgqmOJtXReXEgYWOiEBH2Gv/f55WQ7gzWDj
zh51BfehKUSlKGXrrIMb8Jzw45CvUHLoHuVXZOjteIX4sQ+2acDkS7dxapun9SoxzQnemOUFIuE0
a5PcxrMcv0F3JweHKMeKuFZh1e4HcQCISDw26Jp1erOBgtkm3WDXPHWgrGjvCeo8FZ0bvKUeWixm
0zmcaJo90Ou4P6BePPUWWjZV5/Zqz1ovuvW9f23gSbABm2JjYNlPgqpKi2EK1dbcZrOrh0QXXRet
4MmFC4lS/eg/bElFHYj1vCrjPAUJi4YD80Tu1JekXAGAYX96Z5pNEzcplvWLOOfR0w+YHQf4cSgB
BCe2eCQqCJ7xZr87ieIiKoeVEp9xcu4j4UK3zzysyDWTho9g4Cp7cVVX8V5GCyLeTNZ4Exu1vmih
KdLDBewJKVPdcagdKYgAIc0eEAzgnXABQ3Pf6+sLUM9xyGVmi8voZo/3vpWnjR3T56PEs7+dMttZ
kevgYg6uJShoGt1ei1yl6XWXLyCoTrpmel9gqBu6ABFB6dQkBzB+jI8XSEaJdlajfzAggUzR/3VD
+zDsQaGZAnqz09gclcPcea2TE5gmlip3DlzHk2u7UP+5qAfx3xGpBSgVFoBqKv9ayJWVYwWZEoCd
ePEJTU9o/42WCodFtZTroN0hwdqsNgHGwFVokK0x6yMAmSxCZ6jwmUZGE38GYEmmeZXuBMbX10L/
CT4g+c0dPWpszA8LNOcZ9Q+UGkVPMfWGmJ6AzvVI5Ij2SxQw3xsiAjZp/s1bqS9biwyD/zIuGet8
HN1XKMHSs7G/B9jLAgPTt+pzSK4HcM7pfwi76G30VojfP/vQUFil7xttym80JvynXwBmC4srES+H
zP4MKUZ6E3wZQRDXgcaMHlGdh+6UmUyvzQqXdsyY0CM4c3X8M9b0Hcg3y0hetAlM3M0RESNhGd4H
5xGuclRgAh2094GGVKPpJqZN2iLdJB9BSQpPexKgVlUxqcIVsWhw9Gn38mP+4X6OpTyvLtm1TRna
Po8mwKyTSXtXbYOy2YCao5aRWVLXpb0Mhz3FqROm4PjA0cKov0KzPcVF8gO8m7Eb0uj3H5VZTRJ0
M38deUuGaz/vKAW/GI9eR2N78iP2//cQoRqgViL/t2hqf0Wuhbh+vr+0Ml7Uwynb7tPAWyuAs+tL
1AVdlm9NtAow1zb9Pk7WC1nvjj70VTJ4FsrRPjPmYhybyaxnCRjIk3DW7fMZnl+L+XExgwYotwsy
iA08+5vuEMkEVvovixMIEqL/BIBMQlHFffY+FT/Ow9U8X3wmMpmaBc+Z2QTDZQ42iGj24pBVmI8u
YTbZrhEFKY9f9+DERpMprpU3eBQ3oNWQ07Zw+ew8wHeKbuMTMgJaRZH9Fo10bfbFzUksPwZtleAq
gSGBPfhqY0TbqJ2LnCaAWyEQhimRXvwRE+NWTdJNLZ6W4eUyvHuXEezUehJzbJzrmuUiBq1P6JMp
UGx/TJMZWvB6U/a2etwselXtMEQvO1hhwSYOVwwNXjQPwsA4MVqOCfd0HCYcofWzpejoZfFwEpMf
s3laFeDz48nvake/zTz9lH5sxG7y0kqvCaZv8RWGYE08C68m4qfraLvK0mNPxsIbX3GGbgJG/wvN
MfkABv75z8UnVIB3BvY7D7BiibGbZmaa9BiqhfvDhpwOxtQS5ydJW8jwBNGQmPh6D8ZsQ0EM++gK
YVYzqP+g/9N5fLlcBgTJeB6odH0kv0LtqJRUmLwWP2xlN43ldNXFgWzX8T065vhxBg+LQk+rGc1/
GbTmFA/AyOyrqXgkxkUQRT2s9jNqmW9buMGGd1mkLzswecE/WMt+i7PHiSF1aEdJnXFFKeFXEN6r
EGwF2EF8jsRs+Tmd62kx6GAPDuhkvnVcCVZgRDS5Y3WBO8EckaDeZqlOUjQfsyZP/pzpprvQTwWR
kHGcJB7tomol5JOaY7OZXcxSAvkBTPw0+DPc274o0MthIAD3iCAxX9F0eWpvA957CfdQwSjoJdMP
dyqlr92/PWbsb3HxGAgfZ12h7uo06AvcyZDkxdXuGPK0To1mcpJUGU7NzJM14E6wjlI/WeQOIT7p
+M7Uj/GsMJO8JarFrHgO8KDKjehRkZNisy2XilwxIL+Q9+I2BxMHWUYy+leI2L8uII37ajw/E04v
G/O0K98R0BX2RRkV+UFuoahujXq7COPJkYClSJ9m4ppiIzS7xzL5BeWZY95Khz/jekNyzO0QZF1z
UxIf/Ec4oByhxYGCGf1L9Y7QHsu9lkt1Mdz5u1EMvjws/3U1W4H2p69CuVw+VRvdFjM4A+OInSw3
o9eQ24HwqmT8k9ksVNYY6J9230E/ZleyRsV+6naYh0PCkL75E3kxJjR7CF0BFbEdtmvg6Us5W5kr
m9yHgBDS+gp0BXyxXr/H5bC5hBBlKndb64SorEc3+iyotI4VFgUrbXvzZStvzAMnVKVAO5uhA4Rq
2+nJPhkf/BQw6qtHVzG6hgiQju4wuf8TvVep9zKt9A9BCkM5UJIvLmAjLz6NdreOfW2h76VRKol3
zP+X8zOZFGj7yyhfHN+gYQlmWzAAi01ZFru4MTPlfJg1h6vQqRF4Zbj2/rZ3XbxMEWAEJVSJyY/I
+/0VyT8uoGrImjcQOHnJGY2sXBqBHUmN1FhfBsFlht+56O5E3JL1hHrCGH91RLl7JRe7wBUJ3LB4
QlrgctRoDUCqQp/0lbl8FH8dXHedH8WDuH2opgxUSG/jVbiW2U1PshcY/NA1aQaiVIoxWF217Zt2
lxX9DA9FT2KI8Q0nIHGrwpk2lr3jtaekIWooxO2IVTMRHzNsPWnnxS+PNl/2kDWK78/ie66ifQML
xxM3EeYi5nXf/1QWGajzpq9X+w4GBJu3gbgGHKTLnPDpK/wVz4koYpjqN0KAGMhyfnaB3AfbJZ0b
kEGp6eV9sNHNfBNmOxxS9/FScXBM5FyPlWEYTzkvAg4EEJtFWhOSpvS8gItltLgo7fscM4jlYnnE
OghG912cfLSPAyoomRqLyhT/z3ShqxV2URRMoDvMw1nYw0q0nSfxfmer2Uyx9ac7xVk57ypR6/oa
+sR6usOgZJtdFQZi4s/QBG1aiDNQp65Ecc82dJR2rEI1ApB08/kYKAO4Npvc0wAYv1V/t7sR9g3i
J+6leE8DMUc8G3PfFAUe0CyYtlDmqZkX4UZlq/qg5J8B93Wf3zHYIKOvJgRk4h1zYA8tep7Zh4Fn
xLr5Szg/QH4Vt80y36THKHwzlFAh1ZOqC4NlzCHN9BvT2yNVGw9CvKELD0Ldr/MBCpredPmHUvxx
Fy12SfQGFDYll9E4aXLZJWg7ceFQBxiO+U7fwnLJzvQFmCSQv1Rbk81WJm6qSP3QqSZ0Vggu+pJG
sDTO8EGY/OMvZXgHBnJrVgDAoF7BlfmBOEBvcIWsxXSIRsI8k/yF78L5HqG5LB7F5WJylItm/wbW
2Ta7B8URRvSgscpjGk5nPGR0LE5qnngIbz0DFsPleB21izle5FcQnokLeF/mtt9/o/UlogkLOLJb
Lziiu8YZ0grasg6Dxz5+LX8D49KmvIZn7eZtg3fVbwE2zjA1h6r4NkpXM6pbWM0YBo536hmlki8k
bNNika9rq+Ju38JTfnc/gxX+mnx1pwChNSwtrD//DZWPIYuZiFTIUfH0MJruGqFpfX0xxafZb4Az
HCCun2KbbVV0x2gHjZ6o9vduwkTddaAayr8Q5IkcTiT6I0qg/sf80rbNCjUdducOSQTccRuHthFP
lpBj5Y9iRTaV9sasgnBVYlL6Eaz79usHt+bMUw898+BTGy3tPlaFByP/OXOLgSqcp2CyFH9H9m2w
hTN1Hy3FT/NgBlvERPl/lCZFxlFmuQtMz74ElNaqsX2Bd0JDgUAWdDJfFnnydXDS4i/P/WOgwlHI
xvFcjH8CYj5BepcGVZz2JEYaitvmOk7rbU4neWRv2PBNu26P3hffnC4Ujz4O4Z+Lw6qCD093wP2Y
tU94B3dwUoQDuJ2b6ECu46wk0Ma37JJYqDryySKcBUWE7c/qE6zkYrLerX6EMPZrg+b3z8/4Ofw2
/cjA4efW9b/w4Fhvcf5+hG+J2qIVABN9g1jcOXZfv0JJ50LRsf6Vz/7CKW5dGQPLBwmaK6S0n7GT
HkB8WjcGDGSSAd/gaISpyE3CiFXMM0vWoTvehPTTRPumblEVv0MVfkATfTiK9gAdCyj8ugRxofjs
vrLrQnCUYyOlUp6FyTLFOtM/qAnoCtUebiDiHV4ETvt7sdjjXhGfaAwUndOM0G86/pX0TtI4kK1e
4im/paVyt6rg6VQsiulWpo/4Bddm9GoP/PyOiqeIa5CQ38Zr53ex6dcZe27O9dU7syhqVTTgIYfl
cptaUvhR8UygAZnJs/6Z/MeU18IZDDfoVJnItfw5JASuq6NvL5GiUWeb8Lf41WjFA8MHGkKKkVX5
qvUD1gK0m+VGAD1Iw79GNs8P+mNik7aGDYj1Vtj0BAk/TikJRzkmgtsDr8XfmkkF17LK5vPqG/gp
xscVnH3yqmuLLJiFpLsxXvipOeCa4ErNF6GTeC9hmjSD3SzMDGyxMjCDGZBMvEQ9v8R6Ws6dDJw9
G1ExON9kQqEJ0KFJDpzChnVPkvuZ0d3jOzCh8mEbZAv8jEu4PFKJRkWTIk0Btd/eAGhsBZK1LofH
AHagt7K6L99CU9YUtQF4BQx913K55OaPHCZMAxXn5O8bmytkCJVrfHg4lLrewpXpemGbwELLJ7rh
oTHCc+YIhqN2T7ssJc1eMJQ2jfX4P+J8Kv55TmQUSSnIa/E3EIFiNeqQC0Jg0mcfUDaIHi0JlpP5
lUyHHy9hx1OifyvwKgHj4eWUutp5u2vgxA7/D50bkXZxuIgMlgUiyCcD+kbVdNF1NQni/X5ZwQ1x
MVlJh5QqyTk8ZExNPVjofIBZghFTL5f+DU+rFcvy9JMo/qPZA+qIEqrzTumog2L+BJmcgFmjHJWL
Jfr7omkAN+QbKCf7JcUq2g1MrS9OeHFTcQNGkfcRoqlPcLaiDB0VMAze4ed/JeF3BNYMDKzNpyAZ
sFK+lPmeasSP6VmD5xrOzMlxOBlCemN6FF85CMy/gPSvgzqKfvmEBq4IDlr8mzqbl8TeQ5x0O8T+
5lFiwX+P8eQHJF7fARetYAwi8r8kqflDDO7yz8/7V/IRzrhZVPKNxmZc/4Bm6Xv1DQLE4UePUvxh
BkcDygHWcwKZP7oELDxGx1xh+QzfWw4OUCRsw51Ugsj4LzjMkArQJ7/eQ9+WRBBG/dfnwFk6er0S
v4xHWWssADzBOJvSDxY1xECwkWntRQ4AY9KvTh2oAcZrZpjCh3sjGCN8UXtgKU8nZF28QoLLTJWL
CBhejXZsWObVYamq5ZpgQkBu7msb7ST4mK2wpRgWJc9Uf6+PR/Gv8Pwj8x84sRzFF9N4FQXay8AS
nlTS7CL1MB6z4B0xGL/MN7Y9if9GGkqsuXaK+KcvnvBAniWjdF/nwTkDMmS3ev73H8TX9QBABYsF
i6j6Htrhwhxn8DQSar9OKaTyJe84oVVgHJmGMZAdnK8xa9u0F0tkIhA2niwh3r6c4vP38mYd+JND
W+vrZ4YRQ3eU6+AmuMHuDAkneLumSZIAnc4eThXS7FHn/+Kk90w78mc5URiDUdwVvxZ/u9XxEQnq
8/g0B4UU11otr5tIbC/xe2/FckbVJ3G9ZHg24WD6p/b1/yYpt33YlEVD4b/4KRN9udHydIen04vT
HKdn4IJc9Tj0ti5NmssPU9v3UQfdI6a96RA0H2662pYrCNuqQ+TE2LG3EeJjM1F2NNZM+f09FpeQ
HIff4Vg5HXhUGN4R8xLmZDnkMHeKOYN80TJwwaQFDoBlWhirnRPx7xmdaWEx/wd5+yA/VKaArROZ
HPr05MSnlmBagvPahKO1IgY48h4GpG/V/o14gmwWEnL5pMhHDw1rPXlQLLVyYWW8j2jhKkdfwU0c
AxfIfrfZrogRQu7LQv5dXHZCzv6hIFt9xBFg6drRyFHzluUY8tBP7xYVJR/9jP+2A4hXV6KuMdvX
OExUp/Xp353pbOLpR1S/mTEYgc6AYq5rvKQgvbewTt3UNM9d7lBOTu1UtktVaEb8uNq3rnQX7M7B
mbDeXykL/xnIYa+21fGTKJ7MFbJc+5hog4fS+aCljjBCuhf8AjFrsX24GHXl4m0XwTNyEn0qxK9H
MwcB85L0G2LlB5jGhcFQ0G1Eozc3PaRPQLVQk4lRu1wfpjCA3L6L9MUGibrwYgJEumYDAeb8BJxg
ztNINXoLCn2FqBMEKWXarML1RsTzrg03UFF20XI7wNwndAIS4lpI6kBcsCizEZmK/9r5xbcA5H6m
8FjMXgG+yS9DjP2AJerlhGrMnxRXymzkYYkKYZ37czIiGu/Dhw2g+s8AwBd3NF4W8o0qFjA3QLS2
ij8QzdlvvdG8jOZgcej2cvwuhdV/GH+LBbSHcxjOH32VJLPFBFlK+MEfYmeaEZ7FkDxABnrt6Idx
M61zmLAc8eQwxPwF+SnZlf4AD6CyT2IIG5Xy+dNKMfGcWWesKkrOVizIcFviIP3WIEQPQdjhn9+q
+NRkQyj+UbzIbhnbCFnE0l/H2O1w8CCU6I4+6HRV49z9ZGcLPHiCbg8ZS3Y8CYUOeUswTjAyWUPz
Wv1X1PSwPCybYlVelF2U7TswkqKy7psgamEyyWI9x7vj/FtgFna00GEU+ZX12xbH8z8GaQPntiky
EMQXJgcKDlrE/Ymu1kdCes9psuxbEzpNaBS4ovZCLuZ5MCCB2YpifWu3puw2QbwEbHWf1ky0tWfT
Dh0y6BC67p2K6blNp7eLIo5wfEB8gqUkL98qsf4oKNz42NPkw3Kxa0Y3V/q8wLEvQxjOHr+mqnCL
Q9MGl8l6hTBBkMSuvwvgmtQQ8k4rTcVCjUHc0p+Diljl39m3U0jRHspQHE9UmAt1UNFuk4Wg0cvw
c+xq1fgcfMa/C6yH3GUareAfhZID+uum6YB4LE8TRNBnYbrsJtcItLPUYmrvHaSc8ax1k3Q2KbsU
Xye16jUUyBiZ5N/MMH3Wh+kJKzPeTkGpBZ/6nJZDDQttBlIAcigQ2BcFXiM0dHAQTNZrkfSTHn1T
LoZ8e7G1DVVA3nMq4i7M+Ahl8smlHdBPJg2p2MtD82XSQvnQUSAw4Mgy1rNUh87ojHjnQeDxa2pf
jXcpV9uwm8yw6z7oqFSHKR2RzeEHJMsjHaObk7kbu2YQEzIaw2Sp9zMu3QsRHsFQPizFUV2hwsHs
LqwC+7AHIB8U9QTZoj5yJTwbyhjOeSXaAcFPr8Wv0uxDCsgIHlirbjD1w2HowskBLOz6ALFKWI3e
D5J47FRI8cVPvzw78uiPmHHnl0dxizAaYrnmptDm/UxVdRinW3VP5R5OUqpVznECfiROa8AypPWk
os/ij1tFHnJieCMfxfoXKEEj9ZK/nYz6Uzq6YDDvHua2i7oJLGREntdx/wjry7sVDO1i7GvZp1dp
qJRPT9fWOejHpAL3Vh7WdfXmRxRQrdjHD0fRfSvWJUTh1HmKudfhR56wSSBL5g5dvlnRtYKvjZeA
WrOZd4MsF5s63UI90C4nq4uyhd5ABj480fDUStMIhflIJK4Rr8U/X8tfKqZFH9Z9lZ7KDxG0MMOg
bFh3/Taz0ZBFFFvB9sGEmsnRSkyR5bk7TTbQSAN/048hgtB2AylkhuMnKRdgLwLRKshWwiNoynsY
GOVvD2JWvnb/hutlNwtjWAhEM4sXtwGSBk1Nkqyycg0/POZ8Cen14wSbCBcEaBjNkwdwVwEXBx+D
PBJHzM9zuTj8IOVe7RDGjSh0Z7lLRpXeio2qQG/Jhz95lMF2clxgVtcRHx+qVdgY/jw3NYIkhgWF
Y0n20Yg8/4utOK2LxyToYo1RA1rAZLGbwvxNUJbF5GDk8UTcSvFhY7hKorxE4QRgjjXkfRQyeYl9
8FHA8FDWKwkble90dEQZcimejmSkcSvGc99//5inObg+osDBH6+sH8zGNMMa5bRdBsFx85jjIlpN
dDTFw10NPR90ZkwxDhPq/Cjsh2V97jr71k4AIneXUv0RyzV9/Oiw1eBrWAMh3oudAsnWhkO+nHTN
k8qdky5yp98J+Tf6drtZgP7hBrDlVtf32A4PrPRh2ahr1x19Qxmf5kCGO0lRPZL+C39UbYeFSN+n
VYf88Q/4lrt43HgOSOXBF83zjeM/B3o5xMA8URXHYR1Md6LoPmwrqJb26DKL2Q1dk7EfALrGAaoM
MzKS8CouTPwYQ/CVz07oOIhyhIEKipoH/PMXagM2HsEw3HuMdpQ8SHcXMlmi7xfDTu3j+amDjrC7
hBoMsglkuctJaBdbqv2pdMCgw9cvLGEYc2jVIkdqJl5iHK+yehpFBzNJ46hfQj29DMpl74gXEX8B
Z2jLVuYRzeV4iCmjMr004p/o+a8OMMRUt3G9g60yssmTWxcZqf3zV9z4U1yYcr8BuFdr2y2vyIrj
YPPtcB+u84bA5wkOieWKYyA975AVDxnRxByNhaeur/avwMuMmlsAyMTn/vIS0HC06utZL+u34CnO
xhhRBwMVLvU74jFMwm9gA+6a+VSJh+ikKdQNhl6B3pVzxCPU+9vgHQPtGdU70TkNkTo24z7TvjP3
YRfsERlLTUx9Cdr+VG03LeqFcI3ziOxNn5OPybbWm2ey5yhauVfqL147P4VmrGwm5BpURQG1r8vF
rEiTZIfZyjbe19q5IHLBR8cOqMPGY58c6HMro2X+FuenWIAEAnUwNmf0axuUsMOczeUypGoBy8OO
Dmx0mUQ+UMH4e+FC396Lv2+duXV1hQ/bP4CLkYTnB2cTegnuBXDbGXk48rX669fev8wEfS/ur8W/
TJlPISZHfP/7qwa+5uG54g7gzOd9eNjMwBjvYTagf2uDJYotYCeTMJjARjG2830bbWbhdLlyDz9w
9gnM2uQLnYY61Fq5Iup/l99Z8X+0d/yBCbr8dyHend0Xse7xnMtRP6cdocadwnEWtApx8e85VCux
F6CkBX0A4vA3+Pc/5H766J4E00cICCAue+gcBYcK9NMUah8YL1b9LHnKjnGzgK0z1KtldECh61LD
WUSnqYzEHtDaExJD6o/gfNeCf/srzIwApmThL/gyp8TOIvG/zoxrQSIaz0XJLM+cuJYzZB/8lew+
i59nkgmezUl9JRbfwVw9N2f8k1y2Rv4JW/KE53ikpwRlS9fAwPzzDD/+0zvnXBx+RqY58BNyfqO/
NY5FykG3/KUSdylQ6QfBxw293qdrCB7ifdNPG4kDTCR7P7D050/uzHQscQm095iCA0vVyX02WwPI
UtMdEqVOmcQ0B7ZcZnVk7TYP7dzwTjpnMaIAUOZ5MDnpEnIDYDpNMBtieN+U4Rz5kybuShPu7hw8
7uiSofOjlS7Ig5jUwPuBls1Bk/me8PibCxj5mnW6mC5VdovDac0yKRWMsaWcg+Aoh9Kdn2U/5HFS
ZPGsu4qrJBtm0BNU27Jqp1EZ1KF0elf65qxE1cbR+I1nMqeAUHcFHskUftLTNyK63PZZGds9OBRb
0GJYqe9p08waih2X2zIojF8lXM9XXVQ29QUgx7p4QoI5nIAQ7a7ChcJeZOxdsV+U8Gb0gTenTAjj
VXYTfJ/LK/PEuX8DbqhsihidNqi7rd0z9lHRr56M5mMuyIMDrYX9vxd7Iwk=
EOF_B64
if [ -n "$FAKE" ]; then GPUFLAGS="-DGGML_CUDA=OFF"; else GPUFLAGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native"; fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_DIR="$DIR/llama.cpp/ggml" $GPUFLAGS > build.log 2>&1 || { tail -30 build.log; echo "STOP: configuring failed"; exit 1; }
cmake --build build --target split_bench -j "$VCPU" >> build.log 2>&1 || { grep -iE "error" build.log | head -20; tail -15 build.log; echo "STOP: building failed"; exit 1; }
echo "Built."
export THREADS="$CORES"; [ "$VCPU" -eq "$CORES" ] || THREADS="$CORES $VCPU"

echo; echo "== Machine check =="
./build/split_bench check "$LAYERS" 2>&1 | grep -v "^repack:"
if [ "$MODE" = check ]; then echo "Check only. Run without 'check' for the test."; exit 0; fi

echo; echo "== Test =="
./build/split_bench full "$LAYERS" ${SAMPLES:-} 2>&1 | grep -v "^repack:"
if [ "$CORES" -lt 8 ]; then echo; echo "NOTE: this machine has $CORES real cores. Decided before the first run: with fewer than 8, this is a first look only."; echo "The PASS or FAIL that counts comes from a machine with at least 8 real cores (g2-standard-16)."; fi
echo; echo "FINISHED. Files: $DIR/result.txt and $DIR/split_results.csv"
echo "The machine still costs money. Stop the VM when you have saved these two files."
