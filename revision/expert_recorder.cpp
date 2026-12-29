// Records which experts every token uses. Loaded with LD_PRELOAD next to the unchanged llama-server of all measurements:
// no llama.cpp source or build is changed. Output file: $EXPERT_REC. Only the large model (>= 8 layers) is recorded.
// Build: g++ -O2 -shared -fPIC -std=c++17 -I$S/include -I$S/src -I$S/ggml/include revision/expert_recorder.cpp -o expert_recorder.so -ldl   (S = llama.cpp source)
// Record of one pass (ubatch), int32 unless noted: magic, step (llama_decode call), pass in step, n tokens, n layers;
//   slot[n], pos[n], token[n], output flag[n]; then per layer: layer, rows, k, uint8 experts[rows * k] (router order, best first)
#include "llama-batch.h"
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

struct layer_rec { int32_t il, rows, k; std::vector<uint8_t> x; };
static FILE * out;
static void * target;
static int32_t step = -1, pass_ = 0;
static std::vector<layer_rec> layers;

template <class F> static F next(const char * name) {
    F f = (F) dlsym(RTLD_NEXT, name);
    if (!f) { fprintf(stderr, "expert_recorder: %s not found\n", name); abort(); }
    return f;
}

static bool on_eval(ggml_tensor * t, bool ask, void *) {
    static const char want[] = "ffn_moe_topk-";
    if (strncmp(t->name, want, sizeof(want) - 1)) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_I32 || t->ne[2] != 1 || t->ne[3] != 1) { fprintf(stderr, "expert_recorder: unexpected tensor\n"); abort(); }
    std::vector<char> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    layer_rec r { atoi(t->name + sizeof(want) - 1), (int32_t) t->ne[1], (int32_t) t->ne[0], {} };
    for (int64_t i = 0; i < t->ne[1]; i++)
        for (int64_t j = 0; j < t->ne[0]; j++) {
            int32_t v; memcpy(&v, buf.data() + i * t->nb[1] + j * t->nb[0], 4);
            if (v < 0 || v > 255) { fprintf(stderr, "expert_recorder: expert %d\n", v); abort(); }
            r.x.push_back((uint8_t) v);
        }
    layers.push_back(std::move(r));
    return true;
}

extern "C" llama_context * llama_init_from_model(llama_model * model, llama_context_params p) {
    static auto real = next<llama_context * (*)(llama_model *, llama_context_params)>("llama_init_from_model");
    const bool big = llama_model_n_layer(model) >= 8;
    if (big) p.cb_eval = on_eval, p.cb_eval_user_data = nullptr;
    llama_context * c = real(model, p);
    if (big) {
        if (target) { fprintf(stderr, "expert_recorder: second context of the large model\n"); abort(); }
        target = c;
        out = fopen(getenv("EXPERT_REC"), "wb");
        if (!out) abort();
    }
    return c;
}

// int llama_context::decode(const llama_batch_ext &)
extern "C" int _ZN13llama_context6decodeERK15llama_batch_ext(void * self, const void * batch) {
    static auto real = next<int (*)(void *, const void *)>("_ZN13llama_context6decodeERK15llama_batch_ext");
    if (self == target) step++, pass_ = 0;
    return real(self, batch);
}

// llm_graph_result * llama_context::process_ubatch(const llama_ubatch &, llm_graph_type, llama_memory_context_i *, ggml_status &)
extern "C" void * _ZN13llama_context14process_ubatchERK12llama_ubatch14llm_graph_typeP22llama_memory_context_iR11ggml_status(
        void * self, const llama_ubatch & u, int type, void * mctx, ggml_status & ret) {
    static auto real = next<void * (*)(void *, const llama_ubatch &, int, void *, ggml_status &)>(
        "_ZN13llama_context14process_ubatchERK12llama_ubatch14llm_graph_typeP22llama_memory_context_iR11ggml_status");
    if (self != target) return real(self, u, type, mctx, ret);
    layers.clear();
    void * res = real(self, u, type, mctx, ret);
    const int32_t n = u.n_tokens, head[5] = { 0x45585052, step, pass_++, n, (int32_t) layers.size() };
    std::vector<int32_t> a;
    for (int i = 0; i < n; i++) { if (u.n_seq_id[i] != 1) abort(); a.push_back(u.seq_id[i][0]); }
    for (int i = 0; i < n; i++) a.push_back(u.pos[i]);
    for (int i = 0; i < n; i++) a.push_back(u.token ? u.token[i] : -1);
    for (int i = 0; i < n; i++) a.push_back(u.output ? u.output[i] : 1);
    fwrite(head, 4, 5, out);
    fwrite(a.data(), 4, a.size(), out);
    for (auto & l : layers) { fwrite(&l.il, 4, 3, out); fwrite(l.x.data(), 1, l.x.size(), out); }
    fflush(out);
    return res;
}
