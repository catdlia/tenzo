// kv_plan_kl: KL(p_ref || p_x) per window inside llama.cpp, where ref is the engine with an f16 KV cache and x is a uniform cache type or a per-layer plan
// (LLAMA_KV_PLAN, results/2026-12-22_fix/engine/kv_plan.patch).
//
//   kv_plan_kl --model GGUF --ids LANG=FILE [--ids ...] --windows LO:HI --config NAME=TYPE|NAME=@PLANFILE [--config ...] --out FILE.csv [--threads N] [--ngl N] [--skip 1]
//
// Output: lang,scheme,window,n,kl_sum and one line "# NAME kv_bytes=..." per configuration with the size of the cache buffers as the engine reports it.
// skip = number of leading positions that are not scored (1 when the window starts with BOS), as in scripts/kv_alloc_measure.py.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

static std::string g_log;
static void log_cb(ggml_log_level, const char * text, void *) { g_log += text; fputs(text, stderr); }

static void die(const std::string & s) { fprintf(stderr, "kv_plan_kl: %s\n", s.c_str()); exit(2); }

static ggml_type parse_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && s == name) return (ggml_type) t;
    }
    die("unknown type " + s);
    return GGML_TYPE_COUNT;
}

static std::pair<std::string, std::string> split(const std::string & s, char c) {
    const auto p = s.find(c);
    if (p == std::string::npos) die("bad argument " + s);
    return { s.substr(0, p), s.substr(p + 1) };
}

static void log_softmax(const float * z, int n, std::vector<double> & out) {
    const double mx = *std::max_element(z, z + n);
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) z[i] - mx);
    s = std::log(s);
    out.resize(n);
    for (int i = 0; i < n; i++) out[i] = (double) z[i] - mx - s;
}

int main(int argc, char ** argv) {
    std::string model_path, out_path;
    std::vector<std::pair<std::string, std::string>> ids, configs;
    int threads = 4, ngl = 0, skip = 0, lo = 0, hi = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if      (k == "--model")   model_path = v;
        else if (k == "--out")     out_path = v;
        else if (k == "--ids")     ids.push_back(split(v, '='));
        else if (k == "--config")  configs.push_back(split(v, '='));
        else if (k == "--threads") threads = atoi(v.c_str());
        else if (k == "--ngl")     ngl = atoi(v.c_str());
        else if (k == "--skip")    skip = atoi(v.c_str());
        else if (k == "--windows") { auto p = split(v, ':'); lo = atoi(p.first.c_str()); hi = atoi(p.second.c_str()); }
        else die("unknown option " + k);
    }
    if (argc % 2 == 0 || model_path.empty() || out_path.empty() || ids.empty() || configs.empty() || hi <= lo) die("see the usage at the top of the source");

    struct Window { std::string lang; int index; std::vector<llama_token> t; };
    std::vector<Window> W;
    size_t longest = 0;
    for (auto & p : ids) {
        std::ifstream f(p.second);
        std::string line;
        for (int w = 0; std::getline(f, line); w++) {
            if (w < lo || w >= hi) continue;
            std::istringstream is(line);
            Window x { p.first, w, {} };
            for (long v; is >> v;) x.t.push_back((llama_token) v);
            longest = std::max(longest, x.t.size());
            W.push_back(x);
        }
    }
    if ((int) W.size() != (int) ids.size() * (hi - lo)) die("an ids file has fewer windows than asked for");

    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("cannot load the model");
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_ctx = (int) ((longest + 255) / 256 * 256);

    auto make = [&](const std::string & what, double & mib) {
        const bool plan = what[0] == '@';
        if (plan) setenv("LLAMA_KV_PLAN", what.c_str() + 1, 1); else unsetenv("LLAMA_KV_PLAN");
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n_ctx;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.type_k = cp.type_v = plan ? GGML_TYPE_Q8_0 : parse_type(what);
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        const size_t mark = g_log.size();
        llama_context * c = llama_init_from_model(model, cp);
        unsetenv("LLAMA_KV_PLAN");
        if (!c) die("cannot create a context for " + what);
        const std::string log = g_log.substr(mark);
        if (!std::regex_search(log, std::regex("flash_attn\\s*=\\s*enabled"))) die("flash attention is off");
        if (plan && log.find("per-layer cache types from") == std::string::npos) die("the engine ignored the plan: is the patch applied?");
        mib = 0;
        const std::regex size("KV buffer size =\\s*([0-9.]+) MiB");
        for (std::sregex_iterator it(log.begin(), log.end(), size), end; it != end; ++it) mib += std::stod((*it)[1]);
        return c;
    };
    auto run = [&](llama_context * c, const Window & w) {
        const int n = (int) w.t.size() - 1;
        llama_memory_clear(llama_get_memory(c), true);
        llama_batch b = llama_batch_init(n, 0, 1);
        b.n_tokens = n;
        for (int i = 0; i < n; i++) { b.token[i] = w.t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(c, b) != 0) die("llama_decode failed");
        llama_batch_free(b);
        const float * z = llama_get_logits(c);
        if (!z || llama_get_logits_ith(c, n - 1) != z + (size_t) (n - 1) * n_vocab) die("unexpected layout of the logits");
        return z;
    };

    std::ofstream out(out_path + ".tmp");
    double mib;
    llama_context * ref = make("f16", mib);
    out << "# ref=f16 kv_mib=" << mib << " n_ctx=" << n_ctx << " n_vocab=" << n_vocab << "\nlang,scheme,window,n,kl_sum\n";
    std::vector<llama_context *> ctx;
    for (auto & c : configs) {
        ctx.push_back(make(c.second, mib));
        out << "# " << c.first << " kv_mib=" << mib << "\n";
    }
    for (auto & w : W) {
        const int n = (int) w.t.size() - 1;
        const float * p = run(ref, w);
        for (size_t c = 0; c < configs.size(); c++) {
            const float * q = run(ctx[c], w);
            double kl = 0;
            #pragma omp parallel for reduction(+ : kl) num_threads(threads)
            for (int i = skip; i < n; i++) {
                std::vector<double> a, b;
                log_softmax(p + (size_t) i * n_vocab, n_vocab, a);
                log_softmax(q + (size_t) i * n_vocab, n_vocab, b);
                for (int v = 0; v < n_vocab; v++) kl += std::exp(a[v]) * (a[v] - b[v]);
            }
            char num[64];
            snprintf(num, sizeof num, "%.10g", kl);
            out << w.lang << "," << configs[c].first << "," << w.index << "," << n - skip << "," << num << "\n";
        }
        out.flush();
    }
    out.close();
    if (std::rename((out_path + ".tmp").c_str(), out_path.c_str()) != 0) die("cannot write " + out_path);
    for (auto * c : ctx) llama_free(c);
    llama_free(ref);
    llama_model_free(model);
    llama_backend_free();
}
