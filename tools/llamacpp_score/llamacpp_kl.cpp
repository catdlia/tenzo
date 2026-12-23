// llamacpp_kl: KL(p_f16 || p_format) per token over the whole vocabulary, for several GGUF files of one model, in one pass of the f16 weights.
//
//   llamacpp_kl --base F16.gguf --quant Q8_0=FILE [--quant ...] --ids LANG=FILE [--ids ...] --out DIR
//               [--threads N] [--n-gpu-layers N] [--chunk N] [--max-windows N] [--self-windows N] [--skip N] [--dump DIR]
//
// Writes DIR/ntrexgguf_<lang>.csv: scheme,window,n,kl_sum,nfp,nq,top1 (sums over the scored tokens of a window; nfp, nq: NLL under the
// f16 and under the format; top1: tokens whose most likely next token changed). A finished language is skipped on restart.
// - ids are fed as they are, one window per line; a window of n ids predicts n-1 tokens; the first --skip predictions are
//   fed but not scored (1 when the window starts with BOS: the context then holds no text yet, the rule of bits_measure.py);
// - the KV cache is f16 and flash attention is OFF for every file: one attention path everywhere. The engine also rounds the activations
//   to 8 bits when it multiplies by quantised weights, so a format means weights + activations as the engine runs them;
// - windows go through the cache in chunks of --chunk tokens, the same for every file;
// - scheme "self" is a second context on the f16 weights, for the first --self-windows windows: its KL must be 0 on a CPU;
// - log-softmax and KL run in double; --dump writes the raw float32 logits of window 0 of the first language, for a check outside this program.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef LLAMACPP_COMMIT
#define LLAMACPP_COMMIT "unknown"
#endif

using Pairs = std::vector<std::pair<std::string, std::string>>;

static void log_cb(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

[[noreturn]] static void die(const std::string &m) { fprintf(stderr, "[llamacpp_kl] %s\n", m.c_str()); exit(2); }

struct Net {
    std::string name;
    llama_model *model;
    llama_context *ctx;
};

static double log_softmax(const float *z, int nv, std::vector<double> &out) {
    double mx = z[0], s = 0;
    double *o = out.data();
    #pragma omp simd reduction(max:mx)
    for (int v = 0; v < nv; v++) mx = std::max(mx, (double)z[v]);
    #pragma omp simd reduction(+:s)
    for (int v = 0; v < nv; v++) s += std::exp((double)z[v] - mx);
    const double c = mx + std::log(s);
    #pragma omp simd
    for (int v = 0; v < nv; v++) o[v] = (double)z[v] - c;
    return c;
}

int main(int argc, char **argv) {
    std::string base, outdir, dump;
    Pairs quants, ids;
    int threads = 4, ngl = 0, chunk = 256, max_windows = 0, self_windows = 2, skip = 0;
    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (i + 1 >= argc) die("missing value of " + k);
        const std::string v = argv[++i];
        auto kv = [&]() { auto p = v.find('='); if (p == std::string::npos) die("expected NAME=FILE: " + v); return std::make_pair(v.substr(0, p), v.substr(p + 1)); };
        if (k == "--base") base = v;
        else if (k == "--quant") quants.push_back(kv());
        else if (k == "--ids") ids.push_back(kv());
        else if (k == "--out") outdir = v;
        else if (k == "--dump") dump = v;
        else if (k == "--threads") threads = atoi(v.c_str());
        else if (k == "--n-gpu-layers") ngl = atoi(v.c_str());
        else if (k == "--chunk") chunk = atoi(v.c_str());
        else if (k == "--max-windows") max_windows = atoi(v.c_str());
        else if (k == "--skip") skip = atoi(v.c_str());
        else if (k == "--self-windows") self_windows = atoi(v.c_str());
        else die("unknown argument " + k);
    }
    if (base.empty() || outdir.empty() || ids.empty() || chunk < 1) die("need --base, --out, --ids");

    std::vector<std::vector<std::vector<llama_token>>> wins;
    size_t longest = 0;
    for (auto &p : ids) {
        std::ifstream f(p.second);
        if (!f) die("cannot open " + p.second);
        wins.emplace_back();
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line);
            std::vector<llama_token> w;
            for (long v; is >> v;) w.push_back((llama_token)v);
            if ((int)w.size() < 2 + skip) die("window too short in " + p.second);
            longest = std::max(longest, w.size());
            wins.back().push_back(std::move(w));
        }
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    auto context = [&](llama_model *m) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t)((longest + 255) / 256 * 256);
        cp.n_batch = cp.n_ubatch = chunk;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context *c = llama_init_from_model(m, cp);
        if (!c) die("cannot create a context");
        return c;
    };
    auto load = [&](const std::string &path) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = ngl;
        llama_model *m = llama_model_load_from_file(path.c_str(), mp);
        if (!m) die("cannot load " + path);
        return m;
    };
    std::vector<Net> nets;  // 0: f16; 1: f16 again; then the formats
    llama_model *f16 = load(base);
    nets.push_back({"f16", f16, context(f16)});
    nets.push_back({"self", f16, context(f16)});
    for (auto &q : quants) { llama_model *m = load(q.second); nets.push_back({q.first, m, context(m)}); }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(f16));
    for (auto &n : nets) if (llama_vocab_n_tokens(llama_model_get_vocab(n.model)) != nv) die("vocabulary of " + n.name + " differs");
    for (auto &l : wins) for (auto &w : l) for (auto t : w) if (t < 0 || t >= nv) die("token id outside the vocabulary");
    fprintf(stderr, "[llamacpp_kl] commit=%s n_vocab=%d longest=%zu chunk=%d files=%zu\n", LLAMACPP_COMMIT, nv, longest, chunk, nets.size() - 1);

    llama_batch batch = llama_batch_init(chunk, 0, 1);
    for (size_t li = 0; li < ids.size(); li++) {
        const std::string path = outdir + "/ntrexgguf_" + ids[li].first + ".csv";
        if (std::ifstream(path)) { fprintf(stderr, "[llamacpp_kl] %s exists, skipped\n", path.c_str()); continue; }
        std::string body = "scheme,window,n,kl_sum,nfp,nq,top1\n";
        const auto t0 = std::chrono::steady_clock::now();
        size_t nw = wins[li].size(), tokens = 0;
        if (max_windows > 0) nw = std::min(nw, (size_t)max_windows);
        for (size_t w = 0; w < nw; w++) {
            const auto &s = wins[li][w];
            const int n = (int)s.size() - 1;
            tokens += n - skip;
            std::vector<double> kl(nets.size(), 0), nll(nets.size(), 0);
            std::vector<long> top(nets.size(), 0);
            for (auto &net : nets) llama_memory_clear(llama_get_memory(net.ctx), true);
            for (int at = 0; at < n; at += chunk) {
                const int m = std::min(chunk, n - at);
                batch.n_tokens = m;
                for (int i = 0; i < m; i++) {
                    batch.token[i] = s[at + i];
                    batch.pos[i] = at + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i] = 1;
                }
                std::vector<const float *> z(nets.size(), nullptr);
                for (size_t k = 0; k < nets.size(); k++) {
                    if (k == 1 && (int)w >= self_windows) continue;
                    if (llama_decode(nets[k].ctx, batch) != 0) die("llama_decode failed for " + nets[k].name);
                    z[k] = llama_get_logits(nets[k].ctx);
                    if (!z[k] || llama_get_logits_ith(nets[k].ctx, m - 1) != z[k] + (size_t)(m - 1) * nv) die("unexpected layout of the logits");
                    if (!dump.empty() && li == 0 && w == 0) {
                        std::ofstream d(dump + "/" + nets[k].name + ".f32", at == 0 ? std::ios::binary : std::ios::binary | std::ios::app);
                        d.write((const char *)z[k], (std::streamsize)m * nv * 4);
                        if (!d) die("cannot write the dump");
                    }
                }
                std::vector<double> kls((size_t)m * nets.size(), 0), lps((size_t)m * nets.size(), 0);  // per position, summed in order below
                std::vector<char> tops((size_t)m * nets.size(), 0);
                #pragma omp parallel num_threads(threads)
                {
                    std::vector<double> p(nv), q(nv), e(nv);
                    #pragma omp for schedule(static)
                    for (int i = std::max(0, skip - at); i < m; i++) {
                        const int target = s[at + i + 1];
                        const float *zp = z[0] + (size_t)i * nv;
                        const auto best = std::max_element(zp, zp + nv) - zp;
                        log_softmax(zp, nv, p);
                        lps[(size_t)i * nets.size()] = p[target];
                        const double *lp = p.data(), *lq = q.data();
                        double *ep = e.data();
                        #pragma omp simd
                        for (int v = 0; v < nv; v++) ep[v] = std::exp(lp[v]);
                        for (size_t k = 1; k < nets.size(); k++) {
                            if (!z[k]) continue;
                            const float *zq = z[k] + (size_t)i * nv;
                            log_softmax(zq, nv, q);
                            double sum = 0;
                            #pragma omp simd reduction(+:sum)
                            for (int v = 0; v < nv; v++) sum += ep[v] * (lp[v] - lq[v]);
                            kls[(size_t)i * nets.size() + k] = sum;
                            lps[(size_t)i * nets.size() + k] = q[target];
                            tops[(size_t)i * nets.size() + k] = std::max_element(zq, zq + nv) - zq != best;
                        }
                    }
                }
                for (int i = 0; i < m; i++)
                    for (size_t k = 0; k < nets.size(); k++) {
                        kl[k] += kls[(size_t)i * nets.size() + k];
                        nll[k] -= lps[(size_t)i * nets.size() + k];
                        top[k] += tops[(size_t)i * nets.size() + k];
                    }
            }
            for (size_t k = 1; k < nets.size(); k++) {
                if (k == 1 && (int)w >= self_windows) continue;
                char row[256];
                snprintf(row, sizeof row, "%s,%zu,%d,%.12g,%.9f,%.9f,%ld\n", nets[k].name.c_str(), w, n - skip, kl[k], nll[0], nll[k], top[k]);
                body += row;
            }
        }
        std::ofstream(path + ".tmp") << body;
        if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) die("cannot write " + path);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[llamacpp_kl] %s: %zu windows, %zu tokens, %.1f s\n", ids[li].first.c_str(), nw, tokens, sec);
    }
    llama_batch_free(batch);
    for (auto &n : nets) llama_free(n.ctx);
    for (size_t k = 0; k < nets.size(); k++) if (k != 1) llama_model_free(nets[k].model);
    llama_backend_free();
    return 0;
}
