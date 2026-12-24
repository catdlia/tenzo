// kv_cache_kl: KL(p_f16 || p_kv) per token over the whole vocabulary in stock llama.cpp, keeping weights in f16 and varying only the KV cache type and rotation.
//
//   kv_cache_kl --model F16.gguf --ids LANG=FILE [--ids ...] --out DIR --meta FILE.json
//               [--threads N] [--n-gpu-layers N] [--chunk N] [--max-windows N] [--self-windows N] [--skip N]
//               [--dump DIR] [--schemes q8_0,q5_0,q4_0,q4_0_norot] [--check-fa-device] [--debug-break-norot]
//
// Writes DIR/ntrexkv_<lang>.csv (scheme,window,n,kl_sum,nfp,nq,top1) and FILE.json with per-context kv_mib (summed across dual iswa caches),
// n_rot_k / n_rot_v arrays, flash_attn log flag, and (with --check-fa-device) the observed GGML_OP_FLASH_ATTN_EXT node count and backend buffer names.
// Scheme "q4_0_norot" disables KV Hadamard rotation via LLAMA_ATTN_ROT_DISABLE=1 immediately before context creation (mode without rotation, as before b8624).
// --debug-break-norot omits that setenv solely to verify that the rotation_ok gate rejects a misconfigured norot context.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifndef LLAMACPP_COMMIT
#define LLAMACPP_COMMIT "unknown"
#endif

static std::string g_log;
static void log_cb(ggml_log_level level, const char *text, void *) {
    g_log += text;
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

[[noreturn]] static void die(const std::string &m) {
    fprintf(stderr, "[kv_cache_kl] %s\n", m.c_str());
    exit(2);
}

static ggml_type parse_type(const std::string &s) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char *name = ggml_type_name((ggml_type)t);
        if (name && s == name) return (ggml_type)t;
    }
    die("unknown ggml type: " + s);
}

static std::vector<std::string> split_csv(const std::string &s) {
    std::vector<std::string> out;
    std::istringstream is(s);
    std::string tok;
    while (std::getline(is, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

static std::string json_escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '\\' || c == '"') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o.push_back(c);
    }
    return o;
}

struct FaTracker {
    long fa_nodes = 0;
    std::set<std::string> fa_devices;
};

static bool fa_eval_cb(struct ggml_tensor *t, bool ask, void *user_data) {
    if (ask && t && t->op == GGML_OP_FLASH_ATTN_EXT && user_data) {
        auto *tr = static_cast<FaTracker *>(user_data);
        tr->fa_nodes++;
        struct ggml_backend_buffer *buf = t->buffer ? t->buffer : (t->view_src ? t->view_src->buffer : nullptr);
        const char *bname = buf ? ggml_backend_buffer_name(buf) : "null";
        tr->fa_devices.insert(bname ? bname : "null");
    }
    return false;
}

struct CtxInfo {
    std::string name;
    std::string type_name;
    double kv_mib = 0.0;
    std::vector<int> n_rot_k;
    std::vector<int> n_rot_v;
    bool fa_enabled_log = false;
    FaTracker fa;
    llama_context *ctx = nullptr;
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

static std::vector<int> parse_ints(const std::string &log, const std::regex &re) {
    std::vector<int> out;
    for (std::sregex_iterator it(log.begin(), log.end(), re), end; it != end; ++it) {
        out.push_back(std::stoi((*it)[1].str()));
    }
    return out;
}

static void write_meta(const std::string &meta_path, int nv, uint32_t n_ctx, int chunk, int skip,
                       bool check_fa_device, bool debug_break_norot, const std::vector<CtxInfo> &ctxs) {
    std::ofstream f(meta_path + ".tmp");
    if (!f) die("cannot open " + meta_path + ".tmp");
    f << "{\n";
    f << "  \"llama_commit\": \"" << json_escape(LLAMACPP_COMMIT) << "\",\n";
    f << "  \"n_vocab\": " << nv << ",\n";
    f << "  \"n_ctx\": " << n_ctx << ",\n";
    f << "  \"chunk\": " << chunk << ",\n";
    f << "  \"skip\": " << skip << ",\n";
    f << "  \"check_fa_device\": " << (check_fa_device ? "true" : "false") << ",\n";
    f << "  \"debug_break_norot\": " << (debug_break_norot ? "true" : "false") << ",\n";
    f << "  \"contexts\": {\n";
    for (size_t i = 0; i < ctxs.size(); i++) {
        const auto &c = ctxs[i];
        char mib_buf[64];
        snprintf(mib_buf, sizeof mib_buf, "%.4f", c.kv_mib);
        f << "    \"" << json_escape(c.name) << "\": {\n";
        f << "      \"type\": \"" << json_escape(c.type_name) << "\",\n";
        f << "      \"kv_mib\": " << mib_buf << ",\n";
        f << "      \"n_rot_k\": [";
        for (size_t j = 0; j < c.n_rot_k.size(); j++) f << (j ? ", " : "") << c.n_rot_k[j];
        f << "],\n";
        f << "      \"n_rot_v\": [";
        for (size_t j = 0; j < c.n_rot_v.size(); j++) f << (j ? ", " : "") << c.n_rot_v[j];
        f << "],\n";
        f << "      \"fa_enabled_log\": " << (c.fa_enabled_log ? "true" : "false") << ",\n";
        f << "      \"fa_nodes\": " << c.fa.fa_nodes << ",\n";
        f << "      \"fa_devices\": [";
        size_t di = 0;
        for (const auto &d : c.fa.fa_devices) f << (di++ ? ", " : "") << "\"" << json_escape(d) << "\"";
        f << "]\n";
        f << "    }" << (i + 1 < ctxs.size() ? "," : "") << "\n";
    }
    f << "  }\n}\n";
    f.close();
    if (std::rename((meta_path + ".tmp").c_str(), meta_path.c_str()) != 0) die("cannot write " + meta_path);
}

int main(int argc, char **argv) {
    std::string model_path, outdir, meta_path, dump, schemes_arg = "q8_0,q5_0,q4_0,q4_0_norot";
    std::vector<std::pair<std::string, std::string>> ids;
    int threads = 4, ngl = 0, chunk = 256, max_windows = 0, self_windows = 2, skip = 0;
    bool check_fa_device = false, debug_break_norot = false;

    for (int i = 1; i < argc; i++) {
        const std::string k = argv[i];
        if (k == "--check-fa-device") { check_fa_device = true; continue; }
        if (k == "--debug-break-norot") { debug_break_norot = true; continue; }
        if (i + 1 >= argc) die("missing value for " + k);
        const std::string v = argv[++i];
        if (k == "--model") model_path = v;
        else if (k == "--out") outdir = v;
        else if (k == "--meta") meta_path = v;
        else if (k == "--dump") dump = v;
        else if (k == "--schemes") schemes_arg = v;
        else if (k == "--ids") {
            auto p = v.find('=');
            if (p == std::string::npos) die("expected LANG=FILE: " + v);
            ids.push_back({v.substr(0, p), v.substr(p + 1)});
        }
        else if (k == "--threads") threads = atoi(v.c_str());
        else if (k == "--n-gpu-layers") ngl = atoi(v.c_str());
        else if (k == "--chunk") chunk = atoi(v.c_str());
        else if (k == "--max-windows") max_windows = atoi(v.c_str());
        else if (k == "--self-windows") self_windows = atoi(v.c_str());
        else if (k == "--skip") skip = atoi(v.c_str());
        else die("unknown argument: " + k);
    }
    if (model_path.empty() || outdir.empty() || meta_path.empty() || ids.empty() || chunk < 1) {
        die("need --model, --out, --meta, --ids");
    }

    const std::vector<std::string> schemes = split_csv(schemes_arg);
    if (schemes.empty()) die("empty --schemes");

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
            for (long val; is >> val;) w.push_back((llama_token)val);
            if ((int)w.size() < 2 + skip) die("window too short in " + p.second);
            longest = std::max(longest, w.size());
            wins.back().push_back(std::move(w));
        }
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("cannot load " + model_path);

    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (auto &l : wins) for (auto &w : l) for (auto t : w) if (t < 0 || t >= nv) die("token id outside the vocabulary");
    const uint32_t n_ctx = (uint32_t)((longest + 255) / 256 * 256);

    const std::regex re_rot_k("n_rot_k\\s*=\\s*(\\d+)");
    const std::regex re_rot_v("n_rot_v\\s*=\\s*(\\d+)");
    const std::regex re_kv_mib("KV buffer size\\s*=\\s*([0-9.]+)\\s*MiB");
    const std::regex re_fa_en("flash_attn\\s*=\\s*enabled");

    std::vector<CtxInfo> ctxs;
    ctxs.reserve(2 + schemes.size());

    auto add_ctx = [&](const std::string &name, const std::string &type_name, bool norot) {
        if (norot && !debug_break_norot) setenv("LLAMA_ATTN_ROT_DISABLE", "1", 1);
        else unsetenv("LLAMA_ATTN_ROT_DISABLE");

        ctxs.emplace_back();
        CtxInfo &info = ctxs.back();
        info.name = name;
        info.type_name = type_name;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = cp.n_ubatch = (uint32_t)chunk;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.type_k = cp.type_v = parse_type(type_name);
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (check_fa_device) {
            cp.cb_eval = fa_eval_cb;
            cp.cb_eval_user_data = &info.fa;
        }

        const size_t mark = g_log.size();
        info.ctx = llama_init_from_model(model, cp);
        unsetenv("LLAMA_ATTN_ROT_DISABLE");
        if (!info.ctx) die("cannot create context for " + name);

        const std::string seg = g_log.substr(mark);
        info.fa_enabled_log = std::regex_search(seg, re_fa_en);
        info.n_rot_k = parse_ints(seg, re_rot_k);
        info.n_rot_v = parse_ints(seg, re_rot_v);
        info.kv_mib = 0.0;
        for (std::sregex_iterator it(seg.begin(), seg.end(), re_kv_mib), end; it != end; ++it) {
            info.kv_mib += std::stod((*it)[1].str());
        }
    };

    // Reserve guarantees FaTracker pointers remain valid across push_back/emplace_back.
    add_ctx("f16", "f16", false);
    add_ctx("self", "f16", false);
    for (const auto &s : schemes) {
        if (s == "q4_0_norot") add_ctx(s, "q4_0", true);
        else add_ctx(s, s, false);
    }

    fprintf(stderr, "[kv_cache_kl] commit=%s n_vocab=%d n_ctx=%u longest=%zu chunk=%d schemes=%zu check_fa=%d\n",
            LLAMACPP_COMMIT, nv, n_ctx, longest, chunk, schemes.size(), check_fa_device ? 1 : 0);

    llama_batch batch = llama_batch_init(chunk, 0, 1);
    for (size_t li = 0; li < ids.size(); li++) {
        const std::string path = outdir + "/ntrexkv_" + ids[li].first + ".csv";
        if (std::ifstream(path)) {
            fprintf(stderr, "[kv_cache_kl] %s exists, skipped\n", path.c_str());
            continue;
        }
        std::string body = "scheme,window,n,kl_sum,nfp,nq,top1\n";
        const auto t0 = std::chrono::steady_clock::now();
        size_t nw = wins[li].size(), tokens = 0;
        if (max_windows > 0) nw = std::min(nw, (size_t)max_windows);
        for (size_t w = 0; w < nw; w++) {
            const auto &s = wins[li][w];
            const int n = (int)s.size() - 1;
            tokens += n - skip;
            std::vector<double> kl(ctxs.size(), 0.0), nll(ctxs.size(), 0.0);
            std::vector<long> top(ctxs.size(), 0);
            for (auto &c : ctxs) llama_memory_clear(llama_get_memory(c.ctx), true);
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
                std::vector<const float *> z(ctxs.size(), nullptr);
                for (size_t k = 0; k < ctxs.size(); k++) {
                    if (k == 1 && (int)w >= self_windows) continue;
                    if (llama_decode(ctxs[k].ctx, batch) != 0) die("llama_decode failed for " + ctxs[k].name);
                    z[k] = llama_get_logits(ctxs[k].ctx);
                    if (!z[k] || llama_get_logits_ith(ctxs[k].ctx, m - 1) != z[k] + (size_t)(m - 1) * nv) {
                        die("unexpected layout of logits for " + ctxs[k].name);
                    }
                    if (!dump.empty() && li == 0 && w == 0) {
                        std::ofstream d(dump + "/" + ctxs[k].name + ".f32",
                                        at == 0 ? std::ios::binary : std::ios::binary | std::ios::app);
                        d.write((const char *)z[k], (std::streamsize)m * nv * 4);
                        if (!d) die("cannot write dump for " + ctxs[k].name);
                    }
                }
                std::vector<double> kls((size_t)m * ctxs.size(), 0.0), lps((size_t)m * ctxs.size(), 0.0);
                std::vector<char> tops((size_t)m * ctxs.size(), 0);
                #pragma omp parallel num_threads(threads)
                {
                    std::vector<double> p(nv), q(nv), e(nv);
                    #pragma omp for schedule(static)
                    for (int i = std::max(0, skip - at); i < m; i++) {
                        const int target = s[at + i + 1];
                        const float *zp = z[0] + (size_t)i * nv;
                        const auto best = std::max_element(zp, zp + nv) - zp;
                        log_softmax(zp, nv, p);
                        lps[(size_t)i * ctxs.size()] = p[target];
                        const double *lp = p.data(), *lq = q.data();
                        double *ep = e.data();
                        #pragma omp simd
                        for (int v = 0; v < nv; v++) ep[v] = std::exp(lp[v]);
                        for (size_t k = 1; k < ctxs.size(); k++) {
                            if (!z[k]) continue;
                            const float *zq = z[k] + (size_t)i * nv;
                            log_softmax(zq, nv, q);
                            double sum = 0.0;
                            #pragma omp simd reduction(+:sum)
                            for (int v = 0; v < nv; v++) sum += ep[v] * (lp[v] - lq[v]);
                            kls[(size_t)i * ctxs.size() + k] = sum;
                            lps[(size_t)i * ctxs.size() + k] = q[target];
                            tops[(size_t)i * ctxs.size() + k] = (std::max_element(zq, zq + nv) - zq != best);
                        }
                    }
                }
                for (int i = 0; i < m; i++) {
                    for (size_t k = 0; k < ctxs.size(); k++) {
                        kl[k] += kls[(size_t)i * ctxs.size() + k];
                        nll[k] -= lps[(size_t)i * ctxs.size() + k];
                        top[k] += tops[(size_t)i * ctxs.size() + k];
                    }
                }
            }
            for (size_t k = 1; k < ctxs.size(); k++) {
                if (k == 1 && (int)w >= self_windows) continue;
                char row[256];
                snprintf(row, sizeof row, "%s,%zu,%d,%.12g,%.9f,%.9f,%ld\n",
                         ctxs[k].name.c_str(), w, n - skip, kl[k], nll[0], nll[k], top[k]);
                body += row;
            }
        }
        std::ofstream(path + ".tmp") << body;
        if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) die("cannot write " + path);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[kv_cache_kl] %s: %zu windows, %zu tokens, %.1f s\n", ids[li].first.c_str(), nw, tokens, sec);
    }

    write_meta(meta_path, nv, n_ctx, chunk, skip, check_fa_device, debug_break_norot, ctxs);
    llama_batch_free(batch);
    for (auto &c : ctxs) llama_free(c.ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
