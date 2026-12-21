// llamacpp_score_e13: copy of llamacpp_score_survey.cpp for E13 (same scoring semantics, [llamacpp_score] log prefix
// so that scripts/e13_kv_bytes.py parses the KV buffer blocks; explicit --split-mode, multi-language, rot header).
//   # model=<name> kv=<k>_<v> lang=<lang> windows=<n> ids_sha256=<16 hex> engine=... commit=... (key=value pairs)
//   w <window id> <scored tokens> <window NLL, %.9f>
//   lp <per-token log-probabilities, %.9f>
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#ifndef LLAMACPP_COMMIT
#define LLAMACPP_COMMIT "unknown"
#endif

// ------------------------------------------------------------------ sha256 (public-domain style, for ids_sha256)
namespace sha {
struct Ctx { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; };
static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void block(Ctx &c, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = c.h[0], b = c.h[1], cc = c.h[2], d = c.h[3], e = c.h[4], f = c.h[5], g = c.h[6], h = c.h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & cc) ^ (b & cc));
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c.h[0] += a; c.h[1] += b; c.h[2] += cc; c.h[3] += d; c.h[4] += e; c.h[5] += f; c.h[6] += g; c.h[7] += h;
}
static std::string of_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    Ctx c{{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19}, 0, {0}, 0};
    std::vector<char> chunk(1 << 20);
    while (f) {
        f.read(chunk.data(), chunk.size());
        size_t got = (size_t)f.gcount();
        c.len += got;
        const uint8_t *p = (const uint8_t *)chunk.data();
        while (got) {
            size_t take = std::min(got, 64 - c.n);
            memcpy(c.buf + c.n, p, take);
            c.n += take; p += take; got -= take;
            if (c.n == 64) { block(c, c.buf); c.n = 0; }
        }
    }
    uint64_t bits = c.len * 8;
    c.buf[c.n++] = 0x80;
    if (c.n > 56) { memset(c.buf + c.n, 0, 64 - c.n); block(c, c.buf); c.n = 0; }
    memset(c.buf + c.n, 0, 56 - c.n);
    for (int i = 0; i < 8; i++) c.buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    block(c, c.buf);
    char out[65];
    for (int i = 0; i < 8; i++) snprintf(out + 8 * i, 9, "%08x", c.h[i]);
    return std::string(out);
}
}  // namespace sha

// ------------------------------------------------------------------ helpers
static std::string g_log;  // everything llama.cpp logs, for the flash-attention and offload checks
static void log_cb(ggml_log_level, const char *text, void *) {
    g_log += text;
    fputs(text, stderr);
}

static ggml_type parse_type(const std::string &s) {
    static const std::map<std::string, ggml_type> m = {
        {"f32", GGML_TYPE_F32}, {"f16", GGML_TYPE_F16}, {"bf16", GGML_TYPE_BF16}, {"q8_0", GGML_TYPE_Q8_0},
        {"q4_0", GGML_TYPE_Q4_0}, {"q4_1", GGML_TYPE_Q4_1}, {"q5_0", GGML_TYPE_Q5_0}, {"q5_1", GGML_TYPE_Q5_1},
        {"iq4_nl", GGML_TYPE_IQ4_NL}};
    auto it = m.find(s);
    if (it == m.end()) { fprintf(stderr, "unknown cache type '%s'\n", s.c_str()); exit(2); }
    return it->second;
}

static std::vector<std::vector<llama_token>> read_ids(const std::string &path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    std::vector<std::vector<llama_token>> out;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::vector<llama_token> w;
        long v;
        while (is >> v) w.push_back((llama_token)v);
        if (!w.empty()) out.push_back(std::move(w));
    }
    return out;
}

static std::string cpu_flags() {
    std::string s;
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0 && s.empty()) s = line.substr(line.find(':') + 2);
        if (line.rfind("flags", 0) == 0) {
            std::string flags = line.substr(line.find(':') + 2), keep;
            for (const char *k : {"avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_bf16", "avx_vnni", "amx_tile"}) {
                std::string pat = std::string(" ") + k + " ";
                if ((" " + flags + " ").find(pat) != std::string::npos) keep += std::string(keep.empty() ? "" : ",") + k;
            }
            s += " [" + keep + "]";
            break;
        }
    }
    return s;
}

struct Args {
    std::string model, name, out, wtype = "unknown", backend = "cpu", split_mode = "layer";
    std::vector<std::pair<std::string, std::string>> ids;  // lang -> file
    std::vector<std::pair<std::string, std::string>> kv;   // (type_k, type_v)
    int threads = 4, n_gpu_layers = 0, max_windows = 0, n_ubatch = 0;
};

static void usage() {
    fprintf(stderr,
            "llamacpp_score_e13 --model GGUF --name NAME --out DIR --ids LANG=FILE [--ids ...] --kv K/V[,K/V...]\n"
            "                      [--threads N] [--n-gpu-layers N] [--n-ubatch N] [--wtype LABEL] [--backend cpu|cuda]\n"
            "                      [--split-mode none|layer|row] [--max-windows N]\n"
            "writes DIR/<K>_<V>_<LANG>.txt for every pair; cache types: f32 f16 bf16 q8_0 q4_0 q4_1 q5_0 q5_1 iq4_nl\n");
    exit(2);
}

int main(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (k == "--model") a.model = next();
        else if (k == "--name") a.name = next();
        else if (k == "--out") a.out = next();
        else if (k == "--wtype") a.wtype = next();
        else if (k == "--backend") a.backend = next();
        else if (k == "--split-mode") a.split_mode = next();
        else if (k == "--threads") a.threads = atoi(next().c_str());
        else if (k == "--n-gpu-layers") a.n_gpu_layers = atoi(next().c_str());
        else if (k == "--n-ubatch") a.n_ubatch = atoi(next().c_str());
        else if (k == "--max-windows") a.max_windows = atoi(next().c_str());
        else if (k == "--ids") { std::string v = next(); auto p = v.find('='); if (p == std::string::npos) usage(); a.ids.push_back({v.substr(0, p), v.substr(p + 1)}); }
        else if (k == "--kv") {
            std::string v = next();
            std::istringstream is(v);
            std::string item;
            while (std::getline(is, item, ',')) { auto p = item.find('/'); if (p == std::string::npos) usage(); a.kv.push_back({item.substr(0, p), item.substr(p + 1)}); }
        } else usage();
    }
    if (a.model.empty() || a.out.empty() || a.ids.empty() || a.kv.empty() || a.name.empty()) usage();

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    std::map<std::string, std::vector<std::vector<llama_token>>> wins;
    std::map<std::string, std::string> ids_sha;
    size_t longest = 0;
    for (auto &p : a.ids) {
        wins[p.first] = read_ids(p.second);
        ids_sha[p.first] = sha::of_file(p.second).substr(0, 16);
        for (auto &w : wins[p.first]) longest = std::max(longest, w.size());
    }
    const int n_ctx = (int)((longest + 255) / 256 * 256);  // >= longest window, multiple of the cache padding
    fprintf(stderr, "[llamacpp_score] %zu languages, longest window %zu ids, n_ctx %d, split_mode=%s\n",
            wins.size(), longest, n_ctx, a.split_mode.c_str());

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.n_gpu_layers;
    if (a.split_mode == "none") mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    else if (a.split_mode == "layer") mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    else if (a.split_mode == "row") mp.split_mode = LLAMA_SPLIT_MODE_ROW;
    else { fprintf(stderr, "unknown split-mode '%s'\n", a.split_mode.c_str()); return 2; }
    llama_model *model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", a.model.c_str()); return 3; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    char desc[256];
    llama_model_desc(model, desc, sizeof desc);
    for (auto &w : wins)
        for (auto &seq : w.second)
            for (auto t : seq)
                if (t < 0 || t >= n_vocab) { fprintf(stderr, "token id %d outside the vocabulary (%d)\n", (int)t, n_vocab); return 4; }

    const std::string cpu = cpu_flags();
    std::string mkdir_cmd = "mkdir -p '" + a.out + "'";
    if (system(mkdir_cmd.c_str()) != 0) return 5;

    int rc = 0;
    for (auto &kvp : a.kv) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = n_ctx;
        cp.n_ubatch = a.n_ubatch > 0 ? a.n_ubatch : n_ctx;
        cp.n_seq_max = 1;
        cp.n_threads = a.threads;
        cp.n_threads_batch = a.threads;
        cp.type_k = parse_type(kvp.first);
        cp.type_v = parse_type(kvp.second);
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.no_perf = false;
        const size_t log_mark = g_log.size();
        llama_context *ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "cannot create a context for %s/%s\n", kvp.first.c_str(), kvp.second.c_str()); return 6; }
        const std::string new_log = g_log.substr(log_mark);
        // the context must report flash attention as enabled; anything else changes what the configuration means
        if (!std::regex_search(new_log, std::regex("flash_attn\\s*=\\s*enabled"))) {
            fprintf(stderr, "flash attention is not reported as enabled for %s/%s: stop\n", kvp.first.c_str(), kvp.second.c_str());
            return 7;
        }
        int n_rot_k = -1;
        int n_rot_v = -1;
        bool rot_disabled_msg = (new_log.find("attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)") != std::string::npos);
        {
            std::smatch rm;
            if (std::regex_search(new_log, rm, std::regex("n_rot_k\\s*=\\s*(\\d+)"))) n_rot_k = std::stoi(rm[1]);
            if (std::regex_search(new_log, rm, std::regex("n_rot_v\\s*=\\s*(\\d+)"))) n_rot_v = std::stoi(rm[1]);
        }
        const char *rot_env = std::getenv("LLAMA_ATTN_ROT_DISABLE");
        const bool want_rot_off = (rot_env != nullptr && rot_env[0] != '\0' && std::string(rot_env) != "0");
        if (want_rot_off && !(rot_disabled_msg && n_rot_k == 0 && n_rot_v == 0)) {
            fprintf(stderr, "LLAMA_ATTN_ROT_DISABLE=1 requested but log did not confirm disable for %s/%s (msg=%d n_rot_k=%d n_rot_v=%d): stop\n",
                    kvp.first.c_str(), kvp.second.c_str(), rot_disabled_msg ? 1 : 0, n_rot_k, n_rot_v);
            return 12;
        }
        const char *rot_tag = (kvp.first == "f16" && kvp.second == "f16") ? "na" : (want_rot_off ? "off" : "on");
        int graph_splits = -1;
        std::string kvdev;
        {
            std::smatch sm;
            if (std::regex_search(new_log, sm, std::regex("sched_reserve: graph[^\\n]*splits = (\\d+)"))) graph_splits = std::stoi(sm[1]);
            std::regex kv_re("(\\S+) KV buffer size");
            auto it = std::sregex_iterator(new_log.begin(), new_log.end(), kv_re);
            auto end = std::sregex_iterator();
            std::vector<std::string> devs;
            for (; it != end; ++it) {
                std::string d = (*it)[1];
                if (std::find(devs.begin(), devs.end(), d) == devs.end()) devs.push_back(d);
            }
            for (size_t di = 0; di < devs.size(); di++) kvdev += (di ? "," : "") + devs[di];
            if (kvdev.empty()) kvdev = "?";
            fprintf(stderr, "[llamacpp_score] %s/%s graph_splits=%d kv_buffer=%s n_rot_k=%d n_rot_v=%d rot_disabled=%d\n",
                    kvp.first.c_str(), kvp.second.c_str(), graph_splits, kvdev.c_str(), n_rot_k, n_rot_v, rot_disabled_msg ? 1 : 0);
        }
        llama_memory_t mem = llama_get_memory(ctx);
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);

        for (auto &lw : wins) {
            const std::string &lang = lw.first;
            const auto &W = lw.second;
            size_t n_do = W.size();
            if (a.max_windows > 0) n_do = std::min(n_do, (size_t)a.max_windows);
            const std::string path = a.out + "/" + kvp.first + "_" + kvp.second + "_" + lang + ".txt";
            std::string body;
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t wi = 0; wi < n_do; wi++) {
                const auto &ids = W[wi];
                const int n = (int)ids.size();
                if (n < 2) { fprintf(stderr, "window %zu has fewer than 2 ids\n", wi); return 8; }
                llama_memory_clear(mem, true);
                batch.n_tokens = n - 1;
                for (int i = 0; i < n - 1; i++) {
                    batch.token[i] = ids[i];
                    batch.pos[i] = i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i] = 1;
                }
                const int r = llama_decode(ctx, batch);
                if (r != 0) { fprintf(stderr, "llama_decode returned %d on window %zu\n", r, wi); return 9; }
                const float *lg0 = llama_get_logits(ctx);
                if (!lg0 || llama_get_logits_ith(ctx, 0) != lg0 || llama_get_logits_ith(ctx, n - 2) != lg0 + (size_t)(n - 2) * n_vocab) {
                    fprintf(stderr, "unexpected logits layout in window %zu\n", wi);
                    return 10;
                }
                std::vector<double> lps(n - 1);
                #pragma omp parallel for schedule(static) num_threads(a.threads)
                for (int i = 0; i < n - 1; i++) {
                    const float *lg = lg0 + (size_t)i * n_vocab;
                    double mx = lg[0];
                    for (int v = 1; v < n_vocab; v++) mx = std::max(mx, (double)lg[v]);
                    double s = 0.0;
                    for (int v = 0; v < n_vocab; v++) s += std::exp((double)lg[v] - mx);
                    lps[i] = ((double)lg[ids[i + 1]] - mx) - std::log(s);
                }
                std::string lp_line = "lp";
                double nll = 0.0;
                char num[48];
                for (int i = 0; i < n - 1; i++) {
                    nll -= lps[i];
                    snprintf(num, sizeof num, " %.9f", lps[i]);
                    lp_line += num;
                }
                snprintf(num, sizeof num, "%.9f", nll);
                body += "w " + std::to_string(wi) + " " + std::to_string(n - 1) + " " + num + "\n" + lp_line + "\n";
            }
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::ostringstream hd;
            hd << "# model=" << a.name << " kv=" << kvp.first << "_" << kvp.second << " lang=" << lang
               << " windows=" << W.size() << " ids_sha256=" << ids_sha[lang]
               << " engine=llama.cpp commit=" << LLAMACPP_COMMIT << " backend=" << a.backend << " type_k=" << kvp.first
               << " type_v=" << kvp.second << " wtype=" << a.wtype << " fa=1 threads=" << a.threads
               << " n_ctx=" << n_ctx << " n_ubatch=" << cp.n_ubatch << " n_vocab=" << n_vocab << " ngl=" << a.n_gpu_layers
               << " split_mode=" << a.split_mode << " graph_splits=" << graph_splits << " kvdev=" << kvdev
               << " rot=" << rot_tag << " n_rot_k=" << n_rot_k << " n_rot_v=" << n_rot_v
               << " rot_disabled=" << (rot_disabled_msg ? 1 : 0)
               << " scored_windows=" << n_do << " arch=\"" << desc << "\" cpu=\"" << cpu << "\"";
            std::ofstream out(path + ".tmp");
            out << hd.str() << "\n" << body;
            out.close();
            if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 11; }
            fprintf(stderr, "[llamacpp_score] %s/%s %s: %zu windows in %.1f s\n", kvp.first.c_str(), kvp.second.c_str(), lang.c_str(), n_do, secs);
        }
        llama_batch_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
