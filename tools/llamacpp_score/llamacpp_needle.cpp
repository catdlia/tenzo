// llamacpp_needle: greedy answers to several questions about one long context under a chosen KV-cache type (results/2026-12-22_long/PLAN.md, part 2).
//
// Input (--in FILE), one record per line, ids only, nothing is tokenized here:
//   C <context id> <ids of the shared prefix>
//   Q <question id> <ids of the rest of the prompt>
//   G <question id> <number of scored ids at the end> <ids of the gold answer>        (optional, belongs to the question of the same id)
// Output (--out FILE.tsv): context, question, generated ids, stop reason (eog | length), mean and sum of log p of the scored gold ids.
//
// The prefix is decoded once into sequence 0 and shared with one sequence per question (unified cache), all questions are answered in one batch. Every
// configuration runs exactly the same calls: flash attention on, the same n_ubatch, full-size SWA cache, so configurations differ in the cache type only.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

static std::string g_log;
static void log_cb(enum ggml_log_level, const char *text, void *) { g_log += text; fputs(text, stderr); }

static ggml_type parse_type(const std::string &s) {
    static const std::map<std::string, ggml_type> m = {{"f16", GGML_TYPE_F16}, {"q8_0", GGML_TYPE_Q8_0}, {"q5_1", GGML_TYPE_Q5_1}, {"q5_0", GGML_TYPE_Q5_0}, {"q4_0", GGML_TYPE_Q4_0}};
    auto it = m.find(s);
    if (it == m.end()) { fprintf(stderr, "unknown cache type %s\n", s.c_str()); exit(2); }
    return it->second;
}

struct Question { int id; std::vector<llama_token> tail, gold; int n_score = 0; };
struct Context { int id; std::vector<llama_token> prefix; std::vector<Question> q; };

static std::vector<Context> read_input(const std::string &path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(2); }
    std::vector<Context> out;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string k;
        int id, t, ns = 0;
        if (!(is >> k >> id)) continue;
        if (k == "G" && !(is >> ns)) exit(2);
        std::vector<llama_token> v;
        while (is >> t) v.push_back(t);
        if (k == "C") { out.push_back({id, v, {}}); }
        else if (k == "Q") { Question q; q.id = id; q.tail = v; out.back().q.push_back(q); }
        else if (k == "G") { auto &q = out.back().q.back(); if (q.id != id) exit(2); q.gold = v; q.n_score = ns; }
        else exit(2);
    }
    return out;
}

static void add(llama_batch &b, llama_token t, llama_pos p, llama_seq_id s, bool logits) {
    const int i = b.n_tokens++;
    b.token[i] = t; b.pos[i] = p; b.n_seq_id[i] = 1; b.seq_id[i][0] = s; b.logits[i] = logits;
}

int main(int argc, char **argv) {
    std::string model_path, in, out, kv = "f16";
    int n_predict = 96, ngl = 999, threads = 4, n_ubatch = 512, max_contexts = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v; else if (k == "--in") in = v; else if (k == "--out") out = v; else if (k == "--kv") kv = v;
        else if (k == "--n-predict") n_predict = atoi(v.c_str()); else if (k == "--n-gpu-layers") ngl = atoi(v.c_str());
        else if (k == "--threads") threads = atoi(v.c_str()); else if (k == "--n-ubatch") n_ubatch = atoi(v.c_str());
        else if (k == "--max-contexts") max_contexts = atoi(v.c_str());
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    auto ctxs = read_input(in);
    if (max_contexts > 0 && (int)ctxs.size() > max_contexts) ctxs.resize(max_contexts);
    size_t cells = 0, n_seq = 1;
    for (auto &c : ctxs) {
        size_t s = c.prefix.size();
        for (auto &q : c.q) s += q.tail.size() + std::max((size_t)n_predict, q.gold.size());
        cells = std::max(cells, s);
        n_seq = std::max(n_seq, c.q.size() + 1);
    }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) return 3;
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)((cells + 255) / 256 * 256);
    cp.n_batch = 2048;
    cp.n_ubatch = n_ubatch;
    cp.n_seq_max = (uint32_t)n_seq;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = parse_type(kv);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full = true;
    cp.kv_unified = true;
    const size_t mark = g_log.size();
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 6;
    if (!std::regex_search(g_log.substr(mark), std::regex("flash_attn\\s*=\\s*enabled"))) { fprintf(stderr, "flash attention is off: stop\n"); return 7; }
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch b = llama_batch_init(cp.n_batch, 0, 1);

    std::ofstream f(out + ".tmp");
    f << "context\tquestion\tstop\tgold_n\tgold_lp_sum\tids\n";
    auto argmax = [&](const float *l) { return (llama_token)(std::max_element(l, l + n_vocab) - l); };
    const auto t0 = std::chrono::steady_clock::now();
    double t_prefix = 0;
    for (auto &c : ctxs) {
        const auto t1 = std::chrono::steady_clock::now();
        const int np = (int)c.prefix.size(), nq = (int)c.q.size();
        llama_memory_clear(mem, true);
        for (int i = 0; i < np; i += cp.n_batch) {
            b.n_tokens = 0;
            for (int j = i; j < std::min(np, i + (int)cp.n_batch); j++) add(b, c.prefix[j], j, 0, false);
            if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed on context %d\n", c.id); return 9; }
        }
        llama_synchronize(ctx);
        t_prefix += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        for (int s = 1; s <= nq; s++) llama_memory_seq_cp(mem, 0, s, -1, -1);
        // answers
        std::vector<std::vector<llama_token>> gen(nq);
        std::vector<llama_token> cur(nq);
        std::vector<std::string> stop(nq, "length");
        std::vector<char> live(nq, 1);
        for (int s = 0; s < nq; s++) {                       // the tails one after another: each is one short batch
            b.n_tokens = 0;
            for (size_t j = 0; j < c.q[s].tail.size(); j++) add(b, c.q[s].tail[j], np + (int)j, s + 1, j + 1 == c.q[s].tail.size());
            if (llama_decode(ctx, b)) return 9;
            cur[s] = argmax(llama_get_logits_ith(ctx, b.n_tokens - 1));
        }
        for (int step = 0; step < n_predict; step++) {
            b.n_tokens = 0;
            std::vector<int> at(nq, -1);
            for (int s = 0; s < nq; s++) {
                if (!live[s]) continue;
                if (llama_vocab_is_eog(vocab, cur[s])) { live[s] = 0; stop[s] = "eog"; continue; }
                gen[s].push_back(cur[s]);
                if (step + 1 == n_predict) continue;
                at[s] = b.n_tokens;
                add(b, cur[s], np + (int)c.q[s].tail.size() + step, s + 1, true);
            }
            if (!b.n_tokens) break;
            if (llama_decode(ctx, b)) return 9;
            for (int s = 0; s < nq; s++) if (at[s] >= 0) cur[s] = argmax(llama_get_logits_ith(ctx, at[s]));
        }
        // log p of the gold answer, teacher-forced, from the same shared prefix
        for (int s = 0; s < nq; s++) {
            const auto &q = c.q[s];
            double lp = 0;
            if (q.n_score > 0) {
                if (!llama_memory_seq_rm(mem, s + 1, np, -1)) { fprintf(stderr, "seq_rm failed\n"); return 10; }
                b.n_tokens = 0;
                std::vector<llama_token> all = q.tail;
                all.insert(all.end(), q.gold.begin(), q.gold.end());
                const int n = (int)all.size(), first = n - q.n_score;           // positions first-1 .. n-2 predict the scored ids
                for (int j = 0; j < n - 1; j++) add(b, all[j], np + j, s + 1, j >= first - 1);
                if (llama_decode(ctx, b)) return 9;
                for (int j = first - 1; j < n - 1; j++) {
                    const float *l = llama_get_logits_ith(ctx, j);
                    const double mx = *std::max_element(l, l + n_vocab);
                    double z = 0;
                    for (int v = 0; v < n_vocab; v++) z += std::exp((double)l[v] - mx);
                    lp += (double)l[all[j + 1]] - mx - std::log(z);
                }
            }
            char num[64];
            snprintf(num, sizeof num, "%.6f", lp);
            f << c.id << '\t' << q.id << '\t' << stop[s] << '\t' << q.n_score << '\t' << num << '\t';
            for (size_t j = 0; j < gen[s].size(); j++) f << (j ? " " : "") << gen[s][j];
            f << '\n';
        }
        f.flush();
    }
    f.close();
    if (std::rename((out + ".tmp").c_str(), out.c_str())) return 11;
    const char *rot = getenv("LLAMA_ATTN_ROT_DISABLE");
    fprintf(stderr, "[llamacpp_needle] kv=%s rot_disable=%s contexts=%zu n_ctx=%u n_ubatch=%d prefix_s=%.1f total_s=%.1f\n", kv.c_str(), rot ? rot : "0", ctxs.size(), cp.n_ctx, n_ubatch, t_prefix,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
