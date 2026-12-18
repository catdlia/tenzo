// llamacpp_tok_survey: tokenizer checks against the vocabulary stored in a GGUF (E12 survey, Amendment A1).
// Extends T53's llamacpp_tok.cpp with `--mode detok_raw` (raw piece concatenation via llama_token_to_piece
// without clean_spaces post-processing), leaving llamacpp_tok.cpp untouched.
//
//   llamacpp_tok_survey --model GGUF --mode info
//   llamacpp_tok_survey --model GGUF --mode tokenize  --in texts.txt   one text per line  -> one line of ids per text
//   llamacpp_tok_survey --model GGUF --mode detok     --in ids.txt     one window per line -> llama_detokenize output
//   llamacpp_tok_survey --model GGUF --mode detok_raw --in ids.txt     one window per line -> raw piece concat
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef LLAMACPP_COMMIT
#define LLAMACPP_COMMIT "unknown"
#endif

static void quiet(ggml_log_level, const char *, void *) {}

static std::string unescape(const std::string &s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { o += '\n'; i++; }
        else if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\\') { o += '\\'; i++; }
        else o += s[i];
    }
    return o;
}

static std::string escape(const std::string &s) {
    std::string o;
    for (char c : s) { if (c == '\n') o += "\\n"; else if (c == '\\') o += "\\\\"; else o += c; }
    return o;
}

int main(int argc, char **argv) {
    std::string model, mode, in;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        if (k == "--model" && i + 1 < argc) model = argv[++i];
        else if (k == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (k == "--in" && i + 1 < argc) in = argv[++i];
        else { fprintf(stderr, "usage: llamacpp_tok_survey --model GGUF --mode info|tokenize|detok|detok_raw [--in FILE]\n"); return 2; }
    }
    if (model.empty() || mode.empty()) return 2;
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(model.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", model.c_str()); return 3; }
    const llama_vocab *v = llama_model_get_vocab(m);

    if (mode == "info") {
        printf("commit=%s n_vocab=%d vocab_type=%d bos=%d eos=%d add_bos=%d add_eos=%d\n", LLAMACPP_COMMIT, llama_vocab_n_tokens(v),
               (int)llama_vocab_type(v), llama_vocab_bos(v), llama_vocab_eos(v), (int)llama_vocab_get_add_bos(v),
               (int)llama_vocab_get_add_eos(v));
        return 0;
    }
    std::ifstream f(in);
    if (!f) { fprintf(stderr, "cannot open %s\n", in.c_str()); return 2; }
    std::string line;
    std::vector<char> buf(64);
    while (std::getline(f, line)) {
        if (mode == "tokenize") {
            line = unescape(line);
            std::vector<llama_token> t(line.size() + 16);
            int n = llama_tokenize(v, line.data(), (int32_t)line.size(), t.data(), (int32_t)t.size(), false, false);
            if (n < 0) { t.resize(-n); n = llama_tokenize(v, line.data(), (int32_t)line.size(), t.data(), (int32_t)t.size(), false, false); }
            for (int i = 0; i < n; i++) printf("%s%d", i ? " " : "", t[i]);
            printf("\n");
        } else if (mode == "detok") {
            std::istringstream is(line);
            std::vector<llama_token> t;
            long x;
            while (is >> x) t.push_back((llama_token)x);
            std::string out(t.size() * 48 + 64, '\0');
            int n = llama_detokenize(v, t.data(), (int32_t)t.size(), &out[0], (int32_t)out.size(), false, false);
            if (n < 0) { out.assign(-n + 8, '\0'); n = llama_detokenize(v, t.data(), (int32_t)t.size(), &out[0], (int32_t)out.size(), false, false); }
            out.resize(n < 0 ? 0 : n);
            printf("%s\n", escape(out).c_str());
        } else if (mode == "detok_raw") {
            std::istringstream is(line);
            std::vector<llama_token> t;
            long x;
            while (is >> x) t.push_back((llama_token)x);
            std::string out;
            out.reserve(t.size() * 12 + 16);
            for (llama_token tid : t) {
                int n = llama_token_to_piece(v, tid, buf.data(), (int32_t)buf.size(), 0, false);
                if (n < 0) {
                    buf.resize((size_t)(-n) + 8);
                    n = llama_token_to_piece(v, tid, buf.data(), (int32_t)buf.size(), 0, false);
                }
                if (n > 0) out.append(buf.data(), (size_t)n);
            }
            printf("%s\n", escape(out).c_str());
        } else return 2;
    }
    llama_model_free(m);
    return 0;
}
