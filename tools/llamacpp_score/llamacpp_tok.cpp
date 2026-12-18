// llamacpp_tok: tokenizer checks against the vocabulary stored in a GGUF (V1 of the T53 plan). Loads the vocabulary
// only; no weights are read.
//
//   llamacpp_tok --model GGUF --mode info
//   llamacpp_tok --model GGUF --mode tokenize --in texts.txt   one text per line  -> one line of ids per text
//   llamacpp_tok --model GGUF --mode detok    --in ids.txt     one window per line -> one line of text per window
//
// tokenize adds no special token and does not parse special tokens (add_special = false, parse_special = false); detok
// does not remove or unparse special tokens, so the BOS at the start of a window comes out as its text.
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

// Texts with line breaks travel one per line: "\\n" stands for a line feed and "\\\\" for a backslash.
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
        else { fprintf(stderr, "usage: llamacpp_tok --model GGUF --mode info|tokenize|detok [--in FILE]\n"); return 2; }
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
        } else return 2;
    }
    llama_model_free(m);
    return 0;
}
