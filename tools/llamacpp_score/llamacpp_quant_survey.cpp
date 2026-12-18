// llamacpp_quant_survey: minimal quantizer calling llama_model_quantize() against shipped libllama.so.
// Usage: llamacpp_quant_survey <in.gguf> <out.gguf> <Q8_0|Q4_K_M|Q3_K_M|TQ2_0|TQ1_0|Q4_0|Q5_1> [nthread]
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

static llama_ftype parse_ftype(const std::string &s) {
    static const std::map<std::string, llama_ftype> m = {
        {"Q8_0", LLAMA_FTYPE_MOSTLY_Q8_0},
        {"Q4_K_M", LLAMA_FTYPE_MOSTLY_Q4_K_M},
        {"Q3_K_M", LLAMA_FTYPE_MOSTLY_Q3_K_M},
        {"TQ2_0", LLAMA_FTYPE_MOSTLY_TQ2_0},
        {"TQ1_0", LLAMA_FTYPE_MOSTLY_TQ1_0},
        {"Q4_0", LLAMA_FTYPE_MOSTLY_Q4_0},
        {"Q5_1", LLAMA_FTYPE_MOSTLY_Q5_1},
    };
    auto it = m.find(s);
    if (it == m.end()) {
        fprintf(stderr, "llamacpp_quant_survey: unknown ftype '%s'\n", s.c_str());
        exit(2);
    }
    return it->second;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "Usage: %s <in.gguf> <out.gguf> <FTYPE> [nthread]\n", argv[0]);
        return 2;
    }
    const std::string fin = argv[1];
    const std::string fout = argv[2];
    const std::string ftype_s = argv[3];
    int nthread = argc == 5 ? atoi(argv[4]) : 4;

    llama_backend_init();
    llama_model_quantize_params p = llama_model_quantize_default_params();
    p.ftype = parse_ftype(ftype_s);
    p.nthread = nthread;
    p.max_buf_size = 2ULL << 30;  // 2 GiB buffer cap to stay safe inside Kaggle VM RAM

    fprintf(stderr, "[llamacpp_quant_survey] %s -> %s (%s, threads=%d)\n",
            fin.c_str(), fout.c_str(), ftype_s.c_str(), nthread);
    const uint32_t rc = llama_model_quantize(fin.c_str(), fout.c_str(), &p);
    llama_backend_free();
    if (rc != 0) {
        fprintf(stderr, "[llamacpp_quant_survey] failed with code %u\n", rc);
        return (int)rc;
    }
    return 0;
}
