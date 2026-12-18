// ggml_quant_ref: quantize float32 data with the real ggml code and write back what the engine would read.
//
//   ggml_quant_ref <type: q4_0|q8_0|q5_1|iq4_nl|f16> <path>=cpu|ref <in.f32> <out_dequant.f32> [out_blocks.bin]
//
//  cpu: ggml_get_type_traits_cpu(type)->from_float  - what ggml_set_rows (the KV cache write of llama.cpp, ggml-cpu/ops.cpp)
//                                                     calls for the destination type (q8_0: the AVX/AVX2 routine on x86 builds)
//  ref: ggml_get_type_traits(type)->from_float_ref  - the portable reference routine (ggml-quants.c, *_ref)
// Dequantization is ggml_get_type_traits(type)->to_float. For f16 the data goes through ggml_fp32_to_fp16 and back.
// The input is a flat float32 array whose length is a multiple of the block size (32); blocks follow each other as in a KV row.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static ggml_type parse(const std::string & s) {
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q5_1") return GGML_TYPE_Q5_1;
    if (s == "iq4_nl") return GGML_TYPE_IQ4_NL;
    if (s == "f16") return GGML_TYPE_F16;
    fprintf(stderr, "unknown type %s\n", s.c_str());
    exit(2);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <type> <cpu|ref> <in.f32> <out_dequant.f32> [out_blocks.bin]\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    const ggml_type type = parse(argv[1]);
    const bool use_cpu = std::string(argv[2]) == "cpu";
    FILE * f = fopen(argv[3], "rb");
    if (!f) { perror("in"); return 1; }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    const int64_t n = bytes / (long) sizeof(float);
    std::vector<float> x(n), y(n);
    if ((long) fread(x.data(), sizeof(float), n, f) != n) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);

    const ggml_type_traits * tt = ggml_get_type_traits(type);
    const int64_t blck = tt->blck_size;
    if (n % blck) { fprintf(stderr, "n=%lld not a multiple of %lld\n", (long long) n, (long long) blck); return 1; }
    std::vector<uint8_t> q((size_t) (n / blck) * tt->type_size);
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(n);
        for (int64_t i = 0; i < n; ++i) h[i] = ggml_fp32_to_fp16(x[i]);
        memcpy(q.data(), h.data(), q.size());
        for (int64_t i = 0; i < n; ++i) y[i] = ggml_fp16_to_fp32(h[i]);
    } else {
        ggml_from_float_t from_float = use_cpu ? ggml_get_type_traits_cpu(type)->from_float : tt->from_float_ref;
        if (!from_float || !tt->to_float) { fprintf(stderr, "type has no from_float/to_float\n"); return 1; }
        from_float(x.data(), q.data(), n);
        tt->to_float(q.data(), y.data(), n);
    }
    FILE * g = fopen(argv[4], "wb");
    fwrite(y.data(), sizeof(float), n, g);
    fclose(g);
    if (argc > 5) {
        FILE * h = fopen(argv[5], "wb");
        fwrite(q.data(), 1, q.size(), h);
        fclose(h);
    }
    printf("type=%s path=%s n=%lld block=%lld type_size=%zu\n", tt->type_name, use_cpu ? "cpu" : "ref", (long long) n, (long long) blck, tt->type_size);
    return 0;
}
