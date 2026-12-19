// ggml_hadamard_ref: apply the REAL ggml op that llama.cpp uses for the attention rotation of a quantized KV cache.
//
//   ggml_hadamard_ref <n> <in.f32> <out_fwht.f32> [out_dense.f32]
//
// The input is a flat float32 array, rows of n floats (n a power of two). llama_mul_mat_hadamard (src/llama-impl.h) reshapes the tensor to
// [n, rows], calls ggml_mul_mat(rot, x) and sets the hint GGML_HINT_SRC0_IS_HADAMARD; on the CPU backend that dispatches to the FWHT of
// ggml/src/ggml-cpu/ops.cpp (ggml_compute_forward_fwht_impl). out_fwht is that path; out_dense (optional) is the same mul_mat WITHOUT the hint, i.e. the dense
// matmul with the matrix of ggml_gen_hadamard (src/llama-kv-cache.cpp:23, copied below), to show how far the two differ numerically.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// copy of ggml_gen_hadamard (src/llama-kv-cache.cpp:23-57), F32 case only: orthonormal Walsh-Hadamard matrix, res^2 == I
static void gen_hadamard(float * data, int n) {
    data[0 * n + 0] = 1.0 / sqrtf(n);
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i * n + j];
                data[(i + s) * n + (j    )] =  val;
                data[(i    ) * n + (j + s)] =  val;
                data[(i + s) * n + (j + s)] = -val;
            }
        }
    }
}

static std::vector<float> run(const std::vector<float> & x, int n, bool hint) {
    const int64_t rows = (int64_t) x.size() / n;
    const size_t mem = 4 * ggml_tensor_overhead() + ggml_graph_overhead() + (2 * x.size() + (size_t) n * n) * sizeof(float) + (1 << 20);
    ggml_init_params p = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n);
    gen_hadamard((float *) rot->data, n);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    memcpy(a->data, x.data(), x.size() * sizeof(float));
    ggml_tensor * res = ggml_mul_mat(ctx, rot, a);
    if (hint) ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, res);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    std::vector<float> y((float *) res->data, (float *) res->data + x.size());
    ggml_free(ctx);
    return y;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s <n> <in.f32> <out_fwht.f32> [out_dense.f32]\n", argv[0]); return 2; }
    ggml_cpu_init();
    const int n = atoi(argv[1]);
    if (n < 2 || (n & (n - 1))) { fprintf(stderr, "n must be a power of two\n"); return 2; }
    FILE * f = fopen(argv[2], "rb");
    if (!f) { perror("in"); return 1; }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> x(bytes / sizeof(float));
    if (fread(x.data(), sizeof(float), x.size(), f) != x.size()) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    if (x.size() % n) { fprintf(stderr, "length not a multiple of n\n"); return 1; }
    std::vector<float> y = run(x, n, true);
    FILE * g = fopen(argv[3], "wb"); fwrite(y.data(), sizeof(float), y.size(), g); fclose(g);
    if (argc > 4) {
        std::vector<float> z = run(x, n, false);
        FILE * h = fopen(argv[4], "wb"); fwrite(z.data(), sizeof(float), z.size(), h); fclose(h);
    }
    printf("n=%d rows=%zu\n", n, x.size() / n);
    return 0;
}
