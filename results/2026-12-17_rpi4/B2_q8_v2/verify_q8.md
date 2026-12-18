# `B2-q8` GGUF Tensor Verification

- **Verdict:** **PASS**
- **Identical non-embedding tensors:** `331/331` (byte-for-byte SHA-256 + dtype + shape)
- **Original `token_embd.weight` (`ggml-model-i2_s.gguf`):** `F16`, `656,670,720 B`
- **New `token_embd.weight` (`ggml-model-i2_s-embq8.gguf`):** `Q8_0`, `348,856,320 B` (`348.86 MB`)
- **Total tensor bytes (`bitnet.cpp` Q8_0 emb):** `871,635,520 B` (`0.8716 GB/tok`) vs Tenzo `int8_fused` `851,620,864 B` (`0.8516 GB/tok`)
- **Predicted bytes ratio (`bitnet-q8 / Tenzo`):** **`1.0235×`** (`bitnet-f16 / bitnet-q8 = 1.3531×`)
- **`ggml-model-i2_s-embq8.gguf` SHA-256:** `84de046ff4a92d8fc286642b2e199e01e6e3ba85f0988380ad8f6d359321faad`
