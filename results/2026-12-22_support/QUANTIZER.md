# The cache quantizer, for a reader without the code

**What is quantized.** Keys K and values V of every self-attention layer, for every position of the input, the first token and the current token included. In the cache experiment queries, weights, activations and the LM head stay exact. All layers are quantized in the same forward pass, so errors propagate from layer to layer as they would with a real compressed cache.

**Where it sits.** After the projections, after any key normalization and after the rotary position embedding (RoPE; V has none), and before grouped-query heads are repeated. The attention scores and the output are computed from the dequantized K̂ and V̂, with the model's own mask, scale and softmax.

**Step 1, rotation.** Take the vector x of one head and one token (row, length d = 64, 128 or 256; K and V separately). With i, j = 0 … d−1:

  y_j = s_j · d^(−1/2) · Σ_i (−1)^popcount(i AND j) · x_i

This is the Hadamard matrix in natural (Sylvester) order, then a fixed sign s_j = ±1 per output channel. The signs are the first d bits of the string below, read as one 256-bit number, most significant bit first (spaces only for legibility), 1 → +1, 0 → −1 (PyTorch CPU generator, seed 0); they are the same for all layers, heads, tokens, models and languages:

`6fe4167ab65f5e9a 831a5fb2691a0afb d90cbc5d2caa8a82 44a63051cf1a5e3b`

**Step 2, grid.** Split y into groups of 32 neighbouring channels (2, 4 or 8 groups). For each group and a grid of L levels:

  lo = min y,  hi = max y,  Δ = max((hi − lo)/(L − 1), 10⁻⁸)
  q = clip(round((y − lo)/Δ), 0, L − 1),  ŷ = lo + Δ·q

Rounding is to the nearest integer, ties to even. The grid is asymmetric: zero is in general not a grid point. The range is the plain minimum and maximum: no clipping, no search, no calibration data. A group lies inside one token of one head, so no range depends on later tokens or on other sentences of a batch.

**Step 3, back.** x̂_i = d^(−1/2) · Σ_j (−1)^popcount(i AND j) · s_j · ŷ_j.

**Bits.** b = log2 L per element; L need not be a power of two (L = 8, 11, 16, 23, 32, 64 give b = 3, 3.46, 4, 4.52, 5, 6). lo and Δ stay in fp32 in the experiment. A stored cache would add two fp16 numbers per 32 elements, one bit per element, for every language alike; b does not include it. The codes are not packed: this is a simulation of the error, not of speed or memory.

**Arithmetic.** Weights are held in bf16; three small models (OLMo-2-1B, TinyLlama-1.1B, Qra-1B) in fp32. Matrix products, activations and the quantizer run in fp32, the softmax over the vocabulary and KL in fp64.

**What is measured.** KL(p ‖ p̂) over the whole vocabulary between the exact and the quantized model in nats, on the same tokens (teacher forcing, no generation). Every next-token prediction of a window is scored, except the one made from the beginning-of-sequence token alone. For a language: KL per token = sum over 32 windows / number of scored tokens. ln KL is interpolated linearly in b. The extra bits of a language are b_language − 4, where b_language is the point at which its curve reaches the KL of English at L = 16; if the curve does not cross that value inside the grid, its end segment is extended; the result is clipped to [−1, 2]. Nothing is normalized for the number of tokens here: the extra bits are per element at equal loss per token.

**Weights, a separate experiment.** The same grid (step 2) without the rotation, computed in fp32 and not rounded back to bf16, on every linear layer except the LM head and embeddings: each row of the weight matrix in groups of 32 neighbouring inputs (every input size in our models is a multiple of 32), cache exact.

**Known limits.** (1) The signs stand after the Hadamard matrix, so another seed only flips the sign of channels already mixed and is not an independent rotation. A replicate that does mix differently puts the signs before the matrix: y_j = d^(−1/2) Σ_i s_i (−1)^popcount(i AND j) x_i, with signs from the same generator, seeds 1 and 2. (2) Real formats differ: llama.cpp q4_0 uses 16 levels with one scale and no offset per 32 elements.

**Check.** With x_i = sin(i + 1):

| case | first four outputs | squared error / squared norm |
|---|---|---|
| cache, d = 64, L = 8 | 0.57057, 0.89405, −0.07789, −0.63353 | 0.038403 |
| cache, d = 256, L = 16 | 0.89557, 0.87844, 0.19176, −0.94503 | 0.010536 |
| one weight row of 64, L = 8 | 0.70624, 0.99061, 0.13749, −0.71562 | 0.011994 |

Models with revisions, texts, window selection and decision rules are not on this page; they are in the study plans.
