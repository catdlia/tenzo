# What the description did not determine

Source: SPEC.md (excerpts of sections 4, 5, 7) plus the task message. "Task" marks points that only the task message settled.
Effects are the author's expectations, not measurements. In the quadratic regime KL scales as step^2, so 1 bit is a factor of
about 4 in KL and 0.03 bit is about 4 % in the ratio KL_lang/KL_EN. Whatever scales all languages alike cancels in delta.
Impact on delta: HIGH = could exceed 0.03 bit; MED = perhaps 0.01-0.03; LOW = below 0.01.

## Could matter

1. **BOS key/value: quantized or not.** SPEC says only that the BOS-only prediction is not scored. Chosen: quantized like every
   other position (`quantize_bos: True`; set False to test). BOS attracts much attention, and its share of context differs between
   languages because window lengths differ. MED-HIGH.
2. **Order of signs and Hadamard.** SPEC: "randomized Hadamard, seed 0 (`schemes.hadamard_like`)", a reference to code. The formula
   H = S diag(s)/sqrt(d) with x -> xH comes from the task. It puts the signs AFTER the Hadamard, so they only flip outputs and
   change which min and max a group sees. The usual randomized Hadamard is x diag(s) S, which really mixes differently.
   Impact on level MED, on delta MED. Consequence: agreement of run A and run B is weak evidence of robustness to the rotation.
3. **The random signs themselves.** Seed 0 of an unnamed generator cannot be reproduced from the text; taken from the supplied files.
   Run B uses numpy default_rng(20261222). A minus B gives an idea of the size. LOW-MED.
4. **One rotation or several.** One H for all layers, heads, and for both K and V. SPEC does not say. LOW-MED.
5. **Is the current token's own K,V quantized?** SPEC says so only for KIVI (not until 32 tokens are visible); for `u<L>` nothing.
   Chosen: yes, every position a query sees, itself included. A real cache may use the fresh fp value for the current token.
   Self-attention share may differ between languages. MED.
6. **Same-forward errors compound.** K and V of layer l are computed from hidden states already changed by quantization in layers
   below, for all past tokens as well (as in real decoding with a quantized cache). The alternative, quantizing a cache built by a clean
   pass, is not excluded by the text. MED.
7. **Pooling.** "Sum KL / number of scored positions" over all windows, i.e. long windows weigh more; log is taken after pooling.
   Mean of per-window KL would differ. Which positions form the sum is otherwise clear. LOW-MED.
8. **Interpolation nodes.** SPEC lists L = 3...256 but not which nodes enter the delta curve; the task gives {8,16,32} and {8,16,32,64}.
   For targets 16 and 8 the node 64 changes nothing unless the curve crosses the target beyond L = 32. But a denser grid
   (11, 23) changes the interpolated value where log KL is curved in log2 L. MED if the study's delta used 11 and 23.
9. **Checkpoint and data.** The model revision, window construction (joined sentences, length limit, final token) and number of windows
   are not in the excerpts; revision and ids were supplied by the task. HIGH if they had to be rebuilt.

## Probably small

10. **Position of quantization relative to QK-norm (OLMo-2).** SPEC: "after RoPE". QK-norm precedes RoPE in the model, so K is
    quantized after both. The only reading consistent with the text. LOW.
11. **KV heads.** Quantized per stored KV head, before repetition for grouped-query attention. Quantizing the repeated copies would give
    the same numbers. None.
12. **Groups of 32 channels.** Consecutive channels of one head and one token after rotation; never across heads or tokens. SPEC says
    "groups of 32 channels". LOW (another arrangement would be an odd reading).
13. **Grid.** L points including both ends, step = (max-min)/(L-1), value = min + round((x-min)/step)*step. With max-min over L, or
    midpoints, the step changes by 1/L: a common shift for all languages, LOW for delta, about 13 % of the step
    and 23 % of KL at L = 8.
14. **Zero point.** A float minimum, not an integer zero-point; zero need not be on the grid. LOW for delta.
15. **Scale and zero as fp16.** SPEC counts them as two fp16 in the memory overhead but does not say the values are rounded to fp16. Chosen:
    fp32. LOW.
16. **Rounding ties and constant groups.** Half to even; a group with max = min is left unchanged. None.
17. **Arithmetic of rotation and quantizer.** fp32; fp64 only for log-softmax, KL and sums. The no-quantization row shows the floor. LOW.
18. **Scored positions.** Line [BOS, x1..xn]: predictions of x2..xn, n-1 per window (ids in the line minus 2). SPEC is clear, but the phrase
    "text tokens 2...n" could be read as line indices, which would add the BOS-only prediction (1 position per window). LOW.
19. **Is the last id text?** Assumed yes and scored. No tokenizer was used; checked only on ids: BOS never recurs, OLMo-2 has no id above
    its BOS id, EuroLLM has no other id below 421.
20. **EN side of delta.** delta = b_lang - b_EN, where b_EN is found by the same last-crossing rule. If the EN curve is monotone this is
    log2 L_t. The excerpt never writes the difference explicitly. LOW.
21. **Extrapolation.** "Outside the range of the curve, continue the end segment": target below the curve uses the last segment, above it the
    first. If the end segment does not fall, or there is no downward crossing though the target is inside the range, SPEC is silent;
    returns nan or the continued last segment. Target L = 8 is the lowest node, so any negative delta there is an extrapolation.
22. **Target L = 4** is not computable from the requested levels.
23. **Precision mode.** SPEC runs EuroLLM in `legacy32` (bf16 weights, fp32 arithmetic). Here full fp32; identical if the weights are stored as
    bf16. The kernel prints the stored dtypes for a local checkpoint. None if bf16.
24. **Attention implementation.** Softmax in fp32 with an additive/-inf causal mask, no dropout. Checked against unmodified HF eager.
25. **Batch.** SPEC puts all schemes in one batch; here 9 rows (fp + A4 + B4). A different batch size alters fp32 rounding only. LOW.

## Secondary quantities (do not enter delta)

26. **Relative error of K and V.** SPEC only says "relative errors of K and V". The task gives ||x_hat-x||^2/||x||^2 without BOS, averaged over
    layers. Chosen: numerator and denominator summed over heads and channels for a token, ratio per layer, plain mean over
    layers; x is the row's own (already perturbed) K, not the fp row's K; stored for x1..xn (n values, one more than the
    scored positions). Ratio of sums over layers or a per-head mean would give other numbers.
27. **Top-1 change** compares argmax of fp and quantized logits; ties go to the lowest index.
28. **logp of the target** is a natural logarithm; so are all KL values.
