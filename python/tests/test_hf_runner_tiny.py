#!/usr/bin/env python3
"""HFRunner on tiny random models of several architectures (CPU, no downloads).

For each architecture and both compute regimes (plus legacy32, the diagnostic regime of amendment A4, against fp32):
  * without a KV hook the tenzo_kv attention equals HF eager, and layer-major equals one forward per sequence;
  * the attention stays causal (changing the last token leaves earlier log-probs unchanged), with and without a scheme;
  * an INT8 window wider than the sequence makes S3 equal to tenzo_int8 (the alt-mask path picks the right tensors);
  * the schemes actually change the output;
  * the numerical replicate (noise on the embeddings) changes the output in both regimes: a bf16 product with
    1 + 1e-6 * N(0, 1) would be the identity, so the noise must be applied in fp32.

Usage: python python/tests/test_hf_runner_tiny.py
"""
import pathlib
import sys
import tempfile

import torch
import transformers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tenzo.kv import HFRunner  # noqa: E402

SIZES = dict(vocab_size=200, hidden_size=128, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=0)
ARCHS = {
    "llama": (transformers.LlamaConfig, transformers.LlamaForCausalLM, {}),
    "llama-hd64": (transformers.LlamaConfig, transformers.LlamaForCausalLM, {"head_dim": 64}),
    "qwen2": (transformers.Qwen2Config, transformers.Qwen2ForCausalLM, {}),
    "olmo2": (transformers.Olmo2Config, transformers.Olmo2ForCausalLM, {}),
    "mistral-sliding": (transformers.MistralConfig, transformers.MistralForCausalLM, {"sliding_window": 16}),
    "gemma2": (transformers.Gemma2Config, transformers.Gemma2ForCausalLM,
               {"head_dim": 64, "sliding_window": 16, "layer_types": ["sliding_attention", "full_attention"]}),
}


def max_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def check(name, regime, model_dir):
    r = HFRunner(model_dir, device="cpu", dtype=regime, threads=2, local_files_only=True, log=lambda s: None)
    gen = torch.Generator().manual_seed(1)
    seqs = [[1] + torch.randint(3, 200, (n,), generator=gen).tolist() for n in (47, 70)]
    changed = [s[:-1] + [(s[-1] + 1 - 3) % 197 + 3] for s in seqs]
    r.check_parity(seqs, ("fp", "S3+s4r8", "tenzo_int8"), tol=1e-5)
    for sch in ("fp", "S3+s4r8", "S4+s4r8", "tenzo_int8"):
        r.set_scheme(sch)
        a, b = r.score_seqs(seqs), r.score_seqs(changed)
        leak = max(max_diff(x[:-1], y[:-1]) for x, y in zip(a, b))
        assert leak < 1e-6, f"{name} {regime} {sch}: attention is not causal ({leak})"
    scores = {}
    for sch in ("fp", "tenzo_int8", "S3+s4r100000", "S3", "S3V4+s4r8"):
        r.set_scheme(sch)
        scores[sch] = r.score_seqs(seqs)
    wide = max(max_diff(x, y) for x, y in zip(scores["tenzo_int8"], scores["S3+s4r100000"]))
    # tenzo_int8 multiplies p by v_int8 directly; the windowed path sums two products, so allow rounding
    assert wide < (5e-2 if regime == "legacy" else 1e-4), f"{name} {regime}: wide INT8 window != tenzo_int8 ({wide})"
    moved = max(max_diff(x, y) for x, y in zip(scores["fp"], scores["S3"]))
    assert moved > 1e-3, f"{name} {regime}: S3 did not change the output"
    r.set_scheme("fp")
    clean = r.score_seqs(seqs)
    r.perturb_embeddings(1e-3 if regime == "legacy" else 1e-6, 1)
    noisy = r.score_seqs(seqs)
    shift = max(max_diff(x, y) for x, y in zip(clean, noisy))
    assert shift > 0, f"{name} {regime}: the embedding noise did not change a single log-prob"
    extra = ""
    if regime == "fp32":
        extra = f" lm_head vs model {r.check_logits(seqs[0]):.1e}"
    print(f"ok {name:16s} {regime:6s} layer_major={r.layer_major} wide_window_diff={wide:.1e}{extra}", flush=True)


def check_legacy32(name, model_dir):
    """legacy32 is fp32 activations on the same bf16-valued weights: it must agree with the fp32 regime (the models are
    saved in bf16, so the fp32 regime sees the same weight values), and the bf16-activation legacy must be further away."""
    seqs = [[1] + torch.randint(3, 200, (n,), generator=torch.Generator().manual_seed(2)).tolist() for n in (47, 70)]
    out = {}
    for regime in ("fp32", "legacy32", "legacy"):
        r = HFRunner(model_dir, device="cpu", dtype=regime, threads=2, local_files_only=True, log=lambda s: None)
        r.set_scheme("fp")
        out[regime] = r.score_seqs(seqs)
        if regime == "legacy32":
            assert r.model.get_input_embeddings().weight.dtype == torch.float32
    d32, dleg = max(max_diff(a, b) for a, b in zip(out["fp32"], out["legacy32"])), \
        max(max_diff(a, b) for a, b in zip(out["fp32"], out["legacy"]))
    assert d32 < 1e-3, f"{name}: legacy32 differs from fp32 by {d32}"
    assert d32 < dleg, f"{name}: legacy32 ({d32}) is not closer to fp32 than legacy ({dleg})"
    print(f"ok {name:16s} legacy32 vs fp32 {d32:.1e}, legacy vs fp32 {dleg:.1e}", flush=True)


def main():
    torch.manual_seed(0)
    fails = 0
    for name, (cfg_cls, model_cls, extra) in ARCHS.items():
        with tempfile.TemporaryDirectory() as d:
            torch.manual_seed(0)
            cfg = cfg_cls(**{**SIZES, **extra})
            model_cls(cfg).to(torch.bfloat16).save_pretrained(d)
            for regime in ("legacy", "fp32"):
                try:
                    check(name, regime, d)
                except Exception as e:  # noqa: BLE001
                    fails += 1
                    print(f"FAIL {name} {regime}: {type(e).__name__}: {e}", flush=True)
            try:
                check_legacy32(name, d)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name} legacy32: {type(e).__name__}: {e}", flush=True)
    print("transformers", transformers.__version__, "torch", torch.__version__)
    print("RESULT:", "PASS" if not fails else f"FAIL ({fails})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
