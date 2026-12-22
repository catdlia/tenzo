#!/usr/bin/env python3
"""Checks of bits_measure.py on tiny randomly initialized models (no real weights, no windows): python scripts/bits_selftest.py [arch ...]"""
import sys
import tempfile

import numpy as np
import torch
import transformers as tf

import bits_measure as B
from tenzo.kv import schemes
from tenzo.kv.runners import HFRunner

COMMON = dict(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
ARCH = {
    "llama": (tf.LlamaConfig, tf.LlamaForCausalLM, dict(head_dim=64)),
    "qwen3": (tf.Qwen3Config, tf.Qwen3ForCausalLM, dict(head_dim=64)),
    "olmo2": (tf.Olmo2Config, tf.Olmo2ForCausalLM, dict(num_attention_heads=2, num_key_value_heads=2)),
    "gemma2": (tf.Gemma2Config, tf.Gemma2ForCausalLM, dict(head_dim=64, query_pre_attn_scalar=16, attn_logit_softcapping=2.0, final_logit_softcapping=3.0, sliding_window=64)),
    "gemma3": (tf.Gemma3TextConfig, tf.Gemma3ForCausalLM, dict(head_dim=64, query_pre_attn_scalar=16, sliding_window=64)),
    "granite": (tf.GraniteConfig, tf.GraniteForCausalLM, dict(num_attention_heads=2, num_key_value_heads=2, logits_scaling=8.0, embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.015625)),
    "phi3": (tf.Phi3Config, tf.Phi3ForCausalLM, dict(num_attention_heads=2, num_key_value_heads=2, pad_token_id=0, partial_rotary_factor=0.75)),
    "mistral": (tf.MistralConfig, tf.MistralForCausalLM, dict(num_attention_heads=2, num_key_value_heads=2, sliding_window=64)),
    "smollm3": (tf.SmolLM3Config, tf.SmolLM3ForCausalLM, dict(num_attention_heads=2, pad_token_id=0)),
}


def main():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 70, 64)
    h = B.MainHook(["fp", "u4", "u16", "u8", "noq"], "cpu")
    k = x[:1].repeat(5, 1, 1, 1)
    kh, vh = h(k, k, 0)
    for i, f in ((1, schemes.int2_rot), (2, schemes.int4_rot), (3, schemes.int3_rot)):
        assert (kh[i] - f(k[i])).abs().max() < 1e-5, i  # the batched matmul may differ in the last bit
    assert torch.equal(kh[0], k[0]) and (kh[4] - k[4]).abs().max() < 1e-5
    kv = B.KiviHook(["fp", "kivi2", "kivi4"], "cpu")
    r = kv(k[:3], k[:3], 0)
    want = schemes.per_channel_token_groups(lambda y: schemes.uniform_asym(y, 2), k[1:2], 32)
    assert torch.equal(r["k"][1:2], want) and torch.equal(r["k"][0], k[0]) and torch.equal(r["v"][2, :, :64], schemes.uniform_asym(k[2, :, :64], 4)) and torch.equal(r["v"][:, :, 64:], k[:3, :, 64:])
    m = r["alt_mask"]
    assert m[30, 0] and not m[31, 0] and not m[31, 31] and m[32, 32] and not m[69, 63] and m[69, 64]
    # --rot-pre: orthonormal, and its errors are independent of rotation 0, unlike --rot-seed
    y = torch.randn(1, 1, 4000, 64) * torch.linspace(.3, 3, 64)
    n16 = torch.tensor([15.]).view(1, 1, 1, 1, 1)
    def err():
        R = B.rotation(y)
        assert (R @ R.T - torch.eye(64)).abs().max() < 1e-5
        z = y @ R
        return (B.uniform_levels(z.reshape(*z.shape[:-1], 2, 32), n16[0]).reshape(z.shape) @ R.T - y).flatten()
    e0 = err()
    B.ROT_SEED = 1
    e1 = err()
    B.ROT_SEED, B.ROT_PRE = 0, 1
    e2 = err()
    B.ROT_PRE = 0
    c = [float(torch.corrcoef(torch.stack([e0, e]))[0, 1]) for e in (e1, e2)]
    print("correlation of the quantization errors with rotation 0: --rot-seed 1 %.3f, --rot-pre 1 %.3f" % tuple(c), "sizes", [round(float(e.pow(2).mean()), 6) for e in (e0, e1, e2)])
    assert abs(c[1]) < 0.02
    # b_at: exact on a straight line, extrapolation flagged, largest crossing
    b = np.log2([4, 8, 16, 32])
    b0, ex = B.b_at(np.exp(-2 * 3.3), b, -2 * b)
    assert abs(b0 - 3.3) < 1e-12 and not ex
    b0, ex = B.b_at(np.exp(-2 * 6.0), b, -2 * b)
    assert abs(b0 - 6) < 1e-12 and ex
    b0, ex = B.b_at(np.exp(-2 * 1.0), b, -2 * b)
    assert abs(b0 - 1) < 1e-12 and ex
    print("hooks and b_at ok")

    for name in sys.argv[1:] or ARCH:
        C, M, kw = ARCH[name]
        model = M(C(**{**COMMON, **kw})).float().eval()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            for regime in ("fp32", "legacy32"):
                run = HFRunner(d, "cpu", regime, 2, local_files_only=True)
                me = B.Meter(run, 32)
                seq = torch.randint(5, 500, (100,), generator=torch.Generator().manual_seed(1)).tolist()
                norm = ":norm" if name in B.NORM_ROPE else ""
                q4 = f"ggml:q4_0:q4_0:hada{norm}"
                rows = ["fp", "fp", "u3", "u4", "u16", "u256", "noq", q4]
                with torch.no_grad():
                    w = me.window(seq, rows, B.MainHook(rows, "cpu"))
                    w2 = me.window(seq, ["fp", "kivi2", "kivi4"], B.KiviHook(["fp", "kivi2", "kivi4"], "cpu"))
                    iso = ["fp"] + [f"iso{e:g}" for e in B.ISO]
                    wi = me.window(seq, iso, B.MainHook(iso, "cpu"))
                    assert np.allclose(wi["dh_rel"], np.array(B.ISO)[:, None], rtol=1e-3) and np.allclose(wi["lp_fp"], w["lp_fp"], atol=1e-4) and (np.diff(wi["kl"].mean(1)) > 0).all()
                    # weights: 65536 levels are the raw model, fewer levels cost more, and the model is left as it was
                    ref_w = {n: m.weight.clone() for n, m in run.model.named_modules() if isinstance(m, torch.nn.Linear)}
                    old = {m: m.forward for m in run.model.modules() if isinstance(m, torch.nn.Linear)}
                    me.install_weight_quantizer()
                    rw = ["fp", "w4", "w16", "w64", "w65536"]
                    ww = me.window(seq, rw, B.MainHook(rw, "cpu"))
                    k_ = ww["kl"].mean(1)
                    assert k_[0] > k_[1] > k_[2] > k_[3] and k_[3] < 1e-6 * k_[0] and np.allclose(ww["lp_fp"], w["lp_fp"], atol=1e-4), k_
                    assert all(torch.equal(m.weight, ref_w[n]) for n, m in run.model.named_modules() if isinstance(m, torch.nn.Linear)) and me.wlevel == [0]
                    for m, f in old.items():
                        m.forward = f
                    # each row of the batch against the repository's one-scheme runner
                    dm = {}
                    for i, s in ((3, "S8"), (7, q4)):
                        run.set_scheme(s)
                        dm[s] = float(np.median(np.abs(np.array(run.score_b1(seq)) - w["lp"][i - 1])))  # median: last-bit noise can flip a single quantizer code
                    # KIVI causality: changing the last tokens does not change earlier positions
                    s2 = seq[:80] + [7] * 20
                    w3 = me.window(s2, ["fp", "kivi2", "kivi4"], B.KiviHook(["fp", "kivi2", "kivi4"], "cpu"))
                    caus = float(np.abs(w3["kl"][:, :79] - w2["kl"][:, :79]).max())
                    me.window(seq, rows, B.MainHook(rows, "cpu"))
                    ref, ekl = me.eager_check(seq)
                    eag = float(np.abs(ref - w["lp_fp"]).max())
                    assert abs(ekl) < 1e-8, ekl
                kl = w["kl"].mean(1)
                print(name, regime, "fp-fp", kl[0], "noq %.1e" % kl[5], "u3 %.2e u4 %.2e u16 %.2e u256 %.2e q4 %.2e" % (kl[1], kl[2], kl[3], kl[4], kl[6]),
                      "kivi", w2["kl"].mean(1).round(6), "eager %.1e" % eag, "rows", {k: "%.1e" % v for k, v in dm.items()}, "causal %.1e" % caus)
                assert kl[0] == 0 and eag < 1e-4 and max(dm.values()) < 1e-5 and caus < 1e-10 and kl[4] < kl[3] < kl[1]


if __name__ == "__main__":
    main()
