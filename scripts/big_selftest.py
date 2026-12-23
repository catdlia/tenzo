#!/usr/bin/env python3
"""StreamRunner against HFRunner on tiny random models: python scripts/big_selftest.py [--device cuda] [arch ...]. Every number of `Meter.window` must be equal (cpu) or within 1e-9 of KL (cuda)."""
import sys
import tempfile

import numpy as np
import torch
import transformers as tf

import big_measure as S
import bits_measure as B
import bits_selftest as T
from tenzo.kv.runners import HFRunner


def main():
    args = sys.argv[1:]
    dev = "cpu"
    if args[:1] == ["--device"]:
        dev, args = args[1], args[2:]
    arch = {k: T.ARCH[k] for k in ("llama", "qwen3", "olmo2", "gemma3", "phi3", "mistral")}
    for name in args or [*arch, "gemma3-tied", "gemma3-mm"]:
        torch.manual_seed(0)
        C, M, kw = arch[name.split("-")[0]]
        kw = {**T.COMMON, **kw, "tie_word_embeddings": name.startswith("gemma3")}
        if name == "gemma3-mm":     # the checkpoints of 4B and larger: language model inside a multimodal one
            vis = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14)
            model = tf.Gemma3ForConditionalGeneration(tf.Gemma3Config(text_config=C(**kw), vision_config=vis, mm_tokens_per_image=4))
        else:
            model = M(C(**kw))
        model = model.to(torch.bfloat16).eval()
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            a = HFRunner(d, dev, "legacy32", 2, local_files_only=True, log=lambda *x: None)
            b = S.StreamRunner(d, dev, "legacy32", 2, local_files_only=True, log=lambda *x: None)
        seq = torch.randint(5, 500, (150,), generator=torch.Generator().manual_seed(1)).tolist()
        rows = ["fp", "u8", "u16", "u64", "noq", "ggml:q4_0:q4_0:hada"]
        worst = 0.0
        for frac in (0, 0.5, 2):
            b.place(frac * sum(b.size))
            x, y = (B.Meter(r, 32).window(seq, rows, B.MainHook(rows, r.device)) for r in (a, b))
            m = B.Meter(b, 32)
            m.window(seq, rows, B.MainHook(rows, b.device))
            ref, ek = m.eager_check(seq)
            assert x["kl"][0].mean() > 1e-7 and ek < 1e-8, (name, x["kl"].mean(), ek)
            for k in x:
                e = float(np.abs(x[k] - y[k]).max())
                worst = max(worst, e)
                assert e == 0 if dev == "cpu" else e <= 1e-9 or k not in ("kl", "lp_fp"), (name, k, e)
            print(f"{name}: {b.resident} of {len(b.layers)} layers resident, largest difference {worst:.2g}, KL u8 {x['kl'][0].mean():.3g}, eager {ek:.1g}")
        m1, m2 = B.Meter(a, 32), B.Meter(b, 32)
        m1.install_weight_quantizer(); m2.install_weight_quantizer()
        x, y = (m.window(seq, ["fp", "w8", "w32"], B.MainHook(["fp"], m.r.device)) for m in (m1, m2))
        assert np.abs(x["kl"] - y["kl"]).max() <= (0 if dev == "cpu" else 1e-9) and x["kl"][0].mean() > 0, name
        assert all(p.data.numel() == 0 for i in range(b.resident, len(b.layers)) for p, _ in b.store[i])
    print("ok")


if __name__ == "__main__":
    with torch.no_grad():
        main()
