#!/usr/bin/env python3
"""CPU sweep: does the bf16 / bf16_kv32 guard ratio move outside [0.75,1.35] on a tiny synthetic Gemma-2
with the same code when activations are large (embedding scale) and softcaps/sliding window are Gemma-2's?

Creates random Gemma2Config models (4 layers, hidden 256, head_dim 64, query_pre_attn_scalar 64,
attn_logit_softcapping 50, final_logit_softcapping 30, sliding_window 16) and multiplies the embedding
weights by a scale; runs the exact gate_regime_bf16_vs_legacy32 for both bf16 and bf16_kv32 on 3 random
64-token prompts per scale. Writes GUARD_OUTLIER_SWEEP.md in this directory. No 9B weights, no GPU.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import transformers as tf  # noqa: E402
import bits_da17 as DA  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402


def main() -> int:
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        for emb_scale in (1.0, 5.0, 10.0, 20.0, 50.0):
            torch.manual_seed(0)
            cfg = tf.Gemma2Config(
                vocab_size=512, hidden_size=256, intermediate_size=688,
                num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
                head_dim=64, query_pre_attn_scalar=64, attn_logit_softcapping=50.0,
                final_logit_softcapping=30.0, sliding_window=16, max_position_embeddings=512,
                bos_token_id=2, eos_token_id=1, pad_token_id=0)
            m = tf.Gemma2ForCausalLM(cfg).float().eval()
            with torch.no_grad():
                m.model.embed_tokens.weight.mul_(emb_scale)
            p = td / f"m_{emb_scale}"
            m.save_pretrained(str(p))
            r_bf = HFRunner(str(p), device="cpu", dtype="bf16", threads=4,
                            local_files_only=True, log=lambda s: None)
            r_kv = HFRunner(str(p), device="cpu", dtype="bf16_kv32", threads=4,
                            local_files_only=True, log=lambda s: None)
            ratios_bf, ratios_kv = [], []
            for ps in range(3):
                g = torch.Generator().manual_seed(ps)
                seq = [2] + torch.randint(3, 512, (63,), generator=g).tolist()
                gr_bf = DA.gate_regime_bf16_vs_legacy32(r_bf, seq, ("u16", "u8"))
                gr_kv = DA.gate_regime_bf16_vs_legacy32(r_kv, seq, ("u16", "u8"))
                ratios_bf.append((gr_bf["schemes"]["u16"]["ratio"], gr_bf["schemes"]["u8"]["ratio"]))
                ratios_kv.append((gr_kv["schemes"]["u16"]["ratio"], gr_kv["schemes"]["u8"]["ratio"]))
            rows.append((emb_scale, ratios_bf, ratios_kv))
            print(f"emb_scale={emb_scale}: bf16 " +
                  ", ".join(f"u16={a:.3f}/u8={b:.3f}" for a, b in ratios_bf) + " | bf16_kv32 " +
                  ", ".join(f"u16={a:.3f}/u8={b:.3f}" for a, b in ratios_kv), flush=True)
    lines = [
        "# D-A17 guard sweep: synthetic Gemma-2 with large activations (bf16 vs bf16_kv32)",
        "",
        "Код: `results/2026-12-25_ds/da17/guard_outlier_sweep.py` (лише CPU; та сама `gate_regime_bf16_vs_legacy32`).",
        "Модель: випадкова `Gemma2Config` (4 шари, hidden 256, head_dim 64, `query_pre_attn_scalar=64`, "
        "`attn_logit_softcapping=50`, `final_logit_softcapping=30`, `sliding_window=16`), embedding × scale; "
        "3 випадкові 64-токенні промпти на кожен scale; для кожного режиму — відношення KL до legacy32.",
        "",
        "| embedding × | bf16 u16 | bf16 u8 | bf16 поза [0.75,1.35] | bf16_kv32 u16 | bf16_kv32 u8 | bf16_kv32 поза [0.75,1.35] |",
        "|---|---|---|---|---|---|---|",
    ]
    for emb_scale, ratios_bf, ratios_kv in rows:
        bad_bf = sum(1 for a, b in ratios_bf if not (0.75 <= a <= 1.35 and 0.75 <= b <= 1.35))
        bad_kv = sum(1 for a, b in ratios_kv if not (0.75 <= a <= 1.35 and 0.75 <= b <= 1.35))
        lines.append(
            f"| {emb_scale:g} | " + ", ".join(f"{a:.3f}" for a, _ in ratios_bf) +
            " | " + ", ".join(f"{b:.3f}" for _, b in ratios_bf) + f" | {bad_bf}/3" +
            " | " + ", ".join(f"{a:.3f}" for a, _ in ratios_kv) +
            " | " + ", ".join(f"{b:.3f}" for _, b in ratios_kv) + f" | {bad_kv}/3 |")
    lines += [
        "",
        "Примітка: масштаб embedding тут — лише діагностика чутливості; ваги 9B не відтворюються. "
        "Колонки bf16 — попередній режим, bf16_kv32 — новий режим з fp32-увагою/KV і bf16 рештою.",
    ]
    (pathlib.Path(__file__).resolve().parent / "GUARD_OUTLIER_SWEEP.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
