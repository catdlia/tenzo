#!/usr/bin/env python3
"""CPU diagnostic after drift remains on the synthetic Gemma-2 sweep with embedding x10/20/50:
compare bf16_kv32 main (bf16 norms as in the spec) with (a) all-bf16 norms arithmetic and
(b) fp32 output of input_layernorm only, keeping weights and MLP strictly bf16.

Uses the same synthetic Gemma2Config and 3 prompts per scale as guard_outlier_sweep.py; reports
KL ratio vs a fresh legacy32 runner (same gate formula as gate_regime_bf16_vs_legacy32).
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import transformers as tf  # noqa: E402
import bits_measure as BM  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def kl_window(runner, seq):
    out = {}
    meter = BM.Meter(runner, 64)
    with torch.no_grad():
        for sch in ("u16", "u8"):
            w = meter.window(seq, ["fp", sch], BM.MainHook(["fp", sch], runner.device))
            out[sch] = float(w["kl"][0].mean())
    return out


def patch_bf16_norms(runner):
    """Replace Gemma2RMSNorm forward by pure bf16 arithmetic (weights stay bf16)."""
    n = 0
    for name, mod in runner.model.named_modules():
        if type(mod).__name__ == "Gemma2RMSNorm":
            def fwd(x, m=mod):
                xb = x.to(torch.bfloat16)
                out = xb * torch.rsqrt(xb.pow(2).mean(-1, keepdim=True) + m.eps)
                out = out * (1.0 + m.weight.to(torch.bfloat16))
                return out.to(xb.dtype)
            mod.forward = fwd
            n += 1
    return n


def patch_fp32_input_layernorm(runner):
    """Return unrounded fp32 output from input_layernorm only (weights stay bf16, MLP etc unchanged)."""
    n = 0
    for name, mod in runner.model.named_modules():
        if name.endswith("input_layernorm"):
            def fwd(x, m=mod):
                out = m._norm(x.float()) * (1.0 + m.weight.float())
                return out  # fp32, no bf16 rounding of the norm output
            mod.forward = fwd
            n += 1
    return n


def main():
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        for emb_scale in (10.0, 20.0, 50.0):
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
            p = td / f"m_{emb_scale:g}"
            m.save_pretrained(str(p))
            r_leg = HFRunner(str(p), device="cpu", dtype="legacy32", threads=4, local_files_only=True, log=lambda s: None)
            variants = {}
            for label, patch in (("main", None), ("bf16_norms", patch_bf16_norms), ("fp32_inln", patch_fp32_input_layernorm)):
                r = HFRunner(str(p), device="cpu", dtype="bf16_kv32", threads=4, local_files_only=True, log=lambda s: None)
                npatched = patch(r) if patch else 0
                assert all(param.dtype == torch.bfloat16 for param in r.model.parameters()), label
                variants[label] = (r, npatched)
            per_prompt = []
            for ps in range(3):
                g = torch.Generator().manual_seed(ps)
                seq = [2] + torch.randint(3, 512, (63,), generator=g).tolist()
                kl_leg = kl_window(r_leg, seq)
                rec = {"prompt": ps, "legacy32": kl_leg, "variants": {}}
                for label, (r, npatched) in variants.items():
                    kl = kl_window(r, seq)
                    rec["variants"][label] = {
                        "kl": kl,
                        "ratio": {s: kl[s] / kl_leg[s] for s in ("u16", "u8")},
                        "ok": all(0.75 <= kl[s] / kl_leg[s] <= 1.35 for s in ("u16", "u8")),
                        "patched": npatched,
                    }
                per_prompt.append(rec)
            rows.append({"emb_scale": emb_scale, "prompts": per_prompt})
            print(f"emb_scale={emb_scale:g}")
            for label in ("main", "bf16_norms", "fp32_inln"):
                rs = [r["variants"][label] for r in per_prompt]
                print(f"  {label:10s} u16=" + ", ".join(f"{x['ratio']['u16']:.3f}" for x in rs) +
                      " u8=" + ", ".join(f"{x['ratio']['u8']:.3f}" for x in rs) +
                      f" out={sum(not x['ok'] for x in rs)}/3", flush=True)
    out = {"probe": "Gemma2 synthetic; emb x10/20/50; 3 prompts; variants keep bf16 weights and bf16 MLP",
           "rows": rows}
    (HERE / "KV32_NORM_DIAG.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    lines = ["# D-A17 bf16_kv32 norm diagnostic (synthetic Gemma-2, embedding x10/20/50)", "",
             "Код: `results/2026-12-25_ds/da17/kv32_norm_diag.py` (CPU; та сама Gemma2Config, 3 промпти на scale).",
             "Варіанти: `main` — специфікація (norms bf16 I/O, weights/MLP bf16); `bf16_norms` — арифметика RMSNorm повністю bf16; "
             "`fp32_inln` — лише вихід input_layernorm у fp32; ваги й MLP скрізь bf16. Відношення KL до свіжого legacy32.", "",
             "| embedding x | main u16 | main u8 | main поза | bf16_norms u16 | bf16_norms u8 | bf16_norms поза | fp32_inln u16 | fp32_inln u8 | fp32_inln поза |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        parts = [f"| {row['emb_scale']:g} "]
        for label in ("main", "bf16_norms", "fp32_inln"):
            recs = [p["variants"][label] for p in row["prompts"]]
            bad = sum(not x["ok"] for x in recs)
            parts.append("| " + ", ".join(f"{x['ratio']['u16']:.3f}" for x in recs) +
                         " | " + ", ".join(f"{x['ratio']['u8']:.3f}" for x in recs) + f" | {bad}/3 ")
        parts.append("|")
        lines.append("".join(parts))
    (HERE / "KV32_NORM_DIAG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
