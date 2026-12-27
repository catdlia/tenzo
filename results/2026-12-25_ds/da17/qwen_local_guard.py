#!/usr/bin/env python3
"""Local CPU gate_regime_bf16_vs_legacy32 on Qwen2.5-0.5B for bf16 and bf16_kv32.

Sequence: first 64 tokens of the first ukr FLORES-200 dev prompt built with 5-shot prompt (as run seq_gate).
Model dir default: ~/tenzo-refs/hf/qwen2.5-0.5b (local files only, CPU).
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import bits_da17 as DA  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def main():
    model = pathlib.Path.home() / "tenzo-refs/hf/qwen2.5-0.5b"
    flores = pathlib.Path.home() / "tenzo-refs/datasets/flores200"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    idx, srcs, refs, dev, hashes = DA.load_split(flores, "dev", "ukr")
    prompt = DA.build_prompt(dev, "ukr", srcs[0], 5)
    seq = DA.tokenize_prompt(tok, prompt)[:64]
    assert len(seq) == 64
    out = {"model": str(model), "device": "cpu", "lang": "ukr", "split": "dev", "n_tokens": len(seq),
           "seq_sha256": DA.hashlib.sha256(" ".join(map(str, seq)).encode()).hexdigest(), "results": {}}
    for regime in ("bf16", "bf16_kv32"):
        r = HFRunner(str(model), device="cpu", dtype=regime, threads=4, local_files_only=True, log=lambda s: None)
        gr = DA.gate_regime_bf16_vs_legacy32(r, seq, ("u16", "u8"))
        out["results"][regime] = gr
        print(regime, {k: dict(mean_kl_bf16=v["mean_kl_bf16"], mean_kl_legacy32=v["mean_kl_legacy32"],
                              ratio=v["ratio"], in_range=v["in_range"]) for k, v in gr["schemes"].items()},
              "ok=", gr["ok"], flush=True)
    (HERE / "QWEN_LOCAL_GUARD.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    lines = ["# D-A17 local Qwen2.5-0.5B guard (CPU)", "",
             f"Модель: `{model}`; послідовність: перші 64 токени першого ukr FLORES-200 dev промпта (5-shot); "
             f"sha256 ids `{out['seq_sha256']}`. `gate_regime_bf16_vs_legacy32`, межі [0.75, 1.35].", "",
             "| режим | u16 mean KL (режим / legacy32) | u16 ratio | u16 in range | u8 mean KL | u8 ratio | u8 in range | ok |",
             "|---|---|---|---|---|---|---|---|"]
    for regime, gr in out["results"].items():
        u16, u8 = gr["schemes"]["u16"], gr["schemes"]["u8"]
        lines.append(f"| {regime} | {u16['mean_kl_bf16']:.9f} / {u16['mean_kl_legacy32']:.9f} | "
                     f"{u16['ratio']:.4f} | {u16['in_range']} | "
                     f"{u8['mean_kl_bf16']:.9f} / {u8['mean_kl_legacy32']:.9f} | "
                     f"{u8['ratio']:.4f} | {u8['in_range']} | {gr['ok']} |")
    (HERE / "QWEN_LOCAL_GUARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
