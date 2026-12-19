#!/usr/bin/env python3
"""E13 A1: KV bytes per token by the plan's formula, and a check against `llama_kv_cache ... KV buffer size` in existing logs.

    bytes/token = n_layer * n_kv_head * head_dim * (b_K + b_V) / 8,   b = bits per element (f16 16, q8_0 8.5, q5_1 6, q4_0 4.5)

Check: for every context block in every committed llama.cpp log (HEAD and the given extra refs), the sum of the "KV buffer size"
lines must equal bytes/token * n_ctx (the block's n_ctx), where n_layer and n_kv_head*head_dim come from the same log
(print_info n_layer, n_embd_k_gqa; for the two models with a local config.json also from config.json). The (K, V) types of a
block are read from the next "[llamacpp_score] K/V graph_splits" line. Output: results/2026-12-20_e13/kv_bytes_check.csv.
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import e13_registry as R  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-20_e13"


def arch_from_config(slug: str) -> dict:
    c = json.loads((R.repo_dir(slug) / "config.json").read_text(encoding="utf-8"))
    c = c.get("text_config", c)
    heads = c["num_attention_heads"]
    return {"n_layer": c["num_hidden_layers"], "n_kv_head": c.get("num_key_value_heads", heads),
            "head_dim": c.get("head_dim") or c["hidden_size"] // heads}


def bytes_per_token(n_layer: int, n_kv_head: int, head_dim: int, k: str, v: str) -> float:
    return n_layer * n_kv_head * head_dim * (R.KV_BITS[k] + R.KV_BITS[v]) / 8


def git(*a) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout


def parse_log(text: str):
    n_layer = n_gqa = n_hkv = n_hk = None
    block = None
    for ln in text.splitlines():
        if (m := re.search(r"print_info: n_layer\s+= (\d+)", ln)):
            n_layer = int(m.group(1))
        elif (m := re.search(r"print_info: n_embd_k_gqa\s+= (\d+)", ln)):
            n_gqa = int(m.group(1))
        elif (m := re.search(r"print_info: n_head_kv\s+= (\d+)", ln)):
            n_hkv = int(m.group(1))
        elif (m := re.search(r"print_info: n_embd_head_k\s+= (\d+)", ln)):
            n_hk = int(m.group(1))
        elif (m := re.search(r"llama_context: n_ctx\s+= (\d+)", ln)):
            block = {"n_ctx": int(m.group(1)), "mib": 0.0}
        elif block is not None and (m := re.search(r"llama_kv_cache: .*KV buffer size =\s+([\d.]+) MiB", ln)):
            block["mib"] += float(m.group(1))
        elif block is not None and (m := re.search(r"\[llamacpp_score\] (\w+)/(\w+) graph_splits", ln)):
            yield {**block, "K": m.group(1), "V": m.group(2), "n_layer": n_layer, "n_gqa": n_gqa or (n_hkv * n_hk if n_hkv and n_hk else None)}
            block = None


def main(extra_refs) -> int:
    rows = []
    for ref in ["HEAD", *extra_refs]:
        for path in git("grep", "-l", "KV buffer size", ref, "--", "results").split():
            p = path.split(":", 1)[1]
            for b in parse_log(git("show", path)):
                if b["mib"] == 0 or b["n_layer"] is None or b["n_gqa"] is None or b["K"] not in R.KV_BITS or b["V"] not in R.KV_BITS:
                    continue
                exp = bytes_per_token(b["n_layer"], 1, b["n_gqa"], b["K"], b["V"]) * b["n_ctx"] / 2**20
                rows.append({"ref": ref, "log": p, "n_layer": b["n_layer"], "n_embd_k_gqa": b["n_gqa"], "n_ctx": b["n_ctx"],
                             "K": b["K"], "V": b["V"], "log_mib": round(b["mib"], 3), "formula_mib": round(exp, 3),
                             "match": abs(b["mib"] - exp) <= 0.011 * max(1, len(R.KV_BITS))})
    for slug in ("qwen2.5-1.5b", "eurollm-1.7b"):  # architecture from config.json against the same logs
        a = arch_from_config(slug)
        key = "qwen2.5-1.5b" if slug.startswith("qwen") else "eurollm-1.7b"
        for r in rows:
            if key in r["log"] and r["n_layer"] == a["n_layer"]:
                r["config_n_embd_k_gqa"] = a["n_kv_head"] * a["head_dim"]
                assert r["config_n_embd_k_gqa"] == r["n_embd_k_gqa"], (slug, r)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["ref", "log", "n_layer", "n_embd_k_gqa", "config_n_embd_k_gqa", "n_ctx", "K", "V", "log_mib", "formula_mib", "match"]
    with open(OUT / "kv_bytes_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    pairs = sorted({(r["K"], r["V"]) for r in rows})
    print(f"{len(rows)} blocks, {sum(r['match'] for r in rows)} match; pairs covered: {pairs}")
    allp = {(k, v) for k in R.KV_BITS for v in R.KV_BITS}
    print("pairs of the grid G without a log block:", sorted(allp - set(pairs)))
    return 0 if all(r["match"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
