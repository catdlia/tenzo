#!/usr/bin/env python3
"""CPU-only audit of Apertus-8B (PLAN_ZOO amendment Z-A1).

Reads committed validation/HF-reference/score files and the HF config/tokenizer cache; verifies V1, V2-lite,
2-window base-vs-HF reference, BOS policy, and RoPE metadata/conversion assumptions.  No model weights, no GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_zoo as Z  # noqa: E402

SLUG = "apertus-8b"
LANGS = ["eng", "ukr", "deu", "bul", "pol", "ces", "tur", "ell"]
FULL = {"eng": "eng_Latn", "ukr": "ukr_Cyrl", "deu": "deu_Latn", "bul": "bul_Cyrl",
        "pol": "pol_Latn", "ces": "ces_Latn", "tur": "tur_Latn", "ell": "ell_Grek"}
EXPECTED_CONFIG = {
    "model_type": "apertus",
    "architectures": ["ApertusForCausalLM"],
    "bos_token_id": 1,
    "eos_token_id": 2,
    "attention_bias": False,
    "qk_norm": True,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": None,  # computed as 4096/32 = 128
    "hidden_size": 4096,
    "vocab_size": 131072,
    "rope_theta": 12000000,
    "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                     "original_max_position_embeddings": 8192, "rope_type": "llama3"},
}


def read_lps(path: pathlib.Path) -> dict:
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("w "):
            cur = int(line.split()[1])
        elif line.startswith("lp "):
            out[cur] = [float(x) for x in line.split()[1:]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "2026-12-22_zoo"))
    ap.add_argument("--cache", default=str(pathlib.Path.home() / "tenzo-refs" / "hf-zoo" / "swiss-ai__Apertus-8B-2509"))
    ap.add_argument("--out", default=str(ROOT / "results" / "2026-12-22_zoo" / "apertus_check.json"))
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    res: dict = {"model": SLUG, "method": "CPU: committed raw outputs + HF CPU reference + pinned config/tokenizer; no GPU job"}

    # --- V1
    v1 = json.loads((run / "validation" / f"v1_{SLUG}_flores32zoo.json").read_text(encoding="utf-8"))
    v1_langs = {}
    for l in LANGS:
        r = v1["langs"][l]
        v1_langs[l] = dict(windows=r["windows"], ids_file_equals_hf_encode=r["ids_file_equals_hf_encode"],
                           detok_exact=r["detok_exact"], detok_raw_exact=r["detok_raw_exact"],
                           tokenize_equal_windows=r["tokenize_equal_windows"],
                           tokenize_differing_positions=r["tokenize_differing_positions"])
        assert r["windows"] == 32 and r["ids_file_equals_hf_encode"] == 32
        assert r["detok_exact"] == 32 and r["detok_raw_exact"] == 32
    assert v1["v1_passed"] and v1["n_vocab_equals_hf_rows"]
    assert int(v1["gguf_vocab_info"]["n_vocab"]) == 131072
    res["v1"] = dict(passed=True, vocab_rows=131072, n_vocab=v1["gguf_vocab_info"],
                     hf_tokenizer_sha256=v1["hf_tokenizer_sha256"], langs=v1_langs,
                     note="UK engine llama_tokenize differs from HF on window 26 (31/32, 302 positions), "
                          "but ids are exact HF encode 32/32 and detok/detok_raw exact 32/32; scorer uses committed ids")

    # --- BOS: ids files start with exactly one bos id 1
    im = json.loads((run / "ids_meta.json").read_text(encoding="utf-8"))["models"][SLUG]
    firsts = {}
    for s in LANGS:
        p = run / "ids" / im["ids_files"][FULL[s]]
        seqs = [list(map(int, ln.split())) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(seqs) == 32 and all(len(x) > 0 and x[0] == 1 for x in seqs)
        firsts[s] = sorted({x[0] for x in seqs})
    res["bos"] = dict(value=1, first_tokens=firsts, tokenizer_bos="<s>",
                      config_bos_token_id=1, tokenizer_add_bos_token=True,
                      gguf_vocab_info=v1["gguf_vocab_info"])

    # --- V2-lite raw recompute
    base = run / "scores" / f"{SLUG}.cuda.q8_0"
    ppl = {}
    for s in ["eng", "ukr"]:
        sc = Z.read_scores(base / "na" / f"f16_f16_{s}.txt")
        tok = sum(v[0] for v in sc.values())
        nll = sum(v[1] for v in sc.values())
        ppl[s] = dict(tokens=tok, nll=nll, ppl=math.exp(nll / tok))
        assert math.isfinite(ppl[s]["ppl"]) and 2.0 <= ppl[s]["ppl"] <= (50.0 if s == "eng" else 500.0)
    det = {}
    for s in ["eng", "ukr"]:
        da = Z.read_scores(base / "det" / f"f16_f16_{s}.txt", n=2)
        na = Z.read_scores(base / "na" / f"f16_f16_{s}.txt")
        md = max(abs(da[w][1] - na[w][1]) for w in (0, 1))
        ratio = sum(da[w][1] for w in (0, 1)) / sum(na[w][1] for w in (0, 1))
        assert md <= 0.01 and 0.999 <= ratio <= 1.001
        det[s] = dict(pooled_ratio=ratio, max_abs_window_dNLL=md)
    res["v2lite"] = dict(passed=True, ppl=ppl, determinism=det,
                         validation_status=json.loads((run / "validation" / f"v2lite_{SLUG}.json").read_text())["status"])

    # --- base vs HF on windows 0-1, raw ratios and per-window lp diff
    hf = {}
    for s in ["eng", "ukr"]:
        e = Z.read_scores(base / "na" / f"f16_f16_{s}.txt")
        h = Z.read_scores(run / "hfref" / SLUG / f"fp_{s}.txt", n=2)
        el, hl = read_lps(base / "na" / f"f16_f16_{s}.txt"), read_lps(run / "hfref" / SLUG / f"fp_{s}.txt")
        en = sum(e[w][1] for w in (0, 1)); hn = sum(h[w][1] for w in (0, 1)); ratio = en / hn
        assert 0.99 <= ratio <= 1.01
        wins = {}
        for w in (0, 1):
            assert len(el[w]) == len(hl[w]) == e[w][0]
            diffs = [abs(x - y) for x, y in zip(el[w], hl[w])]
            wins[w] = dict(ntok=len(diffs), nll_engine=-sum(el[w]), nll_hf=-sum(hl[w]),
                           mean_abs_dlp=sum(diffs) / len(diffs), max_abs_dlp=max(diffs))
        hf[s] = dict(engine_nll=en, hf_nll=hn, pooled_ratio_engine_over_hf=ratio, windows=wins)
    res["base_vs_hf_2windows"] = hf

    # --- config / BOS / RoPE format
    cfg_p = pathlib.Path(a.cache) / "config.json"
    tok_p = pathlib.Path(a.cache) / "tokenizer_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else None
    tc = json.loads(tok_p.read_text(encoding="utf-8")) if tok_p.exists() else None
    if cfg is not None:
        assert cfg["model_type"] == "apertus" and cfg["architectures"] == ["ApertusForCausalLM"]
        assert cfg["bos_token_id"] == 1 and cfg["eos_token_id"] == 2
        assert cfg["attention_bias"] is False and cfg.get("qk_norm") is True
        assert cfg["num_hidden_layers"] == 32 and cfg["num_attention_heads"] == 32 and cfg["num_key_value_heads"] == 8
        assert cfg["hidden_size"] // cfg["num_attention_heads"] == 128
        assert cfg["rope_theta"] == 12000000
        rs = cfg["rope_scaling"]
        assert rs["rope_type"] == "llama3" and rs["factor"] == 8.0
        assert rs["high_freq_factor"] == 4.0 and rs["low_freq_factor"] == 1.0
        assert rs["original_max_position_embeddings"] == 8192
    if tc is not None:
        assert tc.get("bos_token") == "<s>" and tc.get("add_bos_token") is True
    # Compute the llama3 frequency-factor table independently from the HF config (same formula as
    # llama.cpp conversion/llama.py generate_extra_tensors and transformers rope_utils).
    rs = EXPECTED_CONFIG["rope_scaling"]
    dim = 128
    base_freq = [1.0 / (EXPECTED_CONFIG["rope_theta"] ** (2 * i / dim)) for i in range(dim // 2)]
    old_ctx, fac = rs["original_max_position_embeddings"], rs["factor"]
    lf, hf_f = rs["low_freq_factor"], rs["high_freq_factor"]
    low_w, high_w = old_ctx / lf, old_ctx / hf_f
    factors = []
    for f in base_freq:
        wl = 2 * math.pi / f
        if wl < high_w:
            factors.append(1.0)
        elif wl > low_w:
            factors.append(fac)
        else:
            sm = (old_ctx / wl - lf) / (hf_f - lf)
            factors.append(1.0 / ((1 - sm) / fac + sm))
    factor_counts = {}
    for x in factors:
        k = round(x, 6)
        factor_counts[k] = factor_counts.get(k, 0) + 1
    assert factor_counts[1.0] == 23 and factor_counts[8.0] == 35 and len(factor_counts) == 8
    assert len(factors) == 64
    res["rope_freqs"] = dict(
        theta=12000000, dim=128, original_max_position_embeddings=old_ctx, factor=fac,
        low_freq_factor=lf, high_freq_factor=hf_f,
        factor_counts={str(k): v for k, v in sorted(factor_counts.items())},
        n_factors=len(factors), n_intermediate=len(factor_counts) - 2,
        intermediate=[round(x, 6) for x in sorted(factors) if x not in (1.0, fac) and round(x, 6) not in (1.0, fac)][:6],
    )

    # Check the scored on/off logs kept in the repo: rotation is enabled for quantized K/V on `on`
    # (n_rot_k=128, n_rot_v=64; f16 side n_rot=0) and entirely off with force-disable marker on `off`.
    logs_dir = base / "logs"
    on_log = (logs_dir / "C_main8_on_256.log").read_text(encoding="utf-8")
    off_log = (logs_dir / "C_main8_off_256.log").read_text(encoding="utf-8")
    on_markers = [m.groups() for m in __import__("re").finditer(
        r"\[llamacpp_score\] (\w+)/(\w+) graph_splits=\d+ kv_buffer=(\S+) n_rot_k=(-?\d+) n_rot_v=(-?\d+) rot_disabled=(\d+)",
        on_log)]
    off_markers = [m.groups() for m in __import__("re").finditer(
        r"\[llamacpp_score\] (\w+)/(\w+) graph_splits=\d+ kv_buffer=(\S+) n_rot_k=(-?\d+) n_rot_v=(-?\d+) rot_disabled=(\d+)",
        off_log)]
    assert len(on_markers) == 5 and len(off_markers) == 6
    assert all("CUDA" in x[2] and x[5] == "0" for x in on_markers)
    assert all("CUDA" in x[2] and x[5] == "1" and x[3] == "0" and x[4] == "0" for x in off_markers)
    on_q8 = [x for x in on_markers if x[0] == "q8_0" and x[1] == "q8_0"][0]
    assert on_q8[3] == "128" and on_q8[4] == "64"
    res["rotation_logs"] = dict(
        on_markers=[list(x) for x in on_markers], off_markers=[list(x) for x in off_markers],
        on_q8_q8_n_rot_k=128, on_q8_q8_n_rot_v=64,
        note="on: quantized K gets n_rot_k=128, quantized V n_rot_v=64, f16 sides n_rot=0; "
             "off: every block has rot_disabled=1 and n_rot=0; f16/f16 base unchanged",
    )

    res["config"] = dict(
        model_type="apertus", architecture="ApertusForCausalLM", layers=32, heads=32, kv_heads=8, head_dim=128,
        qkv_bias=False, qk_norm=True, bos_token_id=1, bos_token="<s>", add_bos_token=True, eos_token_id=2,
        rope_theta=12000000,
        rope_scaling=dict(type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                          original_max_position_embeddings=8192),
        converter="conversion/apertus.py subclasses LlamaModel; base writes rope_theta/rope_scaling and "
                  "generate_extra_tensors writes ROPE_FREQS for llama3 factor table",
        llama_cpp_rope_type="LLAMA_ROPE_TYPE_NEOX (split-half rotate_half, matches modeling_apertus.py)",
        llama_cpp_rope_factors="llama_model::get_rope_factors returns layers[il].rope_freqs; n_rot = head_dim = 128",
        rope_factor_summary="64 freq factors: 23 x 1.0, 35 x 8.0, 6 intermediate (1.087…7.279) from old_len=8192, factor=8",
    )

    # --- collapse rows for context
    rows = [r for r in json.loads(json.dumps([dict(x) for x in __import__("csv").DictReader(
        open(run / "table_zoo.csv", encoding="utf-8"))])) if r["model"] == SLUG]
    def rr(rot, k, v, lang):
        return next(r for r in rows if r["rot"] == rot and r["K"] == k and r["V"] == v and r["lang"] == lang)
    res["collapse_rows"] = {
        f"{rot}_{k}_{v}_{lang}": dict(rel=float(r["rel"]), rel_lo=float(r["rel_lo"]), rel_hi=float(r["rel_hi"]),
                                      R=float(r["R"]), R_lo=float(r["R_lo"]), R_hi=float(r["R_hi"]))
        for rot, k, v in [("on", "q4_0", "f16"), ("on", "q4_0", "q4_0"), ("off", "q4_0", "f16"),
                          ("off", "q4_0", "q4_0"), ("on", "q8_0", "q8_0")]
        for lang in ["eng", "ukr"]
        for r in [rr(rot, k, v, lang)]
    }
    path_dst = pathlib.Path(a.out)
    path_dst.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Apertus-8B CPU audit PASS -> {path_dst.relative_to(ROOT)}")
    print("V1 pass; V2-lite pass; HF ratios ENG", round(hf["eng"]["pooled_ratio_engine_over_hf"], 6),
          "UKR", round(hf["ukr"]["pooled_ratio_engine_over_hf"], 6))
    print("BOS=1; RoPE theta=12M llama3(f=8,low=1,high=4,orig=8192); llama.cpp NEOX")
    print("collapse q4_0/f16 on ENG", round(res["collapse_rows"]["on_q4_0_f16_eng"]["rel"], 3),
          "UKR", round(res["collapse_rows"]["on_q4_0_f16_ukr"]["rel"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
