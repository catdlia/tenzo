#!/usr/bin/env python3
"""V1 check for E12 Survey (PLAN.md Amendment A1): GGUF vocabulary vs Hugging Face tokenizer on parallel windows.

Leaves T53's realkv_v1_tokens.py untouched. Keeps all legacy `detok` and `tokenize` fields and adds `detok_raw`
(concatenation via `llama_token_to_piece(..., lstrip=0, special=false)`) to avoid false failures caused by
`llama_detokenize()`'s `clean_spaces=true` post-processing on BPE models (`gpt-2`/`default`, `llama3`, `olmo`).

    survey_v1_tokens.py --gguf M.gguf --tokenizer tokenizer.json --bos 1 --tok-bin bin/llamacpp_tok_survey \
        --texts windows_flores_texts.json --text-key '{lang}_text' --ids en=A.ids --ids uk=B.ids --out v1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

from tokenizers import Tokenizer


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", "\\n")


def run_tok(tok_bin: str, gguf: str, mode: str, lines: list[str], tmp: pathlib.Path) -> list[str]:
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = subprocess.run([tok_bin, "--model", gguf, "--mode", mode, "--in", str(tmp)], capture_output=True, text=True,
                       check=True)
    out = r.stdout.split("\n")
    assert out[-1] == "", "unexpected output"
    out = out[:-1]
    assert len(out) == len(lines), (len(out), len(lines))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--tok-bin", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--text-key", default="{lang}_text", help="key of a language's text in a window")
    ap.add_argument("--ids", action="append", required=True, metavar="LANG=FILE")
    ap.add_argument("--hf-vocab-rows", type=int, default=0, help="rows of the HF lm_head; compared with n_vocab")
    ap.add_argument("--scratch", required=True, help="scratch directory for the line files (outside the repository)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    scratch = pathlib.Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(a.tokenizer)
    windows = json.loads(pathlib.Path(a.texts).read_text(encoding="utf-8"))["windows"]
    info = subprocess.run([a.tok_bin, "--model", a.gguf, "--mode", "info"], capture_output=True, text=True,
                          check=True).stdout.strip()
    kv = dict(x.split("=") for x in info.split())
    res: dict = {"gguf_vocab_info": kv, "hf_tokenizer_sha256": hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest(),
                 "langs": {}}
    if a.hf_vocab_rows:
        res["n_vocab_equals_hf_rows"] = int(kv["n_vocab"]) == a.hf_vocab_rows
    ok_a = True
    ok_raw = True
    for item in a.ids:
        lang, path = item.split("=", 1)
        seqs = [list(map(int, ln.split())) for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]
        key = a.text_key.format(lang=lang)
        texts = {int(w["wid"]): w[key] for w in windows}
        wids = sorted(texts)
        assert len(seqs) <= len(wids), (lang, len(seqs), len(wids))
        txts = [texts[w] for w in wids[:len(seqs)]] if len(seqs) == len(wids) else None
        assert txts is not None, f"{lang}: {len(seqs)} windows in the ids file, {len(wids)} texts; map them first"
        r: dict = {"windows": len(seqs)}
        # (0) HF ids of the text equal the ids file (BOS + encode, or raw encode when --bos < 0)
        ref_seqs = [s if a.bos < 0 else s[1:] for s in seqs]
        hf_ids = [tok.encode(t, add_special_tokens=False).ids if a.bos < 0 else [a.bos] + tok.encode(t, add_special_tokens=False).ids for t in txts]
        r["ids_file_equals_hf_encode"] = sum(h == s for h, s in zip(hf_ids, seqs))
        # (a) legacy detokenization (llama_detokenize) + raw piece concatenation (detok_raw)
        body = [" ".join(map(str, ref)) for ref in ref_seqs]
        gg_text = run_tok(a.tok_bin, a.gguf, "detok", body, scratch / "ids.txt")
        gg_raw = run_tok(a.tok_bin, a.gguf, "detok_raw", body, scratch / "ids_raw.txt")
        hf_text = [esc(tok.decode(ref, skip_special_tokens=False)) for ref in ref_seqs]
        r["detok_exact"] = sum(g == h for g, h in zip(gg_text, hf_text))
        r["detok_equal_after_one_leading_space"] = sum(g.removeprefix(" ") == h.removeprefix(" ") for g, h in zip(gg_text, hf_text))
        r["detok_equals_source_text"] = sum(g == esc(t) for g, t in zip(gg_text, txts))
        r["detok_raw_exact"] = sum(g == h for g, h in zip(gg_raw, hf_text))
        r["detok_raw_equal_after_one_leading_space"] = sum(g.removeprefix(" ") == h.removeprefix(" ") for g, h in zip(gg_raw, hf_text))
        r["detok_raw_equals_source_text"] = sum(g == esc(t) for g, t in zip(gg_raw, txts))
        # (b) tokenization of the window text by llama.cpp
        gg_ids = run_tok(a.tok_bin, a.gguf, "tokenize", [esc(t) for t in txts], scratch / "texts.txt")
        n_eq, n_tok_diff, first = 0, 0, None
        for i, (g, ref) in enumerate(zip(gg_ids, ref_seqs)):
            gi = list(map(int, g.split()))
            if gi == ref:
                n_eq += 1
            else:
                n_tok_diff += sum(x != y for x, y in zip(gi, ref)) + abs(len(gi) - len(ref))
                if first is None:
                    first = i
        r["tokenize_equal_windows"] = n_eq
        r["tokenize_differing_positions"] = n_tok_diff
        r["tokenize_first_differing_window"] = first
        r["texts_sha256_16"] = hashlib.sha256("\n".join(txts).encode("utf-8")).hexdigest()[:16]
        res["langs"][lang] = r
        ok_a &= r["detok_exact"] == r["windows"] or r["detok_equal_after_one_leading_space"] == r["windows"]
        ok_raw &= r["detok_raw_exact"] == r["windows"] or r["detok_raw_equal_after_one_leading_space"] == r["windows"]
    res["detok_matches_hf_all"] = bool(ok_a)
    res["detok_raw_matches_hf_all"] = bool(ok_raw)
    res["tokenize_matches_hf_all"] = all(r["tokenize_equal_windows"] == r["windows"] for r in res["langs"].values())
    res["v1_passed"] = bool(
        ok_raw
        and res.get("n_vocab_equals_hf_rows", True)
        and all(r["ids_file_equals_hf_encode"] == r["windows"] for r in res["langs"].values())
    )
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "langs"}), json.dumps(res["langs"]))
    return 0 if res["v1_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
