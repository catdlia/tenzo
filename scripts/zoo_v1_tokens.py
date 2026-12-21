#!/usr/bin/env python3
"""V1 token/vocab gate for the ZOO branch (same checks as E12 survey A1 V1, plus AutoTokenizer fallback).

`--tokenizer` is tokenizer.json when available; otherwise pass `--tokenizer-dir` (local model dir) and a tokenizer file
name (e.g. tokenizer.model) and the script loads AutoTokenizer(..., trust_remote_code=True, local_files_only=True).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", "\\n")


def load_tokenizer(tok_path: str, tok_dir: str | None):
    if tok_path.endswith(".json"):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)

        def enc(text: str) -> list[int]:
            return list(tok.encode(text, add_special_tokens=False).ids)
        return tok, enc, "tokenizers.Tokenizer"
    from transformers import AutoTokenizer
    d = tok_dir or str(pathlib.Path(tok_path).parent)
    tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True, local_files_only=True)

    def enc(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False))
    return tok, enc, type(tok).__name__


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
    ap.add_argument("--tokenizer-dir", default=None)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--tok-bin", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--text-key", default="{lang}_text")
    ap.add_argument("--ids", action="append", required=True, metavar="LANG=FILE")
    ap.add_argument("--hf-vocab-rows", type=int, default=0)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    scratch = pathlib.Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    tok, enc, tok_kind = load_tokenizer(a.tokenizer, a.tokenizer_dir)
    windows = json.loads(pathlib.Path(a.texts).read_text(encoding="utf-8"))["windows"]
    info = subprocess.run([a.tok_bin, "--model", a.gguf, "--mode", "info"], capture_output=True, text=True,
                          check=True).stdout.strip()
    kv = dict(x.split("=") for x in info.split())
    tok_file = pathlib.Path(a.tokenizer)
    res: dict = {"gguf_vocab_info": kv,
                 "hf_tokenizer_sha256": hashlib.sha256(tok_file.read_bytes()).hexdigest() if tok_file.is_file() else None,
                 "hf_tokenizer_kind": tok_kind, "langs": {}}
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
        assert len(seqs) == len(wids), f"{lang}: {len(seqs)} ids, {len(wids)} texts"
        txts = [texts[w] for w in wids]
        r: dict = {"windows": len(seqs)}
        ref_seqs = [s if a.bos < 0 else s[1:] for s in seqs]
        hf_ids = [enc(t) if a.bos < 0 else [a.bos] + enc(t) for t in txts]
        r["ids_file_equals_hf_encode"] = sum(h == s for h, s in zip(hf_ids, seqs))
        body = [" ".join(map(str, ref)) for ref in ref_seqs]
        gg_text = run_tok(a.tok_bin, a.gguf, "detok", body, scratch / "ids.txt")
        gg_raw = run_tok(a.tok_bin, a.gguf, "detok_raw", body, scratch / "ids_raw.txt")
        hf_text = [esc(tok.decode(ref, skip_special_tokens=False)) for ref in ref_seqs]
        r["detok_exact"] = sum(g == h for g, h in zip(gg_text, hf_text))
        r["detok_equal_after_one_leading_space"] = sum(g.removeprefix(" ") == h.removeprefix(" ")
                                                       for g, h in zip(gg_text, hf_text))
        r["detok_equals_source_text"] = sum(g == esc(t) for g, t in zip(gg_text, txts))
        r["detok_raw_exact"] = sum(g == h for g, h in zip(gg_raw, hf_text))
        r["detok_raw_equal_after_one_leading_space"] = sum(g.removeprefix(" ") == h.removeprefix(" ")
                                                           for g, h in zip(gg_raw, hf_text))
        r["detok_raw_equals_source_text"] = sum(g == esc(t) for g, t in zip(gg_raw, txts))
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
