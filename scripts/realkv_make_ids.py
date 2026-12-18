#!/usr/bin/env python3
"""Window ids for T53 (results/2026-12-19_realkv/PLAN.md, section 3), built with the constructors of the earlier runs.

FLORES-32 EN/UK: tenzo.kv.data.encode_parallel_windows (texts checked against flores_windows_meta.json).
flores11 (H2, 48 windows) EN/BG: [BOS] + tokenizer ids of the "\n"-joined sentences, <= 1023 scored tokens (prepare_h2_flores11.py).

Controls: with --control the same constructors are run for Qwen2.5 and EuroLLM and must reproduce the committed ids files
byte for byte. Raw FLORES text is read from ~/tenzo-refs and is never written.

    realkv_make_ids.py --name gemma --tokenizer tokenizer.json --bos 2 --out results/2026-12-19_realkv/ids [--control]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv.data import encode_parallel_windows, write_ids  # noqa: E402

DATA = pathlib.Path("~/tenzo-refs/datasets/flores200").expanduser()
H3 = ROOT / "results/2026-11-24_agent2/H3"
H2 = ROOT / "results/2026-11-26_agent2/H2"
TEXTS32, META32 = DATA / "windows_flores_texts.json", H3 / "flores_windows_meta.json"
TEXTS11 = DATA / "flores11_texts.json"


def flores32(tok_json, bos):
    return encode_parallel_windows(TEXTS32, tok_json, bos, langs=("en", "uk"), meta_json=META32)


def flores11(tok_json, bos, langs=("en", "bg")):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))
    wins = json.loads(TEXTS11.read_text(encoding="utf-8"))["windows"]
    out = {}
    for lang in langs:
        seqs = []
        for w in wins:
            ids = tok.encode(w[lang], add_special_tokens=False).ids
            assert len(ids) <= 1023, (lang, w["wid"], len(ids))
            seqs.append([bos] + ids)
        out[lang] = seqs
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"name": a.name, "tokenizer_sha256": hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest(), "bos": a.bos, "files": {}}
    if a.control:
        for name, tok, bos in (("qwen", "~/tenzo-refs/hf/qwen2.5-1.5b/tokenizer.json", 151643),
                               ("eurollm", "~/tenzo-refs/hf/eurollm-1.7b/tokenizer.json", 1)):
            tok = pathlib.Path(tok).expanduser()
            got = flores32(tok, bos)
            for lang in ("en", "uk"):
                ref = (H3 / f"flores_{name}_{lang}.ids").read_text()
                text = "\n".join(" ".join(map(str, s)) for s in got[lang]) + "\n"
                assert text == ref, f"control failed: flores32 {name} {lang}"
            if name == "eurollm":
                got11 = flores11(tok, bos)
                for lang in ("en", "bg"):
                    ref = (H2 / f"flores11_eurollm_{lang}.ids").read_text()
                    assert "\n".join(" ".join(map(str, s)) for s in got11[lang]) + "\n" == ref, f"control failed: flores11 {lang}"
            print("control ok:", name)
        meta["control"] = "qwen and eurollm flores32, eurollm flores11 en/bg reproduce the committed ids byte for byte"
    for corpus, fn in (("flores32", flores32), ("flores11", flores11)):
        seqs = fn(a.tokenizer, a.bos)
        for lang, s in seqs.items():
            p = out / f"{corpus}_{a.name}_{lang}.ids"
            sha = write_ids(p, s)
            meta["files"][p.name] = dict(sha256=sha, windows=len(s), scored_tokens=sum(len(x) - 1 for x in s),
                                         max_scored=max(len(x) - 1 for x in s))
    (out / f"meta_{a.name}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
