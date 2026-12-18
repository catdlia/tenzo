#!/usr/bin/env python3
"""Window ids for E12 survey (results/2026-12-19_survey/PLAN.md), built with the constructors of earlier runs.

FLORES-32 EN/UK: tenzo.kv.data.encode_parallel_windows (texts checked against flores_windows_meta.json, no truncation).
flores11 (H2, 48 windows) EN/UK/BG/PL/CS/DE: [BOS] + tokenizer ids of the "\\n"-joined sentences, no truncation.

Controls: with --control the same constructors are run for Qwen2.5 and EuroLLM-1.7B and must reproduce the committed
ids files byte for byte. Raw FLORES text is read from ~/tenzo-refs and is never written.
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


def flores32(tok_json, bos: int, langs=("en", "uk")):
    return encode_parallel_windows(TEXTS32, tok_json, bos, langs=langs, meta_json=META32)


def flores11(tok_json, bos: int, langs=("en", "uk", "bg", "pl", "cs", "de"), max_pos: int | None = None):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))
    wins = json.loads(TEXTS11.read_text(encoding="utf-8"))["windows"]
    out = {}
    for lang in langs:
        seqs = []
        for w in wins:
            ids = tok.encode(w[lang], add_special_tokens=False).ids
            seq = [int(bos)] + list(ids)
            if max_pos is not None:
                assert len(seq) <= max_pos, (lang, w["wid"], len(seq), max_pos)
            seqs.append(seq)
        out[lang] = seqs
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flores11-langs", default="en,uk,bg,pl,cs,de")
    ap.add_argument("--max-pos", type=int, default=None)
    ap.add_argument("--control", action="store_true")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": a.name,
        "tokenizer_sha256": hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest(),
        "bos": a.bos,
        "files": {},
    }
    if a.control:
        for name, tok, bos in (
            ("qwen", "~/tenzo-refs/hf/qwen2.5-1.5b/tokenizer.json", 151643),
            ("eurollm", "~/tenzo-refs/hf/eurollm-1.7b/tokenizer.json", 1),
        ):
            tok = pathlib.Path(tok).expanduser()
            got = flores32(tok, bos)
            for lang in ("en", "uk"):
                ref = (H3 / f"flores_{name}_{lang}.ids").read_text()
                text = "\n".join(" ".join(map(str, s)) for s in got[lang]) + "\n"
                assert text == ref, f"control failed: flores32 {name} {lang}"
            if name == "eurollm":
                got11 = flores11(tok, bos, langs=("en", "bg"), max_pos=1024)
                for lang in ("en", "bg"):
                    ref = (H2 / f"flores11_eurollm_{lang}.ids").read_text()
                    assert "\n".join(" ".join(map(str, s)) for s in got11[lang]) + "\n" == ref, f"control failed: flores11 {lang}"
            print("control ok:", name)
        meta["control"] = "qwen and eurollm flores32, eurollm flores11 en/bg reproduce the committed ids byte for byte"

    f11_langs = tuple(x.strip() for x in a.flores11_langs.split(",") if x.strip())
    seqs32 = flores32(a.tokenizer, a.bos, langs=("en", "uk"))
    seqs11 = flores11(a.tokenizer, a.bos, langs=f11_langs, max_pos=a.max_pos)
    for corpus, seqs in (("flores32", seqs32), ("flores11", seqs11)):
        for lang, s in seqs.items():
            p = out / f"{corpus}_{a.name}_{lang}.ids"
            sha = write_ids(p, s)
            meta["files"][p.name] = dict(
                sha256=sha,
                windows=len(s),
                scored_tokens=sum(len(x) - 1 for x in s),
                max_scored=max(len(x) - 1 for x in s),
            )
    (out / f"meta_{a.name}.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta["files"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
