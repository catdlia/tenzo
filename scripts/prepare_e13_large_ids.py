#!/usr/bin/env python3
"""E13-L (results/2026-12-19_e13_large/PLAN_E13L.md, Amendment E13L-A2): token ids of the FLORES-32 windows of T53 in 16 languages,
for two tokenizer families.

The windows are those of T53 (`scripts/prepare_h3_flores.py`, `results/2026-11-24_agent2/H3/flores_windows_meta.json`): 32 windows, window w = sentences
`sent_start..sent_end-1` of FLORES-200 devtest, each sentence `.strip()`ed and joined by one space, **the same sentence ranges for every language**.
Per language the text of a window is encoded with the tokenizer (`add_special_tokens=False`) and BOS is prepended, as in T53.

**No truncation (Amendment E13L-A2, following amendment A1 of the E13 plan, `origin/claude/2026-12-20-e13` commit `5763b84`):** every window is encoded in
full, however long it is. The `n_ctx` of a scoring call is chosen by the scorer of T53 as the longest window among the languages of the call, rounded up to
a multiple of 256 (`tools/llamacpp_score/llamacpp_score.cpp`: `n_ctx = (longest + 255) / 256 * 256`, `n_ubatch` defaults to `n_ctx`; verified locally on the
CPU build with the longest Qwen `ka` window: `longest window 1114 ids, n_ctx 1280`, header `n_ctx=1280 n_ubatch=1280`). The per-(model, language) `n_ctx`
column of the E13 table (the smallest multiple of 256 that fits the longest window of that language, A1) is computed by `scripts/e13_large_table.py` from
this script's meta. The EN and UK controls stay byte-identical to the committed ids of T53 (their longest window including BOS is 250 and 512 tokens, so
nothing changes for them) — this is checked and asserted here.

Raw text is read from the FLORES-200 archive outside the repository and is written only to `--texts-out` (outside the repository, for V1 on the VM); the
repository gets ids and a meta with counts and sha256 only.

    prepare_e13_large_ids.py --family qwen --tokenizer tokenizer.json --bos 151643 --flores DIR --windows-meta flores_windows_meta.json \
        --out-ids results/2026-12-19_e13_large/ids --texts-out /tmp/e13l_texts_qwen.json [--control en=H3/flores_qwen_en.ids --control uk=...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from tokenizers import Tokenizer

# short name used in file names and score files (no underscore) -> FLORES-200 code
LANGS = dict(en="eng_Latn", de="deu_Latn", uk="ukr_Cyrl", bg="bul_Cyrl", pl="pol_Latn", cs="ces_Latn", tr="tur_Latn", el="ell_Grek",
             fr="fra_Latn", kk="kaz_Cyrl", fi="fin_Latn", ka="kat_Geor", ar="arb_Arab", hi="hin_Deva", zh="zho_Hans", ja="jpn_Jpan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--flores", required=True, help="directory with <code>.devtest files")
    ap.add_argument("--windows-meta", required=True)
    ap.add_argument("--out-ids", required=True)
    ap.add_argument("--texts-out", required=True)
    ap.add_argument("--control", action="append", default=[], help="LANG=path of a committed ids file that must be reproduced byte for byte")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    tok_sha = hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest()
    meta_w = json.loads(pathlib.Path(a.windows_meta).read_text())["windows"]
    lines = {s: [l.strip() for l in pathlib.Path(a.flores, f"{c}.devtest").read_text(encoding="utf-8").splitlines()] for s, c in LANGS.items()}
    assert all(len(v) == 1012 for v in lines.values())
    out = pathlib.Path(a.out_ids)
    out.mkdir(parents=True, exist_ok=True)
    texts = {"windows": [dict(wid=w["wid"], sent_start=w["sent_start"], sent_end=w["sent_end"]) for w in meta_w]}
    meta = dict(family=a.family, tokenizer_sha256=tok_sha, bos=a.bos, truncation="none (Amendment E13L-A2, following A1 of the E13 plan: n_ctx of the "
                "scorer covers the longest window; no window is cut)", windows=len(meta_w),
                flores_archive_sha256="b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6", sentences_used=meta_w[-1]["sent_end"],
                languages={})
    for s, code in LANGS.items():
        rows, st = [], dict(code=code, windows=len(meta_w), scored_tokens=0, max_scored=0, chars=0)
        per_window = []
        for wi, w in enumerate(meta_w):
            text = " ".join(lines[s][w["sent_start"]:w["sent_end"]])
            ids = list(tok.encode(text, add_special_tokens=False).ids)
            rows.append([a.bos] + ids)
            texts["windows"][wi][f"{s}_text"] = text
            st["scored_tokens"] += len(ids)
            st["max_scored"] = max(st["max_scored"], len(ids))
            st["chars"] += len(text)
            per_window.append(dict(chars=len(text), tokens=len(ids), sha256_16=hashlib.sha256(text.encode()).hexdigest()[:16]))
        body = "".join(" ".join(map(str, r)) + "\n" for r in rows)
        f = out / f"e13l_{a.family}_{s}.ids"
        f.write_text(body, encoding="utf-8")
        st["sha256"] = hashlib.sha256(body.encode()).hexdigest()
        st["tokens_per_char"] = round(st["scored_tokens"] / st["chars"], 4)
        st["window"] = per_window
        meta["languages"][s] = st
    for c in a.control:
        lg, path = c.split("=", 1)
        ok = pathlib.Path(path).read_bytes() == (out / f"e13l_{a.family}_{lg}.ids").read_bytes()
        meta.setdefault("controls", {})[lg] = dict(file=pathlib.Path(path).name, byte_identical=ok)
        print("control", lg, path, "byte-identical" if ok else "DIFFERENT")
        assert ok, f"control {lg} differs: the windowing is not that of T53"
    (out / f"meta_e13l_{a.family}.json").write_text(json.dumps(meta, indent=1) + "\n")
    pathlib.Path(a.texts_out).write_text(json.dumps(texts, ensure_ascii=False))
    for s, st in meta["languages"].items():
        print(s, st["code"], "| tokens", st["scored_tokens"], "| chars", st["chars"], "| max window (ids without BOS)", st["max_scored"], "|",
              st["sha256"][:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
