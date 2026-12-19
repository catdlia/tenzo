#!/usr/bin/env python3
"""T54 bridge, amendments B-A5 (OLMo-2-1B) and B-A6 (E13 grid C, Qwen2.5): token-id files and window metadata.

Windows are the 32 FLORES-200 devtest windows of H3/T53: for every window the consecutive sentences `sent_start .. sent_end`
of `results/2026-11-24_agent2/H3/flores_windows_meta.json`, stripped and joined by one space. For EN and UK the texts are checked against the committed
sha256 prefixes (so the construction is the one of T53); other languages use the same sentence ranges. The FLORES-200 files are read from the archive whose sha256
is recorded in that meta file. Raw text is never written into the repository: this script writes token ids and counts only. The raw window texts are written
to --texts-out (outside the repository) for the V1 check on Kaggle.

    python scripts/ggmlbridge_make_ids.py --model olmo2 ...
    python scripts/ggmlbridge_make_ids.py --model qwen ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tarfile

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
H3 = ROOT / "results" / "2026-11-24_agent2" / "H3"
OUT = ROOT / "results" / "2026-12-19_ggmlbridge" / "ids"
ARCHIVE = pathlib.Path.home() / "tenzo-refs" / "datasets" / "flores200" / "flores200_dataset.tar.gz"
CODES = {"en": "eng_Latn", "de": "deu_Latn", "uk": "ukr_Cyrl", "bg": "bul_Cyrl", "pl": "pol_Latn", "cs": "ces_Latn", "tr": "tur_Latn", "el": "ell_Grek"}


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_sentences(langs):
    meta = json.loads((H3 / "flores_windows_meta.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert sha == meta["archive_sha256"], f"archive sha256 {sha} differs from the recorded one"
    lines = {}
    with tarfile.open(ARCHIVE, "r:gz") as tf:
        for m in tf.getmembers():
            name = m.name.split("/")[-1]
            for lg in langs:
                if m.name.endswith(f"devtest/{CODES[lg]}.devtest") and name == f"{CODES[lg]}.devtest":
                    lines[lg] = tf.extractfile(m).read().decode("utf-8").splitlines()
    assert set(lines) == set(langs), (set(langs) - set(lines))
    assert all(len(v) == meta["total_devtest_sentences"] for v in lines.values())
    return meta, lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json of the model")
    ap.add_argument("--bos", type=int, required=True)
    ap.add_argument("--langs", default="en,uk")
    ap.add_argument("--prefix", required=True, help="ids file prefix, e.g. flores32_olmo2 -> flores32_olmo2_<lang>.ids")
    ap.add_argument("--skip-existing-committed", default="", help="languages whose ids are already committed (not rewritten), comma separated")
    ap.add_argument("--max-scored", type=int, default=511, help="windows longer than this are reported; 0 = no limit (the Greek windows of Qwen)")
    ap.add_argument("--texts-out", default="", help="write the raw window texts here (outside the repository), for V1")
    ap.add_argument("--meta-out", required=True)
    a = ap.parse_args()
    langs = a.langs.split(",")
    meta, lines = load_sentences(langs)
    tok = Tokenizer.from_file(a.tokenizer)
    tok_sha = hashlib.sha256(pathlib.Path(a.tokenizer).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    windows, texts = [], {"windows": []}
    ids = {lg: [] for lg in langs}
    for w in meta["windows"]:
        rec = dict(wid=w["wid"], sent_start=w["sent_start"], sent_end=w["sent_end"], n_sents=w["n_sents"])
        tw = dict(wid=w["wid"], sent_start=w["sent_start"], sent_end=w["sent_end"])
        for lg in langs:
            t = " ".join(x.strip() for x in lines[lg][w["sent_start"]:w["sent_end"]])
            if lg in ("en", "uk"):
                assert sha16(t) == w[f"{lg}_sha256_16"], f"window {w['wid']} {lg}: the text differs from the committed one"
            i = tok.encode(t, add_special_tokens=False).ids
            ids[lg].append([a.bos] + list(i))
            rec[lg] = dict(chars=len(t), bytes=len(t.encode("utf-8")), sha256_16=sha16(t), scored_tokens=len(i))
            tw[f"{lg}_text"] = t
        windows.append(rec)
        texts["windows"].append(tw)
    skip = set(filter(None, a.skip_existing_committed.split(",")))
    files = {}
    for lg in langs:
        n_max = max(r[lg]["scored_tokens"] for r in windows)
        if a.max_scored and n_max > a.max_scored:
            raise SystemExit(f"{lg}: longest window {n_max} > {a.max_scored} scored tokens")
        p = OUT / f"{a.prefix}_{lg}.ids"
        body = "\n".join(" ".join(map(str, s)) for s in ids[lg]) + "\n"
        if lg in skip:
            committed = H3 / f"flores_qwen_{lg}.ids"
            assert committed.read_text(encoding="utf-8") == body, f"{lg}: ids differ from the committed {committed.name}"
            files[lg] = dict(file=str(committed.relative_to(ROOT)), sha256=hashlib.sha256(body.encode()).hexdigest(), identical_to_committed=True)
            continue
        p.write_text(body, encoding="utf-8")
        files[lg] = dict(file=str(p.relative_to(ROOT)), sha256=hashlib.sha256(body.encode()).hexdigest(), longest_scored=n_max,
                         scored_tokens=sum(r[lg]["scored_tokens"] for r in windows), chars=sum(r[lg]["chars"] for r in windows))
    out = dict(source="FLORES-200 devtest, windows of results/2026-11-24_agent2/H3/flores_windows_meta.json (same sentence ranges, joined by one space)",
               archive_sha256=meta["archive_sha256"], tokenizer_sha256=tok_sha, bos=a.bos, langs=langs, n_windows=len(windows), files=files, windows=windows)
    pathlib.Path(a.meta_out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.texts_out:
        pathlib.Path(a.texts_out).write_text(json.dumps(texts, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({lg: {k: v for k, v in files[lg].items() if k != "file"} for lg in langs}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
