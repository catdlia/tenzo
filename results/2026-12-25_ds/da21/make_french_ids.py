#!/usr/bin/env python3
"""D-A21: French windows (NTREX fra_Latn, WMT24++ en-fr_FR) with the existing qwen_nobos tokenizer.

Same window selection and rules as scripts/bits_make_ids.py (NTREX S1-V dump / DOCUMENT_IDS.tsv, sentences
joined with one space) and scripts/bits_make_wmt.py (WMT24++ documents in file order, first segments until the
English source has >= 850 chars, bad sources dropped, targets joined with one space). Only ids and sha256 are
written to git; raw text stays in temp/reference directories.
"""
import argparse
import hashlib
import json
import pathlib
import sys

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from bits_make_ids import CODES, build, sha  # noqa: E402

WMT_LOCALE = dict(ukr="uk_UA", deu="de_DE", pol="pl_PL", ces="cs_CZ", bul="bg_BG", tur="tr_TR", ell="el_GR", fra="fr_FR")
NW, MIN_EN = 32, 850
QN = "qwen_nobos"
QN_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def wmt_windows(data, revision):
    raw = {s: (pathlib.Path(data) / f"en-{c}.jsonl").read_bytes() for s, c in WMT_LOCALE.items()}
    rows = {s: [json.loads(x) for x in b.decode("utf-8").splitlines()] for s, b in raw.items()}
    key = lambda r: (r["domain"], r["document_id"], r["segment_id"], r["is_bad_source"], r["source"])
    for s in rows:
        assert [key(r) for r in rows[s]] == [key(r) for r in rows["ukr"]], s
    docs = {}
    for i, r in enumerate(rows["ukr"]):
        if not r["is_bad_source"]:
            docs.setdefault((r["domain"], r["document_id"]), []).append(i)
    clean = lambda t: " ".join(t.split("\n")).strip()
    texts, windows, skipped = {s: [] for s in ("eng", *WMT_LOCALE)}, [], 0
    for (dom, doc), idx in docs.items():
        if len(windows) == NW:
            break
        for k in range(1, len(idx) + 1):
            en = " ".join(clean(rows["ukr"][i]["source"]) for i in idx[:k])
            if len(en) >= MIN_EN:
                break
        else:
            skipped += 1
            continue
        t = dict({s: " ".join(clean(rows[s][i]["target"]) for i in idx[:k]) for s in WMT_LOCALE}, eng=en)
        for s in texts:
            texts[s].append(t[s])
        windows.append(dict(wid=len(windows), domain=dom, document=doc, segments=[rows["ukr"][i]["segment_id"] for i in idx[:k]],
                            sha256={s: sha(x.encode()) for s, x in t.items()}))
    assert len(windows) == NW
    return {s: (raw[s], texts[s]) for s in WMT_LOCALE} | {"eng": (None, texts["eng"])}, windows, skipped


def ntrex_windows(refs, fra_file):
    root = pathlib.Path(refs)
    docs = (root / "DOCUMENT_IDS.tsv").read_text(encoding="utf-8").splitlines()
    eng = (root / "newstest2019-src.eng.txt").read_text(encoding="utf-8").splitlines()
    fra = pathlib.Path(fra_file).read_text(encoding="utf-8").splitlines()
    assert len(docs) == len(eng) == len(fra) == 1997
    dump = json.loads((root / "ntrex_s1v_windows_texts.json").read_text(encoding="utf-8"))
    texts = {}
    for s in (*CODES, "fra"):
        texts[s] = []
    for w in dump["windows"]:
        first = docs.index(w["doc_id"])
        a, b = first + w["sent_start"], first + w["sent_end"]
        assert all(x == w["doc_id"] for x in docs[a:b])
        segs = eng[a:b]
        t = " ".join(x.strip() for x in segs)
        assert t == w["texts"]["eng"], w["wid"]
        for s in CODES:
            texts[s].append(w["texts"][s])
        texts["fra"].append(" ".join(x.strip() for x in fra[a:b]))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmt-data", required=True)
    ap.add_argument("--wmt-revision", required=True)
    ap.add_argument("--ntrex-refs", required=True)
    ap.add_argument("--ntrex-fra", required=True)
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    tok_raw = pathlib.Path(a.tokenizer).read_bytes()
    assert sha(tok_raw) == QN_SHA, sha(tok_raw)
    tok = Tokenizer.from_str(tok_raw.decode("utf-8"))
    ntrex_meta_p = ROOT / "results/2026-12-22_bits/ids_meta.json"
    wmt_meta_p = ROOT / "results/2026-12-22_support/wmt24pp/ids_meta.json"
    ntrex_meta = json.loads(ntrex_meta_p.read_text(encoding="utf-8"))
    wmt_meta = json.loads(wmt_meta_p.read_text(encoding="utf-8"))
    assert ntrex_meta["groups"][QN]["tokenizer_json_sha256"] == QN_SHA

    # NTREX: reconstruct all 8 existing languages and reproduce the committed qwen_nobos files; then add fra
    nt = ntrex_windows(a.ntrex_refs, a.ntrex_fra)
    for s in CODES:
        body, ok = build(tok, None, nt[s])
        assert ok == 32
        assert body == (ROOT / f"results/2026-12-22_bits/ids/ntrex_{QN}_{s}.ids").read_bytes(), s
    body, ok = build(tok, None, nt["fra"]); assert ok == 32, ok
    npath = ROOT / f"results/2026-12-22_bits/ids/ntrex_{QN}_fra.ids"
    npath.write_bytes(body)
    n = [len(r.split()) for r in body.decode().splitlines()]
    ntrex_meta["groups"][QN]["files"][npath.name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n), committed_before=False)
    ntrex_meta_p.write_text(json.dumps(ntrex_meta, indent=1) + "\n")
    print("NTREX fra", len(nt["fra"]), "windows, tokens", sum(n), "sha256", sha(body))

    # WMT24++: reconstruct all languages, verify existing meta hashes, add qwen_nobos group and fra hashes
    wm, windows, skipped = wmt_windows(a.wmt_data, a.wmt_revision)
    for s in ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"):
        if s in WMT_LOCALE:
            assert sha(wm[s][0]) == wmt_meta["source_sha256"][WMT_LOCALE[s]], s
        for i, t in enumerate(wm[s][1]):
            assert sha(t.encode()) == windows[i]["sha256"][s], (s, i)
    assert sha(wm["fra"][0]) == "af9722b702087c0d3dfbd51bf6fd61b5bb89bce5bfc981615c68260253d1e676"
    wmt_meta["source_sha256"]["fr_FR"] = sha(wm["fra"][0])
    for i, w in enumerate(wmt_meta["windows"]):
        w["sha256"]["fra"] = windows[i]["sha256"]["fra"]
    gm = dict(tokenizer_json_sha256=QN_SHA, bos=None, files={})
    for s in ("eng", "deu", "fra", "pol", "ces", "bul", "tur", "ell", "ukr"):
        body, ok = build(tok, None, wm[s][1]); assert ok == NW, (s, ok)
        name = f"wmt24pp_{QN}_{s}.ids"
        # do not touch existing files if any; there were none for qwen_nobos
        p = ROOT / "results/2026-12-22_support/wmt24pp/ids" / name
        p.write_bytes(body)
        n = [len(r.split()) for r in body.decode().splitlines()]
        gm["files"][name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n))
        print("WMT24++", s, "tokens", sum(n), "sha256", sha(body))
    wmt_meta["groups"][QN] = gm
    wmt_meta_p.write_text(json.dumps(wmt_meta, indent=1) + "\n")
    print("WMT24++ skipped_short_docs", skipped)


if __name__ == "__main__":
    main()
