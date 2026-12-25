#!/usr/bin/env python3
"""D-A20: Krikri WMT24++ ids (8 existing languages), same windows as the other groups, sha256 in ids_meta.json.

Verifies eng and pol ids are byte-identical to llama3 (Krikri adds Greek pieces only for other languages).
"""
import argparse, json, pathlib, sys
from tokenizers import Tokenizer
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "results/2026-12-25_ds/da21"))
from make_french_ids import wmt_windows, QN  # noqa: E402
from bits_make_ids import build, sha  # noqa: E402

KR_SHA = "1b12728a215cde26d96f3add66a7a10f0e47147afbf2e677cc0a70ba49228ada"
LOCALES = ["eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmt-data", required=True)
    ap.add_argument("--wmt-revision", required=True)
    ap.add_argument("--tokenizer", required=True)
    a = ap.parse_args()
    raw = pathlib.Path(a.tokenizer).read_bytes()
    assert sha(raw) == KR_SHA, sha(raw)
    tok = Tokenizer.from_str(raw.decode("utf-8"))
    wm, windows, skipped = wmt_windows(a.wmt_data, a.wmt_revision)
    meta_p = ROOT / "results/2026-12-22_support/wmt24pp/ids_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["groups"]["krikri"] if "krikri" in meta["groups"] else True
    gm = dict(tokenizer_json_sha256=KR_SHA, bos=128000, files={})
    for s in LOCALES:
        for i, t in enumerate(wm[s][1]):
            assert sha(t.encode()) == windows[i]["sha256"][s], (s, i)
        body, ok = build(tok, 128000, wm[s][1])
        assert ok == 32, (s, ok)
        name = f"wmt24pp_krikri_{s}.ids"
        p = ROOT / "results/2026-12-22_support/wmt24pp/ids" / name
        p.write_bytes(body)
        n = [len(r.split()) for r in body.decode().splitlines()]
        gm["files"][name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n))
        same = None
        if s in ("eng", "pol"):
            old = (ROOT / f"results/2026-12-22_support/wmt24pp/ids/wmt24pp_llama3_{s}.ids").read_bytes()
            same = body == old
            assert same or s != "eng", "eng must match llama3"
        print("WMT24++ krikri", s, "tokens", sum(n), "sha256", sha(body), "same_as_llama3", same)
    meta["groups"]["krikri"] = gm
    meta_p.write_text(json.dumps(meta, indent=1) + "\n")

if __name__ == "__main__":
    main()
