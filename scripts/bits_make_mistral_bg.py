#!/usr/bin/env python3
"""Token ids for BgGPT-7B (amendment D-A13): the Mistral tokenizer with 6000 more pieces, so its windows need their own ids.

    python -I scripts/bits_make_mistral_bg.py --mistral tokenizer.json --bggpt tokenizer.json [--same GROUP=tokenizer.json ...]

The texts are recovered from the committed ids of the group `mistral` (their decoding was checked to be exact) and compared by sha256 with the committed windows, so no corpus is needed.
--same: a tokenizer that must give the committed ids of GROUP on every window. Adds the group `mistral_bg` to ids_meta.json of NTREX and WMT24++; other groups stay as they are.
"""
import argparse
import hashlib
import json
import pathlib
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from bits_make_ids import CODES, E13, ROOT, build, git_show, sha  # noqa: E402

OUT = ROOT / "results/2026-12-22_support"
load = lambda p: Tokenizer.from_str(pathlib.Path(p).read_text(encoding="utf-8"))


def texts(tok, stem, group):
    """{language: 32 texts}; encoding them again gives the committed file."""
    t = {}
    for s in CODES:
        raw = (stem / f"{group[0]}_{group[1]}_{s}.ids").read_bytes()
        t[s] = [tok.decode(list(map(int, r.split()))[1:], skip_special_tokens=False) for r in raw.decode().splitlines()]
        assert build(tok, 1, t[s]) == (raw, 32), (group, s)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mistral", required=True)
    ap.add_argument("--bggpt", required=True)
    ap.add_argument("--same", nargs="*", default=[])
    a = ap.parse_args()
    old, new = load(a.mistral), load(a.bggpt)
    s1v = json.loads(git_show(f"{E13}/s1v/meta.json"))["windows"]
    for corpus, base in (("ntrex", OUT), ("wmt24pp", OUT / "wmt24pp")):
        meta = json.loads((base / "ids_meta.json").read_text())
        T = texts(old, base / "ids", (corpus, "mistral"))
        ref = (lambda i, s: s1v[i]["langs"][s]["sha256"]) if corpus == "ntrex" else (lambda i, s: meta["windows"][i]["sha256"][s])
        assert all(sha(t.encode()) == ref(i, s) for s in CODES for i, t in enumerate(T[s])), corpus
        for spec in a.same:
            g, p = spec.split("=", 1)
            for s in CODES:
                body, ok = build(load(p), 1, T[s])
                assert ok == 32 and body == (base / "ids" / f"{corpus}_{g}_{s}.ids").read_bytes(), (spec, corpus, s)
            print("same ids as the group", g, corpus, pathlib.Path(p).name)
        gm = dict(tokenizer_json_sha256=hashlib.sha256(pathlib.Path(a.bggpt).read_bytes()).hexdigest(), bos=1, files={})
        for s in CODES:
            body, ok = build(new, 1, T[s])
            assert ok == 32, (corpus, s, ok)
            name = f"{corpus}_mistral_bg_{s}.ids"
            (base / "ids" / name).write_bytes(body)
            n = [len(r.split()) for r in body.decode().splitlines()]
            gm["files"][name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n))
            was = (base / "ids" / f"{corpus}_mistral_{s}.ids").read_bytes()
            print(corpus, s, "tokens", len(was.split()), "->", sum(n), "identical" if was == body else "")
        meta["groups"]["mistral_bg"] = gm
        (base / "ids_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
