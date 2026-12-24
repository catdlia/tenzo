#!/usr/bin/env python3
"""Windows of amendment D-A11: news whose original is NOT English, with its human translation into English, and the opposite direction from the same test set.

    pip install sacrebleu; python scripts/bits_make_wmtrev.py [--write-meta]

Corpora (each: English and the listed languages, 32 windows):
  revces, revdeu, revtur   WMT18 xx-en, documents whose original language is xx
  fwd18                    WMT18, documents whose original is English, the same documents in ces, deu, tur
  revpol                   WMT20 pl-en;   revukr   WMT23 uk-en (news first, then the user texts of the domain `other`)
Window rule of NTREX and WMT24++: documents in file order, one window per document, the first segments until the English side has >= 850 characters, stripped, joined with one space, not truncated.
A document is skipped when it is shorter or when decode(encode(x)) != x on either side in any of the six tokenizers, so the windows are the same in every model.
Neither texts nor ids are committed (ids decode to the text): ids_meta.json keeps their sha256, and without --write-meta the script refuses to go on if a rebuilt file differs.
"""
import argparse
import json
import os
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from bits_make_ids import ROOT, SUPPORT, GROUPS, build, sha  # noqa: E402

OUT = ROOT / "results/2026-12-22_support/wmtrev"
NW, MIN_EN = 32, 850
MODELS_OF = {"llama2": "tinyllama-1.1b", "salamandra": "salamandra-2b", "gemma2": "gemma-2-2b-it", "granite": "granite-3.3-2b", "falcon3": "falcon3-3b", "phi4mini": "phi-4-mini"}
ISO = dict(ces="cs", deu="de", tur="tr", pol="pl", ukr="uk")
SETS = dict(revces=("wmt18", ("ces",), "cs"), revdeu=("wmt18", ("deu",), "de"), revtur=("wmt18", ("tur",), "tr"), fwd18=("wmt18", ("ces", "deu", "tur"), "en"), revpol=("wmt20", ("pol",), "pl"), revukr=("wmt23", ("ukr",), "uk"))


def load(name, lang, cache={}):
    """{(document, original language): [(genre, English, other)]} in file order."""
    if (name, lang) not in cache:
        from sacrebleu.dataset import DATASETS
        d, pair = DATASETS[name], f"{ISO[lang]}-en"
        d.process_to_text(pair)
        f = dict(zip(d.fieldnames(pair), d.get_files(pair)))
        rd = lambda k: open(f[k], encoding="utf-8").read().split("\n")[:-1]
        src, ref, doc, org = rd("src"), rd("ref" if "ref" in f else "ref:refA"), rd("docid"), rd("origlang")
        dom = rd("domain") if "domain" in f else ["news"] * len(src)
        assert len(src) == len(ref) == len(doc) == len(org) == len(dom)
        out = {}
        for s, r, i, o, g in zip(src, ref, doc, org, dom):
            out.setdefault((i, o), []).append((g, r.strip(), s.strip()))
        cache[name, lang] = out
    return cache[name, lang]


def candidates(name, langs, org):
    """[(document, genre, {language: text})]"""
    docs = {x: load(name, x) for x in langs}
    first = docs[langs[0]]
    keys = [k for k in first if k[1] == org and all(k in docs[x] for x in langs) and not k[0].endswith("_dup")]
    if name == "wmt23":
        keys = [k for g in ("news", "other") for k in keys if first[k][0][0] == g]
    for k in keys:
        en = [r for _, r, _ in first[k]]
        assert all([r for _, r, _ in docs[x][k]] == en for x in langs), ("the English side differs", k)
        n = next((j for j in range(1, len(en) + 1) if len(" ".join(en[:j])) >= MIN_EN), None)
        if n:
            yield k[0], first[k][0][0], dict({x: " ".join(t for _, _, t in docs[x][k][:n]) for x in langs}, eng=" ".join(en[:n]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-meta", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("SACREBLEU", tempfile.mkdtemp())
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from bits_measure import MODELS
    known = json.loads((ROOT / "results/2026-12-22_support/ids_meta.json").read_text())["groups"]
    known.update({k: v for k, v in json.loads((ROOT / "results/2026-12-22_bits/ids_meta.json").read_text())["groups"].items() if k not in known})
    tok = {}
    for g, m in MODELS_OF.items():
        b = pathlib.Path(hf_hub_download(MODELS[m][0], "tokenizer.json", revision=MODELS[m][1])).read_bytes()
        assert sha(b) == known[g]["tokenizer_json_sha256"], f"{g}: not the tokenizer of the other corpora"
        tok[g] = Tokenizer.from_str(b.decode("utf-8")), (SUPPORT.get(g) or GROUPS[g])[0]
    exact = lambda t: all(build(k, bos, [t])[1] == 1 for k, bos in tok.values())
    meta = dict(rule=__doc__.split("Window rule")[1].split("Neither")[0].strip(), source="sacrebleu test sets; free for research use, the texts belong to the publishers", windows={}, chars={}, groups={g: dict(tokenizer_json_sha256=known[g]["tokenizer_json_sha256"], bos=tok[g][1], files={}) for g in tok})
    (OUT / "ids").mkdir(parents=True, exist_ok=True)
    for c, (name, langs, org) in SETS.items():
        rows, bad = [], []
        for doc, dom, t in candidates(name, langs, org):
            if len(rows) == NW:
                break
            if all(exact(x) for x in t.values()):
                rows.append((doc, dom, t))
            else:
                bad.append(doc)
        assert len(rows) == NW, (c, len(rows))
        meta["windows"][c] = dict(test_set=name, original=org, not_exact=bad, documents=[dict(document=d, domain=g, sha256={x: sha(v.encode()) for x, v in t.items()}) for d, g, t in rows])
        meta["chars"][c] = {x: [len(t[x]) for _, _, t in rows] for x in ("eng", *langs)}
        for g, (k, bos) in tok.items():
            for x in ("eng", *langs):
                body, _ = build(k, bos, [t[x] for _, _, t in rows])
                f = f"{c}_{g}_{x}.ids"
                (OUT / "ids" / f).write_bytes(body)
                n = [len(r.split()) for r in body.decode().splitlines()]
                meta["groups"][g]["files"][f] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n))
        print(c, name, "original", org, "skipped as not exact", len(bad), {x: sum(v) for x, v in meta["chars"][c].items()}, "longest window", max(meta["groups"][g]["files"][f"{c}_{g}_{x}.ids"]["max_tokens"] for g in tok for x in ("eng", *langs)))
    p = OUT / "ids_meta.json"
    if a.write_meta:
        p.write_text(json.dumps(meta, indent=1) + "\n")
    assert json.loads(p.read_text()) == json.loads(json.dumps(meta)), "the rebuilt windows are not the committed ones"
    print("windows equal the committed hashes")


if __name__ == "__main__":
    main()
