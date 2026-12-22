#!/usr/bin/env python3
"""Token ids of the third corpus of the support study: WMT24++ (google/wmt24pp, Apache-2.0), 32 windows, English and seven languages (amendment D-A4).

    python -I scripts/bits_make_wmt.py --data DIR_WITH_en-xx_YY.jsonl --tok GROUP=tokenizer.json ... check:GROUP:NAME=tokenizer.json ...

Window rule as in NTREX S1-V: documents in file order, one window per document, the first segments until the English text has >= 850 characters, each stripped, joined with one space;
shorter documents are skipped; the same segments in every language; no truncation. Segments marked is_bad_source are dropped first. The text is `target` (the post-edited reference).
Raw text is never written. Gates V1: the English side and the segment order agree in all seven files; decode(encode(x)) == x on every window; `check:` tokenizers give the ids of their group.
"""
import argparse
import json
import pathlib
import sys

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from bits_make_ids import GROUPS, ROOT, SUPPORT, build, sha  # noqa: E402

OUT = ROOT / "results/2026-12-22_support/wmt24pp"
LOCALE = dict(ukr="uk_UA", deu="de_DE", pol="pl_PL", ces="cs_CZ", bul="bg_BG", tur="tr_TR", ell="el_GR")
NW, MIN_EN = 32, 850


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--tok", nargs="+", required=True)
    a = ap.parse_args()
    raw = {s: (pathlib.Path(a.data) / f"en-{c}.jsonl").read_bytes() for s, c in LOCALE.items()}
    rows = {s: [json.loads(x) for x in b.decode("utf-8").splitlines()] for s, b in raw.items()}
    key = lambda r: (r["domain"], r["document_id"], r["segment_id"], r["is_bad_source"], r["source"])
    for s in rows:
        assert [key(r) for r in rows[s]] == [key(r) for r in rows["ukr"]], s
    docs = {}
    for i, r in enumerate(rows["ukr"]):
        if not r["is_bad_source"]:
            docs.setdefault((r["domain"], r["document_id"]), []).append(i)
    clean = lambda t: " ".join(t.split("\n")).strip()
    texts, windows, skipped = {s: [] for s in ("eng", *LOCALE)}, [], 0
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
        t = dict({s: " ".join(clean(rows[s][i]["target"]) for i in idx[:k]) for s in LOCALE}, eng=en)
        for s in texts:
            texts[s].append(t[s])
        windows.append(dict(wid=len(windows), domain=dom, document=doc, segments=[rows["ukr"][i]["segment_id"] for i in idx[:k]], sha256={s: sha(x.encode()) for s, x in t.items()}))
    assert len(windows) == NW
    meta = dict(dataset="google/wmt24pp", revision=a.revision, license="apache-2.0", text="target (post-edited)", rule=__doc__.split("Window rule")[1].split("Raw text")[0].strip(), source_sha256={LOCALE[s]: sha(b) for s, b in raw.items()},
                skipped_short_docs=skipped, windows=windows, chars={"wmt24pp": {s: [len(t) for t in ts] for s, ts in texts.items()}}, groups={}, checks={})
    (OUT / "ids").mkdir(parents=True, exist_ok=True)
    bos = {**{g: v[0] for g, v in GROUPS.items()}, **{g: v[0] for g, v in SUPPORT.items()}}
    known = {}
    for p in ("2026-12-22_bits", "2026-12-22_support"):
        known.update({g: v["tokenizer_json_sha256"] for g, v in json.loads((ROOT / "results" / p / "ids_meta.json").read_text())["groups"].items()})
    bodies = {}
    for spec, path in (x.split("=", 1) for x in a.tok):
        b = pathlib.Path(path).read_bytes()
        tok = Tokenizer.from_str(b.decode("utf-8"))
        check = spec.startswith("check:")
        g = spec.split(":")[1] if check else spec
        assert check or sha(b) == known[g], f"{g}: not the tokenizer of the other corpora"
        gm = dict(tokenizer_json_sha256=sha(b), bos=bos[g], files={})
        for s in texts:
            body, ok = build(tok, bos[g], texts[s])
            if check:
                assert body == bodies[g, s], (spec, s)
                continue
            assert ok == NW, f"decode not exact: {g} {s} {ok}"
            bodies[g, s] = body
            name = f"wmt24pp_{g}_{s}.ids"
            (OUT / "ids" / name).write_bytes(body)
            n = [len(r.split()) for r in body.decode().splitlines()]
            gm["files"][name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n))
        if check:
            meta["checks"][spec.split(":")[2]] = dict(group=g, tokenizer_json_sha256=sha(b), same_ids_all_files=True)
        else:
            meta["groups"][g] = gm
            print(g, {k.rsplit("_", 1)[1][:3]: v["tokens"] for k, v in gm["files"].items()})
    (OUT / "ids_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("domains", {d: sum(w["domain"] == d for w in windows) for d in ("news", "social", "speech", "literary")}, "skipped", skipped, "checks", list(meta["checks"]))


if __name__ == "__main__":
    main()
