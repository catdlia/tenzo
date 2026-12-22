#!/usr/bin/env python3
"""Token ids of the bits study: FLORES-32 (E13 A1 windows) and NTREX S1-V windows, 8 languages, every tokenizer group.

    python -I scripts/bits_make_ids.py --tok GROUP_OR_CHECK=tokenizer.json ... --refs ~/tenzo-refs/datasets

Windows are not chosen here: FLORES ranges come from T53 flores_windows_meta.json, NTREX texts from the S1-V text dump, whose per-window sha256 are checked against
the committed s1v/meta.json. Existing committed ids (branch e13 / zoo) must be reproduced byte for byte; new groups use the same code. Raw text is never written.
Gates (V1): decode(encode(x)) == x on every window; reproduction of the committed files; `check:` tokenizers give the ids of their group.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import unicodedata

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/2026-12-22_bits/ids"
E13 = "origin/claude/2026-12-20-e13:results/2026-12-20_e13"
ZOO = "origin/agent2/2026-12-22-zoo:results/2026-12-22_zoo"
CODES = dict(eng="eng_Latn", ukr="ukr_Cyrl", deu="deu_Latn", pol="pol_Latn", ces="ces_Latn", bul="bul_Cyrl", tur="tur_Latn", ell="ell_Grek")
# group: (bos, committed FLORES stem, committed NTREX stem or None)
GROUPS = {
    "olmo2": (100257, f"{E13}/ids/flores32e13_olmo2", None),
    "eurollm": (1, f"{E13}/ids/flores32e13_eurollm", f"{E13}/s1v/ids/ntrex_s1v_eurollm"),
    "eurollm9": (1, None, None),  # the Instruct tokenizer has no prepended space: the first token of a window differs from the 1.7B group
    "qwen": (151643, f"{E13}/ids/flores32e13_qwen", f"{E13}/s1v/ids/ntrex_s1v_qwen"),
    "qwen_nobos": (None, f"{E13}/ids/flores32e13_qwen_nobos", f"{E13}/s1v/ids/ntrex_s1v_qwen_nobos"),
    "llama3": (128000, f"{E13}/ids/flores32e13_llama3", f"{E13}/s1v/ids/ntrex_s1v_llama3"),
    "gemma3": (2, f"{E13}/ids/flores32e13_gemma3", f"{E13}/s1v/ids/ntrex_s1v_gemma3"),
    "gemma2": (2, f"{E13}/ids/flores32e13_gemma2", None),
    "smollm3": (None, f"{ZOO}/ids/flores32zoo_smollm3-3b", None),
}


# second study (results/2026-12-22_support): only FLORES and NTREX; BOS as in the zoo study (Granite and Falcon3: none; others: config bos_token_id)
SUPPORT = {
    "granite": (None, f"{ZOO}/ids/flores32zoo_granite-3.3-8b", None),
    "phi4mini": (199999, None, None),
    "salamandra": (1, f"{ZOO}/ids/flores32zoo_salamandra-7b", None),
    "falcon3": (None, f"{ZOO}/ids/flores32zoo_falcon3-7b", None),
    "mistral": (1, None, None),
    "meltemi": (1, None, None),
    "krikri": (128000, None, None),
    "llama2": (1, None, None),
    "teuken": (1, None, None),
}


class SentencePiece:
    """Teuken-7B ships a sentencepiece model with NFKC normalization and no tokenizer.json: the decoded text is compared with NFKC(text)."""

    def __init__(self, raw):
        import sentencepiece
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=raw)

    def encode(self, t, add_special_tokens=False):
        import types
        return types.SimpleNamespace(ids=self.sp.encode(t))

    def decode(self, ids, skip_special_tokens=False):
        return self.sp.decode(ids)


def git_show(spec):
    return subprocess.run(["git", "-C", str(ROOT), "show", spec], check=True, capture_output=True).stdout


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(tok, bos, texts):
    rows, ok = [], 0
    for t in texts:
        e = tok.encode(t, add_special_tokens=False).ids
        ok += tok.decode(e, skip_special_tokens=False) == (unicodedata.normalize("NFKC", t) if isinstance(tok, SentencePiece) else t)
        rows.append(" ".join(map(str, ([bos] if bos is not None else []) + list(e))))
    return ("\n".join(rows) + "\n").encode(), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", nargs="+", required=True, help="GROUP=path, or check:GROUP:NAME=path")
    ap.add_argument("--refs", required=True)
    ap.add_argument("--set", choices=("bits", "support"), default="bits")
    a = ap.parse_args()
    groups, OUT = (GROUPS, globals()["OUT"]) if a.set == "bits" else (SUPPORT, ROOT / "results/2026-12-22_support/ids")
    refs = pathlib.Path(a.refs)

    m53 = json.loads((ROOT / "results/2026-11-24_agent2/H3/flores_windows_meta.json").read_text())
    texts = {"flores": {}, "ntrex": {}, "flores48": {}}
    for s, code in CODES.items():
        lines = (refs / "flores200" / f"{code}.devtest")
        texts["flores"][s] = lines.read_text(encoding="utf-8").splitlines() if lines.exists() else None
    missing = [s for s, v in texts["flores"].items() if v is None]
    if missing:
        import tarfile
        with tarfile.open(refs / "flores200" / "flores200_dataset.tar.gz") as tf:
            for m in tf.getmembers():
                for s in missing:
                    if m.name.endswith(f"/devtest/{CODES[s]}.devtest"):
                        texts["flores"][s] = tf.extractfile(m).read().decode("utf-8").splitlines()
    m48 = json.loads((ROOT / "results/2026-11-26_agent2/H2/flores11_meta.json").read_text())["windows"]
    for s in CODES:
        ls = texts["flores"][s]
        assert len(ls) == 1012, s
        if s in ("eng", "ukr"):
            texts["flores48"][s] = ["\n".join(x for x in ls[w["sent_start"]:w["sent_end"]]) for w in m48]
            for t, w in zip(texts["flores48"][s], m48, strict=True):
                assert sha(t.encode())[:16] == w["langs"][{"eng": "en", "ukr": "uk"}[s]]["sha256_16"], (s, w["wid"])
        texts["flores"][s] = [" ".join(x.strip() for x in ls[w["sent_start"]:w["sent_end"]]) for w in m53["windows"]]
    for i, w in enumerate(m53["windows"]):
        assert sha(texts["flores"]["eng"][i].encode())[:16] == w["en_sha256_16"] and sha(texts["flores"]["ukr"][i].encode())[:16] == w["uk_sha256_16"], i
    dump = json.loads((refs / "ntrex128" / "ntrex_s1v_windows_texts.json").read_text(encoding="utf-8"))
    s1v = json.loads(git_show(f"{E13}/s1v/meta.json"))
    for s in CODES:
        texts["ntrex"][s] = [w["texts"][s] for w in dump["windows"]]
        for t, w in zip(texts["ntrex"][s], s1v["windows"], strict=True):
            assert sha(t.encode()) == w["langs"][s]["sha256"], (s, w["wid"])

    meta = dict(source=dict(e13=E13, zoo=ZOO), words={c: {s: [len(t.split()) for t in ts] for s, ts in d.items()} for c, d in texts.items()}, groups={}, checks={}, chars={c: {s: [len(t) for t in ts] for s, ts in d.items()} for c, d in texts.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    toks = dict(x.split("=", 1) for x in a.tok)
    assert {k for k in toks if not k.startswith("check:")} == set(groups), "every group needs a tokenizer"
    bodies = {}
    for g, (bos, fstem, nstem) in groups.items():
        raw = pathlib.Path(toks[g]).read_bytes()
        tok = SentencePiece(raw) if toks[g].endswith(".model") else Tokenizer.from_str(raw.decode("utf-8"))
        if toks[g].endswith(".model"):
            meta["nfkc_changed_windows"] = {c: {s: sum(unicodedata.normalize("NFKC", t) != t for t in texts[c][s]) for s in texts[c]} for c in ("flores", "ntrex")}
        gm = meta["groups"][g] = dict(tokenizer_json_sha256=sha(raw), bos=bos, files={})
        for corpus, stem in (("flores", fstem), ("ntrex", nstem), ("flores48", None)):
            for s in texts[corpus] if a.set == "bits" or corpus != "flores48" else ():
                body, ok = build(tok, bos, texts[corpus][s])
                assert ok == len(texts[corpus][s]), f"decode not exact: {g} {corpus} {s} {ok}"
                if stem:
                    assert body == git_show(f"{stem}_{s}.ids"), f"committed ids not reproduced: {g} {corpus} {s}"
                name = f"{corpus}_{g}_{s}.ids"
                (OUT / name).write_bytes(body)
                bodies[g, corpus, s] = body
                if corpus == "flores48" and g == "eurollm":     # the only group of this study with committed ids of these windows
                    assert body == (ROOT / f"results/2026-11-26_agent2/H2/flores11_eurollm_{'en' if s == 'eng' else 'uk'}.ids").read_bytes(), s
                n = [len(r.split()) for r in body.decode().splitlines()]
                gm["files"][name] = dict(sha256=sha(body), tokens=sum(n), max_tokens=max(n), committed_before=bool(stem))
    for k, p in toks.items():
        if k.startswith("check:"):
            _, g, name = k.split(":")
            raw = pathlib.Path(p).read_bytes()
            tok = Tokenizer.from_str(raw.decode("utf-8"))
            for corpus in texts if a.set == "bits" else ("flores", "ntrex"):
                for s in texts[corpus]:
                    want = bodies[g, corpus, s] if g in groups else (ROOT / f"results/2026-12-22_bits/ids/{corpus}_{g}_{s}.ids").read_bytes()
                    assert build(tok, {**GROUPS, **SUPPORT}[g][0], texts[corpus][s])[0] == want, (name, corpus, s)
            meta["checks"][name] = dict(group=g, tokenizer_json_sha256=sha(raw), same_ids_all_files=True)
    (OUT.parent / "ids_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    for g, gm in meta["groups"].items():
        print(g, {k.split("_")[0] + "_" + k.rsplit("_", 1)[1][:3]: v["tokens"] for k, v in gm["files"].items()})
    print("checks", list(meta["checks"]))


if __name__ == "__main__":
    main()
