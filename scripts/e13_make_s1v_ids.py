#!/usr/bin/env python3
"""E13 amendment A4: S1-V held-out NTREX-128 windows and token ids of every set-G tokenizer variant.

A4 (results/2026-12-20_e13/PLAN.md, coordinator, before any E13 rel row):
  * corpus: NTREX-128 (newstest2019), main languages of the plan (8 languages);
  * 32 windows: documents in DOCUMENT_IDS.tsv order, excluding the 24 documents already used in H4
    (results/2026-11-24-b_agent2/H4/ntrex_meta.json and ntrex_windows.csv);
  * a window is the first sentences of the document, the smallest number for which the English text has
    >= 850 characters; shorter documents are skipped; the same sentence numbers for all languages;
  * every sentence .strip()ped and joined by one space, BOS as in A1, no truncation;
  * ids for every model of set G x main languages; meta with document/sentence numbers, hashes, n_ctx.

Raw text is read from the NTREX-128 files outside the repository and is never written into the repository:
only token ids, counts, hunk metadata and sha256 hashes are committed. A text dump for V1 is written outside
git to ~/tenzo-refs/datasets/ntrex128/ntrex_s1v_windows_texts.json.

n_ctx follows the A1 rule by analogy and without truncation: the smallest multiple of 256 that holds the
longest window (including BOS) of that (model, language) pair.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import urllib.request

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import e13_make_ids as M  # noqa: E402
import e13_registry as R  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-20_e13" / "s1v"
IDS_DIR = OUT / "ids"
H4_META = ROOT / "results" / "2026-11-24-b_agent2" / "H4" / "ntrex_meta.json"
H4_WINDOWS = ROOT / "results" / "2026-11-24-b_agent2" / "H4" / "ntrex_windows.csv"
DATA_DIR = pathlib.Path.home() / "tenzo-refs" / "datasets" / "ntrex128"
TEXTS_OUT = DATA_DIR / "ntrex_s1v_windows_texts.json"

N_WINDOWS = 32
MIN_EN_CHARS = 850
BLOCK = 256
N_LINES = 1997

# FLORES language code -> NTREX-128 official file, and its predicate (source vs reference).
NTREX_FILES = {
    "eng_Latn": "newstest2019-src.eng.txt",
    "deu_Latn": "newstest2019-ref.deu.txt",
    "ukr_Cyrl": "newstest2019-ref.ukr.txt",
    "bul_Cyrl": "newstest2019-ref.bul.txt",
    "pol_Latn": "newstest2019-ref.pol.txt",
    "ces_Latn": "newstest2019-ref.ces.txt",
    "tur_Latn": "newstest2019-ref.tur.txt",
    "ell_Grek": "newstest2019-ref.ell.txt",
}

# Official MicrosoftTranslator/NTREX raw URLs (branch main), files under NTREX-128/.
BASE_URL = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main"

# sha256 of the official NTREX-128 files (eng/ukr also checked against H4 ntrex_meta.json below).
OFFICIAL_SHA = {
    "newstest2019-src.eng.txt": "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc",
    "newstest2019-ref.deu.txt": "259d7406a07b63e6b5b9c4a22fb76b85e2578a3fa0a4e541a50f4f7348e5c1b2",
    "newstest2019-ref.ukr.txt": "310112858e242ee930f53b2c00092b513dc7b4d2327ae6bb19e411a03c044db9",
    "newstest2019-ref.bul.txt": "9497942b166d7d98ad589b16ae9f8af26c093fcd100bcd59331a66f5dbf1b67a",
    "newstest2019-ref.pol.txt": "95fb2e4b00a41847015eebda8821d52eadb60479507e179e575e3c706e353b77",
    "newstest2019-ref.ces.txt": "2195d2ebf7e6ea69246681765cb1e274d9b4ba038d55ebd057d93eb60a8c5a93",
    "newstest2019-ref.tur.txt": "bd0c3978cb7d283ee5f8834d90a32fe2ffd0c71e4b133c677cff259d07a70ea9",
    "newstest2019-ref.ell.txt": "cd9c8eda1b54f4b504b33769db7e56e26ba9ae768a64e13e0eef02a9ee9867fc",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha16(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))[:16]


def ensure_data() -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted(set(NTREX_FILES.values()) | {"DOCUMENT_IDS.tsv"})
    shas = {}
    for name in names:
        p = DATA_DIR / name
        if not p.exists():
            url = f"{BASE_URL}/{'DOCUMENT_IDS.tsv' if name == 'DOCUMENT_IDS.tsv' else 'NTREX-128/' + name}"
            urllib.request.urlretrieve(url, p)
        h = sha256_bytes(p.read_bytes())
        if name in OFFICIAL_SHA:
            assert h == OFFICIAL_SHA[name], f"sha256 differs from official NTREX-128: {name}: {h}"
        shas[name] = h
    return shas


def load_ntrex(langs):
    lines = {}
    for code in langs:
        p = DATA_DIR / NTREX_FILES[code]
        lines[code] = p.read_text(encoding="utf-8").splitlines()
    assert {len(v) for v in lines.values()} == {N_LINES}, {c: len(v) for c, v in lines.items()}
    return lines


def join_window(lines, code, start, end):
    return " ".join(s.strip() for s in lines[code][start:end])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    IDS_DIR.mkdir(parents=True, exist_ok=True)
    shas = ensure_data()
    h4meta = json.loads(H4_META.read_text(encoding="utf-8"))
    # Four required documents of H4: meta source hashes and the 24 doc ids from meta and csv.
    for name in ("DOCUMENT_IDS.tsv", "newstest2019-src.eng.txt", "newstest2019-ref.ukr.txt"):
        assert shas[name] == h4meta["source_sha256"][name], (name, shas[name], h4meta["source_sha256"][name])
    used_meta = {w["doc_id"] for w in h4meta["windows"]}
    import csv
    with H4_WINDOWS.open(encoding="utf-8", newline="") as f:
        used_csv = {row["doc_id"] for row in csv.DictReader(f)}
    assert used_meta == used_csv and len(used_meta) == 24, (len(used_meta), len(used_csv), used_meta ^ used_csv)

    doc_lines = (DATA_DIR / "DOCUMENT_IDS.tsv").read_text(encoding="utf-8").splitlines()
    assert len(doc_lines) == N_LINES
    docs: dict[str, list[int]] = {}
    doc_order: list[str] = []
    for i, raw_did in enumerate(doc_lines):
        did = raw_did.split("\t")[0]
        if did not in docs:
            docs[did] = []
            doc_order.append(did)
        docs[did].append(i)

    en_lines_all = (DATA_DIR / NTREX_FILES["eng_Latn"]).read_text(encoding="utf-8").splitlines()
    assert len(en_lines_all) == N_LINES

    chosen = []
    skipped_short = []
    skipped_h4 = 0
    for order_idx, did in enumerate(doc_order):
        if did in used_meta:
            skipped_h4 += 1
            continue
        idxs = docs[did]
        found = None
        for k in range(1, len(idxs) + 1):
            text = " ".join(en_lines_all[i].strip() for i in idxs[:k])
            if len(text) >= MIN_EN_CHARS:
                found = (k, text)
                break
        if found is None:
            skipped_short.append(did)
            continue
        chosen.append((order_idx, did, idxs, found[0]))
        if len(chosen) == N_WINDOWS:
            break
    assert len(chosen) == N_WINDOWS, f"only {len(chosen)} NTREX windows of >= {MIN_EN_CHARS} EN chars"
    assert not ({c[1] for c in chosen} & used_meta), "window doc overlaps H4 docs"
    assert len({c[1] for c in chosen}) == N_WINDOWS

    langs = list(R.MAIN_LANGS)
    lines = load_ntrex(langs)

    # Build the 32 windows: same sentence numbers for every language.
    texts = {code: [] for code in langs}
    windows_meta = []
    for wid, (order_idx, did, idxs, k) in enumerate(chosen):
        used_idxs = idxs[:k]
        assert used_idxs == list(range(idxs[0], idxs[0] + k))
        en_text = " ".join(lines["eng_Latn"][i].strip() for i in used_idxs)
        assert len(en_text) >= MIN_EN_CHARS, (did, len(en_text))
        w = {
            "wid": wid,
            "doc_id": did,
            "doc_order_index": order_idx,
            "doc_total_sents": len(idxs),
            "line_start": used_idxs[0],
            "line_end": used_idxs[-1],
            "sent_start": 0,
            "sent_end": k,
            "sents_used": k,
            "is_full_doc": k == len(idxs),
            "en_chars": len(en_text),
            "langs": {},
        }
        for code in langs:
            t = join_window(lines, code, used_idxs[0], used_idxs[-1] + 1)
            texts[code].append(t)
            short = R.SHORT[code]
            w["langs"][short] = {
                "code": code,
                "chars": len(t),
                "bytes": len(t.encode("utf-8")),
                "sha256": sha256_bytes(t.encode("utf-8")),
                "sha256_16": sha16(t),
            }
        windows_meta.append(w)
    assert all(len(texts[c]) == N_WINDOWS for c in langs)

    # Text dump for V1 (outside the repository).
    TEXTS_OUT.write_text(
        json.dumps({
            "amendment": "A4",
            "dataset": "MicrosoftTranslator/NTREX NTREX-128 newstest2019",
            "languages": {c: R.SHORT[c] for c in langs},
            "windows": [
                {"wid": w["wid"], "doc_id": w["doc_id"], "sent_start": w["sent_start"],
                 "sent_end": w["sent_end"], "texts": {R.SHORT[c]: texts[c][w["wid"]] for c in langs}}
                for w in windows_meta
            ],
        }, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    # Set-G tokenizer groups/variants (same grouping and BOS policy as A1 / scripts/e13_make_ids.py).
    groups: dict[str, dict] = {}
    for slug in R.models_in("G"):
        repo, sets, grp, bos = R.MODELS[slug]
        d = R.repo_dir(slug)
        tj = d / "tokenizer.json"
        assert tj.exists(), f"missing tokenizer.json for {slug}: {tj}"
        h = sha256_bytes(tj.read_bytes())
        tc_path = d / "tokenizer_config.json"
        tc = json.loads(tc_path.read_text(encoding="utf-8")) if tc_path.exists() else {}
        g = groups.setdefault(grp, {"tokenizer_sha256": h, "tokenizer_path": tj, "models": {}, "variants": {}})
        assert g["tokenizer_sha256"] == h, f"tokenizer.json differs inside group {grp}: {slug}"
        var = M.bos_variant(grp, bos)
        g["models"][slug] = {
            "hf_repo": repo, "sets": sets, "bos": bos, "variant": var,
            "tokenizer_config_add_bos_token": tc.get("add_bos_token"),
            "tokenizer_config_bos_token": tc.get("bos_token"),
        }
        src = M.BOS_SOURCE["qwen3" if bos is None else "qwen2.5"] if grp == "qwen" else M.BOS_SOURCE[grp]
        v = g["variants"].setdefault(var, {"bos": bos, "models": [], "bos_source": src})
        v["models"].append(slug)
    for slug in R.models_in("G"):
        if slug.startswith("qwen3"):
            assert groups["qwen"]["models"][slug]["tokenizer_config_add_bos_token"] is False

    meta = {
        "amendment": "A4",
        "plan_commit": "8842de22abc7d238a9a4a1ffe8a433332d63bd1e",
        "plan_sha256": "3f8aea8b41b2939702abc57e1eb73649011730dac2e2286a39e124561ea325b4",
        "source_windows": "A4: documents in DOCUMENT_IDS.tsv order, excluding 24 H4 documents",
        "dataset": "MicrosoftTranslator/NTREX NTREX-128 (newstest2019)",
        "source_urls": {
            "DOCUMENT_IDS.tsv": f"{BASE_URL}/DOCUMENT_IDS.tsv",
            **{NTREX_FILES[c]: f"{BASE_URL}/NTREX-128/{NTREX_FILES[c]}" for c in langs},
        },
        "source_sha256": {
            "DOCUMENT_IDS.tsv": shas["DOCUMENT_IDS.tsv"],
            **{c: shas[NTREX_FILES[c]] for c in langs},
        },
        "source_content_sha256_match_h4": {
            "DOCUMENT_IDS.tsv": True,
            "eng_Latn": True,
            "ukr_Cyrl": True,
        },
        "languages": {c: R.SHORT[c] for c in langs},
        "n_windows": N_WINDOWS,
        "min_en_chars": MIN_EN_CHARS,
        "window_rule": "first sentences of the document, minimal k with >= 850 EN chars, .strip() each, one-space join; shorter docs skipped; same sentence numbers for all languages; no truncation",
        "block_multiple": BLOCK,
        "truncated": False,
        "h4_excluded_docs": sorted(used_meta),
        "h4_excluded_count": len(used_meta),
        "skipped_short_docs_before_last_window": skipped_short,
        "h4_docs_seen_before_last_window": skipped_h4,
        "doc_overlap_with_h4": 0,
        "windows": windows_meta,
        "groups": {},
        "models": {},
    }

    for grp, g in sorted(groups.items()):
        tok = Tokenizer.from_file(str(g["tokenizer_path"]))
        gm = {"tokenizer_json_sha256": g["tokenizer_sha256"], "models": g["models"], "variants": {}}
        for var, v in sorted(g["variants"].items()):
            bos = v["bos"]
            if len(g["variants"]) == 1:
                suffix = ""
            elif var == "nobos":
                suffix = "_nobos"
            else:
                suffix = "" if len(g["variants"]) == 2 and "nobos" in g["variants"] else f"_{M.bos_label(grp, bos)}"
            per_lang = {}
            for code in langs:
                short = R.SHORT[code]
                ids_rows, dec_ok, n_tok_text, n_chars = [], 0, 0, 0
                w_chars, w_tokens, w_tokens_with_bos = [], [], []
                for text in texts[code]:
                    enc = tok.encode(text, add_special_tokens=False).ids
                    full = ([int(bos)] if bos is not None else []) + list(enc)
                    ids_rows.append(" ".join(map(str, full)))
                    dec_ok += int(tok.decode(enc, skip_special_tokens=False) == text)
                    n_tok_text += len(enc)
                    w_chars.append(len(text))
                    w_tokens.append(len(enc))
                    w_tokens_with_bos.append(len(full))
                    n_chars += len(text)
                body = "\n".join(ids_rows) + "\n"
                raw = body.encode("utf-8")
                assert len(raw) < 5_000_000, (code, len(raw))
                fn = f"ntrex_s1v_{grp}_{short}.ids" if not suffix else f"ntrex_s1v_{grp}{suffix}_{short}.ids"
                (IDS_DIR / fn).write_text(body, encoding="utf-8")
                longest = max(w_tokens_with_bos)
                n_ctx = ((longest + BLOCK - 1) // BLOCK) * BLOCK
                per_lang[code] = {
                    "code": code, "short": short, "file": fn, "windows": N_WINDOWS,
                    "text_tokens": n_tok_text, "scored_tokens_incl_bos": sum(w_tokens_with_bos),
                    "max_text_tokens": max(w_tokens), "max_tokens_incl_bos": longest,
                    "chars": n_chars, "tokens_per_char": round(sum(w_tokens_with_bos) / n_chars, 6),
                    "hf_decode_exact": f"{dec_ok}/{N_WINDOWS}", "n_ctx": int(n_ctx),
                    "sha256": sha256_bytes(raw), "window_chars": w_chars, "window_tokens": w_tokens,
                    "window_tokens_with_bos": w_tokens_with_bos,
                }
            gm["variants"][var] = {
                "bos": bos, "bos_source": v["bos_source"], "models": v["models"],
                "file_suffix": suffix, "per_lang": per_lang,
            }
        meta["groups"][grp] = gm

    for slug in R.models_in("G"):
        repo, sets, grp, bos = R.MODELS[slug]
        var = M.bos_variant(grp, bos)
        v = meta["groups"][grp]["variants"][var]
        meta["models"][slug] = {
            "hf_repo": repo, "sets": sets, "group": grp, "bos": bos, "bos_variant": var,
            "bos_source": v["bos_source"],
            "ids_files": {code: pl["file"] for code, pl in v["per_lang"].items()},
            "n_ctx": {code: pl["n_ctx"] for code, pl in v["per_lang"].items()},
        }

    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_files = len(list(IDS_DIR.glob("ntrex_s1v_*.ids")))
    n_expected = sum(len(g["variants"]) for g in groups.values()) * len(langs)
    assert n_files == n_expected, (n_files, n_expected)
    print(f"wrote {n_files} S1-V ids files for {len(R.models_in('G'))} set-G models, {len(groups)} tokenizer groups, {len(langs)} languages; "
          f"{N_WINDOWS} windows; H4 doc overlap 0")
    for grp, gm in meta["groups"].items():
        for var, v in gm["variants"].items():
            ncs = {code: pl["n_ctx"] for code, pl in v["per_lang"].items()}
            print(f"  {grp:8} {var:6} bos={v['bos']} n_ctx={sorted(set(ncs.values()))} "
                  f"per-lang={ {c.split('_')[0]: n for c, n in ncs.items()} }")
            for code, pl in v["per_lang"].items():
                if pl["hf_decode_exact"] != f"{N_WINDOWS}/{N_WINDOWS}":
                    print(f"    decode not exact: {grp}/{var}/{code}: {pl['hf_decode_exact']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
