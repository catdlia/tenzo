#!/usr/bin/env python3
"""E13 amendment A1: the 32 FLORES-200 devtest windows of T53 for 16 languages and the token ids of every E13 tokenizer group.

A1 (results/2026-12-20_e13/PLAN.md, owner's decision, before any E13 rel data):
  * windows = the same 32 windows of T53: sentence ranges sent_start..sent_end of
    results/2026-11-24_agent2/H3/flores_windows_meta.json, every sentence .strip()ped and joined by one space;
    the same sentence ranges for every language;
  * BOS as in T53 (per-model convention; see BOS_SOURCE below);
  * windows are NOT truncated. n_ctx for every (model, language) pair = the smallest multiple of 256 that holds
    the longest window (including BOS); it is an extra CSV column after the section-6 columns;
  * ids built with truncation are rebuilt (replacing the previous greedy/truncated untracked files).

Raw text is read from the FLORES-200 archive outside the repository and is never written to the repository: only token ids,
counts and sha256 hashes are written. The archive sha256 and the EN/UK sentence hashes of T53 are checked; ids are checked
against the committed EN/UK ids of T53 / survey / realkv where they exist.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tarfile

from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import e13_registry as R  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-20_e13"
T53_META = ROOT / "results" / "2026-11-24_agent2" / "H3" / "flores_windows_meta.json"
TAR = pathlib.Path.home() / "tenzo-refs" / "datasets" / "flores200" / "flores200_dataset.tar.gz"
N_WINDOWS = 32
BLOCK = 256

# BOS policy sources (owner amendment A1: "BOS — як у T53"; models not in T53 follow the committed survey/realkv conventions).
BOS_SOURCE = {
    "qwen2.5": "T53 results/2026-11-24_agent2/H3/flores_windows_meta.json bos_ids.qwen=151643 (config.json bos_token_id)",
    "qwen3": "survey amendment A2 (agent2/2026-12-19-survey): tokenizer_config.json add_bos_token=false and no native bos_token "
             "on all three Qwen3-*-Base; config bos_token_id=151643 is <|endoftext|> and poisons (HF PPL EN 20.28->50.52); no BOS",
    "llama3": "survey ids/meta_llama3.json bos=128000 (same ids as T53 bitnet en/uk)",
    "gemma2": "results/2026-12-19_realkv/ids/meta_gemma-it.json bos=2",
    "gemma3": "survey ids/meta_gemma3.json bos=2",
    "eurollm": "T53 results/2026-11-24_agent2/H3/flores_windows_meta.json bos_ids.eurollm=1",
    "olmo2": "survey ids/meta_olmo2.json (and T54 B-A5) bos=100257",
    "smollm2": "results/2026-12-17_agent2/H4/flores_smollm2_meta.json bos_token_id=0",
}

# Committed EN/UK references: (group, variant) -> {lang: sha256 of the committed ids file}.
CONTROL_SHA = {
    ("qwen3", "nobos"): {
        "eng_Latn": "2944367c3ef12a3feed8ccffa6e95d9ba28f5643e7ccbe2704c603d97d398a84",
        "ukr_Cyrl": "3d1e6cdd2e8247cfdd9815446241ba5e44b28aa8c2f29f02ff0ea5f6e993970d",
    },
    ("qwen", "151643"): {
        "eng_Latn": "014b3ca6e4617b070a26e32ef70603b26d35cec3cc42a761342f3df34c820173",
        "ukr_Cyrl": "f311b59dc95576b04514df2db52e7b53b79a138a00aff4adc746b0dee0208aea",
    },
    ("llama3", "128000"): {
        "eng_Latn": "9579a8c76e1d24b6880f8f6c5a4feac239b87fbb9d62a2de0958ccbcc5df0303",
        "ukr_Cyrl": "caca8cfe866755b09e3f27c5b4e7669d87a1e198187cbdbadc9b13f340e9ede4",
    },
    ("gemma3", "2"): {
        "eng_Latn": "a6e001cfdf0970de8260cd5f1d6cdc2d0535c61ef24ecb14ead01a3e9d223f6f",
        "ukr_Cyrl": "24be1bd3062462806be7eb564c249ebffa375d5b3f0ae7e2270924928860dac8",
    },
    ("gemma2", "2"): {
        "eng_Latn": "42d34000518c2f3d272fc9200d31d3ec8c36b21921bb3724c06c920e3ad9e43f",
        "ukr_Cyrl": "2676434c26ac7ba144709020a9aa63ece6f45d188f071493c6f4093707400696",
    },
    ("eurollm", "1"): {
        "eng_Latn": "de7a14ea0e683f86e68238c558a2d29201f5036929ee17567cc031cd7c78d998",
        "ukr_Cyrl": "2c6f9e46d50a7fab69f0c77494023452784f4de91b4d7d1fa520788a444f3359",
    },
    ("olmo2", "100257"): {
        "eng_Latn": "fac3064025d7b018e0b8190d002b938056dc4cec50362abd3371f99763888f8e",
        "ukr_Cyrl": "429eb80a865186d03f86f2e7084337edef336efd43e0376d0a6977117981d42a",
    },
    ("smollm2", "0"): {
        "eng_Latn": "d4deff277ab3df3023f351aa102a126daf156a206d8fc0b61722e3d53ab3c3c9",
        "ukr_Cyrl": "ab505f7c4819bc50787e0bc534e1feccec9f3216362155b47cec1a034519aba7",
    },
}
CONTROL_WHERE = {
    ("qwen3", "nobos"): "survey results/2026-12-19_survey/ids/flores32_qwen3_nobos_{en,uk}.ids (sha256 of the committed branch files)",
    ("qwen", "151643"): "T53 results/2026-11-24_agent2/H3/flores_qwen_{en,uk}.ids",
    ("llama3", "128000"): "survey results/2026-12-19_survey/ids/flores32_llama3_{en,uk}.ids (sha equal to T53 bitnet ids)",
    ("gemma3", "2"): "survey results/2026-12-19_survey/ids/flores32_gemma3_{en,uk}.ids",
    ("gemma2", "2"): "T53/realkv results/2026-12-19_realkv/ids/flores32_gemma-it_{en,uk}.ids",
    ("eurollm", "1"): "T53 results/2026-11-24_agent2/H3/flores_eurollm_{en,uk}.ids",
    ("olmo2", "100257"): "survey results/2026-12-19_survey/ids/flores32_olmo2_{en,uk}.ids",
    ("smollm2", "0"): "results/2026-12-17_agent2/H4/flores_smollm2_{en,uk}.ids",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha16(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))[:16]


def load_flores(langs):
    lines, avail = {}, set()
    with tarfile.open(TAR, "r:gz") as tf:
        for m in tf.getmembers():
            if "/devtest/" in m.name and m.name.endswith(".devtest"):
                code = m.name.split("/")[-1][: -len(".devtest")]
                avail.add(code)
                if code in langs:
                    lines[code] = tf.extractfile(m).read().decode("utf-8").splitlines()
    missing = [c for c in langs if c not in lines]
    assert not missing, f"FLORES-200 codes absent from the archive: {missing}"
    assert {len(v) for v in lines.values()} == {1012}, {c: len(v) for c, v in lines.items()}
    return lines, len(avail)


def join_window(lines, code, start, end):
    return " ".join(s.strip() for s in lines[code][start:end])


def bos_variant(grp, bos) -> str:
    return "nobos" if bos is None else str(int(bos))


def bos_label(grp, bos) -> str:
    return "nobos" if bos is None else f"bos{bos}"


def main() -> int:
    meta53 = json.loads(T53_META.read_text(encoding="utf-8"))
    ranges = [(int(w["sent_start"]), int(w["sent_end"])) for w in meta53["windows"]]
    assert len(ranges) == N_WINDOWS
    assert all(b > a for a, b in ranges)
    assert all(ranges[i][1] == ranges[i + 1][0] for i in range(N_WINDOWS - 1))
    assert ranges[-1][1] == meta53["sentences_used"] == 209
    arch_sha = sha256_bytes(TAR.read_bytes())
    assert arch_sha == meta53["archive_sha256"], (arch_sha, meta53["archive_sha256"])
    lines, n_codes = load_flores(R.ALL_LANGS)

    # The window text is exactly the T53 one: compare the EN/UK sha256_16 of every window.
    for i, (a, b) in enumerate(ranges):
        assert sha16(join_window(lines, "eng_Latn", a, b)) == meta53["windows"][i]["en_sha256_16"], i
        assert sha16(join_window(lines, "ukr_Cyrl", a, b)) == meta53["windows"][i]["uk_sha256_16"], i

    groups: dict[str, dict] = {}
    for slug, (repo, sets, grp, bos) in R.MODELS.items():
        d = R.repo_dir(slug)
        tj = d / "tokenizer.json"
        assert tj.exists(), f"missing tokenizer.json for {slug}: {tj}"
        h = sha256_bytes(tj.read_bytes())
        tc = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8")) if (d / "tokenizer_config.json").exists() else {}
        g = groups.setdefault(grp, {"tokenizer_sha256": h, "tokenizer_path": tj, "models": {}, "variants": {}})
        assert g["tokenizer_sha256"] == h, f"tokenizer.json differs inside group {grp}: {slug} {h[:12]} vs {g['tokenizer_sha256'][:12]}"
        var = bos_variant(grp, bos)
        g["models"][slug] = {"hf_repo": repo, "sets": sets, "bos": bos, "variant": var,
                             "tokenizer_config_add_bos_token": tc.get("add_bos_token"),
                             "tokenizer_config_bos_token": tc.get("bos_token")}
        src = BOS_SOURCE["qwen3" if bos is None else "qwen2.5"] if grp == "qwen" else BOS_SOURCE[grp]
        v = g["variants"].setdefault(var, {"bos": bos, "models": [], "bos_source": src})
        v["models"].append(slug)
    # Qwen3 tokenizer_config must say add_bos_token=false (survey A2) for every Qwen3 model.
    for slug in R.MODELS:
        if slug.startswith("qwen3"):
            tc = groups["qwen"]["models"][slug]
            assert tc["tokenizer_config_add_bos_token"] is False, (slug, tc)

    ids_dir = OUT / "ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    meta = {"amendment": "A1", "plan_commit": "5763b847d2aeb3d90033a8feb567ebaeaec4ead2",
            "source_windows": "results/2026-11-24_agent2/H3/flores_windows_meta.json",
            "dataset": "facebook/flores200 devtest", "archive_sha256": arch_sha, "n_codes_in_archive": n_codes,
            "languages": {c: R.SHORT[c] for c in R.ALL_LANGS}, "n_windows": N_WINDOWS,
            "sentences_used": ranges[-1][1], "window_ranges": ranges,
            "block_multiple": BLOCK, "truncated": False, "controls": {}, "groups": {}, "models": {}}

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
                suffix = "" if len(g["variants"]) == 2 and "nobos" in g["variants"] else f"_{bos_label(grp, bos)}"
            per_lang = {}
            for code in R.ALL_LANGS:
                short = R.SHORT[code]
                texts = [join_window(lines, code, a, b) for a, b in ranges]
                ids_rows, dec_ok, n_tok_text, n_chars = [], 0, 0, 0
                w_chars, w_tokens, w_tokens_with_bos = [], [], []
                for text in texts:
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
                fn = f"flores32e13_{grp}_{short}.ids" if not suffix else f"flores32e13_{grp}{suffix}_{short}.ids"
                (ids_dir / fn).write_text(body, encoding="utf-8")
                longest = max(w_tokens_with_bos)
                n_ctx = ((longest + BLOCK - 1) // BLOCK) * BLOCK
                per_lang[code] = {
                    "code": code, "short": short, "file": fn, "windows": N_WINDOWS,
                    "text_tokens": n_tok_text, "scored_tokens_incl_bos": sum(w_tokens_with_bos),
                    "max_text_tokens": max(w_tokens), "max_tokens_incl_bos": longest,
                    "chars": n_chars, "tokens_per_char": round(sum(w_tokens_with_bos) / n_chars, 6),
                    "tokens_per_sentence": round(sum(w_tokens_with_bos) / ranges[-1][1], 6),
                    "hf_decode_exact": f"{dec_ok}/{N_WINDOWS}", "n_ctx": int(n_ctx),
                    "sha256": sha256_bytes(raw), "window_chars": w_chars, "window_tokens": w_tokens,
                    "window_tokens_with_bos": w_tokens_with_bos,
                }
                want = CONTROL_SHA.get((grp, var), {}).get(code)
                if want is not None:
                    if sha256_bytes(raw) != want:
                        raise AssertionError(f"control differs: {grp} {var} {code}: {sha256_bytes(raw)} vs {want}")
                    meta["controls"][f"{grp}/{var}/{short}"] = {
                        "sha256": want, "match": True, "where": CONTROL_WHERE[(grp, var)]}
            gm["variants"][var] = {"bos": bos, "bos_source": v["bos_source"], "models": v["models"],
                                   "file_suffix": suffix, "per_lang": per_lang}
        meta["groups"][grp] = gm

    for slug, (repo, sets, grp, bos) in R.MODELS.items():
        var = bos_variant(grp, bos)
        v = meta["groups"][grp]["variants"][var]
        meta["models"][slug] = {
            "hf_repo": repo, "sets": sets, "group": grp, "bos": bos, "bos_variant": var,
            "bos_source": v["bos_source"],
            "ids_files": {code: pl["file"] for code, pl in v["per_lang"].items()},
            "n_ctx": {code: pl["n_ctx"] for code, pl in v["per_lang"].items()},
        }

    (OUT / "ids_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_files = len(list(ids_dir.glob("flores32e13_*.ids")))
    n_expected = sum(len(g["variants"]) for g in groups.values()) * len(R.ALL_LANGS)
    assert n_files == n_expected, (n_files, n_expected)
    print(f"wrote {n_files} ids files for {len(R.MODELS)} models, {len(groups)} tokenizer groups; controls {len(meta['controls'])} passed")
    for grp, gm in meta["groups"].items():
        for var, v in gm["variants"].items():
            ncs = {code: pl["n_ctx"] for code, pl in v["per_lang"].items()}
            print(f"  {grp:8} {var:6} bos={v['bos']} n_ctx={sorted(set(ncs.values()))} "
                  f"per-lang={ {c.split('_')[0]: n for c, n in ncs.items()} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
