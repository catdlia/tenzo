#!/usr/bin/env python3
"""Build 32-window FLORES ids for the ZOO model registry (results/2026-12-22_zoo/ids and ids_meta.json).

Windows, BOS policy, no-truncation and n_ctx follow E13 PLAN A1 (32 windows of T53, sentences .strip() joined by one
space, BOS per model from models.json, n_ctx = smallest multiple of 256 holding the longest window including BOS).
Only token ids and metadata are written to the repository; raw FLORES text stays outside.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tarfile

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-22_zoo"
REG = OUT / "models.json"
T53_META = ROOT / "results" / "2026-11-24_agent2" / "H3" / "flores_windows_meta.json"
TAR = pathlib.Path.home() / "tenzo-refs" / "datasets" / "flores200" / "flores200_dataset.tar.gz"
CACHE = pathlib.Path.home() / "tenzo-refs" / "hf-zoo"
LANG_CODES = ["eng_Latn", "ukr_Cyrl", "deu_Latn", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
SHORT = {c: c.split("_")[0] for c in LANG_CODES}
N_WINDOWS = 32
BLOCK = 256
KEEP = ["config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
        "tokenizer.model", "special_tokens_map.json", "tokenization_chatglm.py", "configuration_chatglm.py",
        "gptx_tokenizer.py", "tekken.json", "chat_template.jinja"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_tokenizer_files(rec: dict) -> pathlib.Path:
    d = CACHE / rec["hf_repo"].replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in d.iterdir() if p.is_file()}
    need = [fn for fn in KEEP if fn not in have]
    if need:
        j = requests.get(f"https://huggingface.co/api/models/{rec['hf_repo']}",
                         params={"blobs": True}, timeout=60).json()
        assert j.get("sha") == rec["hf_revision"], (rec["hf_repo"], j.get("sha"), rec["hf_revision"])
        names = {s["rfilename"] for s in j.get("siblings", [])}
        for fn in need:
            if fn not in names:
                continue
            r = requests.get(f"https://huggingface.co/{rec['hf_repo']}/resolve/{rec['hf_revision']}/{fn}",
                             timeout=120)
            if r.status_code == 200:
                (d / fn).write_bytes(r.content)
    return d


class Encoder:
    def __init__(self, rec: dict, workdir: pathlib.Path):
        self.rec = rec
        self.dir = workdir
        tj = workdir / "tokenizer.json"
        tm = workdir / "tokenizer.model"
        if tj.exists():
            from tokenizers import Tokenizer
            self.tok = Tokenizer.from_file(str(tj))
            self.file = "tokenizer.json"
            self.kind = "tokenizers.Tokenizer"

            def enc(text: str) -> list[int]:
                return list(self.tok.encode(text, add_special_tokens=False).ids)
            self.encode = enc
        else:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(str(workdir), trust_remote_code=True, local_files_only=True)
            self.file = "tokenizer.json" if tj.exists() else ("tokenizer.model" if tm.exists() else "unknown")
            self.kind = type(self.tok).__name__

            def enc(text: str) -> list[int]:
                return list(self.tok.encode(text, add_special_tokens=False))
            self.encode = enc
        self.sha256 = sha256_bytes((workdir / self.file).read_bytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", default="base,targeted", help="comma separated registry roles")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    reg = json.loads(REG.read_text(encoding="utf-8"))
    roles = set(a.roles.split(","))
    slugs = [s for s, r in reg["models"].items() if r["role"] in roles and r.get("active", True) or (r["role"] == "large" and "large" in roles)]
    # keep the registry order
    slugs = [s for s, r in reg["models"].items() if s in set(slugs)]

    meta53 = json.loads(T53_META.read_text(encoding="utf-8"))
    ranges = [(int(w["sent_start"]), int(w["sent_end"])) for w in meta53["windows"]]
    assert len(ranges) == N_WINDOWS
    arch_b = TAR.read_bytes()
    arch_sha = sha256_bytes(arch_b)
    assert arch_sha == meta53["archive_sha256"], (arch_sha, meta53["archive_sha256"])
    lines = {}
    with tarfile.open(TAR, "r:gz") as tf:
        for m in tf.getmembers():
            if "/devtest/" in m.name and m.name.endswith(".devtest"):
                code = m.name.split("/")[-1][:-len(".devtest")]
                if code in LANG_CODES:
                    lines[code] = tf.extractfile(m).read().decode("utf-8").splitlines()
    assert set(lines) == set(LANG_CODES), sorted(lines)
    for i, (s0, s1) in enumerate(ranges):
        en = " ".join(x.strip() for x in lines["eng_Latn"][s0:s1])
        uk = " ".join(x.strip() for x in lines["ukr_Cyrl"][s0:s1])
        assert hashlib.sha256(en.encode()).hexdigest()[:16] == meta53["windows"][i]["en_sha256_16"], i
        assert hashlib.sha256(uk.encode()).hexdigest()[:16] == meta53["windows"][i]["uk_sha256_16"], i

    # cross-check character counts against committed E13 ids_meta (same windows)
    e13 = json.loads((ROOT / "results" / "2026-12-20_e13" / "ids_meta.json").read_text(encoding="utf-8"))
    e13_chars = {r["short"]: r["window_chars"] for r in e13["groups"]["qwen"]["variants"]["151643"]["per_lang"].values()}

    ids_dir = out / "ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        plan="results/2026-12-22_zoo/PLAN_ZOO.md",
        source_windows="results/2026-11-24_agent2/H3/flores_windows_meta.json (same 32 FLORES-200 devtest windows as E13 A1)",
        archive_sha256=arch_sha, n_windows=N_WINDOWS, truncated=False, block_multiple=BLOCK,
        sentence_used=ranges[-1][1], window_ranges=ranges,
        level1=[SHORT[c] for c in ("eng_Latn", "ukr_Cyrl")],
        level2=[SHORT[c] for c in ("deu_Latn", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek")],
        languages={c: SHORT[c] for c in LANG_CODES},
        models={},
    )
    for slug in slugs:
        rec = reg["models"][slug]
        work = fetch_tokenizer_files(rec)
        enc = Encoder(rec, work)
        bos = rec["bos"]
        per_lang = {}
        for code in LANG_CODES:
            short = SHORT[code]
            texts = [" ".join(x.strip() for x in lines[code][s0:s1]) for s0, s1 in ranges]
            assert [len(t) for t in texts] == e13_chars[short], short
            rows, w_chars, w_tokens, w_tokens_bos = [], [], [], []
            for text in texts:
                ids = enc.encode(text)
                full = ([int(bos)] if bos is not None else []) + ids
                assert all(0 <= i < int(rec["vocab_rows"]) for i in full), (slug, short, max(full), rec["vocab_rows"])
                rows.append(" ".join(map(str, full)))
                w_chars.append(len(text))
                w_tokens.append(len(ids))
                w_tokens_bos.append(len(full))
            body = "\n".join(rows) + "\n"
            raw = body.encode("utf-8")
            assert len(raw) < 5_000_000, (slug, short, len(raw))
            fn = f"flores32zoo_{slug}_{short}.ids"
            (ids_dir / fn).write_text(body, encoding="utf-8")
            longest = max(w_tokens_bos)
            n_ctx = ((longest + BLOCK - 1) // BLOCK) * BLOCK
            per_lang[code] = dict(
                code=code, short=short, file=fn, windows=N_WINDOWS,
                text_tokens=sum(w_tokens), scored_tokens_incl_bos=sum(w_tokens_bos),
                max_text_tokens=max(w_tokens), max_tokens_incl_bos=longest,
                chars=sum(w_chars), n_ctx=int(n_ctx), sha256=sha256_bytes(raw),
                window_chars=w_chars, window_tokens=w_tokens, window_tokens_with_bos=w_tokens_bos,
            )
        meta["models"][slug] = dict(
            hf_repo=rec["hf_repo"], hf_revision=rec["hf_revision"], family=rec["family"], role=rec["role"],
            bos=bos, bos_source=rec["bos_source"], tokenizer_file=enc.file, tokenizer_kind=enc.kind,
            tokenizer_sha256=enc.sha256, per_lang=per_lang,
            ids_files={c: pl["file"] for c, pl in per_lang.items()},
            n_ctx={c: pl["n_ctx"] for c, pl in per_lang.items()},
        )
        ncs = sorted({pl["n_ctx"] for pl in per_lang.values()})
        print(f"{slug:24} tok={enc.file} sha={enc.sha256[:12]} bos={bos} n_ctx={ncs} "
              f"tokens={sum(pl['scored_tokens_incl_bos'] for pl in per_lang.values())}")

    (out / "ids_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(meta['models'])} models x {len(LANG_CODES)} langs; ids_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
