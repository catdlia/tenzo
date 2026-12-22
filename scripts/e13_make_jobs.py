#!/usr/bin/env python3
"""E13-GPU: build/update Kaggle job specs for the E13 survey blocks from results/2026-12-20_e13/survey_models.json.

Writes notebooks/kaggle_jobs/survey_e13_*.json. Revisions, shard hashes, BOS, vocab_rows come from survey_models.json;
language n_ctx from ids_meta.json. Gated models use the unsloth mirrors verified in survey_models.json.

    python3 scripts/e13_make_jobs.py --block m1|g_rest|hfref|s_main|ext_g|s_rest|jpn|all
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JOBS = ROOT / "notebooks" / "kaggle_jobs"
META = json.loads((ROOT / "results" / "2026-12-20_e13" / "ids_meta.json").read_text(encoding="utf-8"))
SM = json.loads((ROOT / "results" / "2026-12-20_e13" / "survey_models.json").read_text(encoding="utf-8"))
LLAMA_TAG = "v1.2.0"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
TEXTS_DS = "catdlia/tenzo-e13-texts"
EUROLLM_DS = "catdlia/tenzo-e13-eurollm"
BUILD = "catdlia/tenzo-e13-build"
MAIN = ["eng_Latn", "deu_Latn", "ukr_Cyrl", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
EXT = ["fra_Latn", "kaz_Cyrl", "fin_Latn", "kat_Geor", "arb_Arab", "hin_Deva", "zho_Hans"]
JPN = ["jpn_Jpan"]
SET_G = ["qwen2.5-1.5b", "qwen3-1.7b-base", "llama-3.2-3b", "gemma-3-4b-pt", "eurollm-1.7b", "llama-3.1-8b"]
SET_S_EXTRA = ["qwen3-0.6b-base", "qwen3-4b-base", "llama-3.2-1b", "gemma-3-1b-pt", "olmo-2-0425-1b", "smollm2-1.7b"]


def lang_entries(slug: str, codes: list[str]) -> list[dict]:
    info = META["models"][slug]
    per = META["groups"][info["group"]]["variants"][info["bos_variant"]]["per_lang"]
    return [dict(lang=per[c]["short"], ids=f"results/2026-12-20_e13/ids/{per[c]['file']}",
                 n_ctx=int(per[c]["n_ctx"])) for c in codes]


def v1_langs(slug: str) -> dict:
    return {code.split("_")[0]: f"results/2026-12-20_e13/ids/{fn}"
            for code, fn in META["models"][slug]["ids_files"].items()}


def m(slug: str, tasks: list[tuple[str, str, list[str]]], gpu: str = "0", extra: dict | None = None) -> dict:
    sm = SM["models"][slug]
    meta = META["models"][slug]
    j = dict(name=slug, repo=sm["hf_repo"], revision=sm["hf_revision"], bos=sm["bos"] if sm["bos"] is not None else -1,
             vocab_rows=sm["vocab_rows"], gpu=gpu, min_free_gb={"qwen2.5-1.5b": 12, "qwen3-1.7b-base": 16,
             "llama-3.2-3b": 22, "gemma-3-4b-pt": 30, "eurollm-1.7b": 14, "llama-3.1-8b": 38,
             "qwen3-0.6b-base": 10, "qwen3-4b-base": 24, "llama-3.2-1b": 12, "gemma-3-1b-pt": 12,
             "olmo-2-0425-1b": 16, "smollm2-1.7b": 16}.get(slug, 16),
             weights=["Q8_0"],
             tasks=[dict(task=tn, grid=gr, langs=lang_entries(slug, codes)) for tn, gr, codes in tasks],
             v1_langs=v1_langs(slug))
    shards = sm.get("shards") or {}
    if shards:
        j["expected_safetensors_sha256"] = {fn: rec["sha256"] if isinstance(rec, dict) else rec for fn, rec in shards.items()}
    if slug == "gemma-3-1b-pt":
        # the unsloth mirror ships a stale model.safetensors.index.json pointing to two shards; the actual
        # weight file is the single model.safetensors (sha256 ee5250f6...), so the converter must not use the index.
        j["ignore_patterns"] = ["model.safetensors.index.json"]
    if slug == "eurollm-1.7b":
        j["local_model_dir"] = "/kaggle/input/tenzo-e13-eurollm"
        j["local_sha256"] = {
            "config.json": "dd8454cff5627edbbae0fb010a876ee9e61af0093d1aa3fd076908ecbbedd006",
            "generation_config.json": "596b24533e30077af73e4115712ef57ecbbbe2c80c1f4af91a6692ddff67c52a",
            "pytorch_model.bin": "bfe9be53d19031a71d013ded9939747ae8e0c5dd7f07b9173cfa25521d7a9bc8",
            "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
            "tokenizer_config.json": "51a9fb33d4a4352c1d127a62c3ffcd9db01f6fb1a8d0e4a8e739ada14978347a",
            "tokenizer.json": "a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982",
            "tokenizer.model": "42957aec88804838805b335da1bbcce9d116024a20c6c4b56757648b9e348254",
        }
    if extra:
        j.update(extra)
    return j


def job(slug: str, models: list[dict], timeout_s: int = 43200, parallel: bool = True,
        dataset_sources: list[str] | None = None, kernel_sources: list[str] | None = None,
        template: str = "notebooks/kaggle_e13_survey_run.py") -> dict:
    ds = [TEXTS_DS] if dataset_sources is None else list(dataset_sources)
    if any(m.get("local_model_dir") for m in models) and EUROLLM_DS not in ds:
        ds.append(EUROLLM_DS)
    return dict(slug=slug, timeout_s=timeout_s, gpu=True, template=template,
                dataset_sources=ds, kernel_sources=[BUILD] if kernel_sources is None else kernel_sources,
                parallel=parallel,
                config=dict(mode="cuda", llama_tag=LLAMA_TAG, llama_commit=LLAMA_COMMIT, models=models))


def write(name: str, spec: dict) -> None:
    p = JOBS / name
    p.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", p.relative_to(ROOT))


def make_m1() -> None:
    # keep the committed m1 spec structure, add all-language V1 map, min_free_gb and the A3.1 n_ctx check
    q = m("qwen2.5-1.5b", [("G_main", "G", MAIN)],
          extra=dict(nctx_check=dict(base_lang="eng", other_lang="ell")))
    write("survey_e13_m1_qwen15.json", job("tenzo-survey-e13-m1", [q], timeout_s=14400, parallel=False))


def make_g_rest() -> None:
    # two models per kernel on the two T4s of one kernel (one GPU kernel at a time)
    for name, slug, models in [
        ("survey_e13_m2_g2", "tenzo-survey-e13-m2", [("qwen3-1.7b-base", "0"), ("llama-3.2-3b", "1")]),
        ("survey_e13_m3_g2", "tenzo-survey-e13-m3", [("gemma-3-4b-pt", "0"), ("eurollm-1.7b", "1")]),
        ("survey_e13_m4_g2", "tenzo-survey-e13-m4", [("eurollm-1.7b", "0"), ("llama-3.1-8b", "1")]),
    ]:
        specs = [m(s, [("G_main", "G", MAIN)], gpu=g) for s, g in models]
        write(name + ".json", job(slug, specs, timeout_s=43200, parallel=len(specs) > 1))


def make_s_main() -> None:
    # task 4в: set S x EN + UK x grid C (six extra models); two models per kernel on 2 T4s
    pairs = [("qwen3-0.6b-base", "0", "llama-3.2-1b", "1"),
             ("qwen3-4b-base", "0", "smollm2-1.7b", "1"),
             ("gemma-3-1b-pt", "0", "olmo-2-0425-1b", "1")]
    for i, (a, ga, b, gb) in enumerate(pairs, start=1):
        specs = [m(a, [("C_en_uk", "C", ["eng_Latn", "ukr_Cyrl"])], gpu=ga),
                 m(b, [("C_en_uk", "C", ["eng_Latn", "ukr_Cyrl"])], gpu=gb)]
        write(f"survey_e13_s_enuk_{i}.json", job(f"tenzo-survey-e13-s-enuk-{i}", specs, timeout_s=28800, parallel=True))


def make_s_enuk_3b() -> None:
    # retry of gemma-3-1b-pt alone after s_enuk_3 failed in convert (stale index in the unsloth mirror);
    # olmo-2-0425-1b already completed in s_enuk_3.
    spec = m("gemma-3-1b-pt", [("C_en_uk", "C", ["eng_Latn", "ukr_Cyrl"])], gpu="0")
    write("survey_e13_s_enuk_3b.json", job("tenzo-survey-e13-s-enuk-3b", [spec], timeout_s=14400, parallel=False))


def make_ext_g() -> None:
    # task 4г: extended 7 languages x grid C on set G (two models per kernel)
    pairs = [("qwen2.5-1.5b", "qwen3-1.7b-base"),
             ("llama-3.2-3b", "gemma-3-4b-pt"),
             ("eurollm-1.7b", "llama-3.1-8b")]
    for i, (a, b) in enumerate(pairs, start=1):
        specs = [m(a, [("C_ext7", "C", EXT)], gpu="0"), m(b, [("C_ext7", "C", EXT)], gpu="1")]
        write(f"survey_e13_ext_g_{i}.json", job(f"tenzo-survey-e13-ext-g-{i}", specs, timeout_s=43200, parallel=True))


def make_s_rest() -> None:
    # task 4ґ: remaining main languages of set S (six extra models; EN/UK already in s_enuk)
    rest = ["deu_Latn", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
    pairs = [("qwen3-0.6b-base", "llama-3.2-1b"), ("qwen3-4b-base", "smollm2-1.7b"),
             ("gemma-3-1b-pt", "olmo-2-0425-1b")]
    for i, (a, b) in enumerate(pairs, start=1):
        specs = [m(a, [("C_main6", "C", rest)], gpu="0"), m(b, [("C_main6", "C", rest)], gpu="1")]
        write(f"survey_e13_s_rest_{i}.json", job(f"tenzo-survey-e13-s-rest-{i}", specs, timeout_s=28800, parallel=True))


def make_jpn() -> None:
    # task 4д: Japanese one-off grid C on the G models (two models per kernel)
    pairs = [("qwen2.5-1.5b", "qwen3-1.7b-base"), ("llama-3.2-3b", "gemma-3-4b-pt"), ("eurollm-1.7b", "llama-3.1-8b")]
    for i, (a, b) in enumerate(pairs, start=1):
        specs = [m(a, [("C_jpn", "C", JPN)], gpu="0"), m(b, [("C_jpn", "C", JPN)], gpu="1")]
        write(f"survey_e13_jpn_{i}.json", job(f"tenzo-survey-e13-jpn-{i}", specs, timeout_s=14400, parallel=True))


def make_hfref() -> None:
    # V2-lite HF references for all 12 models (CPU kernel, 0 GPU-quota): G in one, S in one
    sm = SM["models"]
    for fname, slug, models in [
        ("survey_e13_hfref_m1_g6.json", "tenzo-survey-e13-hfref-m1_g6", SET_G),
        ("survey_e13_hfref_m2_s6.json", "tenzo-survey-e13-hfref-m2_s6", SET_S_EXTRA),
    ]:
        specs = []
        for s in models:
            meta = META["models"][s]
            mm = sm[s]
            dtype = "fp32" if s == "olmo-2-0425-1b" else "legacy32"
            h = dict(name=s, repo=mm["hf_repo"], revision=mm["hf_revision"], dtype=dtype, schemes=["fp"],
                     max_windows=2, chunk=8,
                     ids={"eng": v1_langs(s)["eng"], "ukr": v1_langs(s)["ukr"]})
            if s == "eurollm-1.7b":
                h["local_model_dir"] = "/kaggle/input/tenzo-e13-eurollm"
                h["local_sha256"] = {
                    "config.json": "dd8454cff5627edbbae0fb010a876ee9e61af0093d1aa3fd076908ecbbedd006",
                    "generation_config.json": "596b24533e30077af73e4115712ef57ecbbbe2c80c1f4af91a6692ddff67c52a",
                    "pytorch_model.bin": "bfe9be53d19031a71d013ded9939747ae8e0c5dd7f07b9173cfa25521d7a9bc8",
                    "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
                    "tokenizer_config.json": "51a9fb33d4a4352c1d127a62c3ffcd9db01f6fb1a8d0e4a8e739ada14978347a",
                    "tokenizer.json": "a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982",
                    "tokenizer.model": "42957aec88804838805b335da1bbcce9d116024a20c6c4b56757648b9e348254",
                }
            specs.append(h)
        write(fname, dict(slug=slug, timeout_s=21600, gpu=False, template="notebooks/kaggle_e13_hfref.py",
                          dataset_sources=[EUROLLM_DS] if any(x.get("local_model_dir") for x in specs) else [],
                          kernel_sources=[], config=dict(models=specs)))


def make_eurollm_hfref() -> None:
    sm = SM["models"]["eurollm-1.7b"]
    h = dict(name="eurollm-1.7b", repo=sm["hf_repo"], revision=sm["hf_revision"], dtype="legacy32", schemes=["fp"],
             max_windows=2, chunk=8, ids={"eng": v1_langs("eurollm-1.7b")["eng"], "ukr": v1_langs("eurollm-1.7b")["ukr"]},
             local_model_dir="/kaggle/input/tenzo-e13-eurollm",
             local_sha256={
                 "config.json": "dd8454cff5627edbbae0fb010a876ee9e61af0093d1aa3fd076908ecbbedd006",
                 "generation_config.json": "596b24533e30077af73e4115712ef57ecbbbe2c80c1f4af91a6692ddff67c52a",
                 "pytorch_model.bin": "bfe9be53d19031a71d013ded9939747ae8e0c5dd7f07b9173cfa25521d7a9bc8",
                 "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
                 "tokenizer_config.json": "51a9fb33d4a4352c1d127a62c3ffcd9db01f6fb1a8d0e4a8e739ada14978347a",
                 "tokenizer.json": "a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982",
                 "tokenizer.model": "42957aec88804838805b335da1bbcce9d116024a20c6c4b56757648b9e348254",
             })
    write("survey_e13_hfref_eurollm.json", dict(
        slug="tenzo-survey-e13-hfref-eurollm", timeout_s=7200, gpu=False, template="notebooks/kaggle_e13_hfref.py",
        dataset_sources=[EUROLLM_DS], kernel_sources=[], config=dict(models=[h])))


def make_s1v() -> None:
    """S1-V (A4): NTREX matrix — the committed s1v config list per set-G model, all 8 main languages."""
    smeta = json.loads((ROOT / "results" / "2026-12-20_e13" / "s1v" / "meta.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "results" / "2026-12-20_e13" / "s1v" / "configs.json").read_text(encoding="utf-8"))
    codes = ["eng_Latn", "deu_Latn", "ukr_Cyrl", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
    pairs = [("qwen2.5-1.5b", "qwen3-1.7b-base"), ("llama-3.2-3b", "gemma-3-4b-pt"),
             ("eurollm-1.7b", "llama-3.1-8b")]
    for i, pair in enumerate(pairs, start=1):
        specs = []
        for gpu, slug in zip(("0", "1"), pair):
            mm = SM["models"][slug]
            info = smeta["models"][slug]
            per = smeta["groups"][info["group"]]["variants"][info["bos_variant"]]["per_lang"]
            lang_list = []
            v1 = {}
            for code in codes:
                pl = per[code]
                p = f"results/2026-12-20_e13/s1v/ids/{pl['file']}"
                lang_list.append(dict(lang=pl["short"], ids=p, n_ctx=int(pl["n_ctx"])))
                v1[pl["short"]] = p
            mcfg = cfg["models"][slug]
            conf = [dict(K=c["K"], V=c["V"], rot=c["rot"]) for c in mcfg["configs"]]
            j = dict(name=slug, repo=mm["hf_repo"], revision=mm["hf_revision"],
                     bos=info["bos"] if info["bos"] is not None else -1, vocab_rows=mm["vocab_rows"],
                     gpu=gpu, min_free_gb={"qwen2.5-1.5b": 12, "qwen3-1.7b-base": 16, "llama-3.2-3b": 22,
                     "gemma-3-4b-pt": 30, "eurollm-1.7b": 14, "llama-3.1-8b": 38}[slug],
                     weights=["Q8_0"], configs=conf, langs=lang_list, v1_langs=v1)
            if mm.get("shards"):
                j["expected_safetensors_sha256"] = {fn: (rec["sha256"] if isinstance(rec, dict) else rec)
                                                    for fn, rec in mm["shards"].items()}
            if slug == "eurollm-1.7b":
                j["local_model_dir"] = "/kaggle/input/tenzo-e13-eurollm"
                j["local_sha256"] = {
                    "config.json": "dd8454cff5627edbbae0fb010a876ee9e61af0093d1aa3fd076908ecbbedd006",
                    "generation_config.json": "596b24533e30077af73e4115712ef57ecbbbe2c80c1f4af91a6692ddff67c52a",
                    "pytorch_model.bin": "bfe9be53d19031a71d013ded9939747ae8e0c5dd7f07b9173cfa25521d7a9bc8",
                    "special_tokens_map.json": "6fa06efa2785e450051989a6f8fb4416b10149ded485ddd3f127a40734f5cfd0",
                    "tokenizer_config.json": "51a9fb33d4a4352c1d127a62c3ffcd9db01f6fb1a8d0e4a8e739ada14978347a",
                    "tokenizer.json": "a25fe2b15ebf63338f3a9bda8655ea6ffbb7eafe719fdd891f42a0e468aae982",
                    "tokenizer.model": "42957aec88804838805b335da1bbcce9d116024a20c6c4b56757648b9e348254",
                }
            specs.append(j)
        ds = [TEXTS_DS.replace("tenzo-e13-texts", "tenzo-e13-ntrex")]
        if any(m.get("local_model_dir") for m in specs):
            ds.append(EUROLLM_DS)
        write(f"survey_e13_s1v_{i}.json", dict(
            slug=f"tenzo-survey-e13-s1v-{i}", timeout_s=21600, gpu=True,
            template="notebooks/kaggle_e13_s1v_run.py", dataset_sources=ds, kernel_sources=[BUILD],
            parallel=True, config=dict(mode="cuda", llama_tag=LLAMA_TAG, llama_commit=LLAMA_COMMIT, models=specs)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="all", choices=["m1", "g_rest", "hfref", "s_main", "s_enuk_3b", "ext_g", "s_rest", "jpn", "s1v", "all"])
    a = ap.parse_args()
    JOBS.mkdir(parents=True, exist_ok=True)
    blocks = dict(m1=make_m1, g_rest=make_g_rest, hfref=make_hfref, s_main=make_s_main, s_enuk_3b=make_s_enuk_3b,
                  ext_g=make_ext_g, s_rest=make_s_rest, jpn=make_jpn, s1v=make_s1v)
    for k, fn in blocks.items():
        if a.block in ("all", k):
            fn()
    if a.block in ("all", "hfref"):
        make_eurollm_hfref()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
