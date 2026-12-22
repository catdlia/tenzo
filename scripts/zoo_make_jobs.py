#!/usr/bin/env python3
"""Build Kaggle job specs for the ZOO delayed sample (PLAN_ZOO.md).

    python3 scripts/zoo_make_jobs.py

One small model (SmolLM3) runs first alone; the remaining 12 active models are paired two per kernel on the two T4s.
All languages (level 1 EN/UK + level 2 DE/BG/PL/CS/TR/EL) are in one task, so weights are downloaded once.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JOBS = ROOT / "notebooks" / "kaggle_jobs"
REG = json.loads((ROOT / "results" / "2026-12-22_zoo" / "models.json").read_text(encoding="utf-8"))
IDS = json.loads((ROOT / "results" / "2026-12-22_zoo" / "ids_meta.json").read_text(encoding="utf-8"))
LLAMA_TAG = "v1.2.0"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
TEMPLATE = "notebooks/kaggle_zoo_run.py"
TEXTS_DS = "catdlia/tenzo-e13-texts"
BUILD = "catdlia/tenzo-realkv-build"
LANGS = ["eng_Latn", "ukr_Cyrl", "deu_Latn", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
MIN_FREE = {
    "smollm3-3b": 20, "qwen2-1.5b": 16, "bielik-1.5b-v3": 16, "qwen2-7b": 36,
    "falcon3-7b": 36, "granite-3.3-8b": 38, "salamandra-7b": 38, "ministral-3-8b": 40,
    "apertus-8b": 38, "prelude-9b": 40, "glm-4-9b": 42, "gemma-4-12b": 50, "phi-4-14b": 58,
}


def model_entry(slug: str, gpu: str, reg: dict | None = None, ids: dict | None = None,
                ids_prefix: str = "results/2026-12-22_zoo/ids", min_free_gb: int | None = None) -> dict:
    reg = REG if reg is None else reg
    ids = IDS if ids is None else ids
    rec = reg["models"][slug]
    im = ids["models"][slug]
    langs = []
    v1 = {}
    for code in LANGS:
        pl = im["per_lang"][code]
        path = f"{ids_prefix}/{pl['file']}"
        langs.append(dict(lang=pl["short"], ids=path, n_ctx=int(pl["n_ctx"])))
        v1[pl["short"]] = path
    m = dict(
        name=slug, repo=rec["hf_repo"], revision=rec["hf_revision"],
        bos=rec["bos"] if rec["bos"] is not None else -1,
        vocab_rows=rec["vocab_rows"], gpu=gpu,
        min_free_gb=min_free_gb if min_free_gb is not None else MIN_FREE.get(slug, 40), weights=["Q8_0"],
        expected_safetensors_sha256=rec.get("expected_safetensors_sha256") or {},
        ignore_patterns=rec.get("ignored_duplicate_files") or [],
        rotation_supported=bool(rec["rotation_supported"]),
        tasks=[dict(task="C_main8", grid="C", langs=langs)],
        v1_langs=v1,
    )
    return m


def job(slug: str, models: list[dict], timeout_s: int, parallel: bool, extra_config: dict | None = None) -> dict:
    cfg = dict(mode="cuda", llama_tag=LLAMA_TAG, llama_commit=LLAMA_COMMIT, models=models)
    if extra_config:
        cfg.update(extra_config)
    return dict(slug=slug, timeout_s=timeout_s, gpu=True, template=TEMPLATE,
                dataset_sources=[TEXTS_DS], kernel_sources=[BUILD], parallel=parallel, config=cfg)


def write(name: str, spec: dict) -> None:
    p = JOBS / name
    p.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", p.relative_to(ROOT))


def main() -> int:
    # first: one small model alone, with A3.1 n_ctx check (eng at 256 vs ell at 512 for SmolLM3 ids)
    sm = model_entry("smollm3-3b", "0")
    sm["nctx_check"] = dict(base_lang="eng", other_lang="ell")
    write("zoo_smollm3.json", job("tenzo-zoo-smollm3", [sm], timeout_s=14400, parallel=False))

    pairs = [
        ("zoo_pair1", "falcon3-7b", "granite-3.3-8b"),
        ("zoo_pair2", "salamandra-7b", "ministral-3-8b"),
        ("zoo_pair3", "apertus-8b", "prelude-9b"),
        ("zoo_pair4", "glm-4-9b", "gemma-4-12b"),
        ("zoo_pair5", "phi-4-14b", "qwen2-1.5b"),
        ("zoo_pair6", "qwen2-7b", "bielik-1.5b-v3"),
    ]
    for tag, a, b in pairs:
        slug = "tenzo-" + tag.replace("_", "-")
        write(f"{tag}.json", job(slug, [model_entry(a, "0"), model_entry(b, "1")],
                                 timeout_s=28800, parallel=True))
    # Gemma 4 12B re-run alone after fixing the multi-cache rotation log gate in pair4
    write("zoo_gemma4.json", job("tenzo-zoo-gemma4", [model_entry("gemma-4-12b", "0")],
                                 timeout_s=28800, parallel=False))
    # Phi-4 14B re-run alone over both T4s (split_mode=layer): n_ctx 768 OOMs on one T4
    phi = model_entry("phi-4-14b", "0,1")
    phi["split_mode"] = "layer"
    write("zoo_phi4.json", job("tenzo-zoo-phi4", [phi], timeout_s=28800, parallel=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
