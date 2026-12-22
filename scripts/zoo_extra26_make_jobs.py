#!/usr/bin/env python3
"""Build Kaggle job specs for the extra26 batch prepared under PLAN_ZOO amendment Z-A1 (run from 26.12).

Six models with incomplete language lists in their cards: Granite-3.3-2B, Phi-4-mini, Aya-Expanse-8B,
Teuken-7B, Falcon-H1-7B, Mistral-Nemo-12B.  Eight ZOO languages (FLORES-32), grid C (f16/f16 + 5 quantized
pairs x rotation on/off, Q8_0 weights, llama.cpp pin 7b923e6).  No job is pushed here; the GPU pause until
26.12 is respected.
"""
from __future__ import annotations

import json
import pathlib

from zoo_make_jobs import LANGS, job, model_entry, write

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXTRA = ROOT / "results" / "2026-12-22_zoo" / "extra26"
REG = json.loads((EXTRA / "models.json").read_text(encoding="utf-8"))
IDS = json.loads((EXTRA / "ids_meta.json").read_text(encoding="utf-8"))
PREFIX = "results/2026-12-22_zoo/extra26/ids"


def entry(slug: str, gpu: str, min_free_gb: int) -> dict:
    m = model_entry(slug, gpu, reg=REG, ids=IDS, ids_prefix=PREFIX, min_free_gb=min_free_gb)
    # all six are single-task grid C over the eight ZOO languages; assert it explicitly before writing specs
    assert len(m["tasks"]) == 1 and m["tasks"][0]["grid"] == "C" and m["tasks"][0]["task"] == "C_main8"
    assert [x["lang"] for x in m["tasks"][0]["langs"]] == ["eng", "ukr", "deu", "bul", "pol", "ces", "tur", "ell"]
    assert len(m["v1_langs"]) == 8
    return m


def main() -> int:
    # pair 1: 2.5B + 3.8B fit comfortably on one T4 each
    write("zoo_extra26_pair1.json", job(
        "tenzo-zoo-extra26-pair1",
        [entry("granite-3.3-2b", "0", 24), entry("phi-4-mini", "1", 32)],
        timeout_s=28800, parallel=True))

    # pair 2: 8B + 7.5B fit on one T4 each (Q8_0 + KV for n_ctx <= 512)
    write("zoo_extra26_pair2.json", job(
        "tenzo-zoo-extra26-pair2",
        [entry("aya-expanse-8b", "0", 44), entry("teuken-7b", "1", 42)],
        timeout_s=28800, parallel=True))

    # pair 3? Falcon-H1-7B (hybrid attention+Mamba2) alone on one T4 first; its recurrent state is unusual.
    write("zoo_extra26_falcon.json", job(
        "tenzo-zoo-extra26-falcon",
        [entry("falcon-h1-7b", "0", 44)],
        timeout_s=28800, parallel=False))

    # Mistral-Nemo-12B Q8_0 (~13 GB) is too tight for one 15 GB T4 with n_ctx 512: split layers over both T4s
    nemo = entry("mistral-nemo-12b", "0,1", 58)
    nemo["split_mode"] = "layer"
    write("zoo_extra26_nemo.json", job(
        "tenzo-zoo-extra26-nemo", [nemo], timeout_s=28800, parallel=False))

    # CPU HF references for V2-lite (0 GPU quota): all except Mistral-Nemo-12B whose Mistral/Llama architecture
    # is already validated (and whose 12B legacy32 CPU reference would be tight on the Kaggle CPU RAM).
    # Granite/Phi-3 architectures are checked on the new model sizes/head_dim; Cohere and Falcon-H1 are new.
    hf_models = []
    for slug, threads in (("granite-3.3-2b", 4), ("phi-4-mini", 4), ("aya-expanse-8b", 4),
                          ("teuken-7b", 4), ("falcon-h1-7b", 4)):
        rec = REG["models"][slug]
        im = IDS["models"][slug]
        hf_models.append(dict(
            name=slug, repo=rec["hf_repo"], revision=rec["hf_revision"], dtype="legacy32",
            schemes=["fp"], max_windows=2, chunk=8, threads=threads,
            ids={s: f"{PREFIX}/{im['per_lang'][code]['file']}"
                 for s, code in (("eng", "eng_Latn"), ("ukr", "ukr_Cyrl"))},
        ))
    hf_job = dict(
        slug="tenzo-zoo-extra26-hfref", timeout_s=28800, gpu=False,
        template="notebooks/kaggle_zoo_hfref.py", dataset_sources=[], kernel_sources=[],
        config=dict(models=hf_models),
    )
    write("zoo_extra26_hfref.json", hf_job)
    assert LANGS == ["eng_Latn", "ukr_Cyrl", "deu_Latn", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
