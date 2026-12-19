#!/usr/bin/env python3
"""Fetch public config/tokenizer metadata for the E13 registry into ~/tenzo-refs/hf-e13/<repo with / -> __>/.

No weight files are downloaded. Only metadata/configs/tokenizers; gated repositories that answer 401/403 must be
copied by hand from an existing local copy (EuroLLM-1.7B was copied from the T53 local checkpoint).
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import e13_registry as R  # noqa: E402

HUB = "https://huggingface.co"


def get(url: str) -> bytes:
    return urllib.request.urlopen(url, timeout=60).read()


def main() -> int:
    slugs = list(R.MODELS) + list(R.MEASURED_EXTRA)
    for slug in slugs:
        repo = R.MODELS[slug][0] if slug in R.MODELS else R.MEASURED_EXTRA[slug][0]
        d = R.HF_DIR / repo.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        need_tok = slug in R.MODELS
        missing = [f for f in (["config.json"] + (["tokenizer.json", "tokenizer_config.json"] if need_tok else []))
                   if not (d / f).exists()]
        apif = d / "api.json"
        if not apif.exists() or missing:
            try:
                info = json.loads(get(f"{HUB}/api/models/{repo}"))
                apif.write_text(json.dumps({k: info.get(k) for k in ("sha", "gated", "id", "lastModified")}
                                           | {"siblings_st": [s["rfilename"] for s in info.get("siblings", [])]}))
            except Exception as e:  # noqa: BLE001
                print(repo, "api failed", e)
        rev = "main"
        if apif.exists():
            rev = json.loads(apif.read_text()).get("sha") or "main"
        for f in missing:
            try:
                (d / f).write_bytes(get(f"{HUB}/{repo}/resolve/{rev}/{f}"))
                print(repo, f, "fetched @", rev[:12])
            except Exception as e:  # noqa: BLE001
                print(repo, f, "FAILED", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
