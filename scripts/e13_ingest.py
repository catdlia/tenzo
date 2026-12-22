#!/usr/bin/env python3
"""Ingest downloaded Kaggle outputs of E13 survey kernels into results/2026-12-20_e13_gpu.

    python scripts/e13_ingest.py survey --tag m1 --out /tmp/kaggle_out/e13_m1 --slug tenzo-survey-e13-m1
    python scripts/e13_ingest.py hfref --tag m1 --out /tmp/kaggle_out/e13_hfref_m1 --slug tenzo-survey-e13-hfref-m1_g6

Copies score files, validation JSONs, trimmed logs, kernel_meta_<tag>.json and merges a models/hfref + kernels ledger
into results/2026-12-20_e13_gpu/meta.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "2026-12-20_e13_gpu"


def load_meta(base: pathlib.Path = RUN) -> dict:
    p = base / "meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"models": {}, "hfref": {}, "kernels": []}


def save_meta(meta: dict, base: pathlib.Path = RUN) -> None:
    base.mkdir(parents=True, exist_ok=True)
    (base / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def copy_tree_merge(src: pathlib.Path, dst: pathlib.Path) -> int:
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src)
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["survey", "hfref"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--subdir", default="", help="ingest into a separate run subdirectory (e.g. s1v for NTREX rows)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    base = RUN / a.subdir if a.subdir else RUN
    base.mkdir(parents=True, exist_ok=True)
    meta = load_meta(base)
    km = json.loads((out / "kernel_meta.json").read_text(encoding="utf-8"))
    if a.kind == "survey":
        sdir = out / "scores" if (out / "scores").exists() else out / "survey" / "scores"
        n_scores = copy_tree_merge(sdir, base / "scores")
        vdir = out / "validation" if (out / "validation").exists() else out / "survey" / "validation"
        n_val = 0
        if vdir.exists():
            for p in sorted(vdir.glob("v1_*.json")):
                dst = base / "validation" / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                n_val += 1
            for p in sorted(vdir.glob("*_*.log")):
                dst = base / "validation" / p.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        shutil.copy2(out / "kernel_meta.json", base / f"kernel_meta_{a.tag}.json")
        for name, r in km.get("results", {}).items():
            w = r.get("weights", {}).get("Q8_0", {})
            prev = meta["models"].get(name, {})
            merged_tasks = dict(prev.get("tasks") or {})
            merged_tasks.update(r.get("tasks") or {})
            meta["models"][name] = dict(
                hf_repo=r.get("hf_repo"), hf_revision=r.get("hf_revision"), source=r.get("source"),
                hf_shards=r.get("hf_shards"), local_model_dir=r.get("local_model_dir"),
                tokenizer_json_sha256=r.get("tokenizer_json_sha256"),
                convert_f16_s=r.get("convert_f16_s"), f16_gguf_bytes=r.get("f16_gguf_bytes"),
                weights={"Q8_0": {k: w.get(k) for k in ("gguf_bytes", "gguf_sha256", "audit", "done")}},
                v1=r.get("v1") or prev.get("v1"), tasks=merged_tasks, det=r.get("det") or prev.get("det"),
                nctx_check=r.get("nctx_check") or prev.get("nctx_check"),
                elapsed_s=r.get("elapsed_s"), stopped=r.get("stopped"), error=r.get("error"),
            )
        kernel = dict(slug=a.slug, tag=a.tag, commit=(km.get("config") or {}).get("commit"),
                      elapsed_s=km.get("elapsed_s"),
                      gpu_session_hours=round(float(km.get("elapsed_s") or 0) / 3600.0, 4),
                      models=sorted(km.get("results", {})))
        meta["kernels"].append(kernel)
        if a.subdir:
            # keep the top-level E13 ledger/total in sync with separate run subdirectories (e.g. S1-V)
            top = load_meta(RUN)
            prev_tags = [k for k in top.get("kernels", []) if k.get("tag") == a.tag]
            prev_h = sum(float(k.get("gpu_session_hours") or 0) for k in prev_tags)
            top["kernels"] = [k for k in top.get("kernels", []) if k.get("tag") != a.tag] + [kernel]
            top["total_gpu_session_hours"] = round(
                float(top.get("total_gpu_session_hours") or 0) - prev_h + float(kernel["gpu_session_hours"] or 0), 4)
            save_meta(top)
        print(f"ingested {a.tag}: {n_scores} score files, {n_val} validation files, {len(km.get('results', {}))} models, "
              f"{kernel['gpu_session_hours']} GPU-h")
    else:
        n = 0
        hfdir = out / "hfref" if (out / "hfref").exists() else out / "sim"
        for d in sorted(p for p in hfdir.iterdir() if p.is_dir()):
            name = d.name.split(".cpu.")[0]
            dtype = d.name.split(".cpu.")[-1] if ".cpu." in d.name else None
            dst = RUN / "hfref" / name
            dst.mkdir(parents=True, exist_ok=True)
            if dtype is None:
                try:
                    dtype = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("info", {}).get("regime")
                except Exception:  # noqa: BLE001
                    dtype = None
            for fn in ("fp_eng.txt", "fp_ukr.txt", "meta.json", "run.log"):
                p = d / fn
                if p.exists():
                    shutil.copy2(p, dst / fn)
                    n += 1
            meta["hfref"][name] = dict(dtype=dtype, dir=str(dst.relative_to(ROOT)),
                                      kernel=a.slug, elapsed_s=km.get("results", {}).get(name, {}).get("seconds"),
                                      done=km.get("results", {}).get(name, {}).get("done"))
        shutil.copy2(out / "kernel_meta.json", RUN / f"kernel_meta_hfref_{a.tag}.json")
        meta["hfref"][name] = dict(dtype=dtype, dir=str(dst.relative_to(ROOT)),
                                  kernel=a.slug, elapsed_s=km.get("results", {}).get(name, {}).get("seconds"),
                                  done=km.get("results", {}).get(name, {}).get("done"))
        km_models = sorted(k for k, v in km.get("results", {}).items() if isinstance(v, dict) and v.get("done"))
        meta["kernels"].append(dict(slug=a.slug, tag=f"hfref_{a.tag}", commit=(km.get("config") or {}).get("commit"),
                                    elapsed_s=km.get("elapsed_s"), gpu_session_hours=0.0,
                                    models=km_models))
        print(f"ingested hfref {a.tag}: {n} files, {len(meta['hfref'])} models total")
    save_meta(meta, base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
