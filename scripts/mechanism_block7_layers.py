#!/usr/bin/env python3
"""Block 7 task 2: single-layer K q4_0 for every layer, then q8_0 in the 1-3 worst layers of that language/model (16 windows)."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_block7_common as B7  # noqa: E402
import mechanism_common as C  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.mechanism import MechanismRunner  # noqa: E402
from tenzo.kv.scoring import score_windows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen3-1.7b", "apertus-8b"])
    ap.add_argument("--lang", required=True, choices=["en", "uk", "el"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="legacy32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--n-windows", type=int, default=16)
    ap.add_argument("--layer-start", type=int, default=0)
    ap.add_argument("--layer-end", type=int, default=None)
    ap.add_argument("--resume-dir", default="")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, a.threads))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.resume_dir:
        src = pathlib.Path(a.resume_dir)
        if not src.is_absolute():
            src = ROOT / src
        import shutil
        copied = 0
        for f in sorted(src.glob(f"*_{a.lang}.txt")):
            dst = out / f.name
            if not dst.exists():
                shutil.copy2(f, dst); copied += 1
        print(f"[b7-layers] resumed {copied} score files from {src}", flush=True)
    spec = B7.MODELS[a.model]
    ids_path = ROOT / f"results/2026-12-22_mechanism/block7/ids/{a.model}_{a.lang}.ids"
    assert ids_path.exists(), ids_path
    wins_all = read_ids(ids_path)
    assert len(wins_all) == 32 and a.n_windows <= 32
    kw = dict(device=a.device, dtype=a.dtype, threads=a.threads, revision=spec["rev"], log=lambda *x: print(*x, flush=True))
    if a.device_map:
        kw["device_map"] = a.device_map
    if a.device.startswith("cpu"):
        kw["device_map"] = None
    runner = MechanismRunner(spec["repo"], **kw)
    n_layers = runner.n_layers
    l_end = n_layers if a.layer_end is None else min(a.layer_end, n_layers)
    l_start = max(0, a.layer_start)
    layers_here = list(range(l_start, l_end))
    print(f"[b7-layers] {a.model} {a.lang} layers={n_layers} scoring L{l_start}..L{l_end - 1 if layers_here else l_start} dtype={a.dtype} device={a.device} n_windows={a.n_windows}", flush=True)
    base_schemes = ["ggml:f16:f16", "mech:q4_0:f16:A0:on"] + [f"mech:q4_0:f16:L{l}:on" for l in layers_here]
    score_windows(runner, {a.lang: ids_path}, base_schemes, out, model_name=a.model, chunk=a.chunk,
                  max_windows=a.n_windows, log=lambda *x: print(*x, flush=True))

    # all single-layer files must exist before ranking and scoring Q sets (supports split/resume kernels)
    have_all = all((out / f"mech_q4_0_f16_L{l}_on_{a.lang}.txt").exists() for l in range(n_layers))
    layer_rels, top3, q_schemes = [], None, []
    if have_all:
        b = C.read_scores(out / f"ggml_f16_f16_{a.lang}.txt")
        wids = sorted(b)
        assert wids == list(range(a.n_windows)), wids
        B = np.array([-b[w].sum() for w in wids])
        for l in range(n_layers):
            p = out / f"mech_q4_0_f16_L{l}_on_{a.lang}.txt"
            aa = C.read_scores(p)
            assert sorted(aa) == wids, p
            A = np.array([-aa[w].sum() for w in wids])
            rel = float(100.0 * (A - B).sum() / B.sum())
            layer_rels.append(dict(layer=l, rel=rel))
        ranked = sorted(layer_rels, key=lambda x: (-x["rel"], x["layer"]))
        top3 = [x["layer"] for x in ranked[:3]]
        sel = {
            "model": a.model, "lang": a.lang, "n_layers": n_layers, "n_windows": a.n_windows,
            "in_sample": True, "selection_rule": "largest point rel_L(L<l>) vs ggml:f16:f16 on the same 16 windows; ties smaller layer index",
            "layer_rels": layer_rels, "top3_layers": top3,
            "names": [f"Q{top3[0]}", f"Q{top3[0]}-{top3[1]}", f"Q{top3[0]}-{top3[1]}-{top3[2]}"],
        }
        (out / "selected_layers.json").write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8")
        q_schemes = ["mech:q4_0:f16:" + "Q" + "-".join(map(str, layers)) + ":on"
                     for layers in (top3[:1], top3[:2], top3[:3])]
        print("[b7-layers] top3", top3, "Q schemes", q_schemes, flush=True)
        score_windows(runner, {a.lang: ids_path}, q_schemes, out, model_name=a.model, chunk=a.chunk,
                      max_windows=a.n_windows, log=lambda *x: print(*x, flush=True))
    else:
        print("[b7-layers] partial run: not all L files present yet; skipping selection/Q", flush=True)
    meta = dict(plan="results/2026-12-22_mechanism/PLAN.md", block="7.2", model=a.model, repo=spec["repo"], revision=spec["rev"],
                lang=a.lang, regime=a.dtype, device=a.device, device_map=a.device_map, info=runner.info(),
                n_windows_scored=a.n_windows, ids_file=str(ids_path.relative_to(ROOT)),
                ids_sha256=B7.sha256_file(ids_path), ids_meta=json.loads((ids_path.parent / "ids_meta.json").read_text())[a.model]["ids"][a.lang],
                layers_scored_this_run=layers_here, complete_layers=have_all,
                schemes=base_schemes + q_schemes, selected_layers_top3=top3, selection_in_sample=True,
                layer_rels=layer_rels, elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = a.model
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[b7-layers] done {a.model} {a.lang} in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
