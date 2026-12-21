#!/usr/bin/env python3
"""Block 4 of results/2026-12-22_mechanism/PLAN.md: 8 E13 languages for Qwen2.5-0.5B/1.5B/3B, rot on, base + A0/A1/A6 on
q4_0/f16, q4_0/q4_0, q8_0/q8_0. A6 is identical to A0 for q8_0/q8_0 and is not re-run (noted in meta).
Order (fixed before data): base all 8 languages; for cfg q4_0/f16, q4_0/q4_0, q8_0/q8_0: A0 then A1 over all 8 languages; A6 last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.mechanism import MechanismRunner  # noqa: E402
from tenzo.kv.scoring import score_windows  # noqa: E402

LANGS = ["en", "de", "uk", "bg", "pl", "cs", "tr", "el"]
IDS = {
    "en": "results/2026-11-24_agent2/H3/flores_qwen_en.ids",
    "de": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_de.ids",
    "uk": "results/2026-11-24_agent2/H3/flores_qwen_uk.ids",
    "bg": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_bg.ids",
    "pl": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_pl.ids",
    "cs": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_cs.ids",
    "tr": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_tr.ids",
    "el": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_el.ids",
}
CFGS = [("q4_0", "f16"), ("q4_0", "q4_0"), ("q8_0", "q8_0")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device-map", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(device=a.device, dtype=a.dtype, threads=a.threads or None, revision=a.revision, log=lambda *x: print(*x, flush=True))
    if a.device_map:
        kw["device_map"] = a.device_map
    if a.device.startswith("cpu"):
        kw["device_map"] = None
    runner = MechanismRunner(a.repo, **kw)
    ids_p = {lg: ROOT / IDS[lg] for lg in LANGS}
    wins = {lg: read_ids(p) for lg, p in ids_p.items()}
    assert all(len(w) == 32 for w in wins.values())
    nctx = {lg: ((max(len(x) for x in wins[lg]) + 255) // 256) * 256 for lg in LANGS}
    print(f"[block4] {a.name} regime={a.dtype} device={a.device} nctx={nctx}", flush=True)
    seq = []
    seq.append(["ggml:f16:f16"])
    for k, v in CFGS:
        seq.append([f"mech:{k}:{v}:A0:on", f"mech:{k}:{v}:A1:on"])
    for k, v in CFGS:
        if (k, v) != ("q8_0", "q8_0"):
            seq.append([f"mech:{k}:{v}:A6:on"])
    for schemes in seq:
        score_windows(runner, ids_p, schemes, out, model_name=a.name, chunk=4, log=lambda *x: print(*x, flush=True))
    meta = dict(plan="results/2026-12-22_mechanism/PLAN.md", model=a.name, repo=a.repo, revision=a.revision, regime=a.dtype,
                device=a.device, device_map=a.device_map, info=runner.info(), langs=LANGS, configs=[list(c) for c in CFGS],
                arms=["A0", "A1", "A6"], A6_identity_for_q8_0_q8_0=True,
                n_ctx_A1={"worker": "simulator full attention over the untruncated window", "per_lang": nctx},
                ids={lg: dict(file=IDS[lg], sha256=hashlib.sha256((ROOT / IDS[lg]).read_bytes()).hexdigest(), windows=32,
                              n_tokens_sum=int(sum(len(x) - 1 for x in wins[lg]))) for lg in LANGS},
                scheme_order=[s for grp in seq for s in grp], elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = a.name
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"[block4] done {a.name} in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
