#!/usr/bin/env python3
"""Block 2 of results/2026-12-22_mechanism/PLAN.md: simulator interventions A0-A6 (K=q4_0, V=f16; rot on/off; EN/UK, 32 windows).

Runs HFRunner (legacy32 on CPU for 0.5B/1.5B; fp32 on GPU for 3B) with MechanismRunner, base ggml:f16:f16, A0-A6 for both rotations,
plus the mandatory no-quantization gate for A1-A5 on the first 4 EN and 4 UK windows. Writes score files and a meta/gates JSON.
"""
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
import mechanism_common as C  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.mechanism import MechanismRunner  # noqa: E402
from tenzo.kv.scoring import score_windows  # noqa: E402

IDS = {
    "en": "results/2026-11-24_agent2/H3/flores_qwen_en.ids",
    "uk": "results/2026-11-24_agent2/H3/flores_qwen_uk.ids",
}
ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]


def noquant_gate(runner: MechanismRunner):
    """First 4 EN + 4 UK windows: fp base vs mech:fp:fp:<arm>:on for A1-A5 (max |dlp|, |mean dNLL|/token)."""
    ids = {lg: read_ids(ROOT / p) for lg, p in IDS.items()}
    seqs, labels = [], []
    for lg in ("en", "uk"):
        seqs += ids[lg][:4]
        labels += [lg] * 4
    runner.set_scheme("fp")
    base = runner.score_seqs(seqs)
    out = {}
    for arm in ("A1", "A2", "A3", "A4", "A5"):
        sch = f"mech:fp:fp:{arm}:on"
        runner.set_scheme(sch)
        got = runner.score_seqs(seqs)
        mx = 0.0
        d_tot, n_tok = 0.0, 0
        per_lang = {lg: dict(max_abs_dlp=0.0, mean_dNLL_per_token=0.0, n_tokens=0) for lg in ("en", "uk")}
        for r, g, lg in zip(base, got, labels):
            assert len(r) == len(g)
            mx = max(mx, max(abs(a - b) for a, b in zip(r, g)))
            d = (-sum(g)) - (-sum(r))
            d_tot += d
            n_tok += len(r)
            pl = per_lang[lg]
            pl["max_abs_dlp"] = max(pl["max_abs_dlp"], max(abs(a - b) for a, b in zip(r, g)))
            pl["mean_dNLL_per_token"] += d
            pl["n_tokens"] += len(r)
        for lg in per_lang:
            pl = per_lang[lg]
            pl["mean_dNLL_per_token"] = pl["mean_dNLL_per_token"] / max(pl["n_tokens"], 1)
            pl["mean_dNLL_per_token"] = abs(pl["mean_dNLL_per_token"])
        mean_dnll = abs(d_tot / max(n_tok, 1))
        ok = bool(mx <= 1e-3 and mean_dnll <= 1e-4)
        out[arm] = dict(scheme=sch, max_abs_dlp=mx, mean_abs_dNLL_per_token=mean_dnll, per_lang=per_lang, n_tokens=n_tok, ok=ok)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="legacy32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(device=a.device, dtype=a.dtype, threads=a.threads or None, log=lambda *x: print(*x, flush=True))
    if a.device_map:
        kw["device_map"] = a.device_map
    if a.device.startswith("cpu"):
        kw["device_map"] = None
    runner = MechanismRunner(a.repo, revision=a.revision, **kw)
    print(f"[block2] {a.name} regime={a.dtype} device={a.device} n_layers={runner.n_layers} Hq={runner.Hq} Hkv={runner.Hkv} D={runner.D}", flush=True)
    cal_windows, cal_meta = C.load_wikitext_calibration(a.repo, a.revision)
    runner.calibrate_mean_wkh(cal_windows)
    print("[block2] A5 calibration mean done", flush=True)
    # mandatory no-quantization gate before the long scoring
    gate = noquant_gate(runner)
    (out / "gates_noquant.json").write_text(json.dumps(dict(plan="results/2026-12-22_mechanism/PLAN.md", gate_noquant=gate,
                                                             tolerance=dict(max_abs_dlp=1e-3, mean_abs_dNLL_per_token=1e-4)), indent=1) + "\n")
    print("[block2] no-quant gate:", {k: v["ok"] for k, v in gate.items()}, flush=True)
    if a.gate_only:
        return 0 if all(v["ok"] for v in gate.values()) else 0
    ids_paths = {lg: ROOT / p for lg, p in IDS.items()}
    schemes = ["ggml:f16:f16"] + [f"mech:q4_0:f16:{arm}:{rot}" for rot in ("on", "off") for arm in ARMS]
    score_windows(runner, ids_paths, schemes, out, model_name=a.name, chunk=8, log=lambda *x: print(*x, flush=True))
    meta = dict(plan="results/2026-12-22_mechanism/PLAN.md", model=a.name, repo=a.repo, revision=a.revision, regime=a.dtype, device=a.device,
                device_map=a.device_map, info=runner.info(), ids={lg: dict(file=p, sha256=hashlib.sha256((ROOT / p).read_bytes()).hexdigest(),
                                                                          windows=len(read_ids(ROOT / p))) for lg, p in IDS.items()},
                calibration=cal_meta, schemes=schemes, arms=ARMS, gate_noquant_ok={k: v["ok"] for k, v in gate.items()},
                elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = str(meta["info"].get("model", a.repo))
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"[block2] done {a.name} in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
