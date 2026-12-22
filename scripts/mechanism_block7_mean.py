#!/usr/bin/env python3
"""Block 7 task 3: subtract the calibrated mean pre-RoPE key (after QK-norm) before RoPE/quantization, restore after."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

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
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="legacy32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device-map", default=None)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--n-windows", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, a.threads))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec = B7.MODELS[a.model]
    kw = dict(device=a.device, dtype=a.dtype, threads=a.threads, revision=spec["rev"], log=lambda *x: print(*x, flush=True))
    if a.device_map:
        kw["device_map"] = a.device_map
    if a.device.startswith("cpu"):
        kw["device_map"] = None
    runner = MechanismRunner(spec["repo"], **kw)
    print(f"[b7-mean] {a.model} layers={runner.n_layers} dtype={a.dtype} device={a.device}", flush=True)
    cal_windows, cal_meta = C.load_wikitext_calibration(spec["repo"], spec["rev"])
    t_cal = time.time()
    means = runner.calibrate_mean_key(cal_windows)
    cal_seconds = round(time.time() - t_cal, 1)
    print(f"[b7-mean] calibrated mean key in {cal_seconds}s", flush=True)
    # save mean vectors (small) and norms
    vec = {str(li): [[float(x) for x in row] for row in means[li].reshape(runner.Hkv, runner.D)] for li in sorted(means)}
    (out / "mean_key_vectors.json").write_text(json.dumps(dict(model=a.model, Hkv=runner.Hkv, D=runner.D,
                                                                 calibration=cal_meta, c=vec), indent=1) + "\n")
    norms = {str(li): [float(means[li][h].norm()) for h in range(runner.Hkv)] for li in sorted(means)}
    ids_paths = {lg: ROOT / f"results/2026-12-22_mechanism/block7/ids/{a.model}_{lg}.ids" for lg in ("en", "uk", "el")}
    for lg, p in ids_paths.items():
        assert p.exists(), p
        assert len(read_ids(p)) == 32
    # no-quantization gate for M on first 4 EN + 4 UK windows
    gate_seqs = []
    for lg in ("en", "uk"):
        gate_seqs += read_ids(ids_paths[lg])[:4]
    runner.set_scheme("fp")
    base_lp = runner.score_seqs(gate_seqs)
    runner.set_scheme("mech:fp:fp:M:on")
    got_lp = runner.score_seqs(gate_seqs)
    mx = 0.0; d_tot = 0.0; n_tok = 0
    for r, g in zip(base_lp, got_lp):
        assert len(r) == len(g)
        mx = max(mx, max(abs(x - y) for x, y in zip(r, g)))
        d_tot += (-sum(g)) - (-sum(r)); n_tok += len(r)
    mean_d = abs(d_tot / max(n_tok, 1))
    gate = dict(scheme="mech:fp:fp:M:on", max_abs_dlp=float(mx), mean_abs_dNLL_per_token=float(mean_d), n_tokens=n_tok,
                ok=bool(mx <= 1e-3 and mean_d <= 1e-4), windows="first 4 EN + 4 UK")
    print("[b7-mean] no-quant gate", gate, flush=True)
    schemes = ["ggml:f16:f16", "mech:q4_0:f16:A0:on", "mech:q4_0:f16:M:on"]
    score_windows(runner, ids_paths, schemes, out, model_name=a.model, chunk=a.chunk, max_windows=a.n_windows,
                  log=lambda *x: print(*x, flush=True))
    meta = dict(plan="results/2026-12-22_mechanism/PLAN.md", block="7.3", model=a.model, repo=spec["repo"], revision=spec["rev"],
                regime=a.dtype, device=a.device, device_map=a.device_map, info=runner.info(),
                calibration=cal_meta, calibration_seconds=cal_seconds, mean_key_norms=norms,
                gate_noquant_M=gate, n_windows_scored=a.n_windows,
                ids={lg: dict(file=str(p.relative_to(ROOT)), sha256=B7.sha256_file(p), windows=32) for lg, p in ids_paths.items()},
                schemes=schemes, elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = a.model
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[b7-mean] done {a.model} in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
