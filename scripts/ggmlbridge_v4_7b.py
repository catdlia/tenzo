#!/usr/bin/env python3
"""B0, V4 of Qwen2.5-7B (T53 PLAN amendment A6): reads the committed CPU-backend scores (validation/v4/qwen2.5-7b.cpu.q8_0, Kaggle CPU kernel, windows 0-3) and the committed CUDA
scores of the same windows, and writes results/2026-12-19_ggmlbridge/b0/b0_v4_7b.json + b0_v4_7b.md. Descriptive (pooled over 4 windows: no interval); the V4 gate itself
(f16/f16 ratio in [0.99, 1.01]) was evaluated in the kernel and is quoted from validation/v4_qwen2.5-7b.json."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

R = ROOT / "results/2026-12-19_realkv"
CPU, CUDA = R / "validation/v4/qwen2.5-7b.cpu.q8_0", R / "scores/flores32/qwen2.5-7b.cuda.q8_0"
WS = [0, 1, 2, 3]
CFGS = ["f16_f16", "q4_0_f16", "f16_q4_0", "q4_0_q4_0"]
LABEL = {"f16_f16": "f16/f16", "q4_0_f16": "q4_0/f16", "f16_q4_0": "f16/q4_0", "q4_0_q4_0": "q4_0/q4_0"}  # K/V


def nll(d, cfg, lg):
    sc = M.read_scores(d / f"{cfg}_{lg}.txt")
    assert all(w in sc for w in WS), (d, cfg, lg)
    return np.array([-sc[w].sum() for w in WS]), np.concatenate([sc[w] for w in WS])


def main():
    out = {"windows": WS, "cpu": str(CPU.relative_to(ROOT)), "cuda": str(CUDA.relative_to(ROOT)), "v4_gate": json.loads((R / "validation/v4_qwen2.5-7b.json").read_text())["passed"], "cells": {}}
    for cfg in CFGS:
        for lg in ("en", "uk"):
            (a, la), (b, lb) = nll(CPU, cfg, lg), nll(CUDA, cfg, lg)
            (a0, _), (b0, _) = nll(CPU, "f16_f16", lg), nll(CUDA, "f16_f16", lg)
            out["cells"][f"{cfg}_{lg}"] = dict(ratio_cpu_over_cuda=float(a.sum() / b.sum()), rel_cpu_pp=float(100 * (a.sum() / a0.sum() - 1)), rel_cuda_pp=float(100 * (b.sum() / b0.sum() - 1)),
                                               mean_abs_dlp=float(np.abs(la - lb).mean()), max_abs_dlp=float(np.abs(la - lb).max()), tokens=int(len(la)))
    for ref, name in (("hf_ref_a4", "legacy32"), ("hf_ref", "legacy")):
        for lg in ("en", "uk"):
            sc = M.read_scores(R / "validation" / ref / "qwen2.5-7b" / f"fp_{lg}.txt")
            h = np.array([-sc[w].sum() for w in WS])
            out["cells"][f"cpu_f16_over_{name}_{lg}"] = float(nll(CPU, "f16_f16", lg)[0].sum() / h.sum())
            out["cells"][f"cuda_f16_over_{name}_{lg}"] = float(nll(CUDA, "f16_f16", lg)[0].sum() / h.sum())
    d = ROOT / "results/2026-12-19_ggmlbridge/b0"
    (d / "b0_v4_7b.json").write_text(json.dumps(out, indent=1) + "\n")
    L = ["| cell (windows 0-3) | CPU/CUDA NLL ratio | rel CPU (pp) | rel CUDA (pp) | mean abs dlp | max abs dlp |", "|---|---|---|---|---|---|"]
    for cfg in CFGS:
        for lg in ("en", "uk"):
            c = out["cells"][f"{cfg}_{lg}"]
            L.append(f"| {LABEL[cfg]} {lg.upper()} | {c['ratio_cpu_over_cuda']:.5f} | {c['rel_cpu_pp']:+.2f} | {c['rel_cuda_pp']:+.2f} | {c['mean_abs_dlp']:.4f} | {c['max_abs_dlp']:.3f} |")
    L += ["", "| f16/f16 over HF reference | CPU EN | CPU UK | CUDA EN | CUDA UK |", "|---|---|---|---|---|"]
    for name in ("legacy32", "legacy"):
        L.append(f"| {name} | " + " | ".join(f"{out['cells'][f'{e}_f16_over_{name}_{lg}']:.5f}" for e in ('cpu', 'cuda') for lg in ('en', 'uk')) + " |")
    (d / "b0_v4_7b.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
