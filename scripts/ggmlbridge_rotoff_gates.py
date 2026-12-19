#!/usr/bin/env python3
"""T54 bridge, amendment B-A5 item 4: gates G1-G4 of the rotation-off GPU kernel `tenzo-ggmlbridge-rotoff-pair`.

Reads a downloaded kernel output (--kernel-out; contains kernel_meta.json, scores/, validation/ctrl_rot_on/) and the committed T53 data:

  G1  GGUF tensor signature (audit.tensor_signature_sha256) and the sizes of the safetensors files equal those of results/2026-12-19_realkv/kernel_meta_pair.json
  G2  the f16/f16 base of the new kernel against the committed T53 base: byte-identical per-window log-probabilities, or pooled NLL ratio in [0.999, 1.001]
      per language and max window |dNLL| <= 0.01 nat (per corpus)
  G3  the rotation-ON control (q4_0/q4_0, q4_0/f16, windows 0-1) against the same windows of the committed T53 files: the same criterion as G2
  G4  the logs: in every scored invocation every KV cache created shows the rotation off (`attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, n_rot_k = 0,
      n_rot_v = 0, no `rotation buffer`); in the control logs n_rot_k > 0 for the quantized K and a `rotation buffer` line is present.
      The plan wrote "the number of force-disabled lines equals the number of configurations of the invocation"; the numbers of lines are reported as they are
      (the engine may create more than one cache per configuration) and the check used is: #force-disabled == #n_rot_k == #n_rot_v >= #configurations.

    python scripts/ggmlbridge_rotoff_gates.py --kernel-out <dir> [--out results/2026-12-19_ggmlbridge/rotoff/gates.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

T53 = ROOT / "results" / "2026-12-19_realkv"
CORP = {"flores32": ("en", "uk"), "flores11": ("en", "bg")}
CTRL_CFGS = ("q4_0_q4_0", "q4_0_f16")


def lp(path, w):
    return M.read_scores(path)[w]


def compare(new, old, windows):
    """new, old: score files; per language pooled NLL ratio and max window |dNLL| over the windows; byte-identical per-window arrays"""
    a, b = M.read_scores(new), M.read_scores(old)
    ident = all(np.array_equal(a[w], b[w]) for w in windows)
    na = np.array([-a[w].sum() for w in windows])
    nb = np.array([-b[w].sum() for w in windows])
    return dict(byte_identical=bool(ident), pooled_ratio=float(na.sum() / nb.sum()), max_window_abs_dnll=float(np.abs(na - nb).max()), windows=len(windows),
                ok=bool(ident or (0.999 <= na.sum() / nb.sum() <= 1.001 and np.abs(na - nb).max() <= 0.01)))


def log_counts(text):
    return dict(force_disabled=len(re.findall(r"attention rotation force disabled \(LLAMA_ATTN_ROT_DISABLE\)", text)),
                n_rot_k_lines=len(re.findall(r"n_rot_k = \d+", text)), n_rot_v_lines=len(re.findall(r"n_rot_v = \d+", text)),
                n_rot_k_values=sorted({int(x) for x in re.findall(r"n_rot_k = (\d+)", text)}), n_rot_v_values=sorted({int(x) for x in re.findall(r"n_rot_v = (\d+)", text)}),
                rotation_buffer=len(re.findall(r"rotation buffer", text)), configurations=len(re.findall(r"\[llamacpp_score\] \S+ graph_splits", text)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-out", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/2026-12-19_ggmlbridge/rotoff/gates.json"))
    a = ap.parse_args()
    K = pathlib.Path(a.kernel_out)
    new = json.loads((K / "kernel_meta.json").read_text())["results"]
    old = json.loads((T53 / "kernel_meta_pair.json").read_text())["results"]
    res = {}
    for model in ("gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0", "qwen2.5-7b"):
        r = {}
        # G1
        n, o = new[model], old[model]
        r["G1"] = dict(signature_equal=n["audit"]["tensor_signature_sha256"] == o["audit"]["tensor_signature_sha256"], types_equal=n["audit"]["types"] == o["audit"]["types"],
                       n_tensors_equal=n["audit"]["n_tensors"] == o["audit"]["n_tensors"], safetensors_sizes_equal=n["files"] == o["files"], gguf_bytes_equal=n.get("gguf_bytes") == o.get("gguf_bytes"),
                       signature=n["audit"]["tensor_signature_sha256"], gguf_sha256=n.get("gguf_sha256"), hf_sha=n.get("hf_sha"))
        r["G1"]["ok"] = bool(r["G1"]["signature_equal"] and r["G1"]["types_equal"] and r["G1"]["safetensors_sizes_equal"])
        corpora = [c for c in CORP if (K / "scores" / c / f"{model}.cuda.q8_0").exists()]
        # G2
        g2, g3, g4 = {}, {}, {}
        for c in corpora:
            d_new, d_old = K / "scores" / c / f"{model}.cuda.q8_0", T53 / "scores" / c / f"{model}.cuda.q8_0"
            g2[c] = {lg: compare(d_new / f"f16_f16_{lg}.txt", d_old / f"f16_f16_{lg}.txt", range(len(M.read_scores(d_old / f"f16_f16_{lg}.txt")))) for lg in CORP[c]}
            txt = (d_new / "run.log").read_text(errors="replace")
            cnt = log_counts(txt)
            cnt["ok"] = bool(cnt["force_disabled"] == cnt["n_rot_k_lines"] == cnt["n_rot_v_lines"] >= cnt["configurations"] and cnt["n_rot_k_values"] == [0] and cnt["n_rot_v_values"] == [0] and cnt["rotation_buffer"] == 0)
            cnt["literal_plan_count_equal"] = bool(cnt["force_disabled"] == cnt["configurations"])
            g4[c] = cnt
        # G3 (controls exist for corpus 0 only)
        dctrl = K / "validation" / "ctrl_rot_on"
        for c in corpora:
            d_c = dctrl / c / f"{model}.cuda.q8_0"
            if not d_c.exists():
                continue
            d_old = T53 / "scores" / c / f"{model}.cuda.q8_0"
            g3[c] = {f"{cfg} {lg}": compare(d_c / f"{cfg}_{lg}.txt", d_old / f"{cfg}_{lg}.txt", range(2)) for cfg in CTRL_CFGS for lg in CORP[c]}
            cc = log_counts((d_c / "run.log").read_text(errors="replace"))
            cc["ok"] = bool(any(v > 0 for v in cc["n_rot_k_values"]) and cc["rotation_buffer"] >= 1 and cc["force_disabled"] == 0)
            g4[c + " (control)"] = cc
        r["G2"] = dict(per_corpus=g2, ok=all(v["ok"] for cc in g2.values() for v in cc.values()))
        r["G3"] = dict(per_corpus=g3, ok=all(v["ok"] for cc in g3.values() for v in cc.values()) if g3 else None)
        r["G4"] = dict(per_invocation=g4, ok=all(v["ok"] for v in g4.values()))
        r["all_ok"] = bool(r["G1"]["ok"] and r["G2"]["ok"] and r["G3"]["ok"] and r["G4"]["ok"])
        r["kernel"] = dict(elapsed_s=n.get("elapsed_s"), convert_s=n.get("convert_s"), grid_s=n.get("grid_s"), gpu=n.get("gpu"))
        res[model] = r
    meta = json.loads((K / "kernel_meta.json").read_text())
    res["_kernel"] = dict(elapsed_s=meta.get("elapsed_s"), gpus=meta.get("gpus"))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for m, r in res.items():
        if m.startswith("_"):
            continue
        print(f"{m}: G1 {r['G1']['ok']}  G2 {r['G2']['ok']}  G3 {r['G3']['ok']}  G4 {r['G4']['ok']}  -> all {r['all_ok']}")
        for c, v in r["G4"]["per_invocation"].items():
            print(f"    G4 {c}: force_disabled {v['force_disabled']} n_rot_k lines {v['n_rot_k_lines']} n_rot_v lines {v['n_rot_v_lines']} configs {v['configurations']} n_rot_k {v['n_rot_k_values']} n_rot_v {v['n_rot_v_values']} buffers {v['rotation_buffer']} ok {v['ok']}")
        for c, d in r["G2"]["per_corpus"].items():
            print(f"    G2 {c}: " + "; ".join(f"{lg} identical={x['byte_identical']} ratio={x['pooled_ratio']:.6f} max|d|={x['max_window_abs_dnll']:.4g}" for lg, x in d.items()))
        for c, d in r["G3"]["per_corpus"].items():
            print(f"    G3 {c}: " + "; ".join(f"{k} id={x['byte_identical']} ratio={x['pooled_ratio']:.5f} max|d|={x['max_window_abs_dnll']:.3g}" for k, x in d.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
