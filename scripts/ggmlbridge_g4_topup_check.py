#!/usr/bin/env python3
"""G4 top-up check for the rotation-off kernel `tenzo-ggmlbridge-g4-topup` (T54 bridge, B-A5 item 4 / owner's item 5 of 21.12).

The original rotoff-pair logs lost the last three configurations (q8_0/q4_0, q4_0/q8_0, q5_1/q5_1) of the three Gemma-family models:
the log was capped before the fix. This kernel reruns exactly those three configurations x three models x both corpora with the same
rotation-off template (f16/f16 is not in the invocation; the control of two configurations with the rotation on, windows 0-1, is in the same kernel).

Rule fixed before these data are read (advisor, 21.12): for every (model, corpus, configuration, language) the new score file is compared with
the committed rotoff score file by the G2 criterion of B-A5 (byte-identical, or pooled NLL ratio in [0.999, 1.001] and max window |dNLL| <= 0.01 nat);
the log must show the rotation off for every KV cache created in the invocation (force-disabled lines == n_rot_k lines == n_rot_v lines >= configurations,
all n_rot_k / n_rot_v equal 0, no `rotation buffer` line), and the control log rotation on (n_rot_k > 0, rotation buffer present).
Match -> the committed rotoff rows stay, G4 is closed for these configurations. Any mismatch -> both numbers are written to the output JSON and the report,
the committed rows are NOT replaced, and the caveat of P4 (built from the committed rows) stays.

    python scripts/ggmlbridge_g4_topup_check.py --kernel-out <dir> [--out results/2026-12-19_ggmlbridge/rotoff/g4_topup_check.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

BR = ROOT / "results" / "2026-12-19_ggmlbridge"
MODELS = ("gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0")
CFGS = (("q8_0", "q4_0"), ("q4_0", "q8_0"), ("q5_1", "q5_1"))
CORP = {"flores32": ("en", "uk"), "flores11": ("en", "bg")}
CTRL_CFGS = (("q4_0", "q4_0"), ("q4_0", "f16"))


def compare(new, old):
    a, b = M.read_scores(new), M.read_scores(old)
    if not set(a) <= set(b):
        return dict(ok=False, error=f"window sets differ: {sorted(a)} vs {sorted(b)}")
    ws = sorted(a)  # the control run has windows 0-1 against the committed 32-window files: compare the scored windows
    ident = all(np.array_equal(a[w], b[w]) for w in ws)
    na = np.array([-a[w].sum() for w in ws])
    nb = np.array([-b[w].sum() for w in ws])
    r = float(na.sum() / nb.sum())
    mx = float(np.abs(na - nb).max())
    return dict(ok=bool(ident or (0.999 <= r <= 1.001 and mx <= 0.01)), byte_identical=bool(ident), pooled_ratio=r, max_window_abs_dnll=mx, windows=len(ws))


def log_counts(text):
    cfgs = sorted(set(__import__("re").findall(r"\[llamacpp_score\] (\S+/\S+) graph_splits", text)))
    return dict(force_disabled=len(__import__("re").findall(r"attention rotation force disabled \(LLAMA_ATTN_ROT_DISABLE\)", text)),
                n_rot_k_lines=len(__import__("re").findall(r"n_rot_k = \d+", text)), n_rot_v_lines=len(__import__("re").findall(r"n_rot_v = \d+", text)),
                n_rot_k_values=sorted({int(x) for x in __import__("re").findall(r"n_rot_k = (\d+)", text)}),
                n_rot_v_values=sorted({int(x) for x in __import__("re").findall(r"n_rot_v = (\d+)", text)}),
                rotation_buffer=len(__import__("re").findall(r"rotation buffer", text)),
                configurations=len(cfgs), configs=cfgs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel-out", required=True)
    ap.add_argument("--out", default=str(BR / "rotoff/g4_topup_check.json"))
    a = ap.parse_args()
    K = pathlib.Path(a.kernel_out)
    meta = json.loads((K / "kernel_meta.json").read_text())
    res = dict(meta_elapsed_s=meta.get("elapsed_s"), models={})
    all_ok = True
    for model in MODELS:
        m = {}
        g4, cmp_ = {}, {}
        for corpus, langs in CORP.items():
            new_d = K / "scores" / corpus / f"{model}.cuda.q8_0"
            old_d = BR / "rotoff/scores" / corpus / f"{model}.cuda.q8_0"
            txt = (new_d / "run.log").read_text(errors="replace")
            cnt = log_counts(txt)
            expected_cfgs = sorted(f"{k}/{v}" for k, v in CFGS)
            cnt["ok"] = bool(cnt["force_disabled"] == cnt["n_rot_k_lines"] == cnt["n_rot_v_lines"] >= cnt["configurations"]
                             and cnt["n_rot_k_values"] == [0] and cnt["n_rot_v_values"] == [0] and cnt["rotation_buffer"] == 0
                             and cnt["configs"] == expected_cfgs)
            g4[corpus] = cnt
            cmp_[corpus] = {}
            for k, v in CFGS:
                cfg = f"{k}_{v}"
                for lg in langs:
                    cmp_[corpus][f"{cfg} {lg}"] = compare(new_d / f"{cfg}_{lg}.txt", old_d / f"{cfg}_{lg}.txt")
        # control rotation on (first corpus only, as in the template)
        dctrl = K / "validation/ctrl_rot_on/flores32" / f"{model}.cuda.q8_0"
        cc = log_counts((dctrl / "run.log").read_text(errors="replace"))
        cc["ok"] = bool(any(v > 0 for v in cc["n_rot_k_values"]) and cc["rotation_buffer"] >= 1 and cc["force_disabled"] == 0
                        and sorted(cc["configs"]) == sorted(f"{k}/{v}" for k, v in CTRL_CFGS))
        cctrl = {}
        for k, v in CTRL_CFGS:
            cfg = f"{k}_{v}"
            for lg in ("en", "uk"):
                new = dctrl / f"{cfg}_{lg}.txt"
                old = ROOT / "results/2026-12-19_realkv/scores/flores32" / f"{model}.cuda.q8_0" / f"{cfg}_{lg}.txt"
                if new.exists() and old.exists():
                    cctrl[f"{cfg} {lg}"] = compare(new, old)
                else:
                    cctrl[f"{cfg} {lg}"] = dict(ok=False, note="missing")
        g4_ok = all(v["ok"] for v in g4.values()) and cc["ok"]
        cmp_ok = all(v["ok"] for d in cmp_.values() for v in d.values())
        cctrl_ok = all(v.get("ok") for v in cctrl.values())
        m = dict(G4_off=dict(per_corpus=g4, ok=bool(g4_ok)), scores_vs_committed=dict(per_corpus=cmp_, ok=bool(cmp_ok)),
                 G3_control_on=dict(log=cc, scores_vs_T53=cctrl, ok=bool(cctrl_ok)),
                 kernel=dict(elapsed_s=meta["results"].get(model, {}).get("elapsed_s"), convert_s=meta["results"].get(model, {}).get("convert_s"),
                             grid_s=meta["results"].get(model, {}).get("grid_s"), gguf_sha256=meta["results"].get(model, {}).get("gguf_sha256")))
        m["all_ok"] = bool(g4_ok and cmp_ok and cctrl_ok)
        all_ok &= m["all_ok"]
        res["models"][model] = m
    res["all_ok"] = bool(all_ok)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for model, m in res["models"].items():
        print(f"{model}: G4 {m['G4_off']['ok']}  scores==committed {m['scores_vs_committed']['ok']}  control {m['G3_control_on']['ok']}  -> {m['all_ok']}")
    print("all_ok", res["all_ok"])
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
