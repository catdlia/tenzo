#!/usr/bin/env python3
"""T54 bridge, amendment B-A5 item 5 (items 7-10): W1 for OLMo-2-1B, the third model; its gates (V1, V2-lite, determinism, G2, G4).

Arm H: simulator `ggml:K:V:hada` (regime fp32, Kaggle CPU) against the engine with its default rotation (laptop CPU, Q8_0).
Arm P: simulator plain `ggml:K:V` against the engine with LLAMA_ATTN_ROT_DISABLE=1.
Descriptive (not a verdict): the plain simulator against the engine's default rows (attempt 1 of the other two models).
Statistic, tolerances, cells and bootstrap are those of PLAN section 4 / B-A3 (imported from ggmlbridge_analyze.py, unchanged). One attempt.

    python scripts/ggmlbridge_olmo_w1.py [--out results/2026-12-19_ggmlbridge]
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
import ggmlbridge_analyze as A  # noqa: E402

BR = ROOT / "results" / "2026-12-19_ggmlbridge"
ON, OFF, DET = BR / "engine_olmo2/olmo-2-1b.cpu.q8_0", BR / "engine_olmo2/olmo-2-1b.cpu.q8_0.norot", BR / "engine_olmo2/olmo-2-1b.cpu.q8_0.det"
SIMD = BR / "sim/olmo-2-1b.cpu.fp32"
CFG5 = [("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0"), ("q8_0", "q8_0")]
NORM = ""  # OLMo-2 uses NEOX rope in the pin: no `norm` flag


def block(eng, hada):
    cells = [A.w1_cell(eng, SIMD, c, NORM, lg, hada) for c in A.W1_CFGS for lg in A.LANGS]
    complete = all(c is not None for c in cells)
    got = [c for c in cells if c]
    return dict(engine_set=str(eng.relative_to(ROOT)), sim_dir=str(SIMD.relative_to(ROOT)), complete=complete, cells=got,
                passes=(all(c["within"] for c in got) if complete else None), max_abs_delta=(max(abs(c["delta"]) for c in got) if got else None))


def prov():
    h = A.header(ON / "f16_f16_en.txt")
    eng = A.prov_header(h)
    meta = BR / "sim/kernel_meta_sim_olmo2.json"
    cpu = A._model_name(json.loads(meta.read_text()).get("cpu", "")) if meta.exists() else "kernel_meta_sim_olmo2.json missing"
    return dict(engine=eng, n_ctx_engine=h.get("n_ctx"), simulator=dict(engine="tenzo.kv HFRunner (fake-quantization)", backend="cpu", regime="fp32 (weights as stored, fp32 activations)", device="Kaggle CPU: " + cpu))


def gates():
    g = {}
    # V1
    p = BR / "validation/v1_olmo-2-1b_flores32.json"
    j = json.loads(p.read_text()) if p.exists() else None
    g["V1"] = dict(ok=bool(j and j["n_vocab_equals_hf_rows"] and j["detok_matches_hf_all"] and j["tokenize_matches_hf_all"]), file=str(p.relative_to(ROOT)) if j else None)
    # V2-lite: engine base against simulator base, windows 0-3 EN/UK, ratio in [0.99, 1.01]; PPL bounds on all 32 windows of the engine base
    v2 = {}
    for lg, (lo, hi) in (("en", (3, 150)), ("uk", (2, 500))):
        eb, sb = A.load(ON / f"f16_f16_{lg}.txt"), A.load(SIMD / f"{A.stem('ggml:f16:f16')}_{lg}.txt")
        if eb is None or sb is None:
            v2[lg] = dict(ok=None, note="missing")
            continue
        r = float(eb[1][:4].sum() / sb[1][:4].sum())
        ppl = float(np.exp(eb[1].sum() / eb[0].sum()))
        v2[lg] = dict(ratio_engine_over_sim_windows0_3=r, ratio_ok=bool(0.99 <= r <= 1.01), ppl_engine=ppl, ppl_bounds=[lo, hi], ppl_ok=bool(np.isfinite(ppl) and lo <= ppl <= hi),
                      all_finite=bool(np.isfinite(eb[1]).all() and np.isfinite(sb[1]).all()), ok=bool(0.99 <= r <= 1.01 and lo <= ppl <= hi))
    g["V2lite"] = dict(per_lang=v2, ok=(all(v["ok"] for v in v2.values()) if all(v["ok"] is not None for v in v2.values()) else None))
    # determinism (CPU: byte-identical) of f16/f16 and q4_0/q4_0 on windows 0-7
    det = {}
    for k, v in (("f16", "f16"), ("q4_0", "q4_0")):
        for lg in A.LANGS:
            a, b = A.M.read_scores(DET / f"{k}_{v}_{lg}.txt") if (DET / f"{k}_{v}_{lg}.txt").exists() else None, A.load(ON / f"{k}_{v}_{lg}.txt")
            if a is None or b is None:
                det[f"{k}/{v} {lg}"] = None
                continue
            det[f"{k}/{v} {lg}"] = bool(all(np.array_equal(a[w], b[3][w]) for w in range(8)))
    g["determinism"] = dict(per_cell=det, ok=(all(det.values()) if all(x is not None for x in det.values()) else None))
    # G2: base with rotation on against base with rotation off (no quantized cache: the rotation cannot act)
    g2 = {}
    for lg in A.LANGS:
        a, b = A.load(ON / f"f16_f16_{lg}.txt"), A.load(OFF / f"f16_f16_{lg}.txt")
        g2[lg] = None if a is None or b is None else dict(identical=all(np.array_equal(a[3][i], b[3][i]) for i in range(A.NW)), max_abs_dNLL=float(np.abs(a[1] - b[1]).max()))
    g["G2_base_on_vs_off"] = dict(per_lang=g2, ok=(all(v["identical"] for v in g2.values()) if all(v is not None for v in g2.values()) else None))
    # G4: the logs
    g4 = {}
    for name, d, off in (("on", ON, False), ("off", OFF, True)):
        log = d / "run.log"
        if not log.exists():
            g4[name] = dict(ok=None)
            continue
        t = log.read_text(errors="replace")
        # per configuration the engine prints n_rot_k / n_rot_v; the f16/f16 base has none (no quantized cache)
        nk = [int(x) for x in re.findall(r"n_rot_k = (\d+)", t)]
        nv = [int(x) for x in re.findall(r"n_rot_v = (\d+)", t)]
        dis = len(re.findall(r"attention rotation force disabled", t))
        nconf = len(re.findall(r"\[llamacpp_score\] \S+/\S+ graph_splits", t))
        g4[name] = dict(configs_scored=nconf, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)), force_disabled_lines=dis, count_k=len(nk), count_v=len(nv),
                        ok=(bool(nk) and all(x == 0 for x in nk + nv) and dis == nconf) if off else (any(x > 0 for x in nk) and dis == 0)) if nk else dict(ok=None, note="no n_rot lines")
    g["G4_logs"] = dict(g4)
    g["G4_logs"]["ok"] = bool(g4["on"].get("ok") and g4["off"].get("ok")) if all(k in g4 for k in ("on", "off")) else None
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BR))
    a = ap.parse_args()
    H, P, plain_on = block(ON, True), block(OFF, False), block(ON, False)
    res = dict(model="olmo-2-1b", n_attempts=1, tolerances=dict(TAU_SMALL=A.TAU_SMALL, TAU_LARGE=A.TAU_LARGE, TAU_SWITCH=A.TAU_SWITCH), provenance=prov(),
               armH=H, armP=P, descriptive_plain_sim_vs_engine_on=plain_on, gates=gates(),
               verdict=dict(armH_passes=H["passes"], armP_passes_reported=P["passes"], note="arm H decides (B-A3 item 4, unchanged); arm P is reported; one attempt"))
    out = pathlib.Path(a.out)
    (out / "w1_olmo2.json").write_text(json.dumps(res, indent=1, default=lambda o: None) + "\n")
    for nm, b in (("arm H", H), ("arm P", P), ("plain sim vs engine on (descriptive)", plain_on)):
        print(f"W1 olmo-2-1b {nm}: complete={b['complete']} passes={b['passes']} max|delta|={b['max_abs_delta']}")
        for c in b["cells"]:
            print(f"   {c['config']:9s} {c['lang']}  engine {c['rel_engine_pp']:+8.2f}  sim {c['rel_sim_pp']:+8.2f}  delta {c['delta']:+.4f} [{c['delta_ci'][0]:+.4f},{c['delta_ci'][1]:+.4f}]  tau {c['tau']}  {'ok' if c['within'] else 'OUT'}")
    print("gates:", json.dumps({k: v.get("ok") for k, v in res["gates"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
