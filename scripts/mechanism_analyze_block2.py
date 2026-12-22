#!/usr/bin/env python3
"""Block 2 analysis: rel/recovery with paired bootstrap, A0-vs-engine gate, G1-G3 verdicts."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402

MODELS = [("qwen2.5-0.5b", "legacy32"), ("qwen2.5-1.5b", "legacy32"), ("qwen2.5-3b", "fp32")]
ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
LANGS = ("en", "uk")
RELS = ("on", "off")
ENGINE_PATHS = {
    "qwen2.5-0.5b": ("results/2026-12-19_ggmlbridge/e13_s/qwen2.5-0.5b.cuda.q8_0/on/main7", "e13 T4 CUDA Q8_0"),
    "qwen2.5-1.5b": ("results/2026-12-19_realkv/scores/flores32/qwen2.5-1.5b.cpu.f16", "T53 Kaggle CPU F16"),
    "qwen2.5-3b": ("results/2026-12-19_ggmlbridge/e13_s/qwen2.5-3b.cuda.q8_0/on/main7", "e13 T4 CUDA Q8_0"),
}


def stem(s: str) -> str:
    return s.replace(":", "_").replace("+", "_")


def load_base_arm(d: pathlib.Path, arm: str, rot: str, lang: str):
    pb = d / f"ggml_f16_f16_{lang}.txt"
    pa = d / f"mech_q4_0_f16_{arm}_{rot}_{lang}.txt"
    if not (pb.exists() and pa.exists()):
        return None
    b, a = C.read_scores(pb), C.read_scores(pa)
    if sorted(b) != list(range(32)) or sorted(a) != list(range(32)):
        return None
    B = np.array([-b[w].sum() for w in range(32)])
    A = np.array([-a[w].sum() for w in range(32)])
    return B, A, int(sum(len(b[w]) - 1 for w in range(32)))


def rel_stats(B, A, idx):
    D = A - B
    rel = 100.0 * D.sum() / B.sum()
    rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
    return rel, rb


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/2026-12-22_mechanism")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    idx = np.random.default_rng(0).integers(0, 32, size=(10000, 32))
    rows = []
    stats = {}
    missing = []
    gates = dict(a0_engine={}, noquant={})
    for m, regime in MODELS:
        d = root / "block2/scores" / f"{m}.{regime}"
        meta_p = d / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        gates["noquant"][m] = json.loads((d / "gates_noquant.json").read_text()) if (d / "gates_noquant.json").exists() else None
        # A0 engine gate
        eng_dir, eng_note = ENGINE_PATHS[m]
        ep = ROOT / eng_dir if not pathlib.Path(eng_dir).is_absolute() else pathlib.Path(eng_dir)
        geng = {}
        for lg in LANGS:
            try:
                eb, ec = C.read_scores(ep / f"f16_f16_{lg}.txt"), C.read_scores(ep / f"q4_0_f16_{lg}.txt")
                rho_e = sum(-ec[w].sum() for w in range(32)) / sum(-eb[w].sum() for w in range(32))
                rel_e = 100.0 * (rho_e - 1.0)
                B0 = np.array([-C.read_scores(d / f"ggml_f16_f16_{lg}.txt")[w].sum() for w in range(32)])
                A0 = np.array([-C.read_scores(d / f"mech_q4_0_f16_A0_on_{lg}.txt")[w].sum() for w in range(32)])
                rho_s = A0.sum() / B0.sum()
                delta = math.log(rho_s / rho_e)
                tau = 0.02 if rel_e >= 10.0 else 0.005
                geng[lg] = dict(rel_engine_pp=rel_e, rho_engine=rho_e, rho_sim=rho_s, delta_ln_rho_sim_over_engine=delta, tau=tau, ok=bool(abs(delta) <= tau))
            except Exception as e:  # noqa: BLE001
                geng[lg] = dict(ok=None, error=repr(e))
        gates["a0_engine"][m] = dict(engine_dir=str(eng_dir), engine_note=eng_note, per_lang=geng, ok=all(v.get("ok") is True for v in geng.values()))
        for rot in RELS:
            for arm in ARMS:
                for lg in LANGS:
                    got = load_base_arm(d, arm, rot, lg)
                    if got is None:
                        missing.append(f"{m} {rot} {arm} {lg}")
                        continue
                    B, A, nt = got
                    rel, rb = rel_stats(B, A, idx)
                    lo, hi = ci(rb)
                    stats[(m, rot, lg, arm)] = dict(B=B, A=A, rel=rel, rb=rb, lo=lo, hi=hi, n_tokens=nt)
        # recovery against A0 (same rot/lang/model), one bootstrap index
        for rot in RELS:
            for lg in LANGS:
                a0 = stats.get((m, rot, lg, "A0"))
                if a0 is None:
                    continue
                rel0, rb0 = a0["rel"], a0["rb"]
                for arm in ARMS:
                    st = stats.get((m, rot, lg, arm))
                    if st is None:
                        continue
                    rec = 1.0 - st["rel"] / rel0 if rel0 != 0 else None
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rcb = 1.0 - st["rb"] / rb0
                    valid = np.isfinite(rcb) & (rb0 != 0)
                    n_inv = int((~valid).sum())
                    rlo, rhi = ci(rcb[valid]) if rec is not None else (math.nan, math.nan)
                    rows.append(dict(model=m, regime=regime, rot=rot, arm=arm, lang=lg,
                                     rel=st["rel"], rel_lo=st["lo"], rel_hi=st["hi"],
                                     rel_A0=rel0, recovery=rec, recovery_lo=rlo, recovery_hi=rhi, recovery_invalid_boot=n_inv,
                                     nll_base_sum=float(st["B"].sum()), nll_arm_sum=float(st["A"].sum()), n_tokens=st["n_tokens"], n_windows=32))
                    st.update(rec=rec, rec_lo=rlo, rec_hi=rhi)
    out_csv = root / "block2/block2_scores.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    # verdicts G1-G3: primary rot on; guard and gates
    def S(m, arm, lg, rot="on"):
        return stats.get((m, rot, lg, arm))

    targets = [m for m, _ in MODELS]
    a0_ok = all(gates["a0_engine"][m]["ok"] for m in targets)
    guards = {m: all(S(m, "A0", lg) is not None and S(m, "A0", lg)["rel"] >= 1.0 for lg in LANGS) for m in targets}
    noquant_ok = {m: bool(gates["noquant"][m] and all(v["ok"] for v in gates["noquant"][m]["gate_noquant"].values())) for m in targets}

    def verdict_g1():
        if not a0_ok:
            return dict(verdict="not_evaluated", reason="A0 vs engine gate failed")
        if any(not guards[m] for m in targets):
            return dict(verdict="not_evaluated", reason="rel(A0)<1pp guard for " + ",".join(m for m in targets if not guards[m]))
        if any(S(m, "A1", lg) is None for m in targets for lg in LANGS):
            return dict(verdict="not_evaluated", reason="missing cells")
        weak = {}
        upper_ok = {}
        for m in targets:
            weak[m] = all(S(m, "A1", lg)["lo"] > 0.5 * S(m, "A0", lg)["rel"] for lg in LANGS)
            upper_ok[m] = all(S(m, "A1", lg)["hi"] < 5.0 for lg in LANGS)
        cells = {m: {lg: dict(rel_A1=S(m, "A1", lg)["rel"], lo=S(m, "A1", lg)["lo"], hi=S(m, "A1", lg)["hi"],
                              rel_A0=S(m, "A0", lg)["rel"], rec=S(m, "A1", lg)["rec"]) for lg in LANGS} for m in targets}
        nweak = sum(weak.values())
        if nweak >= 2:
            v = "refuted"
        elif all(upper_ok[m] for m in targets) and nweak < 2:
            v = "confirmed"
        else:
            v = "partially"
        return dict(verdict=v, cells=cells, weak_recovery=weak, upper_below_5=upper_ok, n_weak=nweak)

    def verdict_g2():
        if not a0_ok:
            return dict(verdict="not_evaluated", reason="A0 vs engine gate failed")
        if any(not guards[m] for m in targets):
            return dict(verdict="not_evaluated", reason="rel(A0)<1pp guard")
        if any(S(m, "A2", lg) is None for m in targets for lg in LANGS):
            return dict(verdict="not_evaluated", reason="missing cells")
        cells = {m: {lg: dict(rec=S(m, "A2", lg)["rec"], lo=S(m, "A2", lg)["rec_lo"], hi=S(m, "A2", lg)["rec_hi"],
                              ok=bool(S(m, "A2", lg)["rec_lo"] > 0.8)) for lg in LANGS} for m in targets}
        ok = all(cells[m][lg]["ok"] for m in targets for lg in LANGS)
        return dict(verdict="confirmed" if ok else "refuted", cells=cells)

    def verdict_g3():
        if not a0_ok:
            return dict(verdict="not_evaluated", reason="A0 vs engine gate failed")
        if any(not guards[m] for m in targets):
            return dict(verdict="not_evaluated", reason="rel(A0)<1pp guard")
        if any(S(m, "A4", lg) is None for m in targets for lg in LANGS):
            return dict(verdict="not_evaluated", reason="missing cells")
        cells = {m: {lg: dict(rec=S(m, "A4", lg)["rec"], lo=S(m, "A4", lg)["rec_lo"], hi=S(m, "A4", lg)["rec_hi"],
                              ok=bool(S(m, "A4", lg)["rec_hi"] < 0.2)) for lg in LANGS} for m in targets}
        ok = all(cells[m][lg]["ok"] for m in targets for lg in LANGS)
        return dict(verdict="passed" if ok else "failed", cells=cells,
                    note="if failed, G1 cannot be presented as the cause" if not ok else "placebo upper recovery bound <0.2 in all cells")

    v1, v2, v3 = verdict_g1(), verdict_g2(), verdict_g3()
    out = dict(plan="results/2026-12-22_mechanism/PLAN.md", targets=targets, gates=dict(a0_engine_ok=a0_ok, a0_engine=gates["a0_engine"],
                                                                                       noquant_ok=noquant_ok, noquant=gates["noquant"]),
               guards_rel_A0_ge_1pp=guards, G1=v1, G2=v2, G3=v3, missing=missing)
    (root / "block2/verdicts_G1_G4.json").write_text(json.dumps(out, indent=1, default=lambda o: None) + "\n")
    (root / "block2/block2_gates.json").write_text(json.dumps(dict(a0_engine_ok=a0_ok, a0_engine=gates["a0_engine"], noquant_ok=noquant_ok,
                                                                   noquant=gates["noquant"]), indent=1) + "\n")
    print("A0 gate", a0_ok, {m: gates["a0_engine"][m] for m in targets})
    print("G1", v1["verdict"], "G2", v2["verdict"], "G3", v3["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
