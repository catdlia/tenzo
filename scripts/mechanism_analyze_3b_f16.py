#!/usr/bin/env python3
"""Amendment 10.2: 3B F16-weight llama.cpp engine row vs simulator A0; conditional G1-G3 re-evaluation (old verdict untouched)."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402

ENG = ROOT / "results/2026-12-22_mechanism/block7/engine_3b_f16/scores"
SIM = ROOT / "results/2026-12-22_mechanism/block2/scores/qwen2.5-3b.fp32"
OUT = ROOT / "results/2026-12-22_mechanism/block7/engine_3b_f16"


def total(p):
    s = C.read_scores(p)
    assert sorted(s) == list(range(32)), p
    return float(sum(-s[w].sum() for w in range(32)))


def main() -> int:
    per_lang = {}
    for lg in ("en", "uk"):
        eb, ec = total(ENG / f"f16_f16_{lg}.txt"), total(ENG / f"q4_0_f16_{lg}.txt")
        sb, sc = total(SIM / f"ggml_f16_f16_{lg}.txt"), total(SIM / f"mech_q4_0_f16_A0_on_{lg}.txt")
        rho_e = ec / eb; rho_s = sc / sb
        rel_e = 100.0 * (rho_e - 1.0)
        tau = 0.02 if rel_e >= 10.0 else 0.005
        delta = math.log(rho_s / rho_e)
        per_lang[lg] = dict(nll_engine_base=eb, nll_engine_q4=ec, nll_sim_base=sb, nll_sim_q4=sc,
                            rho_engine=rho_e, rho_sim=rho_s, rel_engine_pp=rel_e, delta_ln_rho_sim_over_engine=delta,
                            tau=tau, ok=bool(abs(delta) <= tau))
    gate_3b_ok = all(v["ok"] for v in per_lang.values())
    g0 = json.loads((ROOT / "results/2026-12-22_mechanism/block2/block2_gates.json").read_text())
    others_ok = all(g0["a0_engine"][m]["ok"] for m in ("qwen2.5-0.5b", "qwen2.5-1.5b"))
    all_ok = bool(gate_3b_ok and others_ok)
    out = dict(plan="results/2026-12-22_mechanism/PLAN.md", amendment="10.2", model="qwen2.5-3b", weights="F16",
               engine="llama.cpp 7b923e6 CPU F16, fa=1, threads=4", per_lang=per_lang,
               gate_3b_f16_ok=gate_3b_ok, other_models_gate_ok=others_ok, a0_engine_gate_f16_ok=all_ok,
               note="Old verdict in block2/verdicts_G1_G4.json and REPORT.md remains unchanged; this is a dated F16-weight re-evaluation.")
    verdicts = None
    if all_ok:
        rows = list(csv.DictReader(open(ROOT / "results/2026-12-22_mechanism/block2/block2_scores.csv", encoding="utf-8")))
        cells = {}
        for r in rows:
            if r["rot"] != "on":
                continue
            m, lg, arm = r["model"], r["lang"], r["arm"]
            cells[(m, lg, arm)] = dict(rel=float(r["rel"]), rel_lo=float(r["rel_lo"]), rel_hi=float(r["rel_hi"]),
                                       recovery=float(r["recovery"]), recovery_lo=float(r["recovery_lo"]),
                                       recovery_hi=float(r["recovery_hi"]), rel_A0=float(r["rel_A0"]))
        models = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"]
        langs = ("en", "uk")
        guards = {m: all(cells[(m, lg, "A0")]["rel"] >= 1.0 for lg in langs) for m in models}
        if any(not guards[m] for m in models):
            g = dict(verdict="not_evaluated", reason="rel(A0)<1pp guard")
            verdicts = dict(G1=g, G2=dict(g), G3=dict(g))
        else:
            weak = {m: all(cells[(m, lg, "A1")]["rel_lo"] > 0.5 * cells[(m, lg, "A0")]["rel"] for lg in langs) for m in models}
            upper_ok = {m: all(cells[(m, lg, "A1")]["rel_hi"] < 5.0 for lg in langs) for m in models}
            nweak = sum(weak.values())
            if nweak >= 2:
                v1 = "refuted"
            elif all(upper_ok[m] for m in models) and nweak < 2:
                v1 = "confirmed"
            else:
                v1 = "partially"
            g1 = dict(verdict=v1, weak_recovery=weak, upper_below_5=upper_ok, n_weak=nweak,
                      cells={m: {lg: cells[(m, lg, "A1")] for lg in langs} for m in models})
            g2ok = all(cells[(m, lg, "A2")]["recovery_lo"] > 0.8 for m in models for lg in langs)
            g2 = dict(verdict="confirmed" if g2ok else "refuted",
                      cells={m: {lg: cells[(m, lg, "A2")] for lg in langs} for m in models})
            g3ok = all(cells[(m, lg, "A4")]["recovery_hi"] < 0.2 for m in models for lg in langs)
            g3 = dict(verdict="passed" if g3ok else "failed",
                      cells={m: {lg: cells[(m, lg, "A4")] for lg in langs} for m in models},
                      note="if failed, G1 cannot be presented as the cause" if not g3ok else "placebo upper recovery bound <0.2 in all cells")
            verdicts = dict(G1=g1, G2=g2, G3=g3)
    else:
        verdicts = {k: dict(verdict="not_evaluated", reason="A0 gate not passed with F16 weights") for k in ("G1", "G2", "G3")}
    out["verdicts_G1_G3_f16"] = verdicts
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "engine_3b_f16.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "results/2026-12-22_mechanism/block2/verdicts_G1_G3_f16.json").write_text(json.dumps(
        dict(plan="results/2026-12-22_mechanism/PLAN.md", amendment="10.2", old_verdict_file="block2/verdicts_G1_G4.json (unchanged)",
             a0_engine_gate_f16_ok=all_ok, engine_3b_f16=per_lang, verdicts=verdicts), indent=1) + "\n")
    print("F16 gate 3B", gate_3b_ok, "all_ok", all_ok, {k: verdicts[k]["verdict"] for k in ("G1", "G2", "G3")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
