#!/usr/bin/env python3
"""Independent D-A17 recount skeleton (PLAN §21/§23). Synthetic CPU selftest only; no real data read yet.

Own code; does not import scripts/bits_da17.py. Real verdict needs the cloud cells (outputs.jsonl + meta.json);
the gates and the rule are implemented here so the recount can run when core opens the data.
"""
from __future__ import annotations
import argparse, json, math, pathlib, sys
import numpy as np

REQUIRED = ["fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16",
            "prefill_kl_u8", "no_double_quant_u8"]
SCHEMES = ("fp", "u16", "u8")


def gate_cell(rows, meta, model_is_instruct=False, max_new_tokens=256):
    reasons = []
    n = len(rows)
    if n != meta.get("n_sentences"):
        reasons.append("sentence count mismatch")
    if n == 0:
        return ["no rows"]
    tr = sum(bool(r.get("truncated")) for r in rows) / n
    if tr >= 0.02:
        reasons.append(f"truncated {tr:.3f} >= 0.02")
    em = sum(bool(r.get("empty")) for r in rows) / n
    if em >= 0.01:
        reasons.append(f"empty {em:.3f} >= 0.01")
    if model_is_instruct:
        bad = sum(bool(r.get("refusal")) or bool(r.get("wrong_script")) for r in rows) / n
        if bad >= 0.01:
            reasons.append(f"refusal/wrong_script {bad:.3f} >= 0.01")
    if meta.get("scheme") == "fp" and float(meta.get("chrf_fp", 0.0)) < 20.0:
        reasons.append(f"chrf_fp {meta.get('chrf_fp')} < 20")
    return reasons


def check_meta_gates(metas, power):
    """metas: list of per-cell meta dicts; returns reasons (empty = pass)."""
    reasons = []
    regimes = set()
    for m in metas:
        if m.get("scheme") not in SCHEMES:
            reasons.append(f"bad scheme {m.get('scheme')}")
        reg = m.get("regime")
        if reg not in ("bf16", "bf16_kv32", "legacy32", "fp32"):
            reasons.append("missing regime in meta")
        else:
            regimes.add(reg)
        info = m.get("runner_info") or {}
        for k in ("torch", "transformers"):
            if not info.get(k):
                reasons.append(f"missing runner_info.{k}")
        if not (info.get("gpus") or info.get("device")):
            reasons.append("missing GPU name in runner_info")
        if not m.get("sentence_set_sha256"):
            reasons.append("missing sentence_set_sha256")
        gates = m.get("gates") or {}
        req = list(REQUIRED) + (["regime_check"] if reg in ("bf16", "bf16_kv32") else [])
        for k in req:
            if not (gates.get(k) or {}).get("ok"):
                reasons.append(f"gate {k} not passed")
    if len(regimes) > 1:
        reasons.append(f"different regimes: {sorted(regimes)}")
    if power is None or "power" not in power:
        reasons.append("missing power json")
    else:
        for sch in ("u16", "u8"):
            if not (power.get("power", {}).get(sch) or {}).get("pass_"):
                reasons.append(f"power {sch} below 0.8")
    return sorted(set(reasons))


def verdict_rule(effA, effB, harmA, harmB, diff_hi=None):
    """Core+agy rule: harm gate is checked only before 'not repeated'; if harm passes and diff hi<0 -> not repeated;
    otherwise repeated if both effect lower bounds > 0; otherwise undetermined."""
    harm_ok = (harmA.get("lo") is not None and harmB.get("lo") is not None and
               harmA["lo"] > 0 and harmB["lo"] > 0)
    if harm_ok and diff_hi is not None and diff_hi < 0:
        return "не повторено"
    if effA.get("lo") is not None and effB.get("lo") is not None and effA["lo"] > 0 and effB["lo"] > 0:
        return "повторено на завданні"
    return "невизначено"


def summarize_pairs(pairs):
    """pairs: list of dict(pair, power_ok, u8_verdict, u16_verdict). Returns §23 summary if gates passed."""
    with_power = [p for p in pairs if p.get("power_ok")]
    k = sum(1 for p in with_power if (p.get("u8_verdict") or p.get("u16_verdict")) == "повторено на завданні")
    return f"на завданні повторено в {k} парах із {len(with_power)}, де є потужність"


def analyze_cells(cells, power):
    """cells: list of (rows, meta, model_is_instruct). Returns dict with gates and no numbers on failure."""
    reasons = check_meta_gates([m for _, m, _ in cells], power)
    by_set = {}
    for rows, meta, inst in cells:
        reasons += gate_cell(rows, meta, inst)
        if meta.get("sentence_set_sha256"):
            by_set.setdefault(meta.get("lang"), set()).add(meta["sentence_set_sha256"])
    for lang, hs in by_set.items():
        if len(hs) > 1:
            reasons.append(f"different sentence hashes for {lang}")
    if reasons:
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    if "chrF" not in globals():
        try:
            from sacrebleu.metrics import CHRF  # noqa: F401
        except Exception:
            return dict(gates=dict(passed=True, reasons=[]),
                        note="gates passed; install sacrebleu to compute chrF++ bootstrap")
    return dict(gates=dict(passed=True, reasons=[]), cells=len(cells), note="ready for chrF++ statistics")


def selftest():
    ok = True; checks = []
    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)
    def q(lo, hi):
        return dict(point=(lo + hi) / 2, lo=float(lo), hi=float(hi))
    def meta(**kw):
        m = dict(scheme="fp", regime="bf16", sentence_set_sha256="h", n_sentences=1, chrf_fp=30.0,
                 runner_info=dict(torch="t", transformers="f", gpus=["L4"]),
                 gates={k: dict(ok=True) for k in REQUIRED + ["regime_check"]})
        m.update(kw)
        return m
    good_power = dict(power={s: dict(pass_=True) for s in ("u16", "u8")})
    rows = [dict(truncated=False, empty=False, refusal=False, wrong_script=False)]
    # pure rule cases
    rec("rule_repeated", verdict_rule(q(0.2, 0.5), q(0.1, 0.4), q(0.1, 0.3), q(0.1, 0.3)) == "повторено на завданні")
    rec("rule_harm_gate_only_before_not_repeated",
        verdict_rule(q(0.1, 0.3), q(0.1, 0.3), q(-0.1, 0.0), q(-0.1, 0.0)) == "повторено на завданні")
    rec("rule_not_repeated_first",
        verdict_rule(q(-0.3, 0.01), q(-0.3, 0.01), q(0.5, 0.8), q(0.5, 0.8), -0.05) == "не повторено")
    rec("rule_negative_effect_no_harm", verdict_rule(q(-0.3, 0.01), q(-0.3, 0.01), q(-0.1, 0.1), q(-0.1, 0.1)) == "невизначено")
    rec("rule_harm_passed_tiny_positive", verdict_rule(q(0.05, 0.09), q(0.05, 0.09), q(0.5, 0.8), q(0.5, 0.8), -0.05) == "не повторено")
    rec("summary_k_pairs", summarize_pairs([dict(power_ok=True, u8_verdict="повторено на завданні"),
                                            dict(power_ok=True, u8_verdict="невизначено"),
                                            dict(power_ok=False, u8_verdict="повторено на завданні")]) ==
        "на завданні повторено в 1 парах із 2, де є потужність")
    # gate checks
    rec("gates_pass", analyze_cells([(rows, meta(), False)], good_power)["gates"]["passed"])
    bad_missing_gate = meta(); bad_missing_gate["gates"]["prefill_kl_u16"]["ok"] = False
    r = analyze_cells([(rows, bad_missing_gate, False)], good_power)
    rec("missing_gate_no_numbers", not r["gates"]["passed"] and "cells" not in r, r["gates"]["reasons"][:1])
    m1, m2 = meta(), meta(regime="legacy32"); m2["gates"].pop("regime_check")
    r = analyze_cells([(rows, m1, False), (rows, m2, False)], good_power)
    rec("regime_mismatch_caught", not r["gates"]["passed"] and any("different regimes" in x for x in r["gates"]["reasons"]),
        r["gates"]["reasons"][:1])
    r = analyze_cells([(rows, meta(), False)], dict(power={"u8": dict(pass_=False), "u16": dict(pass_=True)}))
    rec("power_failure_caught", not r["gates"]["passed"] and any("power u8" in x for x in r["gates"]["reasons"]),
        r["gates"]["reasons"][:1])
    bad_cell = meta(chrf_fp=10.0)
    r = analyze_cells([(rows, bad_cell, False)], good_power)
    rec("chrf_gate_caught", not r["gates"]["passed"] and any("chrf_fp" in x for x in r["gates"]["reasons"]),
        r["gates"]["reasons"][:1])
    bad_rows = [dict(truncated=True, empty=False, refusal=False, wrong_script=False)]
    r = analyze_cells([(bad_rows, meta(), False)], good_power)
    rec("truncated_gate_caught", not r["gates"]["passed"] and any("truncated" in x for x in r["gates"]["reasons"]),
        r["gates"]["reasons"][:1])
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())


if __name__ == "__main__":
    main()
