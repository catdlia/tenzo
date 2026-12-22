#!/usr/bin/env python3
"""TPU gates and Llama-3.2-3B NTREX compatibility check for results/2026-12-22_tpu/PLAN.md.

    python scripts/tpu_gates.py --raw OUT/bits --out results/2026-12-22_tpu/compat_check.json \
        --compat --corpus ntrex --langs eng,ukr
    python scripts/tpu_gates.py --raw OUT/bits --out GATES.json --model <key> --corpus flores --langs eng,ukr --levels 8,16,32
"""
import argparse
import csv
import json
import math
import pathlib

B = 1.4426950408889634  # log2(e): KL in nats per token -> bits
# Correct reference (amendment T-A1): sum(kl)/sum(n) * log2(e) from windows.csv (ntrex, variant a),
# origin/claude/2026-12-22-bits:results/2026-12-22_bits/data/llama-3.2-3b.legacy32/windows.csv.
REF_COMPAT = {  # (lang, scheme) -> (n_total, reference KL in bits per token)
    ("eng", "u8"): (6165, 0.08001929), ("eng", "u16"): (6165, 0.01609987), ("eng", "u32"): (6165, 0.00363647),
    ("ukr", "u8"): (10868, 0.12404514), ("ukr", "u16"): (10868, 0.02433661), ("ukr", "u32"): (10868, 0.00561231),
}
TOL_HALF_LOG2 = 0.03  # |0.5 * log2(KL_new / KL_ref)| <= 0.03 in delta units (about 4% KL)


def read_csv(path):
    kl, n = {}, {}
    for r in csv.DictReader(open(path)):
        if r["corpus"] != path.stem.split("_")[0]:
            continue
        s = r["scheme"]
        kl[s] = kl.get(s, 0.0) + float(r["kl_sum"])
        n[s] = n.get(s, 0) + int(r["n"])
    return kl, n


def check_lang(raw, model, regime, corpus, lang, levels):
    d = pathlib.Path(raw) / f"{model}.{regime}"
    kl, n = read_csv(d / f"{corpus}_{lang}.csv")
    meta = json.loads((d / "meta.json").read_text())
    run = meta["runs"].get(f"{corpus}_{lang}", {})
    e = {"corpus": corpus, "lang": lang, "n": {s: n[s] for s in sorted(n)}, "kl_per_token": {s: kl[s] / n[s] for s in sorted(n)}}
    # G1(a): duplicate fp row in the same batch must have KL == 0 exactly
    e["g1_fp_exact"] = ("fp" in kl) and (kl["fp"] == 0.0)
    e["g1_fp_kl_sum"] = kl.get("fp")
    # G1(b), reported only when --g1-separate was enabled; missing value is a failure of the compat gate
    e["g1_sep_mean_kl"] = run.get("g1_sep_mean_kl")
    e["g1_sep_pass"] = (e["g1_sep_mean_kl"] is not None and e["g1_sep_mean_kl"] <= 1e-8)
    # G2: noq <= 0.001 * u16
    if "noq" in kl and "u16" in kl:
        r_noq = kl["noq"] / n["noq"]
        r_u16 = kl["u16"] / n["u16"]
        e["g2_noq_over_u16"] = r_noq / r_u16 if r_u16 else None
        e["g2_pass"] = bool(r_u16 > 0 and r_noq <= 0.001 * r_u16)
    else:
        e["g2_pass"] = False
    # G4: monotonicity report on adjacent measured levels
    present = sorted(int(s[1:]) for s in kl if s.startswith("u") and s[1:].isdigit())
    viol = []
    for a, b in zip(present, present[1:]):
        ra, rb = kl[f"u{a}"] / n[f"u{a}"], kl[f"u{b}"] / n[f"u{b}"]
        if rb > 1.05 * ra:
            viol.append(dict(lo=a, hi=b, ratio=rb / ra))
    e["g4_levels"] = present
    e["g4_violations"] = viol
    # G6: eager check from meta
    e["eager_max_abs_dlp"] = run.get("eager_max_abs_dlp")
    e["eager_mean_kl"] = run.get("eager_mean_kl")
    e["g6_pass"] = bool(run.get("eager_max_abs_dlp") is not None and run["eager_max_abs_dlp"] <= 1e-3
                        and run.get("eager_mean_kl") is not None and abs(run["eager_mean_kl"]) <= 1e-8)
    # compatibility check: |0.5*log2(KL_new / KL_ref)| <= 0.03 in delta units, n exact
    if corpus == "ntrex" and model == "llama-3.2-3b":
        for L in (8, 16, 32):
            sc = f"u{L}"
            ref = REF_COMPAT.get((lang, sc))
            if ref is None:
                continue
            n_ref, kl_ref = ref
            kl_new = (kl[sc] / n[sc]) * B if sc in kl else None
            half_log2 = None if (kl_new is None or kl_new <= 0 or kl_ref <= 0) else 0.5 * math.log2(kl_new / kl_ref)
            e[f"compat_{sc}"] = dict(n=int(n[sc]) if sc in n else None, n_ref=n_ref, kl_new_bits=kl_new, kl_ref_bits=kl_ref,
                                     half_log2=half_log2, abs_half_log2=None if half_log2 is None else abs(half_log2),
                                     pass_=bool(kl_new is not None and half_log2 is not None and abs(half_log2) <= TOL_HALF_LOG2 and n[sc] == n_ref))
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="llama-3.2-3b")
    ap.add_argument("--regime", default="legacy32")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--levels", default="8,16,32")
    ap.add_argument("--compat", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = dict(model=a.model, regime=a.regime, corpus=a.corpus, langs={}, compat=a.compat)
    ok = True
    for lang in a.langs.split(","):
        e = check_lang(a.raw, a.model, a.regime, a.corpus, lang, a.levels)
        R["langs"][lang] = e
        gate_ok = e["g1_fp_exact"] and e["g2_pass"] and e["g6_pass"]
        if a.compat:
            gate_ok = gate_ok and e["g1_sep_pass"] and all(v["pass_"] for k, v in e.items() if k.startswith("compat_"))
        ok = ok and gate_ok
    R["pass"] = bool(ok)
    pathlib.Path(a.out).write_text(json.dumps(R, indent=1) + "\n")
    print(json.dumps(R, indent=1))
    print("TPU GATES", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
