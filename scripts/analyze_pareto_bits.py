#!/usr/bin/env python3
"""T51: bits vs disparity Pareto on FLORES-32 (BitNet golden), from score files only (coordinator, 2026-12-02).

Each policy is applied to both languages on the same 32 parallel windows. Per policy:
  bits_L  = effective bits per K/V element at ctx 512 for language L (kv_ptq.bits constants, r_eff convention of
            H1's char_window_coverage.csv: a character window gives the two languages different INT8 shares)
  rel_L   = sum_w Delta_w / sum_w B_w (POOLED convention)
  R       = rel_UK - rel_EN in pp, paired window bootstrap 10,000, seed 0
  bits    = (bits_EN + bits_UK) / 2 (x-axis); a point is on the Pareto front if no other point has
            bits <= and R <= with one of them strict (point estimates).
Policies: INT8 (tenzo_int8), S3+s4r32, character windows C = 80/120/160/240, V-only character window
(K8V:S3+s4c120), fertility-scaled token windows (EN r=19 / UK r=32 and EN r=32 / UK r=54), S13+s4r32, and, once the
agent has run them, the V-bits family S3V2/S3V3/S3V4+s4r32 (--extra-coverage from scripts/make_vbits_coverage.py,
--extra-scores with their score files). Missing score files are skipped and listed.
"""
from __future__ import annotations
import argparse, csv, json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_matched_difficulty import read_scores  # noqa: E402

H1 = ROOT / "results/2026-11-24-b_agent2/H1"
H3 = ROOT / "results/2026-11-24_agent2/H3/scores/bitnet"
I8, KT = 8 + 16 / 128, 2 + 16 / 32
BOOT, SEED = 10_000, 0


def fname(policy, lang):
    return f"{policy.replace('+', '_').replace(':', '_')}_{lang}.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-coverage", default=None)
    ap.add_argument("--extra-scores", default=None)
    ap.add_argument("--out", default="results/2026-12-02_coordinator/pareto_preview")
    ap.add_argument("--max-bits", type=float, default=3.5, help="budget for the recommendation row")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    dirs = ([ROOT / a.extra_scores] if a.extra_scores else []) + [H1 / "scores", H3]

    def find(policy, lang):
        for d in dirs:
            if (d / fname(policy, lang)).exists():
                return d / fname(policy, lang)
        return None

    cov = list(csv.DictReader(open(H1 / "char_window_coverage.csv")))
    if a.extra_coverage:
        cov += list(csv.DictReader(open(ROOT / a.extra_coverage)))
    row = lambda pol, L, fam=None: next(r for r in cov if r["policy"] == pol and r["lang"] == L and (fam is None or r["family"] == fam))
    b512 = lambda pol, L, fam=None: float(row(pol, L, fam)["bits_at_512"])
    r32 = {L: row("S3+s4r32", L, "token_r") for L in ("en", "uk")}

    def bits_kv(L, kb, vb):  # fixed s4r32 window, K/V outside the window at kb / vb bits
        hi = min(512.0, 4 + float(r32[L]["r_eff"]))
        return (hi * I8 + (512 - hi) * (kb + vb) / 2) / 512

    # (label, family, {lang: policy}, {lang: bits})
    P = [("INT8", "reference", {"en": "tenzo_int8", "uk": "tenzo_int8"}, {"en": I8, "uk": I8}),
         ("S3 r32", "token window", {"en": "S3+s4r32", "uk": "S3+s4r32"}, {L: b512("S3+s4r32", L, "token_r") for L in ("en", "uk")})]
    for C in (80, 120, 160, 240):
        pol = f"S3+s4c{C}"
        P.append((f"S3 C{C}", "character window", {"en": pol, "uk": pol}, {L: b512(pol, L) for L in ("en", "uk")}))
    P.append(("V-only C120", "character window", {"en": "K8V:S3+s4c120", "uk": "K8V:S3+s4c120"},
              {L: (I8 + b512("S3+s4c120", L)) / 2 for L in ("en", "uk")}))
    for re_, ru in ((19, 32), (32, 54)):
        P.append((f"S3 r{re_}/{ru}", "fertility-scaled token window", {"en": f"S3+s4r{re_}", "uk": f"S3+s4r{ru}"},
                  {"en": b512(f"S3+s4r{re_}", "en"), "uk": b512(f"S3+s4r{ru}", "uk")}))
    P.append(("S13 (K INT4)", "more bits in K", {"en": "S13+s4r32", "uk": "S13+s4r32"},
              {L: bits_kv(L, 4 + 1, KT) for L in ("en", "uk")}))
    for pol, vb in (("S3V2+s4r32", 3.0), ("S3V3+s4r32", 4.0), ("S3V4+s4r32", 5.0)):
        P.append((pol.split("+")[0] + " (V " + str(int(vb - 1)) + "-bit)", "more bits in V", {"en": pol, "uk": pol},
                  {L: bits_kv(L, KT, vb) for L in ("en", "uk")}))

    base = {L: read_scores(H1 / "scores" / f"fp32_{L}.txt") for L in ("en", "uk")}
    ids = sorted(base["en"])
    B = {L: np.array([-base[L][w].sum() for w in ids]) for L in base}
    idx = np.random.default_rng(SEED).integers(0, len(ids), size=(BOOT, len(ids)))
    rows, skipped = [], []
    for label, fam, pols, bits in P:
        fs = {L: find(pols[L], L) for L in ("en", "uk")}
        if not all(fs.values()):
            skipped.append(label); continue
        D = {}
        for L in ("en", "uk"):
            s = read_scores(fs[L]); assert sorted(s) == ids, fs[L]
            D[L] = np.array([(base[L][w] - s[w]).sum() for w in ids])
        rel = {L: D[L].sum() / B[L].sum() for L in D}
        relb = {L: D[L][idx].sum(1) / B[L][idx].sum(1) for L in D}
        Rb = 100 * (relb["uk"] - relb["en"])
        rows.append(dict(label=label, family=fam, policy_en=pols["en"], policy_uk=pols["uk"], bits_en=bits["en"],
                         bits_uk=bits["uk"], bits=(bits["en"] + bits["uk"]) / 2, rel_en_pct=100 * rel["en"],
                         rel_uk_pct=100 * rel["uk"], R_pp=100 * (rel["uk"] - rel["en"]),
                         R_lo=float(np.percentile(Rb, 2.5)), R_hi=float(np.percentile(Rb, 97.5))))
    for r in rows:
        r["pareto"] = not any((o["bits"] <= r["bits"] and o["R_pp"] <= r["R_pp"]) and (o["bits"] < r["bits"] or o["R_pp"] < r["R_pp"]) for o in rows)
    rows.sort(key=lambda r: r["bits"])
    with open(out / "pareto_bits_disparity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    within = [r for r in rows if r["bits"] <= a.max_bits and r["label"] != "INT8"]
    best = min(within, key=lambda r: r["R_pp"]) if within else None
    json.dump(dict(script="scripts/analyze_pareto_bits.py", n_windows=len(ids), boot=BOOT, seed=SEED, convention="pooled",
                   skipped=skipped, max_bits=a.max_bits, best_within_budget=best and best["label"]),
              open(out / "meta.json", "w"), indent=1)
    for r in rows:
        print(f"{r['label']:22s} {r['family']:30s} bits {r['bits']:.3f} (EN {r['bits_en']:.3f} UK {r['bits_uk']:.3f})  "
              f"rel EN {r['rel_en_pct']:+.2f}% UK {r['rel_uk_pct']:+.2f}%  R {r['R_pp']:+.2f} [{r['R_lo']:+.2f},{r['R_hi']:+.2f}]"
              f"{'  PARETO' if r['pareto'] else ''}")
    print("skipped (no score files):", skipped)
    print("lowest R within", a.max_bits, "bits:", best and best["label"])


if __name__ == "__main__":
    main()
