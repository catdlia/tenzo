"""Comparability check of a new GPU type (coordinator's file colab_2_gpu.txt, owner's permission of 22 Dec 11:34):
Llama-3.2-3B, NTREX, EN and UK, L = 8, 16, 32 against the committed rows of the bits branch
(results/2026-12-22_bits/data/llama-3.2-3b.legacy32/tokens_summary.csv at origin/claude/2026-12-22-bits, read 22 Dec
11:45 EET). The fresh run of bits_measure.py writes per-window rows (corpus,lang,scheme,window,n,kl_sum,...); the delta
of a scheme is sum(kl_sum)/sum(n) per token, converted to bits; the committed deltas come from the published
nll_fp/nll_q of the tokens_summary. Tolerance of the instruction: |diff| <= 0.03 bit; the token count must equal the
committed one (same ids and windows). Verified on the L4 of 22 Dec: PASS with the largest |diff| 0.0163 bit (ukr u8).

    colab exec -s c5b --timeout 60 --env COMPAT_DIR=/content/compat -f compat_check.py
"""
import csv
import math
import os

B = 1.4426950408889634
REF = {  # (lang, scheme) -> (n_total, committed delta in bits per token) from the committed tokens_summary
    ("eng", "u8"): (6165, 0.067374), ("eng", "u16"): (6165, 0.017841), ("eng", "u32"): (6165, 0.0012964),
    ("ukr", "u8"): (10868, 0.106497), ("ukr", "u16"): (10868, 0.015582), ("ukr", "u32"): (10868, 0.0055961),
}
base = os.path.join(os.environ.get("COMPAT_DIR", "/content/compat"), "llama-3.2-3b.legacy32")
ok = True
for lg, rows in (("eng", {}), ("ukr", {})):
    kl, n = {}, {}
    for r in csv.DictReader(open(os.path.join(base, f"ntrex_{lg}.csv"))):
        if r["corpus"] != "ntrex":
            continue
        kl[r["scheme"]] = kl.get(r["scheme"], 0.0) + float(r["kl_sum"])
        n[r["scheme"]] = n.get(r["scheme"], 0) + int(r["n"])
    for sc in ("u8", "u16", "u32"):
        n_ref, d_ref = REF[(lg, sc)]
        if sc not in kl:
            print(f"{lg} {sc}: MISSING in the fresh run")
            ok = False
            continue
        d_new = kl[sc] / n[sc] * B
        diff = abs(d_new - d_ref)
        good = diff <= 0.03 and n[sc] == n_ref
        ok = ok and good
        print(f"{lg} {sc}: new {d_new:.5f} bit, committed {d_ref:.5f} bit, |diff| {diff:.5f}, n {n[sc]} vs {n_ref} "
              f"{'OK' if good else 'FAIL'}")
print("COMPAT", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
