"""Comparability check of a new GPU type: Llama-3.2-3B, NTREX, EN and UK, L = 8, 16, 32, KL against KL.

Correction of 22 Dec 20:30 (found by the coordinator): until then this script compared the new KL (kl_sum / n) with the
committed rise of NLL (nll_q - nll_fp), two different quantities, and its tolerance of 0.03 bit per token was larger than
the numbers at L = 16 and 32, so a broken machine could have passed.
REF is now sum(kl) / sum(n) * log2(e) from results/2026-12-22_bits/data/llama-3.2-3b.legacy32/windows.csv (corpus ntrex,
variant a) of origin/claude/2026-12-22-bits. Tolerance, in units of delta: |0.5 * log2(KL_new / KL_ref)| <= 0.03 in each of
the 6 cells (about 4 % of KL), equal token counts. The coordinator set it having seen the L4 of Google Cloud (largest
0.011), not the TPU numbers.

    colab exec -s <session> --timeout 60 --env COMPAT_DIR=/content/compat -f compat_check.py
"""
import csv
import math
import os

REF = {("eng", "u8"): (6165, 0.0800193), ("eng", "u16"): (6165, 0.0160999), ("eng", "u32"): (6165, 0.0036365),
       ("ukr", "u8"): (10868, 0.1240451), ("ukr", "u16"): (10868, 0.0243366), ("ukr", "u32"): (10868, 0.0056123)}
base = os.path.join(os.environ.get("COMPAT_DIR", "/content/compat"), "llama-3.2-3b.legacy32")
ok = True
for lg in ("eng", "ukr"):
    kl, n = {}, {}
    for r in csv.DictReader(open(os.path.join(base, f"ntrex_{lg}.csv"))):
        if r["corpus"] == "ntrex":
            kl[r["scheme"]] = kl.get(r["scheme"], 0.0) + float(r["kl_sum"])
            n[r["scheme"]] = n.get(r["scheme"], 0) + int(r["n"])
    for sc in ("u8", "u16", "u32"):
        n_ref, ref = REF[(lg, sc)]
        new = kl.get(sc, 0.0) / max(n.get(sc, 0), 1) * math.log2(math.e)
        d = 0.5 * math.log2(new / ref) if new > 0 else math.inf
        good = abs(d) <= 0.03 and n.get(sc) == n_ref
        ok = ok and good
        print(f"{lg} {sc}: KL {new:.5f} bit, reference {ref:.5f}, difference {d:+.4f} bit per number, n {n.get(sc)} vs {n_ref} {'OK' if good else 'FAIL'}")
print("COMPAT", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
