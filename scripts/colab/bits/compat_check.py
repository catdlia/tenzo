"""Comparability check of a new GPU type (coordinator's file colab_2_gpu.txt, owner's permission of 22 Dec 11:34):
Llama-3.2-3B, NTREX, EN and UK, L = 8, 16, 32 against the committed rows of the bits branch
(results/2026-12-22_bits/data/llama-3.2-3b.legacy32/tokens_summary.csv at origin/claude/2026-12-22-bits, read 22 Dec
11:45 EET). Delta = nll_q - nll_fp per token, in bits (x log2(e)); the tolerance of the instruction is |diff| <= 0.03
bit; the token count must equal the committed one (same ids and windows).

    colab exec -s c5b --timeout 120 --env COMPAT_DIR=/content/compat -f compat_check.py
"""
import csv
import math
import os

B = 1.4426950408889634
REF = {  # (lang, scheme) -> (n, nll_fp, nll_q) of the committed rows (corpus ntrex)
    ("eng", "u8"): (6165, 2.29506152, 2.34175253), ("eng", "u16"): (6165, 2.29506152, 2.30742864),
    ("eng", "u32"): (6165, 2.29506152, 2.29596032), ("ukr", "u8"): (10868, 2.08440009, 2.1582159),
    ("ukr", "u16"): (10868, 2.08440009, 2.09520075), ("ukr", "u32"): (10868, 2.08440009, 2.08827696),
}
p = os.path.join(os.environ.get("COMPAT_DIR", "/content/compat"), "llama-3.2-3b.legacy32", "tokens_summary.csv")
rows = {(r["lang"], r["scheme"]): r for r in csv.DictReader(open(p)) if r["corpus"] == "ntrex"}
ok = True
for (lg, sc), (n, fp, q) in sorted(REF.items()):
    r = rows.get((lg, sc))
    if r is None:
        print(f"{lg} {sc}: MISSING in the fresh run")
        ok = False
        continue
    d_new = (float(r["nll_q"]) - float(r["nll_fp"])) * B
    d_ref = (q - fp) * B
    diff = abs(d_new - d_ref)
    tok = int(r["n"]) == n
    good = diff <= 0.03 and tok
    ok = ok and good
    print(f"{lg} {sc}: new {d_new:.5f} bit, committed {d_ref:.5f} bit, |diff| {diff:.5f}, n {r['n']} vs {n} "
          f"{'OK' if good else 'FAIL'}")
print("COMPAT", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
