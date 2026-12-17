#!/usr/bin/env python3
"""Coverage/bits rows for the T51 "more bits in V" family, in the format of H1's char_window_coverage.csv (coordinator,
2026-12-02). Feeds scripts/analyze_iso_loss_bits.py --families v_bits --extra-coverage OUT.

The family keeps the S3+s4r32 window (4 INT8 sinks + 32 INT8 recent tokens, K ternary g32 + Hadamard) and only
raises the bits of V outside the window: S3 (V ternary, 2.5 bits) -> S3V2 (3) -> S3V3 (4) -> S3V4 (5 bits incl. fp16
scale and zero point per 32). The window statistics (r_eff, covered characters, mean window length) are taken from
the S3+s4r32 row of the same language in H1's CSV, so the only thing that changes along the family is the V bit cost.
Bits use the kv_ptq.bits constants (INT8 8 + 16/128, ternary g32 2 + 16/32, asym g32 b + 2*16/32) and the same
r_eff-based convention as the H1 rows:
  bits_at_512 = (hi * i8 + (512 - hi) * (kb + vb) / 2) / 512,  hi = min(512, sinks + r_eff)
  bits_win    = (hi * i8 + (t_m - hi) * (kb + vb) / 2) / t_m,  t_m recovered from the S3+s4r32 row's bits_win.
For vb = 2.5 the formulas reproduce the S3+s4r32 row exactly (asserted).
"""
import argparse, csv, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
H1 = ROOT / "results/2026-11-24-b_agent2/H1/char_window_coverage.csv"
I8, KB, SINKS = 8 + 16 / 128, 2 + 16 / 32, 4
V_FAMILY = [("S3+s4r32", 2 + 16 / 32), ("S3V2+s4r32", 2 + 2 * 16 / 32), ("S3V3+s4r32", 3 + 2 * 16 / 32),
            ("S3V4+s4r32", 4 + 2 * 16 / 32)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/2026-12-02_coordinator/vbits_coverage.csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(H1)))
    out = []
    for lang in ("en", "uk"):
        src = [r for r in rows if r["family"] == "token_r" and r["policy"] == "S3+s4r32" and r["lang"] == lang]
        assert len(src) == 1, (lang, len(src))
        r0 = src[0]
        r_eff, bw0 = float(r0["r_eff"]), float(r0["bits_win"])
        hi512 = min(512.0, SINKS + r_eff)
        t_m = (SINKS + r_eff) * (I8 - KB) / (bw0 - KB)        # mean window length in tokens (hi_win = sinks + r_eff < t_m)
        assert SINKS + r_eff < t_m
        for pol, vb in V_FAMILY:
            per = (KB + vb) / 2
            b512 = (hi512 * I8 + (512 - hi512) * per) / 512
            bwin = ((SINKS + r_eff) * I8 + (t_m - SINKS - r_eff) * per) / t_m
            if pol == "S3+s4r32":
                assert abs(b512 - float(r0["bits_at_512"])) < 1e-9 and abs(bwin - bw0) < 1e-9, (lang, b512, bwin)
            row = {k: "" for k in r0}
            row.update(family="v_bits", policy=pol, param=f"{vb:g}", lang=lang, cov_chars_exact=r0["cov_chars_exact"],
                       cov_chars_alt=r0["cov_chars_alt"], r_eff=r0["r_eff"], bits_win=repr(bwin), bits_at_512=repr(b512))
            if pol == "S3+s4r32":   # measured point: keep its rel for the cross-check
                for k in ("delta_nats", "delta_ci_lo", "delta_ci_hi", "rel", "rel_ci_lo", "rel_ci_hi"):
                    row[k] = r0[k]
            out.append(row)
    path = ROOT / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r["lang"], r["policy"], "V bits", r["param"], "bits_at_512 %.4f" % float(r["bits_at_512"]))


if __name__ == "__main__":
    main()
