"""Print the interim table: delta (target L=16, variant a) by model and language, with the declared mark.

python3 scripts/bits_interim.py > results/2026-12-22_support/INTERIM_TABLE.md
"""
import csv
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
LANGS = ["ukr", "deu", "pol", "ces", "bul", "tur", "ell"]


def main():
    seen = {}
    for study in ("2026-12-22_bits", "2026-12-22_support"):
        path = os.path.join(ROOT, study, "delta.csv")
        if os.path.exists(path):
            for r in csv.DictReader(open(path)):
                if r.get("variant", "a") == "a" and r.get("target_L", "16") == "16" and r.get("lo"):
                    seen.setdefault((r["corpus"], r["model"]), {}).setdefault(r["lang"], r)
    for corpus in ("flores", "ntrex"):
        print(f"\n**{corpus}**, delta у бітах (ціль L=16, усі позиції), у дужках 95 % інтервал по вікнах\n")
        print("| модель | " + " | ".join(x.upper() for x in LANGS) + " |")
        print("|---|" + "---|" * len(LANGS))
        for (c, m), d in sorted(seen.items()):
            if c == corpus:
                cells = [f"{float(d[x]['delta']):+.2f} [{float(d[x]['lo']):+.2f}, {float(d[x]['hi']):+.2f}]" if x in d else "—" for x in LANGS]
                print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
