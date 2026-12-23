#!/usr/bin/env python3
"""Description after the data: the sibling difference = fall of the surcharge in the taught model + rise in the sibling, both against the common base. Point values from recount_support*.json."""
import json
for c, f in (("NTREX", "recount_support"), ("WMT24++", "recount_support_wmt24pp")):
    D = json.load(open(f"results/paper/{f}.json"))["D2"]["pairs"]; p = {k.split("/")[-1].lower(): v for k, v in D.items()}
    print(c, "| taught language: fall of the surcharge", {k: round(v["drop"], 3) for k, v in p.items()}); print("   mean change of the other languages (minus = dearer)", {k: round(v["others"], 3) for k, v in p.items()})
