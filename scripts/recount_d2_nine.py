#!/usr/bin/env python3
"""Print D2 with the Bielik and LeoLM pairs, and the pairs that are not siblings, from the committed output of recount_support.py.
    python3 scripts/recount_support.py --ref 6f1bab74 --out results/paper/recount_support_nine.json
    python3 scripts/recount_support.py --ref 6f1bab74 --corpus wmt24pp --out results/paper/recount_support_nine_wmt24pp.json"""
import json, pathlib
P = pathlib.Path(__file__).resolve().parent.parent / "results/paper"; f = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"; g = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"
SIB = ("MamayLM-Gemma-3-4B", "BgGPT-Gemma-3-4B", "MamayLM-Gemma-2-9B", "BgGPT-Gemma-2-9B", "Bielik-7B", "leo-mistral")
for c, n in (("ntrex", "recount_support_nine"), ("wmt24pp", "recount_support_nine_wmt24pp")):
    r = json.load(open(P / f"{n}.json")); d = r["D2"]; p = d["pairs"]
    print(f"== {c} ref {str(r['ref'])[:8]} {len(p)} pairs, verdict {d['verdict']}\n  difference of differences {d['did']:+.3f} pairs {f(d['did_ci_pairs'])} base families {f(d['did_ci_families'])}\n  fall {d['drop']:+.3f} pairs {f(d['drop_ci_pairs'])} base families {f(d['drop_ci_families'])}")
    for m, v in p.items():
        s = m.split("/")[-1]; print(f"  {s:36} {v['lang']} base {v['base']:24} surcharge {v['delta_base']:+.2f} -> {v['delta_adapted']:+.2f} fall {v['drop']:+.2f} {g(v['drop_ci'])} against others {v['did']:+.2f} {g(v['did_ci'])}{'' if s.startswith(SIB) else ' (not a sibling)'}")
