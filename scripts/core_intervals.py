#!/usr/bin/env python3
"""Intervals the paper takes from the committed results of the bits branch (seeds fixed there); our own recounts of the same numbers are only a check.
    python3 scripts/core_intervals.py            # write results/paper/core_intervals.json
    python3 scripts/core_intervals.py --check    # every interval below stands in the skeletons, rounded to two decimals; exit 1 if not"""
import json, pathlib, sys
from recount_bits import git
REF, D = "8b8fc5e7", "results/2026-12-22_support"; ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "results/paper/core_intervals.json"
# name: file, path to point/lo/hi, sign in the paper (0: both signs stand there), files where it stands
W = {"Llama-2 NTREX, Polish": ("da13_cache.json", ("ntrex | llama2", "per_token", "pol"), 1, "main_8"),
     "Mistral siblings NTREX, no English": ("d2_beside.json", ("ntrex | siblings 7b", "sum"), 1, "main_8"),
     "Llama-2 NTREX, own language against the base": ("da13_cache.json", ("ntrex | llama2", "against_base", "own_language_cheaper"), -1, "main_8"),
     "Llama-2 WMT24++, own language against the base": ("da13_cache.json", ("wmt24pp | llama2", "against_base", "own_language_cheaper"), -1, "main_8"),
     "base-adapted pairs, NTREX, 11": ("d2_eleven.json", ("eleven_pairs", "did"), 1, "main_8 main"),
     "base-adapted pairs, WMT24++, 8": ("d2_beside.json", ("wmt24pp | all", "did"), 1, "main_8 main"),
     "English is the translation, same text": ("direction.json", ("same_text", "surcharge_when_english_is_the_translation"), 1, "main_8 main"),
     "English is the translation, per token": ("direction.json", ("per_token", "surcharge_when_english_is_the_translation"), 1, "main_8 main"),
     "original matters, WMT18": ("direction.json", ("same_text", "direction_effect_wmt18"), 1, "main_8 main"),
     "Ukrainian per token, rule B1": ("../2026-12-22_bits/verdicts.json", ("B1", "ntrex", "a"), 1, "main_8 main"),
     "order, our grid": ("weights.json", ("order",), 1, "main_8 main"), "order, Q4_K_M": ("gguf.json", ("order",), 1, "main_8 main"),
     "order without DE and UK, our grid": ("nbsp_check.json", ("without two others: deu, ukr", "quantized weights against cache"), 1, "main"),
     "order without DE and UK, Q4_K_M": ("nbsp_check.json", ("without two others: deu, ukr", "Q4_K_M against cache"), 1, "main_8 main"),
     "weights Mistral, Ukrainian": ("weights_control_7b.json", ("dearer in Bielik ukr",), 0, "main_8 main")}
if "--check" in sys.argv:
    tex = {f: (ROOT / f"paper/latex/{f}.tex").read_text() for f in ("main_8", "main")}; bad = 0
    for k, r in json.load(open(OUT))["intervals"].items():
        for f in r["where"].split():
            s = [f"${{}}[{lo:.2f}, {hi:.2f}]$".replace("{}", "") for lo, hi in ((r["lo"], r["hi"]), (-r["hi"], -r["lo"]))]; p = f"{abs(r['point']):.2f}"
            if not any(p in t[max(0, t.find(x) - 12):t.find(x)] for t in (tex[f],) for x in s if x in t): bad += 1; print("NOT IN THE TEXT", f, k, p, s[0])
    print(f"{bad} missing"); sys.exit(bool(bad))
out = {}
for k, (f, path, sign, where) in W.items():
    p = "results/2026-12-22_bits/verdicts.json" if f.startswith("..") else f"{D}/{f}"; o = json.loads(git("show", f"{REF}:{p}"))
    for x in path: o = o[x]
    a, b, c = o["point"], o["lo"], o["hi"]; out[k] = dict(point=-a, lo=-c, hi=-b) if sign == -1 else dict(point=a, lo=b, hi=c); out[k].update(file=p, path=" / ".join(path), where=where)
json.dump(dict(commit=REF, intervals=out), open(OUT, "w"), indent=1); print("\n".join(f"{k}: {v['point']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in out.items()))
