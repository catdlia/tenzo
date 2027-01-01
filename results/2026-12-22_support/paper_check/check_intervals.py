#!/usr/bin/env python3
"""Every "$x$ $[lo, hi]$" in a LaTeX file is looked up among the point/lo/hi triples of our result files
(both signs, as printed). Prints the source paths, or the nearest triple when nothing matches.
Usage: check_intervals.py <file.tex> [...]   (run from the repository root)"""
import csv, glob, json, re, sys

T = []
def walk(o, p):
    if isinstance(o, dict):
        k = {x: o[x] for x in o if isinstance(o[x], (int, float)) and not isinstance(o[x], bool)}
        pt = next((k[x] for x in ("point", "loss", "mean", "value", "r", "est") if x in k), None)
        lo = next((k[x] for x in ("lo", "lo95", "low") if x in k), None); hi = next((k[x] for x in ("hi", "hi95", "high") if x in k), None)
        if None not in (pt, lo, hi): T.append((pt, lo, hi, p))
        for x, v in o.items(): walk(v, f"{p}/{x}")
    elif isinstance(o, list):
        if len(o) == 3 and all(isinstance(v, (int, float)) for v in o): T.append((*o, p))
        for i, v in enumerate(o[:400]): walk(v, f"{p}[{i}]") if isinstance(v, (dict, list)) else None
for f in sorted(glob.glob("results/2026-12-22_*/**/*.json", recursive=True)):
    if "/data" in f or "meta" in f: continue
    walk(json.load(open(f)), f.split("results/2026-12-22_")[1])
for f in sorted(glob.glob("results/2026-12-22_*/**/*.csv", recursive=True)):
    if "/data" in f or "/gguf/" in f or "/kv/" in f: continue
    for i, r in enumerate(csv.DictReader(open(f))):
        try: q = [float(r[next(k for k in ks if k in r)]) for ks in (("point", "loss", "delta", "mean"), ("lo", "lo95"), ("hi", "hi95"))]
        except (StopIteration, ValueError, TypeError): continue
        T.append((*q, f"{f.split('results/2026-12-22_')[1]}:{'|'.join(str(v) for v in list(r.values())[:5])}"))
print(len(T), "triples")
N = r"[+-]?\d+(?:\.\d+)?"
for tex in sys.argv[1:]:
    s = re.sub(r"(?m)^%.*$", "", open(tex).read()); bad = 0; print("=====", tex)
    for m in re.finditer(rf"\$(?:r=)?({N})\$ \$\[({N}), ({N})\]\$", s):
        d = [len(g.split(".")[1]) if "." in g else 0 for g in m.groups()]; v = [float(g) for g in m.groups()]
        tol = [0.5 * 10 ** -x + 1e-9 for x in d]
        hit = [t[3] for t in T for u in (t[:3], (-t[0], -t[2], -t[1])) if all(abs(a - b) <= e for a, b, e in zip(u, v, tol))]
        ctx = re.sub(r"\s+", " ", s[max(0, m.start() - 75):m.start()])
        if hit: print("ok ", m.group(0).replace("$", ""), "<=", "; ".join(sorted(set(hit))[:3]), "||", ctx)
        else:
            bad += 1; t = min((max(abs(a - b) for a, b in zip(u, v)), t) for t in T for u in (t[:3], (-t[0], -t[2], -t[1])))
            print("?? ", m.group(0).replace("$", ""), "nearest", [round(x, 4) for x in t[1][:3]], t[1][3], "||", ctx)
    print(bad, "without a source")
