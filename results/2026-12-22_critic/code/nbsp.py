"""No-break spaces (U+00A0) in the windows: count, tokens, and the Polish surcharge in windows 0-22 against 23-31. No text is printed. python nbsp.py TOKENIZER_JSON(llama2 group) -> ../nbsp.json"""
import csv, io, json, subprocess, sys
import numpy as np
from tokenizers import Tokenizer
import crit as K
from secondref_io import git_show as g
B = "origin/claude/2026-12-22-bits"; D = f"{B}:results/2026-12-22_support/"; tok = Tokenizer.from_file(sys.argv[1]); AL = ("eng", *K.LANGS); R = {}
for c, d in (("ntrex", "ids"), ("wmt24pp", "wmt24pp/ids")):
    for l in AL:
        try: raw = g(f"{D}{d}/{c}_llama2_{l}.ids")
        except subprocess.CalledProcessError: raw = g(f"{B}:results/2026-12-22_bits/{d}/{c}_llama2_{l}.ids")
        I = [list(map(int, r.split()))[1:] for r in raw.splitlines()]; T = [tok.decode(i, skip_special_tokens=False) for i in I]; n = [t.count("\u00a0") for t in T]
        e = lambda t: len(tok.encode(t, add_special_tokens=False).ids); a, b = sum(map(e, T)), sum(e(t.replace("\u00a0", " ")) for t in T); assert a == sum(map(len, I)), (c, l, a, sum(map(len, I)))
        R[f"{c} {l}"] = dict(nbsp=sum(n), windows=sum(x > 0 for x in n), last_window=max([i for i, x in enumerate(n) if x], default=None), in_0_22=sum(n[:23]), tokens=a, bits=round(.5 * np.log2(a / b), 3))
names = subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", B], capture_output=True, text=True, check=True).stdout.split(); S = {}
for f in names:
    if "/data/" in f and f.endswith(".legacy32/windows.csv"):
        m = f.split("/")[-2].split(".legacy32")[0]
        for r in csv.DictReader(io.StringIO(g(f"{B}:{f}"))):
            if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": S.setdefault(m, {}).setdefault((r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"])
ms = [m for m in S if all((l, 16) in S[m] for l in AL) and all(np.isfinite(v).all() for v in S[m].values()) and "bielik" not in m]; rng = np.random.default_rng(3)
def W(w, k=2000): C = np.zeros((k + 1, 32)); C[0, w] = 1; np.add.at(C, (np.repeat(np.arange(1, k + 1), len(w)), rng.choice(w, (k, len(w))).ravel()), 1); return C
Wa, Wb = W(np.arange(23)), W(np.arange(23, 32))
def delta(s, l, C, text): G = [x for x in K.GRID if (l, x) in s]; f = lambda a, x: np.log((C @ s[a, x][:, 1]) / (1 if text else C @ s[a, x][:, 0])); return K.crossing(np.log2(G), np.stack([f(l, x) for x in G], -1), f("eng", 16))[0] - 4
R["models"] = ms; clean = ("deu", "bul", "ukr", "tur", "ell")
for text in (False, True):
    d = {l: np.mean([delta(S[m], l, Wa, text) - delta(S[m], l, Wb, text) for m in ms], 0) for l in K.LANGS}; o = np.mean([d[l] for l in clean], 0); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
    R["same text" if text else "per token"] = {"each language, 0-22 minus 23-31": {l: ci(v) for l, v in d.items()}, "pol against five clean languages": ci(d["pol"] - o), "ces against five clean languages": ci(d["ces"] - o)}
(K.HERE / "nbsp.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
