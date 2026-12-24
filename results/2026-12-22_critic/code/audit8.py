"""Audit of the eight-page plan (paper 70e76268): table 1 against own recounts, and the numbers nobody but paper had counted. -> ../audit8.json"""
import contextlib, csv, io, json, re
import numpy as np
import crit as K
from secondref_io import git_show as g
with contextlib.redirect_stdout(io.StringIO()): import b1d6 as Z
P, H = "70e76268:paper/latex/generated/", K.HERE; R = {}; C = K.draws(10000); J = lambda f: json.loads((H / f).read_text()); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
# table 1
rows = [re.sub(r"\\mathbf|\\rlap\{.*?\}\$?\}?|[{}$]|\^|\\dagger", "", r) for r in g(P + "tab_siblings.tex").splitlines() if "NTREX" in r or "WMT24" in r]; bad, n = [], 0
CD = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); cw = J("ctrlw.json")["surcharge"]; SRC = [("sib3_4b.json", "ntrex"), ("sib3_4b.json", "wmt24pp"), "sibw_4b.json", ("sib3_9b.json", "ntrex"), ("sib3_9b.json", "wmt24pp"), "sibw_9b.json", ("sib3_7b.json", "ntrex"), ("sib3_7b.json", "wmt24pp"), "w7"]; out = []
for r, s in zip(rows, SRC):
    c = [x.strip().rstrip("\\ ") for x in r.split("&")]; num = lambda x: float(x) if x and x != "--" else None; t = {l: num(c[2 + i]) for i, l in enumerate(CD)}; ef = [float(x) for x in re.findall(r"-?\d+\.\d+", c[9])]; own = {}
    if isinstance(s, tuple):
        d = J(s[0])[s[1]]; a, b = d["surcharge"].values(); own = {l: b[l][0] - a[l][0] for l in CD}; e, pb = d["mean"], d["2 placebo"]["largest"]
    elif s == "w7": own = {l: -v[0] for l, v in cw["difference Bielik minus LeoLM"].items()}; e, pb = cw["effect"], max(v[0] for v in cw["contrasts"].values())
    else: e, pb = None, None; out.append([s, json.dumps(J(s))[:420]])
    for l, v in own.items():
        if t[l] is not None: n += 1; bad += [] if abs(t[l] - v) < .0101 else [[str(s), l, t[l], round(v, 3)]]
    if e: n += 4; bad += [] if max(abs(x - y) for x, y in zip(ef, e)) < .0101 and abs(float(c[10].rstrip("\\ ")) - pb) < .0101 else [[str(s), "effect", ef, e, c[10], pb]]
R["table 1"] = dict(compared=n, bad=bad)
# table 2: token share per model on the ln KL scale
T2 = {}
for r in g(P + "tab_text_cost.tex").splitlines():
    c = [x.strip() for x in r.split("&")]
    if len(c) == 6 and c[1][0].isdigit(): T2[c[0]] = [round(float(np.log(float(c[1])) / np.log(float(c[i]))), 2) for i in (2, 3, 4)]
R["token share in ln KL: cache, weights, Q4_K_M"] = T2
# Qwen3 at 8 levels, exact: English target 8
def dl(S, l, W, t): G = [x for x in K.GRID if (l, x) in S]; f = lambda a, x: np.log(W @ S[a, x][:, 1]); return K.crossing(np.log2(G), np.stack([f(l, x) for x in G], -1), f("eng", t))[0] - np.log2(t)
S = Z.load("qwen3-8b", "ntrex"); R["Qwen3-8B, same text"] = {t: ci(np.mean([dl(S, l, C, t) for l in K.LANGS], 0)) for t in (8, 11, 16, 23, 32)}
# A11: five models with both corpora
FM = {"gemma-2-2b-it": "Gemma-2", "gemma-2-9b-it": "Gemma-2", "gemma-3-4b-it": "Gemma-3", "mistral-7b": "Mistral", "tinyllama-1.1b": "TinyLlama"}; one = np.ones((1, 32)); A = {c: {m: Z.load(m, c) for m in FM} for c in ("ntrex", "wmt24pp")}
R["A11"] = {c: {l: round(float(np.mean([np.mean([dl(A[c][m], l, one, 16)[0] for m in FM if FM[m] == f]) for f in sorted(set(FM.values()))])), 3) for l in ("pol", "ces")} for c in A}
# the same number of tokens in both siblings and in their base
R["tokens equal between siblings"] = {}
import subprocess
N = subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", "origin/claude/2026-12-22-bits"], capture_output=True, text=True).stdout.split(); N += [x for x in subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", "origin/claude/2026-12-23-big"], capture_output=True, text=True).stdout.split()]
for a, b in (("mamaylm-4b", "bggpt-4b"), ("mamaylm-9b", "bggpt-9b"), ("bielik-7b", "leolm-7b")):
    with contextlib.suppress(StopIteration): x, y = Z.load(a, "ntrex"), Z.load(b, "ntrex"); R["tokens equal between siblings"][a] = all(np.array_equal(x[l, 16][:, 0], y[l, 16][:, 0]) for l in ("eng", *K.LANGS))
R["other weights files"] = out; (H / "audit8.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in R.items()]
