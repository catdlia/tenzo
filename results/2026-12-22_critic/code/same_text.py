"""Correction of words.py (23.12): the same comparison per same text (sum over parallel windows), since translations differ in the number of words. python same_text.py"""
import csv, json
import numpy as np
import crit as K, variants as V
T, C = V.table(), K.draws(5000); w = json.loads((K.SUP / "ids_meta.json").read_text())["words"]["ntrex"]
ms = K.LEVEL12; q = lambda m, l: C @ T[m]["a", l, "", "u16"]["kl"]; rows = []
tk = lambda m, l: T[m]["a", l, "", "u16"]["n"].sum()
R = np.stack([[np.log(q(m, l) / q(m, "eng")) for l in K.LANGS] for m in ms])
print("lang  KL of the 32 windows, median model | ratio to EN, geometric mean over families [95 %] | of it tokens | per token")
print("EN", round(float(np.median([q(m, "eng")[0] for m in ms])), 2), "tokens", round(float(np.median([tk(m, "eng") for m in ms])), 2))
for j, l in enumerate((*K.LANGS, "all")):
    v = R.mean(1) if l == "all" else R[:, j]; a = np.exp(K.fam_boot(v, ms)); t = np.array([[np.log(tk(m, x) / tk(m, "eng")) for x in K.LANGS] for m in ms]); t = t.mean(1) if l == "all" else t[:, j]; f = np.exp(np.mean([t[g].mean() for g in K.families(ms)]))
    print(l, "" if l == "all" else round(float(np.median([q(m, l)[0] for m in ms])), 2), "x%.2f [%.2f, %.2f]" % tuple(a), "tokens x%.2f" % f, "per token x%.2f" % (a[0] / f), "cells < 1:", int((R[:, j, 0] < 0).sum()) if l != "all" else int((R[..., 0] < 0).sum()))

print("words of the same text against English:", {l: round(sum(w[l]) / sum(w["eng"]), 3) for l in K.LANGS})
