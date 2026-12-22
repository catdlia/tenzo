"""Description, no verdict (request of 22.12 18:10): the surcharge in words. KL at L = 16 per 100 words, NTREX, not adapted models. python words.py -> ../words.csv"""
import csv, json
import numpy as np
import crit as K, variants as V
T, C = V.table(), K.draws(5000); w = json.loads((K.SUP / "ids_meta.json").read_text())["words"]["ntrex"]
ms = K.LEVEL12; q = lambda m, l: 100 * (C @ T[m]["a", l, "", "u16"]["kl"]) / (C @ np.array(w[l], float)); rows = []
tk = lambda m, l: T[m]["a", l, "", "u16"]["n"].sum() / sum(w[l])
R = np.stack([[np.log(q(m, l) / q(m, "eng")) for l in K.LANGS] for m in ms])
for i, m in enumerate(ms): rows += [[m, l, f"{q(m, l)[0]:.4f}", f"{tk(m, l):.3f}", "" if l == "eng" else f"{np.exp(R[i, K.LANGS.index(l), 0]):.3f}"] for l in ("eng", *K.LANGS)]
with open(K.HERE / "words.csv", "w", newline="") as f: o = csv.writer(f); o.writerow("model lang kl_nats_per_100_words tokens_per_word ratio_to_eng".split()); o.writerows(rows)
print("lang  KL/100 words, median model | ratio to EN, geometric mean over families [95 %] | of it tokens per word | per token")
print("EN", round(float(np.median([q(m, "eng")[0] for m in ms])), 2), "tokens/word", round(float(np.median([tk(m, "eng") for m in ms])), 2))
for j, l in enumerate((*K.LANGS, "all")):
    v = R.mean(1) if l == "all" else R[:, j]; a = np.exp(K.fam_boot(v, ms)); t = np.array([[np.log(tk(m, x) / tk(m, "eng")) for x in K.LANGS] for m in ms]); t = t.mean(1) if l == "all" else t[:, j]; f = np.exp(np.mean([t[g].mean() for g in K.families(ms)]))
    print(l, "" if l == "all" else round(float(np.median([q(m, l)[0] for m in ms])), 2), "x%.2f [%.2f, %.2f]" % tuple(a), "tokens x%.2f" % f, "per token x%.2f" % (a[0] / f), "cells < 1:", int((R[:, j, 0] < 0).sum()) if l != "all" else int((R[..., 0] < 0).sum()))
