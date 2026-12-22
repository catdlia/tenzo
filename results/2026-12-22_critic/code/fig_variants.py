"""python fig_variants.py -> ../fig_variants.{png,pdf}: in how many variants of the closed list each claim holds"""
import csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import crit as K
N = [("D6", "D6: slope on NLL, tokens in the model"), ("D6_lang", "D6 with language constants"), ("D1", "D1: undeclared dearer"), ("D1_lang", "D1 with language constants"), ("level_per_token", "surcharge per token > 0"), ("text_rest", "same text, beyond token count > 0"),
     ("D2_did", "D2: difference of drops (2 pairs, interim)"), ("D6_notok", "D6 without the token term"), ("D6_minus_noise", "D6 after removing output uncertainty"), ("D2_drop", "D2: the drop itself (2 pairs, interim)")]
R = list(csv.DictReader(open(K.HERE / "variants.csv")))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True, constrained_layout=True)
for a, kinds, t in ((ax[0], ("grid",), "Grid: target L, positions, pooling, unit of NLL"), (ax[1], ("drop_language", "drop_family", "drop_model"), "Leave out one language, family or model")):
    for i, (c, _) in enumerate(N):
        r = [x for x in R if x["claim"] == c and x["kind"] in kinds and x["holds"] != "" and not (c == "D6_lang" and "byte" in x["variant"])]
        k = sum(x["holds"] == "1" for x in r); s = k / len(r)
        a.barh(i, 1, color="#e9e8e4", height=.62); a.barh(i, s, color="#2a78d6", height=.62); a.text(1.02, i, f"{k}/{len(r)}", va="center", fontsize=8)
    a.set(xlim=(0, 1.16), xlabel="share of variants in which the claim holds"); a.set_title(t, fontsize=9, loc="left"); a.set_xticks([0, .5, 1]); [a.spines[z].set_visible(False) for z in ("top", "right", "left")]; a.tick_params(axis="y", length=0)
ax[0].set_yticks(range(len(N)), [n for _, n in N], fontsize=8); ax[0].invert_yaxis()
for e in ("png", "pdf"): fig.savefig(K.HERE / f"fig_variants.{e}", dpi=160)
