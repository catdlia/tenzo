"""Side checks of AUDIT_4P.md, all AFTER the data, description only. python audit_extra.py -> ../audit_extra.json
Greek as the reference, the rest predicted by subtraction, the pool with all large models, the pool without instruct models, own share under weights, interval of row D4."""
import contextlib, io as _io, csv, json
import numpy as np
with contextlib.redirect_stdout(_io.StringIO()): import secondref as S      # its tables; rewrites the same secondref.json
from secondref import AL, D, FAM, POOL, B, G, fb, g, one, table, read
R = {}; six = lambda ref: [i for i, l in enumerate(AL) if l not in ("eng", ref)]
def rest(ms, ref, slope=False):
    tot = np.stack([table(D[m], ref, one)[0][:, 0] for m in ms]); n = np.array([[D[m][l, 16][:, 0].sum() for l in AL] for m in ms]); k = np.log(4)
    if slope: k = np.array([np.mean([np.log(D[m][l, 16][:, 1].sum() / D[m][l, 32][:, 1].sum()) for l in AL]) for m in ms])[:, None]
    return tot, tot - np.log(n / n[:, [AL.index(ref)]]) / k
e = rest(POOL, "eng")[1]
for ref in ("deu", "ces", "ell"):
    r = rest(POOL, ref)[1]; o = six(ref); R["reference " + ref] = {"rest of the others": fb(r[:, o].mean(1), POOL), "measured slope": fb(rest(POOL, ref, True)[1][:, o].mean(1), POOL), "predicted by subtraction from the English table": fb(e[:, o].mean(1) - e[:, AL.index(ref)], POOL), "English": fb(r[:, 0], POOL)}
D["gemma-3-27b"], FAM["gemma-3-27b"] = read(G, "results/2026-12-23_big/data/gemma-3-27b-pt.legacy32")
tuned = ("gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "phi-4-mini")
for nm, ms in (("24 models with 27B", list(D)), ("without instruct models", [m for m in POOL if not m.startswith(tuned)])):
    t, r = rest(ms, "eng"); R[nm] = dict(models=len(ms), families=len({FAM[m] for m in ms}), total=fb(t[:, 1:].mean(1), ms), rest=fb(r[:, 1:].mean(1), ms))
def wq(m, l): r = [x for x in csv.DictReader(_io.StringIO(g("show", f"{B}:results/2026-12-22_support/wq_siblings/{m}.legacy32/ntrexwq_{l}.csv"))) if x["scheme"] == "w16"]; return np.log(sum(float(x["kl_sum"]) for x in r) / sum(float(x["n"]) for x in r))
a = {(m, l): wq(m, l) - wq("gemma-2-9b-it", l) for m in ("mamaylm-9b", "bggpt-9b") for l in ("ukr", "bul")}; own, oth = a["mamaylm-9b", "ukr"] + a["bggpt-9b", "bul"], a["mamaylm-9b", "bul"] + a["bggpt-9b", "ukr"]; R["weights 9B, share of own fall, ln KL"] = round(float(-own / (oth - own)), 3)
Z = {}
for r in csv.DictReader(_io.StringIO(g("show", "bb00554:results/2026-12-22_long/data/cure_qwen3-4b/scores.csv"))):
    if r["type"] in ("mk", "mv"): Z.setdefault((*r["run"].split("_", 1), r["type"]), {}).setdefault(int(r["context"]), []).append(float(r["official"]))
A = lambda l, c: np.array([50 * np.mean(Z[l, c, "mk"][k]) + 50 * Z[l, c, "mv"][k][0] for k in sorted(Z[l, c, "mk"])]); d = {l: A(l, "q4_0") - A(l, "f16") for l in ("en", "pl", "uk", "cs")}
x = np.mean([d[l] for l in ("pl", "uk", "cs")], 0) - d["en"]; w = np.random.default_rng(3).multinomial(100, np.ones(100) / 100, 20000) / 100; R["D4"] = [round(float(v), 2) for v in (x.mean(), *np.percentile(w @ x, [2.5, 97.5]))]
(S.H.parent / "audit_extra.json").write_text(json.dumps(R, indent=1)); [print(k, v) for k, v in R.items()]
