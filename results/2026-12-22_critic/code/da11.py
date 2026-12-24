"""D-A11 (core 4c567f3a): second count from the raw window files; own reading, own bootstrap. -> ../da11.json"""
import csv, io, json, subprocess, tarfile
import numpy as np
import crit as K
B, S = "4c567f3a", "results/2026-12-22_support/"; NB = 10000; LV = K.GRID; X = ("ces", "deu", "tur", "pol", "ukr"); F3 = ("ces", "deu", "tur")
MS = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it", "granite-3.3-2b", "falcon3-3b", "phi-4-mini"); T975 = {5: 2.570582, 4: 2.776445}
top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
tf = tarfile.open(fileobj=io.BytesIO(subprocess.run(["git", "-C", top, "archive", B, S + "wmtrev/data", *(f"{S}data/{m}.{'fp32' if m[:4] == 'tiny' else 'legacy32'}" for m in MS)], capture_output=True, check=True).stdout)); N = {f.name: f for f in tf if f.isfile()}
txt = lambda p: io.StringIO(tf.extractfile(N[p]).read().decode()); R = {"gates": {}}; D = {}
for m in MS:
    d = next(p for p in N if p.startswith(f"{S}wmtrev/data/{m}.") and p.endswith("meta.json"))[:-9]; meta = json.load(txt(d + "meta.json")); bad = []; diff = []
    for p in [p for p in N if p.startswith(d) and p.endswith(".csv")]:
        c, l = p[len(d):-4].split("_"); a = {}
        for r in csv.DictReader(txt(p)): a.setdefault(r["scheme"], np.full((32, 3), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"]), -float(r["lp_fp_sum"])
        k = [a[f"u{L}"][:, 1].sum() for L in LV]; bad += [] if all(np.isfinite(v).all() for v in a.values()) and np.all(np.diff(k) < 0) and all(np.array_equal(v[:, 0], a["fp"][:, 0]) for v in a.values()) else [p]
        D[m, c, l] = {L: a[f"u{L}"] for L in LV}
    sup = next(p for p in N if p.startswith(f"{S}data/{m}.") and p.endswith("windows.csv")); old = json.load(txt(sup[:-11] + "meta.json")); q = {}
    for r in csv.DictReader(txt(sup)):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"] in {f"u{L}" for L in LV} and r["lang"] in ("eng", *X): q.setdefault((r["lang"], int(r["scheme"][1:])), np.full((32, 3), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"]), float(r["nfp"])
    for l in ("eng", *X): D[m, "ntrex", l] = {L: q[l, L] for L in LV}
    R["gates"][m] = dict(files=len([1 for a in D if a[0] == m and a[1] != "ntrex"]), bad=bad, eager_max_kl=max(v["eager_mean_kl"] for v in meta["runs"].values()), same_revision_as_ntrex=meta["revision"] == old.get("revision"))
CS = ("ntrex", "fwd18", *(f"rev{l}" for l in X)); C = {c: K.draws(NB, seed=100 + i) for i, c in enumerate(CS)}
def dl(m, c, l, text, W, tgt=16): f = lambda a, L: np.log((W @ a[L][:, 1]) / (1 if text else W @ a[L][:, 0])); s, e = D[m, c, l], D[m, c, "eng"]; b, out = K.crossing(np.log2(LV), np.stack([f(s, L) for L in LV], -1), f(e, tgt)); return b - np.log2(tgt), out[0]
ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def boot(v): pick = np.random.default_rng(7).integers(0, len(v), (NB, len(v))); return ci(np.r_[v[:, 0].mean(), v[pick, np.arange(1, NB + 1)[:, None]].mean(1)])
def tint(p): h = T975[len(p) - 1] * p.std(ddof=1) / len(p) ** .5; return [round(float(x), 3) for x in (p.mean(), p.mean() - h, p.mean() + h)]
def verd(rev, nt): a, b = boot(rev), boot(rev - nt / 2); return "лишається" if a[1] > 0 and b[1] > 0 else "мова оригіналу" if a[2] < 0 else "слабшає" if b[2] < 0 else "невизначено"
for text in (True, False):
    o = R["same text" if text else "per token"] = {}; g = lambda k, l: "ntrex" if k == "ntrex" else "fwd18" if k == "fwd" else f"rev{l}"; Z = {k: np.stack([[dl(m, g(k, l), l, text, C[g(k, l)])[0] for l in ls] for m in MS]) for k, ls in (("rev", X), ("ntrex", X), ("fwd", F3))}; Z["rev18"] = Z["rev"][:, :3]; M = {k: v.mean(1) for k, v in Z.items()}
    o["verdict"] = verd(M["rev"], M["ntrex"])
    for n, v in (("rev", M["rev"]), ("ntrex", M["ntrex"]), ("rev - ntrex/2", M["rev"] - M["ntrex"] / 2), ("rev - ntrex", M["rev"] - M["ntrex"]), ("fwd18 - rev18", M["fwd"] - M["rev18"])): o[n] = dict(bootstrap=boot(v), t_over_models=tint(v[:, 0]), by_model=[round(float(x), 3) for x in v[:, 0]])
    o["cells of rev below zero, of 30"] = int((Z["rev"][:, :, 0] < 0).sum()); o["cells outside the grid"] = int(sum(dl(m, g(k, l), l, text, C["ntrex"][:1])[1] for m in MS for k, ls in (("rev", X), ("ntrex", X), ("fwd", F3)) for l in ls))
    o["without a language"] = {l: verd(np.delete(Z["rev"], i, 1).mean(1), np.delete(Z["ntrex"], i, 1).mean(1)) for i, l in enumerate(X)}; o["without a model"] = {m: verd(np.delete(M["rev"], i, 0), np.delete(M["ntrex"], i, 0)) for i, m in enumerate(MS)}
    o["fwd18 - rev18 by language"] = {l: ci((Z["fwd"][:, i] - Z["rev18"][:, i]).mean(0)) for i, l in enumerate(F3)}; o["fwd18 - rev18 without a model"] = {m: boot(np.delete(M["fwd"] - M["rev18"], i, 0)) for i, m in enumerate(MS)}; o["rev by language"] = {l: ci(Z["rev"][:, i].mean(0)) for i, l in enumerate(X)}
    o["target 8 and 32 levels: rev, ntrex"] = {t: [round(float(np.mean([dl(m, g(k, l), l, text, C["ntrex"][:1], t)[0][0] for m in MS for l in X])), 3) for k in ("rev", "ntrex")] for t in (11, 23)}
tok = {k: np.array([[np.log(D[m, c(l), l][16][:, 0].sum() / D[m, c(l), "eng"][16][:, 0].sum()) / np.log(4) for l in X] for m in MS]) for k, c in (("rev", lambda l: f"rev{l}"), ("ntrex", lambda l: "ntrex"))}; R["token part, 1/2 log2"] = {k: round(float(v.mean()), 3) for k, v in tok.items()}
(K.HERE / "da11.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
for k, v in R.items(): print("==", k); [print("  ", a, json.dumps(b, ensure_ascii=False)) for a, b in v.items()]
