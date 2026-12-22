"""One pass over the token npz of rotation 0 (read only, one file at a time): window sums for the position variants the committed CSVs lack, bytes per language.
python extract.py -> ../tokens_windows.csv.gz (variants a, b, s32; KL, dh_rel, ek, ev, n, nfp, sum p^2), ../bytes.json"""
import csv, gzip, json, pathlib
import numpy as np
import crit as K
RAW = pathlib.Path.home() / "tenzo-refs/bits-raw/all"
PAIRM = {m for p in K.PAIRS for m in p[:2]}
rows = []
for m in [*K.FAM, *sorted(PAIRM - set(K.FAM))]:
    d = next(p for p in RAW.iterdir() if p.name in (m + ".legacy32", m + ".fp32"))
    cnt = {}
    for l in ("eng", *K.LANGS):
        f = d / f"ntrex_{l}.npz"
        if not f.exists():
            continue
        z = np.load(f); w, pos = z["window"].astype(int), z["pos"].astype(int); cnt[l] = np.bincount(w[pos >= 0], minlength=32)
        sch = [(j, s) for j, s in enumerate(z["schemes"]) if s in {f"u{L}" for L in K.GRID}]
        nfp = -z["lp_fp"]; p2 = z["p2"].astype(float) if "p2" in z else np.full(len(w), np.nan)
        q = {k: z[k].astype(float) for k in ("kl", "dh_rel", "ek", "ev")}
        # English needs one aligned variant per partner; partners' counts are read from the ids-independent committed n
        masks = [("a", "", pos >= 0), ("s32", "", pos >= 32)]
        if l == "eng":
            en = (w, pos, nfp, p2, q, sch)
        else:
            lim = np.minimum(cnt["eng"], cnt[l]); masks.append(("b", "", (pos >= 8) & (pos < lim[w])))
            ew, ep, enf, ep2, eq, es = en; mk = (ep >= 8) & (ep < lim[ew])
        def put(lang, partner, var, w, mk, nfp, p2, q, sch):
            c = lambda v: np.bincount(w[mk], weights=v[mk], minlength=32)
            n, a, b = c(np.ones(len(w))), c(nfp), c(p2)
            for j, s in sch:
                k = [c(q[x][j]) for x in ("kl", "dh_rel", "ek", "ev")]
                rows.extend([m, var, lang, partner, s, i, int(n[i]), f"{a[i]:.8g}", f"{b[i]:.8g}", *(f"{x[i]:.8g}" for x in k)] for i in range(32))
        for var, partner, mk1 in masks:
            put(l, partner, var, w, mk1, nfp, p2, q, sch)
        if l != "eng":
            put("eng", l, "b", ew, mk, enf, ep2, eq, es)
    print(m, len(rows), flush=True)
with gzip.open(K.HERE / "tokens_windows.csv.gz", "wt", newline="") as f:
    o = csv.writer(f); o.writerow("model variant lang partner scheme window n nfp p2 kl dh ek ev".split()); o.writerows(rows)
t = json.loads((pathlib.Path.home() / "tenzo-refs/datasets/ntrex128/ntrex_s1v_windows_texts.json").read_text(encoding="utf-8"))["windows"]
ch = K.chars()["ntrex"]
b = {l: [len(x["texts"][l].encode()) for x in t] for l in ("eng", *K.LANGS)}
assert all([len(x["texts"][l]) for x in t] == ch[l].astype(int).tolist() for l in b)
(K.HERE / "bytes.json").write_text(json.dumps(b))
