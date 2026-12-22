"""C1: blind replication against rotation 0 of the study. python compare_replication.py KAGGLE_OUT_DIR model [model] -> ../replication_<model>.json"""
import csv, json, pathlib, sys
import numpy as np
import crit as K
RAW = pathlib.Path.home() / "tenzo-refs/bits-raw/all"; LV = (8, 16, 32); B = np.log2(LV)
NAME = {"olmo2": ("olmo-2-1b.fp32", "olmo-2-1b"), "eurollm": ("eurollm-1.7b.legacy32", "eurollm-1.7b")}
def ref(d, l):
    z = np.load(RAW / d / f"ntrex_{l}.npz"); s = list(z["schemes"]); k = z["pos"] >= 0; w = z["window"][k].astype(int); sm = lambda v: np.bincount(w, weights=v[k].astype(float), minlength=32)
    return dict(n=sm(np.ones(len(k))), lp=z["lp_fp"][k], **{f"{f}{L}": sm(z[f][s.index(f"u{L}")]) for f in ("kl", "ek", "ev") for L in LV})
def delta(e, x, lv=LV): y = lambda r: np.log([r[f"kl{L}"].sum() / r["n"].sum() for L in lv]); return float(K.crossing(np.log2(lv), y(x)[None], y(e)[lv.index(16)][None])[0][0] - 4)
for g in sys.argv[2:]:
    d, m = NAME[g]; o = {}; R = {}; Q = {"A": {}, "B": {}}
    for l in ("eng", "ukr", "pol"):
        R[l] = r = ref(d, l); rows = list(csv.DictReader(open(K.HERE / f"replication/frozen/sums_{g}_{l}.csv")))
        for run in "AB":
            q = {"n": np.zeros(32)}
            for z in rows:
                if z["run"] == run and z["L"]:
                    w, L = int(z["window"]), int(float(z["L"])); q["n"][w] = float(z["n_scored"])
                    for f, c in (("kl", "kl_sum"), ("ek", "relk_sum"), ("ev", "relv_sum")): q.setdefault(f"{f}{L}", np.zeros(32))[w] = float(z[c])
            Q[run][l] = q
        z = np.load(pathlib.Path(sys.argv[1]) / f"tokens_{g}_{l}.npz"); lp = z["logp"][list(z["schemes"]).index("fp")]; q = Q["A"][l]; assert (q["n"] == r["n"]).all()

        o[l] = dict(fp_dlogp=None if lp is None or lp.shape != r["lp"].shape else [float(np.percentile(abs(lp - r["lp"]), 99.9)), float(abs(lp - r["lp"]).max())])
        for L in LV:
            v = q[f"kl{L}"] - r[f"kl{L}"]; o[l][f"L{L}"] = dict(ln_kl=float(np.log(q[f"kl{L}"].sum() / r[f"kl{L}"].sum())), max_window_ln=float(abs(np.log(q[f"kl{L}"] / r[f"kl{L}"])).max()), windows_over_1pct=int((abs(np.log(q[f"kl{L}"] / r[f"kl{L}"])) > .01).sum()),
                t=float(v.mean() / v.std(ddof=1) * 32 ** .5), ek=float(q[f"ek{L}"].sum() / r[f"ek{L}"].sum()), ev=float(q[f"ev{L}"].sum() / r[f"ev{L}"].sum()))
    rot = [delta(*[ref(d + s, l) for l in ("eng", "ukr")]) for s in ("", ".rot1", ".rot2")]; s = max(rot) - min(rot)
    for l in ("ukr", "pol"):
        a, b, r = delta(Q["A"]["eng"], Q["A"][l]), delta(Q["B"]["eng"], Q["B"][l]), delta(R["eng"], R[l]); o["delta_" + l] = dict(reference=r, A=a, B=b, A64=delta(Q["A"]["eng"], Q["A"][l], (8, 16, 32, 64)), diff_A=a - r, within_003=abs(a - r) <= .03, diff_B=b - r, B_ok=abs(b - r) <= max(.03, s))
    o["rotation_spread_ukr"] = dict(deltas=rot, s=s); (K.HERE / f"replication_{m}.json").write_text(json.dumps(o, indent=1))
    for k, v in o.items(): print(m, k, json.dumps(v if "fp_dlogp" not in v else {a: (b if not isinstance(b, dict) else {x: round(y, 5) for x, y in b.items()}) for a, b in v.items()}))
