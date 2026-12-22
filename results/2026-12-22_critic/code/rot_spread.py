"""C6: premium of UK on NTREX windows 16-31 under the rotations that exist, all other models -> ../rot_spread.json"""
import json, pathlib, re
import numpy as np
R = pathlib.Path.home() / "tenzo-refs/bits-raw/all"; o = {}
def kl(d, l):
    z = np.load(R / d / f"ntrex_{l}.npz"); s = list(z["schemes"]); k = (z["pos"] >= 0) & (z["window"] >= 16); return [float(np.log(z["kl"][s.index(f"u{L}")][k].astype(float).mean())) for L in (8, 16, 32)]
for b in sorted({re.sub(r"\.rot\d", "", p.name) for p in R.glob("*.rot*")}):
    v = []
    for r in ("", ".rot1", ".rot2"):
        if all((R / (b + r) / f"ntrex_{l}.npz").exists() for l in ("eng", "ukr")):
            e, c = kl(b + r, "eng")[1], kl(b + r, "ukr"); v.append(round((c[1] - e) / (c[1] - c[2] if c[1] > e else c[0] - c[1]), 3))
    o[b] = dict(premium_ukr=v, spread=round(max(v) - min(v), 3))
s = [np.std(x["premium_ukr"], ddof=1) for x in o.values()]; o["pooled_sd"] = round(float(np.sqrt(np.mean(np.square(s)))), 3)
(pathlib.Path(__file__).parent.parent / "rot_spread.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o))
