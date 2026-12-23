"""C8: gain of the English plan promised by the sensitivities alone. python forecast.py DIR_OF_MODEL  (reads only sens_ntrex_eng.csv) -> ../forecast_<model>.json"""
import csv, datetime, json, pathlib, sys
import numpy as np
D = pathlib.Path(sys.argv[1]); BIT = [2, 3, 4, 5, 6, 7, 9]; k = {}
for z in csv.DictReader(open(D / "sens_ntrex_eng.csv")):
    if int(z["window"]) < 16: a = k.setdefault(z["scheme"], [0, 0]); a[0] += float(z["kl_sum"]); a[1] += float(z["n"])
n = 1 + max(int(s[1:].split(":")[0]) for s in k); T = []
for e in [f"{c}{i}" for c in "KV" for i in range(n)]:
    v = {L: np.log(k[f"{e}:{L}"][0] / k[f"{e}:{L}"][1]) for L in (2, 4, 8, 16, 64)}
    v[32] = v[16] + (v[64] - v[16]) * np.log(31 / 15) / np.log(63 / 15); v[256] = v[64] - 2 * np.log(255 / 63); T.append(np.minimum.accumulate(np.exp([v[L] for L in (2, 4, 8, 16, 32, 64, 256)])))
best = {0: 0.0}
for r in T:
    new = {}
    for b, c in best.items():
        for w, x in zip(BIT, r):
            if b + w <= 5 * len(T) and c + x < new.get(b + w, np.inf): new[b + w] = c + x
    best = new
p = float(np.log(sum(r[3] for r in T) / min(best.values()))); seen = sorted(f.name for g in ("first_*", "test_*") for f in D.glob(g))
o = dict(model=D.name, p=round(p, 4), band_english=[round(p - max(.1, .15 * p), 3), round(p + max(.1, .15 * p), 3)], slavic="g < 0.15" if p < .1 else f"g >= {0.6 * p:.3f}", computed=datetime.datetime.now().isoformat(timespec="minutes"), test_files_present=seen)
(pathlib.Path(__file__).parent.parent / f"forecast_{D.name}.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o))
