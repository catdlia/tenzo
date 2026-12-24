"""Qwen3-8B, NTREX: same-text surcharge with intervals and without each window; D6 slope per model with NLL alone. -> ../qwen8.json"""
import io, json, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): import b1d6 as Z
import crit as K
R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]; full = Z.C
for m in ("qwen3-1.7b", "qwen3-8b", "qwen3-14b"):
    S = Z.load(m, "ntrex"); Z.C = full; T = {l: Z.delta(S, l, True) for l in K.LANGS}; P = np.mean([Z.delta(S, l) for l in K.LANGS], 0)
    W = np.ones((33, 32)); W[np.arange(1, 33), np.arange(32)] = 0; Z.C = W; t = np.mean([Z.delta(S, l, True) for l in K.LANGS], 0); p = np.mean([Z.delta(S, l) for l in K.LANGS], 0); i = int(np.argmax(abs(t[1:] - t[0]))); e = S["eng", 16]; r = e[:, 1] / e[:, 0]
    R[m] = {"same text, mean of seven": ci(np.mean(list(T.values()), 0)), "same text by language": {l: ci(v) for l, v in T.items()}, "per token, mean": ci(P), "most influential window": i, "same text without it": round(float(t[i + 1]), 3), "per token without it": round(float(p[i + 1]), 3), "English KL per token at 16: whole, median window, largest windows": [round(float(e[:, 1].sum() / e[:, 0].sum()), 5), round(float(np.median(r)), 5), {int(k): round(float(r[k]), 4) for k in np.argsort(-r)[:3]}]}
R["D6 slope on NLL alone, by model"] = {m: round(float(np.polyfit(Z.X1[i], Z.Dd[i, :, 0], 1)[0]), 3) for i, m in enumerate(Z.ms)}
(K.HERE / "qwen8.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
