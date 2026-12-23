"""Review round 4: is the weak match of Q8_0 / Q6_K with the cache only noise of the measurement? python reliability.py GGUF_DIR -> ../reliability.json
Order of seven languages on one random half of the windows against the other half (200 splits), Spearman-Brown to the full 32 windows; r with the cache divided by sqrt(rel_format * rel_cache)."""
import json, sys
import numpy as np
import da7 as A, crit as K, variants as V
from da7 import MS, LG, Q, T, corr, half, per
S = {m: A.read(m) for m in MS}; g = np.random.default_rng(4); W = np.stack([g.permuted(np.arange(32)) < 16 for _ in range(200)]).astype(float)
F = lambda q, w: np.stack([np.stack([half(per(S[m][l, q], w), per(S[m]["eng", q], w)) for l in LG]) for m in MS]); Kc = lambda w: V.delta(T, MS, w)[0]; one = np.ones((1, 32)); R = {}
def rel(f): r = corr(f(W), f(1 - W)).mean(1); return 2 * r / (1 + r)
rc = rel(Kc); R["cache"] = dict(zip(MS, np.round(rc, 3).tolist()))
for q in Q:
    a = rel(lambda w: F(q, w)); r = corr(F(q, one), Kc(one))[:, 0]; c = r / np.sqrt(a * rc); R[q] = dict(reliability=dict(zip(MS, np.round(a, 3).tolist())), r_mean=round(float(r.mean()), 3), corrected_mean=round(float(c.mean()), 3), english_kl_per_token=[float(f"{per(S[m]['eng', q], one)[0]:.2g}") for m in MS])
X = np.stack([F(q, one)[..., 0] for q in Q]); R["r between formats, mean of models"] = {f"{Q[i]} {Q[j]}": round(float(corr(X[i][..., None], X[j][..., None]).mean()), 2) for i in range(6) for j in range(i + 1, 6)}
(K.HERE / "reliability.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
