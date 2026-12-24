"""Audit of the eight-page plan, two more numbers: all models with Qwen3-8B (25), and the 9B placebo without its Turkish window. -> ../audit8b.json"""
import contextlib, io, json, itertools
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): import secondref as S
R = {}; q = "qwen3-8b.legacy32"; S.D[q], S.FAM[q] = S.read("744cfe79", f"results/2026-12-22_bits/data/{q}"); g27 = "gemma-3-27b-pt.legacy32"; S.D[g27], S.FAM[g27] = S.read(S.G, f"results/2026-12-23_big/data/{g27}")
for nm, ms in (("24 without Qwen3-8B", [m for m in S.D if m != q]), ("25 with it", list(S.D))):
    tot = np.stack([S.table(S.D[m], "eng", S.one)[0][1:, 0] for m in ms]); tok = np.array([[np.log(S.D[m][l, 16][:, 0].sum() / S.D[m]["eng", 16][:, 0].sum()) / np.log(4) for l in S.AL[1:]] for m in ms]); m7 = tot.mean(1)
    R[nm] = dict(models=len(ms), families=len({S.FAM[m] for m in ms}), total=S.fb(m7, ms), rest=S.fb((tot - tok).mean(1), ms), models_below_0_1={m: round(float(v), 3) for m, v in zip(ms, m7) if v < .1})
P = {m: S.read(S.G, f"results/2026-12-23_big/data_9b/{m}.legacy32")[0] for m in ("mamaylm-9b", "bggpt-9b")}; U = [S.AL.index(l) for l in ("deu", "ces", "pol", "tur", "ell")]
for nm, w in (("all", S.one), ("without window 3", np.array([[0. if i == 3 else 1. for i in range(32)]]))):
    a, b = (S.table(P[m], "eng", w, True)[0][:, 0] for m in ("mamaylm-9b", "bggpt-9b")); d = b - a; R["9B NTREX, " + nm] = dict(placebo=round(float(max(abs(d[i] - d[j]) / 2 for i, j in itertools.combinations(U, 2))), 3), effect=round(float((d[S.AL.index("ukr")] - d[S.AL.index("bul")]) / 2), 3))
(S.H.parent / "audit8b.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
