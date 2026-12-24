"""A9v of the paper: its pool with Qwen3-8B, 20 models, 13 families. -> ../pool20.json"""
import contextlib, io, json
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): import secondref as S
m8 = "qwen3-8b.legacy32"; B = "744cfe79"; T, F = S.read(B, f"results/2026-12-22_bits/data/{m8}"); S.D[m8], S.FAM[m8] = T, F; R = {}
for nm, ms in (("19 models", list(S.POOL)), ("20 models", [*S.POOL, m8])):
    tot = np.stack([S.table(S.D[m], "eng", S.one)[0][1:, 0] for m in ms]); per = np.stack([S.table(S.D[m], "eng", S.one, True)[0][1:, 0] for m in ms]); tok = np.array([[np.log(S.D[m][l, 16][:, 0].sum() / S.D[m]["eng", 16][:, 0].sum()) / np.log(4) for l in S.AL[1:]] for m in ms]); rest = tot - tok; u = S.AL[1:].index("ukr")
    R[nm] = {"families": len({S.FAM[m] for m in ms}), **{k: {"seven": S.fb(v.mean(1), ms), "ukr": S.fb(v[:, u], ms), "below zero": int((v < 0).sum()), "of": v.size} for k, v in dict(total=tot, tokens=tok, rest=rest, per_token=per).items()}}
(S.H.parent / "pool20.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
