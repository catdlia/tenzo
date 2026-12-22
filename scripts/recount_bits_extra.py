"""Exploratory and secondary checks on the bits data; uses recount_bits.py. Run from the repository root.
1) delta(16) by rotation; 2b) Ukrainian minus German; 2) B1 without SmolLM3; 3) KL agreement between FLORES-32 and 48 other windows (B-A2, item 7)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, collections, csv, io, recount_bits as rb
ref = rb.git("rev-parse", "origin/claude/2026-12-22-bits").strip(); M = rb.load(ref); print("ref", ref[:7])
mult = lambda n, seed: np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(seed).integers(0, n, (10000, n))]).astype(float)
W, W48, one = mult(32, 0), mult(48, 1), np.ones((1, 32)); q = lambda v: "[%+.3f,%+.3f]" % tuple(np.nanpercentile(v, [2.5, 97.5]))
raw = {}
for m in M:
    for r in "12":
        try: t = rb.git("show", f"{ref}:{rb.D}/{m}.rot{r}/windows.csv")
        except Exception: continue
        T = collections.defaultdict(list)
        for x in csv.DictReader(io.StringIO(t)): T[x["corpus"], x["variant"], x["lang"], x["partner"], x["scheme"]].append((int(x["window"]), float(x["n"]), float(x["kl"])))
        raw[m, r] = {k: np.array(sorted(v))[:, 1:] for k, v in T.items()}
print("\n1) delta_UK(16) by rotation: r0 r1 r2 | spread | mean of three curves")
for c in ("ntrex", "flores"):
    for m in M:
        if (m, "1") not in raw or (c, "a", "ukr", "", "u16") not in M[m]["T3"]: continue
        only = {k: v for k, v in M[m]["T"].items() if k in M[m]["T3"]}  # same L grid for every rotation
        d = [rb.delta(t, c, "a", "ukr", 16, one)[0][0] for t in (only, raw[m, "1"], raw[m, "2"])]
        print(c, m, *("%+.3f" % x for x in d), "| %.3f |" % (max(d) - min(d)), "%+.3f" % rb.delta(M[m]["T3"], c, "a", "ukr", 16, one)[0][0])
print("\n2) B1 without one family (three rotations where they exist)")
for c in ("ntrex", "flores"):
    for v in "ab":
        ms = [m for m in M if M[m]["pool"] and (c, v, "ukr", "" if v == "a" else "ukr", "u16") in M[m]["T"]]; P, B = [], []
        for m in ms:
            T = rb.table(M[m], c, v, "ukr", 16); P.append(rb.delta(T, c, v, "ukr", 16, one)[0][0]); B.append(rb.delta(T, c, v, "ukr", 16, W)[0])
        P, B = np.array(P), np.stack(B)
        for drop in [None, *ms]:
            k = [i for i, m in enumerate(ms) if m != drop]; i = np.random.default_rng(1).integers(0, len(k), (10000, len(k)))
            print(c, v, "without", drop, "%+.3f" % P[k].mean(), q(np.take_along_axis(B[k].T, i, 1).mean(1)))
print("\n2b) Ukrainian minus German at L=16, rotation 0 for both")
for c in ("ntrex", "flores"):
    for v in "ab":
        ms = [m for m in M if M[m]["pool"] and (c, v, "deu", "" if v == "a" else "deu", "u16") in M[m]["T"]]
        P = np.array([np.subtract(*[rb.delta(M[m]["T"], c, v, l, 16, one)[0][0] for l in ("ukr", "deu")]) for m in ms]); B = np.stack([np.subtract(*[rb.delta(M[m]["T"], c, v, l, 16, W)[0] for l in ("ukr", "deu")]) for m in ms])
        for drop in (None, "smollm3-3b.legacy32"):
            k = [i for i, m in enumerate(ms) if m != drop]; i = np.random.default_rng(1).integers(0, len(k), (10000, len(k)))
            print(c, v, "without", drop, "n=%d" % len(k), "%+.3f" % P[k].mean(), q(np.take_along_axis(B[k].T, i, 1).mean(1)))
print("\n3) D = ln(KL_UK/KL_EN) on 32 windows minus on 48; agrees if the interval holds 0 and |D| <= ln 1.25 = %.3f" % np.log(1.25))
def lr(T, c, v, s, w):
    e = "" if v == "a" else "ukr"
    s = next(k[4] for k in T if k[0] == c and k[1] == v and k[4].startswith(s))  # llama models name it ...:hada:norm
    f = lambda l: np.log((w @ T[c, v, l, e, s][:, 1]) / (w @ T[c, v, l, e, s][:, 0]))
    return f("ukr") - f("eng")
for v in "ab":
    for m in M:
        if ("flores48", v, "ukr", "" if v == "a" else "ukr", "u16") not in M[m]["T"]: continue
        for s in ("ggml:q4_0:q4_0", "u16"):
            T = M[m]["T3"] if s == "u16" and M[m]["T3"] else M[m]["T"]; a, b = lr(T, "flores", v, s, one)[0], lr(T, "flores48", v, s, np.ones((1, 48)))[0]
            dd = lr(T, "flores", v, s, W) - lr(T, "flores48", v, s, W48); D = a - b; lo, hi = np.percentile(dd, [2.5, 97.5])
            print(v, m, s, "KL ratio UK/EN on 32: %.3f, on 48: %.3f" % (np.exp(a), np.exp(b)), "D %+.3f" % D, q(dd), "AGREES" if lo <= 0 <= hi and abs(D) <= np.log(1.25) else "DIFFERS")
    rb.GRID["flores48"] = [8, 11, 16, 23, 32]
    for m in M:
        if ("flores48", v, "ukr", "" if v == "a" else "ukr", "u16") in M[m]["T"]:
            print(v, m, "delta_UK(16) on 48 windows:", "%+.3f" % rb.delta(M[m]["T3"] or M[m]["T"], "flores48", v, "ukr", 16, np.ones((1, 48)))[0][0], q(rb.delta(M[m]["T3"] or M[m]["T"], "flores48", v, "ukr", 16, W48)[0]))
