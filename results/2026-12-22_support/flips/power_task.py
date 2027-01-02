#!/usr/bin/env python3
"""Power of D-A22: accuracy lost under cache compression, sibling minus own model. Nothing here is a measured accuracy of a sibling.
Step 1 (`--raw DIR`, per-token files outside git): on BASE models only, how many changed tokens turn right into wrong and back -> base_net.csv.
  The target is the top token if p_t > the largest possible second probability given sum(p^2) and the gap; it is not if p_t < sum(p^2). Near ties between the two
  bounds are assigned by the sign of the change of log p_t at a changed position. An estimate, not a count.
Step 2: net loss = k * flip^2 (flip = share of changed tokens). k is fitted in step 1 and, for multiple choice, on Belebele (Qwen2.5-1.5B, kvlib H6, differences shrunk until
  6-13 % of answers change). Variance: discordant share = c * flip, questions or tokens independent (cluster factor printed in step 1: 0.85-1.10).
  ASSUMED for the task: an answer changes as often as a token of plain text. Flips of D-A20 and D-A21 are not stored: predicted from KL (fit on flips.csv).
Usage: python3 power_task.py [--raw DIR] [--questions N] [--ratio R] [--disc D]"""
import csv, math, pathlib, statistics as st, sys
H = pathlib.Path(__file__).resolve().parent; S = H.parent
Phi = lambda z: .5 * (1 + math.erf(z / 2 ** .5))

if "--raw" in sys.argv:
    import numpy as np
    R = pathlib.Path(sys.argv[sys.argv.index("--raw") + 1]); out = []
    for m in ("mistral-7b", "llama-3.1-8b", "gemma-3-4b-it"):
        for s in ("u16", "u8"):
            a = []
            for p in sorted((R / f"{m}.legacy32").glob("*_*.npz")):
                if p.name.split("_")[0] not in ("ntrex", "wmt24pp"):
                    continue
                z = np.load(p); S_ = list(z["schemes"])
                if s not in S_ or "p2" not in z:
                    continue
                k = z["pos"] >= 0; pt = np.exp(z["lp_fp"][k]); P = z["p2"][k].astype(float); g = np.exp(-z["gap"][k].astype(float)); w = z["window"][k]
                no = pt < P * .9999; yes = pt > np.sqrt(P / (1 + g * g)) * g * 1.0001; amb = ~no & ~yes
                i = S_.index(s); ch = z["top1"][i][k] > 0; d = z["lp"][i][k] - z["lp_fp"][k]
                loss = ch & (yes | (amb & (d < 0))); gain = ch & ~loss & ((amb & (d >= 0)) | (no & (np.exp(z["lp"][i][k]) >= P)))
                e = loss.astype(float) - gain; n = np.bincount(w, minlength=32); b = np.bincount(w, e, minlength=32)
                a.append((n.sum(), ch.sum(), loss.sum(), gain.sum(), ((b - n * e.mean()) ** 2).sum()))
            n, f, L, G, v = np.array(a, float).sum(0)
            out.append([m, s, len(a), int(n), f"{f/n:.4f}", f"{(L+G)/f:.3f}", f"{100*(L-G)/n:.3f}", f"{(L-G)/n/(f/n)**2:.2f}", f"{v/(L+G):.2f}"])
    with open(H / "base_net.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow("model levels texts tokens flip discordant_per_flip net_loss_pp k cluster_factor".split()); w.writerows(out)
print(open(H / "base_net.csv").read())

# multiple choice: k on Belebele
D = S.parent / "2026-12-18_kvlib/h6/qwen2.5-1.5b"
rd = lambda p: [[float(z) for z in x.split("\t")[1:]] for x in open(p).read().splitlines()]
am = lambda v: max(range(4), key=v.__getitem__)
for t in (.1, .15, .2):
    F = C = N = n = 0
    for s in ("S3_s4r32", "S3V4_s4r32"):
        for l in ("en", "uk", "pl", "bg", "cs"):
            for a, b in zip(rd(D / f"fp_{l}.tsv"), rd(D / f"{s}_{l}.tsv"), strict=True):
                i, j, y = am(a[2:]), am([u + t * (v - u) for u, v in zip(a[2:], b[2:])]), int(a[0]) - 1
                F += i != j; C += (i == y) != (j == y); N += (i == y) - (j == y); n += 1
    print(f"Belebele, differences x {t}: answers changed {100*F/n:.1f} %, discordant per change {C/F:.2f}, k {N/n/(F/n)**2:.2f} +- {C**.5/n/(F/n)**2:.2f}")

fl = {(r["model"], r["levels"], r["lang"]): float(r["percent"]) / 100 for r in csv.DictReader(open(H / "flips.csv")) if r["what"] == "cache" and r["corpus"] == "ntrex"}
tok = {(r["pair"], r["lang"]): int(r["tokens"]) for r in csv.DictReader(open(H / "flips.csv")) if r["what"] == "cache" and r["corpus"] == "ntrex"}
kl = {}
for r in csv.DictReader(open(S / "data/bielik-7b.legacy32/windows.csv")):
    if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"] in ("u16", "u8"):
        v = kl.setdefault(("bielik-7b", r["scheme"], r["lang"]), [0, 0]); v[0] += float(r["kl"]); v[1] += float(r["n"])
ratio = [fl[k] / (v[0] / v[1]) ** .5 for k, v in kl.items() if k in fl]
q = st.median(ratio); print(f"flip / sqrt(KL), Bielik: median {q:.2f} [{min(ratio):.2f}, {max(ratio):.2f}]")
KL = {"D-A20 PL/EL": {"u16": (.00764, .01712, .00876, .02052), "u8": (.03275, .08383, .04492, .10490)}, "CoT-SFT DE/FR": {"u16": (.02962, .07028, .02114, .06251), "u8": (.22141, .71522, .12559, .75919)}}   # ds e8940a00, table_b_kl_nats.csv, NTREX: x own, x sibling, y own, y sibling
PAIRS = [("4B", "mamaylm-4b", "ukr", "bggpt-4b", "bul"), ("9B", "mamaylm-9b", "ukr", "bggpt-9b", "bul"), ("Mistral-7B", "bielik-7b", "pol", "leolm-7b", "deu"), ("Llama-2-7B", "qra-7b", "pol", "leolm-llama2-7b", "deu")]
cells = {(t, s): (fl[a, s, x], fl[b, s, x], fl[b, s, y], fl[a, s, y]) for t, a, x, b, y in PAIRS for s in ("u16", "u8")}
cells |= {(t, s): tuple(min(q * v ** .5, .6) for v in d[s]) for t, d in KL.items() for s in d}


def power(c, k, half, Nx, Ny, disc):
    xo, xs, yo, ys = c; ex, ey = (k * (xs ** 2 - xo ** 2) * half, k * (ys ** 2 - yo ** 2) * half)
    vx, vy = disc * (xs + xo) / Nx, disc * (ys + yo) / Ny
    return (ex + ey) / 2, (vx + vy) / 4, Phi((ex + ey) / (vx + vy) ** .5 - 1.96), Phi(ex / vx ** .5 - 1.96) * Phi(ey / vy ** .5 - 1.96)


def table(title, names, ks, size, disc):
    print(f"\n{title}\npair | bits | effect pp, k low..high | power of the mean: k low, half effect | k low | k high, half | k high || both languages: k low | k high")
    for s in ("u16", "u8"):
        pool = []
        for t in names:
            r = [power(cells[t, s], k, h, *size(t), disc(t)) for k in ks(t) for h in (.5, 1)]; pool.append(r)
            print(f"{t} | {dict(u16=4, u8=3)[s]} | {100*r[1][0]:.2f}..{100*r[3][0]:.2f} |", " | ".join(f"{x[2]:.2f}" for x in r), "||", f"{r[1][3]:.2f} | {r[3][3]:.2f}")
        for lab, sel in (("equal-weight mean of all", range(len(names))), ("the same without Mistral-7B", [i for i, t in enumerate(names) if t != "Mistral-7B"]), ("4B and 9B (UK / BG)", [i for i, t in enumerate(names) if t in ("4B", "9B")])):
            if not sel or lab[0] != "e" and len(sel) in (1, len(names)):
                continue
            p = [Phi(sum(pool[i][j][0] for i in sel) / sum(pool[i][j][1] for i in sel) ** .5 - 1.96) for j in range(4)]
            print(f"{lab} | {dict(u16=4, u8=3)[s]} | |", " | ".join(f"{x:.2f}" for x in p))


NQ = int(sys.argv[sys.argv.index("--questions") + 1]) if "--questions" in sys.argv else 14042
FR = float(sys.argv[sys.argv.index("--ratio") + 1]) if "--ratio" in sys.argv else 1.   # answers changed / tokens changed
DA = max(.55, float(sys.argv[sys.argv.index("--disc") + 1])) if "--disc" in sys.argv else .55   # answers whose correctness changes / answers changed; the probe may only raise it
A = ["Mistral-7B", "Llama-2-7B", "D-A20 PL/EL"]
tc = dict(cells); cells = {k: tuple(min(FR * v, .6) for v in c) for k, c in tc.items()}
table(f"A. Global-MMLU, {NQ} questions, answers change {FR} x as often as tokens; k 0.4..1.2", A, lambda t: (.4, 1.2), lambda t: (NQ, NQ), lambda t: DA)
table("A. CoT-SFT separately", ["CoT-SFT DE/FR"], lambda t: (.2, .4), lambda t: (NQ, NQ), lambda t: DA)
cells = tc
B = ["4B", "9B", "Mistral-7B", "Llama-2-7B"]
xy = {t: (x, y) for t, _, x, _, y in PAIRS}
for lab, mult in (("NTREX, windows outside the 32 seen (x5.8)", 5.8), ("the same plus WMT24++ outside its 32 (x8.5 in all)", 8.5)):
    table(f"B. top-1 on real text: {lab}; k from base_net.csv: 4B 0.4..0.5 (instruct), 7B 0.7..1.2, 9B 0.4..1.2 (instruct, its base has no per-token file)", B, lambda t: {"4B": (.4, .5), "9B": (.4, 1.2)}.get(t, (.7, 1.2)), lambda t: tuple(mult * tok[t, l] for l in xy[t]), lambda t: .38 if t == "4B" else .54)
