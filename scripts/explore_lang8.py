#!/usr/bin/env python3
"""EXPLORATORY: is English the least harmed of 8 languages? FLORES-32, rotation on, committed scores only.
Loss as rel (%), nats per token, nats per window; window bootstrap 10,000, seed 0. Writes results/paper/explore_lang8.json."""
import json, pathlib, subprocess as sp
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
L = ["en", "uk", "bg", "pl", "cs", "de", "el", "tr"]
L3 = dict(en="eng", uk="ukr", bg="bul", pl="pol", cs="ces", de="deu", el="ell", tr="tur")
Z = "origin/agent2/2026-12-22-zoo:results/2026-12-22_zoo/scores/"
E = "origin/agent2/2026-12-20-e13:results/2026-12-20_e13_gpu/scores/"
G = "origin/claude/2026-12-19-ggmlbridge:results/2026-12-19_ggmlbridge/e13_s/"
MODELS = [(m, Z) for m in ("apertus-8b", "falcon3-7b", "granite-3.3-8b", "ministral-3-8b", "prelude-9b", "salamandra-7b", "smollm3-3b")] \
    + [(m, E) for m in ("qwen3-1.7b-base", "llama-3.2-3b", "gemma-3-4b-pt", "qwen2.5-1.5b")] + [(m, G) for m in ("qwen2.5-0.5b", "qwen2.5-3b")]
BITS = dict(f16=16, q8_0=8.5, q5_1=6, q4_0=4.5)
CFG = [(k, v) for k in BITS for v in BITS if (k, v) != ("f16", "f16")]


def path(m, src, c, l):
    b = f"{src}{m}.cuda.q8_0/"
    if src == G:
        return f"{b}on/{'el' if l == 'el' else 'main7'}/{c}_{l}.txt"
    return f"{b}{'na' if c == 'f16_f16' else 'on'}/{c}_{L3[l]}.txt"


def main():
    names = ["f16_f16"] + [f"{k}_{v}" for k, v in CFG]
    want = [path(m, s, c, l) for m, s in MODELS for c in names for l in L]
    raw = sp.run(["git", "-C", str(ROOT), "cat-file", "--batch"], input=("\n".join(want) + "\n").encode(), capture_output=True, check=True).stdout
    D, i = {}, 0
    for w in want:
        j = raw.index(b"\n", i); h = raw[i:j].decode(); i = j + 1
        if h.endswith("missing"):
            continue
        n = int(h.split()[-1]); t = raw[i:i + n].decode(); i += n + 1
        D[w] = [np.array(x.split()[1:], float) for x in t.splitlines() if x.startswith("lp")]
        assert len(D[w]) == 32, w
    idx = np.random.default_rng(0).integers(0, 32, (10000, 32))
    W = np.stack([np.bincount(r, minlength=32) for r in idx]).astype(float)
    out = {}
    for m, s in MODELS:
        o = out[m] = {"configs": {}}
        for (k, v) in CFG:
            c = f"{k}_{v}"; r = {}; boot = {u: [] for u in ("rel", "token", "window")}
            if any(path(m, s, x, l) not in D for l in L for x in ("f16_f16", c)):
                continue
            for l in L:
                a, b = D[path(m, s, "f16_f16", l)], D[path(m, s, c, l)]
                assert [len(x) for x in a] == [len(x) for x in b]
                B = np.array([-x.sum() for x in a]); X = np.array([-x.sum() for x in b]) - B; n = np.array([len(x) for x in a], float)
                t = 100 * (W @ X) / (W @ B)
                boot["rel"].append(t); boot["token"].append((W @ X) / (W @ n)); boot["window"].append(W @ X)
                r[l] = dict(rel=100 * X.sum() / B.sum(), lo=np.percentile(t, 2.5), hi=np.percentile(t, 97.5), token=1000 * X.sum() / n.sum(), window=X.mean(), base_token=B.sum() / n.sum(), tokens=int(n.sum()))
            o["configs"][c] = dict(lang=r, bits=BITS[k] + BITS[v], en_rank={u: 1 + sum(r[l][u] < r["en"][u] for l in L[1:]) for u in boot},
                                   p_en_smallest={u: float((np.stack(b).argmin(0) == 0).mean()) for u, b in boot.items()})
        C = o["configs"]
        o["damaged"] = [c for c in ("q4_0_f16", "q4_0_q4_0") if max(x["lo"] for x in C[c]["lang"].values()) >= 1]
        safe = [c for c in C if C[c]["lang"]["en"]["hi"] < 1]
        o["v4"] = dict(n_configs=len(C), lightest=[c for c in safe if C[c]["bits"] == min(C[x]["bits"] for x in safe)],
                       harmed={c: h for c in safe if (h := [l for l in L[1:] if C[c]["lang"][l]["lo"] > 1])})
    p = ROOT / "results/paper/explore_lang8.json"
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    for m, o in out.items():
        for c in ("q4_0_f16", "q4_0_q4_0", "q8_0_q8_0"):
            x = o["configs"][c]
            print(f"{m:16s} {c:10s}", " ".join(f"{l} {x['lang'][l]['rel']:.2f}" for l in L), "| EN rank", x["en_rank"])
        print("   damaged", o["damaged"], "V4", o["v4"])


if __name__ == "__main__":
    main()
