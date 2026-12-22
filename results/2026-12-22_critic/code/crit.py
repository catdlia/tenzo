"""Shared loader and rules for the critic (own implementation of D1, D2, D6 and the same-text measure from the text of the support plan)."""
import csv, json, pathlib
import numpy as np

RES = pathlib.Path(__file__).resolve().parents[2]
BITS, SUP, HERE = RES / "2026-12-22_bits", RES / "2026-12-22_support", RES / "2026-12-22_critic"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CARD = dict(zip(LANGS, ("DE", "CS", "PL", "BG", "UK", "TR", "EL")))
GRID = (8, 11, 16, 23, 32, 64)
FAM = {"olmo-2-1b": "OLMo-2", "eurollm-1.7b": "EuroLLM", "qwen3-1.7b": "Qwen3", "llama-3.2-3b": "Llama-3", "llama-3.2-1b": "Llama-3", "smollm3-3b": "SmolLM3", "gemma-3-4b-pt": "Gemma-3", "granite-3.3-2b": "Granite",
       "phi-4-mini": "Phi", "salamandra-2b": "Salamandra", "falcon3-3b": "Falcon3", "gemma-2-2b-it": "Gemma-2", "tinyllama-1.1b": "TinyLlama"}
NEW = ("falcon3-3b", "gemma-2-2b-it", "granite-3.3-2b", "phi-4-mini", "salamandra-2b", "tinyllama-1.1b")
LEVEL12 = tuple(m for m in FAM if m != "gemma-3-4b-pt")            # the 12 models (11 families) of the +0.21; Gemma-3 has no Greek on NTREX
PAIRS = (("tinyllama-1.1b", "qra-1b", "pol", "TinyLlama"), ("gemma-2-2b-it", "bggpt-2.6b", "bul", "Gemma-2"), ("gemma-3-4b-it", "mamaylm-4b", "ukr", "Gemma-3"), ("gemma-3-4b-it", "bggpt-4b", "bul", "Gemma-3"))
ADAPTED = ("qra-1b", "bggpt-2.6b", "mamaylm-4b", "bggpt-4b", "pllum-8b", "gemma-3-4b-it")
CARDNAME = {"granite-3.3-2b": "Granite-3.3-2B", "smollm3-3b": "SmolLM3-3B", "llama-3.2-1b": "Llama-3.2-1B", "llama-3.2-3b": "Llama-3.2-3B", "phi-4-mini": "Phi-4-mini", "salamandra-2b": "Salamandra-2B",
            "falcon3-3b": "Falcon3-3B", "olmo-2-1b": "OLMo-2-1B", "eurollm-1.7b": "EuroLLM-1.7B"}


def windows(corpus="ntrex"):
    """{model: {(variant, lang, partner, scheme): {field: [32]}}} from the committed window sums, rotation 0."""
    out = {}
    for d in sorted([*(BITS / "data").iterdir(), *(SUP / "data").iterdir()]):
        if ".rot" in d.name or not (d / "windows.csv").exists():
            continue
        m = out.setdefault(d.name.rsplit(".legacy32", 1)[0].rsplit(".fp32", 1)[0], {})
        tmp = {}
        for r in csv.DictReader(open(d / "windows.csv")):
            if r["corpus"] == corpus:
                tmp.setdefault((r["variant"], r["lang"], r["partner"], r["scheme"]), []).append([float(r[k]) for k in ("window", "n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq")])
        for k, v in tmp.items():
            a = np.array(sorted(v)).T
            m[k] = dict(zip(("n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq"), a[1:]))
    return out


def draws(nb=10000, nw=32, seed=0, keep=None):
    """[1 + nb, nw] window weights; row 0 = the full sample. keep: use only these windows (split halves)."""
    keep = np.arange(nw) if keep is None else np.asarray(keep)
    C = np.zeros((1 + nb, nw)); C[0, keep] = 1
    ix = keep[np.random.default_rng(seed).integers(0, len(keep), (nb, len(keep)))]
    np.add.at(C, (np.arange(1, nb + 1)[:, None], ix), 1)
    return C


def crossing(b, y, t):
    """y [..., L] = ln KL at bits b (ascending), t [...] = ln target -> (bits at the largest crossing from above, outside the grid?)"""
    n = len(b); above = y > t[..., None]
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)[..., None]
    y0, y1 = np.take_along_axis(y, i, -1)[..., 0], np.take_along_axis(y, i + 1, -1)[..., 0]; i = i[..., 0]
    return b[i] + (t - y0) / (y1 - y0) * (b[i + 1] - b[i]), (last < 0) | (last > n - 2)


def families(ms):
    f = {}
    for i, m in enumerate(ms):
        f.setdefault(FAM[m], []).append(i)
    return [np.array(f[k]) for k in sorted(f)]


def fam_boot(v, ms, seed=1):
    """v [models, 1 + B] -> point, lo, hi over families (mean inside a family, families resampled, windows already resampled in the columns)."""
    F = np.stack([v[g].mean(0) for g in families(ms)])
    pick = np.random.default_rng(seed).integers(0, len(F), (v.shape[1] - 1, len(F)))
    b = np.take_along_axis(F[:, 1:].T, pick, 1).mean(1)
    return float(F[:, 0].mean()), *map(float, np.nanpercentile(b, [2.5, 97.5]))


def slope(D, X, ms, language=False, seed=4, full=False):
    """D [models, langs, 1 + B], X list of [models, langs]: delta ~ model constants + X (+ language constants), families resampled. Returns [k, 3] point/lo/hi and leave-one-family-out points of X[0]."""
    k, nl, B = D.shape[0], D.shape[1], D.shape[2]
    Z = [np.stack(X, -1)]
    if language:
        Z = [np.broadcast_to(np.eye(nl)[:, 1:], (k, nl, nl - 1)), *Z]
    Z = np.concatenate(Z, -1); Z = Z - Z.mean(1, keepdims=True); Y = D - D.mean(1, keepdims=True)
    A = np.einsum("mli,mlj->mij", Z, Z); R = np.einsum("mli,mlb->mbi", Z, Y)              # per model
    fs = families(ms); Af = np.stack([A[g].sum(0) for g in fs]); Rf = np.stack([R[g].sum(0) for g in fs])
    W = np.zeros((B, len(fs))); W[0] = 1
    pick = np.random.default_rng(seed).integers(0, len(fs), (B - 1, len(fs))); np.add.at(W, (np.arange(1, B)[:, None], pick), 1)
    AA = np.einsum("bf,fij->bij", W, Af); RR = np.einsum("bf,fbi->bi", W, Rf)
    ok = np.linalg.matrix_rank(AA, tol=1e-9) == AA.shape[-1]
    c = np.full(RR.shape, np.nan); c[ok] = np.linalg.solve(AA[ok], RR[ok][..., None])[..., 0]; c = c[:, -len(X):]
    if full:
        return c
    ci = np.nanpercentile(c[1:], [2.5, 97.5], axis=0)
    loo = [float(np.linalg.solve(Af.sum(0) - Af[i], Rf[:, 0].sum(0) - Rf[i, 0])[-len(X)]) for i in range(len(fs))] if len(fs) > 2 else []
    return np.column_stack([c[0], ci[0], ci[1]]), loo


def chars():
    c = json.loads((SUP / "ids_meta.json").read_text())["chars"]
    return {k: {l: np.array(v, float) for l, v in x.items()} for k, x in c.items()}


def labels():
    r = {x["model"]: x for x in csv.DictReader(open(SUP / "LANG_SUPPORT.csv"))}
    return {m: [int(r[n][CARD[l]]) for l in LANGS] for m, n in CARDNAME.items() if all(r[n][CARD[l]] in "01" for l in LANGS)}
