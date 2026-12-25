#!/usr/bin/env python3
"""Independent recount of D2 (11 pairs, NTREX cache) from raw windows.csv at commit 84b3706c.

Own code: no import of scripts/bits_support.py or bits_analyze.py. Reads raw compact windows.csv
(variant a, corpus ntrex, schemes u8..u64), computes delta per model/language, pairs' drop,
difference-in-differences and pair bootstrap (second default_rng(0) draw, B=11000? exactly B=10000).
Comparison with committed d2_eleven.json happens only after all our numbers are computed.
"""
from __future__ import annotations
import csv, io, json, math, pathlib, subprocess, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
COMMIT = "84b3706cc7e7c62e1fef20c269c4a4246186e68a"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CARD = {"DE": "deu", "CS": "ces", "PL": "pol", "BG": "bul", "UK": "ukr", "TR": "tur", "EL": "ell"}
GRID = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0


def git_show(path):
    p = subprocess.run(["git", "show", f"{COMMIT}:{path}"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise FileNotFoundError(path)
    return p.stdout


def git_ls(prefix):
    out = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", COMMIT, prefix], cwd=ROOT).decode()
    return out.splitlines()


def model_dirs():
    dirs = {}
    for base in ("results/2026-12-22_support/data", "results/2026-12-22_bits/data"):
        for f in git_ls(base):
            if not f.endswith("/windows.csv") or ".rot" in f:
                continue
            d = f.rsplit("/", 1)[0]
            dn = d.split("/")[-1]
            if ".legacy32." in dn:
                name = dn.split(".legacy32.")[0]
            elif dn.endswith(".legacy32"):
                name = dn[:-len(".legacy32")]
            elif dn.endswith(".fp32"):
                name = dn[:-len(".fp32")]
            else:
                name = dn
            if name in dirs:      # same precedence as sorted scan: keep first (support before bits)
                continue
            dirs[name] = f
    return dirs


def load_windows(path):
    """{lang: {L: [kl, n] arrays over 32 windows}} for ntrex, variant a, schemes u<L>."""
    text = git_show(path).decode("utf-8")
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r.get("corpus") != "ntrex" or r.get("variant", "a") != "a" or r.get("partner", ""):
            continue
        sch = r.get("scheme", "")
        if not sch.startswith("u") or not sch[1:].isdigit():
            continue
        L = int(sch[1:])
        if L not in GRID:
            continue
        lang = r["lang"]
        if lang not in ("eng", *LANGS):
            continue
        out.setdefault((lang, L), {})[int(r["window"])] = (float(r.get("kl", r.get("kl_sum"))), float(r["n"]))
    res = {}
    for (lang, L), by_w in out.items():
        ws = sorted(by_w)
        assert len(ws) == 32 and ws == list(range(32)), (path, lang, L, len(ws))
        res.setdefault(lang, {})[L] = np.array([by_w[w] for w in ws]).T  # kl, n
    return res


def draws():
    rng = np.random.default_rng(SEED)
    def one():
        idx = rng.integers(0, 32, (B, 32))
        C = np.zeros((B + 1, 32), dtype=float)
        C[0] = 1.0
        np.add.at(C, (np.repeat(np.arange(1, B + 1), 32), idx.ravel()), 1.0)
        return C
    one()
    return one()


def cross_delta(curves, target, levels=GRID, clip=(-1.0, 2.0)):
    xs = np.log2(np.array(levels, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in levels], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(levels)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = np.where(np.abs(y1 - y0) < 1e-300, 1e-300, y1 - y0)
    b = xs[i] + (t - y0) * (xs[i + 1] - xs[i]) / den
    d = b - 4.0
    d = np.where((b < xs[0] - 1) | (b > xs[-1] + 1), np.nan, d)
    return np.clip(d, clip[0], clip[1])


def delta_points(w, C):
    en = w["eng"][16]
    target = (C @ en[0]) / (C @ en[1])
    out = {}
    for lang in LANGS:
        curves = {L: (C @ w[lang][L][0]) / (C @ w[lang][L][1]) for L in GRID}
        out[lang] = cross_delta(curves, target)
    return out


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def boot(vals, ids, seed=SEED + 5):
    vals = np.asarray(vals)
    ids = np.asarray(ids)
    fams = sorted(set(ids.tolist()))
    F = np.stack([vals[ids == f].mean(0) for f in fams])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(F), (vals.shape[1] - 1, len(F)))
    out = np.concatenate([[F[:, 0].mean()], np.take_along_axis(F[:, 1:].T, pick, 1).mean(1)])
    r = ci(out)
    r.update(families=len(F), models=len(vals))
    return r


def compute(D, pairs, fam, full_by_pair=False):
    P = [p for p in pairs if p[0] in D and p[1] in D and all(l in D[m] for m in p[:2] for l in LANGS)]
    drop, did, near, by = [], [], [], {}
    for b, a, x, taught in P:
        d = {g: D[b][g] - D[a][g] for g in LANGS}
        others = [g for g in LANGS if g != x and g not in taught]
        close = min(others, key=lambda g: abs(D[b][g][0] - D[b][x][0]))
        drop.append(d[x])
        did.append(d[x] - np.mean([d[g] for g in others], 0))
        near.append(d[x] - d[close])
        rec = dict(lang=x, drop=ci(d[x]), did=ci(did[-1]),
                   others_drop=float(np.mean([d[g][0] for g in others])))
        if full_by_pair:
            rec.update(base=float(D[b][x][0]), adapted=float(D[a][x][0]), closest=close,
                       against_closest=ci(near[-1]), floor=bool(D[b][x][0] < 0.10),
                       relative_drop=float(d[x][0] / D[b][x][0]))
        by[f"{b} -> {a}"] = rec
    nofl = np.array([D[b][x][0] >= 0.10 for b, _, x, _ in P])
    def summ(v, keep=slice(None), by_family=False):
        v = np.stack(v)[keep]
        ids = [p[0] for p in P] if by_family else list(range(len(P)))
        ids = [fam[i] for i in ids] if by_family else ids
        return boot(v, np.array(ids)[keep], seed=SEED + 5)
    r = dict(did=summ(did), drop=summ(drop), against_closest=summ(near), did_by_base_family=summ(did, by_family=True),
             did_without_floor=summ(did, nofl), share_positive=float(np.mean([v[0] > 0 for v in did])),
             pairs=len(P), languages=len({p[2] for p in P}), by_pair=by)
    v = ("підтверджено" if r["did"]["lo"] > 0 and r["share_positive"] >= 0.75 and r["drop"]["lo"] > 0 else
         "спростовано" if r["did"]["hi"] < 0 else "невизначено")
    if v == "підтверджено" and r["against_closest"]["lo"] <= 0:
        v += " (загальне зменшення, не доведено, що саме для цієї мови)"
    r["verdict"] = v if r["pairs"] >= 5 and r["languages"] >= 3 else f"проміжний ({r['pairs']} пар, {r['languages']} мов): {v}"
    return r


def compare(a, b, path="", diffs=None, tol=1e-12):
    diffs = [] if diffs is None else diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append((f"{path}.{k}", "missing", a.get(k), b.get(k)))
            else:
                compare(a[k], b[k], f"{path}.{k}", diffs, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if abs(float(a) - float(b)) > tol:
            diffs.append((path, a, b, abs(float(a) - float(b))))
    elif a != b:
        diffs.append((path, a, b))
    return diffs


def main():
    dirs = model_dirs()
    pairs_csv = git_show("results/2026-12-22_support/pairs.csv").decode("utf-8")
    pairs = []
    for r in csv.DictReader(io.StringIO(pairs_csv)):
        taught = tuple(CARD[t] for t in (r["other_languages_also_taught"] or "").split() if t)
        pairs.append((r["base"], r["adapted"], CARD[r["lang"]], taught))
    need = {m for p in pairs for m in p[:2]}
    missing = sorted(m for m in need if m not in dirs)
    assert not missing, missing
    w = {m: load_windows(dirs[m]) for m in sorted(need)}
    fam = {}
    for m in sorted(need):
        meta = json.loads(git_show(dirs[m].rsplit("/", 1)[0] + "/meta.json"))
        fam[m] = meta["family"]
    C = draws()
    D = {m: delta_points(w[m], C) for m in sorted(need)}
    new = compute(D, pairs, fam, full_by_pair=False)
    old = compute({m: v for m, v in D.items() if m not in ("qra-7b", "leolm-llama2-7b")}, pairs, fam, full_by_pair=False)
    # comparison only after own numbers are complete
    ref = json.loads(git_show("results/2026-12-22_support/d2_eleven.json"))
    # ref by_pair has only lang, drop, did, others_drop; compare those fields
    def strip(r):
        return dict({k: r[k] for k in ("did", "drop", "against_closest", "did_by_base_family",
                                       "did_without_floor", "share_positive", "pairs", "languages", "verdict")},
                    by_pair={p: {k: q[k] for k in ("lang", "drop", "did", "others_drop")} for p, q in r["by_pair"].items()})
    diffs11 = compare(strip(new), ref["eleven_pairs"], "eleven")
    diffs9 = compare(strip(old), ref["nine_pairs_check"], "nine")
    out = dict(commit=COMMIT, b=B, seed=SEED, eleven=new, nine=old,
               diffs_eleven=diffs11, diffs_nine=diffs9)
    pathlib.Path(__file__).resolve().parent.joinpath("recount_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("11 pairs:", new["verdict"], "did", new["did"], "drop", new["drop"], "against_closest", new["against_closest"])
    print("9 pairs:", old["verdict"], "did", old["did"], "drop", old["drop"])
    print("diffs eleven", len(diffs11), diffs11[:5])
    print("diffs nine", len(diffs9), diffs9[:5])
    for k, v in new["by_pair"].items():
        print(k, v["lang"], "drop", round(v["drop"]["point"], 6), "did", round(v["did"]["point"], 6), "others", round(v["others_drop"], 6))
    return 0 if not diffs11 and not diffs9 else 1


if __name__ == "__main__":
    sys.exit(main())
