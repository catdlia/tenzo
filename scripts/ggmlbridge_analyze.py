#!/usr/bin/env python3
"""W1, the ablation table and the rules M1-M3 of results/2026-12-19_ggmlbridge/PLAN.md, from score files. No model is run.

The numbers of PLAN sections 4 and 6 are the constants below (TAU_*, COLLAPSE_PP, BOOT, SEED). Statistics are those of T53 (`scripts/analyze_realkv.py`): pooled over the
32 windows, paired bootstrap over window indices, 10 000 resamples, `np.random.default_rng(0).integers(0, 32, size=(10000, 32))`, 95 % percentile intervals.

Files read
  engine (committed T53, never re-run): results/2026-12-19_realkv/scores/flores32/<model>.<backend>.<wtype>/<k>_<v>_<lang>.txt
  simulator (this bridge):               results/2026-12-19_ggmlbridge/sim/<model>.cpu.legacy32/<scheme with ':' and '+' -> '_'>_<lang>.txt
A set is used only when every file it needs holds all 32 windows with the same token counts and ids_sha256 as its base; otherwise the rule is `not_evaluated`.
Outputs (only here, from complete files): results/2026-12-19_ggmlbridge/{w1.json,table_bridge.csv,verdict_bridge.json}. `--out DIR` redirects them (smoke tests).
Survey rows for M2 are added only with `--survey-dir DIR` (a directory of score files extracted with `git show` from the survey branch; see the report).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

# ---- constants of PLAN.md (fixed before any ggml:* score) -------------------------------------------------------------------------------------------------------
TAU_SMALL, TAU_LARGE, TAU_SWITCH = 0.005, 0.02, 0.10   # section 4: tau by the engine rel_L of the cell
COLLAPSE_PP = 10.0                                      # section 6
BOOT, SEED, NW = 10000, 0, 32
W1_CFGS = [("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0"), ("q8_0", "q8_0")]
LANGS = ("en", "uk")
ENG = ROOT / "results/2026-12-19_realkv/scores/flores32"
SIM = ROOT / "results/2026-12-19_ggmlbridge/sim"
V2_STATUS = {k: v["status"] for k, v in json.loads((ROOT / "results/2026-12-19_realkv/validation/v2_status.json").read_text()).items() if not k.startswith("_")}
# model -> (engine primary set, engine secondary set or None, simulator directory, suffix of the K flags)
W1_MODELS = {
    "qwen2.5-1.5b": dict(primary="qwen2.5-1.5b.cpu.f16", secondary="qwen2.5-1.5b.cpu.q8_0", sim="qwen2.5-1.5b.cpu.legacy32", norm=""),
    "eurollm-1.7b": dict(primary="eurollm-1.7b.cpu.q8_0", secondary=None, sim="eurollm-1.7b.cpu.legacy32", norm=":norm"),
}
ABL_MODELS = {"qwen2.5-0.5b": dict(sim="qwen2.5-0.5b.cpu.legacy32", norm="", w1="not run (no llama.cpp data in T53)"),
              "qwen2.5-1.5b": dict(sim="qwen2.5-1.5b.cpu.legacy32", norm="", w1=None),
              "eurollm-1.7b": dict(sim="eurollm-1.7b.cpu.legacy32", norm=":norm", w1=None)}
IDX = np.random.default_rng(SEED).integers(0, NW, size=(BOOT, NW))


def stem(s: str) -> str:
    return s.replace(":", "_").replace("+", "_")


def ci(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def header(path) -> dict:
    import re
    first = open(path, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def load(path):
    """-> (n tokens per window, summed NLL per window, header) or None if the file is missing or incomplete."""
    p = pathlib.Path(path)
    if not p.exists():
        return None
    sc = M.read_scores(p)
    if sorted(sc) != list(range(NW)):
        return None
    n = np.array([len(sc[i]) for i in range(NW)])
    nll = np.array([-sc[i].sum() for i in range(NW)])
    return n, nll, header(p), sc


def pair_stats(base, cfg):
    """rel (pooled) with the paired bootstrap interval; base and cfg are the outputs of load()."""
    (nb, Bb, hb, _), (nc, Bc, hc, _) = base, cfg
    assert (nb == nc).all(), "token counts differ between base and config"
    assert hb["ids_sha256"] == hc["ids_sha256"], "ids differ between base and config"
    D = Bc - Bb  # delta NLL per window (positive = worse)
    rel = D.sum() / Bb.sum()
    boot = D[IDX].sum(1) / Bb[IDX].sum(1)
    return rel, boot, dict(tokens=int(nb.sum()), nll_base=float(Bb.sum()))


def row_stats(setdir: pathlib.Path, scheme_or_cfg: str, base_name: str):
    """rel and R of a configuration against the base of the same directory, for EN and UK; None if incomplete."""
    out = {}
    for lg in LANGS:
        b = load(setdir / f"{stem(base_name)}_{lg}.txt")
        c = load(setdir / f"{stem(scheme_or_cfg)}_{lg}.txt")
        if b is None or c is None:
            return None
        rel, boot, info = pair_stats(b, c)
        out[lg] = dict(rel=rel, boot=boot, **info)
    Rb = out["uk"]["boot"] - out["en"]["boot"]
    R = out["uk"]["rel"] - out["en"]["rel"]
    return dict(en=out["en"], uk=out["uk"], R=R, R_boot=Rb)


def status_lang(lo, hi):
    if lo > COLLAPSE_PP / 100:
        return "collapse"
    if hi < COLLAPSE_PP / 100:
        return "no_collapse"
    return "indeterminate"


def row_status(st):
    a = status_lang(*ci(st["en"]["boot"]))
    b = status_lang(*ci(st["uk"]["boot"]))
    s = "collapse" if a == b == "collapse" else "no_collapse" if a == b == "no_collapse" else "mixed"
    return s, a, b


def fmt_row(st):
    e, u = ci(st["en"]["boot"]), ci(st["uk"]["boot"])
    r = ci(st["R_boot"])
    s, a, b = row_status(st)
    return dict(rel_en_pp=100 * st["en"]["rel"], rel_en_lo=100 * e[0], rel_en_hi=100 * e[1], rel_uk_pp=100 * st["uk"]["rel"], rel_uk_lo=100 * u[0], rel_uk_hi=100 * u[1],
                R_pp=100 * st["R"], R_lo=100 * r[0], R_hi=100 * r[1], status=s, status_en=a, status_uk=b, tokens_en=st["en"]["tokens"], tokens_uk=st["uk"]["tokens"])


# ---- W1 ---------------------------------------------------------------------------------------------------------------------------------------------------------
def w1_cell(eng_dir, sim_dir, cfg, norm, lg):
    k, v = cfg
    eb = load(eng_dir / f"f16_f16_{lg}.txt")
    ec = load(eng_dir / f"{k}_{v}_{lg}.txt")
    sb = load(sim_dir / f"{stem('ggml:f16:f16')}_{lg}.txt")
    sname = f"ggml:{k}:{v}" + (norm if k != "f16" else "")
    sc = load(sim_dir / f"{stem(sname)}_{lg}.txt")
    if None in (eb, ec, sb, sc):
        return None
    # the engine and the simulator must score the same windows (same token counts, same ids)
    assert (eb[0] == sb[0]).all() and eb[2]["ids_sha256"][:16] == sb[2]["ids_sha256"][:16], "engine and simulator windows differ"
    re_, be, _ = pair_stats(eb, ec)
    rs_, bs, _ = pair_stats(sb, sc)
    d = math.log1p(rs_) - math.log1p(re_)
    db = np.log1p(bs) - np.log1p(be)
    tau = TAU_SMALL if re_ < TAU_SWITCH else TAU_LARGE
    return dict(config=f"{k}/{v}", lang=lg, sim_scheme=sname, rel_engine_pp=100 * re_, rel_sim_pp=100 * rs_, delta=d, delta_ci=list(ci(db)), tau=tau, within=bool(abs(d) <= tau))


def w1(out):
    res = {}
    for model, m in W1_MODELS.items():
        sim_dir = SIM / m["sim"]
        sets = {"primary": m["primary"], **({"secondary": m["secondary"]} if m["secondary"] else {})}
        r = {"sets": {}, "passes": None}
        for role, key in sets.items():
            cells = [w1_cell(ENG / key, sim_dir, c, m["norm"], lg) for c in W1_CFGS for lg in LANGS]
            complete = all(c is not None for c in cells)
            r["sets"][role] = dict(engine_set=key, complete=complete, cells=[c for c in cells if c],
                                   passes=(all(c["within"] for c in cells) if complete else None),
                                   max_abs_delta=(max(abs(c["delta"]) for c in cells if c) if any(cells) else None))
        r["passes"] = r["sets"]["primary"]["passes"]
        res[model] = r
    ok = [res[m]["passes"] for m in W1_MODELS]
    res["_W1_passes"] = (all(ok) if all(x is not None for x in ok) else ("not_evaluated" if all(x is None for x in ok) else "incomplete"))
    res["_constants"] = dict(TAU_SMALL=TAU_SMALL, TAU_LARGE=TAU_LARGE, TAU_SWITCH=TAU_SWITCH)
    out["w1"] = res
    return res


# ---- ablations --------------------------------------------------------------------------------------------------------------------------------------------------
ABL = {"A": "ggml:q4_0:f16", "B": "ggml:q4_0:f16:rot", "C_S2": "KV8:S2", "C_S3": "KV8:S3", "D": "ggml:q4_0:f16:prerope", "E_V": "ggml:f16:q4_0", "E_KV": "ggml:q4_0:q4_0",
       "E_8": "ggml:q8_0:q8_0", "E_K8": "ggml:q8_0:f16", "F": "cmp:uint4:f16", "fp": "fp"}


def scheme_name(model, tag):
    s = ABL[tag]
    norm = ABL_MODELS[model]["norm"]
    if norm and s.startswith("ggml:") and not s.split(":")[1] == "f16":
        s += norm
    return s


def ablations(w1res):
    rows = {}
    for model, m in ABL_MODELS.items():
        d = SIM / m["sim"]
        gate = w1res.get(model, {}).get("passes") if model in w1res else None
        label = m["w1"] or ("W1 passed" if gate else "W1 FAILED" if gate is False else "W1 not complete")
        evaluated = (model == "qwen2.5-0.5b") or gate is True  # 0.5B is simulator-only (labelled); the others need their own gate
        rows[model] = dict(w1=label, evaluated=bool(evaluated), schemes={})
        if not evaluated:
            continue
        for tag in ABL:
            st = row_stats(d, scheme_name(model, tag), "ggml:f16:f16") if tag != "fp" else row_stats(d, "fp", "ggml:f16:f16")
            if st is not None:
                rows[model]["schemes"][tag] = dict(scheme=scheme_name(model, tag), _st=st, **fmt_row(st))
    return rows


def m1(abl):
    out = {}
    for model in ("qwen2.5-1.5b", "qwen2.5-0.5b"):
        r = abl.get(model)
        if not r or not r["evaluated"] or "A" not in r["schemes"] or "B" not in r["schemes"]:
            out[model] = dict(verdict="not_evaluated", w1=r["w1"] if r else None)
            continue
        A, B = r["schemes"]["A"], r["schemes"]["B"]
        v = "confirmed" if A["status"] == "collapse" and B["status"] == "no_collapse" else "refuted" if B["status"] == "collapse" else "inconclusive"
        ratio = lambda x, y: (x["rel_en_pp"] / y["rel_en_pp"]) if y["rel_en_pp"] else math.nan  # noqa: E731
        extra = dict(rel_en_B_over_A=ratio(B, A))
        if "C_S2" in r["schemes"] and "C_S3" in r["schemes"]:
            extra["rel_en_S3_over_S2"] = ratio(r["schemes"]["C_S3"], r["schemes"]["C_S2"])
        out[model] = dict(verdict=v, w1=r["w1"], A=A["status"], B=B["status"], **extra)
    return out


# ---- M2 / M3 rows -----------------------------------------------------------------------------------------------------------------------------------------------
def engine_rows():
    """T53 llama.cpp rows with V2 passed: every configuration of the grid present in the directory."""
    rows = []
    for key, status in V2_STATUS.items():
        d = ENG / key
        if status != "passed" or not d.exists():
            continue
        model = key.rsplit(".", 2)[0]
        for k, v in [("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0"), ("q8_0", "q8_0"), ("q4_0", "q8_0"), ("q8_0", "q4_0")]:
            st = _engine_row(d, k, v)
            if st is not None:
                rows.append(dict(model=model, source="T53 llama.cpp", set=key, config=f"{k}/{v}", **fmt_row(st), _st=st))
    return rows


def _engine_row(d, k, v):
    out = {}
    for lg in LANGS:
        b, c = load(d / f"f16_f16_{lg}.txt"), load(d / f"{k}_{v}_{lg}.txt")
        if b is None or c is None:
            return None
        rel, boot, info = pair_stats(b, c)
        out[lg] = dict(rel=rel, boot=boot, **info)
    return dict(en=out["en"], uk=out["uk"], R=out["uk"]["rel"] - out["en"]["rel"], R_boot=out["uk"]["boot"] - out["en"]["boot"])


def is_qwen(model):
    return model.lower().startswith("qwen")


def m2(eng_rows, abl, w1res, survey_rows):
    rows = []
    # (1) T53 rows, K q4_0 / V f16 where the grid has it, else q4_0/q4_0 (said in the row)
    by = {}
    for r in eng_rows:
        by.setdefault(r["set"], {})[r["config"]] = r
    for sset, cfgs in by.items():
        cfg = "q4_0/f16" if "q4_0/f16" in cfgs else "q4_0/q4_0" if "q4_0/q4_0" in cfgs else None
        if cfg:
            rows.append({k: v for k, v in cfgs[cfg].items() if k != "_st"} | {"role": "engine"})
    # (2) simulator A rows of the models whose W1 passed
    for model, r in abl.items():
        if r["evaluated"] and "A" in r["schemes"] and (model != "qwen2.5-0.5b"):
            a = r["schemes"]["A"]
            rows.append(dict(model=model, source="tenzo.kv simulator", set=f"{model}.cpu.legacy32", config="ggml:q4_0:f16", role="simulator", **{k: a[k] for k in a if k not in ("_st", "scheme")}))
    rows += survey_rows
    qrows = [r for r in rows if is_qwen(r["model"])]
    orows = [r for r in rows if not is_qwen(r["model"])]
    if not qrows:
        return dict(verdict="not_evaluated", rows=rows)
    collapse = lambda r: r["status"] == "collapse"  # noqa: E731
    nocollapse = lambda r: r["status"] == "no_collapse"  # noqa: E731
    if any(collapse(r) for r in orows) or any(nocollapse(r) for r in qrows):
        v = "refuted"
    elif all(collapse(r) for r in qrows) and all(nocollapse(r) for r in orows):
        v = "confirmed"
    else:
        v = "inconclusive"
    return dict(verdict=v, rows=rows)


def rankdata(a):
    """average ranks (ties share the mean rank), numpy only"""
    a = np.asarray(a, dtype=float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[o]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def m3(eng_rows, abl, survey_rows):
    pts = [(r["model"], f"T53 llama.cpp {r['set']} {r['config']}", r["rel_en_pp"], r["R_pp"]) for r in eng_rows]
    for model, r in abl.items():
        if r["evaluated"]:
            for tag, s in r["schemes"].items():
                if tag != "fp":
                    pts.append((model, f"simulator {s['scheme']} [{r['w1']}]", s["rel_en_pp"], s["R_pp"]))
    pts += [(r["model"], f"{r['source']} {r['set']} {r['config']}", r["rel_en_pp"], r["R_pp"]) for r in survey_rows]
    if len(pts) < 5:
        return dict(rows=len(pts), spearman=None)
    x = np.array([p[2] for p in pts])
    y = np.array([p[3] for p in pts])
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(pts), len(pts))
        if np.ptp(x[i]) and np.ptp(y[i]):
            bs.append(spearman(x[i], y[i]))
    return dict(rows=len(pts), spearman=spearman(x, y), ci=list(ci(bs)), note="description only; rows of one model are not independent; not causal", points=[dict(model=p[0], label=p[1], rel_en_pp=p[2], R_pp=p[3]) for p in pts])


def load_survey(survey_dir):
    """Survey rows (PLAN M2): used only when engine and commit in the header equal T53's and the survey's own V2 passed (the directory's meta.json says so)."""
    rows = []
    if not survey_dir:
        return rows
    sd = pathlib.Path(survey_dir)
    meta = json.loads((sd / "meta.json").read_text()) if (sd / "meta.json").exists() else {}
    for d in sorted(p for p in sd.iterdir() if p.is_dir()):
        key = d.name
        if not meta.get(key, {}).get("v2_passed"):
            continue
        h = header(d / "f16_f16_en.txt") if (d / "f16_f16_en.txt").exists() else None
        if not h or h.get("engine") != "llama.cpp" or h.get("commit") != "7b923e60af99239b876f33c192b736623ab573cf":
            continue
        model = key.rsplit(".", 2)[0]
        for k, v in [("q4_0", "f16"), ("q4_0", "q4_0")]:
            st = _engine_row(d, k, v)
            if st is not None:
                rows.append(dict(model=model, source="survey branch (llama.cpp, same pin)", set=key, config=f"{k}/{v}", role="survey", **fmt_row(st)))
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/2026-12-19_ggmlbridge"))
    ap.add_argument("--survey-dir", default=None)
    a = ap.parse_args()
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    w = w1(out)
    for model in W1_MODELS:
        s = w[model]["sets"]["primary"]
        print(f"W1 {model}: complete={s['complete']} passes={s['passes']} max|delta|={s['max_abs_delta']}")
    print("W1 overall:", w["_W1_passes"])
    abl = ablations(w)
    eng = engine_rows()
    survey = load_survey(a.survey_dir)
    verdict = dict(M1=m1(abl), M2=m2(eng, abl, w, survey), M3=m3(eng, abl, survey), W1=w["_W1_passes"])
    for k in ("M1", "M2"):
        print(k, json.dumps({x: (y if k == "M1" else None) for x, y in verdict[k].items()}) if k == "M1" else verdict[k]["verdict"])
    print("M3", {k: v for k, v in verdict["M3"].items() if k != "points"})
    # outputs
    (out_dir / "w1.json").write_text(json.dumps(w, indent=1) + "\n")
    cols = ["model", "source", "set", "config", "role", "w1", "rel_en_pp", "rel_en_lo", "rel_en_hi", "rel_uk_pp", "rel_uk_lo", "rel_uk_hi", "R_pp", "R_lo", "R_hi", "status", "status_en", "status_uk", "tokens_en", "tokens_uk"]
    with open(out_dir / "table_bridge.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in eng:
            wr.writerow({**r, "w1": "engine (V2 passed)", "role": "engine"})
        for model, r in abl.items():
            for tag, s in r["schemes"].items():
                wr.writerow(dict(model=model, source="tenzo.kv simulator", set=f"{ABL_MODELS[model]['sim']}", config=f"{tag}: {s['scheme']}", role="simulator", w1=r["w1"], **{k: s[k] for k in s if k in cols}))
        for r in survey:
            wr.writerow({**r, "w1": "survey (V2-lite passed)"})
    (out_dir / "verdict_bridge.json").write_text(json.dumps(verdict, indent=1, default=lambda o: None) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
