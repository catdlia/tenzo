#!/usr/bin/env python3
"""COPY of scripts/analyze_realkv.py of T53 (branch claude/2026-12-19-realkv, commit 1f62af8) for results/2026-12-19_realkv_large/.
Only three things differ from the original: the `KV_ELEMS` dictionary (models of C5 added), `PAIRS` (the 27B pair on BG; no 9B pairs,
no UK pair) and the text of `plan` in the report. Rules, statistics, bootstrap and the table are the original code, untouched.
Set REALKV_RUN_DIR to the run directory (the default is the C5 directory).

Original docstring:
Verdicts P1-P5 of results/2026-12-19_realkv/PLAN.md from score files, plus table_realkv.csv. No model is run.

Score files: results/2026-12-19_realkv/scores/<corpus>/<model>.<backend>.<wtype>/<k>_<v>_<lang>.txt
  corpus flores32 (EN/UK, 32 windows) or flores11 (EN/BG, 48 windows); the base is f16_f16 of the same directory.
Statistics (PLAN, section 5): pooled over windows, 10 000 paired bootstrap resamples of window indices, seed 0, a fresh
generator per corpus (the same index set for every run and configuration of that corpus), 95% percentile intervals.
`ratio_lt4`, matched damage and the bins come from analyze_matched_difficulty.py (imported, not edited).

A run is evaluated only when every file it needs holds all windows. A rule whose run or configuration is missing is
`not_evaluated`. Verdicts: confirmed / refuted / inconclusive; `undefined` when a prerequisite fails; for P5 also
`manipulation_failed`.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

# REALKV_RUN_DIR lets a smoke test read a copy of the scores and write its outputs elsewhere (never into the repository)
RUN = pathlib.Path(os.environ.get("REALKV_RUN_DIR", ROOT / "results/2026-12-19_realkv_large"))
BOOT = 10000
BASE = ("f16", "f16")
GRID = [("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q8_0"),
        ("q8_0", "q4_0")]
EXPLORATORY = [("q5_1", "q5_1"), ("iq4_nl", "iq4_nl"), ("iq4_nl", "f16"), ("f16", "iq4_nl"), ("iq4_nl", "q8_0"), ("q8_0", "iq4_nl")]  # PLAN A5
BITS = {"f16": 16.0, "q8_0": 8.5, "q4_0": 4.5, "q5_1": 6.0, "iq4_nl": 4.5}
CORPORA = {"flores32": dict(lang="uk", n=32), "flores11": dict(lang="bg", n=48)}
# K elements per token = n_layer * n_kv_head * head_dim (config.json); the same count for V
KV_ELEMS = {"qwen2.5-1.5b": 28 * 2 * 128, "qwen2.5-1.5b-iq4nl": 28 * 2 * 128, "eurollm-1.7b": 24 * 8 * 128, "qwen2.5-7b": 28 * 4 * 128,
            "smollm2-1.7b": 24 * 32 * 64, "gemma-2-9b-it": 42 * 8 * 256,
            "mamaylm-gemma-2-9b-it-v0.1": 42 * 8 * 256, "bggpt-gemma-2-9b-it-v1.0": 42 * 8 * 256,
            # C5 (config.json of each model): n_layer * n_kv_head * head_dim
            "qwen2.5-14b": 48 * 8 * 128, "qwen2.5-32b": 64 * 8 * 128, "gemma-2-27b-it": 46 * 16 * 128,
            "bggpt-gemma-2-27b-it-v1.0": 46 * 16 * 128}
PAIRS = ([dict(name="uk", corpus="flores32", base="gemma-2-9b-it", adapted="mamaylm-gemma-2-9b-it-v0.1"),
          dict(name="bg", corpus="flores11", base="gemma-2-9b-it", adapted="bggpt-gemma-2-9b-it-v1.0")]
         if os.environ.get("REALKV_PAIRS") == "t53" else   # only for the identity test on the committed T53 scores
         [dict(name="bg-27b", corpus="flores11", base="gemma-2-27b-it", adapted="bggpt-gemma-2-27b-it-v1.0")])
V2_STATUS = {}
_v2p = RUN / "validation" / "v2_status.json"
if _v2p.exists():
    V2_STATUS = {k: v["status"] for k, v in json.loads(_v2p.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def v2s(key, corpus):
    """V2 status of a run on a corpus: `<key>@<corpus>` when V2 was run on another corpus only (C5 collector writes it), else the model-level status."""
    return V2_STATUS.get(f"{key}@{corpus}", V2_STATUS.get(key, "not_checked"))


HEADER_KEYS = ("engine", "commit", "backend", "wtype", "threads", "fa", "n_vocab", "cpu")


def cfg_name(c) -> str:
    return f"{c[0]}_{c[1]}"


def header(path) -> dict:
    first = open(path, encoding="utf-8").readline()
    out = {}
    for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# ")):
        out[m.group(1)] = m.group(2).strip('"')
    return out


def ci(x):
    return M.ci(np.asarray(x))


def scores_ok(path, n) -> bool:
    return path.exists() and sorted(M.read_scores(path)) == list(range(n))


class Run:
    def __init__(self, corpus: str, d: pathlib.Path):
        self.corpus, self.dir = corpus, d
        self.key = d.name
        self.model, self.backend, self.wtype = self.key.rsplit(".", 2)  # the model name may contain dots
        self.lang = CORPORA[corpus]["lang"]
        self.n = CORPORA[corpus]["n"]
        self.langs = ("en", self.lang)

    def has(self, c) -> bool:
        return all(scores_ok(self.dir / f"{cfg_name(c)}_{lg}.txt", self.n) for lg in self.langs)

    def configs(self):
        return [c for c in GRID + EXPLORATORY if self.has(c)]

    def check_headers(self, cfgs):
        """One machine, one build, one weight type and one thread count within a run; same windows as the base."""
        ref = None
        for c in cfgs:
            for lg in self.langs:
                h = header(self.dir / f"{cfg_name(c)}_{lg}.txt")
                cur = {k: h.get(k) for k in HEADER_KEYS}
                if ref is None:
                    ref = cur
                assert cur == ref, f"{self.key}: header differs inside one run: {cur} vs {ref}"
                assert (h["type_k"], h["type_v"]) == c, (self.key, c, h)
                hb = header(self.dir / f"{cfg_name(BASE)}_{lg}.txt")
                assert h["ids_sha256"] == hb["ids_sha256"], f"{self.key}: windows differ between {c} and the base"
        assert ref["backend"] == self.backend and ref["wtype"].lower() == self.wtype.lower(), (self.key, ref)
        return ref

    def arrays(self, c):
        arr = {}
        for lg in self.langs:
            base = M.read_scores(self.dir / f"{cfg_name(BASE)}_{lg}.txt")
            sch = M.read_scores(self.dir / f"{cfg_name(c)}_{lg}.txt")
            S, C, B, D, N = M.per_window(base, sch, sorted(base))
            arr[lg] = dict(S=S, C=C, B=B, D=D, N=N)
        return arr

    def stats(self, c, idx):
        arr = self.arrays(c)
        res = {}
        for tag, ix in (("point", None), ("boot", idx)):
            st = {lg: M.stats(v, ix) for lg, v in arr.items()}
            en, lg = st["en"], st[self.lang]
            me = M.matched(en["S"], en["C"], en["C"], M.LT4)
            ml = M.matched(lg["S"], lg["C"], en["C"], M.LT4)
            rel_en, rel_l = en["D"] / en["B"], lg["D"] / lg["B"]
            res[tag] = dict(kappa=lg["B"] / en["B"], phi=lg["N"] / en["N"], ratio_lt4=ml / me, diff_lt4=ml - me,
                            en_matched=me, rel_en_pp=100 * rel_en, rel_l_pp=100 * rel_l, R_pp=100 * (rel_l - rel_en))
        res["defined"] = bool(ci(res["boot"]["en_matched"])[0] > 0)
        res["tokens"] = {lg: int(arr[lg]["N"].sum()) for lg in arr}
        return res


def point(st, key):
    return float(np.ravel(st["point"][key])[0])


def diff(a, b, key):
    d = a["boot"][key] - b["boot"][key]
    return dict(diff=point(a, key) - point(b, key), ci=list(ci(d)))


def rule_p1(st):
    lo, hi = ci(st["boot"]["R_pp"])
    if lo >= -0.2 and hi <= 0.2:
        return "confirmed", [lo, hi]
    if hi < -0.2 or lo > 0.2:
        return "refuted", [lo, hi]
    return "inconclusive", [lo, hi]


def rule_p2(st):
    lo, hi = ci(st["boot"]["R_pp"])
    return ("confirmed" if lo > 0 else "refuted" if hi < 0 else "inconclusive"), [lo, hi]


def rule_contrast(a, b):
    d = diff(a, b, "R_pp")
    lo, hi = d["ci"]
    return ("confirmed" if lo > 0 else "refuted" if hi < 0 else "inconclusive"), d


def evaluate_run(run: Run, st: dict) -> dict:
    out = {"corpus": run.corpus, "language": run.lang, "model": run.model, "backend": run.backend, "wtype": run.wtype}
    q = lambda c: st.get(c)  # noqa: E731
    if q(("q8_0", "q8_0")):
        v, c = rule_p1(q(("q8_0", "q8_0")))
        out["P1"] = dict(verdict=v, R_ci=c, R=point(q(("q8_0", "q8_0")), "R_pp"))
    if q(("q4_0", "q4_0")):
        v, c = rule_p2(q(("q4_0", "q4_0")))
        out["P2"] = dict(verdict=v, R_ci=c, R=point(q(("q4_0", "q4_0")), "R_pp"))
    if q(("f16", "q4_0")) and q(("q4_0", "f16")):
        v, d = rule_contrast(q(("f16", "q4_0")), q(("q4_0", "f16")))
        out["P3"] = dict(verdict=v, dR=d["diff"], dR_ci=d["ci"], R_v_only=point(q(("f16", "q4_0")), "R_pp"),
                         R_k_only=point(q(("q4_0", "f16")), "R_pp"))
    if q(("q8_0", "q4_0")) and q(("q4_0", "q8_0")):
        v, d = rule_contrast(q(("q8_0", "q4_0")), q(("q4_0", "q8_0")))
        out["P4"] = dict(verdict=v, dR=d["diff"], dR_ci=d["ci"], R_protect_k=point(q(("q8_0", "q4_0")), "R_pp"),
                         R_protect_v=point(q(("q4_0", "q8_0")), "R_pp"))
    return out


def evaluate_pair(pair, runs_stats):
    key = lambda m: next((k for k in runs_stats if k[0] == pair["corpus"] and k[1].rsplit(".", 2)[0] == m), None)  # noqa: E731
    kb, ka = key(pair["base"]), key(pair["adapted"])
    res = {"pair": pair["name"], "corpus": pair["corpus"], "base_model": pair["base"], "adapted_model": pair["adapted"],
           "language": CORPORA[pair["corpus"]]["lang"]}
    if not kb or not ka:
        res["verdict"] = "not_evaluated"
        res["missing"] = [m for m, k in ((pair["base"], kb), (pair["adapted"], ka)) if not k]
        return res
    if kb[1].rsplit(".", 2)[1:] != ka[1].rsplit(".", 2)[1:]:
        res["verdict"] = "not_evaluated"
        res["reason"] = f"backend or weight type differ: {kb[1]} vs {ka[1]}"
        return res
    res["v2_status"] = dict(base=v2s(kb[1], pair["corpus"]), adapted=v2s(ka[1], pair["corpus"]))
    sb, sa = runs_stats[kb].get(("q4_0", "q4_0")), runs_stats[ka].get(("q4_0", "q4_0"))
    if not sb or not sa:
        res["verdict"] = "not_evaluated"
        res["reason"] = "q4_0/q4_0 missing"
        return res
    man = diff(sb, sa, "kappa")
    res["manipulation_kappa_base_minus_adapted"] = man
    res["kappa"] = dict(base=point(sb, "kappa"), adapted=point(sa, "kappa"))
    res["ratio_lt4"] = dict(base=point(sb, "ratio_lt4"), adapted=point(sa, "ratio_lt4"),
                            base_ci=list(ci(sb["boot"]["ratio_lt4"])), adapted_ci=list(ci(sa["boot"]["ratio_lt4"])),
                            base_defined=sb["defined"], adapted_defined=sa["defined"],
                            en_matched=dict(base=point(sb, "en_matched"), adapted=point(sa, "en_matched"),
                                            base_ci=list(ci(sb["boot"]["en_matched"])), adapted_ci=list(ci(sa["boot"]["en_matched"]))))
    res["R_q4_0"] = dict(base=point(sb, "R_pp"), adapted=point(sa, "R_pp"))
    res["rel_l_pp_q4_0"] = dict(base=point(sb, "rel_l_pp"), adapted=point(sa, "rel_l_pp"))
    res["rel_en_pp_q4_0"] = dict(base=point(sb, "rel_en_pp"), adapted=point(sa, "rel_en_pp"))
    if not man["ci"][0] > 0:
        res["verdict"] = "manipulation_failed"
        return res
    if not (sb["defined"] and sa["defined"]):
        res["verdict"] = "undefined"
        return res
    d = diff(sb, sa, "ratio_lt4")
    res["ratio_lt4_base_minus_adapted"] = d
    res["verdict"] = "confirmed" if d["ci"][0] > 0 else "refuted" if d["ci"][1] < 0 else "inconclusive"
    return res


def table_rows(run: Run, hdr: dict, st: dict):
    elems = KV_ELEMS.get(run.model)
    first = next(iter(st.values()))
    zero = dict(point={k: np.zeros(1) for k in ("rel_en_pp", "rel_l_pp", "R_pp")} | {k: first["point"][k] for k in ("kappa", "phi")}
                | {"ratio_lt4": np.full(1, np.nan)}, boot={k: np.zeros(2) for k in ("rel_en_pp", "rel_l_pp", "R_pp")}
                | {k: first["boot"][k] for k in ("kappa", "phi")} | {"ratio_lt4": np.full(2, np.nan)},
                defined=False, tokens=first["tokens"])
    for c, s in [(BASE, zero)] + list(st.items()):
        row = dict(corpus=run.corpus, language=run.lang, model=run.model, engine=hdr["engine"], commit=hdr["commit"][:9],
                   backend=run.backend, wtype=run.wtype, threads=hdr["threads"], v2_status=v2s(run.key, run.corpus),
                   type_k=c[0], type_v=c[1],
                   bits_k=BITS[c[0]], bits_v=BITS[c[1]],
                   kv_bytes_per_token=None if elems is None else elems * (BITS[c[0]] + BITS[c[1]]) / 8,
                   windows=run.n, scored_tokens_en=s["tokens"]["en"], scored_tokens_l=s["tokens"][run.lang])
        for key in ("rel_en_pp", "rel_l_pp", "R_pp", "kappa", "phi", "ratio_lt4"):
            lo, hi = ci(s["boot"][key])
            row[key], row[key + "_lo"], row[key + "_hi"] = point(s, key), lo, hi
        row["ratio_lt4_defined"] = s["defined"]
        yield row


def main() -> int:
    report: dict = {"plan": "results/2026-12-19_realkv_large/PLAN.md (rules of results/2026-12-19_realkv/PLAN.md section 6 by reference)", "bootstrap": BOOT, "runs": {}, "pairs": [], "replicate": {}}
    rows, runs_stats, meta = [], {}, {}
    for corpus, cc in CORPORA.items():
        base_dir = RUN / "scores" / corpus
        if not base_dir.exists():
            continue
        idx = np.random.default_rng(0).integers(0, cc["n"], size=(BOOT, cc["n"]))
        for d in sorted(p for p in base_dir.iterdir() if p.is_dir()):
            run = Run(corpus, d)
            if not run.has(BASE):
                continue
            cfgs = run.configs()
            hdr = run.check_headers(cfgs)
            st = {c: run.stats(c, idx) for c in cfgs if c != BASE}
            if not st:
                continue
            runs_stats[(corpus, run.key)] = st
            meta[(corpus, run.key)] = (run, hdr)
            rows.extend(table_rows(run, hdr, st))
            report["runs"][f"{corpus}/{run.key}"] = evaluate_run(run, st) | {"configs": [cfg_name(c) for c in cfgs],
                                                                              "v2_status": v2s(run.key, corpus)}
    for pair in PAIRS:
        report["pairs"].append(evaluate_pair(pair, runs_stats))
    # numerical replicate: the same model and backend with F16 weights against Q8_0 weights
    for (corpus, key), (run, _) in meta.items():
        if run.wtype.lower() != "f16":
            continue
        main_key = f"{run.model}.{run.backend}.q8_0"
        if f"{corpus}/{main_key}" not in report["runs"]:
            continue
        a, b = report["runs"][f"{corpus}/{main_key}"], report["runs"][f"{corpus}/{key}"]
        agree = {r: (a[r]["verdict"], b[r]["verdict"], a[r]["verdict"] == b[r]["verdict"]) for r in ("P2", "P3", "P4")
                 if r in a and r in b}
        report["replicate"][f"{corpus}/{run.model}.{run.backend}"] = dict(
            rules=agree, status="stable" if agree and all(x[2] for x in agree.values()) else "unstable" if agree else "not_evaluated")
    (RUN / "verdict.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if rows:
        with open(RUN / "table_realkv.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: {r: v.get(r, {}).get("verdict") for r in ("P1", "P2", "P3", "P4")} for k, v in report["runs"].items()}))
    print(json.dumps([{p["pair"]: p["verdict"]} for p in report["pairs"]]), json.dumps(report["replicate"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
