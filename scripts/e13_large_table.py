#!/usr/bin/env python3
"""E13-L (results/2026-12-19_e13_large/PLAN_E13L.md): the table of section 6 of the E13 plan (commit 142bf18 of claude/2026-12-20-e13) for the set L,
from score files. No model is run. Committed before the data of E13-L.

One row per (model, weights, device, rot, K, V, language). Cells come from three trees (the `source` column says which):
  e13l  results/2026-12-19_e13_large/scores/e13l/<model>.cuda-a100[-rotoff].q8_0/<k>_<v>_<lang>.txt     (E13-L, 14 languages)
  c5    results/2026-12-19_realkv_large/scores/flores32/<model>.cuda-a100.q8_0/...                     (C5, rot on, EN and UK)
  c5b   results/2026-12-19_realkv_large/rotoff/scores/flores32/<model>.cuda-a100-rotoff.q8_0/...       (C5-B, rot off, EN and UK)
A reused cell is taken only if its header has the same ids hash as the E13-L ids file of that language, 32 windows, the pinned llama.cpp commit and the
same backend label; otherwise the script stops. Metrics (E13 plan section 5): pooled over windows,
  rel   = 100 * sum(NLL_c - NLL_base) / sum(NLL_base)                       [% of the model's own f16/f16 NLL, same device and weights]
  dnll_char = sum(NLL_c - NLL_base) / (number of Unicode characters of the scored text of the windows)   [nat/char]
  R     = rel_L - rel_EN (percentage points; same model, rot, K, V)
95% intervals: percentile of 10 000 paired bootstrap resamples of window indices, seed 0, one index set for every cell (as T53's analysis).
f16/f16 has no rotation: one row per language with rot = na and rel = dnll_char = R = 0. bytes_per_token = n_layer*n_kv_head*head_dim*(bK+bV)/8.
Amendment E13L-A2 (following A1 of the E13 plan, `origin/claude/2026-12-20-e13` 5763b84): the last column `n_ctx` is the smallest multiple of 256 that
fits the longest window (ids including BOS) of that language, from `ids/meta_e13l_<family>.json` — a property of the (model, language) windows, whatever
the source tree of the row. The scorer chooses `n_ctx` per call as the longest window among the call's languages rounded up to 256; the score-file header
therefore carries the maximum of the call and is checked to be >= the column (never smaller; equal when the language owns the longest window).
Amendment E13L-A3 (following points 2 and 3 of A3 of the E13 plan, `origin/claude/2026-12-20-e13` 8842de2, before any score of E13-L): `nll_base` and
`nll` are the **pooled sums of the NLL of the scored tokens of the 32 windows in nats** (the convention of T54 B-A6 item 5; `rel`, `dnll_char`, `R` and the
intervals are ratios and do not change); `v2lite` is `pass_inherited` when the V2-lite is inherited from C5 per the conditions of A3 point 2
(see `v2_inherited` below), and never a bare `pass`: V2 was not run on the E13 windows.
Also writes `kv_bytes_check.csv` (formula against the `KV buffer size` of the llama.cpp log, with the call's `n_ctx` parsed from the log line
`[llamacpp_score] ... n_ctx N`; 512 for the C5 / C5-B logs of the reused cells) and `reuse_check.json`.

    e13_large_table.py [--run results/2026-12-19_e13_large] [--c5 results/2026-12-19_realkv_large]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANGS = dict(en="eng_Latn", de="deu_Latn", uk="ukr_Cyrl", bg="bul_Cyrl", pl="pol_Latn", cs="ces_Latn", tr="tur_Latn", el="ell_Grek",
             fr="fra_Latn", kk="kaz_Cyrl", fi="fin_Latn", ka="kat_Geor", ar="arb_Arab", hi="hin_Deva", zh="zho_Hans", ja="jpn_Jpan")
REUSE = ("en", "uk")
BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}
GRID_C = [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
MODELS = {   # family, hf_repo, hf_revision (sources.json of C5), K elements per token = n_layer * n_kv_head * head_dim (config.json)
    "qwen2.5-14b": dict(family="qwen", elems=48 * 8 * 128), "qwen2.5-32b": dict(family="qwen", elems=64 * 8 * 128),
    "gemma-2-27b-it": dict(family="gemma2", elems=46 * 16 * 128)}
BOOT, NW = 10000, 32
COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
DEVICE = "A100-SXM4-40GB"


def read_scores(p: pathlib.Path) -> dict[int, np.ndarray]:
    out, cur, n = {}, None, None
    for line in open(p):
        if line.startswith("w "):
            _, i, n_, _s = line.split()
            cur, n = int(i), int(n_)
        elif line.startswith("lp ") and cur is not None:
            lp = np.array(line.split()[1:], dtype=np.float64)
            assert len(lp) == n, (p, cur, len(lp), n)
            out[cur] = lp
    return out


def header(p: pathlib.Path) -> dict:
    first = open(p, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def ci(x):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


class Cell:
    """The per-window sums of one (model, rot, K, V, language) cell against the base f16/f16 of the same language and device."""

    def __init__(self, base, sch, chars):
        ws = sorted(base)
        assert ws == list(range(NW)) and sorted(sch) == ws, "incomplete windows"
        self.B = np.array([-base[w].sum() for w in ws])
        self.D = np.array([base[w].sum() - sch[w].sum() for w in ws])
        self.N = np.array([len(base[w]) for w in ws], dtype=float)
        assert all(len(base[w]) == len(sch[w]) for w in ws)
        self.chars = np.asarray(chars, dtype=float)


def boot_sum(v, idx):
    return v[idx].sum(axis=1)


def lp_pooled_nll(p: pathlib.Path) -> float:
    """Pooled NLL (nats, positive) of every window of a score file."""
    return -sum(lp.sum() for lp in read_scores(p).values())


def v2_inherited(run, c5, model, v2s):
    """Amendment E13L-A3 (A3 point 2 of the E13 plan): can the V2-lite of this model be inherited from the C5 run?
    V2 is not run on the E13 windows (PLAN section 1); A3 lets the previous run of the same model (here: C5, whose V2
    `legacy` passed - 14B/32B on flores32 EN/UK, Gemma-2-27B-IT on flores11 EN/BG) carry it when
      (a) the C5 V2 legacy status of the model is `passed`;
      (b) the Q8_0 GGUF of the C5-B / E13-L runs has the tensor signature of the C5 one - recorded by the job in both
          metas (`steps.convert.tensor_signature_equal_c5` of C5-B, `tensor_signature_equal_c5` of E13-L);
      (c) the f16/f16 EN and UK of C5-B equal the committed C5 ones - re-checked here from the score files of both
          trees (bit-identical lp values, else the pooled-NLL ratio of A3 in [0.999, 1.001]); for the Gemma family
          also EN/BG of flores11, the corpus on which its V2 legacy ran.
    Returns dict(value=..., ok=..., conditions=...); the value goes into the `v2lite` column of every row of the model."""
    st = v2s.get(f"{model}.cuda-a100.q8_0", {}).get("status", "not_run")
    conds = dict(c5_v2_status=st)
    ok = st == "passed"
    mp = run / "meta" / f"{model}.json"
    cbp = c5 / "rotoff" / "meta" / f"{model}.json"
    if ok and mp.exists() and cbp.exists():
        m, cb = json.loads(mp.read_text()), json.loads(cbp.read_text())
        conds["tensor_signature_equal_c5_e13l"] = m.get("tensor_signature_equal_c5")
        conds["tensor_signature_equal_c5_c5b"] = cb.get("steps", {}).get("convert", {}).get("tensor_signature_equal_c5")
        ok = ok and conds["tensor_signature_equal_c5_e13l"] is True and conds["tensor_signature_equal_c5_c5b"] is True
    elif ok:
        ok, conds["metas"] = False, "missing"
    pairs = [("flores32", "en"), ("flores32", "uk")]
    if model.startswith("gemma"):
        pairs += [("flores11", "en"), ("flores11", "bg")]
    for corpus, lg in pairs:
        a = c5 / "scores" / corpus / f"{model}.cuda-a100.q8_0" / f"f16_f16_{lg}.txt"
        b = c5 / "rotoff" / "scores" / corpus / f"{model}.cuda-a100-rotoff.q8_0" / f"f16_f16_{lg}.txt"
        if not ok:
            break
        if not (a.exists() and b.exists()):
            ok, conds[f"f16_identity_{corpus}_{lg}"] = False, "missing score file"
            continue
        x, y = read_scores(a), read_scores(b)
        bit = set(x) == set(y) and all(len(x[w]) == len(y[w]) and (x[w] == y[w]).all() for w in x)
        if bit:
            conds[f"f16_identity_{corpus}_{lg}"] = "bit_identical"
        else:
            ratio = lp_pooled_nll(b) / lp_pooled_nll(a)
            conds[f"f16_identity_{corpus}_{lg}"] = round(ratio, 6)
            ok = ok and 0.999 <= ratio <= 1.001
    value = "pass_inherited" if ok else ("not_run" if st != "passed" else "fail_inherited_conditions")
    return dict(value=value, ok=ok, conditions=conds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results/2026-12-19_e13_large"))
    ap.add_argument("--c5", default=str(ROOT / "results/2026-12-19_realkv_large"))
    a = ap.parse_args()
    run, c5 = pathlib.Path(a.run), pathlib.Path(a.c5)
    idx = np.random.default_rng(0).integers(0, NW, size=(BOOT, NW))
    sources = json.loads((c5 / "sources.json").read_text())["models"]
    v2s = json.loads((c5 / "validation" / "v2_status.json").read_text())
    rows, reuse, kvchk = [], {}, []
    for model, mm in MODELS.items():
        fam = mm["family"]
        ids_meta = json.loads((run / "ids" / f"meta_e13l_{fam}.json").read_text())
        ids_sha = {lg: hashlib.sha256((run / "ids" / f"e13l_{fam}_{lg}.ids").read_bytes()).hexdigest() for lg in LANGS}
        trees = {("on", "e13l"): run / "scores" / "e13l" / f"{model}.cuda-a100.q8_0", ("off", "e13l"): run / "scores" / "e13l" / f"{model}.cuda-a100-rotoff.q8_0",
                 ("on", "c5"): c5 / "scores" / "flores32" / f"{model}.cuda-a100.q8_0", ("off", "c5b"): c5 / "rotoff" / "scores" / "flores32" / f"{model}.cuda-a100-rotoff.q8_0"}
        if not trees[("on", "e13l")].exists():
            continue
        v1p = run / "validation" / model / "v1_e13l.json"
        v1 = json.loads(v1p.read_text())["langs"] if v1p.exists() else {}
        v2inh = v2_inherited(run, c5, model, v2s)   # Amendment E13L-A3: the CSV value is exactly pass_inherited / not_run /
        v2lite = v2inh["value"]                     # fail_inherited_conditions; the conditions go into reuse_check.json
        reuse.setdefault(model, {})["v2_inherited"] = v2inh

        def cell_file(lang, rot, k, v):
            """(path, source) of a score file; EN and UK come from C5 / C5-B."""
            if lang in REUSE:
                src, d = ("c5", trees[("on", "c5")]) if (rot == "on" or rot == "na") else ("c5b", trees[("off", "c5b")])
            else:
                src, d = "e13l", trees[("on", "e13l")] if rot in ("on", "na") else trees[("off", "e13l")]
            return d / f"{k}_{v}_{lang}.txt", src

        def n_ctx_lang(lm):
            """Smallest multiple of 256 that fits the longest window (ids including BOS) of one language — the A1 column."""
            longest = lm["max_scored"] + 1
            return 256 * ((longest + 255) // 256)

        def check(path, src, lang, rot):
            h = header(path)
            want_backend = "cuda-a100-rotoff" if rot == "off" else "cuda-a100"
            ncol = n_ctx_lang(ids_meta["languages"][lang])
            hctx = int(h.get("n_ctx", -1))
            ok = (h.get("backend") == want_backend and h.get("commit") == COMMIT and int(h.get("windows", -1)) == NW and h.get("wtype") == "Q8_0"
                  and h.get("ids_sha256") == ids_sha[lang][:16] and hctx >= ncol)
            reuse.setdefault(model, {})[f"{src}/{rot}/{path.name}"] = dict(ok=ok, backend=h.get("backend"), ids_sha256=h.get("ids_sha256"),
                                                                          expected=ids_sha[lang][:16], n_ctx_header=hctx, n_ctx_column=ncol)
            assert ok, f"{path}: header does not match the E13-L ids / pins / n_ctx column: {h}"

        for lang, code in LANGS.items():
            lm = ids_meta["languages"][lang]
            chars = [w["chars"] for w in lm["window"]]
            vv = v1.get(lang)
            v1_ok = bool(vv) and vv["windows"] == NW and vv["ids_file_equals_hf_encode"] == NW and vv["tokenize_equal_windows"] == NW and \
                (vv["detok_exact"] == NW or vv["detok_equal_after_one_leading_space"] == NW)
            if not v1_ok:
                continue   # E13 plan section 3: a (model, language) pair that does not pass V1 has no rows
            bpath, bsrc = cell_file(lang, "na", "f16", "f16")
            if not bpath.exists():
                continue
            check(bpath, bsrc, lang, "na")
            base = read_scores(bpath)
            cfgs = [("na", "f16", "f16")] + [(rot, k, v) for rot in ("on", "off") for k, v in GRID_C if (k, v) != ("f16", "f16")]
            for rot, k, v in cfgs:
                path, src = cell_file(lang, rot, k, v)
                en_path, _ = cell_file("en", rot, k, v)
                if not path.exists() or not en_path.exists():
                    continue
                if (rot, k, v) != ("na", "f16", "f16"):
                    check(path, src, lang, rot)
                    check(en_path, "c5" if rot != "off" else "c5b", "en", rot)
                bits = BITS[k] + BITS[v]
                en_chars = [w["chars"] for w in ids_meta["languages"]["en"]["window"]]
                bpath_en, bsrc_en = cell_file("en", "na", "f16", "f16")
                cl = Cell(base, read_scores(path) if (rot, k, v) != ("na", "f16", "f16") else base, chars)
                ce = Cell(read_scores(bpath_en), read_scores(en_path) if (rot, k, v) != ("na", "f16", "f16") else read_scores(bpath_en), en_chars)
                relb = lambda c: 100 * boot_sum(c.D, idx) / boot_sum(c.B, idx)   # noqa: E731
                rel, rel_en = 100 * cl.D.sum() / cl.B.sum(), 100 * ce.D.sum() / ce.B.sum()
                rb, rb_en = relb(cl), relb(ce)
                db = boot_sum(cl.D, idx) / boot_sum(cl.chars, idx)
                dn = cl.D.sum() / cl.chars.sum()
                R, Rb = rel - rel_en, rb - rb_en
                z = (rot, k, v) == ("na", "f16", "f16")
                row = dict(source=src, model=model, hf_repo=sources[model]["repo"], hf_revision=sources[model]["revision"], weights="Q8_0", device=DEVICE,
                           engine_commit=COMMIT[:7], rot=rot, K=k, V=v, lang=code, n_windows=NW, n_tokens=int(cl.N.sum()), n_chars=int(cl.chars.sum()),
                           nll_base=cl.B.sum(), nll=cl.B.sum() + cl.D.sum(),   # pooled sums in nats (E13L-A3, A3 point 3; T54 B-A6 item 5)
                           rel=0.0 if z else rel, rel_lo=0.0 if z else ci(rb)[0], rel_hi=0.0 if z else ci(rb)[1],
                           dnll_char=0.0 if z else dn, dnll_char_lo=0.0 if z else ci(db)[0], dnll_char_hi=0.0 if z else ci(db)[1],
                           R=0.0 if z else R, R_lo=0.0 if z else ci(Rb)[0], R_hi=0.0 if z else ci(Rb)[1],
                           bytes_per_token=mm["elems"] * bits / 8, v1="pass", v2lite=v2lite, n_ctx=n_ctx_lang(lm))
                rows.append(row)
        # KV bytes of the formula against the llama.cpp log (one line per context: `KV buffer size` then the scorer's own line with the K/V pair)
        logs = [c5 / "scores" / "flores32" / f"{model}.cuda-a100.q8_0" / "run.log", c5 / "rotoff" / "scores" / "flores32" / f"{model}.cuda-a100-rotoff.q8_0" / "run.log"]
        logs += [run / "validation" / model / f"e13l_{t}_{r}.raw.log" for t in ("main", "extended", "japanese") for r in ("on", "off")]
        for logp in logs:
            if not logp.exists():
                continue
            # the call's n_ctx, as the scorer prints it once at startup; the C5 / C5-B logs of the reused cells have 512 there (E13L-A2: not hardcoded)
            mctx = re.search(r"\[llamacpp_score\] \d+ languages, longest window \d+ ids, n_ctx (\d+)", logp.read_text(errors="replace"))
            log_n_ctx = int(mctx.group(1)) if mctx else 512
            buf = None
            for line in logp.read_text(errors="replace").splitlines():
                m = re.search(r"KV buffer size =\s*([\d.]+) MiB", line)
                if m:
                    buf = float(m.group(1))
                m2 = re.search(r"\[llamacpp_score\] (\w+)/(\w+) graph_splits", line)
                if m2 and buf is not None:
                    k, v = m2.group(1), m2.group(2)
                    formula = mm["elems"] * (BITS[k] + BITS[v]) / 8 * log_n_ctx / 2 ** 20
                    kvchk.append(dict(model=model, log=logp.name if logp.name != "run.log" else logp.parent.name, K=k, V=v, n_ctx=log_n_ctx, log_mib=buf,
                                      formula_mib=round(formula, 3), match=abs(buf - formula) < 0.01 * max(formula, 1) + 0.02))
                    buf = None
    if rows:
        run.mkdir(parents=True, exist_ok=True)
        with open(run / "table_e13_large.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (run / "reuse_check.json").write_text(json.dumps(reuse, indent=1) + "\n")
    if kvchk:
        with open(run / "kv_bytes_check.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kvchk[0]))
            w.writeheader()
            w.writerows(kvchk)
    print(len(rows), "rows;", len(kvchk), "kv-bytes lines;", sum(1 for k in kvchk if k["match"]), "match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
