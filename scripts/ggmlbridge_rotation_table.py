#!/usr/bin/env python3
"""T54 bridge, amendment B-A5 items 11-13 (and B-A6 item 6): the on/off table of the engine's attention rotation.

For every model that has two sets of llama.cpp scores - the default engine (rotation ON) and the engine with LLAMA_ATTN_ROT_DISABLE=1 (rotation OFF) - on the
same device, build, weights and windows, and for every configuration with a quantized cache present in both, and for EN and each other language L of the corpus:

    rel_L(on), rel_L(off)  (per cent, relative to the f16/f16 base of the SAME set)
    D_L  = rel_L(off) - rel_L(on)       (percentage points; > 0 means the rotation lowers the harm)
    R(on), R(off), D_R = R(off) - R(on) (R = rel_L - rel_EN, percentage points)

with 95 % percentile intervals from ONE paired bootstrap per corpus: 10 000 resamples of the window indices, default_rng(0).integers(0, N, (10000, N)), the same
index set for on, off, EN and L (windows are parallel). Labels are a function of the intervals only (no verdict, no mechanism): see PLAN.md B-A5 item 12.

    python scripts/ggmlbridge_rotation_table.py [--out results/2026-12-19_ggmlbridge]
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

R = ROOT / "results"
T53 = R / "2026-12-19_realkv" / "scores"
BR = R / "2026-12-19_ggmlbridge"
BOOT, HARM_FLOOR = 10000, 0.5
CFGS = [("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q8_0"), ("q8_0", "q4_0"), ("q5_1", "q5_1")]
LAPTOP = "laptop CPU (Intel i3-1215U), llama.cpp 7b923e6, FA, Q8_0"
KAGGLE_T4 = "Kaggle T4 CUDA (kernel `pair`/`rotoff-pair`), llama.cpp 7b923e6, FA, Q8_0"
Q7_LABEL = "V2 per A4 (post hoc); V4 passed; llama.cpp is an fp32-like reference to 0.0008 (outside the headline counts)"


def entry(model, device, groups, label=""):
    return dict(model=model, device=device, groups=groups, label=label)


SETS = [
    entry("qwen2.5-1.5b", LAPTOP, [dict(corpus="flores32", langs=["en", "uk"], N=32, on=T53 / "flores32/qwen2.5-1.5b.cpu.q8_0", off=BR / "engine_norot/qwen2.5-1.5b.cpu.q8_0.norot")]),
    entry("eurollm-1.7b", LAPTOP, [dict(corpus="flores32", langs=["en", "uk"], N=32, on=T53 / "flores32/eurollm-1.7b.cpu.q8_0", off=BR / "engine_norot/eurollm-1.7b.cpu.q8_0.norot")]),
    entry("olmo-2-1b", LAPTOP + " (n_ctx 768)", [dict(corpus="flores32", langs=["en", "uk"], N=32, on=BR / "engine_olmo2/olmo-2-1b.cpu.q8_0", off=BR / "engine_olmo2/olmo-2-1b.cpu.q8_0.norot")]),
]
for m in ("gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0"):
    SETS.append(entry(m, KAGGLE_T4, [
        dict(corpus="flores32", langs=["en", "uk"], N=32, on=T53 / f"flores32/{m}.cuda.q8_0", off=BR / f"rotoff/scores/flores32/{m}.cuda.q8_0"),
        dict(corpus="flores11", langs=["en", "bg"], N=48, on=T53 / f"flores11/{m}.cuda.q8_0", off=BR / f"rotoff/scores/flores11/{m}.cuda.q8_0")]))
SETS.append(entry("qwen2.5-7b", KAGGLE_T4, [dict(corpus="flores32", langs=["en", "uk"], N=32, on=T53 / "flores32/qwen2.5-7b.cuda.q8_0", off=BR / "rotoff/scores/flores32/qwen2.5-7b.cuda.q8_0")], label=Q7_LABEL))
E13_CFGS = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
for m, dev in (("qwen2.5-0.5b", "Kaggle T4 CUDA (kernel e13-qwen05, B-A7), llama.cpp 7b923e6, FA, Q8_0"),
               ("qwen2.5-3b", "Kaggle T4 CUDA (kernel e13-qwen3b), llama.cpp 7b923e6, FA, Q8_0")):
    b = BR / f"e13_s/{m}.cuda.q8_0"
    SETS.append(entry(m, dev, [
        dict(corpus="flores32x7", langs=["en", "de", "uk", "bg", "pl", "cs", "tr"], N=32, on=b / "on/main7", off=b / "off/main7", cfgs=E13_CFGS),
        dict(corpus="flores32-el(n_ctx1280)", langs=["en", "el"], N=32, on=b / "on/el", off=b / "off/el", cfgs=E13_CFGS, en_from=(b / "on/main7", b / "off/main7"))]))


def cfg_name(c):
    return f"{c[0]}_{c[1]}"


def nll_arrays(d: pathlib.Path, cfg, lang, N):
    """per-window NLL sums of a configuration and of the base of the same set; None if a file is missing/incomplete"""
    pc, pb = d / f"{cfg_name(cfg)}_{lang}.txt", d / f"{cfg_name(('f16', 'f16'))}_{lang}.txt"
    if not (pc.exists() and pb.exists()):
        return None
    sc, sb = M.read_scores(pc), M.read_scores(pb)
    if sorted(sc) != list(range(N)) or sorted(sb) != list(range(N)):
        return None
    B = np.array([-sb[w].sum() for w in range(N)])
    C = np.array([-sc[w].sum() for w in range(N)])
    T = np.array([len(sb[w]) for w in range(N)])
    return dict(B=B, C=C, T=T)


def hdr(path):
    import re
    first = open(path, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def relboot(a, idx):
    """pooled rel in per cent: point and bootstrap"""
    p = 100 * (a["C"].sum() - a["B"].sum()) / a["B"].sum()
    b = 100 * (a["C"][idx].sum(1) - a["B"][idx].sum(1)) / a["B"][idx].sum(1)
    return p, b


def label(Dci, hi_on, hi_off):
    if hi_on <= HARM_FLOOR and hi_off <= HARM_FLOOR:
        return "no harm"
    return "rot lowers" if Dci[0] > 0 else "rot raises" if Dci[1] < 0 else "no difference"


def fmt(p, lo, hi, d=2):
    return f"{p:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def build():
    rows, missing = [], []
    for s in SETS:
        for g in s["groups"]:
            N = g["N"]
            idx = np.random.default_rng(0).integers(0, N, size=(BOOT, N))  # fresh generator per corpus, as T53
            cfgs = g.get("cfgs", CFGS)
            en_on, en_off = g.get("en_from", (g["on"], g["off"]))
            for cfg in cfgs:
                data, ok = {}, True
                for lang in g["langs"]:
                    d_on, d_off = (en_on, en_off) if lang == "en" else (g["on"], g["off"])
                    a_on, a_off = nll_arrays(d_on, cfg, lang, N), nll_arrays(d_off, cfg, lang, N)
                    if a_on is None or a_off is None:
                        ok = False
                        break
                    data[lang] = (a_on, a_off, d_on, d_off)
                if not ok:
                    missing.append(f"{s['model']} {g['corpus']} {cfg_name(cfg)}")
                    continue
                rel = {lang: (relboot(data[lang][0], idx), relboot(data[lang][1], idx)) for lang in data}
                (pe_on, be_on), (pe_off, be_off) = rel["en"]
                for lang in g["langs"]:
                    if lang == "en":
                        continue
                    (pl_on, bl_on), (pl_off, bl_off) = rel[lang]
                    DL, DE = bl_off - bl_on, be_off - be_on
                    R_on, R_off = bl_on - be_on, bl_off - be_off
                    DR = R_off - R_on
                    ci = lambda x: tuple(M.ci(x))  # noqa: E731
                    lab_en = label(ci(DE), ci(be_on)[1], ci(be_off)[1])
                    lab_l = label(ci(DL), ci(bl_on)[1], ci(bl_off)[1])
                    pattern = ("EN only" if lab_en == "rot lowers" and lab_l in ("no difference", "rot raises") else "both lowered" if lab_en == lab_l == "rot lowers"
                               else f"EN {lab_en}; {lang.upper()} {lab_l}")
                    # same base in the two sets? (gate G2): per-window base NLL of the two sets and pooled ratio
                    a_on_l, a_off_l = data[lang][0], data[lang][1]
                    max_dw = float(np.max(np.abs(a_on_l["B"] - a_off_l["B"])))
                    ratio = float(a_off_l["B"].sum() / a_on_l["B"].sum())
                    h_on, h_off = hdr(data[lang][2] / f"{cfg_name(cfg)}_{lang}.txt"), hdr(data[lang][3] / f"{cfg_name(cfg)}_{lang}.txt")
                    rows.append(dict(
                        model=s["model"], label=s["label"], device=s["device"], corpus=g["corpus"], K=cfg[0], V=cfg[1], lang=lang,
                        rel_en_on=pe_on, rel_en_on_lo=ci(be_on)[0], rel_en_on_hi=ci(be_on)[1], rel_en_off=pe_off, rel_en_off_lo=ci(be_off)[0], rel_en_off_hi=ci(be_off)[1],
                        rel_l_on=pl_on, rel_l_on_lo=ci(bl_on)[0], rel_l_on_hi=ci(bl_on)[1], rel_l_off=pl_off, rel_l_off_lo=ci(bl_off)[0], rel_l_off_hi=ci(bl_off)[1],
                        D_en=pe_off - pe_on, D_en_lo=ci(DE)[0], D_en_hi=ci(DE)[1], D_l=pl_off - pl_on, D_l_lo=ci(DL)[0], D_l_hi=ci(DL)[1],
                        R_on=pl_on - pe_on, R_on_lo=ci(R_on)[0], R_on_hi=ci(R_on)[1], R_off=pl_off - pe_off, R_off_lo=ci(R_off)[0], R_off_hi=ci(R_off)[1],
                        D_R=(pl_off - pe_off) - (pl_on - pe_on), D_R_lo=ci(DR)[0], D_R_hi=ci(DR)[1],
                        label_en=lab_en, label_l=lab_l, pattern=pattern, base_ratio_off_over_on=ratio, base_max_window_dnll=max_dw,
                        engine_on=f"{h_on.get('engine')} {h_on.get('commit', '')[:7]} {h_on.get('backend')} {h_on.get('wtype')} threads={h_on.get('threads')} n_ctx={h_on.get('n_ctx')}",
                        engine_off=f"{h_off.get('engine')} {h_off.get('commit', '')[:7]} {h_off.get('backend')} {h_off.get('wtype')} threads={h_off.get('threads')} n_ctx={h_off.get('n_ctx')}",
                        n_windows=N))
    return rows, missing


def markdown(rows, missing):
    out = ["# Rotation on/off (engine, same device and weights)", "",
           "`rel` = pooled relative NLL increase over the `f16/f16` base of the same set, per cent; `D = off - on` (pp; > 0: the rotation lowers the harm); `R = rel_L - rel_EN` (pp); 95 % paired-bootstrap intervals (windows resampled jointly for on, off, EN and L; 10 000; seed 0).",
           "Labels (PLAN B-A5 item 12) are a function of the intervals only: `rot lowers` / `rot raises` / `no difference` for `D`; `no harm` if the upper bound of `rel` is at most 0.5 pp in both sets. **EN only** = EN lowered and the other language not lowered; **both lowered** = both lowered.", ""]
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    out.append("## Pattern counts per model\n")
    out.append("| model | cells | EN only | both lowered | other patterns |")
    out.append("|---|---|---|---|---|")
    for m in models:
        rr = [r for r in rows if r["model"] == m]
        cnt = {}
        for r in rr:
            cnt[r["pattern"]] = cnt.get(r["pattern"], 0) + 1
        other = "; ".join(f"{k}: {v}" for k, v in sorted(cnt.items()) if k not in ("EN only", "both lowered"))
        out.append(f"| {m}{' (' + rr[0]['label'] + ')' if rr[0]['label'] else ''} | {len(rr)} | {cnt.get('EN only', 0)} | {cnt.get('both lowered', 0)} | {other} |")
    for m in models:
        rr = [r for r in rows if r["model"] == m]
        out.append(f"\n## {m}" + (f"  \n*{rr[0]['label']}*" if rr[0]["label"] else ""))
        out.append(f"\nDevice: {rr[0]['device']}.\n")
        out.append("| corpus | K/V | lang | rel EN on → off | rel L on → off | D EN [CI] | D L [CI] | R on → off | D R [CI] | pattern | base off/on (max window dNLL) |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rr:
            out.append(f"| {r['corpus']} | {r['K']}/{r['V']} | {r['lang']} | {r['rel_en_on']:+.2f} → {r['rel_en_off']:+.2f} | {r['rel_l_on']:+.2f} → {r['rel_l_off']:+.2f} | "
                       f"{fmt(r['D_en'], r['D_en_lo'], r['D_en_hi'])} | {fmt(r['D_l'], r['D_l_lo'], r['D_l_hi'])} | {r['R_on']:+.2f} → {r['R_off']:+.2f} | "
                       f"{fmt(r['D_R'], r['D_R_lo'], r['D_R_hi'])} | {r['pattern']} | {r['base_ratio_off_over_on']:.6f} ({r['base_max_window_dnll']:.4g}) |")
    if missing:
        out += ["", "## Cells absent (no complete score files in one of the two sets)", ""] + [f"- {x}" for x in missing]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BR))
    a = ap.parse_args()
    rows, missing = build()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "rotation_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / "rotation_table.md").write_text(markdown(rows, missing), encoding="utf-8")
    (out / "rotation_table.json").write_text(json.dumps(dict(rows=len(rows), missing=missing), indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows; models: {sorted(set(r['model'] for r in rows))}; absent cells: {len(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
