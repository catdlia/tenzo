#!/usr/bin/env python3
"""Independent D-A18 recount from raw windows.csv @f00f0a09 (branch claude/2026-12-19-colab).

No import of scripts/bits_da18_da19.py / scripts/bits_da16.py; all math below is own code.
Uses the 25.12 13:15 amendment:
  * no_anchor = 0.5*log2(KL16_base(taught)/KL16_model(taught)) on u16 per token, no clipping;
  * with_anchor = delta16(base,taught) - delta16(model,taught), where delta16 is the crossing delta
    (bits vs own English at L=16, levels 8..64, clip [-1,2]);
  * verdict per cell from no_anchor CI: подешевшала if lo>0, подорожчала if hi<0, else не встановлено;
  * paired window bootstrap 10 000, seed 0 (default_rng(0), same draws for all models/languages);
  * per model+base worst-corpus combined verdict and summary; sibling 9B pair on this card;
  * NLL gate on WMT24++ (taught NLL < instruct and < sibling; pretrained English < instruct English).
Reads raw data only via `git show f00f0a09:...`; does not open core verdict.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
REF = "f00f0a09"
DATA = "results/2026-12-22_req/core_da18"
MODELS = {
    "pretrained": "gemma-2-9b",
    "instruct": "gemma-2-9b-it",
    "mamaylm-9b": "mamaylm-9b",
    "bggpt-9b": "bggpt-9b",
}
PAIR_AI = {"mamaylm-9b": "ukr", "bggpt-9b": "bul"}
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
LEVELS = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0


def show(rel: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{DATA}/{rel}"], text=True)


def load_windows(name: str, corpus: str) -> dict:
    rows = list(csv.DictReader(io.StringIO(show(f"{MODELS[name]}/windows.csv"))))
    raw = {}
    for r in rows:
        if r["corpus"] != corpus:
            continue
        lang, sch = r["lang"], r["scheme"]
        key = "fp" if sch == "fp" else (int(sch[1:]) if sch.startswith("u") and sch[1:].isdigit() and int(sch[1:]) in LEVELS else None)
        if key is None:
            continue
        raw.setdefault(lang, {}).setdefault(key, {})[int(r["window"])] = (
            float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]),
        )
    out = {}
    for lang, by in raw.items():
        out[lang] = {}
        for key, byw in by.items():
            ws = sorted(byw)
            out[lang][key] = dict(
                w=np.array(ws, dtype=int),
                n=np.array([byw[w][0] for w in ws], dtype=float),
                kl=np.array([byw[w][1] for w in ws], dtype=float),
                lp=np.array([byw[w][2] for w in ws], dtype=float),
            )
    return out


def draws(nw=32, b=B, seed=SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def ci(arr) -> dict:
    arr = np.asarray(arr, dtype=float)
    x = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)),
                nan=int((~np.isfinite(arr[1:])).sum()))


def cross_delta(curves: dict, target: np.ndarray) -> np.ndarray:
    xs = np.log2(np.array(LEVELS, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in LEVELS], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(LEVELS)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = y1 - y0
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    b = xs[i] + (t - y0) * (xs[i + 1] - xs[i]) / den
    d = b - 4.0
    d = np.where((b < xs[0] - 1) | (b > xs[-1] + 1), np.nan, d)
    return np.clip(d, -1.0, 2.0)


def delta_boot(w: dict, lang: str, C: np.ndarray) -> np.ndarray:
    en = w["eng"][16]
    target = (C @ en["kl"]) / (C @ en["n"])
    curves = {L: (C @ w[lang][L]["kl"]) / (C @ w[lang][L]["n"]) for L in LEVELS}
    return cross_delta(curves, target)


def no_anchor(base_w: dict, model_w: dict, lang: str, C: np.ndarray) -> np.ndarray:
    b = base_w[lang][16]; m = model_w[lang][16]
    kb = (C @ b["kl"]) / (C @ b["n"])
    km = (C @ m["kl"]) / (C @ m["n"])
    return 0.5 * np.log2(kb / km)


def nll_per_token(w: dict, lang: str) -> float:
    d = w[lang]["fp"]
    return float(-d["lp"].sum() / d["n"].sum())


def fmt(q: dict) -> str:
    return f"{q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def main() -> int:
    reasons = []
    loaded, metas = {}, {}
    for corpus in ("ntrex", "wmt24pp"):
        for name in MODELS:
            m = json.loads(show(f"{MODELS[name]}/meta.json"))
            w = load_windows(name, corpus)
            metas.setdefault(name, m)
            loaded[name, corpus] = w
            eg = m.get("eager_max_abs_dlp")
            if eg is None or float(eg) >= 1e-3:
                reasons.append(f"eager gate {name}: {eg}")
            if (m.get("rot_pre"), m.get("rot_seed")) != (0, 0):
                reasons.append(f"rotation meta {name}: {(m.get('rot_pre'), m.get('rot_seed'))}")
            if m.get("ids_group") != "gemma2":
                reasons.append(f"ids_group {name}: {m.get('ids_group')}")
            for lang in LANGS:
                if lang not in w or "fp" not in w[lang] or any(L not in w[lang] for L in LEVELS):
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                for L in LEVELS:
                    if not np.array_equal(w[lang][L]["n"], w[lang]["fp"]["n"]):
                        reasons.append(f"n mismatch {name} {corpus} {lang} u{L} vs fp")
                ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                if not np.all(np.isfinite(ks)) or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    hws = {}
    for name, m in metas.items():
        info = m.get("info", {})
        hws[name] = (tuple(info.get("gpus", [])), m.get("gpu_name"), info.get("torch"), info.get("transformers"))
    if len(set(hws.values())) != 1 or not any("A100" in str(g) for g in hws["pretrained"][0]):
        reasons.append(f"different/invalid hardware: {sorted(map(str, set(hws.values())))}")
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded["pretrained", corpus]
        for name in MODELS:
            w = loaded[name, corpus]
            for lang in LANGS:
                if lang not in w:
                    continue
                if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                    reasons.append(f"tokens differ {name} vs pretrained {corpus} {lang}")
                for L in LEVELS:
                    if not np.array_equal(ref[lang][L]["n"], w[lang][L]["n"]):
                        reasons.append(f"tokens differ {name} vs pretrained {corpus} {lang} u{L}")
    # NLL gate on WMT24++
    wp = loaded["pretrained", "wmt24pp"]
    wi = loaded["instruct", "wmt24pp"]
    wm = loaded["mamaylm-9b", "wmt24pp"]
    wb = loaded["bggpt-9b", "wmt24pp"]
    nll_gate = dict(
        pretrained_eng=nll_per_token(wp, "eng"),
        instruct_eng=nll_per_token(wi, "eng"),
        mamaylm_ukr=nll_per_token(wm, "ukr"),
        instruct_ukr=nll_per_token(wi, "ukr"),
        bggpt_ukr=nll_per_token(wb, "ukr"),
        bggpt_bul=nll_per_token(wb, "bul"),
        instruct_bul=nll_per_token(wi, "bul"),
        mamaylm_bul=nll_per_token(wm, "bul"),
    )
    checks = {
        "pretrained_eng_lt_instruct_eng": nll_gate["pretrained_eng"] < nll_gate["instruct_eng"],
        "mamaylm_ukr_lt_instruct_ukr": nll_gate["mamaylm_ukr"] < nll_gate["instruct_ukr"],
        "mamaylm_ukr_lt_bggpt_ukr": nll_gate["mamaylm_ukr"] < nll_gate["bggpt_ukr"],
        "bggpt_bul_lt_instruct_bul": nll_gate["bggpt_bul"] < nll_gate["instruct_bul"],
        "bggpt_bul_lt_mamaylm_bul": nll_gate["bggpt_bul"] < nll_gate["mamaylm_bul"],
    }
    nll_gate["checks"] = checks
    nll_gate["ok"] = all(checks.values())
    for k, ok in checks.items():
        if not ok:
            reasons.append(f"NLL gate failed: {k}")
    nll_gate["ratios_model_over_pretrained"] = {
        "mamaylm-9b|ukr": nll_gate["mamaylm_ukr"] / nll_gate["pretrained_eng"] if False else
                         nll_per_token(wm, "ukr") / max(nll_per_token(wp, "ukr"), 1e-30),
        "bggpt-9b|bul": nll_per_token(wb, "bul") / max(nll_per_token(wp, "bul"), 1e-30),
    }
    if reasons:
        print("D-A18 GATES FAILED:", sorted(set(reasons)))
        return 1

    C = draws()
    out = dict(source_ref=REF, bootstrap=dict(draws=B, seed=SEED, method="paired 32 windows, default_rng(0)"),
               gates=dict(passed=True, nll_gate=nll_gate, hardware=sorted(map(str, set(hws.values())))[0]),
               corpora={})
    for corpus in ("ntrex", "wmt24pp"):
        w = {name: loaded[name, corpus] for name in MODELS}
        deltas = {name: {lang: delta_boot(w[name], lang, C) for lang in ("ukr", "bul")} for name in MODELS}
        cells = {}
        for base in ("pretrained", "instruct"):
            for model, taught in PAIR_AI.items():
                no = no_anchor(w[base], w[model], taught, C)
                qn = ci(no)
                wa = deltas[base][taught] - deltas[model][taught]
                qw = ci(wa)
                verdict = "подешевшала" if qn["lo"] > 0 else "подорожчала" if qn["hi"] < 0 else "не встановлено"
                key = f"{base}|{model}|{taught}"
                cells[key] = dict(no_anchor=qn, with_anchor=qw, verdict=verdict,
                                  nll_ratio_model_over_pretrained=nll_per_token(w[model], taught) /
                                  max(nll_per_token(w["pretrained"], taught), 1e-30))
                print(f"{corpus} {key}: no_anchor {fmt(qn)} {verdict}; with_anchor {fmt(qw)}")
        e_uk = deltas["bggpt-9b"]["ukr"] - deltas["mamaylm-9b"]["ukr"]
        e_bul = deltas["mamaylm-9b"]["bul"] - deltas["bggpt-9b"]["bul"]
        e_mean = 0.5 * (e_uk + e_bul)
        sib = dict(ukr=ci(e_uk), bul=ci(e_bul), mean=ci(e_mean))
        sib_verdict = ("не повторено" if sib["mean"]["hi"] < 0.12 else
                       "повторено" if sib["ukr"]["lo"] > 0 and sib["bul"]["lo"] > 0 else "невизначено")
        out["corpora"][corpus] = dict(cells=cells, sibling_9b_on_this_card=sib, sibling_verdict=sib_verdict,
                                      n_models_tokens_same=True)
        print(f"{corpus} sibling 9B on this card: {sib_verdict} ukr {fmt(sib['ukr'])} bul {fmt(sib['bul'])} mean {fmt(sib['mean'])}")

    def combined(base: str, model: str) -> str:
        vs = [out["corpora"][c]["cells"][f"{base}|{model}|{PAIR_AI[model]}"]["verdict"] for c in ("ntrex", "wmt24pp")]
        if all(v == "подешевшала" for v in vs):
            return "подешевшала"
        if any(v == "подорожчала" for v in vs):
            return "подорожчала"
        return "не встановлено"

    vpre = {m: combined("pretrained", m) for m in PAIR_AI}
    vinst = {m: combined("instruct", m) for m in PAIR_AI}
    out["verdicts_pre"] = vpre
    out["verdicts_inst"] = vinst
    if all(v == "подешевшала" for v in vpre.values()):
        summary = "на 9B спад є і проти pretrained бази"
    elif any(v == "подешевшала" for v in vpre.values()):
        summary = "лише в " + ", ".join(m for m, v in vpre.items() if v == "подешевшала")
    elif all(v == "подешевшала" for v in vinst.values()):
        summary = "на 9B, як і на 4B, спад видно лише проти instruct-бази; «здешевлює» — лише відносно неї"
    else:
        summary = "спаду не видно ні проти pretrained, ні проти instruct: " + json.dumps(
            {"pretrained": vpre, "instruct": vinst}, ensure_ascii=False)
    out["summary"] = summary
    out["worst_corpus_verdicts"] = {"pretrained": vpre, "instruct": vinst}
    print("SUMMARY:", summary)

    (HERE / "recount_da18.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# D-A18 independent recount from raw windows.csv",
        "",
        f"Source: `origin/claude/2026-12-19-colab` @ `{REF}` (`results/2026-12-22_req/core_da18/`). "
        "Own code; core verdict not opened before these numbers.",
        "Measure: no_anchor = 0.5·log2(KL16_base(taught)/KL16_model(taught)) on u16 per token (no clipping); "
        "with_anchor = delta16(base) − delta16(model) (crossing delta vs own English L=16, levels 8..64, clip [−1,2]); "
        "paired window bootstrap 10 000, default_rng(0), row 0 full sample.",
        "",
        "## Gates",
        f"- Passed: eager<1e-3, rotation (0,0), ids_group=gemma2, KL strictly falls, token counts equal across all four models "
        f"(both corpora, all 8 languages), same hardware: {sorted(map(str, set(hws.values())))[0]}.",
        "- NLL gate WMT24++ (NLL per token): " + json.dumps(nll_gate, ensure_ascii=False),
        "",
        "## 8 cells (2 bases × 2 models × 2 corpora)",
        "",
        "| Corpus | Base | Model | Taught | no_anchor [95% CI] | with_anchor [95% CI] | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for corpus in ("ntrex", "wmt24pp"):
        for key, c in out["corpora"][corpus]["cells"].items():
            base, model, taught = key.split("|")
            lines.append(f"| {corpus} | {base} | {model} | {taught} | {fmt(c['no_anchor'])} | {fmt(c['with_anchor'])} | **{c['verdict']}** |")
    lines += ["", "## Sibling 9B pair on this card (A100)", "",
              "| Corpus | ukr (95% CI) | bul (95% CI) | mean (95% CI) | Verdict |", "|---|---|---|---|---|"]
    for corpus in ("ntrex", "wmt24pp"):
        s = out["corpora"][corpus]["sibling_9b_on_this_card"]
        lines.append(f"| {corpus} | {fmt(s['ukr'])} | {fmt(s['bul'])} | {fmt(s['mean'])} | **{out['corpora'][corpus]['sibling_verdict']}** |")
    lines += ["", "## Combined (worst corpus) and summary", "",
              f"- pretrained: {json.dumps(vpre, ensure_ascii=False)}",
              f"- instruct: {json.dumps(vinst, ensure_ascii=False)}",
              f"- summary: **{summary}**"]
    (HERE / "RECOUNT_DA18.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "RECOUNT_DA18.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
