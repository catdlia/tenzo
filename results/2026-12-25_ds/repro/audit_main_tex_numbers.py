#!/usr/bin/env python3
"""Audit numeric result mentions in paper main_8.tex against closed sources (read-only).

Reads via `git show` only:
  - origin/claude/2026-12-22-paper: paper/latex/main_8.tex, generated/tab_siblings.tex, generated/tab_text_cost.tex
  - origin/agent2/2026-12-24-agy: results/2026-12-24_agy/numbers/NUMBERS.md
  - origin/claude/2026-12-22-bits: ONLY the whitelist of closed support result JSON files below
Never opens data of D-A9/16/17/18/19/20/21 and never modifies paper/ or other branches.

Writes results/2026-12-25_ds/repro/MAIN_TEX_NUMBERS_DIFF.md by default.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent / "MAIN_TEX_NUMBERS_DIFF.md"
PAPER_REF = "origin/claude/2026-12-22-paper"
NUM_REF = "origin/agent2/2026-12-24-agy"
BITS_REF = "origin/claude/2026-12-22-bits"
NUMBERS_PATH = "results/2026-12-24_agy/numbers/NUMBERS.md"
CORE_INTERVALS_PATH = "results/paper/core_intervals.json"
SUPPORT = "results/2026-12-22_support/"
ALLOWED_JSON = (
    "cache_siblings.json", "d2_beside.json", "d2_eleven.json", "da12_q4km.json",
    "da13_cache.json", "da13_weights.json", "da14_control.json", "direction.json",
    "gguf.json", "nbsp_check.json", "weights.json", "weights_siblings.json",
    "weights_siblings_7b.json", "weights_siblings_9b.json", "weights_control_7b.json",
    "weights_base_7b.json",
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def rev(ref: str) -> str:
    return git("rev-parse", ref).strip()


def show(ref: str, path: str) -> str:
    return git("show", f"{ref}:{path}")


def jload(name: str) -> dict:
    if name not in ALLOWED_JSON:
        raise ValueError(f"refuse to open non-closed source {name}")
    return json.loads(show(BITS_REF, SUPPORT + name))


def fmt(v: float, signed: bool = False) -> str:
    if signed:
        return f"{v:+.4f}".replace("-", "−")
    return f"{v:.4f}"


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def parse_num(s: str) -> tuple[float, int]:
    t = s.replace("−", "-").replace("+", "").strip()
    t = t.replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    x = m.group(0)
    dec = len(x.split(".")[1]) if "." in x else 0
    return float(x), dec


def pval(d: dict, keys: list[str]) -> tuple[float, float, float]:
    """Return (point, lo, hi) from a nested dict chain like ['mean']."""
    x = d
    for k in keys:
        x = x[k]
    return float(x["point"]), float(x["lo"]), float(x["hi"])


def rounded_compare(printed: str, expected: float) -> str:
    val, dec = parse_num(printed)
    tol = 0.5 * 10 ** (-dec) + 1e-9
    diff = abs(val - expected)
    if diff <= tol:
        return "OK"
    if diff <= 1.5 * 10 ** (-dec):
        return "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ"
    return "РОЗБІЖНІСТЬ"


def main() -> int:
    paper_sha, num_sha, bits_sha = rev(PAPER_REF), rev(NUM_REF), rev(BITS_REF)
    tex = show(PAPER_REF, "paper/latex/main_8.tex")
    tab_sib = show(PAPER_REF, "paper/latex/generated/tab_siblings.tex")
    tab_cost = show(PAPER_REF, "paper/latex/generated/tab_text_cost.tex")
    numbers_md = show(NUM_REF, NUMBERS_PATH)
    corej = json.loads(show(PAPER_REF, CORE_INTERVALS_PATH))
    ci = corej["intervals"]
    tex_main = show(PAPER_REF, "paper/latex/main.tex")
    J = {n: jload(n) for n in ALLOWED_JSON}

    cs = J["cache_siblings.json"]
    ws = J["weights_siblings.json"]
    ws7 = J["weights_siblings_7b.json"]
    ws9 = J["weights_siblings_9b.json"]
    wc = J["weights_control_7b.json"]
    wb = J["weights_base_7b.json"]
    d14 = J["da14_control.json"]
    dc = J["da13_cache.json"]
    dw = J["da13_weights.json"]
    d12 = J["da12_q4km.json"]
    d2e = J["d2_eleven.json"]["eleven_pairs"]
    d2b = J["d2_beside.json"]
    dirj = J["direction.json"]
    gg = J["gguf.json"]
    wt = J["weights.json"]
    nb = J["nbsp_check.json"]
    gt = tab_cost  # token share comes from generated table / paper recount

    checks: list[dict] = []

    def add(source: str, claim: str, pattern: str, expected: list[float], note: str = "", seed_ci: bool = False) -> None:
        m = re.search(pattern, tex, flags=re.S)
        if not m:
            checks.append(dict(ok=False, status="НЕ ЗНАЙДЕНО", source=source, claim=claim,
                               loc="—", paper="—", data="; ".join(f"{x:.4f}" for x in expected), note=note))
            return
        groups = list(m.groups())
        if len(groups) != len(expected):
            checks.append(dict(ok=False, status="ПОМИЛКА ШАБЛОНУ", source=source, claim=claim,
                               loc=f"main_8.tex:{line_of(tex, m.start())}", paper=str(groups),
                               data=str(expected), note=note))
            return
        sts = [rounded_compare(g, e) for g, e in zip(groups, expected)]
        rank = {"OK": 0, "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ": 1, "РОЗБІЖНІСТЬ": 2}
        worst = max(sts, key=lambda s: rank[s])
        detail = "; ".join(f"{g} vs {e:.4f}" for g, e, st in zip(groups, expected, sts) if st != "OK")
        if seed_ci and worst != "OK":
            seed_note = "інший бутстреп seed paper (numbers_short.md), не розбіжність; вердикти ті самі (agy/ds_agy_18)"
            note = (note + " — " if note else "") + seed_note
            checks.append(dict(ok=True, status="ІНШИЙ БУТСТРЕП SEED (numbers_short.md)", source=source, claim=claim,
                               loc=f"main_8.tex:{line_of(tex, m.start())}",
                               paper=", ".join(g.replace("\\%", "%") for g in groups),
                               data=", ".join(f"{e:.4f}" for e in expected), note=note, detail=detail))
            return
        checks.append(dict(ok=worst == "OK", status=worst, source=source, claim=claim,
                           loc=f"main_8.tex:{line_of(tex, m.start())}",
                           paper=", ".join(g.replace("\\%", "%") for g in groups),
                           data=", ".join(f"{e:.4f}" for e in expected), note=note, detail=detail))

    def add_meta(source: str, claim: str, pattern: str, expected: list[float], note: str = "") -> None:
        """Like add(), but numbers are inside a sentence that also has signs/braces; pattern groups are the printed values."""
        add(source, claim, pattern, expected, note)

    # ---------------- siblings cache ----------------
    add("cache_siblings.json 4b ntrex/wmt24pp mean", "first pair cache 0.25 and 0.24 on both corpora",
        r"first pair is a finding, on both corpora \(\$([0-9.]+)\$, \$([0-9.]+)\$\)",
        [cs["4b ntrex"]["mean"]["point"], cs["4b wmt24pp"]["mean"]["point"]])
    add("cache_siblings.json 9b/7b ntrex mean", "Gemma-2-9B 0.50 and Mistral-7B 1.01",
        r"on Gemma-2-9B \(\$([0-9.]+)\$\) and Mistral-7B \(\$([0-9.]+)\$\)",
        [cs["9b ntrex"]["mean"]["point"], cs["7b ntrex"]["mean"]["point"]])
    # tab_siblings values checked separately against JSON
    sib_lines = tab_sib.splitlines()
    def sib_cell(header: str, label: str) -> str | None:
        in_sec = False
        for ln in sib_lines:
            if ln.startswith(header):
                in_sec = True
            elif ln.startswith("Midrule") or ln.startswith("\\midrule"):
                in_sec = False
            if in_sec and label in ln:
                vals = re.findall(r"&\s*\$([0-9.]+)\$\s*\$\[", ln)
                if vals:
                    return vals[0]
        return None

    for key, header, label, val in (
            ("4b wmt24pp", "Gemma-3-4B", "MamayLM (UK) & cache, WMT24++", cs["4b wmt24pp"]["mean"]["point"]),
            ("9b wmt24pp", "Gemma-2-9B", "MamayLM (UK) & cache, WMT24++", cs["9b wmt24pp"]["mean"]["point"]),
            ("7b wmt24pp", "Mistral-7B", "Bielik (PL) & cache, WMT24++", cs["7b wmt24pp"]["mean"]["point"])):
        mval = sib_cell(header, label)
        if mval is not None:
            m = types.SimpleNamespace(group=lambda i, v=mval: v)
        else:
            m = None
        if m:
            st = rounded_compare(m.group(1), val)
            checks.append(dict(ok=st == "OK", status=st, source="cache_siblings.json " + key,
                               claim=f"tab_siblings {label} mean", loc="tab_siblings.tex",
                               paper=m.group(1), data=f"{val:.4f}"))
        else:
            checks.append(dict(ok=False, status="НЕ ЗНАЙДЕНО", source="cache_siblings.json " + key,
                               claim=f"tab_siblings {label}", loc="tab_siblings.tex", paper="—", data=f"{val:.4f}"))
    add("cache_siblings.json 7b ntrex pol/deu", "7B cache NTREX 1.36 / 0.66 anchored",
        r"Polish / German: \$([0-9.]+)\$ / \$([0-9.]+)\$ against English",
        [cs["7b ntrex"]["pol"]["point"], cs["7b ntrex"]["deu"]["point"]])
    add("weights_siblings.json/9b/7b ntrex mean", "weights means 0.21, 0.43, 0.84",
        r"means \$([0-9.]+)\$, \$([0-9.]+)\$, \$([0-9.]+)\$ and, on Llama-2-7B",
        [ws["mean"]["point"], ws9["mean"]["point"], ws7["mean"]["point"]])

    # ---------------- controls 7B weights ----------------
    def neg_ci(entry: dict) -> tuple[float, float, float]:
        return -entry["point"], -entry["hi"], -entry["lo"]

    uk = neg_ci(wc["dearer in Bielik ukr"])
    de = neg_ci(wc["dearer in Bielik deu"])
    add("weights_control_7b.json dearer in Bielik", "7B weights UK -0.58 [-0.73, -0.43], DE -0.50 [-0.61, -0.39]",
        r"Ukrainian, taught to neither, \$(-?[0-9.]+)\$ \$\[(-?[0-9.]+), (-?[0-9.]+)\]\$, German \$(-?[0-9.]+)\$ \$\[(-?[0-9.]+), (-?[0-9.]+)\]\$",
        [uk[0], uk[1], uk[2], de[0], de[1], de[2]])
    add("weights_control_7b.json effect/largest/SD", "control: 0.84 vs 0.48, diff 0.36 [0.31, 0.42], SD 0.51",
        r"the effect is larger than the largest contrast of untaught languages, \$([0-9.]+)\$ against \$([0-9.]+)\$, difference \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$",
        [wc["effect"]["point"], wc["largest untaught contrast"]["point"],
         wc["effect - largest contrast"]["point"], wc["effect - largest contrast"]["lo"],
         wc["effect - largest contrast"]["hi"]])
    add("weights_control_7b.json SD", "untaught spread SD 0.51",
        r"scatter as widely \(\$([0-9.]+)\$\)", [wc["untaught spread, SD"]["point"]])
    # DE against mean of 3 (linked to DE net all, sign-flipped for "German-taught minus Polish-taught")
    de_all = neg_ci(wc["DE net all"])
    add("weights_control_7b.json DE net all", "DE beyond mean of 3: -0.50 [-0.58, -0.43]",
        r"German against the mean of the three, same sign: \$(-?[0-9.]+)\$ \$\[(-?[0-9.]+), (-?[0-9.]+)\]",
        [de_all[0], de_all[1], de_all[2]])

    # ---------------- D-A13 Llama-2 and BgGPT-7B ----------------
    l2n = dc["ntrex | llama2"]["per_token"]
    l2w = dc["wmt24pp | llama2"]["per_token"]
    l2w_w = dw["ntrex | llama2"]["per_token"]
    add("da13_cache.json ntrex llama2", "Llama-2 NTREX mean 0.35 [0.30, 0.41] and PL +0.14 [-0.00, 0.30]",
        r"where the mean is \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ but Polish alone \$([+-]?[0-9.]+)\$ \$\[(-?[0-9.]+), ([0-9.]+)\]",
        [l2n["mean"]["point"], l2n["mean"]["lo"], l2n["mean"]["hi"],
         l2n["pol"]["point"], l2n["pol"]["lo"], l2n["pol"]["hi"]],
        "paper@6116f648: PL CI hi 0.30 = core_intervals hi 0.29853 (раніше 0.29 з paper seed)")
    add("da13_cache.json wmt24pp llama2", "Llama-2 WMT24++ mean 0.32 [0.27, 0.36]",
        r"met on WMT24\+\+, \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [l2w["mean"]["point"], l2w["mean"]["lo"], l2w["mean"]["hi"]])
    add("da13_weights.json ntrex llama2", "Llama-2 weights mean 0.30 [0.27, 0.33]",
        r"on Llama-2-7B, \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [l2w_w["mean"]["point"], l2w_w["mean"]["lo"], l2w_w["mean"]["hi"]])
    add("da13_cache.json ntrex llama2 untaught", "Llama-2 untaught CS/BG/UK -0.41 to -0.42",
        r"Czech, Bulgarian and Ukrainian by \$(-?[0-9.]+)\$ to \$(-?[0-9.]+)\$",
        (lambda v: [v[0], v[-1]])(sorted((dc["ntrex | llama2"]["untaught"][k]["point"] for k in ("ces", "bul", "ukr")), reverse=True)))
    # BgGPT-7B: same_text mean vs Bielik (bul/pol) and vs LeoLM (bul/deu)
    b_bp_n = dc["ntrex | mistral bul/pol"]["same_text"]["mean"]["point"]
    b_bd_n = dc["ntrex | mistral bul/deu"]["same_text"]["mean"]["point"]
    b_bp_w = dc["wmt24pp | mistral bul/pol"]["same_text"]["mean"]["point"]
    b_bd_w = dc["wmt24pp | mistral bul/deu"]["same_text"]["mean"]["point"]
    add("da13_cache.json mistral third language same_text", "BgGPT-7B 1.21/1.19 vs Bielik and 0.87/0.81 vs LeoLM",
        r"against Bielik \$([0-9.]+)\$ and \$([0-9.]+)\$, against LeoLM \$([0-9.]+)\$ and \$([0-9.]+)\$",
        [b_bp_n, b_bp_w, b_bd_n, b_bd_w])
    add("da13_cache.json tokens_bits bul", "BgGPT vocabulary Bulgarian 0.28 and 0.31 bits",
        r"Bulgarian \$([0-9.]+)\$ and \$([0-9.]+)\$ bits",
        [dc["ntrex | mistral bul/pol"]["tokens_bits"]["bul"], dc["wmt24pp | mistral bul/pol"]["tokens_bits"]["bul"]])
    add("da13_weights.json same_text", "BgGPT weights 1.16 and 0.80",
        r"Bulgarian model on Mistral-7B is consistent here too \(\$([0-9.]+)\$, \$([0-9.]+)\$\)",
        [dw["ntrex | mistral bul/pol"]["same_text"]["mean"]["point"],
         dw["ntrex | mistral bul/deu"]["same_text"]["mean"]["point"]])
    # 9B cache split (from cache_siblings / weights_base? who-pays numbers checked via NUMBERS.md below)

    # ---------------- D-A14 Occiglot ----------------
    o14n = d14["ntrex"]["polish_against_occiglot"]["mean"]
    o14w = d14["wmt24pp"]["polish_against_occiglot"]["mean"]
    add("da14_control.json ociglot mean", "Occiglot 0.88 [0.81, 0.95] and 0.76 [0.70, 0.82]",
        r"rule met on both corpora, \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ and \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [o14n["point"], o14n["lo"], o14n["hi"], o14w["point"], o14w["lo"], o14w["hi"]])
    g14n = d14["ntrex"]["two_german_models"]
    g14w = d14["wmt24pp"]["two_german_models"]
    add("da14_control.json two_german_models", "two German models differ by -0.13 and -0.16",
        r"two German models differ by \$(-?[0-9.]+)\$ and \$(-?[0-9.]+)\$",
        [g14n["point"], g14w["point"]])
    add("da14_control.json share_of_the_effect", "13% and 17% of the effect",
        r", ([0-9]+)\\% and ([0-9]+)\\% of the effect",
        [abs(d14["ntrex"]["share_of_the_effect"]) * 100, abs(d14["wmt24pp"]["share_of_the_effect"]) * 100])
    w14n = d14["ntrex"]["without_english"]["two German"]
    w14w = d14["wmt24pp"]["without_english"]["two German"]
    add("da14_control.json without_english two German (paper convention)", "without reference (Occiglot minus LeoLM): Polish -0.32/-0.40; German +0.02/+0.04",
        r"Polish \$(-?[0-9.]+)\$ and \$(-?[0-9.]+)\$, German \$([+-]?[0-9.]+)\$ and \$([+-]?[0-9.]+)\$ \(minus: loses less in Occiglot\)",
        [w14n["pol"]["point"], w14w["pol"]["point"], -w14n["deu"]["point"], -w14w["deu"]["point"]],
        "paper c21cf8e3 явно задав конвенцію: loss Occiglot - LeoLM; у JSON поле deu має протилежний знак (leolm-occiglot), тому в перевірці воно інвертоване: +0.0193/+0.0417")

    # ---------------- D-A12 real Q4_K_M ----------------
    q4 = d12["pairs"]
    add("da12_q4km.json means", "Q4_K_M 4B 0.17 [0.15, 0.20], 9B 0.41 [0.37, 0.46], 7B 0.85 [0.79, 0.90]",
        r"4B \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$, 9B \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$, 7B \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [q4["4b"]["mean"]["point"], q4["4b"]["mean"]["lo"], q4["4b"]["mean"]["hi"],
         q4["9b"]["mean"]["point"], q4["9b"]["mean"]["lo"], q4["9b"]["mean"]["hi"],
         q4["7b"]["mean"]["point"], q4["7b"]["mean"]["lo"], q4["7b"]["mean"]["hi"]])
    add("da12_q4km.json placebo_max", "Q4_K_M largest contrast 0.03, 0.08, 0.31",
        r"largest contrast of untaught languages \$([0-9.]+)\$, \$([0-9.]+)\$, \$([0-9.]+)\$",
        [q4["4b"]["placebo_max"], q4["9b"]["placebo_max"], q4["7b"]["placebo_max"]])
    add("da12_q4km.json bpw", "Q4_K_M 4.8--5.1 bits per weight caption",
        r"\(([0-9.]+)--([0-9.]+) bits per weight",
        [min(v["bpw"][m] for v in q4.values() for m in v["bpw"]),
         max(v["bpw"][m] for v in q4.values() for m in v["bpw"])])

    # ---------------- D2 eleven pairs ----------------
    add("d2_eleven.json eleven_pairs did", "D2 11 pairs NTREX +0.53 [0.34, 0.74]",
        r"eleven pairs on NTREX, \$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [d2e["did"]["point"], d2e["did"]["lo"], d2e["did"]["hi"]])
    add("d2_beside.json wmt24pp all did", "D2 WMT24++ 8 pairs +0.52 [0.28, 0.79]",
        r"; on WMT24\+\+ \$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$",
        [d2b["wmt24pp | all"]["did"]["point"], d2b["wmt24pp | all"]["did"]["lo"], d2b["wmt24pp | all"]["did"]["hi"]],
        "paper@6116f648: [0.28, 0.79] = core_intervals [0.283626, 0.789880] (раніше [0.29, 0.80])")
    add("d2_eleven.json other three non-sibling did", "other three pairs +0.25, +0.57, +0.80",
        r"the other three: \$([+-]?[0-9.]+)\$, \$([+-]?[0-9.]+)\$, \$([+-]?[0-9.]+)\$",
        [d2e["by_pair"]["tinyllama-1.1b -> qra-1b"]["did"]["point"],
         d2e["by_pair"]["gemma-2-2b-it -> bggpt-2.6b"]["did"]["point"],
         d2e["by_pair"]["llama-3.1-8b -> pllum-8b"]["did"]["point"]])

    # ---------------- D-A11 reverse direction ----------------
    dsame = dirj["same_text"]
    dpt = dirj["per_token"]
    add("direction.json same_text", "reverse direction +0.60 [0.45, 0.73], +0.32 [0.24, 0.41]",
        r"\$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ on the same text and \$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ per token",
        [dsame["surcharge_when_english_is_the_translation"]["point"],
         dsame["surcharge_when_english_is_the_translation"]["lo"],
         dsame["surcharge_when_english_is_the_translation"]["hi"],
         dpt["surcharge_when_english_is_the_translation"]["point"],
         dpt["surcharge_when_english_is_the_translation"]["lo"],
         dpt["surcharge_when_english_is_the_translation"]["hi"]],
        "paper@6116f648: hi 0.73 = core_intervals hi 0.726516 (раніше 0.72); вердикт той самий")
    add("direction.json ntrex same_text/per_token", "against +0.66 and +0.29 on NTREX",
        r"against \$([+-]?[0-9.]+)\$ and \$([+-]?[0-9.]+)\$ on NTREX",
        [dsame["surcharge_ntrex"]["point"], dpt["surcharge_ntrex"]["point"]])
    add("direction.json direction_effect_wmt18", "original matters by 0.08 [0.01, 0.14]",
        r"inside WMT18 the surcharge is larger by \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
        [dsame["direction_effect_wmt18"]["point"], dsame["direction_effect_wmt18"]["lo"],
         dsame["direction_effect_wmt18"]["hi"]],
        "paper@6116f648: hi 0.14 = core_intervals hi 0.143860 (раніше 0.15); вердикт той самий")

    # ---------------- order of languages (weights/cache/Q4_K_M) ----------------
    add("weights.json order", "grid r=0.86 [0.65, 0.97]",
        r"\$r=([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ on our grid",
        [wt["order"]["point"], wt["order"]["lo"], wt["order"]["hi"]],
        "paper@6116f648: lo 0.65 = core_intervals lo 0.654475 (раніше 0.64); вердикт той самий")
    add("gguf.json order", "Q4_K_M r 0.79 [0.55, 0.93]",
        r"\$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ for \\qkm\{\}",
        [gg["order"]["point"], gg["order"]["lo"], gg["order"]["hi"]],
        "paper@6116f648: lo 0.55 = core_intervals lo 0.550447 (раніше 0.54); вердикт той самий")
    add("gguf.json Q8_0/Q6_K order", "Q8_0 0.43, Q6_K 0.49",
        r"\\qe\{\} \$([0-9.]+)\$ and \\qs\{\} \$([0-9.]+)\$",
        [gg["by_format"]["Q8_0"]["order"]["point"], gg["by_format"]["Q6_K"]["order"]["point"]])
    add("gguf.json TinyLlama order", "TinyLlama 0.25",
        r"TinyLlama \$([0-9.]+)\$, not explained", [gg["order"]["by_model"][-1]])

    # ---------------- NBSP ----------------
    add("nbsp_check.json all seven", "without PL/CS r 0.76 (Q4KM) and 0.85 (grid)",
        r"\$([0-9.]+)\$ \(\\qkm\{\}\) and \$([0-9.]+)\$ \(our grid\) without the two languages",
        [nb["without Polish and Czech"]["Q4_K_M against cache"]["point"],
         nb["without Polish and Czech"]["quantized weights against cache"]["point"]])
    # ---------------- A11: 7 models on bits@8b8fc5e7 (paper@e6c4b9bf) ----------------
    add("A11 7-model recount (paper@e6c4b9bf, 8b8fc5e7)",
        "seven models: PL +0.81 and +0.67, CS +0.75 and +0.69",
        r"seven models with both corpora: Polish \$([+-]?[0-9.]+)\$ and \$([+-]?[0-9.]+)\$, "
        r"Czech \$([+-]?[0-9.]+)\$ and \$([+-]?[0-9.]+)\$",
        [0.8142978771477076, 0.6730937454942953, 0.748612146971113, 0.6896913747591479],
        "A11 now uses all 7 eligible models on 8b8fc5e7 (5 old + falcon3-3b, phi-4-mini after WMT24++ added); legacy-5 values 0.78/0.59/0.71/0.64 are obsolete")
    checks.append(dict(
        ok=("five models with both corpora" not in tex and "seven models with both corpora" in tex),
        status="OK" if ("five models with both corpora" not in tex and "seven models with both corpora" in tex) else "ЗАСТАРІЛО",
        source="paper@e6c4b9bf A11 decision", claim="A11 model count wording: seven models (not legacy five)",
        loc="main_8.tex", paper="seven models" if "seven models with both corpora" in tex else "not seven",
        data="7 models (6 families), paper@e6c4b9bf", note=""))

    # ---------------- generated table tab_text_cost r column ----------------
    for model, row in (("Falcon3-3B", 0), ("Gemma-2-2B-IT", 1), ("Granite-3.3-2B", 2),
                       ("Phi-4-mini", 3), ("Salamandra-2B", 4), ("TinyLlama-1.1B", 5)):
        m = re.search(re.escape(model) + r" & [^&]+ & [^&]+ & [^&]+ & [^&]+ & ([0-9.]+) \\\\", tab_cost)
        if m and m.group(1):
            val = gg["order"]["by_model"][row]
            st = rounded_compare(m.group(1), val)
            checks.append(dict(ok=st == "OK", status=st, source="gguf.json order.by_model",
                               claim=f"tab_text_cost r {model}", loc="tab_text_cost.tex",
                               paper=m.group(1), data=f"{val:.4f}"))

    # ---------------- meta checks from NUMBERS.md flags ----------------
    if "19--40\\%" in tex or "19--40%" in tex:
        checks.append(dict(ok=False, status="УТОЧНИТИ (NUMBERS.md)", source="NUMBERS.md рядок 36",
                           claim="confidence-adjusted share 19--40%", loc="main_8.tex",
                           paper="19--40%", data="4B/9B/7B: 38.9/23.4/23.6% NTREX, 33.4/18.3/22.8% WMT24++ (18.4–38.9%)",
                           note="округлення в NUMBERS.md: діапазон 18–39% або ~20–40%"))
    abs_txt = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    if "three pairs of four" in abs_txt and "under simulated weights in all four" not in abs_txt:
        checks.append(dict(ok=False, status="УТОЧНИТИ (формулювання)", source="cache_siblings.json + weights_siblings.json + da13_cache/weights.json",
                           claim="abstract: three pairs of four for cache and weights", loc="main_8.tex abstract",
                           paper="in three pairs of four ... simulated cache and simulated weights",
                           data="cache 3/4 (Llama-2 NTREX undetermined), weights 4/4 (Llama-2 NTREX 0.30)",
                           note="у §4.1/§4.2 сказано прямо: ваги — всі 4 пари, кеш — 3 з 4; в абстракті це злито"))
    # dagger footnote: paper c21cf8e3 explicitly says the first pair is a finding on both corpora
    if "first pair is a finding, on both corpora" in tex:
        checks.append(dict(ok=True, status="OK", source="tab_siblings.tex vs main_8.tex (paper c21cf8e3)",
                           claim="4B WMT24++ dagger footnote matches text (both corpora)", loc="tab_siblings.tex / main_8.tex:124",
                           paper="dagger on both 4B cache rows; text: on both corpora (0.25, 0.24)",
                           data="cache_siblings.json 4b ntrex 0.2454, wmt24pp 0.2402",
                           note="виправлено в paper c21cf8e3 (було лише 'first pair')"))

    # ---------------- scan remaining decimal mentions ----------------
    num_re = re.compile(r"\$([+-]?[0-9]+\.[0-9]+)\$|([+-]?[0-9]+\.[0-9]+)\\%|\$\\mathbf\{([+-]?[0-9]+\.[0-9]+)\}\$")
    covered_vals = set()
    for c in checks:
        for x in re.findall(r"[-−+]?\d+(?:\.\d+)?", c["paper"]):
            covered_vals.add(round(float(x.replace("−", "-").replace("+", "")), 4))
        for x in c["data"].replace("−", "-").replace("+", "").split(","):
            m = re.search(r"-?\d+(?:\.\d+)?", x)
            if m:
                covered_vals.add(round(float(m.group(0)), 4))
    # numbers mentioned in NUMBERS.md
    num_md_vals = set()
    for m in re.finditer(r"[-−+]?\d+(?:\.\d+)?", numbers_md):
        t = m.group(0).replace("−", "-").replace("+", "")
        if "." in t:
            num_md_vals.add(round(float(t), 4))
    uncovered = []
    for ln, line in enumerate(tex.splitlines(), 1):
        for m in num_re.finditer(line):
            raw = next(g for g in m.groups() if g is not None)
            v = round(float(raw.replace("−", "-")), 4)
            if v in covered_vals or v in num_md_vals:
                continue
            uncovered.append((ln, raw, line.strip()[:150]))

    # ---------------- NUMBERS.md rows ---------------- #
    rows = []
    for line in numbers_md.splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Де" in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6:
            continue
        loc, claim, papercell, datacell, status, note = cells[:6]
        # check which numbers of the paper cell still occur in current main_8.tex
        toks = re.findall(r"[-−+]?\d+(?:\.\d+)?", papercell)
        alltext = tex + "\n" + tab_sib + "\n" + tab_cost
        present = all(
            re.search(r"(?<![\d.])" + re.escape(t.lstrip("+−-")) + r"(?![\d])", alltext) is not None
            for t in toks
        )
        rows.append(dict(loc=loc, claim=claim, paper=papercell, status=status, present=present, note=note))

    # ---------------- core_intervals.json checks (paper@6116f648) ----------------
    former_core = []

    def add_core(label: str, pattern: str, keys: list[str], old: str) -> None:
        m = re.search(pattern, tex, flags=re.S)
        if not m:
            former_core.append(dict(label=label, paper="—", core="—", status="НЕ ЗНАЙДЕНО", old=old, note=""))
            return
        groups = list(m.groups())
        exp = []
        for k in keys:
            exp += [ci[k]["point"], ci[k]["lo"], ci[k]["hi"]]
        if len(groups) != len(exp):
            former_core.append(dict(label=label, paper=str(groups), core=str(exp), status="ПОМИЛКА ШАБЛОНУ", old=old, note=""))
            return
        sts = [rounded_compare(g, e) for g, e in zip(groups, exp)]
        rank = {"OK": 0, "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ": 1, "РОЗБІЖНІСТЬ": 2}
        worst = max(sts, key=lambda x: rank[x])
        detail = "; ".join(f"{g} vs {e:.5f}" for g, e, st in zip(groups, exp, sts) if st != "OK")
        former_core.append(dict(label=label, paper=", ".join(groups),
                                core=", ".join(f"{e:.5f}" for e in exp),
                                status=worst, old=old, note=detail))

    add_core("Llama-2 NTREX, Polish (+0.14 [-0.00, hi])",
             r"Polish alone \$([+-]?[0-9.]+)\$ \$\[(-?[0-9.]+), (-?[0-9.]+)\]",
             ["Llama-2 NTREX, Polish"], "hi 0.29 → 0.30")
    add_core("D2 WMT24++, 8 pairs (+0.52 [lo, hi])",
             r"on WMT24\+\+ \$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
             ["base-adapted pairs, WMT24++, 8"], "lo/hi [0.29, 0.80] → [0.28, 0.79]")
    add_core("Reverse translation same text (+0.60 [0.45, hi])",
             r"\$([+-]?[0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ on the same text",
             ["English is the translation, same text"], "same_text hi 0.72 → 0.73")
    add_core("Original matters, WMT18 (0.08 [lo, hi])",
             r"inside WMT18 the surcharge is larger by \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]",
             ["original matters, WMT18"], "hi 0.15 → 0.14")
    add_core("Order r, our grid (r=0.86 [lo, 0.97])",
             r"\$r=([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ on our grid",
             ["order, our grid"], "grid lo 0.64 → 0.65")
    add_core("Order r, Q4_K_M (0.79 [0.55, hi])",
             r"on our grid, \$([0-9.]+)\$ \$\[([0-9.]+), ([0-9.]+)\]\$ for \\qkm\{\}",
             ["order, Q4_K_M"], "Q4KM lo 0.54 → 0.55")

    # every one of the 15 core_intervals must stand in main_8/main rounded to 2 decimals (same check as scripts/core_intervals.py --check)
    core_presence = []
    for k, r in ci.items():
        ok_in = False
        for f in r["where"].split():
            t = tex if f == "main_8" else tex_main
            cands = [f"$[{r['lo']:.2f}, {r['hi']:.2f}]$", f"$[{-r['hi']:.2f}, {-r['lo']:.2f}]$"]
            pt = f"{abs(r['point']):.2f}"
            for x in cands:
                pos = t.find(x)
                if pos >= 0 and pt in t[max(0, pos - 16):pos]:
                    ok_in = True
                    break
            if ok_in:
                break
        core_presence.append(dict(key=k, where=r["where"], point=r["point"], lo=r["lo"], hi=r["hi"],
                                  status="OK" if ok_in else "НЕ ЗНАЙДЕНО"))
    # table lower/upper limit r (Q4_K_M) must also match core_intervals
    core_table = {}
    for field, pat in (("lo", r"95\\% lower limit & [^&]+ & [^&]+ & [^&]+ & [^&]+ & ([0-9.]+)"),
                       ("hi", r"95\\% upper limit & [^&]+ & [^&]+ & [^&]+ & [^&]+ & ([0-9.]+)")):
        m = re.search(pat, tab_cost)
        val = ci["order, Q4_K_M"][field]
        st = rounded_compare(m.group(1), val) if m else "НЕ ЗНАЙДЕНО"
        core_table[field] = dict(paper=m.group(1) if m else "—", core=f"{val:.5f}", status=st)

    # ---------------- report ----------------
    counts: dict[str, int] = {}
    for c in checks:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    out = []
    out.append("# Звірка чисел `paper/latex/main_8.tex` із закритими джерелами\n")
    out.append("Скрипт: `results/2026-12-25_ds/repro/audit_main_tex_numbers.py` (лише `git show`, paper/ не змінюється).\n")
    out.append(f"- paper: `{PAPER_REF}` @ `{paper_sha}`")
    out.append(f"- NUMBERS.md: `{NUM_REF}` @ `{num_sha}` (`{NUMBERS_PATH}`)")
    out.append(f"- закриті JSON: `{BITS_REF}` @ `{bits_sha}`; відкрито лише whitelist із {len(ALLOWED_JSON)} файлів "
               f"`results/2026-12-22_support/*.json`; дані D-A9/16/17/18/19/20/21 не відкривалися.")
    out.append(f"- джерела звірки: лише `main_8.tex`, `generated/tab_siblings.tex`, `generated/tab_text_cost.tex`, NUMBERS.md і закриті JSON.")
    out.append(f"- `core_intervals.json`: `{PAPER_REF}` @ `{paper_sha}` (`{CORE_INTERVALS_PATH}`, core commit `{corej.get('commit')}`)")
    out.append("- Примітка: у `6116f648` paper перевів кінці інтервалів на `core_intervals.json` (bits @ 8b8fc5e7):")
    out.append("  колишні 6 CI-меж (0.29/0.30, [0.29,0.80]/[0.28,0.79], 0.72/0.73, 0.15/0.14, 0.64/0.65, 0.54/0.55) тепер збігаються з core;")
    out.append("  також виправлено 1.17→1.16, Llama-2 own hi 0.12→0.11, B1 hi 0.30→0.29, G12 [0.02,0.93]→[0.01,0.93] і таблиця r lower 0.54→0.55.\n")
    out.append("**Підсумок прямих перевірок за закритими JSON:** " +
               ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + f" (усього {len(checks)}).\n")
    out.append("## 1. Прямі перевірки чисел `main_8.tex` за закритими JSON\n")
    out.append("| # | Де | Твердження | У main_8.tex | У даних | Статус | Джерело / примітка |")
    out.append("|---|---|---|---|---|---|---|")
    for i, c in enumerate(checks, 1):
        notes = c["source"] + ((" — " + c["note"]) if c.get("note") else "")
        if c.get("detail"):
            notes += ("; " if (" — " in notes or c.get("note")) else " — ") + "розбіжні: " + c["detail"]
        out.append(f"| {i} | {c['loc']} | {c['claim']} | {c['paper']} | {c['data']} | **{c['status']}** | {notes} |")
    out.append("")
    out.append("## 1b. Колишні 6 CI-меж і `core_intervals.json` (paper@6116f648)\n")
    out.append("Перевірка за `core_intervals.json` (усі 15 інтервалів; core commit `" + str(corej.get("commit")) + "`).\n")
    out.append("| Колишня межа | Було | У main_8.tex зараз | core_intervals | Статус | Розбіжність |")
    out.append("|---|---|---|---|---|---|")
    for x in former_core:
        out.append(f"| {x['label']} | {x['old']} | {x['paper']} | {x['core']} | **{x['status']}** | {x['note']} |")
    out.append(f"\nУсі 15 інтервалів `core_intervals.json` присутні в main_8/main (округлення до 2 знаків): "
               f"**{sum(1 for x in core_presence if x['status'] == 'OK')}/{len(core_presence)} OK**"
               + ("" if all(x['status'] == 'OK' for x in core_presence) else
                  "; відсутні: " + ", ".join(x['key'] for x in core_presence if x['status'] != 'OK')) + ".")
    out.append("Таблиця `tab_text_cost.tex`, нижня/верхня межа r: "
               + "; ".join(f"{k} = {v['paper']} vs core {v['core']} ({v['status']})" for k, v in core_table.items())
               + f" (core Q4_K_M lo/hi; paper@6116f648 виправив нижню 0.54→0.55).\n")
    bad_former = [x for x in former_core if x["status"] != "OK"]
    out.append(f"Колишні 6 CI-меж: **{len(former_core) - len(bad_former)}/{len(former_core)} груп OK**; "
               + ("статусів ІНШИЙ БУТСТРЕП SEED більше немає." if not bad_former else
                  "є відхилення: " + ", ".join(x["label"] + " " + x["status"] for x in bad_former)) + "\n")
    out.append("## 2. Звірка з `NUMBERS.md` (24.12) і поточним `main_8.tex`\n")
    out.append("NUMBERS.md складено за `paper @ 9f2349fa`; поточна гілка `paper @ " + paper_sha[:8] +
               "` уже містить зміни 25–26.12. Нижче — чи кожен рядок NUMBERS.md ще знаходиться в тексті (усі його числа входять у текст).\n")
    missing_rows = [r for r in rows if not r["present"]]
    out.append(f"Рядків у NUMBERS.md: {len(rows)}; чисел paper-клітинки немає в поточному main_8.tex: {len(missing_rows)}.\n")
    if missing_rows:
        out.append("| Де (24.12) | Твердження | Було в тексті | Статус 24.12 | Чому немає зараз |")
        out.append("|---|---|---|---|---|")
        for r in missing_rows:
            out.append(f"| {r['loc']} | {r['claim']} | {r['paper']} | {r['status']} | {r['note'][:120]} |")
        out.append("")
    out.append("Рядки NUMBERS.md, які позначені як проблеми/оновлення і станом на поточний main_8.tex:\n")
    for r in rows:
        if any(k in r["status"] for k in ("НЕ ЗБІГАЄТЬСЯ", "УТОЧНИТИ", "ЗАСТАРІЛО", "ТРЕБА ДОДАТИ")):
            out.append(f"- `{r['loc']}` — {r['claim']}: status24=`{r['status']}`, paper-числа в поточному тексті: "
                       f"{'є' if r['present'] else 'немає'}. {r['note']}")
    out.append("")
    out.append("## 3. Числа, які не перевіряються прямо закритими JSON і відсутні в NUMBERS.md (нові / незакриті цим проходом)\n")
    out.append("Це десяткові/відсоткові числа в `main_8.tex`, які не входять у жодну з прямих перевірок і не зустрічаються "
               "в NUMBERS.md. Частина з них — параметри/пороги (напр. 4.8–5.3 біта, 0.5, 32 вікна), частина — числа з "
               "інших джерел (paper-перерахунки A1–A3/A9/Qwen3-8B, результати D-A12 з іншої формули, A12/A13, NLL, голка). "
               "Їх треба звіряти окремо; тут вони лише перелічені, щоб нічого не загубити.\n")
    out.append(f"Знайдено {len(uncovered)} згадок:\n")
    out.append("| Рядок | Число | Контекст |")
    out.append("|---|---|---|")
    seen = set()
    for ln, raw, ctx in uncovered:
        key = (ln, raw)
        if key in seen:
            continue
        seen.add(key)
        out.append(f"| {ln} | `{raw}` | {ctx.replace('|', '\\|')} |")
    out.append("")
    out.append("## 4. Висновки для ручної перевірки\n")
    seed_rows = [c for c in checks if c["status"].startswith("ІНШИЙ БУТСТРЕП")]
    for c in seed_rows:
        out.append(f"- **ІНШИЙ БУТСТРЕП SEED (не розбіжність)** ({c['loc']}): {c['claim']} — у тексті `{c['paper']}`, у даних `{c['data']}`."
                   + (f" Межі: {c['detail']}." if c.get("detail") else "") + f" {c['note']}.")
    for c in checks:
        if c["status"] not in ("OK",) and not c["status"].startswith("ІНШИЙ БУТСТРЕП"):
            out.append(f"- **{c['status']}** ({c['loc']}): {c['claim']} — у тексті `{c['paper']}`, у даних `{c['data']}`."
                       + (f" Розбіжні: {c['detail']}." if c.get("detail") else "")
                       + (f" {c['note']}." if c.get("note") else ""))
    out.append("- NUMBERS.md (24.12) відстає від поточного main_8.tex: D-A14, D-A13 (Llama-2 і BgGPT-7B), "
               "D-A12 Q4_K_M, перехід на 11 пар D2 і Qwen3-8B/25 моделей уже внесені в текст, але в NUMBERS.md "
               "ще позначені як «відсутнє/застаріле»; нові числа перевірено вище за закритими JSON.")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print("checks:", {k: v for k, v in sorted(counts.items())}, "total", len(checks))
    for c in checks:
        if c["status"] != "OK":
            print(" ", c["status"], c["loc"], c["claim"], "| paper", c["paper"], "| data", c["data"])
    print("core former 6:", {x["label"]: x["status"] for x in former_core})
    print("core presence:", sum(1 for x in core_presence if x["status"] == "OK"), "/", len(core_presence),
          "table r:", {k: v["status"] for k, v in core_table.items()})
    print("uncovered decimal mentions:", len(uncovered), "NUMBERS rows missing:", len(missing_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
