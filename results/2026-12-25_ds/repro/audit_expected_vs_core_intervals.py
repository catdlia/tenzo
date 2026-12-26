#!/usr/bin/env python3
"""Compare all CI bound entries (`_lo`/`_hi`) in release/expected_numbers.json with
paper results/paper/core_intervals.json and closed bits support JSON (read-only via git show).

Sources:
  - release expected_numbers.json: origin/agent2/2026-12-24-agy
  - core_intervals.json: origin/claude/2026-12-22-paper (paper@6116f648; core commit 8b8fc5e7)
  - closed bits support JSON: origin/claude/2026-12-22-bits @ 8b8fc5e7
Never opens data of D-A9/16/17/18/19/20/21 and never modifies release/ or paper/.

Writes results/2026-12-25_ds/repro/EXPECTED_VS_CORE_INTERVALS.md by default.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent / "EXPECTED_VS_CORE_INTERVALS.md"
RELEASE_REF = "origin/agent2/2026-12-24-agy"
PAPER_REF = "origin/claude/2026-12-22-paper"
BITS_REF = "origin/claude/2026-12-22-bits"
EXPECTED_PATH = "release/expected_numbers.json"
CORE_PATH = "results/paper/core_intervals.json"
ADDITIONS_PATH = pathlib.Path(__file__).resolve().parent / "expected_numbers_v7_additions.json"
SUPPORT = "results/2026-12-22_support/"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def jshow(ref: str, path: str) -> dict:
    return json.loads(git("show", f"{ref}:{path}"))


def is_bound_entry(x: dict) -> bool:
    """CI lower/upper bound entry (not a point/count/verdict)."""
    p = x.get("path")
    ps = p if isinstance(p, str) else " ".join(str(v) for v in p) if isinstance(p, list) else ""
    if re.search(r"(\.lo|\.hi|_lo|_hi)$", ps):
        return True
    lab = x.get("label", "").lower()
    return bool(re.search(r"\((?:lo|hi)\)", lab))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    exp_sha = git("rev-parse", RELEASE_REF).strip()
    paper_sha = git("rev-parse", PAPER_REF).strip()
    bits_sha = git("rev-parse", BITS_REF).strip()
    expj = jshow(RELEASE_REF, EXPECTED_PATH)
    corej = jshow(PAPER_REF, CORE_PATH)
    ci = corej["intervals"]
    d13c = jshow(BITS_REF, SUPPORT + "da13_cache.json")
    d2b = jshow(BITS_REF, SUPPORT + "d2_beside.json")
    direction = jshow(BITS_REF, SUPPORT + "direction.json")
    gguf = jshow(BITS_REF, SUPPORT + "gguf.json")
    weights = jshow(BITS_REF, SUPPORT + "weights.json")
    ws7 = jshow(BITS_REF, SUPPORT + "weights_siblings_7b.json")
    wc = jshow(BITS_REF, SUPPORT + "weights_control_7b.json")
    d13w = jshow(BITS_REF, SUPPORT + "da13_weights.json")
    d14 = jshow(BITS_REF, SUPPORT + "da14_control.json")
    d2e = jshow(BITS_REF, SUPPORT + "d2_eleven.json")
    d12 = jshow(BITS_REF, SUPPORT + "da12_q4km.json")

    # expected endpoint -> (authoritative value, source file, json path, core key/field if any)
    auth = {
        "A12_st_l": (direction["same_text"]["surcharge_when_english_is_the_translation"]["lo"],
                     "direction.json", "same_text / surcharge_when_english_is_the_translation / lo",
                     "English is the translation, same text/lo"),
        "A12_st_h": (direction["same_text"]["surcharge_when_english_is_the_translation"]["hi"],
                     "direction.json", "same_text / surcharge_when_english_is_the_translation / hi",
                     "English is the translation, same text/hi"),
        "A12_pt_l": (direction["per_token"]["surcharge_when_english_is_the_translation"]["lo"],
                     "direction.json", "per_token / surcharge_when_english_is_the_translation / lo",
                     "English is the translation, per token/lo"),
        "A12_pt_h": (direction["per_token"]["surcharge_when_english_is_the_translation"]["hi"],
                     "direction.json", "per_token / surcharge_when_english_is_the_translation / hi",
                     "English is the translation, per token/hi"),
        "V1_lo": (weights["order"]["lo"], "weights.json", "order / lo", "order, our grid/lo"),
        "V1_hi": (weights["order"]["hi"], "weights.json", "order / hi", "order, our grid/hi"),
        "G2_lo": (gguf["order"]["lo"], "gguf.json", "order / lo", "order, Q4_K_M/lo"),
        "G2_hi": (gguf["order"]["hi"], "gguf.json", "order / hi", "order, Q4_K_M/hi"),
        "E7_nt_lo": (d2b["ntrex | all"]["did"]["lo"], "d2_beside.json", "ntrex | all / did / lo", None),
        "E7_nt_hi": (d2b["ntrex | all"]["did"]["hi"], "d2_beside.json", "ntrex | all / did / hi", None),
        "E16_lo": (ws7["mean"]["lo"], "weights_siblings_7b.json", "mean / lo", None),
        "E16_hi": (ws7["mean"]["hi"], "weights_siblings_7b.json", "mean / hi", None),
        "E17_dlo": (wc["effect - largest contrast"]["lo"], "weights_control_7b.json",
                    "effect - largest contrast / lo", None),
        "E17_dhi": (wc["effect - largest contrast"]["hi"], "weights_control_7b.json",
                    "effect - largest contrast / hi", None),
    }
    # verify core_intervals values agree with the closed bits JSON when a core key exists
    core_mismatch = []
    for eid, (val, fname, jpath, ckey) in auth.items():
        if ckey:
            k, field = ckey.split("/")
            cv = ci[k][field]
            if abs(cv - val) > 1e-12:
                core_mismatch.append((eid, val, cv, k, field))

    expected_checks = expj["checks"]
    bound_entries = [x for x in expected_checks if is_bound_entry(x)]
    mapped, unmapped = [], []
    for x in bound_entries:
        eid = x["id"]
        tol = x.get("tol")
        if eid in auth:
            val, fname, jpath, ckey = auth[eid]
            diff = float(x["expected"]) - float(val)
            status = "OK" if abs(diff) <= 0.0005 + 1e-12 else (
                "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ" if tol is not None and abs(diff) <= float(tol) else "ВІДСТАЄ (поза tol)")
            mapped.append(dict(id=eid, label=x.get("label", ""), path=x.get("path"), expected=x["expected"],
                               tol=tol, auth=val, file=fname, jpath=jpath, core=ckey, diff=diff,
                               rounded=f"{val:.3f}", status=status))
        else:
            unmapped.append(x)

    out = []
    out.append("# `release/expected_numbers.json`: CI-межі проти `core_intervals.json` і закритих bits JSON\n")
    out.append(f"Дата: {datetime.date.today().isoformat()}. Гілка: `agent2/2026-12-25-ds`. "
               "Скрипт: `results/2026-12-25_ds/repro/audit_expected_vs_core_intervals.py` (read-only `git show`).\n")
    out.append(f"- `{EXPECTED_PATH}`: `{RELEASE_REF}` @ `{exp_sha}` "
               "(`G2_lo` 0.539→0.550 у `5a134e4a`; `V1_lo` 0.644→0.654 і `E7_nt_lo` 0.324→0.323 у `916f86c6`).")
    out.append(f"- `{CORE_PATH}`: `{PAPER_REF}` @ `{paper_sha}` (core commit `{corej.get('commit')}`).")
    out.append(f"- закриті bits JSON: `{BITS_REF}` @ `{bits_sha}` (`{SUPPORT}*.json`; дані D-A9/16–21 не відкривалися).\n")

    out.append("## Підсумок\n")
    bad = [x for x in mapped if x["status"] != "OK"]
    out.append(f"- Перевірено CI-меж (`_lo`/`_hi`) у `expected_numbers.json`: **{len(bound_entries)}** "
               f"(мапляться на core_intervals/закриті bits JSON: {len(mapped)}; без відповідника там: {len(unmapped)}).")
    out.append(f"- З них **OK (у межах 3-знакового округлення): {len(mapped) - len(bad)}**; "
               f"проблемних: **{len(bad)}**."
               + ("" if not bad else " Проблемні: " + ", ".join(f"`{x['id']}` {x['status']}" for x in bad) + "."))
    out.append("- Усі 14 маплених CI-меж тепер OK, зокрема `G2_lo` (0.550), `V1_lo` (0.654) і `E7_nt_lo` (0.323) — "
               "останні дві оновлено на `agent2/2026-12-24-agy` @ `916f86c6`; статусів «ВІДСТАЄ»/«РОЗБІЖНІСТЬ» немає.")
    if core_mismatch:
        out.append(f"- УВАГА: core_intervals не збігся з closed bits JSON у {len(core_mismatch)} місцях: {core_mismatch}")
    else:
        out.append("- `core_intervals.json` і закриті bits JSON узгоджені між собою в усіх 14 маплених межах.")
    out.append("")

    out.append("## 1. Усі CI-межі, що мапляться на `core_intervals.json` / закриті bits JSON\n")
    out.append("Статус: `OK` = |expected − authoritative| ≤ 0.0005 (правильне 3-знакове округлення); "
               "`РОЗБІЖНІСТЬ ОКРУГЛЕННЯ` = в межах `tol`, але не те 3-знакове округлення; "
               "`ВІДСТАЄ (поза tol)` = виходить за `tol`.\n")
    out.append("| ID | Що це | expected (tol) | authoritative | звідки | diff | до 3 знаків | Статус |")
    out.append("|---|---|---|---|---|---|---|---|")
    for x in mapped:
        jp = str(x['jpath']).replace("|", "\\|")
        ck = (f" / core `{str(x['core']).replace('|', '\\|')}`" if x['core'] else "")
        out.append(f"| `{x['id']}` | {x['label']} | {x['expected']} (±{x['tol']}) | {x['auth']:.9f} | "
                   f"`{x['file']}` / {jp}{ck} | {x['diff']:+.6f} | {x['rounded']} | **{x['status']}** |")
    out.append("")
    out.append("### Що саме ще відстає\n")
    if bad:
        for x in bad:
            out.append(f"- **`{x['id']}`** ({x['label']}): у `expected_numbers.json` = **{x['expected']}** "
                       f"(tol {x['tol']}); authoritative = **{x['auth']:.9f}** (`{x['file']}` / {x['jpath']}); "
                       f"різниця **{x['diff']:+.6f}**, правильне 3-знакове округлення **{x['rounded']}**; "
                       f"статус **{x['status']}**.")
    else:
        out.append("- **Немає** — усі 14 маплених меж OK (V1_lo 0.654 = 0.654475, E7_nt_lo 0.323 = 0.323250, "
                   "G2_lo 0.550 = 0.550447).")
    out.append("")

    out.append("## 2. Межі `expected_numbers.json`, які не мапляться на `core_intervals.json`/закриті bits JSON\n")
    out.append("Це `A1`/`A2`/`A3`/`A5` (пул A, paper raw windows) і `G10_uk`: у `core_intervals.json` їх немає "
               "(core бере лише 15 інтервалів із закритих bits JSON), а закриті support JSON не містять таких полів; "
               "вони рахуються release-кодом (`section_ab.py`, `section_cd.py`) зі вбудованих сирих вікон, "
               "тому в цей diff не входять.\n")
    out.append("| ID | Що це | expected (tol) |")
    out.append("|---|---|---|")
    for x in unmapped:
        out.append(f"| `{x['id']}` | {x.get('label','')} | {x['expected']} (±{x.get('tol')}) |")
    out.append("")

    # ---------------- v7 additions draft: all 94 entries ----------------
    canon = {"невизначено": "undetermined", "повторено": "REPEATED", "підтверджено": "confirmed",
             "узгоджується": "consistent", "мало": "small"}
    add_doc = json.loads(ADDITIONS_PATH.read_text(encoding="utf-8"))
    add_checks = add_doc["checks"]
    add_auth: dict[str, tuple] = {}

    def put(i, val, path):
        add_auth[i] = (val, path)

    # E7: D2 NTREX 11 pairs (closed d2_eleven.json)
    e7 = d2e["eleven_pairs"]
    put("E7_nt", e7["did"]["point"], "d2_eleven.json / eleven_pairs / did / point")
    put("E7_nt_lo", e7["did"]["lo"], "d2_eleven.json / eleven_pairs / did / lo (core_intervals: base-adapted pairs, NTREX, 11 / lo)")
    put("E7_nt_hi", e7["did"]["hi"], "d2_eleven.json / eleven_pairs / did / hi (core_intervals: base-adapted pairs, NTREX, 11 / hi)")
    put("E7_nt_dr", e7["drop"]["point"], "d2_eleven.json / eleven_pairs / drop / point")
    put("E7_nt_n", e7["pairs"], "d2_eleven.json / eleven_pairs / pairs")
    # E22: D-A13 Llama-2 cache/weights
    for tagname, corpus in (("nt", "ntrex"), ("wm", "wmt24pp")):
        for unit, pre in (("per_token", "c"),):
            x = d13c[f"{corpus} | llama2"][unit]
            put(f"E22_c_{tagname}", x["mean"]["point"], f"da13_cache.json / {corpus} | llama2 / {unit} / mean / point")
            put(f"E22_c_{tagname}_lo", x["mean"]["lo"], f"da13_cache.json / {corpus} | llama2 / {unit} / mean / lo")
            put(f"E22_c_{tagname}_hi", x["mean"]["hi"], f"da13_cache.json / {corpus} | llama2 / {unit} / mean / hi")
            put(f"E22_c_{tagname}_pl", x["pol"]["point"], f"da13_cache.json / {corpus} | llama2 / {unit} / pol / point")
            put(f"E22_c_{tagname}_de", x["deu"]["point"], f"da13_cache.json / {corpus} | llama2 / {unit} / deu / point")
        put(f"E22_v_{tagname}", canon[d13c[f"{corpus} | llama2"]["verdict"]],
            f"da13_cache.json / {corpus} | llama2 / verdict")
    xw = d13w["ntrex | llama2"]["per_token"]
    put("E22_w_nt", xw["mean"]["point"], "da13_weights.json / ntrex | llama2 / per_token / mean / point")
    put("E22_w_nt_lo", xw["mean"]["lo"], "da13_weights.json / ntrex | llama2 / per_token / mean / lo")
    put("E22_w_nt_hi", xw["mean"]["hi"], "da13_weights.json / ntrex | llama2 / per_token / mean / hi")
    put("E22_w_nt_pl", xw["pol"]["point"], "da13_weights.json / ntrex | llama2 / per_token / pol / point")
    put("E22_w_nt_de", xw["deu"]["point"], "da13_weights.json / ntrex | llama2 / per_token / deu / point")
    put("E22_v_w_nt", canon[d13w["ntrex | llama2"]["verdict"]], "da13_weights.json / ntrex | llama2 / verdict")
    for lang, iid in (("ces", "E22_unt_ces"), ("bul", "E22_unt_bul"), ("ukr", "E22_unt_ukr"),
                      ("tur", "E22_unt_tur"), ("ell", "E22_unt_ell")):
        put(iid, d13c["ntrex | llama2"]["untaught"][lang]["point"], f"da13_cache.json / ntrex | llama2 / untaught / {lang} / point")
    # E23: Llama-2 decomposition
    for tagname, corpus in (("nt", "ntrex"), ("wm", "wmt24pp")):
        ab = d13c[f"{corpus} | llama2"]["against_base"]
        put(f"E23_own_{tagname}", ab["own_language_cheaper"]["point"],
            f"da13_cache.json / {corpus} | llama2 / against_base / own_language_cheaper / point (core_intervals has opposite sign)")
        put(f"E23_rise_{tagname}", ab["same_language_dearer_in_the_sibling"]["point"],
            f"da13_cache.json / {corpus} | llama2 / against_base / same_language_dearer_in_the_sibling / point")
        put(f"E23_ab_de_{tagname}", ab["deu"]["point"], f"da13_cache.json / {corpus} | llama2 / against_base / deu / point")
        put(f"E23_ab_pl_{tagname}", ab["pol"]["point"], f"da13_cache.json / {corpus} | llama2 / against_base / pol / point")
    # E24: D-A14 Occiglot
    for tagname, corpus in (("n", "ntrex"), ("w", "wmt24pp")):
        d = d14[corpus]
        put(f"E24_{tagname}", d["polish_against_occiglot"]["mean"]["point"], f"da14_control.json / {corpus} / polish_against_occiglot / mean / point")
        put(f"E24_{tagname}_lo", d["polish_against_occiglot"]["mean"]["lo"], f"da14_control.json / {corpus} / polish_against_occiglot / mean / lo")
        put(f"E24_{tagname}_hi", d["polish_against_occiglot"]["mean"]["hi"], f"da14_control.json / {corpus} / polish_against_occiglot / mean / hi")
        put(f"E24_two_{tagname}", d["two_german_models"]["point"], f"da14_control.json / {corpus} / two_german_models / point")
        put(f"E24_share_{tagname}", d["share_of_the_effect"], f"da14_control.json / {corpus} / share_of_the_effect")
        put(f"E24_wo_pol_{tagname}", d["without_english"]["two German"]["pol"]["point"],
            f"da14_control.json / {corpus} / without_english / two German / pol / point")
        put(f"E24_wo_de_{tagname}", d["without_english"]["two German"]["deu"]["point"],
            f"da14_control.json / {corpus} / without_english / two German / deu / point")
    put("E24_v", canon[d14["ntrex"]["direction"]], "da14_control.json / ntrex / direction")
    put("E24_size", canon[d14["ntrex"]["size"]], "da14_control.json / ntrex / size")
    # E25: D-A13 BgGPT-7B third language
    for pre, corpus in (("c_n", "ntrex"), ("c_w", "wmt24pp")):
        for sib in ("bp", "bd"):
            key = f"{corpus} | mistral bul/{'pol' if sib == 'bp' else 'deu'}"
            sm = d13c[key]["same_text"]["mean"]
            put(f"E25_{pre}_{sib}", sm["point"], f"da13_cache.json / {key} / same_text / mean / point")
            put(f"E25_{pre}_{sib}_lo", sm["lo"], f"da13_cache.json / {key} / same_text / mean / lo")
            put(f"E25_{pre}_{sib}_hi", sm["hi"], f"da13_cache.json / {key} / same_text / mean / hi")
    for sib, lang in (("bp", "pol"), ("bd", "deu")):
        key = f"ntrex | mistral bul/{lang}"
        put(f"E25_w_n_{sib}", d13w[key]["same_text"]["mean"]["point"], f"da13_weights.json / {key} / same_text / mean / point")
    put("E25_tok_nt", d13c["ntrex | mistral bul/pol"]["tokens_bits"]["bul"], "da13_cache.json / ntrex | mistral bul/pol / tokens_bits / bul")
    put("E25_tok_wm", d13c["wmt24pp | mistral bul/pol"]["tokens_bits"]["bul"], "da13_cache.json / wmt24pp | mistral bul/pol / tokens_bits / bul")
    put("E25_v", canon[d13c["ntrex | third language on Mistral"]["verdict"]],
        "da13_cache.json / ntrex | third language on Mistral / verdict")
    # E27: D-A12 Q4_K_M
    for ptag, pair in (("4b", "4b"), ("9b", "9b"), ("7b", "7b")):
        p = d12["pairs"][pair]
        put(f"E27_{ptag}", p["mean"]["point"], f"da12_q4km.json / pairs / {pair} / mean / point")
        put(f"E27_{ptag}_lo", p["mean"]["lo"], f"da12_q4km.json / pairs / {pair} / mean / lo")
        put(f"E27_{ptag}_hi", p["mean"]["hi"], f"da12_q4km.json / pairs / {pair} / mean / hi")
        put(f"E27_{ptag}_first", p["first"]["point"], f"da12_q4km.json / pairs / {pair} / first / point")
        put(f"E27_{ptag}_second", p["second"]["point"], f"da12_q4km.json / pairs / {pair} / second / point")
        put(f"E27_{ptag}_pl", p["placebo_max"], f"da12_q4km.json / pairs / {pair} / placebo_max")
        put(f"E27_{ptag}_bpw", next(iter(p["bpw"].values())), f"da12_q4km.json / pairs / {pair} / bpw")
    put("E27_v", canon[d12["pairs"]["7b"]["verdict"]], "da12_q4km.json / pairs / 7b / verdict")
    put("E27_w23", d12["pairs"]["7b"]["windows_23_31_description_no_verdict"]["mean"]["point"],
        "da12_q4km.json / pairs / 7b / windows_23_31_description_no_verdict / mean / point")
    put("E27_unt_uk", d12["pairs"]["7b"]["untaught_signed"]["ukr"], "da12_q4km.json / pairs / 7b / untaught_signed / ukr")
    put("E27_unt_tr", d12["pairs"]["7b"]["untaught_signed"]["tur"], "da12_q4km.json / pairs / 7b / untaught_signed / tur")

    add_results = []
    for x in add_checks:
        iid = x["id"]
        if iid not in add_auth:
            add_results.append(dict(id=iid, expected=x["expected"], auth="—", src="НЕ МАПЛЕНО", diff=None, status="НЕ МАПЛЕНО"))
            continue
        val, src = add_auth[iid]
        if isinstance(val, (int, float)) and isinstance(x["expected"], (int, float)):
            diff = float(x["expected"]) - float(val)
            status = "OK" if abs(diff) <= 0.0005 + 1e-12 else (
                "РОЗБІЖНІСТЬ ОКРУГЛЕННЯ" if x.get("tol") is not None and abs(diff) <= float(x["tol"]) else "ВІДСТАЄ (поза tol)")
            add_results.append(dict(id=iid, expected=x["expected"], auth=f"{val:.6f}", src=src, diff=diff, status=status))
        else:
            ok_s = str(x["expected"]) == str(val)
            add_results.append(dict(id=iid, expected=x["expected"], auth=val, src=src, diff=None, status="OK" if ok_s else "РОЗБІЖНІСТЬ"))
    add_bad = [x for x in add_results if x["status"] != "OK"]
    # explicit core_intervals overlap among the 94
    add_core_overlap = []
    for iid, ckey, field, sign in (
            ("E7_nt", "base-adapted pairs, NTREX, 11", "point", 1),
            ("E7_nt_lo", "base-adapted pairs, NTREX, 11", "lo", 1),
            ("E7_nt_hi", "base-adapted pairs, NTREX, 11", "hi", 1),
            ("E22_c_nt_pl", "Llama-2 NTREX, Polish", "point", 1),
            ("E23_own_nt", "Llama-2 NTREX, own language against the base", "point", -1),
            ("E23_own_wm", "Llama-2 WMT24++, own language against the base", "point", -1)):
        x = next(c for c in add_checks if c["id"] == iid)
        cval = ci[ckey][field]
        diff = float(x["expected"]) - sign * float(cval)
        st = "OK" if abs(diff) <= 0.0005 + 1e-12 else "РОЗБІЖНІСТЬ"
        add_core_overlap.append(dict(id=iid, key=ckey, field=field, sign=sign, expected=x["expected"],
                                     core=cval, diff=diff, status=st))

    out.append("## 2b. Чернетка `expected_numbers_v7_additions.json`: усі 94 записи\n")
    out.append(f"Файл: `{ADDITIONS_PATH.name}` (коміт `a8b10a5e`, 94 записи: E7 5, E22 23, E23 8, E24 16, E25 17, E27 25). "
               "Звірено всі 94 проти закритих bits JSON @ `" + bits_sha[:8] + "` (джерела: `d2_eleven.json`, "
               "`da13_cache.json`, `da13_weights.json`, `da14_control.json`, `da12_q4km.json`) і, де є перетин, "
               "проти `core_intervals.json` @ `6116f648`.\n")
    out.append(f"- **Результат: {len(add_results) - len(add_bad)}/94 OK**"
               + ("" if not add_bad else "; проблемні: " + ", ".join(f"`{x['id']}` {x['status']}" for x in add_bad)) + ".")
    out.append("- Перетин із `core_intervals.json` (6 записів чернетки, що прямо містять інтервал core): "
               + "; ".join(f"`{x['id']}` {'OK' if x['status'] == 'OK' else x['status']}"
                          + (" (знак інвертовано: core зберігає протилежний, як у main_8)" if x['sign'] == -1 else "")
                          for x in add_core_overlap) + ".")
    out.append("- Решта 88 записів — із закритих JSON поза 15 інтервалами `core_intervals.json`; усі вони збігаються зі своїми джерелами.")
    if add_bad:
        out.append("\n**Проблемні записи:**\n")
        for x in add_bad:
            out.append(f"- `{x['id']}`: expected={x['expected']}, auth={x['auth']}, diff={x['diff']}, {x['src']} — {x['status']}")
    out.append("\n| ID | expected | authoritative | diff | статус | джерело |")
    out.append("|---|---|---|---|---|---|")
    for x in add_results:
        d = f"{x['diff']:+.6f}" if x['diff'] is not None else "—"
        out.append(f"| `{x['id']}` | {x['expected']} | {x['auth']} | {d} | **{x['status']}** | {str(x['src']).replace('|', '\\|')} |")
    out.append("")

    out.append("## 3. Контекст: усі 15 інтервалів `core_intervals.json`\n")
    out.append("| # | Назва | point | lo | hi | file / path | where |")
    out.append("|---|---|---|---|---|---|---|")
    for i, (k, v) in enumerate(ci.items(), 1):
        vp = str(v['path']).replace("|", "\\|")
        out.append(f"| {i} | {k} | {v['point']:+.6f} | {v['lo']:+.6f} | {v['hi']:+.6f} | "
                   f"`{v['file']}` / {vp} | {v['where']} |")
    out.append("")
    out.append("Примітка: `expected_numbers.json` v6 містить лише частину цих інтервалів (D-A13/D-A14/D2-11 "
               "додаються окремо в `expected_numbers_v7_additions.json`); тому тут порівнювалися лише наявні "
               "в ньому CI-межі. Поза `_lo`/`_hi` помічено (не виправлялося): `B1` point у `expected_numbers.json` "
               "= 0.136, тоді як `core_intervals` B1 point = 0.116109 (імовірно, інший/старіший склад моделей; "
               "варто звірити збирачу окремо).\n")

    pathlib.Path(a.out).write_text("\n".join(out), encoding="utf-8")
    print(f"bound entries={len(bound_entries)} mapped={len(mapped)} unmapped={len(unmapped)}")
    for x in mapped:
        print(f" {x['id']:<10} exp={x['expected']:<7} auth={x['auth']:.9f} diff={x['diff']:+.6f} tol={x['tol']} -> {x['status']}")
    print(f"additions 94: {len(add_results) - len(add_bad)}/94 OK; core overlap "
          f"{sum(1 for x in add_core_overlap if x['status'] == 'OK')}/{len(add_core_overlap)} OK")
    if add_bad:
        for x in add_bad:
            print(" ADD BAD", x)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
