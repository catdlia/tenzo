#!/usr/bin/env python3
"""Markdown tables of BRIDGE_REPORT.md from the outputs of ggmlbridge_analyze.py (w1.json, verdict_bridge.json, table_bridge.csv). Nothing is computed here except formatting.

    python3 scripts/ggmlbridge_report_tables.py --in results/2026-12-19_ggmlbridge --out results/2026-12-19_ggmlbridge/tables_bridge.md
"""
import argparse
import csv
import json
import pathlib


def f(x, nd=2, sign=True):
    return "—" if x is None or x == "" else (f"{float(x):+.{nd}f}" if sign else f"{float(x):.{nd}f}")


def prov(x):
    return f"{x['engine']}; {x['backend']}; ваги {x['weights']}; {x['regime']}; {x['device']}"


def w1_table(title, blk):
    out = [f"**{title}** — engine `{blk['engine_set']}`, simulator `{blk['sim_dir']}`; завершено: {blk['complete']}; **{'пройдено' if blk['passes'] else 'НЕ пройдено' if blk['passes'] is False else 'не оцінено'}**; max |δ| = {f(blk['max_abs_delta'], 5, False)}",
           f"двигун: {prov(blk['engine_provenance'])}. Симулятор: {prov(blk['simulator_provenance'])}.", "",
           "| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |", "|---|---|---|---|---|---|---|---|"]
    for c in blk["cells"]:
        out.append(f"| {c['config']} | {c['lang'].upper()} | `{c['sim_scheme']}` | {f(c['rel_engine_pp'])} | {f(c['rel_sim_pp'])} | {f(c['delta'], 5)} [{f(c['delta_ci'][0], 5)}, {f(c['delta_ci'][1], 5)}] | {c['tau']} | {'так' if c['within'] else '**ні**'} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/2026-12-19_ggmlbridge")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pathlib.Path(a.inp)
    w = json.loads((d / "w1.json").read_text())
    v = json.loads((d / "verdict_bridge.json").read_text())
    rows = list(csv.DictReader(open(d / "table_bridge.csv")))
    md = []
    md.append("## W1\n")
    for model in ("qwen2.5-1.5b", "eurollm-1.7b"):
        r = w[model]
        md.append(f"### {model}\n")
        md.append(w1_table("Спроба 1 (схеми без обертання проти рядків двигуна за замовчуванням)", r["attempt1"]["primary"]))
        if "secondary" in r["attempt1"]:
            md.append(w1_table("Спроба 1, вторинний набір", r["attempt1"]["secondary"]))
        md.append(w1_table("Спроба 2, плече H (схеми `hada` проти рядків двигуна за замовчуванням) — вирішує", r["attempt2"]["armH"]["primary"]))
        if "secondary" in r["attempt2"]["armH"]:
            md.append(w1_table("Спроба 2, плече H, вторинний набір", r["attempt2"]["armH"]["secondary"]))
        md.append(w1_table("Спроба 2, плече P (схеми без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) — повідомляється", r["attempt2"]["armP"]["primary"]))
    md.append(f"Підсумок: спроба 1 — **{v['W1_attempt1']}**; спроба 2 (плече H, обидві моделі) — **{v['W1_attempt2']}**; плече P (повідомляється) — **{v['W1_armP_reported']}**.\n")
    md.append("## Абляції (симулятор, `legacy32`, CPU; rel у %, R у п.п.; 95% CI — парний bootstrap за вікнами)\n")
    md.append("| модель | id: схема | rel EN [CI] | rel UK [CI] | R [CI] | статус | позначка (ворота) | рушій; бекенд; ваги; режим; пристрій (правило 2) |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["role"] == "simulator" and not r["config"].startswith("fp:"):
            tag, sch = r["config"].split(": ", 1)
            md.append(f"| {r['model']} | {tag}: `{sch}` | {f(r['rel_en_pp'])} [{f(r['rel_en_lo'])}, {f(r['rel_en_hi'])}] | {f(r['rel_uk_pp'])} [{f(r['rel_uk_lo'])}, {f(r['rel_uk_hi'])}] | {f(r['R_pp'])} [{f(r['R_lo'])}, {f(r['R_hi'])}] | {r['status']} | {r['w1']} | {prov(r)} |")
    md.append("\n## Двигун: обертання ввімкнене (T53) і вимкнене (`LLAMA_ATTN_ROT_DISABLE=1`), той самий пристрій і ваги\n")
    rot = v["engine_rotation_on_off"]
    md.append("| модель | K/V | rel EN, % (on → off) | rel UK, % (on → off) | R, п.п. (on → off) | off/on, EN | off/on, UK | рушій; бекенд; ваги; режим; пристрій (обидва набори; off — з `LLAMA_ATTN_ROT_DISABLE=1`) |\n|---|---|---|---|---|---|---|---|")  # ratio only where rel(on) >= 0.5 pp (below that it is noise)
    for model, t in rot.items():
        for x in t["rows"]:
            o, p = x["on"], x["off"]
            md.append(f"| {model} (`{t['on_set']}`) | {x['config']} | {f(o['rel_en_pp'])} [{f(o['rel_en_lo'])}, {f(o['rel_en_hi'])}] → {f(p['rel_en_pp'])} [{f(p['rel_en_lo'])}, {f(p['rel_en_hi'])}] | {f(o['rel_uk_pp'])} → {f(p['rel_uk_pp'])} | {f(o['R_pp'])} → {f(p['R_pp'])} | {f(x['ratio_off_over_on_rel_en'], 2, False) if abs(o['rel_en_pp']) >= 0.5 else '—'} | {f(x['ratio_off_over_on_rel_uk'], 2, False) if abs(o['rel_uk_pp']) >= 0.5 else '—'} | {prov(p)} |")
    md.append("\nЗбіг бази `f16/f16` (без квантизованого кешу) між наборами on і off: " + "; ".join(f"{m}: " + ", ".join(f"{lg.upper()} max |ΔNLL вікна| = {x['max_abs_dNLL_window']:.2g}, lp ідентичні = {x['identical_lp']}" for lg, x in t["base_replicate"].items() if x) for m, t in rot.items()) + "\n")
    md.append("## Правила\n")
    for k in ("M1", "M1h"):
        for model, x in v["M1"][k].items():
            md.append(f"- **{k} {model}:** {x['verdict']} (A: {x.get('A')}, B{'′' if k == 'M1h' else ''}: {x.get('B')}; rel_EN(B)/rel_EN(A) = {f(x.get('rel_en_B_over_A'), 2, False)}; rel_UK(B)/rel_UK(A) = {f(x.get('rel_uk_B_over_A'), 2, False)}; позначка: {x.get('w1')})")
    md.append(f"- **M2:** {v['M2']['verdict']} (з рядками survey) / {v['M2_without_survey_rows']['verdict']} (без них); коміт survey `{v['survey_audit'].get('commit', '')[:8]}`")
    m3 = v["M3"]
    md.append(f"- **M3 (описово):** {m3['rows']} рядків, Spearman {f(m3['spearman'], 3)} [{f(m3['ci'][0], 3)}, {f(m3['ci'][1], 3)}]\n")
    md.append("### Рядки M2\n\n| модель | роль | конфігурація | набір | rel EN, % | rel UK, % | статус | рушій; бекенд; ваги; режим; пристрій |\n|---|---|---|---|---|---|---|---|")
    for r in v["M2"]["rows"] + v["M2"].get("rows_outside_verdict", []):
        md.append(f"| {r['model']} | {r['role']} | {r['config']} | `{str(r['set'])}` | {f(r['rel_en_pp'])} | {f(r['rel_uk_pp'])} | {r['status']} | {prov(r)} |")
    pathlib.Path(a.out).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
