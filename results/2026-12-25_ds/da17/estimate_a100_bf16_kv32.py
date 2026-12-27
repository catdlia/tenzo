#!/usr/bin/env python3
"""Analytical Colab A100 cost estimate for D-A17 bf16_kv32 across 4 pairs (before step 1 on A100).

Inputs:
  - measured L4 legacy32 probe/main seconds for 4b, 7b, llama2 from
    ~/tenzo-refs/bits-raw/_colab_da17_a4fe01c1_trial/time_{4b,7b,llama2}.log;
    9b has no successful time log (mem9b.log stopped at prefill gate), extrapolated from 7b by
    weight ratio 9.241/7.241.
  - parameters/traffic shares from public configs: q,k,v vs o,gate,up,down and lm_head (fp32 in logits).
  - pure bf16 A100/L4-legacy32 step speedup range from REVIEW_NOTES forecast and A100 bandwidth vs L4;
    fp32 components (q,k,v, attention core, lm_head) relative slowdown r vs pure bf16 on A100.
Writes A100_BF16_KV32_ESTIMATE.{json,md}. This is an analytical estimate, not a measurement.
"""
from __future__ import annotations

import json
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
LOGS = pathlib.Path.home() / "tenzo-refs/bits-raw/_colab_da17_a4fe01c1_trial"
RATE_L4 = 2.725  # units/hour inferred from logs: probe+main units / seconds in time_*.log
RATE_A100 = 9.59  # units/hour on Colab A100 (plan note 25.12 19:27)

# linear traffic weights in billions (configs: h, L, Hq, Hkv, head_dim, inter, vocab, gated)
CONFIGS = {
    "4b": dict(model="gemma-3-4b-pt", h=2560, L=34, Hq=8, Hkv=4, hd=256, inter=10240, vocab=262208, gated=True),
    "7b": dict(model="mistral-7b", h=4096, L=32, Hq=32, Hkv=8, hd=128, inter=14336, vocab=32000, gated=True),
    "9b": dict(model="gemma-2-9b-it", h=3584, L=42, Hq=16, Hkv=8, hd=256, inter=14336, vocab=256000, gated=True),
    "llama2": dict(model="llama-2-7b", h=4096, L=32, Hq=32, Hkv=32, hd=128, inter=11008, vocab=32000, gated=True),
}
# pure bf16 A100 speedup vs L4 legacy32: (conservative, central, optimistic)
SPEED_PURE_BF16 = {"4b": (10.0, 14.0, 19.0), "7b": (17.0, 21.0, 28.0),
                   "9b": (17.0, 21.0, 28.0), "llama2": (14.0, 18.0, 23.0)}
# fp32-component slowdown relative to pure bf16 on A100 (conservative, central, optimistic)
R_FP32 = (4.0, 3.0, 2.0)


def parse_log(name):
    p = LOGS / f"time_{name}.log"
    txt = p.read_text(errors="replace").replace("\r", "\n")
    m = re.search(r"probe\s+(\d+)\s+s\s*=\s*([\d.]+)\s+units,\s*main\s+(\d+)\s+s\s*=\s*([\d.]+)\s+units", txt)
    assert m, p
    return int(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4))


def shares(c):
    h, L, Hq, Hkv, hd, inter = c["h"], c["L"], c["Hq"], c["Hkv"], c["hd"], c["inter"]
    q = h * Hq * hd * L
    k = h * Hkv * hd * L
    v = k
    o = Hq * hd * h * L
    mlp = (3 if c["gated"] else 2) * h * inter * L
    head = h * c["vocab"]
    total = q + k + v + o + mlp + head
    return dict(q_b=q / 1e9, k_b=k / 1e9, v_b=v / 1e9, o_b=o / 1e9, mlp_b=mlp / 1e9,
                head_b=head / 1e9, total_b=total / 1e9,
                share_qkv=(q + k + v) / total, share_o=o / total, share_mlp=mlp / total,
                share_head=head / total, share_bf16=(o + mlp) / total,
                share_fp32=(q + k + v + head) / total)


def main():
    base = {}
    for key in ("4b", "7b", "llama2"):
        probe_s, probe_u, main_s, main_u = parse_log(key)
        base[key] = dict(probe_s=probe_s, probe_u=probe_u, main_s=main_s, main_u=main_u,
                         total_s=probe_s + main_s, total_u=probe_u + main_u, extrapolated=False)
    # 9b has no successful time log; scale 7b by the traffic-weight ratio (qkv+o+mlp+head)
    w = {k: shares(v) for k, v in CONFIGS.items()}
    ratio9 = w["9b"]["total_b"] / w["7b"]["total_b"]
    b7 = base["7b"]
    base["9b"] = dict(probe_s=round(b7["probe_s"] * ratio9), probe_u=b7["probe_u"] * ratio9,
                      main_s=round(b7["main_s"] * ratio9), main_u=b7["main_u"] * ratio9,
                      total_s=round(b7["total_s"] * ratio9), total_u=b7["total_u"] * ratio9,
                      extrapolated=True, extrapolation_ratio=ratio9)

    rows = []
    tot = {k: 0.0 for k in ("hours", "units")}
    tot_range = {0: 0.0, 1: 0.0, 2: 0.0}
    for key in ("4b", "7b", "9b", "llama2"):
        s = w[key]; b = base[key]; fp = s["share_fp32"]; bf = s["share_bf16"]
        # pure bf16 time = T/s_pure; bf16_kv32 = T/s_pure * [bf + r*fp] = T * [fp/(s_pure/r) + bf/s_pure]
        units = []
        hours = []
        speeds = []
        for j, (s_pure, r) in enumerate(zip(SPEED_PURE_BF16[key], R_FP32)):
            eff = s_pure / (1.0 + (r - 1.0) * fp)
            h = (b["total_s"] / eff) / 3600.0
            u = h * RATE_A100
            hours.append(h); units.append(u); speeds.append(eff)
            tot_range[j] += u
        probe_u = []
        main_u = []
        for j, (s_pure, r) in enumerate(zip(SPEED_PURE_BF16[key], R_FP32)):
            eff = s_pure / (1.0 + (r - 1.0) * fp)
            probe_u.append((b["probe_s"] / eff) / 3600.0 * RATE_A100)
            main_u.append((b["main_s"] / eff) / 3600.0 * RATE_A100)
        rows.append(dict(pair=key, model=CONFIGS[key]["model"], base=base[key], shares=s,
                         pure_bf16_speed=SPEED_PURE_BF16[key], r_fp32=R_FP32,
                         effective_speed=speeds, hours=hours, units=units,
                         probe_units=probe_u, main_units=main_u))
        tot["hours"] += hours[1]; tot["units"] += units[1]
    out = dict(rate_l4=RATE_L4, rate_a100=RATE_A100, r_fp32=R_FP32, total_central=tot,
               total_range_units=tot_range, rows=rows)
    (HERE / "A100_BF16_KV32_ESTIMATE.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    lines = ["# D-A17: аналітична оцінка A100 для bf16_kv32 (до кроку 1 на A100)", "",
             "**Це аналітична оцінка до виміру на A100, не результат.** Карта A100 на Colab коштує **9.59 units/год** "
             "(позначка плану 25.12 19:27); межа D-A17 на всі 4 пари — **35 units** (25.12 19:39).",
             "База: виміряні на L4 у legacy32 `probe+main` секунди з "
             "`~/tenzo-refs/bits-raw/_colab_da17_a4fe01c1_trial/time_{4b,7b,llama2}.log` "
             "(L4 units/год ≈ 2.725 з тих самих логів). Для 9b успішного time-логу немає "
             "(`mem9b.log` упав на prefill-гейті раніше), час екстрапольовано з 7b за ваговим відношенням трафіку "
             f"9b/7b = {ratio9:.3f}.", "",
             "## 1. Частки ваг/трафіку (конфіги моделей; lm_head — окремо, він лишається fp32 у logits)", "",
             "| пара | q,k,v (B) | o (B) | gate+up+down (B) | lm_head (B) | qkv | o | mlp | head | bf16 (o+mlp) | fp32 (qkv+head) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        s = r["shares"]
        lines.append(f"| {r['pair']} | {s['q_b']+s['k_b']+s['v_b']:.2f} (q {s['q_b']:.2f}, k {s['k_b']:.2f}, v {s['v_b']:.2f}) | "
                     f"{s['o_b']:.2f} | {s['mlp_b']:.2f} | {s['head_b']:.2f} | "
                     f"{s['share_qkv']*100:.1f}% | {s['share_o']*100:.1f}% | {s['share_mlp']*100:.1f}% | "
                     f"{s['share_head']*100:.1f}% | {s['share_bf16']*100:.1f}% | {s['share_fp32']*100:.1f}% |")
    lines += ["", "## 2. Вихідні вимірювання L4 legacy32 з time-*.log", "",
              "| пара | probe, с (units) | main, с (units) | разом, с | L4, год | L4 units |",
              "|---|---|---|---:|---:|---:|"]
    for r in rows:
        b = r["base"]
        note = " (екстраполяція з 7b)" if b.get("extrapolated") else ""
        lines.append(f"| {r['pair']} | {b['probe_s']} ({b['probe_u']:.1f}) | {b['main_s']} ({b['main_u']:.1f}) | "
                     f"{b['total_s']} | {b['total_s']/3600:.2f} | {b['total_u']:.1f}{note} |")
    lines += ["", "## 3. Перехід на A100 bf16_kv32", "",
              "Формула: `T_A100 = T_L4 * [ share_fp32/(s_pure/r) + share_bf16/s_pure ]`, де `s_pure` — кратність "
              "прискорення чистого bf16 (усе bf16) на A100 проти L4 legacy32, `r` — у скільки разів fp32-частина "
              "(q,k,v, увага, lm_head) повільніша за bf16 на A100. "
              "Діапазони: консервативно `s_pure` з time log/REVIEW_NOTES прогнозу та `r=4`; центрально `r=3`; "
              "оптимістично `r=2`. Це оцінка, а не вимір: крок 1 на A100 дасть фактичні s/step і оновить числа.", "",
              "| пара | s_pure bf16 (конс./центр./опт.) | ефективне прискорення (конс./центр./опт.) | "
              "A100 год (конс./центр./опт.) | A100 units (конс./центр./опт.) | центрально |",
              "|---|---|---|---|---|"]
    # fix table header last col: central units included in prior; use without weird col? simplify below
    lines[-2] = "| пара | s_pure bf16 (конс./центр./опт.) | ефективне прискорення (конс./центр./опт.) | A100 год (конс./центр./опт.) | A100 units (конс./центр./опт.) |"
    lines[-1] = "|---|---|---|---|---|"
    for r in rows:
        lines.append(f"| {r['pair']} | {r['pure_bf16_speed'][0]:.0f} / {r['pure_bf16_speed'][1]:.0f} / {r['pure_bf16_speed'][2]:.0f} | "
                     + " / ".join(f"{x:.2f}×" for x in r["effective_speed"]) + " | "
                     + " / ".join(f"{x:.2f}" for x in r["hours"]) + " | "
                     + " / ".join(f"{x:.1f}" for x in r["units"]) + " |")
    lines += ["",
              f"**Разом 4 пари (probe+main):** центрально **{tot['hours']:.2f} год A100 = {tot['units']:.1f} units** "
              f"(діапазон {tot_range[2]:.1f}–{tot_range[0]:.1f} units). **Межа 35 units: центральна оцінка її перевищує; "
              f"навіть оптимістична оцінка {tot_range[2]:.1f} units > 35.**", "",
              "Порівняння з межею 35 units не на користь A100: L4-ціна рахується за 2.725 units/год, A100 — 9.59 units/год "
              "(у 3.52 раза дорожче за годину), тоді як прискорення bf16_kv32 на A100 не компенсує цю різницю для всіх 4 пар. "
              "Навіть чистого bf16 (без fp32-частини) центральна оцінка була б ≈ "
              f"{sum(r['base']['total_s']/3600*9.59/r['pure_bf16_speed'][1] for r in rows):.1f} units; "
              "bf16_kv32 додає fp32-частку (q,k,v+lm_head), найбільшу в Llama-2 (26.4%).", "",
              "Проби окремо (лише probe): центрально "
              f"{sum(r['probe_units'][1] for r in rows):.1f} units "
              f"(діапазон {sum(r['probe_units'][2] for r in rows):.1f}–{sum(r['probe_units'][0] for r in rows):.1f}); "
              f"основне окремо: {sum(r['main_units'][1] for r in rows):.1f} units. "
              "Тобто навіть чотири проби з'їдять більшу частину межі 35.", "",
              "Умови оцінки: (1) усі 4 пари = 4 проби + 4 основні (по 18096 перекладів на пару, 2 мови × 3 схеми), "
              "як у time-логах; (2) 9b-база — екстраполяція з 7b (час 9b на L4 не виміряно через падіння prefill-гейта); "
              "(3) прискорення чистого bf16 узяте з REVIEW_NOTES прогнозу A100 (0.015–0.025 с/step для 7B/Llama2, "
              "0.010–0.020 для 4B) та bandwidth A100/L4; (4) fp32-частина на A100 у r=3 рази повільніша за bf16 "
              "(TF32 вимкнено; малі batch → memory/overhead, не пік fp32); (5) не враховано можливі викиди/перезапуски, "
              "завантаження ваг і те, що `--device-map auto` на A100-40GB може знизити batch для 9B. "
              "**Оцінку треба замінити виміром на кроці 1 A100 (проба часу/пам'яті) до основного запуску.**"]
    (HERE / "A100_BF16_KV32_ESTIMATE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"total_central": tot, "total_range_units": tot_range}, indent=1))
    for r in rows:
        print(r["pair"], "shares", {k: round(v, 4) for k, v in r["shares"].items() if k.startswith("share")},
              "units", [round(x, 1) for x in r["units"]])


if __name__ == "__main__":
    main()
