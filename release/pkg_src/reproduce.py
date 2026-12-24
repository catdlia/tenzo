#!/usr/bin/env python3
"""Reproduce all numbers of the short paper and Figure 1 from bundled window sums.

Runs completely offline with zero git calls and zero network access.
Prints a formatted comparison table: expected / got / match.
"""
import json
import pathlib
import sys

sys.dont_write_bytecode = True
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import metrics_core as core
import plot_fig_surcharge
import plot_fig_who_pays
import section_ab
import section_cd
import section_e
import section_fg


def get_path(obj, path):
    parts = path if isinstance(path, list) else path.split(".")
    cur = obj
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def check_item(item: dict, results: dict) -> tuple[str, str, str, str, str]:
    item_id = item["id"]
    desc = item["label"]
    if item.get("unbundled"):
        return item_id, desc, str(item["expected"]), "UNBUNDLED", "UNBUNDLED"
    got = get_path(results, item["path"])
    exp = item["expected"]
    tol = item.get("tol", 0.005)
    if got is None:
        return item_id, desc, str(exp), "MISSING", "DIFF"
    if isinstance(exp, bool):
        ok = (bool(got) == exp)
        got_s, exp_s = str(got), str(exp)
    elif isinstance(exp, (int, float)):
        ok = isinstance(got, (int, float)) and abs(float(got) - float(exp)) <= tol
        fmt = item.get("fmt", "{:+.3f}")
        exp_s = fmt.format(exp)
        got_s = fmt.format(got)
    elif isinstance(exp, str):
        ok = (str(got).lower() == exp.lower())
        exp_s, got_s = exp, str(got)
    else:
        raise ValueError(f"Unsupported expected type for {item_id}: {type(exp)}")
    return item_id, desc, exp_s, got_s, ("OK" if ok else "DIFF")


def main() -> int:
    derived_dir = ROOT / "derived"
    fig_dir = ROOT / "figures"
    derived_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading bundled per-window sums from data/ ...", flush=True)
    models = core.load_support_models()
    nll = core.load_nll()
    p2_noise = core.load_p2_noise()

    print("Computing sections A & B (cache surcharge, Pool A, Rule B1, big models) ...", flush=True)
    res_ab = section_ab.run(models, nll, derived_dir)
    surcharge_csv = pathlib.Path(res_ab.pop("_surcharge_csv"))
    pdf_path, png_path = plot_fig_surcharge.render(surcharge_csv, fig_dir)
    who_pays_outs = plot_fig_who_pays.render_all(fig_dir, derived_dir)

    print("Computing sections C & D (weights vs cache, llama.cpp formats) ...", flush=True)
    res_cd = section_cd.run(models, nll, p2_noise)

    print("Computing section E (siblings cache & weights, D2, rotations) ...", flush=True)
    res_e = section_e.run(models, p2_noise)

    print("Computing sections F & G (needle task, per-layer KV plans) ...", flush=True)
    res_fg = section_fg.run()

    results = {}
    for d in (res_ab, res_cd, res_e, res_fg):
        results.update(d)

    report_path = derived_dir / "reproduction_report.json"
    report_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    expected = json.loads((ROOT / "expected_numbers.json").read_text(encoding="utf-8"))["checks"]
    rows = [check_item(item, results) for item in expected]

    w_id = max(len("ID"), max(len(r[0]) for r in rows))
    w_desc = max(len("Metric"), max(len(r[1]) for r in rows))
    w_exp = max(len("Expected"), max(len(r[2]) for r in rows))
    w_got = max(len("Got"), max(len(r[3]) for r in rows))
    header = f"{'ID':<{w_id}} | {'Metric':<{w_desc}} | {'Expected':>{w_exp}} | {'Got':>{w_got}} | Match"
    print("\n" + header)
    print("-" * len(header))
    n_ok = n_diff = n_unb = 0
    for r in rows:
        print(f"{r[0]:<{w_id}} | {r[1]:<{w_desc}} | {r[2]:>{w_exp}} | {r[3]:>{w_got}} | {r[4]}")
        if r[4] == "OK":
            n_ok += 1
        elif r[4] == "UNBUNDLED":
            n_unb += 1
        else:
            n_diff += 1

    print("-" * len(header))
    print(f"Summary: {n_ok} OK, {n_diff} DIFF, {n_unb} UNBUNDLED (total {len(rows)})")
    print(f"Generated Figure 1: {pdf_path.relative_to(ROOT)} ({pdf_path.stat().st_size} bytes), {png_path.relative_to(ROOT)} ({png_path.stat().st_size} bytes)")
    for wp_pdf, wp_png, wp_csv in who_pays_outs:
        print(f"Generated Who Pays: {wp_pdf.relative_to(ROOT)} ({wp_pdf.stat().st_size} bytes), {wp_png.relative_to(ROOT)} ({wp_png.stat().st_size} bytes), {wp_csv.relative_to(ROOT)} ({wp_csv.stat().st_size} bytes)")
    print(f"Full JSON report: {report_path.relative_to(ROOT)}")
    return 0 if n_diff == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
