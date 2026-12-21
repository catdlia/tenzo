#!/usr/bin/env python3
"""Synthetic tests for scripts/analyze_zoo.py (committed before any ZOO scoring data)."""
from __future__ import annotations

import copy
import json
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_zoo as Z  # noqa: E402

REG = json.loads((ROOT / "results" / "2026-12-22_zoo" / "models.json").read_text(encoding="utf-8"))
IDS = json.loads((ROOT / "results" / "2026-12-22_zoo" / "ids_meta.json").read_text(encoding="utf-8"))


def make_rows(z1="inside", z2_qwen=15.0, z2_base=1.0, z3_d=-0.5, z4_R=0.20, z4_spread=0.0,
              drop_rows=(), incomplete_lang=False, v2="pass"):
    """Build complete synthetic C/M grid rows for every base + large dense slot."""
    rows = []
    sm = Z.slot_models(REG)
    all_models = sm["C"] + sm["targeted"]
    for mi, m in enumerate(all_models):
        if m in drop_rows:
            continue
        rec = REG["models"][m]
        fam_shift = 0.0
        if z4_spread and m in sm["M"]:
            # deterministic family-level spread around z4_R
            fams = sorted({REG["models"][x]["family"] for x in sm["M"]})
            fam_shift = z4_spread * ((fams.index(rec["family"]) % 5) - 2) / 2.0
        for lang in ("eng", "ukr"):
            if incomplete_lang and m == sm["C"][0] and lang == "ukr":
                continue
            # base f16 rows
            for rot in ("na", "on", "off"):
                pairs = [("f16", "f16")] if rot == "na" else Z.GRID_C_QUANT
                for k, v in pairs:
                    is_f16 = (k, v) == ("f16", "f16") and rot == "na"
                    if not is_f16 and (rot == "off" and (k, v) == ("f16", "f16")):
                        continue
                    r = dict(
                        source="synthetic", model=m, hf_repo=rec["hf_repo"], hf_revision=rec["hf_revision"],
                        weights="Q8_0", device="cuda: CUDA0", engine_commit=Z.PIN,
                        rot="na" if is_f16 else rot, K=k, V=v, lang=lang,
                        n_windows=32, n_tokens=1000, n_chars=3000, nll_base=10000.0, nll=10000.0,
                        rel=0.0, rel_lo=-0.05, rel_hi=0.05, dnll_char=0.0, dnll_char_lo=-0.01,
                        dnll_char_hi=0.01, R=0.0, R_lo=-0.05, R_hi=0.05, bytes_per_token=1000.0,
                        v1="pass", v2lite=v2, n_ctx=512,
                    )
                    if (rot, k, v) == ("on", "q8_0", "q8_0") and lang == "ukr":
                        if z1 == "inside":
                            r.update(R=0.10, R_lo=-0.10, R_hi=0.15)
                        elif z1 == "outside":
                            if m == sm["C"][0]:
                                r.update(R=0.50, R_lo=0.30, R_hi=0.60)
                            else:
                                r.update(R=0.10, R_lo=-0.10, R_hi=0.15)
                        elif z1 == "straddle":
                            r.update(R=0.20, R_lo=-0.10, R_hi=0.50)
                    if (rot, k, v) == ("on", "q4_0", "f16") and lang == "eng":
                        lo = z2_qwen if m == "qwen2-1.5b" else (z2_base if rec["role"] == "base" else 1.0)
                        r.update(rel=lo + 0.5, rel_lo=lo, rel_hi=lo + 5.0)
                    if (rot, k, v) == ("on", "q4_0", "q4_0") and lang == "eng":
                        r.update(rel=0.1, rel_lo=0.0, rel_hi=0.2)
                        if m in sm["M"]:
                            r.update(R=-0.5, R_lo=-0.6, R_hi=-0.4)
                    if (rot, k, v) in (("on", "q4_0", "q4_0"), ("off", "q4_0", "q4_0")) and lang == "ukr":
                        if (rot, k, v) == ("on", "q4_0", "q4_0"):
                            rel_uk = 0.10
                            r.update(rel=rel_uk, rel_lo=rel_uk - 0.05, rel_hi=rel_uk + 0.05)
                            if m in sm["M"]:
                                rv = z4_R + fam_shift
                                r.update(R=rv, R_lo=rv - 0.02, R_hi=rv + 0.02)
                        else:
                            # on - off = z3_d at the on row
                            rel_off = 0.10 - z3_d if (rot, k, v) == ("off",) else 0.10 - z3_d
                            r.update(rel=rel_off, rel_lo=rel_off - 0.05, rel_hi=rel_off + 0.05)
                            if m in sm["M"]:
                                rv = z4_R + fam_shift - 0.10
                                r.update(R=rv, R_lo=rv - 0.02, R_hi=rv + 0.02)
                    rows.append(r)
    return rows


def test_family_bootstrap():
    fam = {f"m{i}": f"F{i % 3}" for i in range(6)}
    vals = {f"m{i}": 2.0 for i in range(6)}
    r = Z.family_bootstrap_mean(vals, fam, seed=0, boot=2000)
    assert abs(r["mean"] - 2.0) < 1e-12 and abs(r["ci"][0] - 2.0) < 1e-12 and abs(r["ci"][1] - 2.0) < 1e-12
    assert r["n_families"] == 3
    r2 = Z.family_bootstrap_mean(vals, fam, seed=0, boot=2000)
    assert r["ci"] == r2["ci"]
    # family resampling weighting: one family with 2 models value 0, another with 1 model value 9
    fam2 = {"a1": "A", "a2": "A", "b1": "B"}
    v2 = {"a1": 0.0, "a2": 0.0, "b1": 9.0}
    r3 = Z.family_bootstrap_mean(v2, fam2, seed=0, boot=5000)
    assert abs(r3["mean"] - 3.0) < 1e-12
    assert r3["ci"][0] == 0.0 and 3.0 <= r3["ci"][1] <= 9.0


def test_z1_classify():
    assert Z.classify_z1(dict(R_lo=-0.2, R_hi=0.2)) == "inside"
    assert Z.classify_z1(dict(R_lo=-0.21, R_hi=0.1)) == "straddling"
    assert Z.classify_z1(dict(R_lo=0.21, R_hi=0.3)) == "outside"
    assert Z.classify_z1(dict(R_lo=-0.3, R_hi=-0.21)) == "outside"


def test_complete_verdicts():
    rows = make_rows()
    res = Z.compute_verdicts(rows, REG, True)
    assert res["complete"] is True and res["verdicts"] is not None
    v = res["verdicts"]
    assert v["Z1"]["verdict"] == "confirmed", v["Z1"]
    assert v["Z1"]["sensitivity_ex_qwen"]["n"] < v["Z1"]["n"]  # Qwen family excluded there
    assert v["Z3"]["verdict"] == "confirmed", v["Z3"]
    assert v["Z4"]["verdict"] == "confirmed", v["Z4"]
    assert res["summary"]["Z2"]["prediction"]["qwen2_1.5b_collapses"] is True
    assert res["summary"]["Z2"]["prediction"]["base_no_collapse"] is True
    assert any(x["model"] == "qwen2-1.5b" for x in res["summary"]["Z2"]["collapse"])
    # one outside interval kills Z1
    rows2 = make_rows(z1="outside", z4_R=-0.02)
    v2 = Z.compute_verdicts(rows2, REG, True)["verdicts"]
    assert v2["Z1"]["verdict"] == "not_confirmed" and v2["Z1"]["outside"] == 1
    assert v2["Z4"]["verdict"] == "refuted", v2["Z4"]
    # Z4 inconclusive when family interval touches 0.05
    rows3 = make_rows(z4_R=0.10, z4_spread=0.30)
    v3 = Z.compute_verdicts(rows3, REG, True)["verdicts"]
    assert v3["Z4"]["verdict"] == "inconclusive", v3["Z4"]
    # Z3 non-negative -> not_confirmed, never refuted
    rows4 = make_rows(z3_d=0.2)
    v4 = Z.compute_verdicts(rows4, REG, True)["verdicts"]
    assert v4["Z3"]["verdict"] == "not_confirmed", v4["Z3"]
    # Z2 threshold is strictly >10
    rows5 = make_rows(z2_qwen=10.0, z2_base=2.0)
    s5 = Z.compute_verdicts(rows5, REG, True)["summary"]["Z2"]
    assert not any(x["model"] == "qwen2-1.5b" for x in s5["collapse"])
    assert s5["prediction"]["qwen2_1.5b_collapses"] is False


def test_incomplete_and_min_families():
    rows = make_rows(drop_rows=("falcon3-7b",))
    res = Z.compute_verdicts(rows, REG, True)
    assert res["complete"] is False and res["verdicts"] is None
    assert "falcon3-7b" in res["coverage"]["missing_C_slots"]
    # fewer than 6 families -> no verdict
    reg2 = copy.deepcopy(REG)
    for m in list(reg2["models"]):
        if reg2["models"][m]["role"] in ("base", "large"):
            reg2["models"][m]["family"] = "OneFamily" if m != "gemma-4-31b" else "Gemma"
    rows2 = make_rows()
    v = Z.compute_verdicts(rows2, reg2, True)["verdicts"]
    assert v["Z1"]["verdict"] == "no_verdict_lt6_families"
    assert v["Z3"]["verdict"] == "no_verdict_lt6_families"
    assert v["Z4"]["verdict"] == "no_verdict_lt6_families"


def test_build_rows_synthetic_scores():
    slug = "smollm3-3b"
    rec = REG["models"][slug]
    im = IDS["models"][slug]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="zoo_test_"))
    base = tmp / "scores" / f"{slug}.cuda.q8_0"
    for d in ("na", "on", "off"):
        (base / d).mkdir(parents=True)
    rng = np.random.default_rng(7)
    nll_en = 10.0 + rng.normal(0, 0.1, 32)
    nll_uk = 15.0 + rng.normal(0, 0.1, 32)
    for short, base_nll in (("eng", nll_en), ("ukr", nll_uk)):
        for rot, k, v, add in (("na", "f16", "f16", 0.0), ("on", "q8_0", "q8_0", 0.01),
                               ("on", "q4_0", "q4_0", 0.2), ("off", "q4_0", "q4_0", 0.4)):
            p = base / rot / f"{k}_{v}_{short}.txt"
            lines = [f"# model={slug} kv={k}_{v} lang={short} windows=32"]
            for w in range(32):
                lines.append(f"w {w} 100 {base_nll[w] + add:.9f}")
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    v1 = {"langs": {s: s in ("eng", "ukr") for s in Z.LANGS}}
    rows = Z.build_rows(tmp, slug, rec, IDS, v1, Z.win_idx(0))
    assert len(rows) == 2 * 4  # 2 langs x (na + on q8 + on q4 + off q4)
    r_on = next(r for r in rows if r["lang"] == "ukr" and r["rot"] == "on" and r["K"] == "q4_0")
    rel_expected = 100.0 * (0.2 * 32) / nll_uk.sum()
    assert abs(r_on["rel"] - rel_expected) < 1e-9
    assert r_on["n_tokens"] == 3200
    assert r_on["n_chars"] == sum(im["per_lang"]["ukr_Cyrl"]["window_chars"])
    assert r_on["bytes_per_token"] == rec["kv_elems_per_token"] * (4.5 + 4.5) / 8.0
    assert abs(r_on["R"] - (r_on["rel"] - next(
        r for r in rows if r["lang"] == "eng" and r["rot"] == "on" and r["K"] == "q4_0")["rel"])) < 1e-9
    # mutate a token count and check mismatch raises
    p = base / "on" / "q4_0_q4_0_eng.txt"
    p.write_text(p.read_text().replace("w 0 100", "w 0 101", 1), encoding="utf-8")
    try:
        Z.build_rows(tmp, slug, rec, IDS, v1, Z.win_idx(0))
        raise AssertionError("token count mismatch should fail")
    except ValueError:
        pass


def main() -> int:
    test_family_bootstrap()
    test_z1_classify()
    test_complete_verdicts()
    test_incomplete_and_min_families()
    test_build_rows_synthetic_scores()
    print("test_analyze_zoo_synthetic: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
