import csv
import json
import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_e13 as A  # noqa: E402
from kvselect import core  # noqa: E402
from kvselect.adapters import from_realkv_table, write_csv  # noqa: E402

T53 = ROOT / "results" / "2026-12-19_realkv" / "table_realkv.csv"


def row(model="qwen2.5-1.5b", weights="q8_0", device="cpu", rot="on", K="f16", V="f16", lang="eng_Latn",
        rel=0.0, lo=None, hi=None, R=0.0, R_lo=None, R_hi=None, b=100.0, n_ctx=512,
        n_tokens=1000, n_chars=500, nll_base=3000.0, nll=None, dnll_char=None, v1="pass", v2="pass", source="syn"):
    lo = rel if lo is None else lo
    hi = rel if hi is None else hi
    R_lo = R if R_lo is None else R_lo
    R_hi = R if R_hi is None else R_hi
    nll = nll_base + rel / 100.0 * nll_base if nll is None else nll
    if dnll_char is None:
        dnll_char = (nll - nll_base) / n_chars
    return dict(source=source, model=model, hf_repo="x", hf_revision="r", weights=weights, device=device,
                engine_commit="c", rot="na" if (K, V) == ("f16", "f16") else rot, K=K, V=V, lang=lang,
                n_windows=32, n_tokens=n_tokens, n_chars=n_chars, nll_base=nll_base, nll=nll, rel=rel, rel_lo=lo,
                rel_hi=hi, dnll_char=dnll_char, dnll_char_lo=dnll_char, dnll_char_hi=dnll_char,
                R=R, R_lo=R_lo, R_hi=R_hi, bytes_per_token=b, v1=v1, v2lite=v2, n_ctx=n_ctx)


def write_rows(tmp_path, rows, name="rows.csv"):
    p = tmp_path / name
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, core.FIELDS)
        w.writeheader()
        w.writerows(rows)
    return p


def table_groups(rows, weights="Q8_0"):
    groups, info = A.build_groups(A.load_rows(rows), weights=weights)
    return groups, info


def base_rows(model, langs=("eng_Latn", "ukr_Cyrl"), **kw):
    out = []
    for l in langs:
        out.append(row(model=model, K="f16", V="f16", lang=l, **kw))
    return out


# ------------------------------------------------------------------------------------------------ S1
def test_s1_confirmed_requires_two_families(tmp_path):
    rows = []
    for m in ("qwen2.5-1.5b", "llama-3.2-3b"):
        rows += base_rows(m)
        specs = [("q4_0", "q4_0", "on", 10, 0.1, 0.05, 0.2, 2.0, 1.5, 2.5, 1.5),
                 ("q8_0", "q8_0", "on", 60, 0.1, 0.05, 0.2, 0.2, 0.05, 0.3, 0.1)]
        for K, V, rot, b, ren, renlo, renhi, rl, rllo, rlhi, R in specs:
            for l in ("eng_Latn", "ukr_Cyrl"):
                if l == "eng_Latn":
                    rows.append(row(model=m, rot=rot, K=K, V=V, lang=l, rel=ren, lo=renlo, hi=renhi, R=0, b=b))
                else:
                    rows.append(row(model=m, rot=rot, K=K, V=V, lang=l, rel=rl, lo=rllo, hi=rlhi, R=R, b=b))
    groups, _ = table_groups(write_rows(tmp_path, rows))
    s1, cells = A.evaluate_s1(groups, ["qwen2.5-1.5b", "llama-3.2-3b"], ["ukr_Cyrl"], [0.5, 1.0, 2.0])
    assert s1["verdict"] == "підтверджено"
    c05 = [c for c in cells if c["X"] == 0.5][0]
    assert c05["c_en_K"] == "q4_0" and c05["c_l_K"] == "q8_0"
    assert c05["violation"] and c05["bytes_ratio_cL_over_cEN"] == pytest.approx(6.0)
    assert not [c for c in cells if c["X"] == 2.0][0]["violation"]
    # one family only (Qwen2.5 + Qwen3 are the same family): not confirmed, violations present -> indeterminate
    rows2 = []
    for m in ("qwen2.5-1.5b", "qwen3-1.7b-base"):
        rows2 += base_rows(m)
        for l, rel, lo, hi, R in (("eng_Latn", 0.1, 0.05, 0.2, 0), ("ukr_Cyrl", 2.0, 1.5, 2.5, 1.5)):
            rows2.append(row(model=m, rot="on", K="q4_0", V="q4_0", lang=l, rel=rel, lo=lo, hi=hi, R=R, b=10))
    groups2, _ = table_groups(write_rows(tmp_path, rows2, "r2.csv"))
    s1b, _ = A.evaluate_s1(groups2, ["qwen2.5-1.5b", "qwen3-1.7b-base"], ["ukr_Cyrl"], [0.5])
    assert s1b["verdict"] == "невизначено" and not s1b["confirmed"]


def test_s1_refuted_when_complete_no_violations(tmp_path):
    rows = []
    for m in ("qwen2.5-1.5b", "llama-3.2-3b"):
        rows += base_rows(m)
        for l, rel, lo, hi in (("eng_Latn", 0.1, 0.05, 0.2), ("ukr_Cyrl", 0.1, 0.05, 0.2)):
            rows.append(row(model=m, rot="on", K="q4_0", V="q4_0", lang=l, rel=rel, lo=lo, hi=hi, b=10))
    groups, _ = table_groups(write_rows(tmp_path, rows))
    s1, _ = A.evaluate_s1(groups, ["qwen2.5-1.5b", "llama-3.2-3b"], ["ukr_Cyrl"], [0.5, 1.0, 2.0])
    assert s1["verdict"] == "спростовано" and s1["complete"]


# ------------------------------------------------------------------------------------------------ S2
def test_s2_stable_and_unstable(tmp_path):
    def make(ratios):
        rows = []
        cfgs = [("on", "q4_0", "q4_0"), ("off", "q4_0", "q4_0"), ("on", "q8_0", "q4_0"), ("off", "q8_0", "q4_0")]
        for i, (ratio, (rot, k, v)) in enumerate(zip(ratios, cfgs)):
            en = 1.0 + i
            for l, val in (("eng_Latn", en), ("ukr_Cyrl", en * ratio)):
                rows.append(row(model="qwen2.5-1.5b", rot=rot, K=k, V=v, lang=l, rel=val,
                                lo=val - 0.01, hi=val + 0.01, b=10))
        return rows
    rows = base_rows("qwen2.5-1.5b")
    rows += make([2.0, 2.0, 2.0, 2.0])
    groups, _ = table_groups(write_rows(tmp_path, rows))
    s2, pairs = A.evaluate_s2(groups)
    assert pairs[0]["n_harmful_configs"] == 4
    assert pairs[0]["classification"] == "stable" and s2["verdict"] == "Стабільний"
    assert pairs[0]["MAE_rel"] < 0.01
    assert pairs[0]["m_L_rot_changed"] is False
    rows = base_rows("qwen2.5-1.5b")
    rows += make([1.0, 1.0, 10.0, 10.0])
    groups, _ = table_groups(write_rows(tmp_path, rows, "u.csv"))
    s2b, pairs_b = A.evaluate_s2(groups)
    assert pairs_b[0]["classification"] == "unstable" and s2b["verdict"] == "Нестабільний"
    # descriptive rotation change: on ratios 2, off ratios 3 (same K/V pairs)
    rows = base_rows("qwen2.5-1.5b")
    for rot, ratio in (("on", 2.0), ("off", 3.0)):
        for K, V in (("q4_0", "q4_0"), ("q8_0", "q4_0")):
            for l, val in (("eng_Latn", 1.0), ("ukr_Cyrl", ratio)):
                rows.append(row(model="qwen2.5-1.5b", rot=rot, K=K, V=V, lang=l, rel=val,
                                lo=val - 0.01, hi=val + 0.01, b=10))
    groups_r, _ = table_groups(write_rows(tmp_path, rows, "rot.csv"))
    s2r, pairs_r = A.evaluate_s2(groups_r)
    assert pairs_r[0]["m_L_by_rot"] == {"on": 2.0, "off": 3.0}
    assert pairs_r[0]["m_L_rot_changed"] is True
    assert len(pairs_r[0]["paired_on_off_harmful"]) == 2
    assert s2r["descriptive_rotation"]["n_pairs_m_L_changed_by_rot"] == 1


def test_s2_boundaries_and_shares():
    assert A.s2_class(0.25) == "stable" and A.s2_class(0.250001) == "middle"
    assert A.s2_class(0.5) == "middle" and A.s2_class(0.500001) == "unstable"
    # at least 2/3 stable => stable; at least 1/2 unstable => unstable; otherwise indeterminate
    assert A.s2_verdict(["stable", "stable", "middle"]) == "Стабільний"
    assert A.s2_verdict(["stable", "middle", "middle"]) == "невизначено"
    assert A.s2_verdict(["unstable", "unstable", "middle", "middle"]) == "Нестабільний"
    assert A.s2_verdict(["unstable", "middle", "middle", "middle"]) == "невизначено"


def test_gates_exclude_rows_from_analysis(tmp_path):
    rows = []
    for m in ("qwen2.5-1.5b", "llama-3.2-3b"):
        v2 = "fail" if m == "llama-3.2-3b" else "pass"
        rows += base_rows(m, v2=v2)
        for l, rel, lo, hi in (("eng_Latn", 0.1, 0.05, 0.2), ("ukr_Cyrl", 2.0, 1.5, 2.5)):
            rows.append(row(model=m, rot="on", K="q4_0", V="q4_0", lang=l, rel=rel, lo=lo, hi=hi, b=10, v2=v2))
    p = write_rows(tmp_path, rows)
    groups, info = A.build_groups(A.load_rows(p), weights="Q8_0")
    assert [g["model"] for g in groups] == ["qwen2.5-1.5b"]
    assert info["failed_v2lite"] > 0
    s1, _ = A.evaluate_s1(groups, ["qwen2.5-1.5b", "llama-3.2-3b"], ["ukr_Cyrl"], [0.5, 1.0, 2.0])
    assert s1["verdict"] == "невизначено" and s1["missing_models"] == ["llama-3.2-3b"]


# ------------------------------------------------------------------------------------------------ S3
def _tab_for_model(model, rel_en_on, rel_en_off):
    from kvselect.core import Config
    tab = {}
    for rot, val in (("on", rel_en_on), ("off", rel_en_off)):
        k, v = "q4_0", "q4_0"
        cfg = Config(rot, k, v)
        tab[cfg] = {"eng": row(model=model, rot=rot, K=k, V=v, lang="eng_Latn", rel=val, lo=val - 0.01, hi=val + 0.01),
                    "ukr": row(model=model, rot=rot, K=k, V=v, lang="ukr_Cyrl", rel=val * 2, lo=val * 2 - 0.01,
                               hi=val * 2 + 0.01, R=val, R_lo=val - 0.01, R_hi=val + 0.01)}
    cfg0 = Config("na", "f16", "f16")
    tab[cfg0] = {l: row(model=model, K="f16", V="f16", lang=c, rel=0, lo=0, hi=0, R=0)
                 for l, c in (("eng", "eng_Latn"), ("ukr", "ukr_Cyrl"))}
    return tab


def test_s3_spearman_bootstrap_and_unknown_excluded():
    models = [f"model{i}" for i in range(6)]
    groups = [{"model": m, "weights": "q8_0", "device": "cpu",
               "tab": _tab_for_model(m, 0.5 + i, 0.6 + i), "n_rows": 4}
              for i, m in enumerate(models) if True]
    # x = log(tokens/params) strictly increasing; rel_EN and R_UK increasing -> rho = 1, lo > 0
    cov = {m: {"pretrain_tokens": 1e12 * (i + 1), "params": 1e9, "qk_norm": "yes" if i % 2 else "no"}
           for i, m in enumerate(models)}
    cov["unknown"] = {"pretrain_tokens": None, "params": 1e9, "qk_norm": "no"}
    s3, points = A.evaluate_s3(groups, cov, models=models + ["unknown"], boot=500, seed=0)
    assert s3["verdict"] == "узгоджується з літературою"
    assert points and all(p["model"] != "unknown" for p in points)
    assert s3["by_rot"]["on"]["rel_EN_q4_0_q4_0"]["rho"] == pytest.approx(1.0)
    assert s3["by_rot"]["on"]["rel_EN_q4_0_q4_0"]["lo"] > 0
    assert set(s3["qk_norm_descriptive"]["on"]) == {"yes", "no"}


# ------------------------------------------------------------------------------------------------ S4
def test_s4_table_kappa_fertility_and_one_off(tmp_path):
    rows = []
    for model in ("qwen2.5-1.5b",):
        for lang in ("eng_Latn", "ukr_Cyrl", "jpn_Jpan"):
            rows.append(row(model=model, K="f16", V="f16", lang=lang, n_tokens=1000, n_chars=500, nll_base=3000.0))
            for rot, K, V, rel in (("on", "q8_0", "q4_0", 1.0), ("off", "q8_0", "q4_0", 1.2),
                                   ("on", "q4_0", "q4_0", 3.0), ("off", "q4_0", "q4_0", 4.0)):
                rows.append(row(model=model, rot=rot, K=K, V=V, lang=lang, rel=rel, lo=rel - 0.1, hi=rel + 0.1,
                                n_tokens=1000, n_chars=500, nll_base=3000.0))
    groups, _ = table_groups(write_rows(tmp_path, rows))
    s4, recs = A.evaluate_s4(groups, nll_units="pooled", plot_dir=tmp_path / "figs")
    assert s4["nll_units_detected"]["*"]["detected"] == "pooled"
    jp = [r for r in recs if r["lang"] == "jpn"][0]
    assert jp["one_off"] is True and jp["kappa_L"] == pytest.approx(6.0)
    assert jp["fertility_tokens_per_char"] == pytest.approx(2.0)
    assert s4["n_rows"] == 3 * 4
    assert len(s4["figures"]) == 4 and all(pathlib.Path(f).exists() for f in s4["figures"])
    # per-token mean convention: nll_base=3.0 per token, n_tokens=1000, n_chars=500 -> same kappa 6.0
    rows2 = []
    for model in ("qwen2.5-1.5b",):
        for lang in ("eng_Latn", "ukr_Cyrl", "jpn_Jpan"):
            rows2.append(row(model=model, K="f16", V="f16", lang=lang, n_tokens=1000, n_chars=500,
                             nll_base=3.0, nll=3.0, dnll_char=0.0))
            for rot, K, V, rel in (("on", "q8_0", "q4_0", 1.0), ("off", "q8_0", "q4_0", 1.2),
                                   ("on", "q4_0", "q4_0", 3.0), ("off", "q4_0", "q4_0", 4.0)):
                rows2.append(row(model=model, rot=rot, K=K, V=V, lang=lang, rel=rel, lo=rel - 0.1, hi=rel + 0.1,
                                 n_tokens=1000, n_chars=500, nll_base=3.0, nll=3.0 * (1 + rel / 100.0),
                                 dnll_char=(rel / 100.0 * 3000.0) / 500.0))
    groups2, _ = table_groups(write_rows(tmp_path, rows2, "per_token.csv"))
    s4b, recs_b = A.evaluate_s4(groups2, nll_units="per_token", skip_figure=True)
    assert s4b["nll_units_detected"]["*"]["detected"] == "per_token"
    jp_b = [r for r in recs_b if r["lang"] == "jpn"][0]
    assert jp_b["kappa_L"] == pytest.approx(6.0)
    assert [r["rel"] for r in recs_b] == pytest.approx([r["rel"] for r in recs])  # rel identical
    assert [r["dnll_char"] for r in recs_b] == pytest.approx([r["dnll_char"] for r in recs])
    with pytest.raises(ValueError, match="convention mismatch"):
        A.evaluate_s4(groups2, nll_units="pooled", skip_figure=True)


# ------------------------------------------------------------------------------------------------ A3 gates, A4 S1-V
def test_pass_inherited_and_a3_n_ctx_in_analyze(tmp_path):
    rows = base_rows("qwen2.5-1.5b", v2="pass_inherited")
    for l, rel, lo, hi in (("eng_Latn", 0.1, 0.05, 0.2), ("ukr_Cyrl", 2.0, 1.5, 2.5)):
        rows.append(row(model="qwen2.5-1.5b", rot="on", K="q4_0", V="q4_0", lang=l, rel=rel, lo=lo, hi=hi,
                        b=10, v2="pass_inherited"))
    p = write_rows(tmp_path, rows)
    groups, info = A.build_groups(A.load_rows(p), weights="Q8_0")
    assert len(groups) == 1 and info["n_v2lite_inherited"] == len(rows)
    s4, recs = A.evaluate_s4(groups, nll_units="pooled", skip_figure=True)
    assert any(r["v2lite_inherited"] for r in recs)
    # n_ctx below A1 rejected (qwen2.5-1.5b eng A1 = 256)
    rows2 = base_rows("qwen2.5-1.5b")
    for r in rows2:
        if r["lang"] == "eng_Latn":
            r["n_ctx"] = 128
    rows2.append(row(model="qwen2.5-1.5b", rot="on", K="q4_0", V="q4_0", lang="ukr_Cyrl", rel=0.2, lo=0.1, hi=0.3, b=10))
    groups2, info2 = A.build_groups(A.load_rows(write_rows(tmp_path, rows2, "nctx.csv")), weights="Q8_0")
    assert groups2 == [] or all("eng" not in {l for c in g["tab"].values() for l in c} for g in groups2)
    assert any(r["reason"] == "n_ctx_below_a1" for r in info2["n_ctx_rule"]["rejected"])


def _s1v_flores_rows(model, violation=True):
    rows = base_rows(model)
    if violation:
        specs = [("q4_0", "q4_0", 10, 0.1, 0.05, 0.2, 2.0, 1.5, 2.5),
                 ("q8_0", "q8_0", 60, 0.1, 0.05, 0.2, 0.2, 0.05, 0.3)]
    else:
        specs = [("q4_0", "q4_0", 10, 0.1, 0.05, 0.2, 0.1, 0.05, 0.2),
                 ("q8_0", "q8_0", 60, 0.1, 0.05, 0.2, 0.1, 0.05, 0.2)]
    for K, V, b, ren, renlo, renhi, rl, rllo, rlhi in specs:
        rows.append(row(model=model, rot="on", K=K, V=V, lang="eng_Latn", rel=ren, lo=renlo, hi=renhi, R=0, b=b))
        rows.append(row(model=model, rot="on", K=K, V=V, lang="ukr_Cyrl", rel=rl, lo=rllo, hi=rlhi, R=0, b=b))
    return rows


def _s1v_ntrex_rows(model, uk_lo):
    rows = base_rows(model)
    for K, V, b, en_rel, uk_rel, uk_lo_v, uk_hi in (
            ("q4_0", "q4_0", 10, 0.1, uk_lo + 0.5, uk_lo, uk_lo + 1.0),
            ("q8_0", "q8_0", 60, 0.1, 0.1, 0.05, 0.2)):
        rows.append(row(model=model, rot="on", K=K, V=V, lang="eng_Latn", rel=en_rel, lo=0.05, hi=0.2, R=0, b=b))
        rows.append(row(model=model, rot="on", K=K, V=V, lang="ukr_Cyrl", rel=uk_rel, lo=uk_lo_v, hi=uk_hi, R=0, b=b))
    return rows


def _s1v_groups(tmp_path, ntrex_lo_by_model, flores_violation=True):
    frows = []
    for m in ("qwen2.5-1.5b", "llama-3.2-3b"):
        frows += _s1v_flores_rows(m, flores_violation)
    fg, _ = table_groups(write_rows(tmp_path, frows, "s1v_flores.csv"))
    nrows = []
    for m in ("qwen2.5-1.5b", "llama-3.2-3b"):
        nrows += _s1v_ntrex_rows(m, ntrex_lo_by_model.get(m, 0.1))
    ng, _ = table_groups(write_rows(tmp_path, nrows, "s1v_ntrex.csv"))
    return fg, ng


def test_s1v_meta_has_its_own_n_ctx():
    a1_flores = core.load_a1_n_ctx()
    a1_s1v = core.load_a1_n_ctx(ROOT / "results" / "2026-12-20_e13" / "s1v" / "meta.json")
    assert a1_flores["eurollm-1.7b"]["eng"] == 512 and a1_s1v["eurollm-1.7b"]["eng"] == 256
    assert a1_flores["qwen2.5-1.5b"]["ukr"] == 512 and a1_s1v["qwen2.5-1.5b"]["ukr"] == 768


def test_s1v_config_list_from_flores(tmp_path):
    fg, _ = _s1v_groups(tmp_path, {})
    cfg = A.s1v_configurations(fg, models=["qwen2.5-1.5b", "llama-3.2-3b"], langs=["ukr_Cyrl"], xs=[0.5, 1.0])
    m = cfg["models"]["qwen2.5-1.5b"]
    assert "f16/f16" in m["config_names"]
    assert "q4_0/q4_0 rot-on" in m["config_names"] and "q8_0/q8_0 rot-on" in m["config_names"]
    assert len(m["violation_cells"]) == 2
    assert cfg["n_violation_cells"] == 4


def test_s1v_verdicts_reproduced_not_reproduced_indeterminate_no_violations(tmp_path):
    models = ["qwen2.5-1.5b", "llama-3.2-3b"]
    fg, ng = _s1v_groups(tmp_path, {"qwen2.5-1.5b": 2.5, "llama-3.2-3b": 2.5})
    s, cells = A.evaluate_s1v(fg, ng, models=models, langs=["ukr_Cyrl"], xs=[0.5, 1.0])
    assert s["n_flores_violation_cells"] == 4 and s["n_reproduced"] == 4
    assert s["verdict"] == "відтворено" and s["families_with_reproduction"] == ["llama", "qwen"]
    assert s["descriptive_c_l_upper_le_X"]["share_of_violation_cells"] == pytest.approx(1.0)

    fg2, ng0 = _s1v_groups(tmp_path, {"qwen2.5-1.5b": 0.1, "llama-3.2-3b": 0.1})
    s0, cells0 = A.evaluate_s1v(fg2, ng0, models=models, langs=["ukr_Cyrl"], xs=[0.5, 1.0])
    assert s0["n_reproduced"] == 0 and s0["verdict"] == "не відтворено" and s0["ntrex_en_complete"]

    fg3, ngi = _s1v_groups(tmp_path, {"qwen2.5-1.5b": 2.5, "llama-3.2-3b": 0.1})
    si, _ = A.evaluate_s1v(fg3, ngi, models=models, langs=["ukr_Cyrl"], xs=[0.5, 1.0])
    assert si["n_reproduced"] == 2 and len(si["families_with_reproduction"]) == 1
    assert si["verdict"] == "невизначено"

    fgn, _ = _s1v_groups(tmp_path, {}, flores_violation=False)
    sn, cellsn = A.evaluate_s1v(fgn, ng0, models=models, langs=["ukr_Cyrl"], xs=[0.5, 1.0])
    assert sn["verdict"] == "немає порушень" and sn["has_verdict"] is False
    assert sn["n_flores_violation_cells"] == 0 and cellsn == []


def test_cli_print_s1v_configs(tmp_path):
    import subprocess
    frows = _s1v_flores_rows("qwen2.5-1.5b", True) + _s1v_flores_rows("llama-3.2-3b", True)
    p = write_rows(tmp_path, frows, "cli_s1v.csv")
    out = tmp_path / "cfg.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_e13.py"), "--csv", str(p),
                        "--langs", "ukr_Cyrl", "--x", "0.5", "1.0", "--print-s1v-configs",
                        "--s1v-configs-out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    cfg = json.loads(r.stdout)
    assert out.exists() and cfg["n_violation_cells"] == 4
    assert "f16/f16" in cfg["models"]["qwen2.5-1.5b"]["config_names"]


# ------------------------------------------------------------------------------------------------ T53 Qwen2.5-1.5B
@pytest.fixture(scope="module")
def t53_groups(tmp_path_factory):
    if not T53.exists():
        pytest.skip("T53 table not in this checkout")
    p = tmp_path_factory.mktemp("t53") / "t53_s6.csv"
    write_csv(from_realkv_table(T53, rot="on"), p)
    rows = [r for r in A.load_rows(p) if r["model"] == "qwen2.5-1.5b" and str(r["source"]).endswith("flores32")]
    groups, info = A.build_groups(rows, weights="Q8_0")
    return [g for g in groups if g["model"] == "qwen2.5-1.5b"], info


def test_t53_qwen25_15b_s1_cells_and_s2(t53_groups):
    groups, info = t53_groups
    assert len(groups) == 1 and groups[0]["device"] == "cpu" and groups[0]["weights"] == "q8_0"
    s1, cells = A.evaluate_s1(groups, A.SET_G, ["ukr_Cyrl"], [0.5, 1.0, 2.0])
    by_x = {c["X"]: c for c in cells}
    c05 = by_x[0.5]
    assert c05["c_en_K"] == "q8_0" and c05["c_en_V"] == "q4_0" and c05["c_l_K"] == "q8_0" and c05["c_l_V"] == "q8_0"
    assert c05["rel_L_at_c_en_lo"] == pytest.approx(0.300204, abs=1e-5)
    assert c05["violation"] is False  # rel_L lower bound 0.3002 <= 0.5; the point 0.506 is above but the rule uses the lower bound
    assert c05["bytes_ratio_cL_over_cEN"] == pytest.approx(15232 / 11648, abs=1e-6)
    assert by_x[1.0]["violation"] is False and by_x[2.0]["violation"] is False
    assert s1["verdict"] == "невизначено" and not s1["confirmed"] and s1["missing_models"]
    assert all(m in s1["missing_models"] for m in A.SET_G if m != "qwen2.5-1.5b")
    s2, pairs = A.evaluate_s2(groups)
    assert len(pairs) == 1 and pairs[0]["lang"] == "ukr" and pairs[0]["n_harmful_configs"] == 3
    assert pairs[0]["classification"] == "stable"
    assert pairs[0]["MAE_rel"] == pytest.approx(0.005894, abs=1e-5)
    assert pairs[0]["m_L"] == pytest.approx(1.2951004, abs=1e-5)
    assert s2["verdict"] == "Стабільний"


def test_cli_writes_outputs_on_synthetic_section6_csv(tmp_path):
    import subprocess
    rows = base_rows("qwen2.5-1.5b")
    for l, rel, lo, hi in (("eng_Latn", 0.1, 0.05, 0.2), ("ukr_Cyrl", 2.0, 1.5, 2.5)):
        rows.append(row(model="qwen2.5-1.5b", rot="on", K="q4_0", V="q4_0", lang=l, rel=rel, lo=lo, hi=hi, b=10))
    p = write_rows(tmp_path, rows, "cli.csv")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_e13.py"), "--csv", str(p), "--out", str(out),
                        "--x", "0.5", "--skip-figure"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    j = json.loads((out / "verdict_e13.json").read_text(encoding="utf-8"))
    assert "S1_set_G" in j and "S2" in j and "S3" in j and "S4" in j
    assert (out / "s4_table.csv").exists() and (out / "s2_pairs.csv").exists()


def test_kv_bytes_pair_check_blocks_missing_pair(tmp_path):
    rows = base_rows("qwen2.5-1.5b") + [
        row(model="qwen2.5-1.5b", rot="on", K="q4_0", V="q4_0", lang="eng_Latn", rel=0.1, lo=0.05, hi=0.2)]
    rows += [row(model="qwen2.5-1.5b", rot="on", K="q4_0", V="q4_0", lang="ukr_Cyrl", rel=0.2, lo=0.1, hi=0.3)]
    groups, _ = table_groups(write_rows(tmp_path, rows))
    chk = tmp_path / "kv.csv"
    chk.write_text("K,V,match\nf16,f16,True\n")
    with pytest.raises(SystemExit, match="missing"):
        A.check_kv_bytes_pairs(groups, chk)


def test_s3_prefers_own_e13_row_over_t53_and_c5():
    base = _tab_for_model("m", 0.5, 0.6)
    tab_t53 = {k: {l: dict(r, source="T53:flores32", device="cpu") for l, r in v.items()} for k, v in base.items()}
    tab_c5 = {k: {l: dict(r, source="c5", device="cuda-a100") for l, r in v.items()} for k, v in base.items()}
    tab_t54 = {k: {l: dict(r, source="ggmlbridge B-A6", device="cuda") for l, r in v.items()} for k, v in base.items()}
    groups = [{"model": "m", "weights": "q8_0", "device": "cpu", "tab": tab_t53},
              {"model": "m", "weights": "q8_0", "device": "cuda-a100", "tab": tab_c5},
              {"model": "m", "weights": "q8_0", "device": "cuda", "tab": tab_t54}]
    cov = {"m": {"pretrain_tokens": 1e12, "params": 1e9, "qk_norm": "no"}}
    s3, points = A.evaluate_s3(groups, cov, models=["m"], boot=100)
    assert all(p["source"] == "ggmlbridge B-A6" and p["device"] == "cuda" for p in points)
    assert [c["source"] for c in s3["row_selection"]["m/on"]] == ["ggmlbridge B-A6", "T53:flores32", "c5"]
