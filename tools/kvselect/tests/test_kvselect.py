import csv
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from kvselect import core, online, stats
from kvselect.adapters import from_realkv_table, write_csv

ROOT = pathlib.Path(__file__).resolve().parents[3]
T53 = ROOT / "results" / "2026-12-19_realkv" / "table_realkv.csv"


def row(model="m", k="f16", v="f16", rot="on", lang="en", rel=0.0, lo=None, hi=None, R=0.0, R_hi=None, b=100.0, v1="pass", v2="pass",
        weights="q8_0", device="cpu", source="syn", n_ctx=512, nll_base=3000.0, n_tokens=1000):
    lo = rel if lo is None else lo
    hi = rel if hi is None else hi
    nll = nll_base * (1 + rel / 100.0)
    return dict(source=source, model=model, weights=weights, device=device, rot="na" if (k, v) == ("f16", "f16") else rot, K=k, V=v,
                lang=lang, n_tokens=n_tokens, nll_base=nll_base, nll=nll,
                rel=rel, rel_lo=lo, rel_hi=hi, R=R, R_lo=R, R_hi=R if R_hi is None else R_hi, bytes_per_token=b, v1=v1, v2lite=v2,
                n_ctx=n_ctx)


def write(tmp_path, rows, name="t.csv"):
    p = tmp_path / name
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, core.FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    return p


def synthetic():
    r = [row(b=100.0)]  # f16/f16 base, en
    r += [row(lang="uk", b=100.0)]
    # (K, V, rot): bytes, en hi, uk hi, uk R hi
    spec = [("q8_0", "q8_0", "on", 60, 0.1, 0.4, 0.3), ("q8_0", "q8_0", "off", 60, 0.1, 0.6, 0.5),
            ("q8_0", "q4_0", "on", 50, 0.3, 1.5, 1.2), ("q8_0", "q4_0", "off", 50, 0.3, 1.5, 1.2),
            ("q4_0", "q4_0", "on", 40, 3.0, 4.0, 1.0), ("q4_0", "q4_0", "off", 40, 5.0, 8.0, 3.0)]
    for k, v, rot, b, en, uk, g in spec:
        r.append(row(k=k, v=v, rot=rot, lang="en", rel=en / 2, hi=en, b=b))
        r.append(row(k=k, v=v, rot=rot, lang="uk", rel=uk / 2, hi=uk, R=g / 2, R_hi=g, b=b))
    return r


def tab_of(rows, tmp_path):
    return core.table_for(core.load_rows(write(tmp_path, rows)), "m")


def test_quality_mode_known_answer(tmp_path):
    t = tab_of(synthetic(), tmp_path)
    c = core.choose_quality(t, ["en"], 0.5)
    assert (c.config.K, c.config.V) == ("q8_0", "q4_0") and c.bytes_per_token == 50 and c.worst_hi == 0.3
    # the smaller q4_0/q4_0 is infeasible for en at X = 0.5; at X = 3 it is feasible for en only with rot on (hi 3.0 <= 3)
    c = core.choose_quality(t, ["en"], 3.0)
    assert (c.config.K, c.config.V, c.config.rot) == ("q4_0", "q4_0", "on")
    # Ukrainian needs more memory than English at X = 0.5 (q8_0/q8_0 on: hi 0.4 passes, q8_0/q4_0 hi 1.5 does not)
    c = core.choose_quality(t, ["uk"], 0.5)
    assert (c.config.K, c.config.V, c.config.rot) == ("q8_0", "q8_0", "on") and c.bytes_per_token == 60
    # a set of languages is the intersection
    assert core.choose_quality(t, ["en", "uk"], 0.5).config == core.Config("on", "q8_0", "q8_0")


def test_tie_prefers_lower_worst_bound_then_rot_on(tmp_path):
    rows = [row(), row(k="q8_0", v="q8_0", rot="off", hi=0.2, b=60), row(k="q8_0", v="q8_0", rot="on", hi=0.2, b=60),
            row(k="q8_0", v="q4_0", rot="on", hi=0.3, b=60), row(k="q5_1", v="q5_1", rot="on", hi=0.1, b=60)]
    c = core.choose_quality(tab_of(rows, tmp_path), ["en"], 1.0)
    assert (c.config.K, c.config.V) == ("q5_1", "q5_1")  # equal bytes: smaller worst upper bound wins
    rows = rows[:3]
    c = core.choose_quality(tab_of(rows, tmp_path), ["en"], 1.0)
    assert c.config.rot == "on"  # equal bytes and bound: rot on


def test_fallback_and_missing_language(tmp_path):
    t = tab_of(synthetic(), tmp_path)
    c = core.choose_quality(t, ["uk"], 0.1)
    assert c.fallback and c.config == core.Config("na", "f16", "f16") and c.bytes_per_token == 100
    # a configuration without a row for a requested language is not eligible
    rows = synthetic() + [row(k="q5_1", v="q5_1", rot="on", lang="en", hi=0.0, b=1.0)]
    assert core.choose_quality(tab_of(rows, tmp_path), ["en", "uk"], 0.5).bytes_per_token == 60


def test_memory_mode(tmp_path):
    t = tab_of(synthetic(), tmp_path)
    c = core.choose_memory(t, ["en", "uk"], 55)  # fits: q8_0/q4_0 (50), q4_0/q4_0 (40)
    assert c.config.K == "q8_0" and c.config.V == "q4_0" and c.worst_hi == 1.5
    c = core.choose_memory(t, ["en", "uk"], 45)  # only q4_0/q4_0 (on 4.0, off 8.0): on wins
    assert c.config == core.Config("on", "q4_0", "q4_0") and c.worst_hi == 4.0
    c = core.choose_memory(t, ["en"], 10)  # nothing fits the budget: flagged fallback
    assert c.fallback and c.violates_budget


def test_gap_mode(tmp_path):
    t = tab_of(synthetic(), tmp_path)
    assert core.choose_quality(t, ["en", "uk"], 2.0).config.K == "q8_0" and core.choose_quality(t, ["en", "uk"], 2.0).config.V == "q4_0"
    c = core.choose_quality(t, ["en", "uk"], 2.0, gap_y=0.4)  # q8_0/q4_0 has R_hi 1.2 > 0.4; q8_0/q8_0 on has 0.3 <= 0.4
    assert c.config == core.Config("on", "q8_0", "q8_0")
    assert core.choose_quality(t, ["en", "uk"], 2.0, gap_y=0.1).fallback


def test_gates_exclude_rows(tmp_path):
    rows = synthetic()
    bad = [r for r in rows if (r["K"], r["V"], r["rot"]) == ("q8_0", "q4_0", "on")]
    for r in bad:
        r["v2lite"] = "fail"
    t = tab_of(rows, tmp_path)
    assert core.Config("on", "q8_0", "q4_0") not in t
    for r in bad:
        r["v2lite"], r["v1"] = "pass", "fail"
    assert core.Config("on", "q8_0", "q4_0") not in tab_of(rows, tmp_path)
    for r in bad:
        r["v1"], r["v2lite"] = "pass", "na"
    assert core.Config("on", "q8_0", "q4_0") not in tab_of(rows, tmp_path)
    p = write(tmp_path, rows, "na.csv")
    assert core.Config("on", "q8_0", "q4_0") in core.table_for(core.load_rows(p), "m", allow_na_v2lite=True)


def test_cross_device_and_duplicates_are_errors(tmp_path):
    rows = synthetic() + [row(device="t4", k="q5_1", v="q5_1", hi=0.1, b=60)]
    with pytest.raises(ValueError, match="several"):
        core.table_for(core.load_rows(write(tmp_path, rows)), "m")
    assert core.table_for(core.load_rows(write(tmp_path, rows, "b.csv")), "m", device="cpu")
    with pytest.raises(ValueError, match="duplicate"):
        core.table_for(core.load_rows(write(tmp_path, synthetic() + synthetic()[:1], "c.csv")), "m")


def test_pareto(tmp_path):
    t = tab_of(synthetic(), tmp_path)
    fr = core.pareto(t, ["en", "uk"])
    pts = [(p["bytes_per_token"], p["worst_upper_bound"]) for p in fr]
    assert pts == [(40, 4.0), (50, 1.5), (60, 0.4), (100, 0.0)]
    assert all(a[0] < b[0] and a[1] > b[1] for a, b in zip(pts, pts[1:]))


def test_flags():
    f = core.Config("off", "q8_0", "q4_0").flags()
    assert f["args"] == ["-ctk", "q8_0", "-ctv", "q4_0", "-fa", "on"] and f["env"] == {"LLAMA_ATTN_ROT_DISABLE": "1"}
    assert core.Config("on", "q8_0", "q4_0").flags()["env"] == {} and core.Config("na", "f16", "f16").flags()["env"] == {}


# ---- T53: Qwen2.5-1.5B, Q8_0 weights, CPU, rotation on (rows of the committed table, flores32 EN/UK) -------------------------------
# Hand calculation from the upper bounds of the committed rows (percent), K/V: bytes | rel_hi EN | rel_hi UK | R_hi UK
#   f16/f16     28672 | 0      | 0      | 0
#   q8_0/q8_0   15232 | 0.134  | 0.401  | 0.411
#   f16/q4_0    18368 | 0.098  | 0.388  | 0.413
#   q8_0/q4_0   11648 | 0.285  | 0.717  | 0.660
#   q4_0/q4_0    8064 | 147.5  | 185.2  | 49.3     (K at 4.5 bits collapses: every q4_0-K row is > 129 %)
#   q4_0/f16    18368 | 146.6  | 185.5  | 50.3
#   q4_0/q8_0   11648 | 146.4  | 185.6  | 50.8
# X = 0.5, EN only : feasible f16/f16, q8_0/q8_0, f16/q4_0, q8_0/q4_0 -> least bytes q8_0/q4_0 (11648)
# X = 0.5, UK only : q8_0/q4_0 has 0.717 > 0.5; feasible q8_0/q8_0 (0.401), f16/q4_0 (0.388) -> q8_0/q8_0 (15232)
# X = 0.5, EN+UK   : q8_0/q8_0 (15232);  X = 1 and X = 2, EN+UK: q8_0/q4_0 (11648);  X = 0.25 UK: nothing -> f16/f16
# memory B = 12000 B/token, EN+UK: fits q4_0/q4_0, q4_0/q8_0, q8_0/q4_0; least worst upper bound -> q8_0/q4_0 (0.717)
# gap mode X = 2, Y = 0.5: q8_0/q4_0 has R_hi 0.660 > 0.5, q8_0/q8_0 0.411 ok -> q8_0/q8_0 ; Y = 0.4: none -> f16/f16
@pytest.fixture(scope="module")
def t53(tmp_path_factory):
    if not T53.exists():
        pytest.skip("T53 table not in this checkout")
    p = tmp_path_factory.mktemp("t53") / "t53_s6.csv"
    write_csv(from_realkv_table(T53, rot="on"), p)
    rows = [r for r in core.load_rows(p) if r["source"].endswith("flores32")]
    return core.table_for(rows, "qwen2.5-1.5b", weights="q8_0", device="cpu")


def test_t53_rows_match_hand_calculation(t53):
    by = {(c.K, c.V): t53[c] for c in t53}
    assert by[("f16", "f16")]["eng"]["bytes_per_token"] == 28672
    assert by[("q8_0", "q8_0")]["ukr"]["bytes_per_token"] == 15232
    assert by[("q8_0", "q4_0")]["ukr"]["rel_hi"] == pytest.approx(0.717, abs=5e-4)
    assert by[("q8_0", "q4_0")]["eng"]["rel_hi"] == pytest.approx(0.285, abs=5e-4)
    assert by[("q8_0", "q8_0")]["ukr"]["R_hi"] == pytest.approx(0.411, abs=5e-4)
    assert len(t53) == 7


@pytest.mark.parametrize("langs,x,expect,nbytes", [(["en"], 0.5, ("q8_0", "q4_0"), 11648), (["uk"], 0.5, ("q8_0", "q8_0"), 15232),
                                                   (["en", "uk"], 0.5, ("q8_0", "q8_0"), 15232), (["en", "uk"], 1.0, ("q8_0", "q4_0"), 11648),
                                                   (["en", "uk"], 2.0, ("q8_0", "q4_0"), 11648)])
def test_t53_selection_matches_hand_calculation(t53, langs, x, expect, nbytes):
    c = core.choose_quality(t53, langs, x)
    assert (c.config.K, c.config.V) == expect and c.bytes_per_token == nbytes and c.config.rot == "on" and not c.fallback


def test_t53_fallback_memory_gap(t53):
    assert core.choose_quality(t53, ["uk"], 0.25).fallback
    c = core.choose_memory(t53, ["en", "uk"], 12000)
    assert (c.config.K, c.config.V) == ("q8_0", "q4_0")
    assert core.choose_memory(t53, ["en", "uk"], 5000).violates_budget
    assert (core.choose_quality(t53, ["en", "uk"], 2.0, 0.5).config.K, core.choose_quality(t53, ["en", "uk"], 2.0, 0.5).config.V) == ("q8_0", "q8_0")
    assert core.choose_quality(t53, ["en", "uk"], 2.0, 0.4).fallback


# ---- statistics (same convention as T53) --------------------------------------------------------------------------
def test_stats_against_direct_computation():
    rng = np.random.default_rng(5)
    base = rng.uniform(50, 150, 32)
    nll = base * (1 + 0.01) + rng.normal(0, 0.2, 32)
    idx = stats.boot_idx(32)
    pt, lo, hi = stats.rel_stats(base, nll, idx)
    assert pt == pytest.approx(100 * (nll.sum() - base.sum()) / base.sum())
    ref = np.array([100 * (nll[i].sum() - base[i].sum()) / base[i].sum() for i in idx[:200]])
    assert np.allclose(stats.rel_boot(base, nll, idx)[:200], ref)
    assert lo < pt < hi
    assert idx.shape == (10000, 32) and (stats.boot_idx(32) == idx).all()  # seed 0, reproducible


def test_gap_is_difference_with_shared_indices():
    rng = np.random.default_rng(1)
    b1, b2 = rng.uniform(50, 150, 16), rng.uniform(50, 150, 16)
    n1, n2 = b1 * 1.03, b2 * 1.01
    idx = stats.boot_idx(16)
    pt, lo, hi = stats.gap_stats(b1, n1, b2, n2, idx)
    assert pt == pytest.approx(2.0, abs=1e-9) and lo == pytest.approx(2.0, abs=1e-9) and hi == pytest.approx(2.0, abs=1e-9)  # no noise: exact 3 % - 1 %


# ---- bytes formula --------------------------------------------------------------------------------------------------
def test_bytes_formula_matches_t53_column():
    n_layer, n_kv, hd = 28, 2, 128  # Qwen2.5-1.5B config.json
    f = lambda k, v: n_layer * n_kv * hd * (online.BITS[k] + online.BITS[v]) / 8
    assert f("f16", "f16") == 28672 and f("q8_0", "q8_0") == 15232 and f("q4_0", "q4_0") == 8064 and f("q4_0", "f16") == 18368


# ---- online mode with a fake scorer ----------------------------------------------------------------------------------
class FakeProc:
    def __init__(self, rc=0, err=""):
        self.returncode, self.stderr = rc, err


def fake_run_factory(out_log, rot_breaks=False):
    def run(cmd, env):
        a = dict(zip(cmd[1::2], cmd[2::2]))
        k, v = a["--kv"].split("/")
        out = pathlib.Path(a["--out"])
        out.mkdir(parents=True, exist_ok=True)
        damage = {"f16": 0.0, "q8_0": 0.001, "q5_1": 0.003, "q4_0": 0.02}
        off = env.get("LLAMA_ATTN_ROT_DISABLE") == "1"
        for i, c in enumerate(cmd):
            if c == "--ids":
                lang, _ = cmd[i + 1].split("=")
                rng = np.random.default_rng(abs(hash(lang)) % 1000)
                base = rng.uniform(80, 120, 8)
                scale = 1 + damage[k] + damage[v] + (0.05 * damage[k] if off else 0.0) * (3 if lang == "uk" else 1)
                with open(out / f"{k}_{v}_{lang}.txt", "w") as f:
                    f.write(f"# model=m kv={k}_{v} lang={lang} windows=8 type_k={k} type_v={v}\n")
                    for w in range(8):
                        f.write(f"w {w} 100 {base[w] * scale:.9f}\nlp 0\n")
        err = "llama_kv_cache: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\nllama_kv_cache: n_rot_k = 0\n" if off else "n_rot_k = 128\n"
        if rot_breaks and off:
            err = "n_rot_k = 128\n"
        out_log.append((k, v, off))
        return FakeProc(0, err)
    return run


def test_online_pipeline_and_selection(tmp_path):
    log = []
    p_en, p_uk = tmp_path / "en.ids", tmp_path / "uk.ids"
    p_en.write_text("\n".join("1 2 3 4 5 6 7 8 9 10" for _ in range(8)) + "\n")
    p_uk.write_text("\n".join("1 2 3 4 5 6 7 8 9 10" for _ in range(8)) + "\n")
    ids = {"en": str(p_en), "uk": str(p_uk)}
    chars = {"en": [300] * 8, "uk": [320] * 8}
    cfgs = online.grid("C")
    assert len(cfgs) == 11 and len(online.grid("G")) == 31
    rows = online.run_online("scorer", "m.gguf", "m", ["en", "uk"], ids, chars, "C", tmp_path / "o", 28, 2, 128, run=fake_run_factory(log))
    assert len(rows) == 22 and (tmp_path / "o" / "rows.csv").exists()
    assert sum(off for _, _, off in log) == 5 and len(log) == 11  # five rot-off runs
    t = core.table_for(core.load_rows(tmp_path / "o" / "rows.csv"), "m")
    assert len(t) == 11
    c = core.choose_quality(t, ["en", "uk"], 5.0)
    assert c.bytes_per_token <= 28672 and not c.fallback
    base_rows = [r for r in rows if r["K"] == "f16" and r["V"] == "f16"]
    assert all(r["rel"] == 0 and r["rot"] == "na" for r in base_rows)
    assert all(r["n_ctx"] == 256 for r in rows)  # 10 tokens -> smallest multiple of 256


def test_online_groups_languages_by_n_ctx(tmp_path):
    log = []
    p_en, p_uk = tmp_path / "en.ids", tmp_path / "uk.ids"
    p_en.write_text("\n".join("1 " * 10 for _ in range(8)) + "\n")
    p_uk.write_text("\n".join("1 " * 300 for _ in range(8)) + "\n")
    ids = {"en": str(p_en), "uk": str(p_uk)}
    chars = {"en": [300] * 8, "uk": [320] * 8}
    rows = online.run_online("scorer", "m.gguf", "m", ["en", "uk"], ids, chars, "C", tmp_path / "o", 28, 2, 128,
                             run=fake_run_factory(log))
    assert online.ids_n_ctx(p_en) == 256 and online.ids_n_ctx(p_uk) == 512
    assert len(rows) == 22 and len(log) == 22  # 11 configurations x 2 context buckets (A1: n_ctx per (model, language))
    by = {(r["lang"], r["rot"], r["K"], r["V"]): r for r in rows}
    assert {r["n_ctx"] for r in rows if r["lang"] == "en"} == {256}
    assert {r["n_ctx"] for r in rows if r["lang"] == "uk"} == {512}


def test_rot_off_run_is_checked_against_its_log(tmp_path):
    p = tmp_path / "en.ids"
    p.write_text("\n".join("1 2 3 4 5 6 7 8 9 10" for _ in range(8)) + "\n")
    with pytest.raises(RuntimeError, match="rotation"):
        online.run_online("scorer", "m.gguf", "m", ["en"], {"en": str(p)}, {"en": [1] * 8}, "C", tmp_path / "o", 28, 2, 128,
                          run=fake_run_factory([], rot_breaks=True))


def test_legacy_survey_adapter_detects_rot_off_and_strips_backend_suffix(tmp_path):
    cols = ["corpus", "language", "model", "engine", "commit", "backend", "wtype", "threads", "v2_status", "type_k", "type_v",
            "kv_bytes_per_token", "windows", "scored_tokens_en", "scored_tokens_l", "rel_en_pp", "rel_en_pp_lo", "rel_en_pp_hi",
            "rel_l_pp", "rel_l_pp_lo", "rel_l_pp_hi", "R_pp", "R_pp_lo", "R_pp_hi"]
    rows = [dict(corpus="flores32", language="uk", model="m", engine="llama.cpp", commit="7b923e60a", backend="cuda-norot",
                 wtype="q8_0", threads="2", v2_status="passed", type_k="q8_0", type_v="q4_0", kv_bytes_per_token="100", windows="32",
                 scored_tokens_en="5000", scored_tokens_l="9000", rel_en_pp="0.1", rel_en_pp_lo="0.0", rel_en_pp_hi="0.2",
                 rel_l_pp="0.5", rel_l_pp_lo="0.3", rel_l_pp_hi="0.7", R_pp="0.4", R_pp_lo="0.2", R_pp_hi="0.6")]
    p = tmp_path / "legacy.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    out = from_realkv_table(p, rot="auto", source="survey")
    assert len(out) == 2 and out[0]["source"] == "survey:flores32"
    cfg = [r for r in out if r["lang"] == "uk"][0]
    assert cfg["rot"] == "off" and cfg["device"] == "cuda" and cfg["weights"] == "q8_0"
    assert out[0]["lang"] == "en" and out[0]["rot"] == "off"


def test_section6_csv_with_n_ctx_and_full_language_codes(tmp_path):
    rows = synthetic()
    for r in rows:
        r["lang"] = "eng_Latn" if r["lang"] == "en" else "ukr_Cyrl"
        r["n_ctx"] = 256 if r["lang"] == "eng_Latn" else 512
    p = write(tmp_path, rows, "s6.csv")
    loaded = core.load_rows(p)
    assert {"eng", "ukr"} <= {r["lang"] for r in loaded}
    assert all(r["n_ctx"] in (256.0, 512.0) for r in loaded)
    t = core.table_for(loaded, "m")
    c = core.choose_quality(t, ["eng_Latn"], 0.5)
    assert c.config.K == "q8_0" and c.n_ctx == {"eng": 256}


def test_cli_offline_runs(tmp_path):
    p = write(tmp_path, synthetic())
    r = subprocess.run([sys.executable, "-m", "kvselect", "offline", "--csv", str(p), "--model", "m", "--langs", "en,uk", "--x", "0.5",
                        "--budget", "55", "--json"], cwd=pathlib.Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import json
    out = json.loads(r.stdout)
    assert out["choices"]["quality X=0.5%"]["K"] == "q8_0" and "-ctk q8_0" in out["choices"]["quality X=0.5%"]["command"]


def test_pass_inherited_is_equivalent_to_pass_and_marked(tmp_path):
    rows = synthetic()
    for r in rows:
        if (r["K"], r["V"], r["rot"]) == ("q8_0", "q8_0", "on"):
            r["v2lite"] = "pass_inherited"
    tab = tab_of(rows, tmp_path)
    c = core.choose_quality(tab, ["en", "uk"], 0.5)
    assert (c.config.K, c.config.V, c.config.rot) == ("q8_0", "q8_0", "on")
    assert c.v2lite_inherited and c.as_dict()["v2lite_inherited"] is True
    assert c.as_dict()["v2lite"] == ["pass_inherited"]


def test_n_ctx_rule_a1_and_equivalence_check(tmp_path):
    a1 = {"qwen2.5-1.5b": {"eng": 256, "ukr": 512}}
    rows = [row(model="qwen2.5-1.5b", k="f16", v="f16", lang="eng", n_ctx=128),
            row(model="qwen2.5-1.5b", k="f16", v="f16", lang="ukr", n_ctx=512)]
    keep, rep = core.n_ctx_rule(core.load_rows(write(tmp_path, rows, "below.csv")), a1)
    assert {r["lang"] for r in keep} == {"ukr"}
    assert rep["rejected"][0]["reason"] == "n_ctx_below_a1"
    # two n_ctx on f16/f16 EN with pooled NLL ratio outside [0.9999, 1.0001] -> other n_ctx rows rejected
    rows = [row(model="qwen2.5-1.5b", k="f16", v="f16", lang="eng", n_ctx=256, nll_base=3000.0),
            row(model="qwen2.5-1.5b", k="f16", v="f16", lang="eng", n_ctx=512, nll_base=3300.0),
            row(model="qwen2.5-1.5b", k="q8_0", v="q8_0", rot="on", lang="ukr", n_ctx=512, b=60),
            row(model="qwen2.5-1.5b", k="q8_0", v="q8_0", rot="on", lang="eng", n_ctx=256, b=60)]
    loaded = core.load_rows(write(tmp_path, rows, "fail.csv"))
    keep, rep = core.n_ctx_rule(loaded, a1)
    assert rep["checks"][0]["status"] == "fail"
    assert all(int(r["n_ctx"]) == 256 for r in keep if r["lang"] == "eng")
    assert any(x["reason"] == "n_ctx_check_failed_recompute_per_a1" for x in rep["rejected"])
    # passing ratio keeps all rows >= A1
    rows[1]["nll_base"] = 3000.15
    keep, rep = core.n_ctx_rule(core.load_rows(write(tmp_path, rows, "pass.csv")), a1)
    assert rep["checks"][0]["status"] == "pass" and len(keep) == 4
