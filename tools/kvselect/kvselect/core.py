"""Offline selection of the KV-cache configuration (PLAN sections 6, 7 and 9a).

Table = CSV of section 6, one row per (model, weights, device, rot, K, V, language). `rel`, `rel_lo`, `rel_hi`, `R*` are in
percent / percentage points. Selection works inside one (model, weights, device); rows of another device are never mixed
(PLAN section 11).

Gates: only rows with `v1` and `v2lite` equal to pass are used (PLAN section 11); `allow_na_v2lite` lets a row with
v2lite = "na" through (a model that has no HF reference), and is off by default.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
from dataclasses import dataclass

PASS = {"pass", "passed", "true", "1", "yes", "ok"}
# Amendment A3 item 2: inherited V2-lite is equivalent to pass for gates and is marked in tables.
PASS_INHERITED = "pass_inherited"
BASE = ("f16", "f16")
DEFAULT_A1_META = pathlib.Path(__file__).resolve().parents[3] / "results" / "2026-12-20_e13" / "ids_meta.json"
FIELDS = ["source", "model", "hf_repo", "hf_revision", "weights", "device", "engine_commit", "rot", "K", "V", "lang", "n_windows",
          "n_tokens", "n_chars", "nll_base", "nll", "rel", "rel_lo", "rel_hi", "dnll_char", "dnll_char_lo", "dnll_char_hi", "R",
          "R_lo", "R_hi", "bytes_per_token", "v1", "v2lite", "n_ctx"]
NUM = {"n_windows", "n_tokens", "n_chars", "nll_base", "nll", "rel", "rel_lo", "rel_hi", "dnll_char", "dnll_char_lo", "dnll_char_hi",
       "R", "R_lo", "R_hi", "bytes_per_token", "n_ctx"}


def short_lang(code: str) -> str:
    """eng_Latn -> eng, en -> en. Languages are matched by their first token, case-insensitively."""
    return code.split("_")[0].lower()


LANG_ALIAS = {"en": "eng", "de": "deu", "uk": "ukr", "bg": "bul", "pl": "pol", "cs": "ces", "tr": "tur", "el": "ell", "fr": "fra",
              "kk": "kaz", "fi": "fin", "ka": "kat", "ar": "arb", "hi": "hin", "zh": "zho", "ja": "jpn"}


def norm_lang(code: str) -> str:
    s = short_lang(code)
    return LANG_ALIAS.get(s, s)


def load_rows(paths) -> list[dict]:
    rows = []
    for p in ([paths] if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__") else paths):
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in NUM:
                    v = r.get(k, "")
                    r[k] = float(v) if v not in ("", None, "nan", "NaN", "na") else math.nan
                r["lang"] = norm_lang(r["lang"])
                r["rot"] = (r.get("rot") or "na").lower()
                rows.append(r)
    return rows


def is_pass(v) -> bool:
    s = str(v).strip().lower()
    return s in PASS or s == PASS_INHERITED


def is_inherited_v2lite(v) -> bool:
    return str(v).strip().lower() == PASS_INHERITED


def load_a1_n_ctx(path=None) -> dict[str, dict[str, int]]:
    """A1 required n_ctx per (model, language): ids_meta.json models.<slug>.n_ctx[full_code] -> short code."""
    p = pathlib.Path(path) if path is not None else DEFAULT_A1_META
    if not p.exists():
        return {}
    meta = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for slug, m in (meta.get("models") or {}).items():
        out[slug] = {norm_lang(code): int(v) for code, v in (m.get("n_ctx") or {}).items()}
    return out


def _finite_num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _is_legacy_source(source) -> bool:
    s = str(source or "").lower()
    return any(tag in s for tag in ("t53", "survey", "c5", "realkv", "legacy"))


def n_ctx_rule(rows, a1: dict | None):
    """A3 item 1 n_ctx rule.

    A row is accepted if n_ctx >= the A1 value for that (model, language). On the same model and device
    (and weights) f16/f16 EN rows at two different n_ctx must have a pooled-NLL ratio in [0.9999, 1.0001];
    if that check fails, rows of that model/device with n_ctx other than the A1 value are rejected until
    recomputed per A1. Legacy T53/survey/C5 rows carry no n_ctx column and are accepted as legacy (recorded).
    """
    rows = list(rows)
    report = {"enabled": bool(a1), "checks": [], "rejected": [], "accepted_missing_n_ctx_legacy": 0,
              "unchecked_models": []}
    if not a1:
        return rows, report

    # Check f16/f16 EN pooled NLL at different n_ctx for every (model, weights, device).
    by_key: dict[tuple, dict[int, dict]] = {}
    for r in rows:
        if norm_lang(str(r.get("lang", ""))) != "eng":
            continue
        if str(r.get("K", "")).lower() != "f16" or str(r.get("V", "")).lower() != "f16":
            continue
        nc = _finite_num(r.get("n_ctx"))
        if nc is None or nc <= 0:
            continue
        key = (str(r.get("model", "")), str(r.get("weights", "")).lower(), str(r.get("device", "")).lower())
        by_key.setdefault(key, {}).setdefault(int(round(nc)), r)
    check_status = {}
    for key, per_ctx in sorted(by_key.items()):
        vals = sorted(per_ctx)
        if len(vals) < 2:
            check_status[key] = "not_applicable"
            continue
        pairs = []
        ok = True
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                a, b = per_ctx[vals[i]], per_ctx[vals[j]]
                na = _finite_num(a.get("nll_base"))
                nb = _finite_num(b.get("nll_base"))
                if na is None or nb is None:
                    na, nb = _finite_num(a.get("nll")), _finite_num(b.get("nll"))
                if na is None or nb is None or nb == 0:
                    pairs.append({"n_ctx_a": vals[i], "n_ctx_b": vals[j], "ratio": None, "ok": False})
                    ok = False
                    continue
                ratio = na / nb
                in_range = 0.9999 <= ratio <= 1.0001
                ok = ok and in_range
                pairs.append({"n_ctx_a": vals[i], "n_ctx_b": vals[j], "ratio": ratio, "ok": bool(in_range)})
        check_status[key] = "pass" if ok else "fail"
        report["checks"].append({"model": key[0], "weights": key[1], "device": key[2],
                                 "n_ctx_values": vals, "pairs": pairs, "status": check_status[key],
                                 "tolerance": [0.9999, 1.0001]})

    keep = []
    unchecked_models = set()
    for r in rows:
        model, lang = str(r.get("model", "")), norm_lang(str(r.get("lang", "")))
        req = (a1.get(model) or {}).get(lang)
        if req is None:
            if model not in a1:
                unchecked_models.add(model)
            keep.append(r)
            continue
        nc = _finite_num(r.get("n_ctx"))
        if nc is None or nc <= 0:
            if _is_legacy_source(r.get("source")):
                report["accepted_missing_n_ctx_legacy"] += 1
                keep.append(r)
            else:
                report["rejected"].append({"model": model, "lang": lang, "weights": r.get("weights"),
                                           "device": r.get("device"), "rot": r.get("rot"), "K": r.get("K"),
                                           "V": r.get("V"), "n_ctx": r.get("n_ctx"), "required_a1": req,
                                           "reason": "missing_n_ctx"})
            continue
        nc = int(round(nc))
        if nc < req:
            report["rejected"].append({"model": model, "lang": lang, "weights": r.get("weights"),
                                       "device": r.get("device"), "rot": r.get("rot"), "K": r.get("K"),
                                       "V": r.get("V"), "n_ctx": nc, "required_a1": req,
                                       "reason": "n_ctx_below_a1"})
            continue
        key = (model, str(r.get("weights", "")).lower(), str(r.get("device", "")).lower())
        if nc > req and check_status.get(key) == "fail":
            report["rejected"].append({"model": model, "lang": lang, "weights": r.get("weights"),
                                       "device": r.get("device"), "rot": r.get("rot"), "K": r.get("K"),
                                       "V": r.get("V"), "n_ctx": nc, "required_a1": req,
                                       "reason": "n_ctx_check_failed_recompute_per_a1"})
            continue
        keep.append(r)
    report["unchecked_models"] = sorted(unchecked_models)
    return keep, report


def gated(rows, allow_na_v2lite: bool = False, a1: dict | None = None, n_ctx_report: dict | None = None):
    keep = []
    for r in rows:
        v2 = r.get("v2lite", "")
        if is_pass(r.get("v1")) and (is_pass(v2) or (allow_na_v2lite and str(v2).strip().lower() == "na")):
            keep.append(r)
    if a1:
        keep, report = n_ctx_rule(keep, a1)
        if n_ctx_report is not None:
            n_ctx_report.update(report)
    return keep


@dataclass(frozen=True)
class Config:
    rot: str  # on / off / na (f16/f16)
    K: str
    V: str

    @property
    def name(self) -> str:
        return f"{self.K}/{self.V}" + ("" if self.rot == "na" else f" rot-{self.rot}")

    def flags(self) -> dict:
        """llama.cpp flags: -ctk/-ctv, -fa on, and the environment of rot-off."""
        env = {"LLAMA_ATTN_ROT_DISABLE": "1"} if self.rot == "off" else {}
        return {"args": ["-ctk", self.K, "-ctv", self.V, "-fa", "on"], "env": env,
                "command": ((" ".join(f"{k}={v}" for k, v in env.items()) + " ") if env else "") + f"-ctk {self.K} -ctv {self.V} -fa on"}


def _rot_pref(rot: str) -> int:
    return 1 if rot == "off" else 0  # on and na (not rotation-dependent) before off


def table_for(rows, model: str, weights: str | None = None, device: str | None = None, source: str | None = None,
              allow_na_v2lite: bool = False, a1: dict | None = None, n_ctx_report: dict | None = None):
    """Rows of one (model, weights, device[, source]) after the gates -> {Config: {lang: row}}. Duplicate (config, lang) is an error."""
    sel = [r for r in gated(rows, allow_na_v2lite, a1=a1, n_ctx_report=n_ctx_report)
           if r["model"] == model and (weights is None or r["weights"].lower() == weights.lower())
           and (device is None or r["device"].lower() == device.lower()) and (source is None or r["source"] == source)]
    keys = {(r["weights"], r["device"]) for r in sel}
    if len(keys) > 1:
        raise ValueError(f"{model}: rows of several (weights, device) {sorted(keys)}; pick one (PLAN section 11: no cross-device verdicts)")
    out: dict[Config, dict[str, dict]] = {}
    for r in sel:
        c = Config(r["rot"], r["K"].lower(), r["V"].lower())
        if r["lang"] in out.setdefault(c, {}):
            raise ValueError(f"duplicate row {model} {c.name} {r['lang']} (several sources? give source=)")
        out[c][r["lang"]] = r
    return out


@dataclass
class Choice:
    config: Config
    bytes_per_token: float
    worst_hi: float
    fallback: bool = False
    violates_budget: bool = False
    note: str = ""
    n_ctx: dict | None = None
    v2lite_inherited: bool = False
    v2lite_values: tuple = ()

    def as_dict(self) -> dict:
        out = {"config": self.config.name, "K": self.config.K, "V": self.config.V, "rot": self.config.rot,
               "bytes_per_token": self.bytes_per_token, "worst_upper_bound": self.worst_hi, "fallback": self.fallback,
               "violates_budget": self.violates_budget, "note": self.note, **self.config.flags()}
        if self.n_ctx is not None:
            out["n_ctx_by_lang"] = self.n_ctx
        if self.v2lite_values:
            out["v2lite"] = list(self.v2lite_values)
            out["v2lite_inherited"] = self.v2lite_inherited
        return out


def _bytes(tab, c) -> float:
    return next(iter(tab[c].values()))["bytes_per_token"]


def _v2lite_marks(tab, c, langs):
    vals = []
    for l in langs:
        r = tab.get(c, {}).get(l)
        if r is not None:
            vals.append(str(r.get("v2lite", "")).strip().lower())
    uniq = tuple(sorted(set(vals)))
    return any(is_inherited_v2lite(v) for v in vals), uniq


def _worst_hi(tab, c, langs) -> float:
    return max(tab[c][l]["rel_hi"] for l in langs)


def _eligible(tab, langs):
    """Configurations that have a finite rel_hi for every requested language."""
    return [c for c in tab if all(l in tab[c] and not math.isnan(tab[c][l]["rel_hi"]) for l in langs)]


def _is_base(c: Config) -> bool:
    return c.rot == "na" and c.K == BASE[0] and c.V == BASE[1]


def _n_ctx_map(tab, c, langs):
    out = {}
    for l in langs:
        r = tab.get(c, {}).get(l)
        if r is None:
            continue
        v = r.get("n_ctx")
        try:
            f = float(v)
            out[l] = int(f) if math.isfinite(f) and f > 0 else None
        except (TypeError, ValueError):
            out[l] = None
    return out


def _fallback(tab, langs, why) -> Choice:
    c = Config("na", *BASE)
    if c not in tab:
        raise ValueError("no f16/f16 base row in the table")
    inherited, values = _v2lite_marks(tab, c, langs)
    return Choice(c, _bytes(tab, c), 0.0, fallback=True, note=why, n_ctx=_n_ctx_map(tab, c, langs),
                  v2lite_inherited=inherited, v2lite_values=values)


def choose_quality(tab, langs, x: float, gap_y: float | None = None) -> Choice:
    """Mode 1 (and mode 3 with gap_y): the smallest KV per token with rel_hi <= x for every language in `langs`
    (and R_hi <= gap_y for every language except EN). Tie: smaller worst upper bound, then rot on. None feasible -> f16/f16.
    The base f16/f16 is the fallback (flagged fallback=True), not a candidate competing by bytes."""
    langs = [norm_lang(l) for l in langs]
    ok = []
    for c in _eligible(tab, langs):
        if _is_base(c):
            continue
        if any(tab[c][l]["rel_hi"] > x for l in langs):
            continue
        if gap_y is not None:
            gaps = [tab[c][l]["R_hi"] for l in langs if l != "eng"]
            if any(math.isnan(g) or g > gap_y for g in gaps):
                continue
        ok.append(c)
    if not ok:
        return _fallback(tab, langs, f"no quantized configuration with rel_hi <= {x}" + (f" and R_hi <= {gap_y}" if gap_y is not None else ""))
    best = min(ok, key=lambda c: (round(_bytes(tab, c), 9), _worst_hi(tab, c, langs), _rot_pref(c.rot), c.K, c.V))
    inherited, values = _v2lite_marks(tab, best, langs)
    return Choice(best, _bytes(tab, best), _worst_hi(tab, best, langs), n_ctx=_n_ctx_map(tab, best, langs),
                  v2lite_inherited=inherited, v2lite_values=values)


def choose_memory(tab, langs, budget_bytes: float) -> Choice:
    """Mode 2: among configurations with bytes/token <= budget, the minimum of the worst upper bound of rel over `langs`.
    Tie: fewer bytes, then rot on. If nothing fits the budget the plan's fallback (f16/f16) is returned and flagged
    `violates_budget` (the plan text does not say what to do here; see E13_REPORT, ambiguities)."""
    langs = [norm_lang(l) for l in langs]
    ok = [c for c in _eligible(tab, langs) if _bytes(tab, c) <= budget_bytes]
    if not ok:
        ch = _fallback(tab, langs, f"no configuration with bytes/token <= {budget_bytes}")
        ch.violates_budget = ch.bytes_per_token > budget_bytes
        return ch
    best = min(ok, key=lambda c: (_worst_hi(tab, c, langs), round(_bytes(tab, c), 9), _rot_pref(c.rot), c.K, c.V))
    inherited, values = _v2lite_marks(tab, best, langs)
    return Choice(best, _bytes(tab, best), _worst_hi(tab, best, langs), n_ctx=_n_ctx_map(tab, best, langs),
                  v2lite_inherited=inherited, v2lite_values=values)


def pareto(tab, langs):
    """Non-dominated (bytes/token, worst rel_hi over `langs`) points, ascending bytes. Domination: <= in both, < in one."""
    langs = [norm_lang(l) for l in langs]
    pts = sorted(((_bytes(tab, c), _worst_hi(tab, c, langs), _rot_pref(c.rot), c) for c in _eligible(tab, langs)),
                 key=lambda t: (round(t[0], 9), t[1], t[2]))
    front, best_hi = [], math.inf
    for b, hi, _, c in pts:
        if hi < best_hi - 1e-12:
            front.append({"config": c.name, "K": c.K, "V": c.V, "rot": c.rot, "bytes_per_token": b, "worst_upper_bound": hi})
            best_hi = hi
    return front
