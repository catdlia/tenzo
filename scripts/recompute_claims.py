#!/usr/bin/env python3
"""Independent recount of every number in results/paper/claims_v2.md from committed score files.

    python3 scripts/recompute_claims.py            # recompute -> numbers_v2.json, claims_v2.md
    python3 scripts/recompute_claims.py --render   # only refill claims_v2.md from the existing numbers_v2.json
    python3 scripts/recompute_claims.py --check    # recompute, compare with the committed files, exit 1 on any difference

Inputs are read with `git cat-file` at the pinned commits in SRC (no checkout, no branch names). Needs numpy only. In a fresh clone run `git fetch origin` first. No analyze_*.py of the project is imported.
Definitions and the choices made before the stratified numbers existed: results/paper/AUDIT_PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing
import os
import pathlib
import re
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")  # four processes on a laptop
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper"
SRC = {
    "realkv": "1f62af8daed4b266d350f15f5bd150d39b23dbdd",      # claude/2026-12-19-realkv (T53)
    "ggml": "189cd54b49dff20e4a24568ef235c3d8eb8630d1",        # claude/2026-12-19-ggmlbridge (T54; Qwen2.5-0.5B and 3B in eight languages, OLMo-2-1B rotation off)
    "survey": "8982f6fe4a181db54bbdbd42b3534b699f2df3ae",      # agent2/2026-12-19-survey (E12)
    "colab": "de932f7bec9d8b9777e24987920c8a49f4eb78cf",       # claude/2026-12-19-colab (C5, H5/H4b/H6 with 7B)
    "a2": "0ae487c1ca04e55ad6b141b8e95612fad8e0a8f5",          # agent2/2026-12-17 (simulator, ternary cache)
    "pi": "c920e1b287777b70c0b85b35b36039e6e6b48a38",          # agent2/2026-12-19-pi-llamacpp (rpi4)
}
RK, SV, CL = "results/2026-12-19_realkv", "results/2026-12-19_survey", "results/2026-12-19_realkv_large"
GB, KL, PI = "results/2026-12-19_ggmlbridge", "results/2026-12-18_kvlib", "results/2026-12-19_pi_llamacpp"
PIN = "7b923e60af99239b876f33c192b736623ab573cf"
BOOT = 10000
F32 = "flores32"


# ---- git objects ------------------------------------------------------------------------------------------------------------------------------------------------
class Git:
    def __init__(self):
        self.p = subprocess.Popen(["git", "-C", str(ROOT), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.trees = {}

    def read(self, src, path) -> bytes | None:
        self.p.stdin.write(f"{SRC[src]}:{path}\n".encode())
        self.p.stdin.flush()
        head = self.p.stdout.readline().decode()
        if head.rstrip().endswith("missing"):
            return None
        size = int(head.split()[2])
        data = self.p.stdout.read(size)
        self.p.stdout.read(1)
        return data

    def ls(self, src, prefix) -> list[str]:
        if src not in self.trees:
            out = subprocess.run(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", SRC[src]], capture_output=True, text=True, check=True).stdout
            self.trees[src] = out.splitlines()
        return [p for p in self.trees[src] if p.startswith(prefix)]


G = Git()
FILES: dict[tuple, dict] = {}
FAIL: list[str] = []
IDX: dict[int, np.ndarray] = {}
EDGES = np.array([0, 0.05, 0.3, 1, 2, 4, 7, np.inf])


def idx(n):
    if n not in IDX:
        IDX[n] = np.random.default_rng(0).integers(0, n, size=(BOOT, n))
    return IDX[n]


MULT: dict[int, np.ndarray] = {}


def bs(a):
    """bootstrap sums over windows: row r of the result is a[idx(n)[r]].sum(0), computed with the matrix of multiplicities"""
    n = len(a)
    if n not in MULT:
        MULT[n] = np.stack([np.bincount(r, minlength=n) for r in idx(n)]).astype(float)
    return MULT[n] @ a


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [math.nan, math.nan]


def score(src, path):
    """one score file -> header, lp per window (cached); integrity is checked here"""
    key = (src, path)
    if key in FILES:
        return FILES[key]
    raw = G.read(src, path)
    if raw is None:
        FILES[key] = None
        return None
    hdr, lp, cur = {}, {}, None
    for line in raw.decode().splitlines():
        if line.startswith("#"):
            hdr = hdr or {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', line)}
        elif line.startswith("w "):
            _, i, n, s = line.split()
            cur = (int(i), int(n), float(s))
        elif line.startswith("lp") and cur:
            a = np.array(line.split()[1:], float)
            if len(a) != cur[1]:
                FAIL.append(f"{src}:{path} window {cur[0]}: {len(a)} lp, header says {cur[1]}")
            if abs(-a.sum() - cur[2]) > 1e-4:
                FAIL.append(f"{src}:{path} window {cur[0]}: w {cur[2]} vs -sum(lp) {-a.sum():.6f}")
            lp[cur[0]] = a
    n = len(lp)
    if sorted(lp) != list(range(n)):
        FAIL.append(f"{src}:{path}: windows {sorted(lp)[:3]}... not 0..{n - 1}")
    if hdr.get("engine") == "llama.cpp":
        if hdr.get("commit") != PIN:
            FAIL.append(f"{src}:{path}: engine commit {hdr.get('commit')}")
        stem = path.rsplit("/", 1)[1].rsplit("_", 1)[0]
        if stem != f"{hdr['type_k']}_{hdr['type_v']}":
            FAIL.append(f"{src}:{path}: header types {hdr['type_k']}/{hdr['type_v']}")
        if hdr.get("fa") != "1":
            FAIL.append(f"{src}:{path}: fa={hdr.get('fa')}")
    FILES[key] = dict(h=hdr, lp=[lp[i] for i in sorted(lp)], nll=np.array([-lp[i].sum() for i in sorted(lp)]), n=np.array([len(lp[i]) for i in sorted(lp)]))
    return FILES[key]


def one(src, d, base, cfg, lang):
    b, c = score(src, f"{d}/{base}_{lang}.txt"), score(src, f"{d}/{cfg}_{lang}.txt")
    if b is None or c is None:
        return None
    if len(b["n"]) != len(c["n"]) or (b["n"] != c["n"]).any() or b["h"].get("ids_sha256") != c["h"].get("ids_sha256"):
        FAIL.append(f"{src}:{d}/{cfg}_{lang}: windows, token counts or ids differ from the base")
        return None
    return b, c


CELLS: dict[tuple, dict] = {}


def cell(src, d, base, cfg, lang="uk"):
    """rel_EN, rel_L, R (all in % or pp), kappa, phi with bootstrap vectors"""
    key = (src, d, base, cfg, lang)
    if key in CELLS:
        return CELLS[key]
    e, l = one(src, d, base, cfg, "en"), one(src, d, base, cfg, lang)
    if e is None or l is None or len(e[0]["n"]) != len(l[0]["n"]):
        CELLS[key] = None
        return None
    r = {}
    for tag, (b, c) in (("en", e), ("l", l)):
        D, B = c["nll"] - b["nll"], b["nll"]
        r[f"rel_{tag}"] = 100 * D.sum() / B.sum()
        r[f"rel_{tag}_b"] = 100 * bs(D) / bs(B)
        r[f"D_{tag}"], r[f"B_{tag}"] = D, B
    r["R"], r["R_b"] = r["rel_l"] - r["rel_en"], r["rel_l_b"] - r["rel_en_b"]
    r["kappa"], r["kappa_b"] = r["B_l"].sum() / r["B_en"].sum(), bs(r["B_l"]) / bs(r["B_en"])
    r["phi"] = l[0]["n"].sum() / e[0]["n"].sum()
    r["N"] = len(e[0]["n"])
    r["src"] = f"{SRC[src][:7]}:{d}/{cfg}_{{en,{lang}}}.txt"
    CELLS[key] = r
    return r


def ratio_lt4(src, d, base, cfg, lang="uk"):
    """damage per token at matched base NLL < 4 nat: per-bin means of L reweighted to the EN bin distribution, divided by the EN mean. None if the EN interval is not above 0."""
    tab = {}
    for tag, lg in (("en", "en"), ("l", lang)):
        b, c = one(src, d, base, cfg, lg)
        S, C = np.zeros((len(b["lp"]), 5)), np.zeros((len(b["lp"]), 5))
        for w, (x, y) in enumerate(zip(b["lp"], c["lp"])):
            k = np.searchsorted(EDGES, -x, side="right") - 1
            for q in range(5):
                m = k == q
                S[w, q], C[w, q] = (x - y)[m].sum(), m.sum()
        tab[tag] = (S, C)

    def ratio(take):
        Se, Ce, Sl, Cl = (take(a) for a in (*tab["en"], *tab["l"]))
        w = np.where(Cl > 0, Ce, 0.0)
        en = Se.sum(1) / Ce.sum(1)
        lm = (w * np.where(Cl > 0, Sl / np.maximum(Cl, 1), 0)).sum(1) / w.sum(1)
        return lm / en, en
    p, _ = ratio(lambda a: a.sum(0)[None])
    b, en = ratio(bs)
    return (float(p[0]), b) if ci(en)[0] > 0 else None


NUM: dict[str, dict] = {}


def put(key, v, boot=None, lo=None, hi=None, unit="", src="", **kw):
    if key in NUM:
        raise SystemExit(f"duplicate key {key}")
    if boot is not None:
        lo, hi = ci(boot)
    d = dict(v=v if isinstance(v, (str, bool, int, list, dict)) or v is None else float(v))
    if lo is not None:
        d.update(lo=float(lo), hi=float(hi))
    d.update({k: x for k, x in dict(unit=unit, src=src).items() if x}, **kw)
    NUM[key] = d


def put_cell(prefix, c):
    for k, u in (("rel_en", "%"), ("rel_l", "%"), ("R", "pp")):
        put(f"{prefix}.{k}", c[k], c[k + "_b"], unit=u, src=c["src"])


# ---- sets -------------------------------------------------------------------------------------------------------------------------------------------------------
KVS = ["q8_0_q8_0", "q4_0_q4_0", "q4_0_f16", "f16_q4_0", "q4_0_q8_0", "q8_0_q4_0", "q5_1_q5_1"]
CLUSTER = {"qwen3-8b-base-nobos": "qwen3-8b-base", "olmo-2-1124-7b": "olmo-2-7b", "bitnet": "bitnet-2b", "eurollm": "eurollm-1.7b", "qwen": "qwen2.5-1.5b", "smollm2": "smollm2-1.7b"}
FAMILY = {"gemma-2-9b-it": "gemma-2-9b", "mamaylm-gemma-2-9b-it-v0.1": "gemma-2-9b", "bggpt-gemma-2-9b-it-v1.0": "gemma-2-9b", "gemma-2-27b-it": "gemma-2-27b", "bggpt-gemma-2-27b-it-v1.0": "gemma-2-27b",
          "gemma-3-12b-it": "gemma-3-12b", "mamaylm-gemma-3-12b-it-v1.0": "gemma-3-12b", "lapa-12b-pt": "gemma-3-12b",
          "spectra-trilm-1.5b": "spectra-1.5b", "spectra-floatlm-1.5b": "spectra-1.5b", "spectra-trilm-2.4b": "spectra-2.4b", "spectra-floatlm-2.4b": "spectra-2.4b"}


E13S = ("qwen2.5-0.5b", "qwen2.5-3b")


def engine_sets():
    """every committed llama.cpp set: (src, dir, corpus, model, device, weights, rotation)"""
    out = []
    for src, root, rot in (("realkv", f"{RK}/scores", "on"), ("survey", f"{SV}/scores", None), ("colab", f"{CL}/scores", "on"), ("ggml", f"{GB}/rotoff/scores", "off")):
        for d in sorted({p.rsplit("/", 1)[0] for p in G.ls(src, root + "/")}):
            corpus, key = d.split("/")[-2:]
            model, dev, w = key.rsplit(".", 2)
            r = rot or ("off" if dev.endswith("-norot") else "on")
            out.append(dict(src=src, d=d, corpus=corpus, model=model, dev=dev.replace("-norot", ""), w=w, rot=r))
    for d in ("qwen2.5-1.5b.cpu.q8_0", "eurollm-1.7b.cpu.q8_0"):
        out.append(dict(src="ggml", d=f"{GB}/engine_norot/{d}.norot", corpus=F32, model=d.rsplit(".", 2)[0], dev="cpu", w="q8_0", rot="off"))
    for m in E13S:
        for rot in ("on", "off"):
            out.append(dict(src="ggml", d=f"{GB}/e13_s/{m}.cuda.q8_0/{rot}/main7", corpus=F32, model=m, dev="cuda", w="q8_0", rot=rot))
    out.append(dict(src="ggml", d=f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0", corpus=F32, model="olmo-2-1b", dev="cpu", w="q8_0", rot="on"))
    out.append(dict(src="ggml", d=f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0.norot", corpus=F32, model="olmo-2-1b", dev="cpu", w="q8_0", rot="off"))
    return out


SETS = engine_sets()


def find(model, rot="on", w="q8_0", corpus=F32, dev=None):
    c = [s for s in SETS if s["model"] == model and s["rot"] == rot and s["w"] == w and s["corpus"] == corpus and (dev is None or s["dev"] == dev)]
    c.sort(key=lambda s: ("a100" in s["dev"], "kaggle" in s["dev"]))
    return c[0] if c else None


def ec(s, cfg, lang="uk"):
    return cell(s["src"], s["d"], "f16_f16", cfg, lang) if s else None


# ---- comparison with the project's own tables ---------------------------------------------------------------------------------------------------------------------
def compare_tables():
    where = {"realkv": (RK, "table_realkv.csv"), "survey": (SV, "table_survey.csv"), "colab": (CL, "table_realkv.csv"), "ggml": (f"{GB}/rotoff", "table_realkv.csv")}
    cols = [("rel_en_pp", "rel_en", None), ("rel_l_pp", "rel_l", None), ("R_pp", "R", None), ("kappa", "kappa", None)]
    for src, (root, name) in where.items():
        n = nd = 0
        worst = 0.0
        rat = ratn = 0.0
        for r in csv.DictReader(io.StringIO(G.read(src, f"{root}/{name}").decode())):
            kv = f"{r['type_k']}_{r['type_v']}"
            c = cell(src, f"{root}/scores/{r['corpus']}/{r['model']}.{r['backend']}.{r['wtype']}", "f16_f16", kv, r["language"])
            if c is None:
                nd += 1
                continue
            n += 1
            for col, k, _ in cols:
                lo, hi = ci(c[k + "_b"])
                worst = max(worst, abs(float(r[col]) - c[k]), abs(float(r[col + "_lo"]) - lo), abs(float(r[col + "_hi"]) - hi))
            if kv != "f16_f16" and r["ratio_lt4_defined"] == "True":
                q = ratio_lt4(src, f"{root}/scores/{r['corpus']}/{r['model']}.{r['backend']}.{r['wtype']}", "f16_f16", kv, r["language"])
                ratn += 1
                rat = max(rat, abs(float(r["ratio_lt4"]) - q[0]) if q else math.inf)
        put(f"cmp.{src}", worst, rows=n, rows_without_scores=nd, ratio_rows=int(ratn), ratio_max_diff=float(rat), unit="max abs difference, point and interval ends", src=f"{SRC[src][:7]}:{root}/{name}")


# ---- blocks -----------------------------------------------------------------------------------------------------------------------------------------------------
def block2_bridge():
    """W1: delta = ln rho_sim - ln rho_engine; tau 0.005 if engine rel < 10 %, else 0.02"""
    cfgs = [("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0"), ("q8_0", "q8_0")]
    E = f"{RK}/scores/{F32}"
    runs = {
        "qwen1.5b.attempt1": ("realkv", f"{E}/qwen2.5-1.5b.cpu.f16", "qwen2.5-1.5b.cpu.legacy32", "", ""),
        "qwen1.5b.armH": ("realkv", f"{E}/qwen2.5-1.5b.cpu.f16", "qwen2.5-1.5b.cpu.legacy32.hada", "_hada", ""),
        "qwen1.5b.armH_secondary": ("realkv", f"{E}/qwen2.5-1.5b.cpu.q8_0", "qwen2.5-1.5b.cpu.legacy32.hada", "_hada", ""),
        "qwen1.5b.armP": ("ggml", f"{GB}/engine_norot/qwen2.5-1.5b.cpu.q8_0.norot", "qwen2.5-1.5b.cpu.legacy32", "", ""),
        "eurollm1.7b.attempt1": ("realkv", f"{E}/eurollm-1.7b.cpu.q8_0", "eurollm-1.7b.cpu.legacy32", "", "_norm"),
        "eurollm1.7b.armH": ("realkv", f"{E}/eurollm-1.7b.cpu.q8_0", "eurollm-1.7b.cpu.legacy32.hada", "_hada", "_norm"),
        "eurollm1.7b.armP": ("ggml", f"{GB}/engine_norot/eurollm-1.7b.cpu.q8_0.norot", "eurollm-1.7b.cpu.legacy32", "", "_norm"),
        "olmo2-1b.attempt1_scheme": ("ggml", f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0", "olmo-2-1b.cpu.fp32", "", ""),
        "olmo2-1b.armH": ("ggml", f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0", "olmo-2-1b.cpu.fp32", "_hada", ""),
        "olmo2-1b.armP": ("ggml", f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0.norot", "olmo-2-1b.cpu.fp32", "", ""),
    }
    for name, (es, ed, sd, had, norm) in runs.items():
        cells, bad = [], 0
        for k, v in cfgs:
            sim = f"ggml_{k}_{v}{had}{norm if k != 'f16' else ''}"
            a, b = cell(es, ed, "f16_f16", f"{k}_{v}"), cell("ggml", f"{GB}/sim/{sd}", "ggml_f16_f16", sim)
            if a is None or b is None:
                FAIL.append(f"W1 {name}: {sim} or engine {k}_{v} missing")
                continue
            for tag, lg in (("en", "en"), ("l", "uk")):
                d = math.log1p(b[f"rel_{tag}"] / 100) - math.log1p(a[f"rel_{tag}"] / 100)
                tau = 0.005 if a[f"rel_{tag}"] < 10 else 0.02
                bad += abs(d) > tau
                cells.append(dict(cfg=f"{k}/{v}", lang=lg, engine=round(a[f"rel_{tag}"], 4), sim=round(b[f"rel_{tag}"], 4), delta=round(d, 6), tau=tau, ok=bool(abs(d) <= tau)))
        put(f"w1.{name}.max_delta", max(abs(c["delta"]) for c in cells), n_cells=len(cells), n_outside=int(bad), passed=bool(bad == 0 and len(cells) == 8), cells=cells, src=f"{SRC[es][:7]}:{ed} vs {SRC['ggml'][:7]}:{GB}/sim/{sd}")


MODELS_ON = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen3-8b-base-nobos", "llama-3.1-8b", "mistral-7b-v0.3", "olmo-2-1b", "olmo-2-1124-7b", "eurollm-1.7b", "eurollm-9b-instruct",
             "gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0", "gemma-2-27b-it", "bggpt-gemma-2-27b-it-v1.0", "gemma-3-12b-it", "mamaylm-gemma-3-12b-it-v1.0", "lapa-12b-pt",
             "spectra-trilm-1.5b", "spectra-floatlm-1.5b", "spectra-trilm-2.4b", "spectra-floatlm-2.4b"]


def block34_grid():
    """collapse of K = q4_0 and the 8-bit configurations, engine, Q8_0 weights, FLORES-32"""
    coll = {"on": [], "off": []}
    nocoll = {"on": [], "off": []}
    p1 = {"on": {}, "off": {}}
    ext = {}
    for rot in ("on", "off"):
        for m in MODELS_ON:
            s = find(m, rot)
            if s is None:
                continue
            for cfg in ("q4_0_f16", "q4_0_q4_0", "f16_q4_0", "q8_0_q8_0", "q8_0_q4_0", "q4_0_q8_0"):
                c = ec(s, cfg)
                if c is None:
                    continue
                put_cell(f"grid.{rot}.{m}.{cfg}", c)
                if cfg == "q4_0_f16":
                    (coll if ci(c["rel_en_b"])[0] > 10 else nocoll)[rot].append(m)
                if cfg == "q8_0_q8_0":
                    lo, hi = ci(c["R_b"])
                    p1[rot][m] = "confirmed" if lo >= -0.2 and hi <= 0.2 else "refuted" if hi < -0.2 or lo > 0.2 else "inconclusive"
                ext.setdefault((rot, cfg), []).append((m, c))
        put(f"collapse.{rot}", coll[rot], n=len(coll[rot]) + len(nocoll[rot]), not_collapsed=nocoll[rot])
        put(f"p1.{rot}", {v: sorted(k for k, x in p1[rot].items() if x == v) for v in ("confirmed", "inconclusive", "refuted")}, n=len(p1[rot]))
    for (rot, cfg), rows in ext.items():
        rows = [(m, c) for m, c in rows if m != "qwen2.5-7b"]
        nq = [(m, c) for m, c in rows if not m.startswith("qwen2.5")]
        for tag, rr in (("all", rows), ("noqwen25", nq)):
            for k in ("rel_en", "rel_l", "R"):
                hi = max(rr, key=lambda t: t[1][k])
                lo = min(rr, key=lambda t: t[1][k])
                put(f"range.{rot}.{cfg}.{tag}.{k}", [round(lo[1][k], 4), round(hi[1][k], 4)], n=len(rr), at=[lo[0], hi[0]])
            put(f"range.{rot}.{cfg}.{tag}.R_ci_above0", [m for m, c in rr if ci(c["R_b"])[0] > 0], n=len(rr), below0=[m for m, c in rr if ci(c["R_b"])[1] < 0])
    # all weight types and flores11: is there any collapse outside Qwen2.5?
    big = [(s["model"], s["corpus"], s["w"], s["rot"], k, round(c["rel_en"], 3)) for s in SETS for k in KVS for c in [ec(s, k, "uk" if s["corpus"] == F32 else "bg")] if c and ci(c["rel_en_b"])[0] > 10]
    put("collapse.anywhere", sorted({b[0] for b in big}), cells=len(big))
    for w in ("f16", "q4_k_m"):
        put_cell(f"grid.on.qwen2.5-1.5b.{w}.q4_0_f16", ec(find("qwen2.5-1.5b", "on", w), "q4_0_f16"))
        put_cell(f"grid.on.qwen2.5-1.5b.{w}.q8_0_q4_0", ec(find("qwen2.5-1.5b", "on", w), "q8_0_q4_0"))
        put_cell(f"grid.on.qwen2.5-1.5b.{w}.q8_0_q8_0", ec(find("qwen2.5-1.5b", "on", w), "q8_0_q8_0"))
    put_cell("grid.on.qwen2.5-7b-a100.q4_0_f16", ec(find("qwen2.5-7b", dev="cuda-a100"), "q4_0_f16"))
    put_cell("grid.on.qwen2.5-7b-a100.q8_0_q4_0", ec(find("qwen2.5-7b", dev="cuda-a100"), "q8_0_q4_0"))
    # simulator: Qwen2.5-0.5B and the ablations
    for m, d, norm in (("qwen2.5-0.5b", "qwen2.5-0.5b.cpu.legacy32", ""), ("qwen2.5-1.5b", "qwen2.5-1.5b.cpu.legacy32", ""), ("eurollm-1.7b", "eurollm-1.7b.cpu.legacy32", "_norm")):
        for tag, dd, sch in (("q4_0_f16", d, f"ggml_q4_0_f16{norm}"), ("q4_0_f16_s3rot", d, "ggml_q4_0_f16_rot"), ("q4_0_f16_prerope", d, f"ggml_q4_0_f16_prerope{norm}"), ("uint4_f16", d, f"cmp_uint4_f16{norm}"),
                             ("ternS2", d, "KV8_S2"), ("ternS3", d, "KV8_S3"), ("q8_0_q8_0", d, f"ggml_q8_0_q8_0{norm}"), ("f16_q4_0", d, "ggml_f16_q4_0"),
                             ("q4_0_f16_hada", d + ".hada", f"ggml_q4_0_f16_hada{norm}"), ("q8_0_q8_0_hada", d + ".hada", f"ggml_q8_0_q8_0_hada{norm}"), ("f16_q4_0_hada", d + ".hada", "ggml_f16_q4_0_hada")):
            put_cell(f"sim.{m}.{tag}", cell("ggml", f"{GB}/sim/{dd}", "ggml_f16_f16", sch))
    # flores11, survey: R range of q4_0/q4_0 over 12 models x 5 languages; T53/C5 Bulgarian
    rr = [(s["model"], lg, ec(s, "q4_0_q4_0", lg)) for s in SETS if s["src"] == "survey" and s["corpus"] == "flores11" for lg in ("uk", "bg", "pl", "cs", "de")]
    put("flores11.q4_0_q4_0.R_range", [round(min(c["R"] for *_, c in rr), 4), round(max(c["R"] for *_, c in rr), 4)], n=len(rr), ci_above0=sum(ci(c["R_b"])[0] > 0 for *_, c in rr), ci_below0=sum(ci(c["R_b"])[1] < 0 for *_, c in rr),
        rel_en_max=round(max(c["rel_en"] for *_, c in rr), 4), models=len({m for m, *_ in rr}))
    # Q3_K_M weights alone: the language gap of weight quantization against Q8_0, cache f16/f16
    for w in ("q4_k_m", "q3_k_m"):
        res = {}
        for m in [x for x in MODELS_ON if find(x, "on", w) and find(x, "on", w)["src"] == "survey"]:
            a, b = find(m, "on", "q8_0", dev="cuda"), find(m, "on", w)
            v = {}
            for tag, lg in (("en", "en"), ("l", "uk")):
                x, y = score(a["src"], f"{a['d']}/f16_f16_{lg}.txt"), score(b["src"], f"{b['d']}/f16_f16_{lg}.txt")
                D, B = y["nll"] - x["nll"], x["nll"]
                v[tag] = (100 * D.sum() / B.sum(), 100 * bs(D) / bs(B))
            res[m] = [v["l"][0] - v["en"][0], *ci(v["l"][1] - v["en"][1])]
        put(f"weights.{w}.R", [round(min(r[0] for r in res.values()), 4), round(max(r[0] for r in res.values()), 4)], n=len(res), ci_above0=sum(r[1] > 0 for r in res.values()), per_model={m: [round(x, 4) for x in r] for m, r in res.items()})


def rank(a):
    a = np.asarray(a, float)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spear(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def spear_w(x, y, W):
    """Spearman of every weighted resample; W[r, i] = how many times row i is in resample r (ties share the mean rank)"""
    def wrank(a):
        _, inv = np.unique(a, return_inverse=True)
        g = W @ np.eye(inv.max() + 1)[inv]
        return (np.cumsum(g, 1) - (g - 1) / 2)[:, inv]
    n = W.sum(1)
    rx, ry = wrank(x), wrank(y)
    rx, ry = rx - ((W * rx).sum(1) / n)[:, None], ry - ((W * ry).sum(1) / n)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W * rx * ry).sum(1) / np.sqrt((W * rx * rx).sum(1) * (W * ry * ry).sum(1))


def mult(picks, k):
    return np.array([np.bincount(r, minlength=k) for r in picks]).astype(float)


def corr(key, rows, fam=False):
    """rows: list of (model, cell). Spearman(rel_EN, R) with a bootstrap over models"""
    if len(rows) < 3:
        put(key, None, rows=len(rows), models=len({r[0] for r in rows}), note="not estimable: fewer than 3 rows")
        return
    cl = np.array([FAMILY.get(CLUSTER.get(m, m), CLUSTER.get(m, m)) if fam else CLUSTER.get(m, m) for m, _ in rows])
    x, y = np.array([c["rel_en"] for _, c in rows]), np.array([c["R"] for _, c in rows])
    ev = [np.arange(c["N"]) % 2 == 0 for _, c in rows]
    xe = np.array([c["D_en"][e].sum() / c["B_en"][e].sum() for (_, c), e in zip(rows, ev)])
    yo = np.array([c["D_l"][~e].sum() / c["B_l"][~e].sum() - c["D_en"][~e].sum() / c["B_en"][~e].sum() for (_, c), e in zip(rows, ev)])
    names = sorted(set(cl))
    kw = dict(rows=len(rows), models=len(names), split_half=round(spear(xe, yo), 4), rows_rel_en_ge1=int((x >= 1).sum()), models_rel_en_ge1=len(set(cl[x >= 1])))
    if len(names) >= 5:
        M = mult(np.random.default_rng(0).integers(0, len(names), size=(BOOT, len(names))), len(names))
        b = spear_w(x, y, M[:, [names.index(q) for q in cl]])
        lo, hi = ci(b)
        loo = [spear(x[cl != n], y[cl != n]) for n in names]
        put(key, spear(x, y), lo=lo, hi=hi, leave_one_model_out=[round(min(loo), 4), round(max(loo), 4)], **kw)
    else:
        put(key, spear(x, y), note="interval not estimable: fewer than 5 models", **kw)


def block9_langs():
    """Qwen2.5-0.5B and 3B, engine, eight languages (B-A6, B-A7); Greek has its own run with English at n_ctx 1280"""
    worst, n = 0.0, 0
    code = dict(eng_Latn="en", deu_Latn="de", ukr_Cyrl="uk", bul_Cyrl="bg", pol_Latn="pl", ces_Latn="cs", tur_Latn="tr", ell_Grek="el")
    rows = {(r["model"], r["rot"], r["K"] + "_" + r["V"], code[r["lang"]]): r for r in csv.DictReader(io.StringIO(G.read("ggml", f"{GB}/e13_s/e13_rows.csv").decode()))}
    for m in E13S:
        for rot in ("on", "off"):
            for cfg in ("q8_0_q8_0", "q8_0_q4_0", "f16_q4_0", "q4_0_f16", "q4_0_q4_0"):
                res = {}
                for lg in ("de", "uk", "bg", "pl", "cs", "tr", "el"):
                    c = cell("ggml", f"{GB}/e13_s/{m}.cuda.q8_0/{rot}/{'el' if lg == 'el' else 'main7'}", "f16_f16", cfg, lg)
                    put(f"lang.{rot}.{m}.{cfg}.{lg}.rel_l", c["rel_l"], c["rel_l_b"], unit="%", src=c["src"])
                    put(f"lang.{rot}.{m}.{cfg}.{lg}.R", c["R"], c["R_b"], unit="pp", src=c["src"])
                    res[lg] = ci(c["R_b"])
                    r = rows[m, rot, cfg, lg]
                    n += 1
                    lo, hi = ci(c["rel_l_b"])
                    worst = max(worst, *(abs(float(r[k]) - x) for k, x in (("rel", c["rel_l"]), ("rel_lo", lo), ("rel_hi", hi), ("R", c["R"]), ("R_lo", res[lg][0]), ("R_hi", res[lg][1]))))
                put(f"lang.{rot}.{m}.{cfg}.R_above0", [k for k, x in res.items() if x[0] > 0], n=len(res), below0=[k for k, x in res.items() if x[1] < 0], outside_band=[k for k, x in res.items() if x[0] > .2 or x[1] < -.2])
    put("cmp.e13s", worst, rows=n, unit="max abs difference, point and interval ends", src=f"{SRC['ggml'][:7]}:{GB}/e13_s/e13_rows.csv")


def rule(lo, hi, a=0.0, b=0.0):
    """confirmed if the interval is above a, refuted if it is below b"""
    return "confirmed" if lo > a else "refuted" if hi < b else "inconclusive"


def tally(key, verdicts, **kw):
    put(key, {v: sorted(k for k, x in verdicts.items() if x == v) for v in sorted(set(verdicts.values()))}, n=len(verdicts), **{f"n_{v}": sum(x == v for x in verdicts.values()) for v in ("confirmed", "refuted", "inconclusive", "undefined")}, **kw)


def sv(model, w="q8_0", dev="cuda"):
    return f"{SV}/scores/{F32}/{model}.{dev}.{w}"


SURVEY12 = ["qwen3-8b-base-nobos", "olmo-2-1124-7b", "gemma-3-12b-it", "mamaylm-gemma-3-12b-it-v1.0", "lapa-12b-pt", "llama-3.1-8b", "mistral-7b-v0.3", "eurollm-9b-instruct",
            "spectra-trilm-1.5b", "spectra-floatlm-1.5b", "spectra-trilm-2.4b", "spectra-floatlm-2.4b"]


def block10_extra():
    """counts over the printed grid that the paper uses: added after the audit, post hoc"""
    core = [m for m in MODELS_ON if m != "qwen2.5-7b"]
    for rot in ("on", "off"):
        for cfg in ("q8_0_q8_0", "q8_0_q4_0", "f16_q4_0", "q4_0_f16", "q4_0_q8_0", "q4_0_q4_0"):
            iv = {m: ci(c["R_b"]) for m in core for c in [ec(find(m, rot), cfg)] if c}
            inside = lambda b: [m for m, (lo, hi) in iv.items() if lo >= -b and hi <= b]  # noqa: E731, B023
            put(f"band.{rot}.{cfg}", len(inside(.2)), n=len(iv), within_0_1=len(inside(.1)), outside_qwen25=sum(not m.startswith("qwen2.5") for m in inside(.2)), n_outside_qwen25=sum(not m.startswith("qwen2.5") for m in iv),
                detectable_inside=[m for m in inside(.2) if iv[m][0] > 0 or iv[m][1] < 0], entirely_outside=[m for m, (lo, hi) in iv.items() if lo > .2 or hi < -.2])
    ms = [m for m in core if not m.startswith("qwen2.5")] + ["qwen2.5-14b", "qwen2.5-32b"]
    over_models("mean.on.q4_0_q4_0.R.with_14b_32b", [(m, c["R"], c["R_b"]) for m in ms for c in [ec(find(m, "on"), "q4_0_q4_0")]], "pp")
    for rot in ("on", "off"):
        q = [(m, cfg, c) for m in core if not m.startswith("qwen2.5") for cfg in KVS[:-1] for c in [ec(find(m, rot), cfg)] if c]
        d = [t for t in q if t[2]["rel_en"] >= 1]
        put(f"damaged.{rot}", len(d), n=len(q), models=len({t[0] for t in d}), R_above0=sum(ci(t[2]["R_b"])[0] > 0 for t in d), cells=[f"{m} {c}" for m, c, _ in d])
    # reading single configurations against a budget X on the loss: over = lower bound above X, open = the interval contains X
    for m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "olmo-2-1b"):
        for cfg in ("q8_0_q8_0", "q8_0_q4_0", "q4_0_q4_0"):
            for X in (.5, 1, 2):
                iv = {}
                s = find(m, "on")
                for lg in ("de", "uk", "bg", "pl", "cs", "tr", "el") if m in E13S else ("uk",):
                    c = cell("ggml", s["d"].replace("main7", "el"), "f16_f16", cfg, lg) if lg == "el" else ec(s, cfg, lg)
                    if c:
                        iv[lg], iv["en"] = ci(c["rel_l_b"]), ci(ec(s, cfg)["rel_en_b"])
                if iv:
                    st = {lg: "over" if lo > X else "within" if hi <= X else "open" for lg, (lo, hi) in iv.items()}
                    put(f"budget.{m}.{cfg}.{X}", st["en"], n=len(st) - 1, **{k: sorted(lg for lg, x in st.items() if x == k and lg != "en") for k in ("over", "open", "within")})


def block11_registered():
    """registered rules of the plans T53 (P), C5, E12 (P12) and T54 (M) that claims_v2 did not have; the words of the rules are in the plans at the pinned commits"""
    # P5: adapted model against its base, matched difficulty, q4_0/q4_0
    G9, C27 = "gemma-2-9b-it", "gemma-2-27b-it"
    for key, src, root, a, b, corpus, lg, dev in (
            ("uk.9b.on", "realkv", f"{RK}/scores", G9, "mamaylm-gemma-2-9b-it-v0.1", F32, "uk", "cuda"), ("bg.9b.on", "realkv", f"{RK}/scores", G9, "bggpt-gemma-2-9b-it-v1.0", "flores11", "bg", "cuda"),
            ("bg.27b.on", "colab", f"{CL}/scores", C27, "bggpt-gemma-2-27b-it-v1.0", "flores11", "bg", "cuda-a100"),
            ("uk.9b.off", "ggml", f"{GB}/rotoff/scores", G9, "mamaylm-gemma-2-9b-it-v0.1", F32, "uk", "cuda"), ("bg.9b.off", "ggml", f"{GB}/rotoff/scores", G9, "bggpt-gemma-2-9b-it-v1.0", "flores11", "bg", "cuda")):
        da, db = (f"{root}/{corpus}/{m}.{dev}.q8_0" for m in (a, b))
        ca, cb = cell(src, da, "f16_f16", "q4_0_q4_0", lg), cell(src, db, "f16_f16", "q4_0_q4_0", lg)
        ra, rb = ratio_lt4(src, da, "f16_f16", "q4_0_q4_0", lg), ratio_lt4(src, db, "f16_f16", "q4_0_q4_0", lg)
        dk = ca["kappa_b"] - cb["kappa_b"]
        put(f"p5.{key}.dkappa", ca["kappa"] - cb["kappa"], dk)
        if ci(dk)[0] <= 0 or ra is None or rb is None:
            put(f"p5.{key}", None, verdict="manipulation_failed" if ci(dk)[0] <= 0 else "undefined", undefined_for=[m for m, x in ((a, ra), (b, rb)) if x is None])
        else:
            d = ra[1] - rb[1]
            put(f"p5.{key}", ra[0] - rb[0], d, verdict=rule(*ci(d)), ratio_base=ra[0], ratio_adapted=rb[0], src=f"{SRC[src][:7]}:{da} and {db}")
    # P1-P4 for Bulgarian on flores11 (second registered set of T53, primary set of C5 for 27B)
    bg = [m for m in MODELS_ON if m.startswith(("gemma-2", "mamaylm-gemma-2", "bggpt"))]
    for rot in ("on", "off"):
        v = {k: {} for k in ("p1", "p2", "p3", "p4")}
        for m in bg:
            s = find(m, rot, corpus="flores11")
            if s is None:
                continue
            b = {k: ec(s, k, "bg")["R_b"] for k in KVS[:-1]}
            lo, hi = ci(b["q8_0_q8_0"])
            v["p1"][m] = "confirmed" if lo >= -.2 and hi <= .2 else "refuted" if lo > .2 or hi < -.2 else "inconclusive"
            v["p2"][m] = rule(*ci(b["q4_0_q4_0"]))
            v["p3"][m] = rule(*ci(b["f16_q4_0"] - b["q4_0_f16"]))
            v["p4"][m] = rule(*ci(b["q8_0_q4_0"] - b["q4_0_q8_0"]))
        for k in v:
            tally(f"bgset.{k}.{rot}", v[k])
    # numerical replicate of T53: Qwen2.5-1.5B with F16 weights
    q8, f16 = find("qwen2.5-1.5b", "on"), find("qwen2.5-1.5b", "on", "f16")
    rep = {}
    for tag, s in (("q8_0", q8), ("f16", f16)):
        b = {k: ec(s, k)["R_b"] for k in KVS[:-1]}
        rep[tag] = [rule(*ci(x)) for x in (b["q4_0_q4_0"], b["f16_q4_0"] - b["q4_0_f16"], b["q8_0_q4_0"] - b["q4_0_q8_0"])]
    put("replicate.qwen2.5-1.5b", "stable" if rep["q8_0"] == rep["f16"] else "unstable", rules=["P2", "P3", "P4"], **rep)
    # P12a, P12b: English loss below 5 % with q4_0 keys
    for tag, ms in (("a", ["qwen3-8b-base-nobos", "olmo-2-1124-7b", "gemma-3-12b-it", "mamaylm-gemma-3-12b-it-v1.0", "lapa-12b-pt"]), ("b", ["llama-3.1-8b", "mistral-7b-v0.3", "eurollm-9b-instruct"])):
        for rot, dev in (("on", "cuda"), ("off", "cuda-norot")):
            v, up = {}, {}
            for m in ms:
                for cfg in ("q4_0_f16", "q4_0_q4_0"):
                    lo, hi = ci(cell("survey", sv(m, dev=dev), "f16_f16", cfg)["rel_en_b"])
                    v[f"{m} {cfg}"], up[f"{m} {cfg}"] = "confirmed" if hi < 5 else "refuted" if lo >= 5 else "inconclusive", hi
            tally(f"p12{tag}.{rot}", v, models=len(ms), largest_upper_bound=max(up.values()), at=max(up, key=up.get))
    # P12d: cells of FLORES-32 with at least 1 % English loss, one verdict per cell
    for rot in ("on", "off"):
        v = {f"{s['model']}.{s['w']} {k}": rule(*ci(c["R_b"])) for s in SETS if s["src"] == "survey" and s["corpus"] == F32 and s["rot"] == rot and s["dev"] == "cuda" and s["model"] != "qwen3-8b-base" for k in KVS for c in [ec(s, k)] if c and c["rel_en"] >= 1}
        tally(f"p12d.{rot}", v)
    # P12e: weights x cache
    for tag, wq, wb in (("q4_k_m", "q4_k_m", "q8_0"), ("q3_k_m", "q3_k_m", "f16")):
        v, per, inter = {}, {}, {}
        for m in SURVEY12:
            hi_, lo_ = cell("survey", sv(m, wq), "f16_f16", "q4_0_q4_0"), cell("survey", sv(m, wb), "f16_f16", "q4_0_q4_0")
            if hi_ is None or lo_ is None:
                continue
            d = hi_["R_b"] - lo_["R_b"]
            v[m] = "confirmed" if ci(d)[0] >= 0 else "refuted" if ci(d)[1] < 0 else "inconclusive"
            per[m] = [hi_["R"] - lo_["R"], *ci(d)]
            R = {}
            for name, w, cfg in (("both", wq, "q4_0_q4_0"), ("weights", wq, "f16_f16"), ("cache", wb, "q4_0_q4_0")):
                x = {}
                for lg in ("en", "uk"):
                    a, b = score("survey", f"{sv(m, wb)}/f16_f16_{lg}.txt")["nll"], score("survey", f"{sv(m, w)}/{cfg}_{lg}.txt")["nll"]
                    x[lg] = (100 * (b - a).sum() / a.sum(), 100 * bs(b - a) / bs(a))
                R[name] = [x["uk"][i] - x["en"][i] for i in (0, 1)]
            i_b = R["both"][1] - R["weights"][1] - R["cache"][1]
            inter[m] = [R["both"][0] - R["weights"][0] - R["cache"][0], *ci(i_b)]
        tally(f"p12e.{tag}", v, per_model=per, base=wb, registered=tag == "q4_k_m")
        put(f"p12e.{tag}.interaction", [min(x[0] for x in inter.values()), max(x[0] for x in inter.values())], n=len(inter), ci_above0=[m for m, x in inter.items() if x[1] > 0], ci_below0=[m for m, x in inter.items() if x[2] < 0], per_model=inter)
    # P12f: ternary against full-precision Spectra weights, q4_0/q4_0
    v, per, R = {}, {}, {}
    for size in ("1.5b", "2.4b"):
        for name, dev, w in (("cuda_q8", "cuda", "q8_0"), ("cpu_tq2", "cpu-avx2-kaggle", "tq2_0"), ("cpu_q8", "cpu-avx2-kaggle", "q8_0")):
            dt, df = sv(f"spectra-trilm-{size}", w, dev), sv(f"spectra-floatlm-{size}", "q8_0", dev)
            a, b = ratio_lt4("survey", dt, "f16_f16", "q4_0_q4_0"), ratio_lt4("survey", df, "f16_f16", "q4_0_q4_0")
            k = f"{size}.{name}"
            R[k] = [cell("survey", x, "f16_f16", "q4_0_q4_0")["R"] for x in (dt, df)]
            if a is None or b is None:
                v[k] = "undefined"
                continue
            d = a[1] - b[1]
            v[k], per[k] = rule(*ci(d)), [a[0] - b[0], *ci(d)]
    tally("p12f", v, per_pair=per, R_trilm_floatlm=R)
    # M1, M1h: does the rotation remove the collapse (simulator)?  M2: is the collapse specific to models named Qwen (engine)?
    broken = lambda c: ci(c["rel_en_b"])[0] > 10 and ci(c["rel_l_b"])[0] > 10  # noqa: E731
    for m in ("qwen2.5-1.5b", "qwen2.5-0.5b"):
        d = f"{GB}/sim/{m}.cpu.legacy32"
        A = cell("ggml", d, "ggml_f16_f16", "ggml_q4_0_f16")
        for tag, B in (("m1", cell("ggml", d, "ggml_f16_f16", "ggml_q4_0_f16_rot")), ("m1h", cell("ggml", d + ".hada", "ggml_f16_f16", "ggml_q4_0_f16_hada"))):
            put(f"{tag}.{m}", "refuted" if broken(B) else "confirmed" if broken(A) else "inconclusive", rel_en_rotated=B["rel_en"], rel_en_plain=A["rel_en"])
    rows = {f"{s['model']}.{s['dev']}.{s['w']}": broken(ec(s, "q4_0_f16")) for s in SETS if s["corpus"] == F32 and s["rot"] == "on" and ec(s, "q4_0_f16") and
            ((s["src"] == "realkv" and s["w"] in ("q8_0", "f16") and s["model"] in MODELS_ON and s["model"] != "qwen2.5-7b") or (s["src"] == "survey" and s["w"] == "q8_0"))}
    m2 = lambda q: "confirmed" if all(x == k.startswith("qwen") for k, x in q.items()) else "refuted"  # noqa: E731
    put("m2", m2(rows), n=len(rows), without_survey=m2({k: x for k, x in rows.items() if k.startswith(("qwen2.5", "eurollm-1.7b", "gemma-2", "mamaylm-gemma-2", "bggpt"))}), qwen_named_without_collapse=[k for k, x in rows.items() if k.startswith("qwen") and not x], other_with_collapse=[k for k, x in rows.items() if x and not k.startswith("qwen")])


def block12_e11():
    """E11 rules S1, S2, S3. Set "as_run": the 33 cells of the project's e11_cells.csv, every number recomputed from the score files. Set "full": the same plus the engine cells committed later."""
    rows, worst = [], 0.0
    kv = {"flores32_h3": ("a2", "results/2026-11-24_agent2/H3/scores", {"qwen2.5-1.5b": "qwen"}), "flores32_h4": ("a2", "results/2026-12-17_agent2/H4/scores", {"smollm2-1.7b": "smollm2"}), "flores32_h5": ("colab", f"{KL}/h5/scores", {})}
    for r in csv.DictReader(io.StringIO(G.read("survey", f"{SV}/e11_cells.csv").decode())):
        if r["source"] == "t30_tenzo_cpp":
            q = {(lg, k): score("survey", f"results/2026-11-19_overnight/ppl_kv_v2{sfx}/{k}.txt") for lg, sfx in (("en", ""), ("uk", "_uk")) for k in ("fp32", r["kv_config"])}
            rel, B, n = {}, {}, {}
            for lg in ("en", "uk"):
                x, y = q[lg, "fp32"], q[lg, r["kv_config"]]
                D = y["nll"] - x["nll"]
                rel[lg] = (100 * D.sum() / x["nll"].sum(), 100 * D[idx(len(D))].sum(1) / x["nll"][idx(len(D))].sum(1))
                B[lg], n[lg] = x["nll"].sum(), x["n"].sum()
            c = dict(rel_en=rel["en"][0], rel_l=rel["uk"][0], R=rel["uk"][0] - rel["en"][0], R_b=rel["uk"][1] - rel["en"][1], kappa=(B["uk"] / n["uk"]) / (B["en"] / n["en"]), phi=1.0)
        elif r["source"] == "repo_scores":
            src, root, names = kv[r["corpus"]]
            c = cell(src, f"{root}/{names.get(r['model'], r['model'])}", "fp", r["kv_config"], r["language"])
        else:
            src, root = ("survey", SV) if r["source"] == "table_survey.csv" else ("realkv", RK)
            dev = ("cuda" if "cuda" in r["engine_backend"] else "cpu") + ("-norot" if "rot_off" in r["engine_backend"] else "")
            c = cell(src, f"{root}/scores/{r['corpus']}/{r['model']}.{dev}.{r['wtype']}", "f16_f16", r["kv_config"].replace("/", "_"), r["language"])
        lo, hi = ci(c["R_b"])
        worst = max(worst, *(abs(float(r[k]) - x) for k, x in (("rel_en_pp", c["rel_en"]), ("rel_l_pp", c["rel_l"]), ("R_pp", c["R"]), ("R_pp_lo", lo), ("R_pp_hi", hi), ("kappa", c["kappa"]), ("phi", c["phi"]))))
        rows.append((r["model"], r["engine_backend"], c, r["seen_prior"] != "True", r["engine_rot_group"]))
    put("e11.recount_max_diff", worst, rows=len(rows))
    have = {id(c) for _, _, c, *_ in rows}
    more = []
    for s in SETS:
        if s["src"] in ("ggml", "colab") and s["model"] != "qwen2.5-7b":
            for k in KVS:
                for lg in ("uk",) if s["corpus"] == F32 and s["model"] not in E13S else ("bg",) if s["corpus"] != F32 else ("uk", "de", "bg", "pl", "cs", "tr", "el"):
                    c = cell("ggml", s["d"].replace("main7", "el"), "f16_f16", k, lg) if lg == "el" else ec(s, k, lg)
                    if c and c["rel_en"] >= 1 and id(c) not in have:
                        more.append((s["model"], f"llama.cpp_{'cuda' if 'cuda' in s['dev'] else 'cpu'}_rot_{s['rot']}", c, False, f"llama.cpp_rot_{s['rot']}"))

    def ols(rr):
        X = np.array([[1, math.log(c["kappa"]), math.log(c["phi"])] for _, _, c, *_ in rr])
        return X, np.array([math.log(c["rel_l"] / c["rel_en"]) for _, _, c, *_ in rr])

    def cv(key, rr, g):
        res = {}
        for x in sorted({r[g] for r in rr}):
            tr, te = [r for r in rr if r[g] != x], [r for r in rr if r[g] == x]
            X, y = ols(tr)
            if len(tr) < 3 or np.linalg.matrix_rank(X) < 3:
                continue
            Z, z = ols(te)
            a, b = np.abs(z - Z @ np.linalg.lstsq(X, y, rcond=None)[0]).mean(), np.abs(z - y.mean()).mean()
            res[x] = [float(a), float(b)]
        k = sum(a < b for a, b in res.values())
        f = k / len(res)
        put(key, "confirmed" if f >= 2 / 3 else "refuted" if f < .5 else "inconclusive", beats_null=k, n=len(res), mae_model_null=res)

    for tag, rr in (("as_run", rows), ("as_run.unseen", [r for r in rows if r[3]]), ("full", rows + more)):
        k = sum(r[2]["R"] > 0 and ci(r[2]["R_b"])[0] > 0 for r in rr)
        put(f"e11.s1.{tag}", "confirmed" if k / len(rr) >= .8 else "refuted" if k / len(rr) < .5 else "inconclusive", k=k, n=len(rr), models=len({r[0] for r in rr}), qwen25=sum(r[0].startswith("qwen2.5") for r in rr))
        rr = [r for r in rr if r[2]["rel_l"] > 0]
        X, y = ols(rr)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        names = sorted({r[0] for r in rr})
        pick = np.random.default_rng(0).integers(0, len(names), size=(BOOT, len(names)))
        W = mult(pick, len(names))[:, [names.index(r[0]) for r in rr]]
        _, pt = np.unique(X.round(9), axis=0, return_inverse=True)
        few = ((W @ np.eye(pt.max() + 1)[pt.ravel()]) > 0).sum(1) < 3
        XX = np.einsum("bi,ij,ik->bjk", W, X, X)
        few |= np.linalg.svd(XX, compute_uv=False)[:, 2] < 1e-9 * np.linalg.svd(XX, compute_uv=False)[:, 0]  # collinear resample
        draws = np.linalg.solve(XX[~few], np.einsum("bi,ij,i->bj", W[~few], X, y)[..., None])[..., 0]
        lo, hi = ci(draws[:, 1])
        lo2, hi2 = ci(draws[:, 2])
        put(f"e11.s2.{tag}.kappa", beta[1], lo=lo, hi=hi, verdict=rule(lo, hi), valid_resamples=len(draws), n=len(rr), models=len(names))
        put(f"e11.s2.{tag}.phi", beta[2], lo=lo2, hi=hi2)
        cv(f"e11.s3.model.{tag}", rr, 0)
        if tag != "as_run.unseen":
            cv(f"e11.s3.engine.{tag}", rr, 1)
            cv(f"e11.s3.rotgroup.{tag}", rr, 4)


LINE = {"qwen3-8b-base-nobos": "qwen3", "olmo-2-1b": "olmo-2", "olmo-2-1124-7b": "olmo-2", "eurollm-1.7b": "eurollm", "eurollm-9b-instruct": "eurollm", "gemma-2-9b": "gemma-2", "gemma-2-27b": "gemma-2",
        "spectra-1.5b": "spectra", "spectra-2.4b": "spectra"}
NAMED_UK = ["mamaylm-gemma-2-9b-it-v0.1", "mamaylm-gemma-3-12b-it-v1.0", "lapa-12b-pt", "eurollm-1.7b", "eurollm-9b-instruct", "qwen3-8b-base-nobos"]  # sources: AUDIT_PROTOCOL.md, S1
BUILT_UK = NAMED_UK[:3]
CFG5 = ("q8_0_q8_0", "q8_0_q4_0", "f16_q4_0", "q4_0_f16", "q4_0_q4_0")


def fam_of(m):
    return FAMILY.get(m, m)


def line_of(m):
    return LINE.get(fam_of(m), fam_of(m))


def cluster_mean(cells, group=None, by_cluster=False):
    """cells [(model, value, bootstrap)] -> mean, bootstrap of the mean (clusters of group() resampled, default_rng(1)), clusters; by_cluster: clusters, not models, have equal weight"""
    g = group or (lambda m: m)
    if by_cluster:
        d = {}
        for m, v, b in cells:
            d.setdefault(g(m), []).append((v, b))
        cells, g = [(u, float(np.mean([v for v, _ in x])), np.mean([b for _, b in x], 0)) for u, x in sorted(d.items())], lambda m: m
    names = [g(m) for m, *_ in cells]
    u = sorted(set(names))
    v = float(np.mean([x for _, x, _ in cells]))
    if len(u) < 5:
        return v, None, len(u)
    M = mult(np.random.default_rng(1).integers(0, len(u), size=(BOOT, len(u))), len(u))[:, [u.index(n) for n in names]]
    return v, (M * np.stack([b for *_, b in cells], 1)).sum(1) / M.sum(1), len(u)


def put_group(key, cells, unit, **kw):
    v, b, k = cluster_mean(cells, fam_of)
    _, bm, _ = cluster_mean(cells)
    ivs = [ci(b_) for *_, b_ in cells]
    put(key, v, b, unit=unit, n=len(cells), families=k, median=float(np.median([x for _, x, _ in cells])), models_ci=ci(bm) if bm is not None else None,
        ci_above0=sum(lo > 0 for lo, _ in ivs), ci_below0=sum(hi < 0 for _, hi in ivs), positive=sum(x > 0 for _, x, _ in cells), negative=sum(x < 0 for _, x, _ in cells), **kw)


def nats(c, n_en, n_l):
    """extra loss in millinats per unit (characters, tokens) and in nats per window, L minus EN, with bootstrap"""
    f = lambda D, n: (1000 * D.sum() / n.sum(), 1000 * bs(D) / bs(n))  # noqa: E731
    (e, eb), (l, lb) = f(c["D_en"], n_en), f(c["D_l"], n_l)
    return dict(en=(e, eb), l=(l, lb), G=(l - e, lb - eb))


def block13_reviews():
    """M10, M12, S1, S11 of paper/internal_reviews.md; rules fixed in AUDIT_PROTOCOL.md (addendum of 2026-12-22) before the numbers"""
    out = [m for m in MODELS_ON if not m.startswith("qwen2.5")]
    C = {rot: {cfg: {m: ec(find(m, rot), cfg) for m in out if find(m, rot)} for cfg in CFG5} for rot in ("on", "off")}
    tri = lambda d, k: [(m, c[k], c[k + "_b"]) for m, c in d.items() if c]  # noqa: E731
    # ---- M10
    for rot in ("on", "off"):
        cc = tri(C[rot]["q4_0_q4_0"], "R")
        for gname, g in (("family", fam_of), ("line", line_of)):
            rows = {}
            for u in sorted({g(m) for m, *_ in cc}):
                left = [t for t in cc if g(t[0]) != u]
                v, b, k = cluster_mean(left, g)
                rows[u] = (v, *ci(b), float(np.median([x for _, x, _ in left])))
                put(f"loo.{rot}.{gname}.{u}", v, b, unit="pp", n=len(left), clusters=k, median=rows[u][3])
            lo_u, hi_u = min(rows, key=lambda u: rows[u][0]), max(rows, key=lambda u: rows[u][0])
            verdict = "holds" if all(r[1] > 0 for r in rows.values()) else "sign holds" if all(r[0] > 0 for r in rows.values()) else "depends on one family"
            put(f"loo.{rot}.{gname}", verdict, n=len(rows), n_above0=sum(r[1] > 0 for r in rows.values()), includes0=[u for u, r in rows.items() if r[1] <= 0], min_mean=rows[lo_u][0], min_without=lo_u, max_mean=rows[hi_u][0], max_without=hi_u,
                min_lo=min(r[1] for r in rows.values()), min_median=min(r[3] for r in rows.values()), max_median=max(r[3] for r in rows.values()))
            v, b, k = cluster_mean(cc, g, by_cluster=True)
            put(f"equal.{rot}.{gname}", v, b, unit="pp", clusters=k)
    # ---- M12
    w = json.loads(G.read("realkv", "results/2026-11-24_agent2/H3/flores_windows_meta.json"))["windows"]
    ch = {lg: np.array([x[f"{lg}_chars"] for x in w], float) for lg in ("en", "uk")}
    put("chars.flores32", int(ch["uk"].sum()), en=int(ch["en"].sum()), ratio=float(ch["uk"].sum() / ch["en"].sum()))
    one_ = np.ones(len(w))
    base = {}
    for rot in ("on", "off"):
        for cfg in CFG5:
            acc = {k: [] for k in ("char", "window", "token")}
            parts = {"en": [], "l": []}
            for m in MODELS_ON:
                s = find(m, rot)
                c = ec(s, cfg) if s else None
                if not c:
                    continue
                tk = {lg: score(s["src"], f"{s['d']}/f16_f16_{lg}.txt")["n"].astype(float) for lg in ("en", "uk")}
                r = {"char": nats(c, ch["en"], ch["uk"]), "window": nats(c, one_, one_), "token": nats(c, tk["en"], tk["uk"])}
                for u, x in r.items():
                    sc = 1000 if u == "window" else 1
                    put(f"nats.{rot}.{m}.{cfg}.{u}.G", x["G"][0] / sc, x["G"][1] / sc, unit="nats per window" if sc > 1 else f"mnat per {u}", en=float(x["en"][0] / sc), uk=float(x["l"][0] / sc))
                    if m in out:
                        acc[u].append((m, x["G"][0] / sc, x["G"][1] / sc))
                if m in out:
                    for lg in ("en", "l"):
                        parts[lg].append((m, *r["char"][lg]))
                base[rot, m] = (c["B_en"].sum() / ch["en"].sum(), c["B_l"].sum() / ch["uk"].sum())
            for u, cells in acc.items():
                put_group(f"nats.mean.{rot}.{cfg}.{u}", cells, "nats per window" if u == "window" else f"mnat per {u}")
            for lg, t in (("en", "en"), ("l", "uk")):
                put_group(f"nats.mean.{rot}.{cfg}.char.{t}", parts[lg], "mnat per char")
            if cfg == "q4_0_q4_0":
                lo, hi = NUM[f"nats.mean.{rot}.{cfg}.char"]["lo"], NUM[f"nats.mean.{rot}.{cfg}.char"]["hi"]
                put(f"nats.verdict.{rot}", "the sign does not depend on the relative measure" if lo > 0 else "it reverses" if hi < 0 else "not established in nats",
                    sign_differs=[m for m, g_, _ in acc["char"] if (g_ > 0) != (C[rot][cfg][m]["R"] > 0)])
    for m in MODELS_ON:
        put(f"base_char.{m}", base["on", m][1], en=float(base["on", m][0]), unit="nats per character, f16/f16, Ukrainian")
    put("base_char.uk_above_en", sum(base["on", m][1] > base["on", m][0] for m in out), n=len(out), lower=[m for m in out if base["on", m][1] <= base["on", m][0]])
    # ---- S1
    med = float(np.median([base["on", m][1] for m in out]))
    low = [m for m in out if base["on", m][1] <= med]
    put("s1.split", med, lower_loss=low, unit="nats per character")
    for rot in ("on", "off"):
        D = C[rot]["q4_0_q4_0"]
        for name, A in (("declared", NAMED_UK), ("measured", low)):
            grp = {"in": {m: c for m, c in D.items() if m in A}, "out": {m: c for m, c in D.items() if m not in A}}
            for side, d in grp.items():
                for k, u in (("R", "pp"), ("rel_en", "%"), ("rel_l", "%")):
                    put_group(f"s1.{rot}.{name}.{side}.{k}", tri(d, k), u, models=sorted(d))
            x = NUM[f"s1.{rot}.{name}.in.R"]
            put(f"s1.{rot}.{name}", "not established" if "lo" not in x else "present" if x["lo"] > 0 else "absent" if x["lo"] >= -.2 and x["hi"] <= .2 else "not established")
            cc = tri(D, "R")
            u = sorted({fam_of(m) for m, *_ in cc})
            M = mult(np.random.default_rng(1).integers(0, len(u), size=(BOOT, len(u))), len(u))[:, [u.index(fam_of(m)) for m, *_ in cc]]
            b, isin = np.stack([b_ for *_, b_ in cc], 1), np.array([m in A for m, *_ in cc])
            with np.errstate(invalid="ignore"):
                diff = (M * b)[:, isin].sum(1) / M[:, isin].sum(1) - (M * b)[:, ~isin].sum(1) / M[:, ~isin].sum(1)
            put(f"s1.{rot}.{name}.diff", NUM[f"s1.{rot}.{name}.in.R"]["v"] - NUM[f"s1.{rot}.{name}.out.R"]["v"], diff, unit="pp", dropped=int((~np.isfinite(diff)).sum()))
        for name, A in (("declared_no_qwen3", NAMED_UK[:-1]), ("built", BUILT_UK)):
            put_group(f"s1.{rot}.{name}.R", tri({m: c for m, c in D.items() if m in A}, "R"), "pp")
    # ---- S11
    w = json.loads(G.read("survey", "results/2026-11-26_agent2/H2/flores11_meta.json"))["windows"]
    ch = {lg: np.array([x["langs"][lg]["chars"] for x in w], float) for lg in ("en", "uk", "bg", "pl", "cs", "de")}
    for cfg in ("q8_0_q8_0", "q8_0_q4_0", "q4_0_q4_0"):
        X = {}
        for lg in ("uk", "bg", "pl", "cs", "de"):
            X[lg] = {m: cell("survey", f"{SV}/scores/flores11/{m}.cuda.q8_0", "f16_f16", cfg, lg) for m in SURVEY12}
            for m, c in X[lg].items():
                put_cell(f"slav.{m}.{cfg}.{lg}", c)
            for k, u in (("R", "pp"), ("rel_l", "%")):
                put_group(f"slav.mean.{cfg}.{lg}.{k}", tri(X[lg], k), u, phi=float(np.mean([c["phi"] for c in X[lg].values()])))
            put_group(f"slav.mean.{cfg}.{lg}.char", [(m, *nats(c, ch["en"], ch[lg])["G"]) for m, c in X[lg].items()], "mnat per char")
        put_group(f"slav.mean.{cfg}.en.rel_en", tri(X["uk"], "rel_en"), "%")
        for lg in ("bg", "pl", "cs", "de"):
            put_group(f"slav.diff.{cfg}.{lg}", [(m, X[lg][m]["R"] - X["uk"][m]["R"], X[lg][m]["R_b"] - X["uk"][m]["R_b"]) for m in SURVEY12], "pp, minus Ukrainian")
        # NOT in the rules, added after S11 was seen: the same 12 models on the 32 windows of the main table, next to the 48 other windows (independent window draws, the same family draws)
        F = {m: ec(find(m, "on"), cfg) for m in SURVEY12}
        for k, u in (("R", "pp"), ("rel_en", "%"), ("rel_l", "%")):
            put_group(f"rep.f32.{cfg}.{k}", tri(F, k), u)
            put_group(f"rep.diff.{cfg}.{k}", [(m, X["uk"][m][k] - F[m][k], X["uk"][m][k + "_b"] - F[m][k + "_b"][np.random.default_rng(2).permutation(BOOT)]) for m in SURVEY12], u + ", 48 other windows minus 32 main windows",
                      note="added after S11 was seen")
            both = [(m, (X["uk"][m][k] * X["uk"][m]["N"] + F[m][k] * F[m]["N"]) / 80, (X["uk"][m][k + "_b"] * 48 + F[m][k + "_b"][np.random.default_rng(2).permutation(BOOT)] * 32) / 80) for m in SURVEY12]
            put_group(f"rep.both.{cfg}.{k}", both, u + ", 80 windows, sets weighted by windows", note="added after S11 was seen")
        for src, root, m in [("realkv", RK, x) for x in ("gemma-2-9b-it.cuda", "mamaylm-gemma-2-9b-it-v0.1.cuda", "bggpt-gemma-2-9b-it-v1.0.cuda")] + [("colab", CL, x) for x in ("gemma-2-27b-it.cuda-a100", "bggpt-gemma-2-27b-it-v1.0.cuda-a100")]:
            put_cell(f"slav.{m.split('.cuda')[0]}.{cfg}.bg", cell(src, f"{root}/scores/flores11/{m}.q8_0", "f16_f16", cfg, "bg"))


def block14_length():
    """NOT in the rules, added after C62 was seen: the 48 windows are longer than the 32, does length explain the lost gap? Token counts and the size of the bits effect one could expect"""
    q = "q4_0_q4_0"
    a = json.loads(G.read("realkv", "results/2026-11-24_agent2/H3/flores_windows_meta.json"))["windows"]
    b = json.loads(G.read("survey", "results/2026-11-26_agent2/H2/flores11_meta.json"))["windows"]
    n32, n48 = (np.mean([x["en_chars"] for x in a]), np.mean([x["langs"]["en"]["chars"] for x in b]))
    put("len.f32", float(n32), sentences=[a[0]["sent_start"], a[-1]["sent_end"]], per_window=float(np.mean([x["n_sents"] for x in a])), unit="English characters per window")
    put("len.f48", float(n48), sentences=[b[0]["sent_start"], b[-1]["sent_end"]], per_window=float(np.mean([x["n_sents"] for x in b])), unit="English characters per window")

    def part(where, m, lo, hi):
        s = find(m, "on")
        src, d = ("survey", f"{SV}/scores/flores11/{m}.cuda.q8_0") if where == "f48" else (s["src"], s["d"])
        r = {}
        for lg in ("en", "uk"):
            x, y = one(src, d, "f16_f16", q, lg)
            cut = lambda z: np.array([-w[int(lo * len(w)):int(hi * len(w))].sum() for w in z["lp"]])  # noqa: E731
            B, C = cut(x), cut(y)
            r[lg] = 100 * (C - B).sum() / B.sum(), 100 * bs(C - B) / bs(B)
        return r
    f = n32 / n48
    for name, where, lo, hi in [("f48.start", "f48", 0, f), ("f48.end", "f48", f, 1)] + [(f"{w}.quarter{i + 1}", w, i / 4, (i + 1) / 4) for w in ("f32", "f48") for i in range(4)]:
        X = {m: part(where, m, lo, hi) for m in SURVEY12}
        put_group(f"part.{name}.R", [(m, x["uk"][0] - x["en"][0], x["uk"][1] - x["en"][1]) for m, x in X.items()], "pp", share=[float(lo), float(hi)], note="added after C62 was seen")
        for lg in ("en", "uk"):
            put_group(f"part.{name}.rel_{lg}", [(m, *x[lg]) for m, x in X.items()], "%")
    # how many windows the average needs: the 12 models share the windows, so window noise does not average out over models
    fixed = {}
    for w, n in (("f32", 32), ("f48", 48)):
        x = {m: part(w, m, 0, 1) for m in SURVEY12}
        for name, S in (("all12", SURVEY12), ("no_qwen3", [m for m in SURVEY12 if not m.startswith("qwen3")])):
            v = float(np.mean([x[m]["uk"][0] - x[m]["en"][0] for m in S]))
            b_ = np.mean([x[m]["uk"][1] - x[m]["en"][1] for m in S], 0)
            se = float(b_.std())
            fixed[w, name] = v, b_
            put(f"power.{w}.{name}", v, b_, unit="pp, mean R of these fixed models, windows resampled jointly", n=len(S), se=se, windows_for_01=int(np.ceil(n * (2.8 * se / .1) ** 2)), windows_for_02=int(np.ceil(n * (2.8 * se / .2) ** 2)),
                note="windows for 80 % power at 5 %, two-sided, normal approximation, these models only; added after C62 was seen")
    for name in ("all12", "no_qwen3"):
        (v3, b3), (v4, b4) = fixed["f32", name], fixed["f48", name]
        put(f"power.diff.{name}", v4 - v3, b4 - b3[np.random.default_rng(2).permutation(BOOT)], unit="pp, 48 windows minus 32, fixed models, windows resampled", note="added after C62 was seen")
    healthy = [m for m in MODELS_ON if m not in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b")]
    t = {m: ec(find(m, "on"), q)["phi"] for m in healthy}
    put("tokens.uk_en", float(np.median(list(t.values()))), n=len(t), min=float(min(t.values())), max=float(max(t.values())), min_model=min(t, key=t.get), max_model=max(t, key=t.get), unit="Ukrainian tokens per English token, same text, median of models without a collapse")
    for name in ("f32", "f48"):
        x = [part(name, m, 0, 1) for m in SURVEY12]
        d = 0.5 * math.log2(np.mean([y["uk"][0] for y in x]) / np.mean([y["en"][0] for y in x]))
        put(f"dbits.{name}", d, share=100 * d / 4.5, unit="bits, IF loss is proportional to 4^-bits; not a measurement; share = % of the 4.5 bits per element of q4_0")
    neg = [m for m in healthy if min(ec(find(m, "on"), q)["rel_en"], ec(find(m, "on"), q)["rel_l"]) <= 0]
    put("dbits.nonpositive", len(neg), n=len(healthy), models=neg, unit="models whose English or Ukrainian loss at q4_0/q4_0 is not positive, so bits at equal loss are undefined")


def block5_corr():
    noq = lambda rr: [r for r in rr if not r[0].startswith("qwen2.5")]  # noqa: E731
    # set A: the 103 rows of M3
    v = json.loads(G.read("ggml", f"{GB}/verdict_bridge.json"))["M3"]
    A, worst = [], 0.0
    for p in v["points"]:
        m, lab = p["model"], p["label"]
        if lab.startswith("simulator"):
            sch = lab.split()[1].replace(":", "_")
            c = cell("ggml", f"{GB}/sim/{m}.cpu.legacy32{'.hada' if 'hada' in sch else ''}", "ggml_f16_f16", sch)
            kind = "sim"
        else:
            key, kv = re.search(r"(\S+\.\S+\.\S+) (\S+/\S+?)(?: \(rotation off\))?$", lab).groups()
            kv = kv.replace("/", "_")
            kind = "off" if "rotation off" in lab else "on"
            src, d = ("ggml", f"{GB}/engine_norot/{key}") if kind == "off" else ("realkv", f"{RK}/scores/{F32}/{key}") if lab.startswith("T53") else ("survey", f"{SV}/scores/{F32}/{key}")
            c = cell(src, d, "f16_f16", kv)
        worst = max(worst, abs(c["rel_en"] - p["rel_en_pp"]), abs(c["R"] - p["R_pp"]))
        A.append((m, c, kind))
    put("corr.A.recount_max_diff", worst, rows=len(A), reported=v["spearman"], reported_ci=v["ci"], qwen25_rows=sum(m.startswith("qwen2.5") for m, *_ in A))
    a = lambda *k: [(m, c) for m, c, q in A if q in k]  # noqa: E731
    x, y = (np.array([c[k] for _, c in a("on", "off", "sim")]) for k in ("rel_en", "R"))
    rng = np.random.default_rng(0)
    b = spear_w(x, y, mult((rng.integers(0, len(x), len(x)) for _ in range(BOOT)), len(x)))
    put("corr.A.all.row_bootstrap", spear(x, y), b, rows=len(x))
    for name, rr in (("all", a("on", "off", "sim")), ("engine", a("on", "off")), ("engine_on", a("on")), ("engine_off", a("off")), ("sim", a("sim"))):
        corr(f"corr.A.{name}", rr)
        corr(f"corr.A.{name}.noqwen25", noq(rr))
    # set B: every committed engine cell, Q8_0 weights
    def B(rot, weights=("q8_0",), with7b=False):
        return [(s["model"], c) for s in SETS if s["corpus"] == F32 and s["rot"] == rot and s["w"] in weights and (with7b or s["model"] != "qwen2.5-7b") for k in KVS for c in [ec(s, k)] if c]
    allw = ("q8_0", "f16", "q4_k_m", "q3_k_m", "tq2_0")
    for rot in ("on", "off"):
        corr(f"corr.B.engine_{rot}", B(rot))
        corr(f"corr.B.engine_{rot}.with7b", B(rot, with7b=True))
        corr(f"corr.B.engine_{rot}.noqwen25", noq(B(rot)))
        corr(f"corr.B.engine_{rot}.noqwen25.family", noq(B(rot)), fam=True)
        corr(f"corr.B.engine_{rot}.noqwen25.allweights", noq(B(rot, allw)))
        nob = [(m, c) for m, c in noq(B(rot)) if m != "qwen3-8b-base"]
        corr(f"corr.B.engine_{rot}.noqwen25.nobosartefact", nob)
        pts = [(m, ec(find(m, rot), "q4_0_q4_0")) for m in MODELS_ON if m != "qwen2.5-7b" and find(m, rot)]
        corr(f"corr.point.{rot}", pts)
        corr(f"corr.point.{rot}.noqwen25", noq(pts))
        corr(f"corr.point.{rot}.noqwen25.family", noq(pts), fam=True)
        pts = [(m, ec(find(m, rot), "q4_0_f16")) for m in MODELS_ON if m != "qwen2.5-7b" and find(m, rot)]
        corr(f"corr.point.{rot}.Konly.noqwen25", noq(pts))
    four = ["corr.B.engine_on.noqwen25", "corr.B.engine_off.noqwen25", "corr.point.on.noqwen25", "corr.point.off.noqwen25"]
    above = [k for k in four if NUM[k]["lo"] > 0]
    put("corr.criterion", "holds" if len(above) == 4 else "does not hold" if not above else "not established", above0=len(above), n=4, which=above)
    # simulator, GGML types (4 models with OLMo-2-1B)
    simB = [(m, c) for m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "eurollm-1.7b", "olmo-2-1b") for d in sorted({p.rsplit("/", 1)[0] for p in G.ls("ggml", f"{GB}/sim/{m}.")})
            for p in G.ls("ggml", d + "/") if p.endswith("_en.txt") and not p.endswith(("/fp_en.txt", "ggml_f16_f16_en.txt")) for c in [cell("ggml", d, "ggml_f16_f16", p.rsplit("/", 1)[1][:-7])] if c]
    corr("corr.B.sim", simB)
    corr("corr.B.sim.noqwen25", noq(simB))
    # set C: ternary / INT8 simulator
    C = []
    H3, H4 = "results/2026-11-24_agent2/H3/scores", "results/2026-12-17_agent2/H4/scores"
    for m, src, d, base in [("bitnet", "a2", f"{H3}/bitnet", "fp32"), ("eurollm", "a2", f"{H3}/eurollm", "fp"), ("qwen", "a2", f"{H3}/qwen", "fp"), ("smollm2", "a2", f"{H4}/smollm2", "fp"), ("bitnet", "a2", "results/2026-12-17_agent2/H3/scores/bitnet", "fp32")] + \
            [(m, "colab", f"{KL}/h5/scores/{m}", "fp") for m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b")] + [(m, "colab", f"{KL}/h4b/scores/{m}", "fp") for m in ("olmo-2-1b", "olmo-2-7b")]:
        for sch in ("S3_s4r32", "S3V4_s4r32", "S13_s4r32", "tenzo_int8"):
            c = cell(src, d, base, sch) or (cell(src, d, "fp", sch) if base == "fp32" else None)
            if c is None and d.startswith("results/2026-12-17_agent2/H3"):  # the V-bits run stores schemes only; its base is the H3 base
                bs = [score("a2", f"{H3}/bitnet/fp32_{lg}.txt") for lg in ("en", "uk")]
                ss = [score("a2", f"{d}/{sch}_{lg}.txt") for lg in ("en", "uk")]
                if all(ss):
                    for lg, q in zip(("en", "uk"), bs):
                        FILES[("a2", f"{d}/fp32_{lg}.txt")] = q
                    CELLS.pop(("a2", d, "fp32", sch, "uk"), None)
                    c = cell("a2", d, "fp32", sch)
            if c:
                C.append((CLUSTER.get(m, m), c))
                if not d.startswith("results/2026-12-17_agent2/H3") or sch not in ("S3_s4r32", "tenzo_int8", "S13_s4r32"):
                    put_cell(f"tern.{'legacy' if src == 'a2' else 'fp32'}.{CLUSTER.get(m, m)}.{sch}", c)
    corr("corr.C.ternary_sim", C)
    corr("corr.C.ternary_sim.noqwen25", noq(C))
    p = [(m, c) for m, c in C if c["src"].find("/S3_s4r32_") > 0]
    corr("corr.C.S3only", p)
    corr("corr.C.S3only.noqwen25", noq(p))
    # S1 of E11 on the survey cells: rel_EN >= 1, R interval above 0
    q = [(s["model"], s["corpus"], lg, s["w"], s["rot"], k, c) for s in SETS if s["src"] == "survey" for lg in (("uk",) if s["corpus"] == F32 else ("uk", "bg", "pl", "cs", "de")) for k in KVS for c in [ec(s, k, lg)] if c and c["rel_en"] >= 1]
    pos = [t for t in q if ci(t[-1]["R_b"])[0] > 0]
    put("s1.unseen", len(pos), n=len(q), underlying_models=len({CLUSTER.get(t[0], t[0]) for t in q}), R_positive=sum(t[-1]["R"] > 0 for t in q), ci_below0=sum(ci(t[-1]["R_b"])[1] < 0 for t in q), verdict="refuted" if len(pos) / len(q) < .5 else "inconclusive" if len(pos) / len(q) < .8 else "confirmed",
        positive=[f"{t[0]} {t[5]} rot {t[4]}" for t in pos], by_model={m: sum(t[0] == m for t in q) for m in sorted({t[0] for t in q})})
    # not cells but models: q4_0/q4_0 at Q8_0, how many intervals of R are above 0
    for rot in ("on", "off"):
        c = {m: ec(find(m, rot), "q4_0_q4_0") for m in MODELS_ON if m != "qwen2.5-7b" and find(m, rot)}
        put(f"gap.{rot}.q4_0_q4_0", [m for m, x in c.items() if ci(x["R_b"])[0] > 0], n=len(c), below0=[m for m, x in c.items() if ci(x["R_b"])[1] < 0], point_positive=sum(x["R"] > 0 for x in c.values()))


def block6_rot():
    pairs = [m for m in MODELS_ON if find(m, "off")]
    summ = {}
    for cfg in ("q4_0_f16", "q4_0_q4_0", "f16_q4_0", "q8_0_q8_0", "q8_0_q4_0", "q4_0_q8_0"):
        for m in pairs:
            on, off = find(m, "on"), find(m, "off")
            a, b = ec(on, cfg), ec(off, cfg)
            if a is None or b is None:
                continue
            for lg in ("en", "uk"):
                x, y = score(on["src"], f"{on['d']}/f16_f16_{lg}.txt"), score(off["src"], f"{off['d']}/f16_f16_{lg}.txt")
                if not np.array_equal(x["nll"], y["nll"]):
                    FAIL.append(f"rot pair {m} {lg}: f16/f16 bases differ, max window |dNLL| {np.abs(x['nll'] - y['nll']).max():.4f}")
            for k, u in (("rel_en", "%"), ("rel_l", "%"), ("R", "pp")):
                put(f"rot.{m}.{cfg}.d_{k}", a[k] - b[k], a[k + "_b"] - b[k + "_b"], unit=u + " (on - off)", src=f"{a['src']} vs {b['src']}")
            lo, hi = ci(a["R_b"] - b["R_b"])
            summ.setdefault(cfg, {})[m] = "widens" if lo > 0 else "narrows" if hi < 0 else "none"
            lo, hi = ci(a["rel_en_b"] - b["rel_en_b"])
            lo2, hi2 = ci(a["rel_l_b"] - b["rel_l_b"])
            summ.setdefault(cfg + ".en", {})[m] = "raises" if lo > 0 else "lowers" if hi < 0 else "none"
            summ.setdefault(cfg + ".uk", {})[m] = "raises" if lo2 > 0 else "lowers" if hi2 < 0 else "none"
    for cfg, r in summ.items():
        core = {m: v for m, v in r.items() if m != "qwen2.5-7b"}
        put(f"rot.count.{cfg}", {v: sorted(m for m, x in core.items() if x == v) for v in sorted(set(core.values()))}, n=len(core), expected_by_chance=round(.05 * len(core), 2), qwen25_7b=r.get("qwen2.5-7b"))
    s = [(m, c) for c in ("q4_0_f16", "q4_0_q4_0", "f16_q4_0", "q8_0_q8_0") for m, v in summ[c].items() if find(m, "off")["src"] == "survey" and v != "none"]
    put("rot.survey_cells", len(s), n=sum(find(m, "off")["src"] == "survey" for c in ("q4_0_f16", "q4_0_q4_0", "f16_q4_0", "q8_0_q8_0") for m in summ[c]), cells=[f"{m} {c} {summ[c][m]}" for m, c in s])
    # Bulgarian, flores11
    for m in ("gemma-2-9b-it", "mamaylm-gemma-2-9b-it-v0.1", "bggpt-gemma-2-9b-it-v1.0"):
        for cfg in ("q4_0_f16", "q4_0_q4_0"):
            a, b = (ec(find(m, r, corpus="flores11"), cfg, "bg") for r in ("on", "off"))
            put(f"rot.bg.{m}.{cfg}.R_on", a["R"], a["R_b"], unit="pp", src=a["src"])
            put(f"rot.bg.{m}.{cfg}.R_off", b["R"], b["R_b"], unit="pp", src=b["src"])
            put(f"rot.bg.{m}.{cfg}.d_R", a["R"] - b["R"], a["R_b"] - b["R_b"], unit="pp (on - off)")


def over_models(key, cells, unit, fam=False):
    """mean over models; every bootstrap draw resamples the models (or families) and the windows, the same windows for all models. Added after the protocol: exploratory."""
    names = [FAMILY.get(m, m) if fam else m for m, _, _ in cells]
    u = sorted(set(names))
    M = mult(np.random.default_rng(1).integers(0, len(u), size=(BOOT, len(u))), len(u))[:, [u.index(n) for n in names]]
    b = np.stack([x for _, _, x in cells], 1)
    v = np.array([x for _, x, _ in cells])
    put(key, v.mean(), (M * b).sum(1) / M.sum(1), unit=unit, n=len(cells), clusters=len(u), positive=int((v > 0).sum()), negative=int((v < 0).sum()), ci_above0=sum(ci(x)[0] > 0 for *_, x in cells), ci_below0=sum(ci(x)[1] < 0 for *_, x in cells),
        median=float(np.median(v)), note="exploratory, chosen after the protocol and after the per-model table was seen")


def block6b_mean():
    ms = [m for m in MODELS_ON if not m.startswith("qwen2.5")]
    for cfg in ("q4_0_q4_0", "q4_0_f16", "f16_q4_0", "q8_0_q8_0"):
        for rot in ("on", "off"):
            for k in ("R", "rel_en", "rel_l"):
                cc = [(m, c[k], c[k + "_b"]) for m in ms for c in [ec(find(m, rot), cfg)] if c]
                over_models(f"mean.{rot}.{cfg}.{k}", cc, "pp" if k == "R" else "%")
                over_models(f"mean.{rot}.{cfg}.{k}.family", cc, "pp" if k == "R" else "%", fam=True)
        for k in ("R", "rel_en", "rel_l"):
            cc = [(m, a[k] - b[k], a[k + "_b"] - b[k + "_b"]) for m in ms if find(m, "off") for a, b in [(ec(find(m, "on"), cfg), ec(find(m, "off"), cfg))]]
            over_models(f"mean.d.{cfg}.{k}", cc, "pp (on - off)")
            over_models(f"mean.d.{cfg}.{k}.family", cc, "pp (on - off)", fam=True)
    # registered P3 and P4: R(V quantized harder) - R(K quantized harder) > 0; confirmed if the interval is above 0, refuted if below
    for rule, v, k_ in (("p3", "f16_q4_0", "q4_0_f16"), ("p4", "q8_0_q4_0", "q4_0_q8_0")):
        for rot in ("on", "off"):
            verdict, cc = {}, []
            for m in MODELS_ON:
                a, b = ec(find(m, rot), v), ec(find(m, rot), k_)
                if a is None or b is None:
                    continue
                d = a["R_b"] - b["R_b"]
                lo, hi = ci(d)
                put(f"{rule}.{rot}.{m}", a["R"] - b["R"], d, unit="pp, V minus K")
                if m != "qwen2.5-7b":
                    verdict[m] = "confirmed" if lo > 0 else "refuted" if hi < 0 else "inconclusive"
                    if not m.startswith("qwen2.5"):
                        cc.append((m, a["R"] - b["R"], d))
            put(f"{rule}.{rot}", {x: [m for m, y in verdict.items() if y == x] for x in ("confirmed", "inconclusive", "refuted")}, n=len(verdict), **{f"n_{x}": sum(y == x for y in verdict.values()) for x in ("confirmed", "inconclusive", "refuted")})
            over_models(f"mean.{rule}.{rot}", cc, "pp, V minus K")
            over_models(f"mean.{rule}.{rot}.family", cc, "pp, V minus K", fam=True)


def v2_status():
    """status of the reference check of every counted model, as recorded by the project; OLMo-2-1B: the registered V2-lite rule, computed here"""
    st = {}
    for src, path in (("realkv", f"{RK}/table_realkv.csv"), ("survey", f"{SV}/table_survey.csv"), ("colab", f"{CL}/table_realkv.csv")):
        for r in csv.DictReader(io.StringIO(G.read(src, path).decode())):
            if r["wtype"] == "q8_0" and (r["model"] in MODELS_ON):
                st.setdefault(r["model"], set()).add(f"{r['v2_status']} ({r['backend']})")
    q = {}
    for lg in ("en", "uk"):
        a, b = score("ggml", f"{GB}/engine_olmo2/olmo-2-1b.cpu.q8_0/f16_f16_{lg}.txt"), score("ggml", f"{GB}/sim/olmo-2-1b.cpu.fp32/ggml_f16_f16_{lg}.txt")
        q[lg] = float(a["nll"][:4].sum() / b["nll"][:4].sum())
    st["olmo-2-1b"] = {f"{'passed' if all(.99 <= x <= 1.01 for x in q.values()) else 'failed'} (V2-lite, computed here)"}
    for m in E13S:  # B-A6 item 4(e): engine f16/f16 against Hugging Face fp32, windows 0-1, pooled ratio in [0.99, 1.01]
        d, q2 = f"{GB}/e13_s/{m}.cuda.q8_0", {}
        for lg in ("en", "uk"):
            a, b = score("ggml", f"{d}/on/main7/f16_f16_{lg}.txt"), score("ggml", f"{d}/hfref_fp32/fp_{lg}.txt")
            k = len(b["nll"])
            if (a["n"][:k] != b["n"]).any():
                FAIL.append(f"e13s {m} {lg}: token counts of the Hugging Face reference differ")
            q2[lg] = float(a["nll"][:k].sum() / b["nll"].sum())
        g = json.loads(G.read("ggml", f"{GB}/e13_s/gates_{m}.json"))["v2lite"]
        ok = all(.99 <= x <= 1.01 for x in q2.values()) and g["status"] == "pass"
        st[m] = {f"{'passed' if ok else 'failed'} (V2-lite, ratio computed here)"}
        put(f"v2.{m}.hf_ratio", q2["en"], uk=q2["uk"], windows=k, tolerance=[.99, 1.01], src=f"{SRC['ggml'][:7]}:{d}")
    put("v2.status", {m: sorted(v) for m, v in st.items()}, n=len(st), olmo_ratio=q, not_passed=sorted(m for m, v in st.items() if not any(x.startswith("passed") for x in v)))


def block6c():
    block6b_mean()
    v2_status()


def block7_downstream():
    for m, label in (("qwen2.5-1.5b", "1.5b"), ("qwen2.5-7b", "7b")):
        ok, ids = {}, None
        for sch in ("fp", "S3_s4r32", "S3V4_s4r32"):
            for lg in ("en", "uk", "pl", "bg", "cs"):
                raw = G.read("colab", f"{KL}/h6/{m}/{sch}_{lg}.tsv")
                if raw is None:
                    continue
                t = [r.split("\t") for r in raw.decode().splitlines()]
                ids = ids or [r[0] for r in t]
                pick = [int(np.argmax([float(v) for v in r[3:7]])) + 1 for r in t]
                if [r[0] for r in t] != ids or any(p != int(r[2]) for p, r in zip(pick, t)):
                    FAIL.append(f"H6 {m} {sch} {lg}: ids or argmax differ")
                ok[sch, lg] = np.array([p == int(r[1]) for p, r in zip(pick, t)], float)
        bt = {k: bs(v) / len(v) for k, v in ok.items()}
        for (sch, lg), v in ok.items():
            put(f"h6.{label}.acc.{sch}.{lg}", 100 * v.mean(), 100 * bt[sch, lg], unit="%", n=len(v), src=f"{SRC['colab'][:7]}:{KL}/h6/{m}/{sch}_{lg}.tsv")
        for sch in ("S3_s4r32", "S3V4_s4r32"):
            for lg in ("en", "uk", "pl", "bg", "cs"):
                if (sch, lg) not in ok:
                    continue
                put(f"h6.{label}.drop.{sch}.{lg}", 100 * (ok["fp", lg].mean() - ok[sch, lg].mean()), 100 * (bt["fp", lg] - bt[sch, lg]), unit="pp")
                if lg != "en":
                    g = lambda o: (o["fp", lg] - o[sch, lg]) - (o["fp", "en"] - o[sch, "en"])  # noqa: E731
                    put(f"h6.{label}.G.{sch}.{lg}", 100 * g({k: v.mean() for k, v in ok.items()}), 100 * g(bt), unit="pp", boot_share_le0=round(float((g(bt) <= 0).mean()), 4))
    H5 = {}
    for rep, sub in (("", "scores"), (".rep", "replicate")):
        for m in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"):
            d = f"{KL}/h5/{sub}/{m}"
            c = cell("colab", d, "fp", "S3_s4r32")
            r = ratio_lt4("colab", d, "fp", "S3_s4r32")
            H5[m, rep] = (c, r)
            put(f"h5{rep}.{m}.kappa", c["kappa"], c["kappa_b"], src=c["src"])
            put(f"h5{rep}.{m}.ratio_lt4", r[0], r[1])
            put_cell(f"h5{rep}.{m}", c)
        k, q = (lambda m, rep=rep: H5[m, rep][0]), (lambda m, rep=rep: H5[m, rep][1])
        for big, tag in (("qwen2.5-3b", "3b"), ("qwen2.5-7b", "7b")):
            s, mid = "qwen2.5-0.5b", "qwen2.5-1.5b"
            dk, dr, dc = k(s)["kappa_b"] - k(big)["kappa_b"], q(s)[1] - q(big)[1], q(mid)[0] - q(big)[0]
            seq = [s, mid, "qwen2.5-3b"] + ([big] if tag == "7b" else [])
            mono = all(k(a)["kappa"] > k(b)["kappa"] for a, b in zip(seq, seq[1:]))
            A, Bb = mono and ci(dk)[0] > 0, ci(dr)[0] > 0
            ver = "manipulation_failed" if not A else "competence_within_tokenizer" if Bb and dc > 0 else "confounded_with_head_dim" if Bb else "competence_not_supported" if ci(dr)[1] < 0 else "inconclusive"
            put(f"h5{rep}.verdict.{tag}", ver, dkappa=[float(k(s)["kappa"] - k(big)["kappa"]), *ci(dk)], dratio=[float(q(s)[0] - q(big)[0]), *ci(dr)])
    for rep, sub in (("", "scores"), (".rep", "replicate")):
        for m in ("olmo-2-1b", "olmo-2-7b"):
            d = f"{KL}/h4b/{sub}/{m}"
            c, r = cell("colab", d, "fp", "S3_s4r32"), ratio_lt4("colab", d, "fp", "S3_s4r32")
            put(f"h4b{rep}.{m}.kappa", c["kappa"], c["kappa_b"], src=c["src"])
            put(f"h4b{rep}.{m}.ratio_lt4", r[0] if r else None, r[1] if r else None)
            put_cell(f"h4b{rep}.{m}", c)
            lo, hi = ci(r[1])
            put(f"h4b{rep}.verdict.{m}", "uninformative_control" if c["kappa"] < 2.5 else "not_ternary_specific" if r[0] >= 3 and (lo > 2.41 or hi < 1.17) else "ternary_weights" if r[0] <= 2 else "inconclusive")
    H3 = "results/2026-11-24_agent2/H3/scores"
    for m, base, d in (("bitnet", "fp32", f"{H3}/bitnet"), ("eurollm", "fp", f"{H3}/eurollm"), ("qwen", "fp", f"{H3}/qwen"), ("smollm2", "fp", "results/2026-12-17_agent2/H4/scores/smollm2")):
        r, c = ratio_lt4("a2", d, base, "S3_s4r32"), cell("a2", d, base, "S3_s4r32")
        put(f"tern.legacy.{CLUSTER[m]}.ratio_lt4", r[0], r[1])
        put(f"tern.legacy.{CLUSTER[m]}.kappa", c["kappa"], c["kappa_b"])
    H2 = "results/2026-11-26_agent2/H2/scores"
    for m, base in (("bitnet", "fp32"), ("eurollm", "fp")):
        c = {lg: cell("a2", f"{H2}/{m}", base, "S3_s4r32", lg) for lg in "uk bg pl cs de fr es hu el fi".split()}
        put(f"tern.legacy.{CLUSTER[m]}.flores11.R", [round(min(x["R"] for x in c.values()), 4), round(max(x["R"] for x in c.values()), 4)], n=len(c), ci_above0=sum(ci(x["R_b"])[0] > 0 for x in c.values()), per_lang={k: [round(x["R"], 3), *[round(q, 3) for q in ci(x["R_b"])]] for k, x in c.items()})
    # BitNet, flores11: one English window carries most of rel_EN; the ten R again without it
    c = {lg: cell("a2", f"{H2}/bitnet", "fp32", "S3_s4r32", lg) for lg in "uk bg pl cs de fr es hu el fi".split()}
    w = int(np.argmax(np.abs(c["uk"]["D_en"])))
    keep = np.arange(c["uk"]["N"]) != w
    rel = lambda D, B: (100 * D[keep].sum() / B[keep].sum(), 100 * bs(D[keep]) / bs(B[keep]))  # noqa: E731
    en = rel(c["uk"]["D_en"], c["uk"]["B_en"])
    res = {lg: (lambda q: [q[0] - en[0], *ci(q[1] - en[1])])(rel(x["D_l"], x["B_l"])) for lg, x in c.items()}
    put("tern.legacy.bitnet-2b.flores11.without_window", [min(r[0] for r in res.values()), max(r[0] for r in res.values())], n=len(res), window=w, d_nll=float(c["uk"]["D_en"][w]), rel_en_all=c["uk"]["rel_en"], rel_en_without=en[0], ci_above0=sum(r[1] > 0 for r in res.values()), per_lang=res)
    N4 = "results/2026-11-24-b_agent2/H4/scores"
    for m, base in (("bitnet", "fp32"), ("eurollm", "fp")):
        put_cell(f"tern.legacy.{CLUSTER[m]}.ntrex.S3_s4r32", cell("a2", f"{N4}/{m}", base, "S3_s4r32"))


def block8_pi():
    raw = {}
    for p in G.ls("pi", f"{PI}/rpi_run/raw/"):
        m = re.search(r"/d(\d+)_(rep|abba)(\d+)_(\w+?)\.json$", p)
        if not m:
            continue
        kv = next(k for k in ("f16_f16", "q8_0_q8_0", "q4_0_q4_0", "q4_0_f16", "f16_q4_0", "q4_0_q8_0", "q8_0_q4_0") if m.group(4) == k)
        for t in json.loads(G.read("pi", p)):
            if t["build_commit"] != PIN[:7]:
                FAIL.append(f"pi {p}: build {t['build_commit']}")
            raw.setdefault((int(m.group(1)), kv, "tg" if t["n_gen"] else "pp"), []).append((m.group(2) + m.group(3), t["samples_ts"]))
    for (d, kv, what), runs in sorted(raw.items()):
        s = [x for _, v in runs for x in v]
        per = [float(np.mean(v)) for _, v in sorted(runs)]
        put(f"pi.d{d}.{kv}.{what}", float(np.mean(s)), unit="tok/s", invocations=len(runs), samples=len(s), median=float(np.median(s)), per_invocation=[round(x, 4) for x in per])
    for (d, kv, what) in list(raw):
        if kv != "f16_f16":
            a, b = NUM[f"pi.d{d}.{kv}.{what}"], NUM[f"pi.d{d}.f16_f16.{what}"]
            q = [x / y for x in a["per_invocation"] for y in b["per_invocation"]]
            put(f"pi.d{d}.{kv}.{what}_speedup", a["median"] / b["median"], unit="x, medians", worst_best=[round(min(q), 4), round(max(q), 4)])
    rss = {}
    for p in G.ls("pi", f"{PI}/rpi_run/raw/"):
        m = re.search(r"/d16384_abba(\d)_(\w+)\.time$", p)
        if m:
            rss.setdefault(m.group(2), []).append(int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", G.read("pi", p).decode()).group(1)) / 1024)
    for kv, v in rss.items():
        put(f"pi.d16384.{kv}.rss", max(v), unit="MiB, peak of the runs", runs=[round(x, 1) for x in v])
        put(f"pi.d16384.{kv}.rss_saving", max(rss["f16_f16"]) - max(v), unit="MiB vs f16/f16")
    for r in csv.DictReader(io.StringIO(G.read("pi", f"{PI}/rpi_run/rss/kv_rss_d16384_alloc.csv").decode())):
        put(f"pi.d16384.{r['config']}.kv_alloc", float(r["kv_total_mib"]), unit="MiB, llama.cpp log")
    bits = {"f16": 16, "q8_0": 8.5, "q4_0": 4.5}
    for k, v in (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")):
        put(f"pi.bytes_per_token.{k}_{v}", 28 * 2 * 128 * (bits[k] + bits[v]) / 8, unit="bytes")


# ---- registry ---------------------------------------------------------------------------------------------------------------------------------------------------
def clean(o):
    """numpy scalars to Python; floats to 9 significant digits, so that the BLAS build cannot change the file"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(o) else float(f"{o:.9g}") if abs(o) > 1e-9 else 0.0
    return o


def fmt(token):
    """{key|spec}: spec = p1/p2/p3 (value, signed), u1/u2/u3 (unsigned), optional 'c' = with interval; or a field name (n, rows, models, ...)"""
    key, _, spec = token.partition("|")
    d = NUM[key]
    if re.fullmatch(r"median\d", spec):
        return format(d["median"], f"+.{spec[-1]}f").replace("-", "−")
    if not re.fullmatch(r"[pu]\dc?", spec):
        v = d[spec] if spec else d["v"]
        if isinstance(v, dict):
            return "; ".join(f"{k}: {', '.join(x)}" for k, x in v.items() if x)
        s = lambda x: f"{x:.4g}".replace("-", "−") if isinstance(x, float) else str(x)  # noqa: E731
        return (", ".join(map(s, v)) or "none") if isinstance(v, list) else s(v)
    f = f"{'+' if spec[0] == 'p' else ''}.{spec[1]}f"
    one_ = lambda x: format(x, f).replace("-", "−")  # noqa: E731
    if isinstance(d["v"], list):
        return " to ".join(one_(x) for x in d["v"])
    return one_(d["v"]) + (f" [{one_(d['lo'])}, {one_(d['hi'])}]" if spec.endswith("c") else "")


def render():
    t = OUT / "claims_v2.template.md"
    return re.sub(r"\{\{(.+?)\}\}", lambda m: fmt(m.group(1)), t.read_text(encoding="utf-8")) if t.exists() else None


def run_block(f):
    global G
    G = Git()
    t = time.time()
    for x in (NUM, FAIL, FILES, CELLS):
        x.clear()
    f()
    print(f"{f.__name__}: {len(NUM)} numbers, {len(FILES)} files, {len(FAIL)} integrity failures, {time.time() - t:.0f} s", file=sys.stderr)
    return dict(NUM), list(FAIL), [k for k, v in FILES.items() if v is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true", help="only refill claims_v2.md from the existing numbers_v2.json")
    a = ap.parse_args()
    if a.render:
        NUM.update(json.loads((OUT / "numbers_v2.json").read_text(encoding="utf-8"))["numbers"])
        (OUT / "claims_v2.md").write_text(render(), encoding="utf-8")
        return 0
    blocks = [block34_grid, block5_corr, block6_rot, block6c, block7_downstream, compare_tables, block2_bridge, block8_pi, block9_langs, block10_extra, block11_registered, block12_e11, block13_reviews, block14_length]
    files = {}
    with multiprocessing.get_context("fork").Pool(min(4, len(blocks))) as pool:  # the blocks share no state; each child opens its own git process
        for num, fail, seen in pool.imap(run_block, blocks, chunksize=1):
            if set(num) & set(NUM):
                raise SystemExit(f"duplicate keys {set(num) & set(NUM)}")
            NUM.update(num)
            FAIL.extend(fail)
            files.update(dict.fromkeys(seen))
    put("integrity", len(set(FAIL)), files=len(files), failures=sorted(set(FAIL)))
    for k in NUM:
        NUM[k] = clean(NUM[k])
    js = json.dumps(dict(sources=SRC, engine_pin=PIN, bootstrap=BOOT, seed=0, numbers=NUM), indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    md = render()
    bad = 0
    for name, new in (("numbers_v2.json", js), ("claims_v2.md", md)):
        if new is None:
            continue
        p = OUT / name
        if a.check:
            same = p.exists() and p.read_text(encoding="utf-8") == new
            bad += not same
            print(f"{name}: {'identical' if same else 'DIFFERS'}")
        else:
            p.write_text(new, encoding="utf-8")
            print(f"wrote {p.relative_to(ROOT)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
