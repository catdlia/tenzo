#!/usr/bin/env python3
"""Experiment D-A10 (results/2026-12-24_agy/PLAN_DA10.md): real llama.cpp KV-cache q4_0 (rotated default and norot mode) vs simulator.

    python3 scripts/da10_kv_kl.py build --work W [--cuda]
    python3 scripts/da10_kv_kl.py smoke --work W --out OUT [--cuda] [--cublas-compute f32] [--gpus 0]
    python3 scripts/da10_kv_kl.py run --work W --model tinyllama-1.1b --out OUT [--cuda] [--cublas-compute f32] [--gpus 0] [--langs ...] [--max-windows N]
    python3 scripts/da10_kv_kl.py selftest

Smoke uses unrelated synthetic English prose on tinyllama-1.1b (d=64), salamandra-2b (d=128), and gemma-2-2b-it (d=256, dual iswa cache),
plus an intentional --debug-break-norot run on tinyllama-1.1b that must fail rotation_ok. Per-language KL is never printed.
"""
import argparse
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUP = ROOT / "results/2026-12-22_support"
LLAMA, TAG, COMMIT = "https://github.com/ggml-org/llama.cpp", "v1.2.0", "7b923e60af99239b876f33c192b736623ab573cf"
FA_QUANTS = "q4_0-q4_0;q5_0-q5_0;q8_0-q8_0;f16-f16"
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
SIX = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it", "granite-3.3-2b", "falcon3-3b", "phi-4-mini")
SMOKE_MODELS = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it")
SCHEMES = ("q8_0", "q5_0", "q4_0", "q4_0_norot")
ROT_SCHEMES = ("q8_0", "q5_0", "q4_0")
NOROT_SCHEMES = ("f16", "self", "q4_0_norot")
TOKENIZER = ["*.json", "*.model", "*.txt", "*.jinja"]
THEO_Q4_F16 = 18.0 / 64.0
T0 = time.time()

# Unrelated synthetic prose for smoke checks (not NTREX, FLORES, or WMT24++).
SMOKE_TEXTS = [
    (
        "A brass compass rested beside the cedar workbench while rain tapped evenly against the attic skylight. "
        "Two wooden gears waited on a folded linen cloth, ready to be fitted into the pendulum clock that stopped "
        "earlier in the autumn. Outside, a narrow gravel path curved around the vegetable beds toward the iron gate "
        "where sparrows gathered beneath the hedge whenever the wind shifted north across the valley."
    ),
    (
        "By noon the bakery oven cooled enough for the apprentice to sweep stray flour from the stone hearth. "
        "Crates of orchard pears stood stacked near the loading door beside jars of dark honey and rolled parchment "
        "receipts. On the chalkboard behind the counter, tomorrow's baking schedule listed sourdough loaves, rye braids, "
        "and cardamom buns timed to finish just before the morning delivery bicycle arrived from the station."
    ),
]


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log, env=None):
    say("+", " ".join(map(str, cmd))[:300])
    with open(log, "a", encoding="utf-8") as f:
        rc = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}).returncode
    if rc:
        print(open(log, errors="replace").read()[-3000:], flush=True)
        raise SystemExit(f"exit {rc}: {cmd[0]} (log {log})")


def build(a):
    ll = a.work / "llama.cpp"
    if not ll.exists():
        sh(["git", "clone", "-q", "--depth", "1", "--branch", TAG, LLAMA, ll], a.work / "build.log")
    head = subprocess.run(["git", "-C", ll, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert head == COMMIT, f"llama.cpp {head} is not the pinned {COMMIT}"
    j = f"-j{os.cpu_count()}"
    common = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON"]
    cuda = [
        "-DGGML_CUDA=ON",
        "-DGGML_CUDA_NCCL=OFF",
        "-DGGML_CUDA_NO_VMM=ON",
        f"-DGGML_CUDA_FA_QUANTS={FA_QUANTS}",
        "-DCMAKE_CUDA_ARCHITECTURES=native",
    ] if a.cuda else []
    sh(["cmake", "-S", ROOT / "tools/llamacpp_score", "-B", a.work / "b_kv", f"-DLLAMA_CPP_DIR={ll}", *common, *cuda], a.work / "build.log")
    sh(["cmake", "--build", a.work / "b_kv", "--target", "kv_cache_kl", j], a.work / "build.log")
    say("built kv_cache_kl")


def model_row(name):
    from bits_measure import MODELS
    return MODELS[name]


def fetch(name, dst, patterns, skip=None):
    from huggingface_hub import snapshot_download
    repo, rev = model_row(name)[:2]
    snapshot_download(repo, revision=rev, local_dir=dst, allow_patterns=patterns, ignore_patterns=skip)


def read_sums(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["scheme"], {})[int(r["window"])] = {k: float(r[k]) for k in ("n", "kl_sum", "nfp", "nq", "top1")}
    return out


def dump_kl(dump_dir, ids, name, nv, skip):
    n = len(ids) - 1
    z = [np.fromfile(dump_dir / f"{k}.f32", np.float32).reshape(n, nv) for k in ("f16", name)]
    tot = 0.0
    for i in range(skip, n):
        p, q = (v[i].astype(np.float64) for v in z)
        p, q = p - np.logaddexp.reduce(p), q - np.logaddexp.reduce(q)
        tot += float((np.exp(p) * (p - q)).sum())
    return tot


def check_rotation_meta(contexts: dict) -> tuple[bool, dict]:
    """Validate n_rot_k and n_rot_v arrays across single or dual (iswa) caches."""
    detail = {}
    ok_all = True
    required = (*NOROT_SCHEMES, *ROT_SCHEMES)
    for name in required:
        c = contexts.get(name)
        if not c:
            detail[name] = {"ok": False, "reason": "missing context"}
            ok_all = False
            continue
        rk, rv = c.get("n_rot_k", []), c.get("n_rot_v", [])
        if not rk or not rv or len(rk) != len(rv):
            detail[name] = {"ok": False, "n_rot_k": rk, "n_rot_v": rv, "reason": "empty or mismatched arrays"}
            ok_all = False
            continue
        if name in ROT_SCHEMES:
            ok = all(x > 0 for x in rk) and all(y == 64 for y in rv)
        else:
            ok = all(x == 0 for x in rk) and all(y == 0 for y in rv)
        detail[name] = {"ok": ok, "n_rot_k": rk, "n_rot_v": rv}
        ok_all = ok_all and ok
    return ok_all, detail


def check_fa_device_meta(contexts: dict, cuda: bool, check_fa_device: bool):
    if not check_fa_device or not cuda:
        return None, {}
    detail = {}
    ok_all = True
    for name in (*NOROT_SCHEMES, *ROT_SCHEMES):
        c = contexts.get(name)
        if not c:
            detail[name] = {"ok": False, "reason": "missing context"}
            ok_all = False
            continue
        nodes = int(c.get("fa_nodes", 0))
        devs = list(c.get("fa_devices", []))
        ok = nodes > 0 and len(devs) > 0 and all(str(d).startswith("CUDA") for d in devs)
        detail[name] = {"ok": ok, "fa_nodes": nodes, "fa_devices": devs}
        ok_all = ok_all and ok
    return ok_all, detail


def check_kv_mib(contexts: dict) -> tuple[bool, dict]:
    need = ("f16", "q8_0", "q5_0", "q4_0", "q4_0_norot")
    if not all(k in contexts for k in need):
        return False, {"reason": "missing context"}
    m = {k: float(contexts[k]["kv_mib"]) for k in need}
    if m["f16"] <= 0:
        return False, {"reason": "non-positive f16 kv_mib", **m}
    ratio = m["q4_0"] / m["f16"]
    rel_err = abs(ratio - THEO_Q4_F16) / THEO_Q4_F16
    ok = (
        m["q4_0"] < m["q5_0"] < m["q8_0"] < m["f16"]
        and abs(m["q4_0"] - m["q4_0_norot"]) <= 0.02
        and rel_err <= 0.01
    )
    return ok, {"mib": m, "q4_over_f16": ratio, "theoretical": THEO_Q4_F16, "rel_err": rel_err}


def eval_gates(ctx_meta, sums, ref_n, ref_nll, cuda, cublas_compute, check_fa_device,
               dump_dir=None, first_ids=None, skip=0, smoke=False, first_lang=None) -> dict:
    """Evaluate all 10 pre-registered D-A10 gates without printing per-language KL."""
    contexts = ctx_meta.get("contexts", {})
    langs = sorted(sums)
    finite = all(
        np.isfinite([v["kl_sum"], v["nfp"], v["nq"]]).all()
        for x in langs for s in sums[x].values() for v in s.values()
    )
    cublas_ok = (not cuda) or (cublas_compute == "f32")
    rot_ok, rot_detail = check_rotation_meta(contexts)
    fa_ok, fa_detail = check_fa_device_meta(contexts, cuda, check_fa_device)
    mib_ok, mib_detail = check_kv_mib(contexts)

    self_vals = [abs(v["kl_sum"]) / v["n"] for x in langs for v in sums[x].get("self", {}).values()]
    self_kl = max(self_vals) if self_vals else float("inf")
    self_ok = self_kl <= (1e-6 if cuda else 0.0)

    per = lambda x, k: sum(v["kl_sum"] for v in sums[x][k].values()) / sum(v["n"] for v in sums[x][k].values())
    order_map = {x: per(x, "q8_0") < per(x, "q5_0") < per(x, "q4_0") for x in langs}
    order_ok = all(order_map.values())

    if smoke:
        same_tokens = None
        nll_against_hf = None
        nll_ok = True
        tok_ok = True
    else:
        same_tokens = all(
            v["n"] == ref_n[x, i]
            for x in langs for q in SCHEMES for i, v in sums[x][q].items()
        )
        nll_against_hf = {
            x: sum(v["nfp"] for v in sums[x]["q8_0"].values()) / sum(ref_nll[x, i] for i in sums[x]["q8_0"]) - 1.0
            for x in langs
        }
        tok_ok = bool(same_tokens)
        nll_ok = bool(max(abs(z) for z in nll_against_hf.values()) <= 0.005)

    np_rel = {}
    if dump_dir is not None and first_ids is not None:
        p_dump = pathlib.Path(dump_dir)
        f16_p = p_dump / "f16.f32"
        if f16_p.exists():
            nv = f16_p.stat().st_size // 4 // (len(first_ids) - 1)
            for q in ("q4_0", "q4_0_norot"):
                if (p_dump / f"{q}.f32").exists():
                    dump_lang = first_lang if first_lang is not None else langs[0]
                    ref_kl = sums[dump_lang][q][0]["kl_sum"]
                    if ref_kl == 0:
                        np_rel[q] = 0.0 if dump_kl(p_dump, first_ids, q, nv, skip) == 0 else float("inf")
                    else:
                        np_rel[q] = dump_kl(p_dump, first_ids, q, nv, skip) / ref_kl - 1.0
    np_ok = (len(np_rel) == 2 and all(abs(v) <= 1e-6 for v in np_rel.values())) if dump_dir is not None else True

    fa_gate_ok = True if fa_ok is None else bool(fa_ok)
    passed = bool(finite and cublas_ok and rot_ok and fa_gate_ok and mib_ok and self_ok and tok_ok and nll_ok and order_ok and np_ok)
    return {
        "finite": bool(finite),
        "cublas_compute_ok": bool(cublas_ok),
        "rotation_ok": bool(rot_ok),
        "rotation_detail": rot_detail,
        "fa_on_cuda": fa_ok,
        "fa_detail": fa_detail,
        "kv_mib_ok": bool(mib_ok),
        "kv_mib_detail": mib_detail,
        "self_kl_per_token": float(self_kl),
        "self_ok": bool(self_ok),
        "same_tokens": same_tokens,
        "nll_against_hf": nll_against_hf,
        "nll_ok": bool(nll_ok),
        "order_ok": order_map,
        "numpy_kl_window0_relative": np_rel,
        "pass": passed,
    }


def _convert_model(model_name, work_dir, ll_dir, log):
    f16 = work_dir / "f16.gguf"
    if not f16.exists():
        hf = work_dir / "hf"
        fetch(model_name, hf, ["*.safetensors", *TOKENIZER])
        sh([sys.executable, ll_dir / "convert_hf_to_gguf.py", hf, "--outtype", "f16", "--outfile", work_dir / "tmp.gguf"], log)
        (work_dir / "tmp.gguf").rename(f16)
        shutil.rmtree(hf, ignore_errors=True)
    return f16


def _cuda_env(a):
    return {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": a.cublas_compute, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": a.gpus} if a.cuda else None


def smoke(a):
    from transformers import AutoTokenizer
    ll = a.work / "llama.cpp"
    out = a.out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    report = {"models": {}, "debug_break_norot_caught": False}
    all_ok = True
    for name in SMOKE_MODELS:
        repo, rev = model_row(name)[:2]
        w = a.work / f"smoke_{name}"
        m_out = out / name
        m_out.mkdir(parents=True, exist_ok=True)
        w.mkdir(parents=True, exist_ok=True)
        log = m_out / "log.txt"

        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        ids_path = w / "synthetic_eng.ids"
        lines = []
        for txt in SMOKE_TEXTS:
            toks = tok.encode(txt, add_special_tokens=True)
            lines.append(" ".join(map(str, toks)))
        ids_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        skip = 1 if tok.bos_token_id is not None and int(lines[0].split()[0]) == int(tok.bos_token_id) else 0
        first_ids = list(map(int, lines[0].split()))

        f16 = _convert_model(name, w, ll, log)
        dump_dir = w / "dump"
        dump_dir.mkdir(parents=True, exist_ok=True)
        meta_path = m_out / "ctx_meta.json"
        cmd = [
            a.work / "b_kv/kv_cache_kl", "--model", f16, "--ids", f"eng={ids_path}",
            "--out", m_out, "--meta", meta_path, "--dump", dump_dir,
            "--threads", os.cpu_count(), "--n-gpu-layers", 99 if a.cuda else 0,
            "--chunk", 256, "--max-windows", 2, "--self-windows", 2, "--skip", skip,
            "--schemes", ",".join(SCHEMES), "--check-fa-device",
        ]
        sh(cmd, log, _cuda_env(a))
        ctx_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sums = {"eng": read_sums(m_out / "ntrexkv_eng.csv")}
        gates = eval_gates(ctx_meta, sums, {}, {}, a.cuda, a.cublas_compute, True, dump_dir, first_ids, skip, smoke=True, first_lang="eng")
        report["models"][name] = {"skip": skip, "gates": gates, "contexts": ctx_meta["contexts"]}
        say("smoke", name, "pass=" + str(gates["pass"]), "rot=" + str(gates["rotation_ok"]), "fa=" + str(gates["fa_on_cuda"]))
        all_ok = all_ok and gates["pass"]

        if name == "tinyllama-1.1b":
            brk_out = m_out / "break_norot"
            brk_out.mkdir(parents=True, exist_ok=True)
            brk_meta_path = brk_out / "ctx_meta.json"
            brk_cmd = [
                a.work / "b_kv/kv_cache_kl", "--model", f16, "--ids", f"eng={ids_path}",
                "--out", brk_out, "--meta", brk_meta_path,
                "--threads", os.cpu_count(), "--n-gpu-layers", 99 if a.cuda else 0,
                "--chunk", 256, "--max-windows", 1, "--self-windows", 1, "--skip", skip,
                "--schemes", ",".join(SCHEMES), "--debug-break-norot",
            ]
            sh(brk_cmd, brk_out / "log.txt", _cuda_env(a))
            brk_ctx = json.loads(brk_meta_path.read_text(encoding="utf-8"))
            brk_rot_ok, brk_detail = check_rotation_meta(brk_ctx["contexts"])
            caught = (not brk_rot_ok) and (not brk_detail["q4_0_norot"]["ok"])
            report["debug_break_norot_caught"] = caught
            say("smoke intentional bug caught:", caught)
            all_ok = all_ok and caught

        if not a.keep:
            shutil.rmtree(w, ignore_errors=True)

    report["pass"] = bool(all_ok)
    (out / "smoke_meta.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if not all_ok:
        raise SystemExit("smoke gates FAILED")


def run(a):
    repo, rev, group, family = model_row(a.model)[:4]
    dev = "cuda" if a.cuda else "cpu"
    dst, w, ll = a.out / f"{a.model}.{dev}", a.work / a.model, a.work / "llama.cpp"
    dst.mkdir(parents=True, exist_ok=True)
    w.mkdir(parents=True, exist_ok=True)
    langs = a.langs.split(",")
    ids = {x: SUP / f"ids/ntrex_{group}_{x}.ids" for x in langs}
    ids = {x: p if p.exists() else ROOT / f"results/2026-12-22_bits/ids/{p.name}" for x, p in ids.items()}
    from bits_measure import read_ids
    skip, = {read_ids("ntrex", group, x, 0)[1] for x in langs}
    log = dst / "log.txt"

    t = time.time()
    f16 = _convert_model(a.model, w, ll, log)
    t_files = round(time.time() - t, 1)

    dump_dir = w / "dump"
    dump_dir.mkdir(parents=True, exist_ok=True)
    ctx_meta_path = dst / "ctx_meta.json"
    cmd = [
        a.work / "b_kv/kv_cache_kl", "--model", f16, "--out", dst, "--meta", ctx_meta_path,
        "--threads", os.cpu_count(), "--n-gpu-layers", 99 if a.cuda else 0,
        "--chunk", 256, "--max-windows", a.max_windows, "--self-windows", 2, "--skip", skip,
        "--schemes", ",".join(SCHEMES), "--dump", dump_dir,
    ]
    cmd += sum([["--ids", f"{x}={p}"] for x, p in ids.items()], [])
    t = time.time()
    sh(cmd, log, _cuda_env(a))
    t_kl = round(time.time() - t, 1)

    ctx_meta = json.loads(ctx_meta_path.read_text(encoding="utf-8"))
    sums = {x: read_sums(dst / f"ntrexkv_{x}.csv") for x in langs}
    ref_n, ref_nll = {}, {}
    for d in sorted([*(ROOT / "results/2026-12-22_bits/data").glob(f"{a.model}.*/windows.csv"), *(SUP / "data").glob(f"{a.model}.*/windows.csv")]):
        if ".rot" in d.parent.name:
            continue
        with open(d, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"] == "fp":
                    ref_nll[r["lang"], int(r["window"])] = float(r["nfp"])
                    ref_n[r["lang"], int(r["window"])] = int(r["n"])
    first_ids = list(map(int, open(ids[langs[0]], encoding="utf-8").readline().split()))
    gates = eval_gates(ctx_meta, sums, ref_n, ref_nll, a.cuda, a.cublas_compute, False, dump_dir, first_ids, skip, smoke=False, first_lang=langs[0])
    meta = {
        "model": a.model, "repo": repo, "revision": rev, "family": family, "ids_group": group,
        "device": dev, "llama_commit": COMMIT, "chunk": 256, "skip": skip,
        "cublas_compute": a.cublas_compute, "gpus": a.gpus if a.cuda else None,
        "contexts": ctx_meta["contexts"], "gates": gates,
        "seconds": {"files": t_files, "kl": t_kl},
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    say("gates", json.dumps({k: v for k, v in gates.items() if k not in ("rotation_detail", "fa_detail", "kv_mib_detail")}))
    say("seconds", meta["seconds"])
    if not a.keep:
        shutil.rmtree(w, ignore_errors=True)


def selftest():
    """Offline synthetic unit tests for D-A10 gates (including Gemma-2 dual cache and intentional bugs)."""
    def mk_ctx(rk=256, rv=64, dual=True, norot_rk=0, norot_rv=0, fa_dev="CUDA0", q4_mib=28.125):
        n = 2 if dual else 1
        return {"contexts": {
            "f16": {"kv_mib": 100.0, "n_rot_k": [0] * n, "n_rot_v": [0] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
            "self": {"kv_mib": 100.0, "n_rot_k": [0] * n, "n_rot_v": [0] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
            "q8_0": {"kv_mib": 53.125, "n_rot_k": [rk] * n, "n_rot_v": [rv] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
            "q5_0": {"kv_mib": 34.375, "n_rot_k": [rk] * n, "n_rot_v": [rv] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
            "q4_0": {"kv_mib": q4_mib, "n_rot_k": [rk] * n, "n_rot_v": [rv] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
            "q4_0_norot": {"kv_mib": q4_mib, "n_rot_k": [norot_rk] * n, "n_rot_v": [norot_rv] * n, "fa_nodes": 26 * n, "fa_devices": [fa_dev]},
        }}

    def mk_sums(q8=0.002, q5=0.01, q4=0.05, q4_nr=0.07):
        vals = {"self": 1e-8, "q8_0": q8, "q5_0": q5, "q4_0": q4, "q4_0_norot": q4_nr}
        return {"eng": {k: {0: {"n": 100.0, "kl_sum": v * 100.0, "nfp": 200.0, "nq": 200.0, "top1": 1.0}} for k, v in vals.items()}}

    g_ok = eval_gates(mk_ctx(), mk_sums(), {}, {}, True, "f32", True, smoke=True)
    assert g_ok["pass"] and g_ok["rotation_ok"] and g_ok["fa_on_cuda"] and g_ok["kv_mib_ok"], g_ok

    # Intentional bug 1: q4_0_norot missing setenv (rotation stayed enabled).
    g_bad_rot = eval_gates(mk_ctx(norot_rk=64, norot_rv=64), mk_sums(), {}, {}, True, "f32", True, smoke=True)
    assert (not g_bad_rot["pass"]) and (not g_bad_rot["rotation_ok"]), g_bad_rot

    # Intentional bug 2: one cache of Gemma-2 dual iswa rotated on norot.
    ctx_dual_bad = mk_ctx(dual=True)
    ctx_dual_bad["contexts"]["q4_0_norot"]["n_rot_k"] = [0, 256]
    g_dual_bad = eval_gates(ctx_dual_bad, mk_sums(), {}, {}, True, "f32", True, smoke=True)
    assert (not g_dual_bad["pass"]) and (not g_dual_bad["rotation_ok"]), g_dual_bad

    # Intentional bug 3: FLASH_ATTN_EXT silently fell back to CPU.
    g_bad_fa = eval_gates(mk_ctx(fa_dev="CPU"), mk_sums(), {}, {}, True, "f32", True, smoke=True)
    assert (not g_bad_fa["pass"]) and (not g_bad_fa["fa_on_cuda"]), g_bad_fa

    # Intentional bug 4: wrong kv_mib ratio.
    g_bad_mib = eval_gates(mk_ctx(q4_mib=33.0), mk_sums(), {}, {}, True, "f32", True, smoke=True)
    assert (not g_bad_mib["pass"]) and (not g_bad_mib["kv_mib_ok"]), g_bad_mib

    # Intentional bug 5: non-monotonic KL order (q8_0 >= q4_0).
    g_bad_ord = eval_gates(mk_ctx(), mk_sums(q8=0.06, q5=0.05, q4=0.04), {}, {}, True, "f32", True, smoke=True)
    assert (not g_bad_ord["pass"]) and (not all(g_bad_ord["order_ok"].values())), g_bad_ord

    # Check 6: unsorted multi-language sums compare window-0 dump against first_lang ("eng"), not sorted[0] ("bul").
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        f16_z = np.array([[0.0, 1.0, 2.0, 0.5], [1.0, 0.0, 0.5, 2.0]], dtype=np.float32)
        q4_z = np.array([[0.1, 0.9, 1.8, 0.6], [0.8, 0.2, 0.7, 1.9]], dtype=np.float32)
        q4_nr_z = np.array([[0.3, 0.7, 1.5, 0.9], [0.5, 0.4, 0.9, 1.6]], dtype=np.float32)
        f16_z.tofile(td_p / "f16.f32")
        q4_z.tofile(td_p / "q4_0.f32")
        q4_nr_z.tofile(td_p / "q4_0_norot.f32")
        syn_ids = [10, 11, 12]
        eng_q4_kl = dump_kl(td_p, syn_ids, "q4_0", 4, 0)
        eng_nr_kl = dump_kl(td_p, syn_ids, "q4_0_norot", 4, 0)
        multi_sums = {
            "eng": {k: {0: {"n": 100.0, "kl_sum": v, "nfp": 200.0, "nq": 200.0, "top1": 1.0}}
                    for k, v in {"self": 1e-6, "q8_0": 0.001, "q5_0": 0.005, "q4_0": eng_q4_kl, "q4_0_norot": eng_nr_kl}.items()},
            "bul": {k: {0: {"n": 100.0, "kl_sum": v, "nfp": 200.0, "nq": 200.0, "top1": 1.0}}
                    for k, v in {"self": 1e-6, "q8_0": 0.002, "q5_0": 0.01, "q4_0": eng_q4_kl * 2.0, "q4_0_norot": eng_nr_kl * 2.0}.items()},
        }
        ref_n = {(x, 0): 100.0 for x in ("eng", "bul")}
        ref_nll = {(x, 0): 200.0 for x in ("eng", "bul")}
        g_multi_ok = eval_gates(mk_ctx(), multi_sums, ref_n, ref_nll, True, "f32", False,
                                dump_dir=td_p, first_ids=syn_ids, skip=0, smoke=False, first_lang="eng")
        assert g_multi_ok["pass"] and all(abs(v) <= 1e-6 for v in g_multi_ok["numpy_kl_window0_relative"].values()), g_multi_ok
        g_multi_bad = eval_gates(mk_ctx(), multi_sums, ref_n, ref_nll, True, "f32", False,
                                 dump_dir=td_p, first_ids=syn_ids, skip=0, smoke=False, first_lang=None)
        assert not g_multi_bad["pass"], g_multi_bad

    print("da10_kv_kl selftest: PASS (clean dual-cache ok; 5 intentional bugs caught; unsorted first_lang dump check ok)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("build", "smoke", "run", "selftest"))
    ap.add_argument("--work", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--model", choices=SIX)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--cublas-compute", choices=("auto", "f32"), default="f32")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--max-windows", type=int, default=0)
    a = ap.parse_args()
    if a.what == "selftest":
        selftest()
    else:
        assert a.work is not None, "--work required"
        a.work.mkdir(parents=True, exist_ok=True)
        if a.what in ("smoke", "run"):
            assert a.out is not None, "--out required"
            a.out.mkdir(parents=True, exist_ok=True)
        {"build": build, "smoke": smoke, "run": run}[a.what](a)
