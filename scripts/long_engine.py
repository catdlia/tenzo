#!/usr/bin/env python3
"""Needle questions through llama.cpp at the pinned commit (results/2026-12-22_long/PLAN.md, part 2): build, GGUF, prompts, runs, scores. Restartable.

    python scripts/long_engine.py --work /content/w --out /content/needle --stage build                                          # once per machine
    python scripts/long_engine.py --work /content/w --out /content/needle --model qwen2.5-7b --set screen --conds f16             # screening, 30 contexts
    python scripts/long_engine.py --work /content/w --out /content/needle --model qwen2.5-7b --set main --conds f16,q4_0,q8_0     # main, 100 contexts

Conditions: f16, q8_0, q5_1, q4_0 (rotation on, the default) and the same with .norot (LLAMA_ATTN_ROT_DISABLE=1). For git: OUT/<model>.<set>.<tokens>/{scores.csv,run.json,*.key.json}.
Generated ids stay in OUT/.../raw (not for git: a model may quote the book).
"""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
PIN, TAG = "7b923e60af99239b876f33c192b736623ab573cf", "v1.2.0"
ORULER = "a3fe6af862dc4b30794afc0a8f3d4f60758cecfa"
MODELS = {   # name: (repo, revision)
    "llama-3.1-8b": ("unsloth/Meta-Llama-3.1-8B-Instruct", "a2856192dd7c25b842431f39c179a6c2c2f627d1"),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "gemma-3-4b": ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"),
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "llama-3.2-3b": ("unsloth/Llama-3.2-3B-Instruct", "006f5dcd1393c3add266de40994ba96225e9689d"),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),     # smoke only
}
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None, env=None):
    say("+", " ".join(map(str, cmd))[:300])
    f = open(log, "w") if log else None
    r = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT if f else None, env=dict(os.environ, **(env or {})))
    if f:
        f.close()
    if r.returncode:
        raise SystemExit(f"exit {r.returncode}: {cmd}\n" + (open(log, errors="replace").read()[-3000:] if log else ""))


def checkout(url, commit, dst):
    if not (dst / ".git").exists():
        dst.mkdir(parents=True, exist_ok=True)
        sh(["git", "-C", dst, "init", "-q"])
        sh(["git", "-C", dst, "fetch", "-q", "--depth", "1", url, commit])
        sh(["git", "-C", dst, "checkout", "-q", "FETCH_HEAD"])
    assert subprocess.run(["git", "-C", str(dst), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == commit


def build(w, cuda):
    checkout("https://github.com/ggml-org/llama.cpp", PIN, w / "llama.cpp")
    exe = w / "build/llamacpp_needle"
    if exe.exists():
        return
    flags = ["-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={w / 'llama.cpp'}", "-DGGML_NATIVE=ON"]
    if cuda:      # `native` = the card of this machine
        flags += ["-DGGML_CUDA=ON", "-DGGML_CUDA_FA_QUANTS=f16-f16,q8_0-q8_0,q4_0-q4_0,q5_1-q5_1", "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=native"]
    sh(["cmake", "-S", ROOT / "tools/llamacpp_score", "-B", w / "build", *flags], w / "cmake.log")
    sh(["cmake", "--build", w / "build", "--target", "llamacpp_needle", "-j", os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", os.cpu_count())], w / "build.log")
    say("built")


def gguf(w, name):
    out = w / f"gguf/{name}-q8_0.gguf"
    if not out.exists():
        from huggingface_hub import snapshot_download
        repo, rev = MODELS[name]
        d = w / f"hf/{name}"
        snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt", "*.jinja"])
        out.parent.mkdir(parents=True, exist_ok=True)
        sh([sys.executable, w / "llama.cpp/convert_hf_to_gguf.py", d, "--outtype", "q8_0", "--outfile", f"{out}.tmp"], w / f"convert_{name}.log")
        os.replace(f"{out}.tmp", out)
        for p in d.glob("*.safetensors"):      # our own download of this run
            p.unlink()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=("build", "all"), default="all")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--set", choices=("screen", "main"), default="main", help="the screening contexts have their own seed")
    ap.add_argument("--conds", default="f16,q4_0,q8_0,q4_0.norot,q5_1")
    ap.add_argument("--langs", default="en,pl,uk,cs")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--contexts", type=int, default=0, help="default: 30 for screen, 100 for main")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--repeat", type=int, default=5, help="gate G-E1: contexts of the first language answered twice at f16")
    a = ap.parse_args()
    w = pathlib.Path(a.work).resolve()
    w.mkdir(parents=True, exist_ok=True)
    build(w, not a.cpu)
    if a.stage == "build":
        return
    checkout("https://github.com/mungg/OneRuler", ORULER, w / "oneruler")
    root = w / "oneruler/OneRuler"
    model = gguf(w, a.model)
    n = a.contexts or dict(screen=30, main=100)[a.set]
    out = pathlib.Path(a.out).resolve() / f"{a.model}.{a.set}.{a.tokens}"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    langs, conds = a.langs.split(","), a.conds.split(",")
    tool = [sys.executable, ROOT / "scripts/long_needle.py"]
    common = ["--oneruler", root, "--tokenizer", w / f"hf/{a.model}"]
    sh([*tool, "selftest", "--oneruler", root])
    ps = []
    for l in langs:                             # prompts of the four languages are made in parallel
        if not (raw / f"{l}.txt").exists():
            ps.append((l, subprocess.Popen(list(map(str, [*tool, "make", *common, "--lang", l, "--tokens", a.tokens, "--contexts", n, "--seed", a.set, "--out", raw / f"{l}.part"])))))
    for l, p in ps:
        assert p.wait() == 0, l
        os.replace(raw / f"{l}.part", raw / f"{l}.txt")
        k = json.loads((raw / f"{l}.key.json").read_text())
        k["tokenizer"], k["revision"] = MODELS[a.model]
        (out / f"{l}.key.json").write_text(json.dumps(k).replace('{"id"', '\n{"id"') + "\n")
    rp = out / "run.json"
    run = json.loads(rp.read_text()) if rp.exists() else dict(model=a.model, repo=MODELS[a.model][0], revision=MODELS[a.model][1], llama_cpp=PIN, set=a.set, tokens=a.tokens, contexts=n, runs={})
    run["gguf_sha256"] = run.get("gguf_sha256") or hashlib.file_digest(open(model, "rb"), "sha256").hexdigest()
    run["gpu"] = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()

    def go(lang, cond, tsv, extra=()):
        log = tsv.with_suffix(".log")
        env = {"LLAMA_ATTN_ROT_DISABLE": "1"} if cond.endswith(".norot") else {}
        kv = cond.split(".")[0]
        sh([w / "build/llamacpp_needle", "--model", model, "--in", raw / f"{lang}.txt", "--out", tsv, "--kv", kv, "--n-gpu-layers", 0 if a.cpu else 999, "--threads", os.cpu_count(), *extra], log, env)
        t = open(log, errors="replace").read()
        types = set(re.findall(r"K \((\w+)\):.*?V \((\w+)\):", t))
        off = "attention rotation force disabled" in t
        nrot = {int(x) for x in re.findall(r"n_rot_k = (\d+)", t)}
        assert types == {(kv, kv)} and off == cond.endswith(".norot") and bool(nrot - {0}) == (kv != "f16" and not off) and not (0 in nrot and nrot != {0}), (types, off, nrot, cond)   # G-E2
        m = re.search(r"\[llamacpp_needle\].*prefix_s=([\d.]+) total_s=([\d.]+)", t)
        keep = [x for x in t.splitlines() if re.search(r"llamacpp_needle|rot|flash_attn|KV buffer|size = .*cells|n_ctx |n_ubatch|splits|offloaded|print_info: (arch|n_swa)", x)]
        log.write_text("\n".join(keep[:80]) + "\n")
        return dict(prefix_s=float(m[1]), total_s=float(m[2]), rotation="off" if off else "on" if kv != "f16" else "none", splits=sorted(set(re.findall(r"splits = (\d+)", t))))

    for cond in conds:                          # condition by condition, so a killed session leaves whole conditions
        for l in langs:
            tsv = raw / f"{l}_{cond}.tsv"
            if not tsv.exists():
                run["runs"][f"{l}_{cond}"] = go(l, cond, tsv)
                say(l, cond, run["runs"][f"{l}_{cond}"])
                rp.write_text(json.dumps(run, indent=1) + "\n")
    if "G-E1" not in run and "f16" in conds and a.repeat:
        t = raw / f"repeat_{langs[0]}_f16.tsv"
        go(langs[0], "f16", t, ["--max-contexts", a.repeat])
        A = open(raw / f"{langs[0]}_f16.tsv").read().splitlines()
        B = open(t).read().splitlines()
        run["G-E1"] = dict(contexts=a.repeat, identical=A[:len(B)] == B, same_answers=[x.split("\t")[5] for x in A[:len(B)]] == [x.split("\t")[5] for x in B])
        rp.write_text(json.dumps(run, indent=1) + "\n")
        say("G-E1", run["G-E1"])
    (out / "scores.csv").unlink(missing_ok=True)
    for l in langs:
        ts = sorted(p for p in raw.glob(f"{l}_*.tsv"))
        sh([*tool, "score", *common, "--lang", l, "--key", raw / f"{l}.key.json", "--out", out / "scores.csv", "--tsv", *ts])
    acc = {}
    for r in csv.DictReader(open(out / "scores.csv")):
        acc.setdefault((r["run"], r["type"]), []).append(int(r["official"]))
    for k, v in sorted(acc.items()):
        say(*k, f"{sum(v) / len(v):.3f}", len(v))
    print("ALL DONE", round(time.time() - T0), "s")


if __name__ == "__main__":
    main()
