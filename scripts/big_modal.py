#!/usr/bin/env python3
"""Runs of results/2026-12-23_big on Modal. Rules of the coordinator (23 Dec 03:30): at most 2 containers, timeout at most 2 h, no deploy, no web address, no region, no nonpreemptible, no tokens.

    modal run --detach scripts/big_modal.py::fetch --models gemma-3-12b-pt,qwen3-14b      weights to the volume, CPU container
    modal run --detach scripts/big_modal.py::gates                                        G0-G5 on an L40S
    modal run --detach scripts/big_modal.py::measure --model gemma-3-12b-pt               one model; resumes after an interruption
    modal run scripts/big_modal.py::drop --model gemma-3-12b-pt                           its weights are removed from the volume
    modal volume get tenzo-big out LOCAL_DIR                                              results
"""
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import modal

HERE = pathlib.Path(__file__).resolve().parents[1]
R = "/root/tenzo"
PRICE = {"gpu": 0.000553, "core": 0.0000131, "gib": 0.00000222}      # L40S, per second; memory and cores to be checked against the bill
FULL = "--stage ntrex --no-lstar --levels 8,11,16,23,32,64 --extra noq,q4_0"
LANGS = "eng,ell,ukr,deu,pol,ces,bul,tur"
DATA = ["2026-12-22_bits/ids", "2026-12-22_support/ids", "2026-12-23_big/ids", "2026-12-22_bits/data/llama-3.2-3b.legacy32", "2026-12-22_bits/data/gemma-3-4b-pt.legacy32", "2026-12-22_bits/data/olmo-2-1b.fp32",
        "2026-12-22_support/data/pllum-8b.legacy32", "2026-12-23_big/ref_layers_qwen3-1.7b", "2026-12-22_support/wmt24pp/ids"]

app = modal.App("tenzo-big")
vol = modal.Volume.from_name("tenzo-big", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.9.1", "transformers==5.14.1", "numpy", "huggingface_hub", "hf_xet")
         .env(dict(PYTHONPATH=f"{R}/python:{R}/scripts", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1", PYTORCH_ALLOC_CONF="expandable_segments:True")))
if modal.is_local():
    image = image.add_local_dir(HERE / "python/tenzo", f"{R}/python/tenzo", ignore=["**/__pycache__", "**/*.so"])
    for f in ("bits_measure.py", "bits_selftest.py", "big_measure.py", "big_selftest.py", "big_gates.py", "big_layers.py"):
        image = image.add_local_file(HERE / "scripts" / f, f"{R}/scripts/{f}")
    for d in DATA:
        image = image.add_local_dir(HERE / "results" / d, f"{R}/results/{d}")
    for s in ("bits", "support"):
        image = image.add_local_file(HERE / f"results/2026-12-22_{s}/ids_meta.json", f"{R}/results/2026-12-22_{s}/ids_meta.json")
    image = image.add_local_file(HERE / "results/2026-12-22_support/wmt24pp/ids_meta.json", f"{R}/results/2026-12-22_support/wmt24pp/ids_meta.json")
    image = image.add_local_file(HERE / "results/2026-12-23_big/ids_meta.json", f"{R}/results/2026-12-23_big/ids_meta.json")
KW = dict(image=image, volumes={"/vol": vol}, max_containers=1)


def weights(model):
    return pathlib.Path("/vol/w") / model


def get(model):
    """Pinned revision, only the files transformers reads. Repeating it costs a listing."""
    import big_measure  # noqa: F401
    import bits_measure as B
    from huggingface_hub import snapshot_download
    repo, rev, *_ = B.MODELS[model]
    d = weights(model)
    if (d / "READY").exists() and (d / "READY").read_text() == rev:
        return
    for _ in range(3):
        try:
            snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=["*.json", "model*.safetensors", "tokenizer*"], max_workers=8)
            break
        except Exception as e:
            print("download:", repr(e)[:300], flush=True)
            time.sleep(10)
    else:
        raise RuntimeError(f"{model}: download failed three times")
    (d / "READY").write_text(rev)
    vol.commit()


def spend(what, t0, mem_gib, cores=2.0, gpu=True):
    s = time.time() - t0
    usd = s * (PRICE["gpu"] * gpu + PRICE["core"] * cores + PRICE["gib"] * mem_gib)
    with open("/vol/out/spend.jsonl", "a") as f:
        f.write(json.dumps(dict(what=what, seconds=round(s), usd_estimate=round(usd, 3), at=time.strftime("%F %T"))) + "\n")
    print(f"SPEND {what}: {s:.0f} s, about {usd:.2f} USD", flush=True)


def run(cmd, log, **env):
    """Subprocess with its output on the screen and in the volume; the volume is committed every minute, so a finished language survives an interruption."""
    pathlib.Path(log).parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def saver():
        while not stop.wait(60):
            vol.commit()
    threading.Thread(target=saver, daemon=True).start()
    with open(log, "a") as f:
        p = subprocess.Popen([sys.executable, *cmd], cwd=f"{R}/scripts", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env})
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
    stop.set()
    vol.commit()
    if p.wait():
        raise RuntimeError(f"exit code {p.returncode}: {' '.join(cmd)}")


@app.function(cpu=2, memory=4096, timeout=7200, **KW)
def fetch(models: str):
    t0 = time.time()
    os.makedirs("/vol/out", exist_ok=True)
    for m in models.split(","):
        get(m)
        print("ready", m, round(time.time() - t0), "s", flush=True)
    spend(f"fetch {models}", t0, 4, 2, False)


@app.function(gpu="L40S", cpu=4, memory=(24576, 73728), timeout=7200, **KW)
def gates():
    t0 = time.time()
    o = "/vol/out/gates"
    os.makedirs(o, exist_ok=True)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    done = lambda n: pathlib.Path(f"{o}/{n}.done")

    def step(n, script, model, args, gb=None):
        if done(n).exists():
            return
        t = time.time()
        extra = ["--model", model, "--model-dir", str(weights(model)), *args.split(), "--out", f"{o}/{n}"] if model else args.split()
        if model:
            get(model)
        run([script, *extra], f"{o}/{n}.log", **({"BIG_WEIGHTS_GB": str(gb)} if gb else {}))
        done(n).touch()
        print(f"== {n} {time.time() - t:.0f} s", flush=True)
    step("g0", "big_selftest.py", None, "--device cuda")
    step("compat", "bits_measure.py", "llama-3.2-3b", "--langs eng,ukr --stage ntrex --no-lstar --levels 8,16,32 --extra noq")
    step("g2_plain", "bits_measure.py", "llama-3.2-3b", f"--langs eng,ukr {FULL} --max-windows 4")
    step("g2_stream", "big_measure.py", "llama-3.2-3b", f"--langs eng,ukr {FULL} --max-windows 4", 3)
    step("g4", "big_measure.py", "gemma-3-4b-pt", f"--langs eng,ukr {FULL}", 4)
    step("g5", "big_measure.py", "olmo-2-1b", f"--langs eng,ukr,ell {FULL}")
    step("g3", "big_measure.py", "pllum-8b", f"--langs eng,ukr,pol {FULL}", 8)
    try:
        run(["big_gates.py", o], f"{o}/gates.txt")
        pathlib.Path("/vol/out/GATES_OK").touch()
    finally:
        spend("gates", t0, 24, 4)
        vol.commit()


@app.function(gpu="L40S", cpu=4, memory=(24576, 73728), timeout=3600, **KW)
def diagnose(model: str, langs: str, perturb: int = 0, args: str = FULL, old: bool = False, out: str = "diag"):
    """After a failed gate: the second lane. With perturb: bits_measure.py, relative 1e-7 noise on the embeddings; without: big_measure.py (the runs before 23 Dec 15:00, small models and PLLuM-8B, used bits_measure.py)."""
    t0 = time.time()
    get(model)
    try:
        run(["bits_measure.py" if perturb or old else "big_measure.py", "--model", model, "--model-dir", str(weights(model)), "--langs", langs, *args.split(), "--perturb", str(perturb), "--out", f"/vol/out/{out}"], f"/vol/out/logs/{out}_{model}_{perturb}.log")
    finally:
        spend(f"{out} {model} {args.split()[1]} {langs} eps{perturb}", t0, 24, 4)
        vol.commit()


@app.function(gpu="L40S", cpu=4, memory=(40960, 73728), timeout=7200, **KW)
def measure(model: str, langs: str = LANGS, args: str = FULL):
    t0 = time.time()
    os.makedirs("/vol/out/bits", exist_ok=True)
    g = open("/vol/out/gates/gates.txt").read()          # G3 missed its tolerance by 0.002 bit; the coordinator let the runs go on (PLAN.md, amendment V-2)
    assert "'G1': 'PASS', 'G2': 'PASS', 'G3': 'FAIL', 'G4': 'PASS'" in g or os.path.exists("/vol/out/GATES_OK"), "gates first"
    get(model)
    try:
        run(["big_measure.py", "--model", model, "--model-dir", str(weights(model)), "--langs", langs, *args.split(), "--out", "/vol/out/bits"], f"/vol/out/logs/{model}.log")
    finally:
        spend(f"{model} {langs} {args.split()[1]}", t0, 40, 4)
        vol.commit()


@app.function(gpu="L40S", cpu=4, memory=(40960, 73728), timeout=7200, **KW)
def layers(model: str, langs: str = "eng,ukr"):
    """Row 10: the share of every layer in the damage; qwen3-1.7b is the gate against the numbers of fix."""
    t0 = time.time()
    get(model)
    ref = ["--compare", f"{R}/results/2026-12-23_big/ref_layers_qwen3-1.7b"] if model == "qwen3-1.7b" else []
    try:
        run(["big_layers.py", "--model", model, "--model-dir", str(weights(model)), "--langs", langs, *ref, "--out", "/vol/out/layers"], f"/vol/out/logs/layers_{model}.log")
    finally:
        spend(f"layers {model}", t0, 40, 4)
        vol.commit()


@app.function(cpu=1, timeout=600, **KW)
def drop(model: str):
    import shutil
    assert "/" not in model and model
    shutil.rmtree(weights(model), ignore_errors=True)
    vol.commit()
    print("left:", sorted(p.name for p in pathlib.Path("/vol/w").glob("*")))
