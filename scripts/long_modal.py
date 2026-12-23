#!/usr/bin/env python3
"""Amendment L-A5 on Modal (results/2026-12-22_long/PLAN.md, sections 12 and 14). One container at a time, timeout at most 2 h, no deploy, no web address, no region, no nonpreemptible, no tokens.

    modal run scripts/long_modal.py::prepare                                            engine, GGUF, prompts: many cores, no card
    modal run scripts/long_modal.py::pilot                                              5 screening contexts, every condition: time per condition and the gates
    modal run --detach scripts/long_modal.py::measure --conds f16,q4_0 --contexts 100     resumes after an interruption, language by language
    modal volume get tenzo-long cure LOCAL_DIR                                          results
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
R, W = "/root/tenzo", "/tmp/w"
PRICE = dict(l4=0.000222, a10=0.000306, core=0.0000131, gib=0.00000222)      # USD per second, the higher of the two prices seen for the L4; compare with `modal billing summary`
MODEL = "qwen3-4b"

app = modal.App("tenzo-long")
vol = modal.Volume.from_name("tenzo-long", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", setup_dockerfile_commands=[
            "ENV PIP_BREAK_SYSTEM_PACKAGES=1 DEBIAN_FRONTEND=noninteractive",
            "RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev git g++ make cmake ca-certificates && ln -s python3 /usr/bin/python"])
         .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("transformers==5.14.1", "numpy", "sentencepiece", "protobuf", "pyyaml", "tqdm", "huggingface_hub", "hf_xet", "pandas", "wonderwords")
         .env(dict(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUNBUFFERED="1", LONG_NATIVE="OFF", LONG_CUDA_ARCH="86;89", LONG_CARD=os.environ.get("LONG_CARD", "L4"))))
if modal.is_local():
    for f in ("long_engine.py", "long_needle.py"):
        image = image.add_local_file(HERE / "scripts" / f, f"{R}/scripts/{f}")
    image = image.add_local_dir(HERE / "tools/llamacpp_score", f"{R}/tools/llamacpp_score").add_local_dir(HERE / "results/2026-12-22_long/engine", f"{R}/results/2026-12-22_long/engine")
KW = dict(image=image, volumes={"/vol": vol}, max_containers=1, timeout=7200)


def engine(args, log, **env):
    """long_engine.py with its output on the screen and on the volume; the volume is committed every minute."""
    os.makedirs("/vol/logs", exist_ok=True)
    stop = threading.Event()

    def saver():
        while not stop.wait(60):
            vol.commit()
    threading.Thread(target=saver, daemon=True).start()
    with open(f"/vol/logs/{log}.log", "a") as f:
        p = subprocess.Popen([sys.executable, f"{R}/scripts/long_engine.py", "--plan-engine", "--work", W, "--model", MODEL, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **env})
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
    stop.set()
    if p.wait():
        vol.commit()
        raise RuntimeError(f"exit code {p.returncode}: {args}")


def spend(what, t0, rate):
    s = time.time() - t0
    with open("/vol/spend.jsonl", "a") as f:
        f.write(json.dumps(dict(what=what, seconds=round(s), usd_estimate=round(s * rate, 3), at=time.strftime("%F %T"))) + "\n")
    vol.commit()
    print(f"SPEND {what}: {s:.0f} s, about {s * rate:.2f} USD", flush=True)


def restore():
    subprocess.run(["tar", "xf", "/vol/work_86_89.tar", "-C", "/"], check=True)
    for d in ("gguf", "hf"):
        if not os.path.exists(f"{W}/{d}"):
            os.symlink(f"/vol/{d}", f"{W}/{d}")


@app.function(cpu=16, memory=32768, **KW)
def prepare():
    t0 = time.time()
    for d in ("gguf", "hf", "cure", "pilot"):
        os.makedirs(f"/vol/{d}", exist_ok=True)
    try:
        if not os.path.exists("/vol/work_86_89.tar"):
            engine(["--out", "/vol/cure", "--stage", "build"], "build", CMAKE_BUILD_PARALLEL_LEVEL="28", LDFLAGS="-Wl,--allow-shlib-undefined")      # libcuda.so.1 belongs to the driver, a machine without a card has none
            print("build", round(time.time() - t0), "s", flush=True)
            subprocess.run(["tar", "cf", "/tmp/work.tar", "--exclude=*.o", "--exclude=*.a", "tmp/w"], cwd="/", check=True)
            subprocess.run(["cp", "/tmp/work.tar", "/vol/work_86_89.tar"], check=True)
            vol.commit()
            for d in ("gguf", "hf"):
                os.symlink(f"/vol/{d}", f"{W}/{d}")
        else:
            restore()
        engine(["--out", "/vol/pilot", "--stage", "prep", "--set", "screen", "--contexts", "5"], "prep")
        engine(["--out", "/vol/cure", "--stage", "prep", "--set", "main", "--contexts", "100"], "prep")
    finally:
        spend("prepare", t0, 16 * PRICE["core"] + 32 * PRICE["gib"])


CARD = os.environ.get("LONG_CARD", "L4")          # L4 (architecture 89) or A10 (86); every condition on the same kind
GPU = dict(gpu=CARD, cpu=2, memory=10240)
RATE = PRICE[CARD.lower()] + 2 * PRICE["core"] + 10 * PRICE["gib"]


@app.function(**GPU, **KW)
def pilot():
    t0 = time.time()
    restore()
    try:
        engine(["--out", "/vol/pilot", "--set", "screen", "--contexts", "5", "--langs", "en,uk", "--repeat", "2", "--conds", "f16,q4_0,q5_0,plan-en55,plan-k0,plan-k18"], "pilot")
    finally:
        spend("pilot", t0, RATE)


@app.function(**GPU, **KW)
def measure(conds: str, contexts: int = 100):
    t0 = time.time()
    restore()
    try:
        engine(["--out", "/vol/cure", "--set", "main", "--contexts", str(contexts), "--conds", conds], "measure")
    finally:
        spend(f"{conds} {contexts}", t0, RATE)
