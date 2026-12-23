#!/usr/bin/env python3
"""Spare path for amendment D-A7 (results/2026-12-22_support/PLAN.md of the branch bits, section 12) on Modal: real llama.cpp weight formats, five models, KL against f16.

The code is that of commit 2bc5b36 (C++ as in b218050; the binary in the volume was built from it), unchanged but for two flags of the build: a container may start on another processor than the build, so x86-64-v3 stands in place of `native`; the graphics card is
named (L4 = 89) because the build has no card. Source: git archive in ~/tenzo-big-raw/gguf_src.

    modal run --detach scripts/gguf_modal.py::build                                CPU: llama.cpp and the tool -> volume, tokenizers of all models checked
    modal run --detach scripts/gguf_modal.py::prepare --model salamandra-2b        CPU: download, f16, six formats -> volume
    modal run --detach scripts/gguf_modal.py::kl --model salamandra-2b             L4: KL, gates; ONLY after the go of cloud or the coordinator
    modal volume get tenzo-big da7/out LOCAL_DIR
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

import modal

SRC = pathlib.Path.home() / "tenzo-big-raw/gguf_src"
R, W, V = "/root/tenzo", pathlib.Path("/root/w"), pathlib.Path("/vol/da7")
app = modal.App("tenzo-big-da7")
vol = modal.Volume.from_name("tenzo-big", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu24.04", setup_dockerfile_commands=["RUN apt-get update && apt-get install -y python3 python3-pip git cmake g++ && ln -sf /usr/bin/python3 /usr/local/bin/python", "ENV PIP_BREAK_SYSTEM_PACKAGES=1"])
         .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("transformers==5.14.1", "numpy", "huggingface_hub", "hf_xet", "sentencepiece", "protobuf", "safetensors")
         .env(dict(PYTHONPATH=f"{R}/python:{R}/scripts", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1")))
if modal.is_local():
    image = image.add_local_dir(SRC, R)
KW = dict(image=image, volumes={"/vol": vol}, max_containers=1)
CORES = 8


def spend(what, t0, gpu, cores, gib):
    s = time.time() - t0
    print(f"SPEND da7 {what}: {s:.0f} s, about {s * (gpu + 0.0000131 * cores + 0.00000222 * gib) * 1.26:.2f} USD with the factor 1.26", flush=True)


def restore():
    subprocess.run(["tar", "xf", V / "build.tar", "-C", "/"], check=True)


@app.function(cpu=16, memory=16384, timeout=3600, **KW)
def build():
    t0 = time.time()
    V.mkdir(parents=True, exist_ok=True)
    W.mkdir(exist_ok=True)
    import gguf_kl as K
    log, ll = W / "build.log", W / "llama.cpp"
    K.sh(["git", "clone", "-q", "--depth", "1", "--branch", K.TAG, K.LLAMA, ll], log)
    head = subprocess.run(["git", "-C", ll, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == K.COMMIT, head
    tool = W / "tool"
    subprocess.run(["cp", "-r", f"{R}/tools/llamacpp_score", tool], check=True)
    c = (tool / "CMakeLists.txt").read_text()
    assert c.count("-march=native") == 1
    (tool / "CMakeLists.txt").write_text(c.replace("-march=native", "-march=x86-64-v3"))
    common = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=OFF"]
    K.sh(["cmake", "-S", tool, "-B", W / "b_kl", f"-DLLAMA_CPP_DIR={ll}", *common, "-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=89"], log)
    K.sh(["cmake", "--build", W / "b_kl", "--target", "llamacpp_kl", "-j20"], log)
    K.sh(["cmake", "-S", ll, "-B", W / "b_q", *common, "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_CURL=OFF"], log)
    K.sh(["cmake", "--build", W / "b_q", "--target", "llama-quantize", "-j20"], log)
    exe = subprocess.run(["find", W / "b_kl", "-name", "llamacpp_kl", "-type", "f"], capture_output=True, text=True).stdout.split()
    print("tool:", exe, subprocess.run(["ldd", exe[0]], capture_output=True, text=True).stdout, flush=True)
    subprocess.run([sys.executable, f"{R}/scripts/gguf_kl.py", "vocab", "--work", W], check=True)
    subprocess.run(["tar", "cf", V / "build.tar", "--exclude=*.o", "--exclude=.git", W / "llama.cpp", W / "b_q/bin", exe[0]], check=True)
    vol.commit()
    spend("build", t0, 0, 16, 16)


@app.function(cpu=CORES, memory=24576, timeout=3600, **KW)
def prepare(model: str):
    """The first half of gguf_kl.run with the same commands; the files are written under a temporary name and renamed when complete."""
    t0 = time.time()
    restore()
    import gguf_kl as K
    ll, d, log = W / "llama.cpp", V / "gguf" / model, W / "log.txt"
    d.mkdir(parents=True, exist_ok=True)
    tmp = W / "tmp.gguf"
    f16 = W / "f16.gguf"
    K.fetch(model, W / "hf", ["*.safetensors", *K.TOKENIZER])
    K.sh([sys.executable, ll / "convert_hf_to_gguf.py", W / "hf", "--outtype", "f16", "--outfile", f16], log)
    for q in ("F16", *K.FORMATS):
        if q != "F16":
            K.sh([W / "b_q/bin/llama-quantize", f16, tmp, q, 2 * CORES], log)
        src, dst = (f16, "f16") if q == "F16" else (tmp, q)
        print(q, K.audit(src, ll), flush=True)
        subprocess.run(["cp", src, d / "part"], check=True)
        (d / "part").rename(d / f"{dst}.gguf")
    (d / "READY").touch()
    vol.commit()
    spend(f"prepare {model}", t0, 0, CORES, 24)


@app.function(gpu="L4", cpu=CORES, memory=(16384, 32768), timeout=7200, **KW)
def kl(model: str, groups: int = 2, langs: str = "", max_windows: int = 0, out: str = "out", cublas: str = "auto"):
    t0 = time.time()
    assert (V / "gguf" / model / "READY").exists(), "prepare first"
    restore()
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    (W / model).mkdir(exist_ok=True)
    for f in (V / "gguf" / model).glob("*.gguf"):
        (W / model / f.name).symlink_to(f)
    stop = threading.Event()

    def saver():
        while not stop.wait(60):
            vol.commit()
    threading.Thread(target=saver, daemon=True).start()
    # os.cpu_count() names the processors of the whole host, not the share of this container
    go = f"import os, runpy, sys; os.cpu_count = lambda: {2 * CORES}; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    cmd = [sys.executable, "-c", go, f"{R}/scripts/gguf_kl.py", "run", "--work", W, "--model", model, "--out", V / out, "--cuda", "--keep", "--groups", groups, "--max-windows", max_windows, "--cublas-compute", cublas, *(["--langs", langs] if langs else [])]
    try:
        subprocess.run(list(map(str, cmd)), check=True)
    finally:
        stop.set()
        spend(f"kl {model}", t0, 0.000222, CORES, 16)
        vol.commit()
