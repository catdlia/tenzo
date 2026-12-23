# Needle runs with per-layer cache plans (results/2026-12-22_long/PLAN.md, L-A8). CONFIG["mode"] = "build": CPU kernel, compiles the engine for the T4 and saves it as work_75.tar.gz.
# CONFIG["mode"] = "run": two T4, the build comes from kernel_sources, one lane of languages per card. Do not edit CONFIG here: scripts/kaggle_push.py fills it.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import subprocess
import sys
import threading
import time

REPO, SRC, OUT, W = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working", "/tmp/w"
CUDA = ["cuda-nvcc-13-0", "cuda-cudart-dev-13-0", "libcublas-dev-13-0", "cuda-crt-13-0", "libnvptxcompiler-13-0", "cuda-driver-dev-13-0", "cuda-nvml-dev-13-0"]
os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", LONG_CUDA_ARCH="75", LONG_NATIVE="OFF", HF_HUB_DISABLE_PROGRESS_BARS="1")
T0, RES = time.time(), []


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd):
    say("$", cmd[:200])
    return subprocess.run(cmd, shell=True, check=True)


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def save(**kw):
    json.dump(dict(config=CONFIG, gpus=gpus, results=RES, elapsed_s=round(time.time() - T0), **kw), open(f"{OUT}/kernel_meta.json", "w"), indent=1)


gpus = out("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null").splitlines()
say("GPUs", gpus, "| nvcc", out("ls -d /usr/local/cuda*; which nvcc; ls /usr/local/cuda/lib64/libcudart.so*"), "|", out("nproc; free -g | sed -n 2p; df -h /tmp | tail -1; . /etc/os-release; echo $VERSION_ID"))
sh(f"git clone -q --filter=blob:none {REPO} {SRC} && git -C {SRC} checkout -q {CONFIG['commit']}")
sh(f"{sys.executable} -m pip install -q transformers=={CONFIG['transformers']} wonderwords")


def toolkit():
    """CUDA 13.0 compiler and libraries when the image has none (CPU kernels)."""
    if os.path.exists("/usr/local/cuda/bin/nvcc"):
        return
    v = out(". /etc/os-release; echo $VERSION_ID").replace(".", "")
    sh(f"wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu{v}/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/k.deb && dpkg -i /tmp/k.deb > /dev/null && apt-get update -qq")
    sh("apt-get install -y -qq --no-install-recommends " + " ".join(CUDA) + " > /tmp/apt.log 2>&1 || (tail -20 /tmp/apt.log; exit 1)")
    if not os.path.exists("/usr/local/cuda"):
        sh("ln -s /usr/local/cuda-13.0 /usr/local/cuda")


def engine(i, args, card=None):
    env = dict(os.environ, **({} if card is None else {"CUDA_VISIBLE_DEVICES": str(card)}))
    t = time.time()
    with open(f"{OUT}/log_{i}.txt", "a") as f:
        rc = subprocess.run([sys.executable, f"{SRC}/scripts/long_engine.py", "--plan-engine", "--work", W, *args.split()], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    RES.append(dict(lane=i, args=args, exit=rc, seconds=round(time.time() - t)))
    say("lane", i, "exit", rc, args, RES[-1]["seconds"], "s\n", "\n".join(open(f"{OUT}/log_{i}.txt", errors="replace").read().splitlines()[-6:])[-1500:])
    save()
    return rc


if CONFIG["mode"] == "build":
    toolkit()
    os.environ.update(PATH="/usr/local/cuda/bin:" + os.environ["PATH"], LDFLAGS="-Wl,--allow-shlib-undefined", CMAKE_BUILD_PARALLEL_LEVEL="4")
    say(out("nvcc --version | tail -2"))
    rc = engine("build", f"--out {OUT}/x --stage build")
    if rc:
        print(out(f"grep -nE 'error|Error' {W}/build_plan.log | head -20; tail -30 {W}/build_plan.log; tail -30 {W}/cmake_build_plan.log"))
        sys.exit(rc)
    say(out(f"LD_LIBRARY_PATH=/usr/local/cuda/lib64 ldd {W}/build_plan/llamacpp_needle | grep -vE 'libc.so|libm.so|vdso|ld-linux'"))
    # the CUDA run-time libraries travel along: the GPU image may carry another version
    sh(f"mkdir -p {W}/cudalib && cp -L /usr/local/cuda/lib64/libcudart.so.13 /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13 {W}/cudalib/")
    sh(f"tar czf {OUT}/work_75.tar.gz --exclude='*.o' --exclude='*.a' --exclude=.git/objects/pack/tmp* -C / tmp/w && ls -la {OUT}")
    sys.exit(0)

assert len(gpus) >= 2, gpus
sh(f"tar xzf {sorted(glob.glob('/kaggle/input/**/work_75.tar.gz', recursive=True))[0]} -C /")
os.environ["LD_LIBRARY_PATH"] = f"{W}/cudalib:" + os.environ.get("LD_LIBRARY_PATH", "")
missing = out(f"ldd {W}/build_plan/llamacpp_needle | grep 'not found'")
assert not missing, missing
for job in CONFIG["runs"]:                      # one model after another
    if engine("prep", f"--out /tmp/prep --stage prep {job['args']}"):
        break
    lanes = [threading.Thread(target=engine, args=(i, f"--out {OUT}/lane{i} --langs {l} {job['args']} --conds {job['conds']}", i)) for i, l in enumerate(CONFIG["langs"])]
    [t.start() for t in lanes]
    [t.join() for t in lanes]
    sh(f"rm -f {W}/gguf/*.gguf")                 # our own file of this kernel
sys.exit(0 if RES and all(r["exit"] == 0 for r in RES) else 1)
