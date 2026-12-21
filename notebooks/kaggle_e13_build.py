# E13: build llama.cpp + tools/llamacpp_score with CUDA (sm_75, all 16 flash-attention combinations of the grid G types
# f16/q8_0/q5_1/q4_0) on a Kaggle GPU kernel, and ship the binaries and shared libraries as this kernel's output. Scoring
# kernels mount that output as a kernel source. Copy of notebooks/kaggle_realkv_build.py; do not edit CONFIG here:
# scripts/kaggle_push_survey.py fills it from a job file and pushes.
#
# The AVX2 baseline (not -march=native) keeps the CPU part runnable on whichever Kaggle host a later kernel lands on.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = "https://github.com/catdlia/tenzo.git"
LLAMA = "https://github.com/ggml-org/llama.cpp"
LL, SRC, BLD, OUT = "/tmp/llama.cpp", "/tmp/tenzo", "/tmp/build", "/kaggle/working"
t0 = time.time()


def sh(*cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


smi = out("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader").splitlines()
print("GPUs:", smi, flush=True)
assert smi, "no GPU: this kernel needs the CUDA toolkit of the GPU image"
print(out("nvcc", "--version"), flush=True)

sh("git", "clone", "-q", "--depth", "1", "--branch", CONFIG["llama_tag"], LLAMA, LL)
head = out("git", "-C", LL, "rev-parse", "HEAD")
assert head == CONFIG["llama_commit"], f"llama.cpp {head} is not the pinned {CONFIG['llama_commit']}"
sh("git", "clone", "-q", REPO, SRC)
sh("git", "-C", SRC, "checkout", "-q", CONFIG["commit"])

# GGML_CUDA_FA_ALL_QUANTS is deprecated in this release (it means "all 64 K-V combinations incl. bf16 and f8"); the explicit
# list below is the full 4x4 grid G (types f16, q8_0, q5_1, q4_0; 16 pairs). iq4_nl has no CUDA FA kernel.
FA = ("f16-f16,f16-q8_0,f16-q5_1,f16-q4_0,"
      "q8_0-f16,q8_0-q8_0,q8_0-q5_1,q8_0-q4_0,"
      "q5_1-f16,q5_1-q8_0,q5_1-q5_1,q5_1-q4_0,"
      "q4_0-f16,q4_0-q8_0,q4_0-q5_1,q4_0-q4_0")
flags = ["-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}", "-DGGML_CUDA=ON", f"-DGGML_CUDA_FA_QUANTS={FA}",
         "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON",
         "-DGGML_F16C=ON", "-DGGML_BMI2=ON"]
print(out("sh", "-c", "ls -la /usr/local/cuda /usr/local/cuda/lib64 2>&1 | head -20; find / -name 'libcuda.so*' -not -path '*/proc/*' 2>/dev/null | head; "
                     "ldconfig -p | grep -i libcuda | head -3"), flush=True)
cfg = ["cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD]
tried = []
extra_sets = [[]]
cands = [c for c in out("sh", "-c", "find / \\( -name 'libcuda.so' -o -name 'libcuda.so.1' \\) -not -path '/proc/*' 2>/dev/null").splitlines()]
extra_sets += [[f"-DCUDA_driver_LIBRARY={c}"] for c in sorted(cands, key=lambda c: "stubs" not in c)[:2]]
extra_sets += [["-DGGML_CUDA_NO_VMM=ON"]]  # last resort: no direct link to libcuda (only the memory-pool strategy changes)
for extra in extra_sets:
    shutil.rmtree(BLD, ignore_errors=True)
    r = subprocess.run([*cfg, *flags, *extra])
    tried.append(dict(extra=extra, rc=r.returncode))
    print("configure", extra, "->", r.returncode, flush=True)
    if r.returncode == 0:
        flags += extra
        break
else:
    raise SystemExit(f"cmake configure failed: {tried}")
log = open(os.path.join(OUT, "build.log"), "w")
p = subprocess.Popen(["cmake", "--build", BLD, "--target", "llamacpp_score", "llamacpp_tok", "-j4"], stdout=log,
                     stderr=subprocess.STDOUT)
while p.poll() is None:
    time.sleep(120)
    print(f"building... {time.time() - t0:.0f}s", flush=True)
log.close()
tail = open(os.path.join(OUT, "build.log")).read()[-2500:]
print(tail, flush=True)
assert p.returncode == 0, "build failed"

bindir = os.path.join(OUT, "bin")
os.makedirs(bindir, exist_ok=True)
for exe in ("llamacpp_score", "llamacpp_tok"):
    shutil.copy2(os.path.join(BLD, exe), bindir)
for lib in glob.glob(os.path.join(BLD, "bin", "lib*.so*")):
    if os.path.islink(lib) and not lib.endswith(".so.1"):
        continue
    shutil.copy2(os.path.realpath(lib), os.path.join(bindir, os.path.basename(lib)))  # cp -L: file under its soname
meta = dict(configure_attempts=tried, config=CONFIG, nvcc=out("nvcc", "--version").splitlines()[-1], flags=flags, gpus=smi,
            cpu=[l for l in out("lscpu").splitlines() if "Model name" in l],
            files={f: os.path.getsize(os.path.join(bindir, f)) for f in sorted(os.listdir(bindir))},
            ldd=out("ldd", os.path.join(bindir, "llamacpp_score")).splitlines(), elapsed_s=round(time.time() - t0, 1))
json.dump(meta, open(os.path.join(OUT, "build_meta.json"), "w"), indent=1)
print(json.dumps(meta["files"]), "elapsed", meta["elapsed_s"], flush=True)
