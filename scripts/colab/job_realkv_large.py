#!/usr/bin/env python3
"""Job for the Colab VM, task C5: llama.cpp KV-cache grid of T53 on large dense models (results/2026-12-19_realkv_large/PLAN.md).

Adapted from notebooks/kaggle_realkv_run.py and notebooks/kaggle_realkv_build.py of T53 (files of T53 are not edited; this is a
new file). It is uploaded to the VM once (`colab upload scripts/colab/job_realkv_large.py /content/job_rkl.py`) and then called as
`colab exec -s NAME --timeout 0 --env STAGE=... --env MODEL=... -f scripts/colab/job_realkv_large.py`; long stages are started in the
background by this same file (STAGE=bg_*) and polled with STAGE=poll.

STAGE:
  setup     clone T53 at its pin and this branch at OWN_COMMIT, clone llama.cpp at the pinned commit, pip, GPU check (EXPECT_GPU)
  own       OWN_COMMIT=...: fetch and check out another commit of this branch (e.g. the one with the ids of E13-L)
  build     start the CUDA build (sm_80, flash-attention kernels of the 7 pre-registered K/V pairs) in the background
  dl        MODEL=...: download the pinned revision and verify sha256 of every shard (background)
  proc      MODEL=...: convert to Q8_0, V1, V4, grid, V2, clean up (background); needs `dl` and `build` finished
  poll      status of the background jobs, disk, memory, GPU
  pack      MODEL=...: zip the result directory to /content/out_<MODEL>.zip and print its sha256
  smoke_on  (SMOKE=1) MODEL=smoke is a tiny model: the same code path on a CPU VM, to find bugs before the GPU is paid for
ROT=off (proc, pack; Amendment C5-A1): the same grid with LLAMA_ATTN_ROT_DISABLE=1, backend label `cuda-a100-rotoff`, result directory
  `<model>-rotoff`; V2 and V4 are not repeated (they use f16/f16, where no rotation is applied); the log must prove the switch.
  e13l      MODEL=...: E13-L (results/2026-12-19_e13_large/PLAN_E13L.md): V1 on the 16 languages, then the grid C (rot on and off) on 14 languages, in three
            language tiers; downloads and converts the model if its GGUF is not on the disk (background; needs `build` finished)
  KEEP_GGUF=1 keeps the Q8_0 file after the grid (default: deleted); KEEP_HF=1 keeps the safetensors (default with ROT=off: deleted after V1).
DRY=1 only prints the commands.
"""
import glob
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

T53_REPO = "https://github.com/catdlia/tenzo.git"
T53_COMMIT = "1f62af8daed4b266d350f15f5bd150d39b23dbdd"          # claude/2026-12-19-realkv: tools/llamacpp_score, scripts/realkv_*, tenzo.kv (legacy32)
LLAMA_REPO, LLAMA_TAG = "https://github.com/ggml-org/llama.cpp", "v1.2.0"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
T53, OWN, LL, BLD, BIN = "/content/t53", "/content/own", "/content/llama.cpp", "/content/build", "/content/bin"
HFD, GGD, OUT, TEXTS = "/content/hf", "/content/gguf", "/content/out", "/content/texts"
SELF = "/content/job_rkl.py"
SRC_JSON = f"{OWN}/results/2026-12-19_realkv_large/sources.json"
DRY = os.environ.get("DRY") == "1"
BACKEND, CPU_BACKEND = "cuda-a100", "cpu-avx2-colab"
KV = "f16/f16,q8_0/q8_0,q4_0/q4_0,q4_0/f16,f16/q4_0,q4_0/q8_0,q8_0/q4_0"
FA = "f16-f16,q8_0-q8_0,q4_0-q4_0,q4_0-f16,f16-q4_0,q4_0-q8_0,q8_0-q4_0"
T0 = time.time()

H3 = "results/2026-11-24_agent2/H3"
RK = "results/2026-12-19_realkv/ids"
QW32 = dict(corpus="flores32", texts="windows_flores_texts.json", text_key="{lang}_text",
            ids=dict(en=f"{H3}/flores_qwen_en.ids", uk=f"{H3}/flores_qwen_uk.ids"))
GM32 = dict(corpus="flores32", texts="windows_flores_texts.json", text_key="{lang}_text",
            ids=dict(en=f"{RK}/flores32_gemma-it_en.ids", uk=f"{RK}/flores32_gemma-it_uk.ids"))
GM11 = dict(corpus="flores11", texts="flores11_texts.json", text_key="{lang}",
            ids=dict(en=f"{RK}/flores11_gemma-it_en.ids", bg=f"{RK}/flores11_gemma-it_bg.ids"))
MODELS = {   # `v2`: the HF reference of PLAN section 7 (device, regimes, number of windows, corpus)
    "qwen2.5-14b": dict(bos=151643, vocab_rows=152064, corpora=[QW32], v2=dict(device="cuda", regimes=["legacy", "legacy32"], windows=4, corpus=0)),
    "qwen2.5-32b": dict(bos=151643, vocab_rows=152064, corpora=[QW32], v2=dict(device="cpu", regimes=["legacy", "legacy32"], windows=2, corpus=0)),
    "qwen2.5-7b": dict(bos=151643, vocab_rows=152064, corpora=[QW32], v2=dict(device="cuda", regimes=["legacy", "legacy32"], windows=4, corpus=0)),
    "gemma-2-27b-it": dict(bos=2, vocab_rows=256000, corpora=[GM11, GM32], v2=dict(device="cpu", regimes=["legacy"], windows=2, corpus=0)),
    "bggpt-gemma-2-27b-it-v1.0": dict(bos=2, vocab_rows=256000, corpora=[GM11, GM32], v2=dict(device="cpu", regimes=["legacy"], windows=2, corpus=0)),
    # not a result: a tiny model through the same code path, on a CPU VM (SMOKE=1); nothing of it is kept
    "smoke": dict(bos=151643, vocab_rows=151936, corpora=[QW32], v2=dict(device="cpu", regimes=["legacy", "legacy32"], windows=1, corpus=0),
                  repo="Qwen/Qwen2.5-0.5B", revision=None),
}
ENV = dict(os.environ, PYTHONPATH=f"{T53}/python:{LL}/gguf-py", HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "LLAMA_ATTN_ROT_DISABLE"):   # no token is used anywhere in this task;
    ENV.pop(_k, None)   # the rotation switch is never inherited: it is set explicitly, or not at all (Amendment C5-A1)
ROTOFF = os.environ.get("ROT") == "off"
BACKEND_ROTOFF = "cuda-a100-rotoff"
ROT_ENV = {"LLAMA_ATTN_ROT_DISABLE": "1"}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None, env=None, check=True, cwd=None, timeout=None):
    say("+", cmd if isinstance(cmd, str) else shlex.join(cmd))
    if DRY:
        return 0
    f = open(log, "a") if log else None
    try:
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=f or subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", env=dict(ENV, **(env or {})), cwd=cwd)
        if not f:   # the kernel does not forward a child's stdout: relay it line by line
            for line in p.stdout:
                print(line, end="", flush=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = -9
            say("TIMEOUT", timeout, "s:", cmd if isinstance(cmd, str) else shlex.join(cmd))
    finally:
        if f:
            f.close()
    if check and rc:
        raise RuntimeError(f"exit {rc}: {cmd}")
    return rc


def out(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:   # e.g. nvidia-smi on a CPU machine (also the laptop in DRY mode)
        return ""


def sources():
    return json.load(open(SRC_JSON))["models"]


def trim_log(path, keep=400):
    pat = re.compile(r"llamacpp_score|flash_attn|n_ctx |n_ubatch|KV buffer|model buffer|compute buffer|offloaded|graph:|"
                     r"print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab|vocab type|n_swa|f_attn_logit|f_final_logit)|"
                     r"ggml_cuda_init|Device \d|CUDA\d|type_k|type_v|error|ERROR|failed|out of memory|n_rot_|attention rotation|ATTN_ROT")
    if not os.path.exists(path):
        return
    lines = [l for l in open(path, errors="replace").read().splitlines() if pat.search(l) and "llama_graph_n_input" not in l]
    open(path, "w").write("\n".join(lines[:keep]) + "\n")


def rot_report(log):
    """Rotation state as llama.cpp logs it for every context (llama-kv-cache.cpp: `n_rot_k = N`, `n_rot_v = N`, and `attention rotation
    force disabled (LLAMA_ATTN_ROT_DISABLE)` when the switch is on). Read from the RAW log, before trim_log."""
    txt = open(log, errors="replace").read() if os.path.exists(log) else ""
    k = [int(x) for x in re.findall(r"n_rot_k = (\d+)", txt)]
    v = [int(x) for x in re.findall(r"n_rot_v = (\d+)", txt)]
    return dict(n_rot_k=sorted(set(k)), n_rot_v=sorted(set(v)), contexts_k=len(k), contexts_v=len(v),
                force_disabled_lines=len(re.findall(r"attention rotation force disabled \(LLAMA_ATTN_ROT_DISABLE\)", txt)))


def background(tag, stage, **env):
    log, done = f"/content/job_{tag}.log", f"/content/job_{tag}.done"
    cmd = f"{shlex.quote(sys.executable)} {SELF}; echo $? > {done}"
    say("[bg]", tag, stage, env)
    if DRY:
        return
    pathlib.Path(done).unlink(missing_ok=True)
    subprocess.Popen(["bash", "-c", cmd], env=dict(ENV, STAGE=stage, **env), stdout=open(log, "w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    print(f"started {tag}; poll with STAGE=poll (log {log}, marker {done})")


# ----------------------------------------------------------------------------------------------------------- setup
def stage_setup():
    smi = out("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
    print("GPU:", smi or "none", "| cpus:", os.cpu_count(), "|", out("sh", "-c", "free -g | sed -n 2p"), "|", out("sh", "-c", "df -h /content | tail -1"))
    print("tools:", {t: shutil.which(t) for t in ("nvcc", "cmake", "g++", "ninja", "git")}, "|", out("sh", "-c", "nvcc --version | tail -1"))
    if os.environ.get("SMOKE") != "1":
        want = os.environ.get("EXPECT_GPU", "A100-SXM4-40GB")
        assert want in smi, f"expected {want}, got {smi!r}: stop and re-plan, do not run on another device type"
    sh(["git", "clone", "-q", T53_REPO, T53])
    sh(["git", "-C", T53, "checkout", "-q", T53_COMMIT])
    sh(["git", "clone", "-q", T53_REPO, OWN])
    sh(["git", "-C", OWN, "checkout", "-q", os.environ["OWN_COMMIT"]])
    sh(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, LLAMA_REPO, LL])
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1", "accelerate", "sentencepiece", "protobuf"])
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", T53])
    if DRY:
        return
    assert out("git", "-C", T53, "rev-parse", "HEAD") == T53_COMMIT
    assert out("git", "-C", LL, "rev-parse", "HEAD") == LLAMA_COMMIT, "llama.cpp is not the pinned commit"
    print("T53", T53_COMMIT, "| llama.cpp", LLAMA_COMMIT, "| own", out("git", "-C", OWN, "rev-parse", "HEAD"))
    for d in (OUT, GGD, HFD):
        os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------------------------------------------------ build
def run_build():
    smoke = os.environ.get("SMOKE") == "1"
    flags = ["-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DGGML_FMA=ON",
             "-DGGML_F16C=ON", "-DGGML_BMI2=ON"]
    if not smoke:
        flags += ["-DGGML_CUDA=ON", f"-DGGML_CUDA_FA_QUANTS={FA}", "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=80"]
    cfg = ["cmake", "-S", f"{T53}/tools/llamacpp_score", "-B", BLD]
    extra_sets, tried = [[]], []
    if not smoke:
        cands = out("sh", "-c", "find / \\( -name 'libcuda.so' -o -name 'libcuda.so.1' \\) -not -path '/proc/*' 2>/dev/null").splitlines()
        extra_sets += [[f"-DCUDA_driver_LIBRARY={c}"] for c in sorted(cands, key=lambda c: "stubs" not in c)[:2]]
        extra_sets += [["-DGGML_CUDA_NO_VMM=ON"]]   # last resort (T53 amendment A1): only the memory-pool strategy changes
    for extra in extra_sets:
        shutil.rmtree(BLD, ignore_errors=True)
        rc = subprocess.run([*cfg, *flags, *extra]).returncode
        tried.append(dict(extra=extra, rc=rc))
        say("configure", extra, "->", rc)
        if rc == 0:
            flags += extra
            break
    else:
        raise SystemExit(f"cmake configure failed: {tried}")
    sh(["cmake", "--build", BLD, "--target", "llamacpp_score", "llamacpp_tok", f"-j{min(8, os.cpu_count() or 4)}"], log="/content/build.log")
    os.makedirs(BIN, exist_ok=True)
    for exe in ("llamacpp_score", "llamacpp_tok"):
        shutil.copy2(f"{BLD}/{exe}", BIN)
    for lib in glob.glob(f"{BLD}/bin/lib*.so*"):
        if os.path.islink(lib) and not lib.endswith(".so.1"):
            continue
        shutil.copy2(os.path.realpath(lib), f"{BIN}/{os.path.basename(lib)}")
    meta = dict(configure_attempts=tried, flags=flags, nvcc=out("sh", "-c", "nvcc --version | tail -1"), gpu=out("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
                cpu=[l for l in out("lscpu").splitlines() if "Model name" in l], files={f: os.path.getsize(f"{BIN}/{f}") for f in sorted(os.listdir(BIN))},
                ldd=out("ldd", f"{BIN}/llamacpp_score").splitlines(), elapsed_s=round(time.time() - T0, 1), t53=T53_COMMIT, llama=LLAMA_COMMIT)
    os.makedirs(OUT, exist_ok=True)
    json.dump(meta, open(f"{OUT}/build_meta.json", "w"), indent=1)
    trim_log("/content/build.log", 200)
    say("build done", meta["files"])


# ------------------------------------------------------------------------------------------------------- download
def model_repo(key):
    m = MODELS[key]
    if "repo" in m:
        return m["repo"], m["revision"], None
    s = sources()[key]
    return s["repo"], s["revision"], s["shards"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_dl(key):
    from huggingface_hub import snapshot_download

    repo, rev, shards = model_repo(key)
    local = f"{HFD}/{key}"
    t = time.time()
    snapshot_download(repo, revision=rev, local_dir=local, allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt"])
    say("downloaded", repo, rev, f"{time.time() - t:.0f}s", "| disk:", out("sh", "-c", "df -h /content | tail -1"))
    files = sorted(glob.glob(f"{local}/*.safetensors"))
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        got = dict(zip([os.path.basename(f) for f in files], ex.map(sha256_file, files)))
    res = dict(repo=repo, revision=rev, sha256_computed=got, sha256_seconds=round(time.time() - t, 1))
    if shards:
        bad = [k for k, v in shards.items() if got.get(k) != v["sha256"]]
        res["sha256_match_hub"] = not bad and set(got) == set(shards)
        assert res["sha256_match_hub"], f"sha256 differs from the Hub's lfs oid: {bad or sorted(set(got) ^ set(shards))}"
    os.makedirs(f"{OUT}/{key}", exist_ok=True)
    json.dump(res, open(f"{OUT}/{key}/download.json", "w"), indent=1)
    say("sha256 verified for", len(got), "shards", f"{res['sha256_seconds']}s")


# ------------------------------------------------------------------------------------------------------- pipeline
def score_cmd(gguf, name, backend, out_dir, corpus, kv, ngl, threads, max_windows=0):
    cmd = [f"{BIN}/llamacpp_score", "--model", gguf, "--name", name, "--wtype", "Q8_0", "--backend", backend, "--out", out_dir,
           "--kv", kv, "--threads", str(threads), "--n-gpu-layers", str(ngl)]
    for lang, path in corpus["ids"].items():
        cmd += ["--ids", f"{lang}={T53}/{path}"]
    if max_windows:
        cmd += ["--max-windows", str(max_windows)]
    return cmd


def offload_status(log):
    m = re.findall(r"offloaded (\d+)/(\d+) layers", open(log, errors="replace").read()) if os.path.exists(log) else []
    return dict(offloaded=[int(m[-1][0]), int(m[-1][1])] if m else None, all_on_gpu=bool(m) and m[-1][0] == m[-1][1])


def trim_log_lean(path, head=100):
    """Log of a long run: the first `head` lines that trim_log keeps (one context in full), then only the lines that matter for every context:
    the scorer's own lines, the KV buffer sizes, the rotation lines, offload and errors."""
    if not os.path.exists(path):
        return
    allv = open(path, errors="replace").read().splitlines()
    pat = re.compile(r"\[llamacpp_score\]|KV buffer size|n_rot_k|n_rot_v|attention rotation|offloaded|error|ERROR|failed|out of memory")
    first = [l for l in allv[:400] if re.search(r"ggml_cuda_init|Device \d|print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab)|llama_prepare", l)][:head]
    open(path, "w").write("\n".join(first + [l for l in allv if pat.search(l)]) + "\n")


# E13-L (PLAN_E13L.md): grid C of the E13 plan section 2, the languages of section 3, in tiers (cut order of section 10: main -> extended -> Japanese)
E13L_FAMILY = {"qwen2.5-14b": "qwen", "qwen2.5-32b": "qwen", "gemma-2-27b-it": "gemma2"}
E13L_TIERS = [("main", ["de", "bg", "pl", "cs", "tr", "el"]), ("extended", ["fr", "kk", "fi", "ka", "ar", "hi", "zh"]), ("japanese", ["ja"])]
E13L_ALL_LANGS = ["en", "de", "uk", "bg", "pl", "cs", "tr", "el", "fr", "kk", "fi", "ka", "ar", "hi", "zh", "ja"]
E13L_REUSE = ["en", "uk"]   # cells already scored in C5 / C5-B (the ids files are byte-identical to the T53 ones, checked in the table script)
E13L_KV_ON = "f16/f16,q8_0/q8_0,q8_0/q4_0,q4_0/f16,f16/q4_0,q4_0/q4_0"
E13L_KV_OFF = "q8_0/q8_0,q8_0/q4_0,q4_0/f16,f16/q4_0,q4_0/q4_0"   # f16/f16 has no rotation: one row, rot = na


def e13l_score_cmd(bin_dir, ids_dir, gguf, name, backend, out_dir, family, langs, kv, ngl, threads, max_windows=0):
    cmd = [f"{bin_dir}/llamacpp_score", "--model", gguf, "--name", name, "--wtype", "Q8_0", "--backend", backend, "--out", out_dir, "--kv", kv,
           "--threads", str(threads), "--n-gpu-layers", str(ngl)]
    for lg in langs:
        cmd += ["--ids", f"{lg}={ids_dir}/e13l_{family}_{lg}.ids"]
    if max_windows:
        cmd += ["--max-windows", str(max_windows)]
    return cmd


def run_e13l_calls(key, d, gguf, meta, save, bin_dir=None, ids_dir=None, backend_on=None, ngl=999, threads=4, max_windows=0, tiers=None, extra_env=None):
    """The scoring calls of E13-L: for every tier, rot on (variable unset) and rot off (variable set), the raw log is parsed for the rotation state."""
    bin_dir, family = bin_dir or BIN, E13L_FAMILY[key]
    ids_dir = ids_dir or f"{OWN}/results/2026-12-19_e13_large/ids"
    b_on, b_off = backend_on or BACKEND, (backend_on or BACKEND) + "-rotoff"
    base_env = dict(LD_LIBRARY_PATH=f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}", **(extra_env or {}))
    meta.setdefault("e13l_calls", {})
    for tier, langs in (tiers or E13L_TIERS):
        for rot, kv, backend, env in (("on", E13L_KV_ON, b_on, base_env), ("off", E13L_KV_OFF, b_off, dict(base_env, **ROT_ENV))):
            tag = f"{tier}_{rot}"
            gd = f"{d}/scores/e13l/{key}.{backend}.q8_0"
            os.makedirs(gd, exist_ok=True)
            log = f"{d}/validation/e13l_{tag}.raw.log"
            t = time.time()
            sh(e13l_score_cmd(bin_dir, ids_dir, gguf, key, backend, gd, family, langs, kv, ngl, threads, max_windows), log=log, env=env)
            rr = rot_report(log)
            ok = (rr["contexts_k"] > 0 and rr["n_rot_k"] == [0] and rr["n_rot_v"] == [0] and rr["force_disabled_lines"] > 0) if rot == "off" else \
                 (rr["contexts_k"] > 0 and max(rr["n_rot_k"]) > 0 and rr["force_disabled_lines"] == 0)
            meta["e13l_calls"][tag] = dict(langs=langs, kv=kv, backend=backend, seconds=round(time.time() - t, 1), rot=rr, rot_ok=ok,
                                          offload=offload_status(log) if ngl else None)
            trim_log_lean(log)
            save()
            assert ok, f"rotation state of the call {tag} is not the intended one: {rr}"


def lp_lines(path):
    """{window: [lp...]} of a score file (the `w` line carries the timing, which is not compared)."""
    res, cur = {}, None
    for line in open(path, errors="replace"):
        if line.startswith("w "):
            cur = int(line.split()[1])
        elif line.startswith("lp ") and cur is not None:
            res[cur] = [float(x) for x in line.split()[1:]]
    return res


def cmp_lp_files(a, b):
    """Two score files of the same windows: same shape, max |dlp|, pooled-NLL ratio (new/old, positive nats) and bit identity.
    The `w` timings are ignored (lp_lines); `bit_identical` means the lp values agree exactly, window by window."""
    x, y = lp_lines(a), lp_lines(b)
    same = set(x) == set(y) and all(len(x[w]) == len(y[w]) for w in x)
    mx = max((abs(p - q) for w in x for p, q in zip(x[w], y.get(w, []))), default=None) if same else None
    ratio = (sum(-t for w in y for t in y[w]) / sum(-t for w in x for t in x[w])) if same else None
    return dict(same_shape=same, max_abs_dlp=mx, pooled_ratio=round(ratio, 8) if ratio is not None else None,
                bit_identical=bool(same and mx == 0.0))


def identity_f16(name, c, gd):
    """Amendment C5-A1: f16/f16 is not touched by the rotation (only a quantized cache is rotated), so the rot-off f16/f16 scores must equal
    the committed C5 (rot-on) f16/f16 scores of the same model and corpus; the max abs difference of the log-probs is recorded."""
    res = {}
    for lg in c["ids"]:
        a = f"{OWN}/results/2026-12-19_realkv_large/scores/{c['corpus']}/{name}.{BACKEND}.q8_0/f16_f16_{lg}.txt"
        b = f"{gd}/f16_f16_{lg}.txt"
        if not (os.path.exists(a) and os.path.exists(b)):
            res[lg] = dict(status="no_reference" if not os.path.exists(a) else "missing")
            continue
        x, y = lp_lines(a), lp_lines(b)
        same = set(x) == set(y) and all(len(x[w]) == len(y[w]) for w in x)
        mx = max((abs(p - q) for w in x for p, q in zip(x[w], y.get(w, []))), default=None) if same else None
        res[lg] = dict(windows=len(x), same_shape=same, max_abs_dlp=mx, bit_identical=bool(same and mx == 0.0))
    return dict(f16_identity=res)


def run_proc(key):
    m, name = MODELS[key], key
    smoke = key == "smoke"
    backend = BACKEND_ROTOFF if ROTOFF else BACKEND
    d = f"{OUT}/{name}-rotoff" if ROTOFF else f"{OUT}/{name}"
    os.makedirs(f"{d}/validation", exist_ok=True)
    hf, gguf = f"{HFD}/{name}", f"{GGD}/{name}-q8_0.gguf"
    meta = dict(name=name, t53_commit=T53_COMMIT, llama_commit=LLAMA_COMMIT, own_commit=out("git", "-C", OWN, "rev-parse", "HEAD"), backend=backend,
                attn_rot="off (LLAMA_ATTN_ROT_DISABLE=1, Amendment C5-A1)" if ROTOFF else "on (llama.cpp default at the pin)",
                gpu=out("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"), kv=KV, steps={}, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    for dj in (f"{d}/download.json", f"{OUT}/{name}/download.json"):
        if os.path.exists(dj):
            meta["download"] = json.load(open(dj))
            break

    def save():
        json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)

    def step(label):
        meta["steps"][label] = dict(t0=time.time())
        say("STEP", label)
        save()

    def done(label, **kw):
        s = meta["steps"][label]
        s.update(seconds=round(time.time() - s.pop("t0"), 1), **kw)
        save()

    try:
        # 1. conversion by the pinned commit of convert_hf_to_gguf.py, then the tensor audit (as in T53)
        step("convert")
        sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "q8_0", "--outfile", gguf], log=f"{d}/validation/convert.log")
        trim_log(f"{d}/validation/convert.log")
        sys.path.insert(0, f"{LL}/gguf-py")
        from gguf import GGUFReader

        rd = GGUFReader(gguf)
        types, sig = {}, hashlib.sha256()
        for t in rd.tensors:
            types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
            sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
        c5m = f"{OWN}/results/2026-12-19_realkv_large/meta/{name}.json"
        sig_c5 = json.load(open(c5m))["steps"]["convert"]["audit"]["tensor_signature_sha256"] if ROTOFF and os.path.exists(c5m) else None
        done("convert", gguf_bytes=os.path.getsize(gguf), audit=dict(n_tensors=len(rd.tensors), types=types, tensor_signature_sha256=sig.hexdigest()),
             tensor_signature_equal_c5=None if sig_c5 is None else sig_c5 == sig.hexdigest())
        # 2. V1: vocabulary of the GGUF against the HF tokenizer, on every corpus of the model (stops the model if it fails)
        step("v1")
        v1 = {}
        for c in m["corpora"]:
            o = f"{d}/validation/v1_{c['corpus']}.json"
            cmd = [sys.executable, f"{T53}/scripts/realkv_v1_tokens.py", "--gguf", gguf, "--tokenizer", f"{hf}/tokenizer.json", "--bos", str(m["bos"]),
                   "--tok-bin", f"{BIN}/llamacpp_tok", "--texts", f"{TEXTS}/{c['texts']}", "--text-key", c["text_key"],
                   "--hf-vocab-rows", str(m["vocab_rows"]), "--scratch", f"/tmp/v1_{name}", "--out", o]
            for lang, path in c["ids"].items():
                cmd += ["--ids", f"{lang}={T53}/{path}"]
            rc = sh(cmd, log=f"{d}/validation/v1_{c['corpus']}.log", env=dict(LD_LIBRARY_PATH=f"{BIN}:{os.environ.get('LD_LIBRARY_PATH', '')}"), check=False)
            v1[c["corpus"]] = dict(rc=rc)
        done("v1", result=v1)
        assert not any(v["rc"] for v in v1.values()), "V1 failed: the GGUF vocabulary is not the HF one"
        if ROTOFF and os.environ.get("KEEP_HF") != "1":   # V2 is not repeated: the weights in bf16 are not needed any more (the owner's rule: delete right after use)
            for f in glob.glob(f"{hf}/*.safetensors"):
                os.remove(f)
            say("safetensors deleted | disk:", out("sh", "-c", "df -h /content | tail -1"))
        envg = dict(LD_LIBRARY_PATH=f"{BIN}:{os.environ.get('LD_LIBRARY_PATH', '')}")
        envc = dict(envg, CUDA_VISIBLE_DEVICES="")
        if ROTOFF:
            envg = dict(envg, **ROT_ENV)   # explicit, not inherited
            step("rot_probe")   # PROOF that the switch works at this pin, before the grid: one window, q4_0/q4_0, switch unset and set
            c0p = m["corpora"][0]
            pr = {}
            for tag, e in (("rot_on_default", dict(LD_LIBRARY_PATH=envg["LD_LIBRARY_PATH"])), ("rot_off", envg)):
                pdir = f"/tmp/probe_{name}_{tag}"
                shutil.rmtree(pdir, ignore_errors=True)
                sh(score_cmd(gguf, name, CPU_BACKEND if smoke else BACKEND, pdir, c0p, "q4_0/q4_0", 0 if smoke else 999, (os.cpu_count() or 4) if smoke else 4, 1),
                   log=f"{d}/validation/probe_{tag}.raw.log", env=dict(e, CUDA_VISIBLE_DEVICES="") if smoke else e)
                pr[tag] = rot_report(f"{d}/validation/probe_{tag}.raw.log")
                trim_log(f"{d}/validation/probe_{tag}.raw.log", 120)
            meta["rot_probe"] = pr
            ok = (pr["rot_on_default"]["n_rot_k"] != [0] and pr["rot_on_default"]["contexts_k"] > 0 and pr["rot_off"]["n_rot_k"] == [0]
                  and pr["rot_off"]["n_rot_v"] == [0] and pr["rot_off"]["force_disabled_lines"] > 0)
            done("rot_probe", ok=ok, probe=pr)
            assert ok, f"the rotation switch is not proven by the log: {pr}"
        threads_cpu = os.cpu_count() or 4
        # 3. V4: CUDA against the CPU path of the same binary, f16/f16, windows 0-1 of the first corpus
        c0 = m["corpora"][0]
        langs0 = ",".join(c0["ids"])
        if not smoke and not ROTOFF:
            step("v4")
            vd = f"{d}/validation/v4"
            sh(score_cmd(gguf, name, BACKEND, f"{vd}/{name}.cuda", c0, "f16/f16", 999, 4, 2), log=f"{vd}.cuda.log", env=envg)
            trim_log(f"{vd}.cuda.log")
            off = offload_status(f"{vd}.cuda.log")
            meta["offload"] = off
            save()
            assert off["all_on_gpu"], f"not all layers on the GPU: {off} -> skip the model (no partial offload)"
            rc = sh(score_cmd(gguf, name, CPU_BACKEND, f"{vd}/{name}.cpu", c0, "f16/f16", 0, threads_cpu, 2), log=f"{vd}.cpu.log", env=envc,
                    check=False, timeout=1500)
            trim_log(f"{vd}.cpu.log")
            if rc == 0:
                sh([sys.executable, f"{T53}/scripts/realkv_v2_compare.py", "--a", f"{vd}/{name}.cuda/f16_f16", "--b", f"{vd}/{name}.cpu/f16_f16",
                    "--langs", langs0, "--windows", "0-1", "--lo", "0.99", "--hi", "1.01", "--label",
                    f"V4 {name}: CUDA f16/f16 against the CPU path (avx2) on the same machine", "--out", f"{d}/validation/v4.json"], check=False)
            done("v4", cpu_rc=rc, passed=json.load(open(f"{d}/validation/v4.json")).get("passed") if os.path.exists(f"{d}/validation/v4.json") else None)
        # 4. the grid (stops the model if everything does not fit on the GPU)
        for c in m["corpora"]:
            step(f"grid_{c['corpus']}")
            gd = f"{d}/scores/{c['corpus']}/{name}.{backend}.q8_0"
            os.makedirs(gd, exist_ok=True)
            if smoke:
                sh(score_cmd(gguf, name, CPU_BACKEND, gd, c, "f16/f16,q4_0/q4_0", 0, threads_cpu, 2), log=f"{gd}/run.log",
                   env=dict(envc, **ROT_ENV) if ROTOFF else envc)
            else:
                sh(score_cmd(gguf, name, backend, gd, c, KV, 999, 4), log=f"{gd}/run.log", env=envg)
            rr = rot_report(f"{gd}/run.log") if ROTOFF else None   # from the RAW log, before trimming
            (trim_log_lean if ROTOFF else trim_log)(f"{gd}/run.log")
            if ROTOFF:
                ok = rr["contexts_k"] > 0 and rr["n_rot_k"] == [0] and rr["n_rot_v"] == [0] and rr["force_disabled_lines"] > 0
                done(f"grid_{c['corpus']}", offload=offload_status(f"{gd}/run.log"), rot=rr, rot_ok=ok, **identity_f16(name, c, gd))
                assert ok, f"rotation is not off in the grid log: {rr}"
            else:
                done(f"grid_{c['corpus']}", offload=offload_status(f"{gd}/run.log"))
        # GGUF is not needed any more (kept only on request: the same VM may score the same model again)
        if os.path.exists(gguf) and not (ROTOFF and os.environ.get("KEEP_GGUF") == "1"):
            os.remove(gguf)
        if ROTOFF:
            meta["finished"] = True   # V2 and V4 are not repeated (Amendment C5-A1): f16/f16 is the identity check above
            return
        # 5. V2: the HF reference on the CPU or the GPU (PLAN section 7), after the grid so that a slow reference cannot cost the grid
        v2 = m["v2"]
        c2 = m["corpora"][v2["corpus"]]
        langs2 = ",".join(c2["ids"])
        for regime in v2["regimes"]:
            step(f"v2_{regime}")
            hd = f"{d}/validation/hf_ref/{regime}"
            os.makedirs(hd, exist_ok=True)
            cmd = [sys.executable, "-m", "tenzo.kv.cli", "--model", hf, "--name", name, "--device", v2["device"], "--dtype", regime, "--threads",
                   str(os.cpu_count() or 4), "--schemes", "fp", "--out", hd, "--max-windows", str(v2["windows"]), "--chunk", "2"]
            for lang, path in c2["ids"].items():
                cmd += ["--ids", f"{lang}={T53}/{path}"]
            rc = sh(cmd, log=f"{hd}/run.log", check=False, timeout=2400)
            if rc == 0:
                grid_dir = f"{d}/scores/{c2['corpus']}/{name}.{BACKEND}.q8_0/f16_f16"
                sh([sys.executable, f"{T53}/scripts/realkv_v2_compare.py", "--a", grid_dir, "--b", f"{hd}/fp", "--langs", langs2, "--windows",
                    f"0-{v2['windows'] - 1}", "--lo", "0.99", "--hi", "1.01", "--label", f"V2 {name}: llama.cpp {BACKEND} f16/f16 Q8_0 against HF {regime} ({v2['device']})",
                    "--out", f"{d}/validation/v2_{regime}.json"], check=False)
            trim_log(f"{hd}/run.log", 80)
            done(f"v2_{regime}", rc=rc, device=v2["device"], windows=v2["windows"])
        meta["finished"] = True
    except Exception:  # noqa: BLE001
        meta["error"] = traceback.format_exc()[-3000:]
        say("ERROR", meta["error"])
        raise
    finally:
        if os.path.exists(gguf) and not (ROTOFF and os.environ.get("KEEP_GGUF") == "1" and meta.get("finished")):
            os.remove(gguf)
        meta["ended"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        save()


def run_e13l(key):
    """E13-L, one model: GGUF (kept from C5-B, or downloaded and converted again), V1 on the 16 languages of its family, the grid C in tiers."""
    m, name, family = MODELS[key], key, E13L_FAMILY[key]
    d = f"{OUT}/{name}-e13l"
    os.makedirs(f"{d}/validation", exist_ok=True)
    hf, gguf = f"{HFD}/{name}", f"{GGD}/{name}-q8_0.gguf"
    meta = dict(name=name, t53_commit=T53_COMMIT, llama_commit=LLAMA_COMMIT, own_commit=out("git", "-C", OWN, "rev-parse", "HEAD"), family=family,
                gpu=out("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"), steps={}, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                kv_on=E13L_KV_ON, kv_off=E13L_KV_OFF, tiers=E13L_TIERS)

    def save():
        json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)

    def step(label):
        meta["steps"][label] = dict(t0=time.time())
        say("STEP", label)
        save()

    def done(label, **kw):
        s = meta["steps"][label]
        s.update(seconds=round(time.time() - s.pop("t0"), 1), **kw)
        save()

    try:
        if not os.path.exists(gguf):
            if not glob.glob(f"{hf}/*.safetensors"):
                step("download")
                run_dl(key)
                done("download")
                if os.path.exists(f"{OUT}/{name}/download.json"):
                    meta["download"] = json.load(open(f"{OUT}/{name}/download.json"))
            step("convert")
            sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "q8_0", "--outfile", gguf], log=f"{d}/validation/convert.log")
            trim_log(f"{d}/validation/convert.log")
            done("convert", gguf_bytes=os.path.getsize(gguf))
            for f in glob.glob(f"{hf}/*.safetensors"):   # bf16 on the VM is deleted at once after its last use
                os.remove(f)
        sys.path.insert(0, f"{LL}/gguf-py")
        from gguf import GGUFReader

        sig = hashlib.sha256()
        for t in GGUFReader(gguf).tensors:
            sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
        meta["tensor_signature_sha256"] = sig.hexdigest()
        c5 = f"{OWN}/results/2026-12-19_realkv_large/meta/{name}.json"
        if os.path.exists(c5):
            ref = json.load(open(c5))["steps"]["convert"]["audit"]["tensor_signature_sha256"]
            meta["tensor_signature_equal_c5"] = ref == meta["tensor_signature_sha256"]
        step("v1")
        o = f"{d}/validation/v1_e13l.json"
        cmd = [sys.executable, f"{T53}/scripts/realkv_v1_tokens.py", "--gguf", gguf, "--tokenizer", f"{hf}/tokenizer.json", "--bos", str(m["bos"]),
               "--tok-bin", f"{BIN}/llamacpp_tok", "--texts", f"{TEXTS}/e13l_texts_{family}.json", "--text-key", "{lang}_text",
               "--hf-vocab-rows", str(m["vocab_rows"]), "--scratch", f"/tmp/v1_e13l_{name}", "--out", o]
        for lg in E13L_ALL_LANGS:
            cmd += ["--ids", f"{lg}={OWN}/results/2026-12-19_e13_large/ids/e13l_{family}_{lg}.ids"]
        rc = sh(cmd, log=f"{d}/validation/v1_e13l.log", env=dict(LD_LIBRARY_PATH=f"{BIN}:{os.environ.get('LD_LIBRARY_PATH', '')}"), check=False)
        done("v1", rc=rc)
        assert rc == 0, "V1 failed on the E13-L windows: the model is not scored (PLAN_E13L.md)"
        if os.environ.get("NCTX_CHECK") == "1":
            # Amendment E13L-A3 (A3 point 1 of the E13 plan): one model per device proves that `n_ctx` alone does not move
            # the base - f16/f16 EN and UK of this model scored in a call whose n_ctx is 1280 (`en`+`uk`+`el`: el owns 1280)
            # against the committed C5 EN/UK of the same model (n_ctx 512), pooled-NLL ratio in [0.9999, 1.0001]. Evidence
            # goes into meta.json (never an extra CSV row: the consumer's table would break on the duplicate). On failure
            # the stage STOPS before the grid (the grid would rest on a false premise) after a disambiguation call: EN+UK
            # alone at n_ctx 512 against the same committed C5 files - identical there means a genuine n_ctx effect (A3: the
            # rows of the device would be recomputed per A1, an owner decision, a separate amendment); different means the
            # session/build itself does not reproduce C5 (stop, report). The check call is f16/f16 only: no rotation
            # applies, no rot assert is made.
            step("nctx_check")
            nd = f"{d}/validation/nctx_check"
            os.makedirs(nd, exist_ok=True)
            ids_dir = f"{OWN}/results/2026-12-19_e13_large/ids"
            envg = dict(LD_LIBRARY_PATH=f"{BIN}:{os.environ.get('LD_LIBRARY_PATH', '')}")
            sh(e13l_score_cmd(BIN, ids_dir, gguf, name, BACKEND, nd, family, ["en", "uk", "el"], "f16/f16", 999, 4),
               log=f"{nd}/raw.log", env=envg)
            trim_log_lean(f"{nd}/raw.log")
            ref = f"{OWN}/results/2026-12-19_realkv_large/scores/flores32/{name}.{BACKEND}.q8_0"
            res = {lg: cmp_lp_files(f"{ref}/f16_f16_{lg}.txt", f"{nd}/f16_f16_{lg}.txt") for lg in ("en", "uk")}
            ok = all(r["same_shape"] and r["pooled_ratio"] is not None and 0.9999 <= r["pooled_ratio"] <= 1.0001 for r in res.values())
            meta["nctx_check"] = dict(langs=["en", "uk", "el"], kv="f16/f16", call_n_ctx=1280,
                                      reference=f"committed C5 {name} f16/f16 EN/UK (n_ctx 512)", per_lang=res, ok=ok, rot=rot_report(f"{nd}/raw.log"))
            say("NCTX CHECK", "PASS" if ok else "FAILED", {lg: r["pooled_ratio"] for lg, r in res.items()})
            if not ok:
                dd = f"{d}/validation/nctx_check_at512"
                os.makedirs(dd, exist_ok=True)
                sh(e13l_score_cmd(BIN, ids_dir, gguf, name, BACKEND, dd, family, ["en", "uk"], "f16/f16", 999, 4),
                   log=f"{dd}/raw.log", env=envg)
                trim_log_lean(f"{dd}/raw.log")
                meta["nctx_check"]["disambiguation_at_512"] = {lg: cmp_lp_files(f"{ref}/f16_f16_{lg}.txt", f"{dd}/f16_f16_{lg}.txt")
                                                               for lg in ("en", "uk")}
                save()
                raise RuntimeError(f"nctx check FAILED (A3 point 1, Amendment E13L-A3): {meta['nctx_check']} - the E13-L grid of "
                                   f"{name} is not started; see nctx_check.disambiguation_at_512 in meta.json")
            done("nctx_check", ok=ok)
        step("grid")
        run_e13l_calls(key, d, gguf, meta, save)
        done("grid")
        if "nctx_check" in meta:
            # bonus, free of charge: the el f16/f16 of the check call repeats the main-tier el base at the same call n_ctx
            tier_el = f"{d}/scores/e13l/{name}.{BACKEND}.q8_0/f16_f16_el.txt"
            chk_el = f"{d}/validation/nctx_check/f16_f16_el.txt"
            if os.path.exists(tier_el) and os.path.exists(chk_el):
                a, b = lp_lines(tier_el), lp_lines(chk_el)
                same = set(a) == set(b) and all(len(a[w]) == len(b[w]) for w in a)
                mx = max((abs(p - q) for w in a for p, q in zip(a[w], b.get(w, []))), default=None) if same else None
                meta["nctx_check"]["el_repeat_bit_identical"] = bool(same and mx == 0.0)
                save()
        meta["finished"] = True
    except Exception:  # noqa: BLE001
        meta["error"] = traceback.format_exc()[-3000:]
        say("ERROR", meta["error"])
        raise
    finally:
        if os.path.exists(gguf) and not (os.environ.get("KEEP_GGUF") == "1" and meta.get("finished")):
            os.remove(gguf)
        meta["ended"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        save()


# ------------------------------------------------------------------------------------------------ control stages
def stage_poll():
    for log in sorted(glob.glob("/content/job_*.log")):
        tag = os.path.basename(log)[4:-4]
        done = f"/content/job_{tag}.done"
        print(f"== {tag}: " + (f"FINISHED exit={open(done).read().strip()}" if os.path.exists(done) else "running"))
        print("".join(open(log, errors="replace").readlines()[-5:]), end="")
    sh("df -h /content | tail -1; free -g | sed -n 2p; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader", check=False)


def stage_own():
    """Move the checkout of this branch on the VM to OWN_COMMIT (a later commit: ids of E13-L, scripts) without touching anything else."""
    sh(["git", "-C", OWN, "fetch", "-q", "origin", "claude/2026-12-19-colab"])
    sh(["git", "-C", OWN, "checkout", "-q", os.environ["OWN_COMMIT"]])
    print("own", out("git", "-C", OWN, "rev-parse", "HEAD"))


def stage_pack():
    key = os.environ["MODEL"] + ("-rotoff" if ROTOFF else "") + ("-e13l" if os.environ.get("E13L") == "1" else "")
    z = f"/content/out_{key}.zip"
    sh(["zip", "-qr", z, key], cwd=OUT)
    if os.path.exists(f"{OUT}/build_meta.json"):
        sh(["zip", "-qj", z, f"{OUT}/build_meta.json"])
    if not DRY:
        print("sha256", sha256_file(z), os.path.getsize(z), "bytes")


STAGES = dict(setup=stage_setup, own=stage_own, build=lambda: background("build", "bg_build"), poll=stage_poll, pack=stage_pack,
              dl=lambda: background(f"dl_{os.environ['MODEL']}", "bg_dl", MODEL=os.environ["MODEL"]),
              proc=lambda: background(f"proc_{os.environ['MODEL']}", "bg_proc", MODEL=os.environ["MODEL"]),
              e13l=lambda: background(f"e13l_{os.environ['MODEL']}", "bg_e13l", MODEL=os.environ["MODEL"],
                                       NCTX_CHECK=os.environ.get("NCTX_CHECK", "")), bg_e13l=lambda: run_e13l(os.environ["MODEL"]),
              bg_build=run_build, bg_dl=lambda: run_dl(os.environ["MODEL"]), bg_proc=lambda: run_proc(os.environ["MODEL"]))

if __name__ == "__main__":
    stage = os.environ.get("STAGE", "")
    if stage not in STAGES:
        raise SystemExit(f"set STAGE to one of {sorted(STAGES)}")
    STAGES[stage]()
