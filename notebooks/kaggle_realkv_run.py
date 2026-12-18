# T53 on Kaggle T4: GGUF conversion (Q8_0), V1 vocabulary check, V4 (CUDA against CPU) and the KV grid with llamacpp_score.
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
#
# Inputs: the output of the build kernel (binaries + shared libraries) as a kernel source; the private dataset with the raw
# FLORES window texts (used only for V1). Weights are downloaded from the Hub into /tmp, converted by the pinned llama.cpp
# commit, and deleted after conversion; only score files, JSON and trimmed logs are left in /kaggle/working.
# One worker per GPU; each worker takes its models one after another.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback

REPO, LLAMA = "https://github.com/catdlia/tenzo.git", "https://github.com/ggml-org/llama.cpp"
LL, SRC, BIN, GG, OUT = "/tmp/llama.cpp", "/tmp/tenzo", "/tmp/bin", "/tmp/gguf", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()
LOCK = threading.Lock()
CONVERT_LOCK = threading.Lock()  # the conversion of a 9B model is the memory peak: the two workers must not convert at once
RESULTS: dict = {}


def say(*a):
    with LOCK:
        print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None, env=None, check=True):
    say("+", " ".join(cmd) if isinstance(cmd, list) else cmd)
    e = dict(os.environ, **(env or {}))
    f = open(log, "a") if log else None
    r = subprocess.run(cmd, stdout=f or None, stderr=subprocess.STDOUT if f else None, env=e, shell=isinstance(cmd, str))
    if f:
        f.close()
    if check and r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")
    return r.returncode


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def trim_log(path, keep=60):
    """The llama.cpp log is long; keep the lines that matter for the report."""
    pat = re.compile(r"llamacpp_score|flash_attn|n_ctx |n_ubatch|KV buffer|model buffer|compute buffer|offloaded|graph:|"
                     r"print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab|vocab type|n_swa|f_attn_logit|f_final_logit)|"
                     r"ggml_cuda_init|Device \d|CUDA\d|type_k|type_v|error|ERROR|failed")
    lines = [l for l in open(path, errors="replace").read().splitlines() if pat.search(l) and "llama_graph_n_input" not in l]
    open(path, "w").write("\n".join(lines[:400]) + "\n")


# ------------------------------------------------------------------ setup
smi = out("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader").splitlines()
say("GPUs:", smi, "| disk /tmp:", out("sh", "-c", "df -h /tmp | tail -1"), "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
assert smi, "no GPU"
sh(["git", "clone", "-q", "--depth", "1", "--branch", CONFIG["llama_tag"], LLAMA, LL])
assert out("git", "-C", LL, "rev-parse", "HEAD") == CONFIG["llama_commit"], "llama.cpp is not the pinned commit"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])

exes = glob.glob("/kaggle/input/**/bin/llamacpp_score", recursive=True)
assert len(exes) == 1, f"build output not found: {exes}"
shutil.copytree(os.path.dirname(exes[0]), BIN)
for f in glob.glob(BIN + "/*"):
    os.chmod(f, 0o755)
for lib in glob.glob(BIN + "/lib*.so.1"):  # the linker wants the unversioned names for the rebuild below
    link = lib[:-2]
    if not os.path.exists(link):
        os.symlink(os.path.basename(lib), link)
ENVLIB = {"LD_LIBRARY_PATH": BIN + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
# the scorer is rebuilt from the checked-out source against the shipped libraries (a scorer change needs no CUDA rebuild)
SCORER = BIN + "/llamacpp_score_src"
rc = subprocess.run(["g++", "-O2", "-std=c++17", "-fopenmp", "-Wno-deprecated-declarations", f'-DLLAMACPP_COMMIT="{CONFIG["llama_commit"]}"',
                     f"-I{LL}/include", f"-I{LL}/ggml/include", f"{SRC}/tools/llamacpp_score/llamacpp_score.cpp", f"-L{BIN}", "-lllama",
                     "-lggml", "-lggml-base", f"-Wl,-rpath,{BIN}", "-o", SCORER], capture_output=True, text=True)
assert rc.returncode == 0, "scorer rebuild failed:\n" + rc.stderr[-2000:]
TOK = BIN + "/llamacpp_tok"
texts = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/*texts*.json", recursive=True)}
say("texts:", sorted(texts))
os.makedirs(GG, exist_ok=True)
os.makedirs(f"{OUT}/validation", exist_ok=True)


def score_cmd(gguf, name, wtype, backend, out_dir, ids, kv, ngl, threads, max_windows=0):
    cmd = [SCORER, "--model", gguf, "--name", name, "--wtype", wtype, "--backend", backend, "--out", out_dir,
           "--kv", kv, "--threads", str(threads), "--n-gpu-layers", str(ngl)]
    for lang, path in ids.items():
        cmd += ["--ids", f"{lang}={SRC}/{path}"]
    if max_windows:
        cmd += ["--max-windows", str(max_windows)]
    return cmd


def convert(job, res):
    name, hf = job["name"], f"/tmp/hf_models/{job['name']}"
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(job["repo"], local_dir=hf, allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt"],
                      revision=job.get("revision"))
    if job.get("tokenizer_model_from"):  # the repository has no tokenizer.model: take the one of the base model
        if not os.path.exists(f"{hf}/tokenizer.model"):
            shutil.copy(hf_hub_download(job["tokenizer_model_from"], "tokenizer.model"), f"{hf}/tokenizer.model")
            res["tokenizer_model_borrowed_from"] = job["tokenizer_model_from"]
    # what was downloaded: the lfs hashes are checked by the Hub client; the file list and sizes go to the report
    res["files"] = {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(hf + "/*.safetensors"))}
    gguf = f"{GG}/{name}-q8_0.gguf"
    with CONVERT_LOCK:
        say("convert", name, "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
        sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "q8_0", "--outfile", gguf],
           log=f"{OUT}/validation/convert_{name}.log")
    trim_log(f"{OUT}/validation/convert_{name}.log")
    res["gguf_bytes"] = os.path.getsize(gguf)
    # audit: tensor types, names and shapes
    sys.path.insert(0, f"{LL}/gguf-py")
    from gguf import GGUFReader

    rd = GGUFReader(gguf)
    types: dict = {}
    sig = hashlib.sha256()
    for t in rd.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
        sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
    res["audit"] = dict(n_tensors=len(rd.tensors), types=types, tensor_signature_sha256=sig.hexdigest())
    shutil.rmtree(hf, ignore_errors=True)  # temporary Kaggle environment: the downloads are ours to remove
    return gguf


def run_job(job, gpu):
    name = job["name"]
    res = RESULTS.setdefault(name, {"gpu": gpu})
    t_job = time.time()
    try:
        gguf = convert(job, res)
        res["convert_s"] = round(time.time() - t_job, 1)
        env = dict(ENVLIB, CUDA_VISIBLE_DEVICES=str(gpu))
        env_cpu = dict(ENVLIB, CUDA_VISIBLE_DEVICES="")
        # V1: vocabulary of the GGUF against the HF tokenizer, on every corpus of the job
        hf_tok = hf_hub_download_tokenizer(job)
        res["v1"] = {}
        for c in job["corpora"]:
            o = f"{OUT}/validation/v1_{name}_{c['corpus']}.json"
            cmd = [sys.executable, f"{SRC}/scripts/realkv_v1_tokens.py", "--gguf", gguf, "--tokenizer", hf_tok, "--bos", str(job["bos"]),
                   "--tok-bin", TOK, "--texts", texts[c["texts"]], "--text-key", c["text_key"], "--hf-vocab-rows", str(job["vocab_rows"]),
                   "--scratch", f"/tmp/v1_{name}", "--out", o]
            for lang, path in c["ids"].items():
                cmd += ["--ids", f"{lang}={SRC}/{path}"]
            rc1 = subprocess.run(cmd, env=dict(os.environ, **ENVLIB), capture_output=True, text=True)
            res["v1"][c["corpus"]] = dict(rc=rc1.returncode, tail=(rc1.stdout + rc1.stderr)[-600:])
        if any(v["rc"] for v in res["v1"].values()):
            res["stopped"] = "V1 failed: the GGUF vocabulary is not the HF one"
            return
        # V4: CUDA against the CPU path of the same binary on the same machine, base configuration, windows 0-1
        if job.get("v4"):
            c = job["corpora"][0]
            for tag, e, ngl in (("cuda", env, 999), ("cpu", env_cpu, 0)):
                d = f"{OUT}/validation/v4/{name}.{tag}"
                lg = f"{d}.log"
                os.makedirs(os.path.dirname(d), exist_ok=True)
                sh(score_cmd(gguf, name, "Q8_0", "cuda" if tag == "cuda" else "cpu-avx2-kaggle", d, c["ids"], "f16/f16", ngl,
                             2 if tag == "cuda" else 4, max_windows=2), log=lg, env=e)
                trim_log(lg)
            sh([sys.executable, f"{SRC}/scripts/realkv_v2_compare.py", "--a", f"{OUT}/validation/v4/{name}.cuda/f16_f16", "--b",
                f"{OUT}/validation/v4/{name}.cpu/f16_f16", "--windows", "0-1", "--lo", "0.99", "--hi", "1.01", "--label",
                f"V4 {name}: CUDA f16/f16 against the CPU path (avx2) on the same machine", "--out", f"{OUT}/validation/v4_{name}.json"],
               check=False)
            res["v4"] = json.load(open(f"{OUT}/validation/v4_{name}.json"))
            # descriptive: the same for the quantized pair
            for tag, e, ngl in (("cuda", env, 999), ("cpu", env_cpu, 0)):
                d = f"{OUT}/validation/v4/{name}.{tag}"
                sh(score_cmd(gguf, name, "Q8_0", "cuda" if tag == "cuda" else "cpu-avx2-kaggle", d, c["ids"], "q4_0/q4_0", ngl,
                             2 if tag == "cuda" else 4, max_windows=2), log=f"{d}.q4.log", env=e)
                trim_log(f"{d}.q4.log")
            sh([sys.executable, f"{SRC}/scripts/realkv_v2_compare.py", "--a", f"{OUT}/validation/v4/{name}.cuda/q4_0_q4_0", "--b",
                f"{OUT}/validation/v4/{name}.cpu/q4_0_q4_0", "--windows", "0-1", "--lo", "0.0", "--hi", "10.0", "--label",
                f"V4 descriptive {name}: q4_0/q4_0 CUDA against CPU (no gate)", "--out", f"{OUT}/validation/v4_q4_{name}.json"], check=False)
            if not res["v4"]["passed"]:
                res["stopped"] = "V4 failed"
                return
        # the grid
        for c in job["corpora"]:
            d = f"{OUT}/scores/{c['corpus']}/{name}.cuda.q8_0"
            os.makedirs(d, exist_ok=True)
            lg = f"{d}/run.log"
            t1 = time.time()
            sh(score_cmd(gguf, name, "Q8_0", "cuda", d, c["ids"], job["kv"], 999, 2), log=lg, env=env)
            trim_log(lg)
            res.setdefault("grid_s", {})[c["corpus"]] = round(time.time() - t1, 1)
        res["done"] = True
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-3000:]
        say("ERROR in", name, res["error"])
    finally:
        res["elapsed_s"] = round(time.time() - t_job, 1)
        if os.path.exists(f"{GG}/{name}-q8_0.gguf"):
            os.remove(f"{GG}/{name}-q8_0.gguf")  # keep /tmp small; the audit and the scores are what stays
        with open(f"{OUT}/kernel_meta.json", "w") as f:
            json.dump(dict(config=CONFIG, gpus=smi, results=RESULTS, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


def hf_hub_download_tokenizer(job):
    from huggingface_hub import hf_hub_download

    return hf_hub_download(job["repo"], "tokenizer.json", revision=job.get("revision"))


def worker(jobs, gpu):
    for job in jobs:
        run_job(job, gpu)


queues: dict = {}
for j in CONFIG["models"]:
    queues.setdefault(j["gpu"], []).append(j)
threads = [threading.Thread(target=worker, args=(q, g)) for g, q in queues.items()]
for t in threads:
    t.start()
for t in threads:
    t.join()
with open(f"{OUT}/kernel_meta.json", "w") as f:
    json.dump(dict(config=CONFIG, gpus=smi, results=RESULTS, elapsed_s=round(time.time() - T0, 1)), f, indent=1)
say("results:", {k: ("done" if v.get("done") else v.get("stopped") or "ERROR") for k, v in RESULTS.items()})
if not all(v.get("done") for v in RESULTS.values()):
    sys.exit(1)
