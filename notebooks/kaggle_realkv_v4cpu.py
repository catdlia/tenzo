# T53 amendment A6 / T54 block B0: V4 for Qwen2.5-7B on a Kaggle CPU kernel (no GPU quota). The pinned llama.cpp is built for the CPU,
# the HF checkpoint is converted straight to Q8_0 exactly as in the `pair` kernel (convert_hf_to_gguf.py --outtype q8_0), the tensor
# signature is recorded (it is compared with the committed audit of the `pair` kernel offline), windows 0-3 EN/UK are scored with
# f16/f16 (the V4 test) and descriptively with q4_0/q4_0, q4_0/f16, f16/q4_0. Do not edit CONFIG here: scripts/kaggle_push.py fills
# it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback

REPO, LLAMA = "https://github.com/catdlia/tenzo.git", "https://github.com/ggml-org/llama.cpp"
LL, SRC, BLD, GG, OUT = "/tmp/llama.cpp", "/tmp/tenzo", "/tmp/build", "/tmp/gguf", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()
RES: dict = {}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None, check=True):
    say("+", " ".join(cmd))
    f = open(log, "a") if log else None
    r = subprocess.run(cmd, stdout=f or None, stderr=subprocess.STDOUT if f else None)
    if f:
        f.close()
    if check and r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")
    return r.returncode


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def trim_log(path):
    pat = re.compile(r"llamacpp_score|flash_attn|n_ctx |n_ubatch|KV buffer|model buffer|compute buffer|graph:|"
                     r"print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab|vocab type)|type_k|type_v|error|ERROR|failed")
    lines = [l for l in open(path, errors="replace").read().splitlines() if pat.search(l) and "llama_graph_n_input" not in l]
    open(path, "w").write("\n".join(lines[:400]) + "\n")


def save():
    with open(f"{OUT}/kernel_meta.json", "w") as f:
        json.dump(dict(config=CONFIG, cpu=out("sh", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)|Flags' | cut -c1-300"),
                       results=RES, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


try:
    say("CPU:", out("sh", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("sh", "-c", "free -g | sed -n 2p"),
        "| disk:", out("sh", "-c", "df -h /tmp | tail -1"))
    sh(["git", "clone", "-q", "--depth", "1", "--branch", CONFIG["llama_tag"], LLAMA, LL])
    assert out("git", "-C", LL, "rev-parse", "HEAD") == CONFIG["llama_commit"], "llama.cpp is not the pinned commit"
    sh(["git", "clone", "-q", REPO, SRC])
    sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
    sh(["cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD, "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}",
        "-DGGML_NATIVE=ON"], log=f"{OUT}/build.log")
    sh(["cmake", "--build", BLD, "--target", "llamacpp_score", "-j4"], log=f"{OUT}/build.log")
    SCORER = f"{BLD}/llamacpp_score"
    assert os.path.exists(SCORER)
    say("built")

    from huggingface_hub import snapshot_download

    m = CONFIG["model"]
    name, hf = m["name"], f"/tmp/hf_models/{m['name']}"
    snapshot_download(m["repo"], local_dir=hf, allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt"], revision=m.get("revision"))
    RES["files"] = {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(hf + "/*.safetensors"))}
    os.makedirs(GG, exist_ok=True)
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    gguf = f"{GG}/{name}-q8_0.gguf"
    say("convert | RAM:", out("sh", "-c", "free -g | sed -n 2p"))
    sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "q8_0", "--outfile", gguf], log=f"{OUT}/validation/convert_{name}.log")
    trim_log(f"{OUT}/validation/convert_{name}.log")
    RES["gguf_bytes"] = os.path.getsize(gguf)
    sys.path.insert(0, f"{LL}/gguf-py")
    from gguf import GGUFReader

    rd = GGUFReader(gguf)
    types, sig = {}, hashlib.sha256()
    for t in rd.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
        sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
    RES["audit"] = dict(n_tensors=len(rd.tensors), types=types, tensor_signature_sha256=sig.hexdigest())
    shutil.rmtree(hf, ignore_errors=True)  # temporary Kaggle environment: the download is ours to remove
    save()

    d = f"{OUT}/validation/v4/{name}.cpu.q8_0"
    os.makedirs(d, exist_ok=True)
    t1 = time.time()
    for kv in CONFIG["kv"].split(","):
        cmd = [SCORER, "--model", gguf, "--name", name, "--wtype", "Q8_0", "--backend", "cpu", "--out", d, "--kv", kv, "--threads", "4",
               "--max-windows", str(CONFIG["windows"])] + sum([["--ids", f"{l}={SRC}/{p}"] for l, p in m["ids"].items()], [])
        sh(cmd, log=f"{d}.log")
        RES.setdefault("score_s", {})[kv] = round(time.time() - t1, 1)
        save()
    trim_log(f"{d}.log")
    shutil.move(f"{d}.log", f"{d}/run.log")

    # V4: CPU f16/f16 over the committed CUDA f16/f16 (the `pair` kernel), same windows; rule [0.99, 1.01]
    cuda = f"{SRC}/{CONFIG['cuda_scores']}"
    sh([sys.executable, f"{SRC}/scripts/realkv_v2_compare.py", "--a", f"{d}/f16_f16", "--b", f"{cuda}/f16_f16", "--windows", "0-3",
        "--lo", "0.99", "--hi", "1.01", "--label", f"V4 {name}: llama.cpp CPU f16/f16 over CUDA f16/f16 (A6, different machines)",
        "--out", f"{OUT}/validation/v4_{name}.json"], check=False)
    RES["v4"] = json.load(open(f"{OUT}/validation/v4_{name}.json"))
    # descriptive, no gate: against the HF references of the same windows
    for tag, ref in CONFIG["refs"].items():
        sh([sys.executable, f"{SRC}/scripts/realkv_v2_compare.py", "--a", f"{d}/f16_f16", "--b", f"{SRC}/{ref}", "--windows", "0-3",
            "--lo", "0.0", "--hi", "10.0", "--label", f"descriptive {name}: CPU f16/f16 over HF {tag}", "--out", f"{OUT}/validation/v4_{name}_vs_{tag}.json"],
           check=False)
    RES["done"] = True
except Exception:  # noqa: BLE001
    RES["error"] = traceback.format_exc()[-3000:]
    say("ERROR", RES["error"])
finally:
    save()
sys.exit(0 if RES.get("done") else 1)
