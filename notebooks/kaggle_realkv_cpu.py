# T53 on a Kaggle CPU kernel (no GPU quota): llama.cpp CPU build, Qwen2.5-1.5B converted to F16 GGUF, V1 (vocabulary), V2 with
# F16 weights against the committed T4 fp32 scores (strict rule, pooled ratio in [0.998, 1.002]) and the numerical replicate:
# the same 7-configuration grid as the laptop run with F16 weights instead of Q8_0. Do not edit CONFIG here:
# scripts/kaggle_push.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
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
    # CPU build; -march=native of the Kaggle host (the header of every score file records the CPU)
    sh(["cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD, "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}",
        "-DGGML_NATIVE=ON"], log=f"{OUT}/build.log")
    sh(["cmake", "--build", BLD, "--target", "llamacpp_score", "llamacpp_tok", "-j4"], log=f"{OUT}/build.log")
    SCORER, TOK = f"{BLD}/llamacpp_score", f"{BLD}/llamacpp_tok"
    assert os.path.exists(SCORER) and os.path.exists(TOK)
    say("built")

    from huggingface_hub import hf_hub_download, snapshot_download

    m = CONFIG["model"]
    name, hf = m["name"], f"/tmp/hf_models/{m['name']}"
    snapshot_download(m["repo"], local_dir=hf, allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt"],
                      revision=m.get("revision"))
    RES["files"] = {os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(hf + "/*.safetensors"))}
    os.makedirs(GG, exist_ok=True)
    gguf = f"{GG}/{name}-f16.gguf"
    os.makedirs(f"{OUT}/validation", exist_ok=True)
    sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "f16", "--outfile", gguf],
       log=f"{OUT}/validation/convert_{name}.log")
    trim_log(f"{OUT}/validation/convert_{name}.log")
    RES["gguf_bytes"] = os.path.getsize(gguf)
    sys.path.insert(0, f"{LL}/gguf-py")
    from gguf import GGUFReader

    types: dict = {}
    for t in GGUFReader(gguf).tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    RES["audit_types"] = types
    save()

    # V1 vocabulary (the vocabulary does not depend on the weight type; the check is cheap)
    texts = glob.glob("/kaggle/input/**/windows_flores_texts.json", recursive=True)
    if texts:
        tokjson = hf_hub_download(m["repo"], "tokenizer.json", revision=m.get("revision"))
        cmd = [sys.executable, f"{SRC}/scripts/realkv_v1_tokens.py", "--gguf", gguf, "--tokenizer", tokjson, "--bos", str(m["bos"]),
               "--tok-bin", TOK, "--texts", texts[0], "--hf-vocab-rows", str(m["vocab_rows"]), "--scratch", "/tmp/v1",
               "--out", f"{OUT}/validation/v1_{name}.json"] + sum([["--ids", f"{l}={SRC}/{p}"] for l, p in m["ids"].items()], [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        RES["v1"] = dict(rc=r.returncode, tail=(r.stdout + r.stderr)[-500:])
    RES["tokenizer_revision"] = m.get("revision")

    def score(out_dir, kv, max_windows=0, log=None):
        os.makedirs(out_dir, exist_ok=True)
        cmd = [SCORER, "--model", gguf, "--name", name, "--wtype", "F16", "--backend", "cpu", "--out", out_dir, "--kv", kv,
               "--threads", "4"] + sum([["--ids", f"{l}={SRC}/{p}"] for l, p in m["ids"].items()], [])
        if max_windows:
            cmd += ["--max-windows", str(max_windows)]
        sh(cmd, log=log)
        if log:
            trim_log(log)

    # V2 with F16 weights: windows 0-3, base f16/f16 against the committed T4 fp32 scores, strict rule
    v2dir = f"{OUT}/validation/v2/{name}.cpu.f16"
    score(v2dir, "f16/f16", max_windows=4, log=f"{v2dir}.log")
    sh([sys.executable, f"{SRC}/scripts/realkv_v2_compare.py", "--a", f"{v2dir}/f16_f16", "--b", f"{SRC}/{m['v2_reference']}",
        "--windows", "0-3", "--lo", "0.998", "--hi", "1.002", "--label", f"V2 {name}: llama.cpp F16 weights CPU f16/f16 against the T4 fp32 reference",
        "--out", f"{OUT}/validation/v2/v2_{name}.cpu.f16.json"], check=False)
    RES["v2"] = json.load(open(f"{OUT}/validation/v2/v2_{name}.cpu.f16.json"))
    save()

    # numerical replicate: the whole grid with F16 weights (run whatever V2 says; the report labels the outcome)
    d = f"{OUT}/scores/{m['corpus']}/{name}.cpu.f16"
    t1 = time.time()
    score(d, CONFIG["kv"], log=f"{d}.log")
    shutil.move(f"{d}.log", f"{d}/run.log")
    RES["grid_s"] = round(time.time() - t1, 1)
    RES["done"] = True
except Exception:  # noqa: BLE001
    RES["error"] = traceback.format_exc()[-3000:]
    say("ERROR", RES["error"])
finally:
    save()
sys.exit(0 if RES.get("done") else 1)
