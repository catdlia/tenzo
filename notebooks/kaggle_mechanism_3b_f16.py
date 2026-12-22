# T54 mechanism, amendment §10.2: llama.cpp 7b923e6 CPU engine row with F16 weights (not Q8_0) for Qwen2.5-3B EN and UK.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO, LLAMA = "https://github.com/catdlia/tenzo.git", "https://github.com/ggml-org/llama.cpp"
LL, SRC, BLD, GG, OUT = "/tmp/llama.cpp", "/tmp/tenzo", "/tmp/build", "/tmp/gguf", "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log=None):
    say("+", " ".join(cmd))
    f = open(log, "a") if log else None
    r = subprocess.run(cmd, stdout=f or None, stderr=subprocess.STDOUT if f else None)
    if f:
        f.close()
    if r.returncode:
        raise RuntimeError(f"exit {r.returncode}: {cmd}")


def out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def trim_log(path):
    pat = re.compile(r"llamacpp_score|flash_attn|n_ctx |n_ubatch|KV buffer|model buffer|compute buffer|graph:|"
                     r"print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab|vocab type)|type_k|type_v|error|ERROR|failed")
    lines = [l for l in open(path, errors="replace").read().splitlines() if pat.search(l) and "llama_graph_n_input" not in l]
    open(path, "w").write("\n".join(lines[:400]) + "\n")


say("CPU:", out("sh", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)'"), "| RAM:", out("sh", "-c", "free -g | sed -n 2p"),
    "| disk /tmp:", out("sh", "-c", "df -h /tmp | tail -1"))
sh(["git", "clone", "-q", "--depth", "1", "--branch", CONFIG["llama_tag"], LLAMA, LL])
assert out("git", "-C", LL, "rev-parse", "HEAD") == CONFIG["llama_commit"], "llama.cpp is not the pinned commit"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])
sh([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}"])
sh([sys.executable, "-m", "pip", "install", "-q", "safetensors", "sentencepiece", "protobuf", "gguf"])
sh(["cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD, "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}",
    "-DGGML_NATIVE=ON"], log=f"{OUT}/build.log")
sh(["cmake", "--build", BLD, "--target", "llamacpp_score", "-j4"], log=f"{OUT}/build.log")
SCORER = f"{BLD}/llamacpp_score"
assert os.path.exists(SCORER)
say("built scorer")
from huggingface_hub import snapshot_download
m = CONFIG["model"]
hf = f"/tmp/hf_models/{m['name']}"
snapshot_download(m["repo"], revision=m["revision"], local_dir=hf,
                  allow_patterns=["*.safetensors", "*.json", "tokenizer.model", "*.txt"])
os.makedirs(GG, exist_ok=True)
os.makedirs(f"{OUT}/block7/engine_3b_f16/scores", exist_ok=True)
gguf = f"{GG}/{m['name']}-f16.gguf"
sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "f16", "--outfile", gguf], log=f"{OUT}/convert.log")
say("converted gguf bytes", os.path.getsize(gguf))
out_dir = f"{OUT}/block7/engine_3b_f16/scores"
cmd = [SCORER, "--model", gguf, "--name", m["name"], "--wtype", "F16", "--backend", "cpu", "--out", out_dir,
       "--kv", "f16/f16,q4_0/f16", "--threads", "4",
       "--ids", f"en={SRC}/{m['ids']['en']}", "--ids", f"uk={SRC}/{m['ids']['uk']}"]
sh(cmd, log=f"{out_dir}/run.log")
trim_log(f"{out_dir}/run.log")
meta = dict(config=CONFIG, elapsed_s=round(time.time() - T0, 1), gguf_bytes=os.path.getsize(gguf),
            convert_tail=[l for l in open(f"{OUT}/convert.log", errors="replace").read().splitlines()[-20:]],
            cpu=out("sh", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)' | cut -c1-300"),
            files={os.path.basename(p): os.path.getsize(p) for p in sorted(glob.glob(out_dir + "/*.txt"))})
json.dump(meta, open(f"{OUT}/block7/engine_3b_f16/meta.json", "w"), indent=1)
say("done elapsed", meta["elapsed_s"])
