# Engine part of results/2026-12-22_fix/PLAN.md section 6 on a CPU kernel: builds llama.cpp at the pin, scores, applies kv_plan.patch, scores again.
# Checks: without a plan the patched engine gives the same bits; a plan that names one type for all layers equals that type; a mixed plan has the promised size.
# CONFIG["runs"]: optional real plans, {name: {config name: type | [[type K, type V] per layer]}}. Filled by scripts/kaggle_push.py.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import json
import os
import subprocess
import sys
import time

REPO, SRC, LL, BLD, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/tmp/llama.cpp", "/tmp/bld", "/kaggle/working"
T0 = time.time()
RES = {}


def sh(*cmd, **kw):
    print(f"[{time.time() - T0:6.0f}s] +", " ".join(map(str, cmd))[:300], flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def save():
    json.dump(dict(config=CONFIG, results=RES, elapsed_s=round(time.time() - T0)), open(f"{OUT}/engine.json", "w"), indent=1)


sh("git", "clone", "-q", "--filter=blob:none", REPO, SRC)
sh("git", "-C", SRC, "checkout", "-q", CONFIG["commit"])
sh("git", "clone", "-q", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp.git", LL)
sh("git", "-C", LL, "checkout", "-q", "7b923e60af99239b876f33c192b736623ab573cf")
sh(sys.executable, "-m", "pip", "install", "-q", f"transformers=={CONFIG['transformers']}", "sentencepiece", f"{LL}/gguf-py")
hits = sorted(glob.glob("/kaggle/input/**/tenzo-e13-eurollm/**/config.json", recursive=True))
model_dir = os.path.dirname(hits[0])
gguf = "/tmp/eurollm-1.7b-f32.gguf"
sh(sys.executable, f"{LL}/convert_hf_to_gguf.py", model_dir, "--outtype", "f32", "--outfile", gguf, stdout=subprocess.DEVNULL)
hp = json.load(open(hits[0]))
n_layer, hd = hp["num_hidden_layers"], hp.get("head_dim") or hp["hidden_size"] // hp["num_attention_heads"]
width = hd * hp["num_key_value_heads"]
sh("cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD, "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}", "-DGGML_NATIVE=ON", stdout=subprocess.DEVNULL)
ids = f"{SRC}/results/2026-12-22_bits/ids"
BYTES = dict(q4_0=18, iq4_nl=18, q4_1=20, q5_0=22, q5_1=24, q8_0=34)      # per block of 32


def build():
    sh("cmake", "--build", BLD, "--target", "kv_plan_kl", "-j4", stdout=subprocess.DEVNULL)


def plan_file(name, types):
    p = f"{OUT}/{name}.plan"
    open(p, "w").write("".join(f"{i} {k} {v}\n" for i, (k, v) in enumerate(types)))
    return p


def score(tag, configs, langs=("eng", "ukr"), windows="0:2", corpus="ntrex"):
    args = [x for c in configs.items() for x in ("--config", f"{c[0]}={c[1]}")] + [x for l in langs for x in ("--ids", f"{l}={ids}/{corpus}_eurollm_{l}.ids")]
    with open(f"{OUT}/{tag}.log", "w") as log:
        sh(f"{BLD}/kv_plan_kl", "--model", gguf, *args, "--windows", windows, "--skip", 1, "--threads", 4, "--out", f"{OUT}/{tag}.csv", stderr=log)
    lines = open(f"{OUT}/{tag}.csv").read().splitlines()
    size = {l.split()[1]: float(l.split("kv_mib=")[1].split()[0]) for l in lines if l.startswith("# ") and not l.startswith("# ref")}
    n_ctx = int(lines[0].split("n_ctx=")[1].split()[0])
    kl = {tuple(l.split(",")[:3]): l.split(",")[4] for l in lines if not l.startswith(("#", "lang,"))}
    return size, kl, n_ctx


uniform = {t: t for t in ("q4_0", "q5_0", "q8_0")}
build()
_, before, _ = score("stock", uniform)
sh("git", "-C", LL, "apply", f"{SRC}/results/2026-12-22_fix/engine/kv_plan.patch")
build()
size, after, n_ctx = score("patched", uniform)
RES["same_bits_without_plan"] = before == after
save()
mixed = [(["q4_0", "q5_0", "q8_0"][i % 3], ["q5_0", "q8_0", "q4_0"][i % 3]) for i in range(n_layer)]
plans = {"p_q5_0": "@" + plan_file("p_q5_0", [("q5_0", "q5_0")] * n_layer), "p_mixed": "@" + plan_file("p_mixed", mixed)}
size, planned, n_ctx = score("plan", {"q5_0": "q5_0", **plans})
RES["plan_of_one_type_equals_type"] = all(planned[(k[0], "p_q5_0", k[2])] == v for k, v in planned.items() if k[1] == "q5_0")
promised = {n: sum(BYTES[a] + BYTES[b] for a, b in t) * width / 32 * n_ctx / 2**20 for n, t in dict(p_q5_0=[("q5_0", "q5_0")] * n_layer, p_mixed=mixed).items()}
RES["size_mib"] = {n: dict(promised=promised[n], engine=size[n], ok=abs(promised[n] - size[n]) < 0.011) for n in promised}
RES["kl"] = {" ".join(k): float(v) for k, v in planned.items()}
save()
for run, configs in CONFIG.get("runs", {}).items():
    spec = {n: t if isinstance(t, str) else "@" + plan_file(f"{run}_{n}", t) for n, t in configs.items()}
    for corpus, windows in (("ntrex", "16:32"), ("flores", "0:32")):
        score(f"{run}_{corpus}", spec, langs=("eng", "ukr", "pol"), windows=windows, corpus=corpus)
        save()
print(json.dumps(RES, indent=1), flush=True)
sys.exit(0 if RES["same_bits_without_plan"] and RES["plan_of_one_type_equals_type"] and all(x["ok"] for x in RES["size_mib"].values()) else 1)
