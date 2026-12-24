# From an empty directory: the commands of docs/KV_PLAN.md on Qwen3-0.6B, CPU. The texts are decoded from ids of the repository and stay in /tmp.
CONFIG = None  # filled by scripts/kaggle_push.py

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

OUT, T0, RES = "/kaggle/working", time.time(), {}
os.makedirs("/tmp/empty")
os.chdir("/tmp/empty")


def sh(cmd, log=None):
    print(f"[{time.time() - T0:6.0f}s] $ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        open(f"{OUT}/{log}", "w").write(r.stdout[-200000:])
    print(r.stdout[-3000:], flush=True)
    assert r.returncode == 0, cmd
    return r.stdout


doc = None
sh("git clone -q https://github.com/catdlia/tenzo.git")
os.chdir("tenzo")
sh(f"git checkout -q {CONFIG['commit']}")
sh(f"{sys.executable} -m pip install -q -e . transformers=={CONFIG['transformers']}")
blocks = re.findall(r"```\n(.*?)```", open("docs/KV_PLAN.md").read(), re.S)
use, engine, eurollm = blocks
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
for short, lang in (("en", "eng"), ("uk", "ukr"), ("tr", "tur")):
    ids = [int(x) for line in open(f"results/2026-12-22_bits/ids/ntrex_qwen_nobos_{lang}.ids") for x in line.split()]
    open(f"{short}.txt", "w", encoding="utf-8").write(tok.decode(ids[:9000]))
t = time.time()
o = sh(next(x for x in use.splitlines() if x.startswith("python -m")), "tool.txt")
RES["tool_s"] = round(time.time() - t)
RES["order"] = o.index("FORECAST") < o.index("PLAN:") < o.index("CHECK")
o = sh(eurollm.splitlines()[0], "eurollm.txt")
RES["eurollm_line_as_in_readme"] = eurollm.splitlines()[1] in o
sh("cp plan_dir/plan.json plan_dir/llama.plan plan_dir/sens_llamacpp.csv " + OUT)
*build, run = engine.strip().splitlines()
for c in build:
    sh(c + " > /tmp/build.log 2>&1 || { tail -n 30 /tmp/build.log; exit 1; }")
sh(f"{sys.executable} -m pip install -q sentencepiece ./llama.cpp/gguf-py")
sh(f"""D=$({sys.executable} -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B-Base'))" | tail -1); {sys.executable} llama.cpp/convert_hf_to_gguf.py $D --outtype f16 --outfile MODEL.gguf > /tmp/convert.log 2>&1""")
log = open(f"{OUT}/server.log", "w")
p = subprocess.Popen("exec env " + run, shell=True, stdout=log, stderr=subprocess.STDOUT)
try:
    port = None
    for _ in range(300):
        time.sleep(1)
        assert p.poll() is None, "the server stopped"
        m = re.findall(r"listening on http://[^:]+:(\d+)", open(f"{OUT}/server.log").read())
        if not m:
            continue
        port = m[-1]
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            break
        except OSError:
            pass
    assert port, "no listening port in server.log:\n" + open(f"{OUT}/server.log").read()[-2000:]
    q = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(dict(prompt="The capital of France is", n_predict=8, temperature=0)).encode(), {"Content-Type": "application/json"})
    RES["completion"] = json.load(urllib.request.urlopen(q, timeout=120))["content"]
finally:
    p.terminate()
s = open(f"{OUT}/server.log").read()
RES["server_used_the_plan"] = "per-layer cache types from plan_dir/llama.plan" in s
RES["server_cache"] = re.findall(r"size = .*MiB.*", s)[:4]
RES["elapsed_s"] = round(time.time() - T0)
open(f"{OUT}/result.json", "w").write(json.dumps(RES, indent=1, ensure_ascii=False))
print(json.dumps(RES, indent=1, ensure_ascii=False))
assert RES["order"] and RES["eurollm_line_as_in_readme"] and RES["server_used_the_plan"]
