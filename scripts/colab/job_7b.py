#!/usr/bin/env python3
"""Job for the Colab VM (run with `colab exec -s NAME --timeout 0 --env STAGE=... --env ... -f scripts/colab/job_7b.py`).

Reproduces cells 1-4 of notebooks/colab_kv_eval_7b.ipynb (same pin, same arguments, --chunk 8) without
`google.colab.files.download`, which only works in a browser. Long stages run in the background (a websocket that drops
or a 30 s silence must not kill a 30 min job); poll them with STAGE=poll.

STAGE (environment variable):
  setup    clone the repo at the pin, install transformers 5.14.1 and the package, check the GPU (EXPECT_GPU, default A100)
  measure  cost probe, foreground: MODEL=qwen|olmo, 2 windows, scheme S3+s4r32 only, no --check, into /content/measure/
  h5       Qwen2.5-7B: primary run (4 schemes, --check), then the numerical replicate (amendment A1); background
  h4b      OLMo-2-1124-7B: the same; background
  poll     tail the logs, show done markers (exit codes) and GPU memory
  c3       EuroLLM-1.7B fp32 sensitivity row (T4), model dir /content/eurollm-1.7b uploaded beforehand; foreground
  pack_c3  zip that result to /content/tenzo_kv_c3.zip
  pack     zip the 4 result directories to /content/tenzo_kv_7b.zip and print its sha256
  h6measure  H6 cost probe, <= 20 questions, ORDER=<langs> (accuracies scrubbed from the output)
  h6meta   print the fields of the probe's meta file that carry no accuracy (dataset/model revision, versions, GPU)
  h6       full H6 run in the background: H6_LANGS=<langs> H6_SCHEMES=<schemes>
  pack_h6  zip results/2026-12-18_kvlib/h6/qwen2.5-7b to /content/tenzo_kv_h6.zip and print its sha256
DRY=1 only prints the commands (used to test this file locally).
"""
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

COMMIT = "96ac7565b2005e7ccac67efd6de928f50328fe6a"      # the pin of the notebook and of the Kaggle runs
REPO = "https://github.com/catdlia/tenzo.git"
ROOT = "/content/tenzo"
SCHEMES = "fp,tenzo_int8,S3+s4r32,S3V4+s4r32"
RUN = f"{ROOT}/results/2026-12-18_kvlib"
H3 = f"{ROOT}/results/2026-11-24_agent2/H3"
DRY = os.environ.get("DRY") == "1"
ENV = dict(os.environ, PYTHONPATH=f"{ROOT}/python", HF_HUB_DISABLE_TELEMETRY="1")

MODELS = {
    "qwen": dict(hf="Qwen/Qwen2.5-7B", name="qwen2.5-7b", sub="h5",
                 ids=[f"en={H3}/flores_qwen_en.ids", f"uk={H3}/flores_qwen_uk.ids"]),
    # C3: local copy uploaded with `colab upload`, nothing is downloaded from the Hub (the model is gated)
    "eurollm": dict(hf="/content/eurollm-1.7b", name="eurollm-1.7b", sub="h4b",
                    ids=[f"en={H3}/flores_eurollm_en.ids", f"uk={H3}/flores_eurollm_uk.ids"]),
    "olmo": dict(hf="allenai/OLMo-2-1124-7B", name="olmo-2-7b", sub="h4b",
                 ids=[f"en={RUN}/h4b/ids/flores_olmo2_en.ids", f"uk={RUN}/h4b/ids/flores_olmo2_uk.ids"]),
}


def sh(cmd, check=True, scrub=None, **kw):
    print("$", cmd if isinstance(cmd, str) else shlex.join(cmd), flush=True)
    if DRY:
        return 0
    # the kernel may not forward a child's own stdout to `colab exec`, so relay it line by line through print()
    p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace", **kw)
    for line in p.stdout:
        print(re.sub(scrub, "", line) if scrub else line, end="", flush=True)
    rc = p.wait()
    if check and rc:
        raise SystemExit(f"command failed ({rc})")
    return rc


def cli(m, out, schemes, extra, device_map=False):   # --device-map cuda:0 of the notebook fails: transformers 5.14.1 sets no hf_device_map for one device
    a = ["python", "-m", "tenzo.kv.cli", "--model", m["hf"], "--name", m["name"], "--device", "cuda"]
    if device_map:
        a += ["--device-map", "cuda:0"]
    a += ["--dtype", "fp32"]
    for i in m["ids"]:
        a += ["--ids", i]
    return a + ["--schemes", schemes, "--out", out] + extra


def background(tag, cmds):
    log, done = f"/content/job_{tag}.log", f"/content/job_{tag}.done"
    chain = " && ".join(shlex.join(c) for c in cmds)
    script = f"cd {ROOT} && ( {chain} ); echo $? > {done}"
    print("[bg]", script, flush=True)
    if DRY:
        return
    pathlib.Path(done).unlink(missing_ok=True)
    subprocess.Popen(["bash", "-c", script], env=ENV, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    print(f"started; poll with STAGE=poll (log {log}, marker {done})")


def stage_setup():
    if not os.path.isdir(ROOT):
        sh(["git", "clone", "-q", REPO, ROOT])
    sh(["git", "-C", ROOT, "checkout", "-q", COMMIT])
    sh([sys.executable, "-m", "pip", "install", "-q", "transformers==5.14.1", "accelerate"])
    sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", ROOT])
    if DRY:
        return
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    assert head == COMMIT, f"checkout is {head}, expected {COMMIT}"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                  text=True).strip()
    print("GPU:", gpu, "| commit:", head)
    want = os.environ.get("EXPECT_GPU", "A100")
    assert want in gpu, f"expected {want}, got {gpu}: stop and re-plan, do not run on another device type"


def stage_measure():
    m = MODELS[os.environ["MODEL"]]
    out = f"/content/measure/{m['name']}"
    sh(cli(m, out, "S3+s4r32", ["--max-windows", "2", "--chunk", "8"]), env=ENV, cwd=ROOT)
    if not DRY:
        meta = json.load(open(f"{out}/meta.json"))
        print("MEASURE", json.dumps({k: meta.get(k) for k in ("name", "commit", "elapsed_s", "peak_gpu_mem_gb")}),
              "gpus:", (meta.get("info") or {}).get("gpus"))


def stage_run(key):
    m = MODELS[key]
    sub = f"{RUN}/{m['sub']}"
    background(key, [
        cli(m, f"{sub}/scores/{m['name']}", SCHEMES, ["--check", "--chunk", "8"]),
        # numerical replicate (amendment A1); same --chunk as the primary run
        cli(m, f"{sub}/replicate/{m['name']}", "fp,S3+s4r32", ["--perturb-eps", "1e-6", "--chunk", "8"]),
    ])


def stage_c3():
    """H4b sensitivity row: EuroLLM-1.7B in the fp32 regime on the same device type as the OLMo-2-1B run (T4)."""
    m = MODELS["eurollm"]
    out = f"{RUN}/h4b/sensitivity/{m['name']}"
    sh(cli(m, out, "fp,S3+s4r32", ["--local-files-only", "--check", "--chunk", "8"], device_map=False), env=ENV,
       cwd=ROOT)


H6_MODEL = dict(hf="Qwen/Qwen2.5-7B", name="qwen2.5-7b")


def h6_cmd(out, langs, schemes, extra):
    return ["python", "scripts/kvlib_h6_belebele.py", "run", "--model", H6_MODEL["hf"], "--name", H6_MODEL["name"],
            "--device", "cuda", "--dtype", "fp32", "--out", out, "--score-langs", langs, "--schemes", schemes] + extra


def stage_h6measure():
    """Cost probe for H6 (<= 20 questions). Slice accuracies are scrubbed from the output: they are a smoke test."""
    langs = os.environ.get("ORDER", "en,uk")
    out = f"/content/measure_h6_{langs.replace(',', '_')}"
    sh(h6_cmd(out, langs, "fp,S3+s4r32", ["--limit", "20"]), env=ENV, cwd=ROOT, scrub=r"\s*acc=\S+")


def stage_h6meta():
    """Dataset/model revision and software versions of the probe run; no accuracy is stored in a meta file."""
    langs = os.environ.get("ORDER", "en,uk")
    path = f"/content/measure_h6_{langs.replace(',', '_')}/meta_{langs.replace(',', '_')}.json"
    if DRY:
        print("would read", path)
        return
    m = json.load(open(path))
    info = m["info"]
    print("META", json.dumps(dict(
        dataset_revision=m["dataset_revision"], questions_probe=m["questions"], dropped_too_long=len(m["dropped_too_long"]),
        parity=m["parity_max_abs_dlp"], model_revision=info.get("revision"), torch=info.get("torch"),
        transformers=info.get("transformers"), cuda=info.get("cuda"), tf32=info.get("tf32"), regime=info.get("regime"),
        gpus=info.get("gpus"), commit=m["commit"])))


def stage_h6():
    """Full H6 run as registered in amendment A3 (languages and schemes from the environment); background."""
    langs, schemes = os.environ["H6_LANGS"], os.environ["H6_SCHEMES"]
    background("h6", [h6_cmd(f"{RUN}/h6/qwen2.5-7b", langs, schemes, [])])


def stage_pack_h6():
    d = "results/2026-12-18_kvlib/h6/qwen2.5-7b"
    assert DRY or os.path.isdir(f"{ROOT}/{d}"), "H6 did not run"
    sh(["zip", "-qr", "/content/tenzo_kv_h6.zip", d], cwd=ROOT)
    if not DRY:
        print("sha256", hashlib.sha256(open("/content/tenzo_kv_h6.zip", "rb").read()).hexdigest())


def stage_poll():
    for tag in ("qwen", "olmo", "h6"):
        log, done = f"/content/job_{tag}.log", f"/content/job_{tag}.done"
        if os.path.exists(log):
            print(f"== {tag}: " + (f"FINISHED exit={open(done).read().strip()}" if os.path.exists(done) else "running"))
            print("".join(open(log, errors="replace").readlines()[-8:]), end="")
    sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader", check=False)


def stage_pack():
    dirs = [f"results/2026-12-18_kvlib/{sub}/{kind}/{name}" for sub, name in (("h5", "qwen2.5-7b"), ("h4b", "olmo-2-7b"))
            for kind in ("scores", "replicate")]
    for d in dirs:
        assert DRY or os.path.isdir(f"{ROOT}/{d}"), f"missing {d}: that job did not finish"
    sh(["zip", "-qr", "/content/tenzo_kv_7b.zip"] + dirs, cwd=ROOT)
    if not DRY:
        print("sha256", hashlib.sha256(open("/content/tenzo_kv_7b.zip", "rb").read()).hexdigest())


def stage_pack_c3():
    d = "results/2026-12-18_kvlib/h4b/sensitivity/eurollm-1.7b"
    assert DRY or os.path.isdir(f"{ROOT}/{d}"), "C3 did not run"
    sh(["zip", "-qr", "/content/tenzo_kv_c3.zip", d], cwd=ROOT)
    if not DRY:
        print("sha256", hashlib.sha256(open("/content/tenzo_kv_c3.zip", "rb").read()).hexdigest())


STAGES = dict(h6measure=stage_h6measure, h6meta=stage_h6meta, h6=stage_h6, pack_h6=stage_pack_h6, c3=stage_c3, pack_c3=stage_pack_c3, setup=stage_setup, measure=stage_measure, h5=lambda: stage_run("qwen"), h4b=lambda: stage_run("olmo"),
              poll=stage_poll, pack=stage_pack)

if __name__ == "__main__" or "get_ipython" in globals():      # `colab exec` runs the file as a cell
    stage = os.environ.get("STAGE", "")
    if stage not in STAGES:
        raise SystemExit(f"set STAGE to one of {sorted(STAGES)}")
    STAGES[stage]()
