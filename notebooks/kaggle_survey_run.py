# E12 Survey on Kaggle (GPU T4 x2 or CPU): single HF -> F16 GGUF conversion per model,
# llamacpp_quant_survey into requested weights, V1 vocabulary check, V2-lite check, and KV grid.
# Do not edit CONFIG here: scripts/kaggle_push_survey.py fills it from a job file and pushes.
CONFIG = None  # filled by scripts/kaggle_push.py

import glob
import hashlib
import json
import math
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
CONVERT_LOCK = threading.Lock()
MULTI_GPU_LOCK = threading.Lock()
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


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def trim_log(path):
    pat = re.compile(
        r"llamacpp_score|llamacpp_quant|flash_attn|n_ctx |n_ubatch|KV buffer|model buffer|compute buffer|offloaded|graph:|"
        r"llama_kv_cache: size|attention rotation|LLAMA_ATTN_ROT_DISABLE|n_rot_k|n_rot_v|"
        r"print_info: (arch|n_layer|n_head|n_embd_head_k|n_vocab|vocab type|n_swa|f_attn_logit|f_final_logit)|"
        r"ggml_cuda_init|Device \d|CUDA\d|type_k|type_v|split_mode|error|ERROR|failed|OOM|out of memory"
    )
    lines = [l for l in open(path, errors="replace").read().splitlines() if pat.search(l) and "llama_graph_n_input" not in l]
    open(path, "w").write("\n".join(lines[:1500]) + "\n")


def parse_score_stats(path):
    nll_sum, tok_sum, n_win = 0.0, 0, 0
    all_finite = True
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("w "):
                parts = ln.split()
                n_tok = int(parts[2])
                nll = float(parts[3])
                if not math.isfinite(nll):
                    all_finite = False
                nll_sum += nll
                tok_sum += n_tok
                n_win += 1
    ppl = math.exp(nll_sum / tok_sum) if (tok_sum > 0 and all_finite) else float("nan")
    return dict(windows=n_win, scored_tokens=tok_sum, nll_sum=nll_sum, ppl=ppl, all_finite=all_finite)


def inspect_run_log(path):
    txt = open(path, errors="replace").read()
    splits = [int(m.group(1)) for m in re.finditer(r"graph_splits=(-?\d+)", txt)]
    kv_bufs = sorted({m.group(1) for m in re.finditer(r"kv_buffer=(\S+)", txt)})
    fa_count = len(re.findall(r"flash_attn\s*=\s*enabled", txt))
    n_rot_k_vals = [int(m.group(1)) for m in re.finditer(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", txt)]
    n_rot_v_vals = [int(m.group(1)) for m in re.finditer(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", txt)]
    rot_disabled_count = len(re.findall(r"attention rotation force disabled \(LLAMA_ATTN_ROT_DISABLE\)", txt))
    return dict(
        graph_splits=sorted(set(splits)),
        kv_buffers=kv_bufs,
        fa_enabled_count=fa_count,
        n_rot_k_vals=n_rot_k_vals,
        n_rot_v_vals=n_rot_v_vals,
        rot_disabled_count=rot_disabled_count,
    )


# ------------------------------------------------------------------ setup
MODE = CONFIG.get("mode", "cuda")
smi = out("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader").splitlines() if MODE == "cuda" else []
say("MODE:", MODE, "| GPUs:", smi, "| disk /tmp:", out("sh", "-c", "df -h /tmp | tail -1"), "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
if MODE == "cuda":
    assert smi, "no GPU in cuda mode"

sh(["git", "clone", "-q", "--depth", "1", "--branch", CONFIG["llama_tag"], LLAMA, LL])
assert out("git", "-C", LL, "rev-parse", "HEAD") == CONFIG["llama_commit"], "llama.cpp is not the pinned commit"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])

if MODE == "cuda":
    exes = glob.glob("/kaggle/input/**/bin/llamacpp_score", recursive=True)
    assert len(exes) == 1, f"build output not found: {exes}"
    shutil.copytree(os.path.dirname(exes[0]), BIN)
    for f in glob.glob(BIN + "/*"):
        os.chmod(f, 0o755)
    for lib in glob.glob(BIN + "/lib*.so.1"):
        link = lib[:-2]
        if not os.path.exists(link):
            os.symlink(os.path.basename(lib), link)
else:
    BLD = "/tmp/build_cpu"
    sh(["cmake", "-S", f"{SRC}/tools/llamacpp_score", "-B", BLD, "-DCMAKE_BUILD_TYPE=Release", f"-DLLAMA_CPP_DIR={LL}",
        "-DGGML_NATIVE=ON"])
    sh(["cmake", "--build", BLD, "--target", "llamacpp_score", "llamacpp_tok", "-j4"])
    os.makedirs(BIN, exist_ok=True)
    shutil.copy2(f"{BLD}/llamacpp_tok", f"{BIN}/llamacpp_tok")
    for lib in glob.glob(f"{BLD}/bin/lib*.so*"):
        if os.path.islink(lib) and not lib.endswith(".so.1"):
            continue
        shutil.copy2(os.path.realpath(lib), f"{BIN}/{os.path.basename(lib)}")
    for f in glob.glob(BIN + "/*"):
        os.chmod(f, 0o755)
    for lib in glob.glob(BIN + "/lib*.so.1"):
        link = lib[:-2]
        if not os.path.exists(link):
            os.symlink(os.path.basename(lib), link)

ENVLIB = {"LD_LIBRARY_PATH": BIN + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
SCORER = BIN + "/llamacpp_score_survey"
QUANT = BIN + "/llamacpp_quant_survey"
for src_cpp, out_bin in (
    (f"{SRC}/tools/llamacpp_score/llamacpp_score_survey.cpp", SCORER),
    (f"{SRC}/tools/llamacpp_score/llamacpp_quant_survey.cpp", QUANT),
    (f"{SRC}/tools/llamacpp_score/llamacpp_tok_survey.cpp", BIN + "/llamacpp_tok_survey"),
):
    rc = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-fopenmp", "-Wno-deprecated-declarations",
         f'-DLLAMACPP_COMMIT="{CONFIG["llama_commit"]}"', f"-I{LL}/include", f"-I{LL}/ggml/include",
         src_cpp, f"-L{BIN}", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{BIN}", "-o", out_bin],
        capture_output=True, text=True,
    )
    assert rc.returncode == 0, f"compile {src_cpp} failed:\n" + rc.stderr[-2000:]
TOK = BIN + "/llamacpp_tok_survey"
texts = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/*texts*.json", recursive=True)}
say("texts:", sorted(texts))
os.makedirs(GG, exist_ok=True)
os.makedirs(f"{OUT}/validation", exist_ok=True)
sys.path.insert(0, f"{LL}/gguf-py")


def score_cmd(gguf, name, wtype, backend, out_dir, ids, kv, ngl, threads, split_mode="layer", max_windows=0):
    cmd = [SCORER, "--model", gguf, "--name", name, "--wtype", wtype, "--backend", backend, "--out", out_dir,
           "--kv", kv, "--threads", str(threads), "--n-gpu-layers", str(ngl), "--split-mode", split_mode]
    for lang, path in ids.items():
        cmd += ["--ids", f"{lang}={SRC}/{path}"]
    if max_windows:
        cmd += ["--max-windows", str(max_windows)]
    return cmd


def audit_gguf(gguf):
    from gguf import GGUFReader

    rd = GGUFReader(gguf)
    types: dict = {}
    sig = hashlib.sha256()
    for t in rd.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
        sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
    return dict(n_tensors=len(rd.tensors), types=types, tensor_signature_sha256=sig.hexdigest())


def download_and_convert_f16(job, res):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    name, hf = job["name"], f"/tmp/hf_models/{job['name']}"
    api = HfApi()
    info = api.model_info(job["repo"], revision=job.get("revision"))
    res["hf_repo"] = job["repo"]
    res["hf_revision"] = info.sha

    with CONVERT_LOCK:
        min_free_gb = job.get("min_free_gb", 0)
        if min_free_gb > 0:
            waited = 0
            while shutil.disk_usage(GG).free < min_free_gb * (1 << 30) and waited < 1800:
                say(f"waiting for {min_free_gb} GB free on /tmp (now {shutil.disk_usage(GG).free / (1 << 30):.1f} GB)")
                time.sleep(5)
                waited += 5
        shutil.rmtree(hf, ignore_errors=True)
        say("download", name, "from", job["repo"], "| disk:", out("sh", "-c", "df -h /tmp | tail -1"))
        snapshot_download(
            job["repo"],
            local_dir=hf,
            allow_patterns=["*.safetensors", "*.json", "tokenizer.model*", "*.txt"],
            ignore_patterns=job.get("ignore_patterns") or [],
            revision=info.sha,
        )
        if job.get("tokenizer_model_from") and not os.path.exists(f"{hf}/tokenizer.model"):
            shutil.copy(hf_hub_download(job["tokenizer_model_from"], "tokenizer.model"), f"{hf}/tokenizer.model")
            res["tokenizer_model_borrowed_from"] = job["tokenizer_model_from"]

        st_files = sorted(glob.glob(hf + "/*.safetensors"))
        res["hf_shards"] = {}
        expected = job.get("expected_safetensors_sha256")
        if expected:
            say("verifying safetensors sha256 for mirror", job["repo"])
            got_names = {os.path.basename(p): p for p in st_files}
            assert set(got_names) == set(expected), f"shard set mismatch: {sorted(got_names)} vs {sorted(expected)}"
            for fn, exp_sha in sorted(expected.items()):
                got_sha = file_sha256(got_names[fn])
                assert got_sha == exp_sha, f"sha256 mismatch on {fn}: {got_sha} != {exp_sha}"
                res["hf_shards"][fn] = dict(bytes=os.path.getsize(got_names[fn]), sha256=got_sha)
        else:
            for p in st_files:
                res["hf_shards"][os.path.basename(p)] = dict(bytes=os.path.getsize(p))

        f16_gguf = f"{GG}/{name}-f16.gguf"
        say("convert f16", name, "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
        t_c = time.time()
        sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf, "--outtype", "f16", "--outfile", f16_gguf],
           log=f"{OUT}/validation/convert_{name}.log")
        trim_log(f"{OUT}/validation/convert_{name}.log")
        res["convert_f16_s"] = round(time.time() - t_c, 1)
        res["f16_gguf_bytes"] = os.path.getsize(f16_gguf)
        shutil.rmtree(hf, ignore_errors=True)

        weights_u = [w.upper() for w in job["weights"]]
        ggufs = {}
        for wu in weights_u:
            wl = wu.lower()
            wres = res["weights"].setdefault(wu, {})
            if wu == "F16":
                ggufs[wu] = f16_gguf
            else:
                out_g = f"{GG}/{name}-{wl}.gguf"
                sh([QUANT, f16_gguf, out_g, wu, "4"], log=f"{OUT}/validation/quant_{name}_{wl}.log", env=ENVLIB)
                trim_log(f"{OUT}/validation/quant_{name}_{wl}.log")
                ggufs[wu] = out_g
            wres["gguf_bytes"] = os.path.getsize(ggufs[wu])
            wres["gguf_sha256"] = file_sha256(ggufs[wu])
            wres["audit"] = audit_gguf(ggufs[wu])
        if "F16" not in weights_u and os.path.exists(f16_gguf):
            os.remove(f16_gguf)
    return ggufs


def save_meta():
    with LOCK:
        with open(f"{OUT}/kernel_meta.json", "w") as f:
            json.dump(dict(config=CONFIG, gpus=smi, results=RESULTS, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


def run_v1(job, gguf, hf_tok, res):
    v1 = {}
    for c in job["corpora"]:
        o = f"{OUT}/validation/v1_{job['name']}_{c['corpus']}.json"
        cmd = [
            sys.executable, f"{SRC}/scripts/survey_v1_tokens.py",
            "--gguf", gguf, "--tokenizer", hf_tok, "--bos", str(job["bos"]),
            "--tok-bin", TOK, "--texts", texts[c["texts"]], "--text-key", c["text_key"],
            "--hf-vocab-rows", str(job["vocab_rows"]), "--scratch", f"/tmp/v1_{job['name']}", "--out", o,
        ]
        for lang, path in c["ids"].items():
            cmd += ["--ids", f"{lang}={SRC}/{path}"]
        rc1 = subprocess.run(cmd, env=dict(os.environ, **ENVLIB), capture_output=True, text=True)
        out_json = json.load(open(o)) if os.path.exists(o) else {}
        vocab_ok = out_json.get("n_vocab_equals_hf_rows", True)
        v1_ok = out_json.get("v1_passed", rc1.returncode == 0 and vocab_ok)
        v1[c["corpus"]] = dict(
            rc=rc1.returncode,
            vocab_ok=vocab_ok,
            v1_ok=bool(v1_ok),
            tail=(rc1.stdout + rc1.stderr)[-600:],
        )
    res["v1"] = v1
    return all(v["v1_ok"] for v in v1.values())


def run_v2_lite(job, gguf, wtype, backend_tag, score_dir, env, ngl, threads, split_mode, rot_disable=False, expected_kv_count=0):
    wl = wtype.lower()
    en_stats = parse_score_stats(f"{score_dir}/f16_f16_en.txt")
    uk_stats = parse_score_stats(f"{score_dir}/f16_f16_uk.txt")
    bounds = job.get("v2_lite_ppl_bounds", [2.0, 50.0, 2.0, 500.0])
    en_lo, en_hi, uk_lo, uk_hi = bounds
    ppl_ok = (
        en_stats["all_finite"] and uk_stats["all_finite"]
        and en_stats["windows"] == 32 and uk_stats["windows"] == 32
        and (en_lo <= en_stats["ppl"] <= en_hi)
        and (uk_lo <= uk_stats["ppl"] <= uk_hi)
    )
    # Repeat f16/f16 windows 0-1 for determinism
    c0 = next(c for c in job["corpora"] if c["corpus"] == "flores32")
    rep_dir = f"/tmp/v2lite_{job['name']}_{backend_tag}_{wl}"
    shutil.rmtree(rep_dir, ignore_errors=True)
    os.makedirs(rep_dir, exist_ok=True)
    rep_log = f"{rep_dir}/run.log"
    sh(score_cmd(gguf, job["name"], wtype, backend_tag, rep_dir, c0["ids"], "f16/f16", ngl, threads, split_mode, max_windows=2),
       log=rep_log, env=env)
    cmp_out = f"{OUT}/validation/v2lite_{job['name']}_{backend_tag}_{wl}.json"
    subprocess.run(
        [sys.executable, f"{SRC}/scripts/realkv_v2_compare.py",
         "--a", f"{score_dir}/f16_f16", "--b", f"{rep_dir}/f16_f16",
         "--windows", "0-1", "--lo", "0.999", "--hi", "1.001",
         "--label", f"V2-lite {job['name']} {backend_tag} {wtype}", "--out", cmp_out],
        check=False,
    )
    rep_json = json.load(open(cmp_out))
    # Byte-identity check on w/lp lines for CPU
    byte_id = {}
    for lg in ("en", "uk"):
        a_lines = [l for l in open(f"{score_dir}/f16_f16_{lg}.txt") if not l.startswith("#")][:4]
        b_lines = [l for l in open(f"{rep_dir}/f16_f16_{lg}.txt") if not l.startswith("#")][:4]
        byte_id[lg] = (a_lines == b_lines)
    shutil.rmtree(rep_dir, ignore_errors=True)

    log_info = inspect_run_log(f"{score_dir}/run.log")
    splits_constant = (len(log_info["graph_splits"]) == 1)
    log_info["splits_constant"] = splits_constant
    if backend_tag.startswith("cuda"):
        kv_ok = all(part.startswith("CUDA") for b in log_info["kv_buffers"] for part in b.split(",")) and len(log_info["kv_buffers"]) > 0
    else:
        kv_ok = all(b == "CPU" for b in log_info["kv_buffers"]) and len(log_info["kv_buffers"]) > 0
    fa_ok = log_info["fa_enabled_count"] > 0
    if rot_disable:
        need = max(1, expected_kv_count)
        rot_ok = (
            log_info["rot_disabled_count"] >= need
            and len(log_info["n_rot_k_vals"]) >= need
            and len(log_info["n_rot_v_vals"]) >= need
            and all(v == 0 for v in log_info["n_rot_k_vals"])
            and all(v == 0 for v in log_info["n_rot_v_vals"])
        )
    else:
        rot_ok = True
    log_info["rot_disable"] = bool(rot_disable)
    log_info["rot_ok"] = bool(rot_ok)
    det_ok = rep_json.get("passed", False) and all(
        v.get("max_abs_window_dNLL", 99.0) <= 0.01 for v in rep_json.get("langs", {}).values()
    )
    if not backend_tag.startswith("cuda"):
        det_ok = det_ok and all(byte_id.values())

    is_lossy_gate = wtype.upper() in ("Q3_K_M", "TQ2_0", "TQ1_0")
    passed = det_ok and kv_ok and fa_ok and rot_ok and splits_constant and (en_stats["all_finite"] and uk_stats["all_finite"]) and (ppl_ok or is_lossy_gate)
    out = dict(
        passed=bool(passed),
        ppl_in_nominal_bounds=bool(ppl_ok),
        is_lossy_wtype=is_lossy_gate,
        rot_disable=bool(rot_disable),
        rot_ok=bool(rot_ok),
        bounds=bounds,
        en=en_stats,
        uk=uk_stats,
        determinism=rep_json,
        cpu_byte_identical_0_1=byte_id,
        log_checks=log_info,
    )
    open(cmp_out, "w").write(json.dumps(out, indent=1) + "\n")
    return out


def run_job(job):
    name = job["name"]
    gpu_spec = str(job.get("gpu", "0"))
    rot_disable = bool(job.get("rot_disable", CONFIG.get("rot_disable", False)))
    res = RESULTS.setdefault(name, {"gpu": gpu_spec, "rot_disable": rot_disable, "weights": {}})
    t_job = time.time()
    f16_gguf = None
    try:
        from huggingface_hub import hf_hub_download

        ggufs = download_and_convert_f16(job, res)
        hf_tok = hf_hub_download(job["repo"], "tokenizer.json", revision=res["hf_revision"])
        v1_done = False

        for wtype in job["weights"]:
            wu, wl = wtype.upper(), wtype.lower()
            wres = res["weights"].setdefault(wu, {})
            t_w = time.time()
            gguf = ggufs[wu]
            save_meta()

            if not v1_done:
                if not run_v1(job, gguf, hf_tok, res):
                    wres["stopped"] = "V1 failed"
                    res["stopped"] = "V1 failed"
                    return
                v1_done = True
                save_meta()

            kv_str = job.get("kv_by_weight", {}).get(wu, job["kv"])
            if MODE == "cuda":
                backend_tag = "cuda-norot" if rot_disable else "cuda"
            else:
                backend_tag = "cpu-avx2-kaggle-norot" if rot_disable else "cpu-avx2-kaggle"
            split_mode = job.get("split_mode", "layer")
            threads = 2 if MODE == "cuda" else 4
            ngl = 999 if MODE == "cuda" else 0
            env = dict(ENVLIB, CUDA_VISIBLE_DEVICES=gpu_spec) if MODE == "cuda" else dict(ENVLIB, CUDA_VISIBLE_DEVICES="")
            if rot_disable:
                env["LLAMA_ATTN_ROT_DISABLE"] = "1"

            for c in job["corpora"]:
                if c.get("weights") and wu not in [w.upper() for w in c["weights"]]:
                    continue
                c_kv = c.get("kv", kv_str)
                d = f"{OUT}/scores/{c['corpus']}/{name}.{backend_tag}.{wl}"
                os.makedirs(d, exist_ok=True)
                lg = f"{d}/run.log"
                t1 = time.time()

                def invoke_score(cur_env, cur_split):
                    if MODE == "cuda" and "," in cur_env.get("CUDA_VISIBLE_DEVICES", ""):
                        with MULTI_GPU_LOCK:
                            return sh(score_cmd(gguf, name, wu, backend_tag, d, c["ids"], c_kv, ngl, threads, cur_split),
                                      log=lg, env=cur_env, check=False)
                    return sh(score_cmd(gguf, name, wu, backend_tag, d, c["ids"], c_kv, ngl, threads, cur_split),
                              log=lg, env=cur_env, check=False)

                rc = invoke_score(env, split_mode)
                if rc != 0 and MODE == "cuda" and job.get("allow_2gpu_fallback") and "," not in gpu_spec:
                    say("1-GPU scoring failed for", name, wu, "-> trying 2-GPU split_mode=layer")
                    wres["oom_1gpu_fallback_attempted"] = True
                    shutil.rmtree(d, ignore_errors=True)
                    os.makedirs(d, exist_ok=True)
                    env2 = dict(ENVLIB, CUDA_VISIBLE_DEVICES="0,1")
                    if rot_disable:
                        env2["LLAMA_ATTN_ROT_DISABLE"] = "1"
                    rc = invoke_score(env2, "layer")
                    if rc == 0:
                        env = env2
                        split_mode = "layer"
                        wres["used_2gpu_fallback"] = True
                if rc != 0 and wu == "F16" and job.get("allow_f16_oom_skip"):
                    wres["oom_skipped"] = True
                    wres["rc"] = rc
                    trim_log(lg)
                    say("F16 OOM recorded cleanly for", name, "continuing to next weight")
                    break
                if rc != 0:
                    trim_log(lg)
                    raise RuntimeError(f"scorer exit {rc} for {name} {wu} {c['corpus']}")

                trim_log(lg)
                wres.setdefault("grid_s", {})[c["corpus"]] = round(time.time() - t1, 1)
                if c["corpus"] == "flores32":
                    wres["v2_lite"] = run_v2_lite(
                        job, gguf, wu, backend_tag, d, env, ngl, threads, split_mode,
                        rot_disable=rot_disable, expected_kv_count=len(c_kv.split(",")),
                    )
            wres["elapsed_s"] = round(time.time() - t_w, 1)
            wres["done"] = not wres.get("oom_skipped", False)
            if wu != "F16" and os.path.exists(gguf):
                os.remove(gguf)
            save_meta()

        res["done"] = True
    except Exception:
        res["error"] = traceback.format_exc()[-3000:]
        say("ERROR in", name, res["error"])
    finally:
        res["elapsed_s"] = round(time.time() - t_job, 1)
        for p in glob.glob(f"{GG}/{name}*"):
            try:
                os.remove(p)
            except OSError:
                pass
        save_meta()


def run_hf_v2_probe(cfg):
    import gc
    import torch
    from huggingface_hub import HfApi, snapshot_download

    probe = dict(name=cfg["name"], repo=cfg["repo"], langs={})
    hf_dir = "/tmp/hf_models/hf_v2_probe"
    bf16_gguf = "/tmp/gguf/probe-bf16.gguf"
    q8_gguf = "/tmp/gguf/probe-bf16-q8_0.gguf"
    ids_dir = "/tmp/probe_ids"
    scores_root = "/tmp/probe_scores"
    try:
        api = HfApi()
        info = api.model_info(cfg["repo"], revision=cfg.get("revision"))
        probe["hf_revision"] = info.sha
        max_w = int(cfg.get("max_windows", 2))
        skip_no_bos = bool(cfg.get("skip_no_bos", False))

        seqs = {}
        os.makedirs(ids_dir, exist_ok=True)
        with_bos_ids, no_bos_ids = {}, {}
        for lg, rel_p in cfg["ids"].items():
            full_p = f"{SRC}/{rel_p}"
            with_bos_ids[lg] = rel_p
            nb_p = f"{ids_dir}/{lg}_nobos.ids"
            lines = [ln.strip() for ln in open(full_p, encoding="utf-8") if ln.strip()][:max_w]
            seqs[lg] = [list(map(int, ln.split())) for ln in lines]
            open(nb_p, "w", encoding="utf-8").write("\n".join(" ".join(map(str, s[1:])) for s in seqs[lg]) + "\n")
            no_bos_ids[lg] = nb_p

        shutil.rmtree(hf_dir, ignore_errors=True)
        say("hf_v2_probe download", cfg["repo"])
        snapshot_download(
            cfg["repo"],
            local_dir=hf_dir,
            allow_patterns=["*.safetensors", "*.json", "tokenizer.model*", "*.txt"],
            revision=info.sha,
        )

        say("hf_v2_probe PyTorch bfloat16", cfg["name"])
        if cfg.get("hf_cls") == "image_text_to_text":
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(
                hf_dir,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_memory={0: "13GiB", 1: "13GiB", "cpu": "20GiB"},
            )
        else:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16, device_map="auto")
        model.eval()
        modes = (("with_bos", 0),) if skip_no_bos else (("with_bos", 0), ("no_bos", 1))
        hf_res = {m: {} for m, _ in modes}
        for mode_tag, s_idx in modes:
            for lg, win_list in seqs.items():
                ws = []
                tot_nll, tot_tok = 0.0, 0
                for wi, seq in enumerate(win_list):
                    toks = seq[s_idx:]
                    inp = torch.tensor([toks], dtype=torch.long, device=model.device)
                    with torch.no_grad():
                        logits = model(input_ids=inp).logits[0, :-1].to(torch.float64)
                        lps = torch.log_softmax(logits, dim=-1).gather(1, inp[0, 1:].unsqueeze(1)).squeeze(1).cpu().tolist()
                    nll = float(-sum(lps))
                    n_tok = len(lps)
                    tot_nll += nll
                    tot_tok += n_tok
                    ws.append(dict(wid=wi, n_tok=n_tok, nll=nll, ppl=math.exp(nll / n_tok), first8_nll=[round(-x, 6) for x in lps[:8]]))
                hf_res[mode_tag][lg] = dict(nll_sum=tot_nll, scored_tokens=tot_tok, ppl=math.exp(tot_nll / tot_tok), windows=ws)
        probe["hf_pytorch_bf16"] = hf_res
        del model
        gc.collect()
        torch.cuda.empty_cache()

        say("hf_v2_probe convert bf16 + quant Q8_0")
        sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", hf_dir, "--outtype", "bf16", "--outfile", bf16_gguf])
        sh([QUANT, bf16_gguf, q8_gguf, "Q8_0", "4"], env=ENVLIB)
        shutil.rmtree(hf_dir, ignore_errors=True)
        if os.path.exists(bf16_gguf):
            os.remove(bf16_gguf)

        def parse_probe_file(path):
            ws, lps = [], []
            tot_nll, tot_tok = 0.0, 0
            for ln in open(path, encoding="utf-8"):
                if ln.startswith("w "):
                    _, wi, n, v = ln.split()
                    n_i, v_f = int(n), float(v)
                    tot_nll += v_f
                    tot_tok += n_i
                    ws.append(dict(wid=int(wi), n_tok=n_i, nll=v_f, ppl=math.exp(v_f / n_i)))
                elif ln.startswith("lp "):
                    vals = [round(-float(x), 6) for x in ln.split()[1:9]]
                    lps.append(vals)
            for w, lp in zip(ws, lps):
                w["first8_nll"] = lp
            return dict(nll_sum=tot_nll, scored_tokens=tot_tok, ppl=math.exp(tot_nll / tot_tok) if tot_tok else float("nan"), windows=ws)

        def run_arm(tag, backend, kv, ngl, threads, ids_abs_map, env, split_mode="none"):
            d = f"{scores_root}/{tag}"
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d, exist_ok=True)
            cmd = [SCORER, "--model", q8_gguf, "--name", cfg["name"], "--wtype", "Q8_0", "--backend", backend, "--out", d,
                   "--kv", kv, "--threads", str(threads), "--n-gpu-layers", str(ngl), "--split-mode", split_mode,
                   "--max-windows", str(max_w)]
            for lg, p in ids_abs_map.items():
                cmd += ["--ids", f"{lg}={p}"]
            r = subprocess.run(cmd, env=dict(os.environ, **env), capture_output=True, text=True)
            arm_res = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-500:], "kvs": {}}
            if r.returncode == 0:
                for kv_pair in kv.split(","):
                    kn = kv_pair.strip().replace("/", "_")
                    arm_res["kvs"][kn] = {lg: parse_probe_file(f"{d}/{kn}_{lg}.txt") for lg in ids_abs_map}
            shutil.rmtree(d, ignore_errors=True)
            return arm_res

        with_bos_abs = {lg: f"{SRC}/{p}" for lg, p in cfg["ids"].items()}
        probe["llama_bf16_q8_cuda_with_bos"] = run_arm("cuda_wb", "cuda", "f16/f16,q4_0/q4_0,f16/q4_0", 999, 2, with_bos_abs, dict(ENVLIB, CUDA_VISIBLE_DEVICES="0"))
        if not skip_no_bos:
            probe["llama_bf16_q8_cuda_no_bos"] = run_arm("cuda_nb", "cuda", "f16/f16", 999, 2, no_bos_ids, dict(ENVLIB, CUDA_VISIBLE_DEVICES="0"))
        probe["llama_bf16_q8_cpu_with_bos"] = run_arm("cpu_wb", "cpu", "f16/f16", 0, 4, with_bos_abs, dict(ENVLIB, CUDA_VISIBLE_DEVICES=""))
        probe["done"] = True
    except Exception:
        probe["error"] = traceback.format_exc()[-3000:]
        say("ERROR in hf_v2_probe:", probe["error"])
    finally:
        for p in (bf16_gguf, q8_gguf):
            if os.path.exists(p):
                os.remove(p)
        shutil.rmtree(hf_dir, ignore_errors=True)
        shutil.rmtree(ids_dir, ignore_errors=True)
        shutil.rmtree(scores_root, ignore_errors=True)
        out_p = f"{OUT}/validation/hf_v2_probe_{cfg['name']}.json"
        open(out_p, "w", encoding="utf-8").write(json.dumps(probe, indent=1) + "\n")
        RESULTS["_hf_v2_probe"] = probe


if CONFIG.get("parallel", True) and MODE == "cuda":
    queues: dict = {}
    for j in CONFIG["models"]:
        queues.setdefault(str(j.get("gpu", "0")), []).append(j)
    threads = [threading.Thread(target=lambda q=q: [run_job(j) for j in q]) for q in queues.values()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
else:
    for j in CONFIG["models"]:
        run_job(j)

if CONFIG.get("hf_v2_probe") and MODE == "cuda":
    run_hf_v2_probe(CONFIG["hf_v2_probe"])

save_meta()
real_jobs = {k: v for k, v in RESULTS.items() if not k.startswith("_")}
say("results:", {k: ("done" if v.get("done") else v.get("stopped") or "ERROR") for k, v in real_jobs.items()})
if not all(v.get("done") for v in real_jobs.values()):
    sys.exit(1)
