# ZOO run (results/2026-12-22_zoo/PLAN_ZOO.md): GGUF conversion, V1 over the ZOO ids, grid C with rotation on/off,
# per-(model, language) n_ctx by grouping languages with the same n_ctx, determinism repeat, trimmed logs.
# Do not edit CONFIG here: scripts/kaggle_push.py fills it from a job file and pushes.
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
RESULTS: dict = {}

TYPES = ["f16", "q8_0", "q5_1", "q4_0"]
GRID_C_QUANT = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
GRID_G_QUANT = [(k, v) for k in TYPES for v in TYPES if (k, v) != ("f16", "f16")]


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


LOG_PAT = re.compile(
    r"llamacpp_score|llama_kv_cache:|llama_context: (n_ctx|n_ubatch|flash_attn)|sched_reserve: graph|"
    r"attention rotation|LLAMA_ATTN_ROT_DISABLE|n_rot_k|n_rot_v|flash_attn|n_ctx |n_ubatch|graph_splits|kv_buffer|"
    r"init_rotation|print_info: (arch|n_layer|n_head|n_embd_head_k|n_embd_k_gqa|n_vocab|vocab type|n_swa)|"
    r"error|ERROR|failed|OOM|out of memory|ggml_cuda_init|Device \d|type_k|type_v"
)
# Drop only the per-layer device assignment and graph-input noise; there is NO line-count cap: every KV-cache creation,
# rotation, flash-attention, graph-splits and KV-buffer line of every call stays in the log.
LOG_SKIP = re.compile(r"^llama_kv_cache(_iswa)?: layer\s+\d+: dev|llama_graph_n_input")


def trim_log(path):
    if not os.path.exists(path):
        return
    lines = [l for l in open(path, errors="replace").read().splitlines()
             if LOG_PAT.search(l) and not LOG_SKIP.search(l)]
    open(path, "w").write("\n".join(lines) + ("\n" if lines else ""))


# ------------------------------------------------------------------ setup
smi = out("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader").splitlines()
say("MODE:", CONFIG.get("mode", "cuda"), "| GPUs:", smi, "| disk /tmp:", out("sh", "-c", "df -h /tmp | tail -1"),
    "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
assert smi, "no GPU in cuda mode"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp"
sh(["git", "init", "-q", LL])
sh(["git", "-C", LL, "remote", "add", "origin", LLAMA_URL])
sh(["git", "-C", LL, "fetch", "-q", "--depth", "1", "origin", CONFIG["llama_commit"]])
sh(["git", "-C", LL, "checkout", "-q", "FETCH_HEAD"])
_llama_head = out("git", "-C", LL, "rev-parse", "HEAD")
say("llama.cpp HEAD", _llama_head, "want", CONFIG["llama_commit"])
assert _llama_head == CONFIG["llama_commit"], f"llama.cpp is not the pinned commit: {_llama_head}"
sh(["git", "clone", "-q", REPO, SRC])
sh(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]])

exes = glob.glob("/kaggle/input/**/bin/llamacpp_score", recursive=True)
assert len(exes) == 1, f"build output not found: {exes}"
shutil.copytree(os.path.dirname(exes[0]), BIN)
for f in glob.glob(BIN + "/*"):
    os.chmod(f, 0o755)
for lib in glob.glob(BIN + "/lib*.so.1"):
    link = lib[:-2]
    if not os.path.exists(link):
        os.symlink(os.path.basename(lib), link)

ENVLIB = {"LD_LIBRARY_PATH": BIN + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
SCORER = BIN + "/llamacpp_score_e13"
QUANT = BIN + "/llamacpp_quant_survey"
for src_cpp, out_bin in (
    (f"{SRC}/tools/llamacpp_score/llamacpp_score_e13.cpp", SCORER),
    (f"{SRC}/tools/llamacpp_score/llamacpp_quant_survey.cpp", QUANT),
    (f"{SRC}/tools/llamacpp_score/llamacpp_tok_survey.cpp", BIN + "/llamacpp_tok_survey"),
):
    rc = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-fopenmp", "-Wno-deprecated-declarations",
         f'-DLLAMACPP_COMMIT="{CONFIG["llama_commit"]}"', f"-I{LL}/include", f"-I{LL}/ggml/include",
         src_cpp, f"-L{BIN}", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{BIN}", "-o", out_bin],
        capture_output=True, text=True)
    assert rc.returncode == 0, f"compile {src_cpp} failed:\n" + rc.stderr[-2000:]
TOK = BIN + "/llamacpp_tok_survey"
texts_list = sorted(glob.glob("/kaggle/input/**/e13_flores16_texts.json", recursive=True))
assert len(texts_list) == 1, f"E13 texts dataset not found/unambiguous: {texts_list}"
TEXTS = texts_list[0]
TEXTS_SHA = file_sha256(TEXTS)
say("texts:", TEXTS, TEXTS_SHA[:12])
os.makedirs(GG, exist_ok=True)
os.makedirs(f"{OUT}/validation", exist_ok=True)
sys.path.insert(0, f"{LL}/gguf-py")


def audit_gguf(gguf):
    from gguf import GGUFReader

    rd = GGUFReader(gguf)
    types: dict = {}
    sig = hashlib.sha256()
    for t in rd.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
        sig.update(f"{t.name}|{t.tensor_type.name}|{list(map(int, t.shape))}\n".encode())
    return dict(n_tensors=len(rd.tensors), types=types, tensor_signature_sha256=sig.hexdigest())


def convert_and_quant(job, res):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    name = job["name"]
    res["weights"] = {}
    with CONVERT_LOCK:
        local_root = None
        if job.get("local_model_dir"):
            cand = job["local_model_dir"]
            if not os.path.isdir(cand):
                hits = [d for d in glob.glob("/kaggle/input/**/config.json", recursive=True)
                        if os.path.exists(os.path.join(os.path.dirname(d), "pytorch_model.bin"))]
                say("local fallback candidates", cand, hits)
                assert len(hits) == 1, f"local model dir missing: {cand}, candidates {hits}"
                cand = os.path.dirname(hits[0])
            local_root = cand
            res["source"] = "local T53 copy (private Kaggle dataset)"
            res["hf_repo"] = job["repo"]
            res["hf_revision"] = job["revision"]
            res["local_model_dir"] = cand
            res["hf_shards"] = {}
            for fn, exp in sorted(job.get("local_sha256", {}).items()):
                p = os.path.join(cand, fn)
                assert os.path.exists(p), f"missing {p}"
                got = file_sha256(p)
                assert got == exp, f"local sha256 mismatch {fn}: {got} != {exp}"
                res["hf_shards"][fn] = dict(bytes=os.path.getsize(p), sha256=got)
            work_hf = cand
        else:
            api = HfApi()
            info = api.model_info(job["repo"], revision=job.get("revision"))
            res["hf_repo"] = job["repo"]
            res["hf_revision"] = info.sha
            res["source"] = "HF Hub"
            work_hf = f"/tmp/hf_models/{name}"
            shutil.rmtree(work_hf, ignore_errors=True)
            min_free_gb = job.get("min_free_gb", 0)
            waited = 0
            while min_free_gb > 0 and shutil.disk_usage(GG).free < min_free_gb * (1 << 30) and waited < 1800:
                say(f"waiting for {min_free_gb} GB free on /tmp (now {shutil.disk_usage(GG).free / (1 << 30):.1f} GB)")
                time.sleep(5)
                waited += 5
            say("download", name, "from", job["repo"], "| disk:", out("sh", "-c", "df -h /tmp | tail -1"))
            snapshot_download(
                job["repo"], local_dir=work_hf,
                allow_patterns=["*.safetensors", "*.json", "tokenizer.model*", "*.txt", "*.py"],
                ignore_patterns=job.get("ignore_patterns") or [], revision=info.sha,
            )
            if job.get("tokenizer_model_from") and not os.path.exists(f"{work_hf}/tokenizer.model"):
                shutil.copy(hf_hub_download(job["tokenizer_model_from"], "tokenizer.model"), f"{work_hf}/tokenizer.model")
                res["tokenizer_model_borrowed_from"] = job["tokenizer_model_from"]
            st_files = sorted(glob.glob(work_hf + "/*.safetensors"))
            res["hf_shards"] = {}
            expected = job.get("expected_safetensors_sha256")
            if expected:
                got_names = {os.path.basename(p): p for p in st_files}
                assert set(got_names) == set(expected), f"shard set mismatch: {sorted(got_names)} vs {sorted(expected)}"
                for fn, exp_sha in sorted(expected.items()):
                    got_sha = file_sha256(got_names[fn])
                    assert got_sha == exp_sha, f"sha256 mismatch on {fn}: {got_sha} != {exp_sha}"
                    res["hf_shards"][fn] = dict(bytes=os.path.getsize(got_names[fn]), sha256=got_sha)
            else:
                for p in st_files:
                    res["hf_shards"][os.path.basename(p)] = dict(bytes=os.path.getsize(p))
        tok_keep = f"/tmp/zoo_tok/{name}"
        os.makedirs(tok_keep, exist_ok=True)
        for fn in os.listdir(work_hf):
            if fn.endswith((".json", ".py")) or fn.startswith("tokenizer"):
                srcp = os.path.join(work_hf, fn)
                if os.path.isfile(srcp):
                    shutil.copy2(srcp, os.path.join(tok_keep, fn))
        res["tokenizer_json_sha256"] = file_sha256(os.path.join(work_hf, "tokenizer.json")) if os.path.exists(os.path.join(work_hf, "tokenizer.json")) else None

        f16_gguf = f"{GG}/{name}-f16.gguf"
        say("convert f16", name, "| RAM:", out("sh", "-c", "free -g | sed -n 2p"))
        t_c = time.time()
        sh([sys.executable, f"{LL}/convert_hf_to_gguf.py", work_hf, "--outtype", "f16", "--outfile", f16_gguf],
           log=f"{OUT}/validation/convert_{name}.log")
        trim_log(f"{OUT}/validation/convert_{name}.log")
        res["convert_f16_s"] = round(time.time() - t_c, 1)
        res["f16_gguf_bytes"] = os.path.getsize(f16_gguf)
        if work_hf.startswith("/tmp/"):
            shutil.rmtree(work_hf, ignore_errors=True)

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
        return ggufs, work_hf


def hf_tokenizer_path(job, res, work_hf):
    tok_keep = f"/tmp/zoo_tok/{job['name']}"
    for base in (tok_keep, work_hf):
        if base and os.path.isdir(base):
            for fn in ("tokenizer.json", "tokenizer.model", "tekken.json"):
                p = os.path.join(base, fn)
                if os.path.exists(p):
                    return p
    from huggingface_hub import hf_hub_download
    for fn in ("tokenizer.json", "tokenizer.model"):
        try:
            return hf_hub_download(job["repo"], fn, revision=job.get("revision") or res.get("hf_revision"))
        except Exception:
            pass
    raise RuntimeError(f"no tokenizer file in {job['name']}")


def run_v1(job, gguf, hf_tok, res, tok_dir):
    if job.get("v1_langs"):
        ids_by_lang = dict(job["v1_langs"])
    else:
        ids_by_lang = {lg["lang"]: lg["ids"] for task in job["tasks"] for lg in task["langs"]}
    all_langs = sorted(ids_by_lang)
    out_json = f"{OUT}/validation/v1_{job['name']}_flores32zoo.json"
    cmd = [
        sys.executable, f"{SRC}/scripts/zoo_v1_tokens.py",
        "--gguf", gguf, "--tokenizer", hf_tok, "--tokenizer-dir", tok_dir, "--bos", str(job["bos"]),
        "--tok-bin", TOK, "--texts", TEXTS, "--text-key", "{lang}_text",
        "--hf-vocab-rows", str(job["vocab_rows"]), "--scratch", f"/tmp/v1_{job['name']}", "--out", out_json,
    ]
    for lang in all_langs:
        cmd += ["--ids", f"{lang}={SRC}/{ids_by_lang[lang]}"]
    r = subprocess.run(cmd, env=dict(os.environ, **ENVLIB), capture_output=True, text=True)
    data = json.load(open(out_json)) if os.path.exists(out_json) else {}
    vocab_ok = bool(data.get("n_vocab_equals_hf_rows", False))
    per_lang, per_lang_detail = {}, {}
    for lang in all_langs:
        lr = data.get("langs", {}).get(lang, {})
        n = lr.get("windows", 0)
        det_ok = any(lr.get(k) == 32 for k in ("detok_raw_exact", "detok_raw_equal_after_one_leading_space",
                                               "detok_exact", "detok_equal_after_one_leading_space"))
        ok = bool(vocab_ok and n == 32 and lr.get("ids_file_equals_hf_encode") == 32 and det_ok)
        per_lang[lang] = ok
        per_lang_detail[lang] = dict(
            ok=ok, hf_decode_equals_source_text=lr.get("detok_raw_equals_source_text"),
            detok_raw_exact=lr.get("detok_raw_exact"), detok_exact=lr.get("detok_exact"),
            ids_file_equals_hf_encode=lr.get("ids_file_equals_hf_encode"),
            tokenize_equal_windows=lr.get("tokenize_equal_windows"),
        )
    entry = dict(rc=r.returncode, output=out_json, vocab_ok=vocab_ok, per_lang=per_lang,
                 per_lang_detail=per_lang_detail, v1_ok_all=all(per_lang.values()), tail=(r.stdout + r.stderr)[-800:])
    res["v1"] = {"flores32zoo": entry}
    return per_lang


def verify_rot_log(txt, rot, expected_pairs, log_path, rot_supported=True):
    """Check every KV-cache creation block of the raw process log: flash_attn, CUDA KV buffer, constant graph_splits,
    per-configuration rotation (off: force disabled + n_rot_k = n_rot_v = 0; on: n_rot_k > 0 iff K quantized,
    n_rot_v > 0 iff V quantized; na f16/f16: no rotation)."""
    parts = re.split(r"(?m)^(?=llama_context: n_ctx\s*=)", txt)
    blocks = []
    pat = re.compile(r"\[llamacpp_score\] (\w+)/(\w+) graph_splits=(-?\d+) kv_buffer=(\S+) n_rot_k=(-?\d+) n_rot_v=(-?\d+) rot_disabled=(\d+)")
    for part in parts:
        m = pat.search(part)
        if not m:
            continue
        nk = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", part)]
        nv = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", part)]
        blocks.append(dict(
            K=m.group(1), V=m.group(2), graph_splits=int(m.group(3)), kv_buffer=m.group(4),
            marker_n_rot_k=int(m.group(5)), marker_n_rot_v=int(m.group(6)), marker_rot_disabled=int(m.group(7)),
            n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)),
            flash_attn=bool(re.search(r"flash_attn\s*=\s*enabled", part)),
            force_disabled=("attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" in part),
        ))
    problems = []
    if [ (b["K"], b["V"]) for b in blocks ] != list(expected_pairs):
        problems.append(f"blocks {[(b['K'], b['V']) for b in blocks]} != expected {list(expected_pairs)}")
    for b in blocks:
        if not b["flash_attn"]:
            problems.append(f"{b['K']}/{b['V']}: flash_attn not enabled")
        if any(not x.startswith("CUDA") for x in b["kv_buffer"].split(",")):
            problems.append(f"{b['K']}/{b['V']}: KV buffer not on CUDA: {b['kv_buffer']}")
        if not b["n_rot_k"] or not b["n_rot_v"]:
            problems.append(f"{b['K']}/{b['V']}: missing n_rot lines nk={b['n_rot_k']} nv={b['n_rot_v']}")
        if (b["n_rot_k"] and b["marker_n_rot_k"] not in b["n_rot_k"]) or (b["n_rot_v"] and b["marker_n_rot_v"] not in b["n_rot_v"]):
            problems.append(f"{b['K']}/{b['V']}: marker n_rot mismatch {b}")
        if rot == "off":
            if not b["force_disabled"] or b["marker_rot_disabled"] != 1:
                problems.append(f"{b['K']}/{b['V']}: force disabled missing in off log")
            if any(x != 0 for x in b["n_rot_k"]) or any(x != 0 for x in b["n_rot_v"]) or b["marker_n_rot_k"] != 0 or b["marker_n_rot_v"] != 0:
                problems.append(f"{b['K']}/{b['V']}: rot off n_rot not zero {b['n_rot_k']} {b['n_rot_v']}")
        elif rot == "on":
            if b["force_disabled"] or b["marker_rot_disabled"] != 0:
                problems.append(f"{b['K']}/{b['V']}: force disabled present in on log")
            if rot_supported:
                want_k = 0 if b["K"] == "f16" else 1
                want_v = 0 if b["V"] == "f16" else 1
                if want_k and not all(x > 0 for x in b["n_rot_k"]):
                    problems.append(f"{b['K']}/{b['V']}: rot on expected n_rot_k>0 for quantized K, got {b['n_rot_k']}")
                if not want_k and any(x != 0 for x in b["n_rot_k"]):
                    problems.append(f"{b['K']}/{b['V']}: rot on expected n_rot_k=0 for f16 K, got {b['n_rot_k']}")
                if want_v and not all(x > 0 for x in b["n_rot_v"]):
                    problems.append(f"{b['K']}/{b['V']}: rot on expected n_rot_v>0 for quantized V, got {b['n_rot_v']}")
                if not want_v and any(x != 0 for x in b["n_rot_v"]):
                    problems.append(f"{b['K']}/{b['V']}: rot on expected n_rot_v=0 for f16 V, got {b['n_rot_v']}")
            else:
                if any(x != 0 for x in b["n_rot_k"]) or any(x != 0 for x in b["n_rot_v"]) or b["marker_n_rot_k"] != 0 or b["marker_n_rot_v"] != 0:
                    problems.append(f"{b['K']}/{b['V']}: rot-incapable model expected n_rot_k=n_rot_v=0, got {b['n_rot_k']} {b['n_rot_v']}")
        elif rot == "na":
            if b["K"] != "f16" or b["V"] != "f16":
                problems.append(f"rot=na but pair {b['K']}/{b['V']}")
            if b["force_disabled"] or b["marker_rot_disabled"] != 0:
                problems.append("rot=na log has force disabled")
            if any(x != 0 for x in b["n_rot_k"]) or any(x != 0 for x in b["n_rot_v"]):
                problems.append(f"rot=na n_rot not zero {b['n_rot_k']} {b['n_rot_v']}")
        else:
            problems.append(f"unknown rot {rot}")
    splits = sorted({b["graph_splits"] for b in blocks})
    if len(splits) != 1:
        problems.append(f"graph_splits not constant: {splits}")
    return dict(rot=rot, n_blocks=len(blocks), pairs=[f"{b['K']}/{b['V']}" for b in blocks], graph_splits=splits,
                kv_buffer=sorted({b["kv_buffer"] for b in blocks}), flash_attn_all=all(b["flash_attn"] for b in blocks),
                blocks=blocks, passed=not problems, problems=problems)


def _score_lines(path):
    return [l for l in open(path, encoding="utf-8") if l.startswith(("w ", "lp "))]


def _pooled_nll(path):
    tot = 0.0
    for l in open(path, encoding="utf-8"):
        if l.startswith("w "):
            tot += float(l.split()[3])
    return tot


def compare_base_identity(na_dir, off_dir, langs):
    out = {}
    ok = True
    for lang in langs:
        a_p, b_p = f"{na_dir}/f16_f16_{lang}.txt", f"{off_dir}/f16_f16_{lang}.txt"
        a, b = _score_lines(a_p), _score_lines(b_p)
        exact = a == b
        ra, rb = _pooled_nll(a_p), _pooled_nll(b_p)
        ratio = ra / rb if rb else float("nan")
        out[lang] = dict(byte_identical=bool(exact), pooled_ratio=ratio)
        ok = ok and exact
    return dict(ok=bool(ok), langs=out)


def score_call(gguf, name, wtype, backend, outdir, ids_map, kv_list, ngl, threads, split_mode, env, log_path,
               max_windows=0, rot="on", rot_supported=True):
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    cmd = [SCORER, "--model", gguf, "--name", name, "--wtype", wtype, "--backend", backend, "--out", outdir,
           "--kv", ",".join(kv_list), "--threads", str(threads), "--n-gpu-layers", str(ngl), "--split-mode", split_mode]
    for lang, p in ids_map.items():
        cmd += ["--ids", f"{lang}={p}"]
    if max_windows:
        cmd += ["--max-windows", str(max_windows)]
    say("+", " ".join(cmd))
    with open(log_path, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    raw = open(log_path, "rb").read()
    raw_sha = hashlib.sha256(raw).hexdigest()
    txt = raw.decode("utf-8", errors="replace")
    if r.returncode != 0:
        trim_log(log_path)
        raise RuntimeError(f"scorer exit {r.returncode} for {name} {outdir} {kv_list}: see {log_path}")
    expected = [tuple(x.split("/")) for x in kv_list]
    gate = verify_rot_log(txt, rot, expected, log_path, rot_supported=rot_supported)
    gate["raw_log_sha256"] = raw_sha
    gate["raw_log_lines"] = len(txt.splitlines())
    trim_log(log_path)
    if not gate["passed"]:
        raise RuntimeError(f"rot/device/FA gate failed in {log_path}: {gate['problems'][:8]}")
    return gate


def run_job(job):
    name = job["name"]
    gpu_spec = str(job.get("gpu", "0"))
    res = RESULTS.setdefault(name, {"gpu": gpu_spec, "source": None, "weights": {}, "tasks": {}})
    t_job = time.time()
    try:
        ggufs, work_hf = convert_and_quant(job, res)
        save_meta()
        wtype = "Q8_0"
        wl = wtype.lower()
        gguf = ggufs[wtype]
        hf_tok = hf_tokenizer_path(job, res, work_hf)
        v1_pass = run_v1(job, gguf, hf_tok, res, f"/tmp/zoo_tok/{name}")
        save_meta()
        if not any(v1_pass.values()):
            res["stopped"] = "V1 failed for all languages"
            return
        if not v1_pass.get("eng", False):
            res["stopped"] = "V1 failed for EN; no R possible"
            return
        rot_supported = bool(job.get("rotation_supported", True))
        split_mode = str(job.get("split_mode", "none"))
        base_env = dict(ENVLIB, CUDA_VISIBLE_DEVICES=gpu_spec)
        base_env.pop("LLAMA_ATTN_ROT_DISABLE", None)
        root = f"{OUT}/scores/{name}.cuda.{wl}"
        logs = f"{root}/logs"
        res["v1_pass_langs"] = sorted(k for k, v in v1_pass.items() if v)

        for task in job["tasks"]:
            tname, grid = task["task"], task["grid"]
            langs = [lg for lg in task["langs"] if v1_pass.get(lg["lang"], False)]
            if not langs:
                res["tasks"][tname] = {"skipped": "no V1-passed languages"}
                continue
            buckets: dict[int, list[dict]] = {}
            for lg in langs:
                buckets.setdefault(int(lg["n_ctx"]), []).append(lg)
            quant_pairs = GRID_G_QUANT if grid == "G" else GRID_C_QUANT
            quant_kv = [f"{k}/{v}" for k, v in quant_pairs]
            t_task = time.time()
            res["tasks"][tname] = {"grid": grid, "langs": [lg["lang"] for lg in langs], "n_ctx": sorted(buckets),
                                   "invocations": {}, "calls": {}}
            for nc in sorted(buckets):
                bl = buckets[nc]
                ids_abs = {lg["lang"]: f"{SRC}/{lg['ids']}" for lg in bl}
                # f16/f16 base (rotation not applicable; env without rot disable)
                t1 = time.time()
                gate_na = score_call(gguf, name, wtype, "cuda", f"{root}/na", ids_abs, ["f16/f16"], 999, 2, split_mode,
                                     base_env, f"{logs}/{tname}_na_{nc}.log", rot="na", rot_supported=rot_supported)
                res["tasks"][tname]["calls"][f"na_{nc}"] = gate_na
                res["tasks"][tname]["invocations"][f"na_{nc}"] = round(time.time() - t1, 1)
                # rotation on, quantized grid
                t1 = time.time()
                gate_on = score_call(gguf, name, wtype, "cuda", f"{root}/on", ids_abs, quant_kv, 999, 2, split_mode,
                                     base_env, f"{logs}/{tname}_on_{nc}.log", rot="on", rot_supported=rot_supported)
                res["tasks"][tname]["calls"][f"on_{nc}"] = gate_on
                res["tasks"][tname]["invocations"][f"on_{nc}"] = round(time.time() - t1, 1)
                # rotation off over the whole quantized grid plus f16/f16 (gate: base on == base off), raw-log verified
                t1 = time.time()
                env_off = dict(base_env, LLAMA_ATTN_ROT_DISABLE="1")
                gate_off = score_call(gguf, name, wtype, "cuda", f"{root}/off", ids_abs, quant_kv + ["f16/f16"], 999, 2,
                                      split_mode, env_off, f"{logs}/{tname}_off_{nc}.log", rot="off", rot_supported=rot_supported)
                res["tasks"][tname]["calls"][f"off_{nc}"] = gate_off
                res["tasks"][tname]["invocations"][f"off_{nc}"] = round(time.time() - t1, 1)
                ident = compare_base_identity(f"{root}/na", f"{root}/off", sorted(ids_abs))
                res["tasks"][tname].setdefault("f16_identity", {})[str(nc)] = ident
                if not ident["ok"]:
                    raise RuntimeError(f"f16/f16 on != off in bucket n_ctx={nc}: {ident}")
                save_meta()
            res["tasks"][tname]["elapsed_s"] = round(time.time() - t_task, 1)

        # determinism repeat f16/f16 on windows 0-1, eng and ukr, each at its own per-language n_ctx
        det_entries = {}
        for lang_code in ("eng", "ukr"):
            found = [lg for task in job["tasks"] for lg in task["langs"] if lg["lang"] == lang_code]
            if not found:
                continue
            lg = found[0]
            t1 = time.time()
            gate_det = score_call(gguf, name, wtype, "cuda", f"{root}/det", {lang_code: f"{SRC}/{lg['ids']}"}, ["f16/f16"], 999, 2, split_mode,
                                  base_env, f"{logs}/det_{lang_code}.log", max_windows=2, rot="na", rot_supported=rot_supported)
            det_entries[lang_code] = {"n_ctx": int(lg["n_ctx"]), "elapsed_s": round(time.time() - t1, 1), "gate": gate_det}
        res["det"] = det_entries

        # A3.1: f16/f16 EN at two different n_ctx (only requested on the first model of the device)
        if job.get("nctx_check"):
            ncc = job["nctx_check"]
            lmap = {lg["lang"]: lg for task in job["tasks"] for lg in task["langs"]}
            base_lg, other_lg = lmap[ncc["base_lang"]], lmap[ncc["other_lang"]]
            t1 = time.time()
            gate_nc = score_call(gguf, name, wtype, "cuda", f"{root}/nctx_check",
                                 {ncc["base_lang"]: f"{SRC}/{base_lg['ids']}", ncc["other_lang"]: f"{SRC}/{other_lg['ids']}"},
                                 ["f16/f16"], 999, 2, split_mode, base_env, f"{logs}/nctx_check.log", rot="na", rot_supported=rot_supported)
            a_p = f"{root}/na/f16_f16_{ncc['base_lang']}.txt"
            b_p = f"{root}/nctx_check/f16_f16_{ncc['base_lang']}.txt"
            ra, rb = _pooled_nll(a_p), _pooled_nll(b_p)
            # per-window NLL difference
            wa = {int(l.split()[1]): float(l.split()[3]) for l in open(a_p) if l.startswith("w ")}
            wb = {int(l.split()[1]): float(l.split()[3]) for l in open(b_p) if l.startswith("w ")}
            max_d = max(abs(wa[k] - wb[k]) for k in wa)
            ratio = ra / rb if rb else float("nan")
            res["nctx_check"] = dict(base_lang=ncc["base_lang"], other_lang=ncc["other_lang"],
                                     n_ctx_small=int(base_lg["n_ctx"]), n_ctx_large=int(other_lg["n_ctx"]),
                                     pooled_ratio=ratio, max_abs_window_dNLL=max_d,
                                     passed=bool(0.9999 <= ratio <= 1.0001), elapsed_s=round(time.time() - t1, 1),
                                     gate=gate_nc)
            save_meta()
        wres = res["weights"][wtype]
        wres["done"] = True
        res["done"] = True
        if work_hf and work_hf.startswith("/tmp/"):
            shutil.rmtree(work_hf, ignore_errors=True)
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


def save_meta():
    with LOCK:
        with open(f"{OUT}/kernel_meta.json", "w", encoding="utf-8") as f:
            json.dump(dict(config=CONFIG, gpus=smi, results=RESULTS, elapsed_s=round(time.time() - T0, 1)), f, indent=1)


if CONFIG.get("parallel", True):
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

save_meta()
say("results:", {k: ("done" if v.get("done") else v.get("stopped") or "ERROR") for k, v in RESULTS.items()})
if not all(v.get("done") for v in RESULTS.values()):
    sys.exit(1)
