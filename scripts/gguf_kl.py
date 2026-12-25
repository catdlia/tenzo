#!/usr/bin/env python3
"""Amendment D-A7 (results/2026-12-22_support/PLAN.md, section 12): KL of real llama.cpp weight formats against f16, one model per call.

    python scripts/gguf_kl.py build --work W [--cuda]                      llama.cpp at the pinned commit, llamacpp_kl, llama-quantize
    python scripts/gguf_kl.py vocab --work W                               can every model of the study be converted? (tokenizer files only, no weights)
    python scripts/gguf_kl.py run --work W --model tinyllama-1.1b --out OUT [--cuda] [--groups 2] [--langs eng,ukr] [--max-windows N]

run: download -> convert to f16 -> llama-quantize (no imatrix, no other option) -> llamacpp_kl -> gates -> OUT/<model>.<cpu|cuda>/{ntrexgguf_<lang>.csv, meta.json}.
A finished language is skipped on restart. GGUF files and the download are deleted at the end (--keep keeps them). Tokens are never printed.
"""
import argparse
import csv
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUP = ROOT / "results/2026-12-22_support"
LLAMA, TAG, COMMIT = "https://github.com/ggml-org/llama.cpp", "v1.2.0", "7b923e60af99239b876f33c192b736623ab573cf"
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
SIX = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it", "granite-3.3-2b", "falcon3-3b", "phi-4-mini")
SECOND = ("eurollm-1.7b", "olmo-2-1b", "qwen3-1.7b", "smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt")      # amendment D-A9 (section 14): six other families
SIBLINGS_DA12 = ("mamaylm-4b", "bggpt-4b", "mamaylm-9b", "bggpt-9b", "bielik-7b", "leolm-7b")         # amendment D-A12: three sibling pairs in Q4_K_M
DA12_HF_REF = ROOT / "results/2026-12-24_agy/da12_hf_ref.json"
SMOKE_TEXTS = (
    "In a quiet coastal town at the edge of the northern fjord, three engineers spent the autumn calibrating weather balloons, repairing brass barometers, and recording wind gusts every fifteen minutes in a leather notebook.",
    "During the winter festival, local bakers prepared cardamom buns, astronomers set up portable telescopes along the frozen harbor, and schoolchildren mapped the constellations visible above the lighthouse tower.",
)
TOKENIZER = ["*.json", "*.model", "*.txt", "*.jinja"]
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def sh(cmd, log, env=None):
    say("+", " ".join(map(str, cmd))[:300], env or "")
    with open(log, "a") as f:
        rc = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}).returncode
    if rc:
        print(open(log, errors="replace").read()[-3000:], flush=True)
        raise SystemExit(f"exit {rc}: {cmd[0]} (log {log})")


def build(a):
    ll = a.work / "llama.cpp"
    if not ll.exists():
        sh(["git", "clone", "-q", "--depth", "1", "--branch", TAG, LLAMA, ll], a.work / "build.log")
    head = subprocess.run(["git", "-C", ll, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == COMMIT, f"llama.cpp {head} is not the pinned {COMMIT}"
    j = f"-j{os.cpu_count()}"
    common = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON"]
    cuda = ["-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF", "-DCMAKE_CUDA_ARCHITECTURES=native"] if a.cuda else []
    sh(["cmake", "-S", ROOT / "tools/llamacpp_score", "-B", a.work / "b_kl", f"-DLLAMA_CPP_DIR={ll}", *common, *cuda], a.work / "build.log")
    sh(["cmake", "--build", a.work / "b_kl", "--target", "llamacpp_kl", j], a.work / "build.log")
    sh(["cmake", "-S", ll, "-B", a.work / "b_q", *common, "-DLLAMA_BUILD_TOOLS=ON", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_CURL=OFF"], a.work / "build.log")
    sh(["cmake", "--build", a.work / "b_q", "--target", "llama-quantize", j], a.work / "build.log")
    say("built")


def model_row(name):
    from bits_measure import MODELS
    return MODELS[name]


def fetch(name, dst, patterns, skip=None):
    from huggingface_hub import snapshot_download
    repo, rev = model_row(name)[:2]
    snapshot_download(repo, revision=rev, local_dir=dst, allow_patterns=patterns, ignore_patterns=skip)


def vocab(a):
    bad = []
    if a.da12:
        models = list(SIBLINGS_DA12)
    elif a.second:
        models = [x for x in SECOND if x != "eurollm-1.7b"]                # EuroLLM is gated: its files come from a dataset (--model-dir)
    else:
        models = list(SIX)
    for m in models:
        d = a.work / f"vocab_{m}"
        fetch(m, d, TOKENIZER, ["*.index.json"])                        # an index without its weights stops the converter
        r = subprocess.run([sys.executable, str(a.work / "llama.cpp/convert_hf_to_gguf.py"), str(d), "--vocab-only", "--outfile", str(d / "v.gguf")], capture_output=True, text=True)
        say("vocab", m, "ok" if r.returncode == 0 else "FAILED " + (r.stdout + r.stderr)[-600:])
        bad += [m] * (r.returncode != 0)
        shutil.rmtree(d)
    say("cannot convert:", bad or "none")
    if bad:
        raise SystemExit(1)


def audit(path, ll):
    """Tensor types of a file and its bits per weight (tensors with at least two dimensions)."""
    if str(ll / "gguf-py") not in sys.path:
        sys.path.insert(0, str(ll / "gguf-py"))
    from gguf import GGUFReader
    types, bits, n, named = {}, 0, 0, {}
    for t in GGUFReader(str(path)).tensors:
        k = t.tensor_type.name
        types[k] = types.get(k, 0) + 1
        if sum(int(s) > 1 for s in t.shape) >= 2:
            bits, n = bits + 8 * int(t.n_bytes), n + int(t.n_elements)
        if t.name in ("token_embd.weight", "output.weight"):
            named[t.name] = k
    return dict(types=types, bits_per_weight=bits / n, embeddings=named, tied="output.weight" not in named)


def read_sums(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["scheme"], {})[int(r["window"])] = {k: float(r[k]) for k in ("n", "kl_sum", "nfp", "nq", "top1")}
    return out


def dump_kl(d, ids, name, nv, skip):
    """KL of window 0 from the raw logits, by numpy: a check that does not share code with the C++ tool."""
    n = len(ids) - 1
    z = [np.fromfile(d / f"{k}.f32", np.float32).reshape(n, nv) for k in ("f16", name)]
    tot = 0.0
    for i in range(skip, n):
        p, q = (v[i].astype(np.float64) for v in z)
        p, q = p - np.logaddexp.reduce(p), q - np.logaddexp.reduce(q)
        tot += float((np.exp(p) * (p - q)).sum())
    return tot


def compute_gates(S, langs, formats, meta_formats, ref_n=None, ref=None, numpy_rel=None, cuda=True, smoke_text=False):
    """Evaluate acceptance gates for either full D-A7/D-A9 grids or single-format D-A12 (Q4_K_M) runs."""
    per = lambda x, k: sum(v["kl_sum"] for v in S[x][k].values()) / sum(v["n"] for v in S[x][k].values())
    G = dict(
        self_kl_per_token=max(abs(v["kl_sum"]) / v["n"] for x in langs for v in S[x]["self"].values()),
        finite=all(np.isfinite([v["kl_sum"], v["nfp"], v["nq"]]).all() for x in langs for k in S[x].values() for v in k.values()),
    )
    if numpy_rel is not None:
        G["numpy_kl_window0_relative"] = float(numpy_rel)
    if not smoke_text:
        ref_scheme = "Q8_0" if "Q8_0" in formats else formats[0]
        G["same_tokens"] = all(v["n"] == ref_n[x, i] for x in langs for q in formats for i, v in S[x][q].items())
        G["nll_against_hf"] = {x: sum(v["nfp"] for v in S[x][ref_scheme].values()) / sum(ref[x, i] for i in S[x][ref_scheme]) - 1 for x in langs}
        G["nll_ref_scheme"] = ref_scheme
    else:
        G["smoke_text"] = True
    checks = [
        G["finite"],
        G["self_kl_per_token"] <= (1e-6 if cuda else 0),
        abs(G.get("numpy_kl_window0_relative", np.nan)) <= 1e-6,
    ]
    if not smoke_text:
        checks.append(G["same_tokens"])
        checks.append(max(map(abs, G["nll_against_hf"].values())) <= 0.005)
    if {"Q8_0", "Q4_K_M", "Q2_K"} <= set(formats):
        G["order_ok"] = {x: per(x, "Q8_0") < per(x, "Q4_K_M") < per(x, "Q2_K") for x in langs}
        G["neighbours_out_of_order"] = [(x, p, q) for x in langs for p, q in zip(formats, formats[1:]) if per(x, p) >= per(x, q)]
        checks.append(all(G["order_ok"].values()))
    else:
        q_main = formats[0]
        bpw = float(meta_formats[q_main]["bits_per_weight"])
        G["bpw_in_range"] = bool(4.5 <= bpw <= 5.3)
        G["bpw"] = bpw
        G["kl_above_self_100x"] = {
            x: bool(per(x, q_main) > 0 and per(x, q_main) >= 100.0 * abs(per(x, "self")))
            for x in langs
        }
        checks.append(G["bpw_in_range"])
        checks.append(all(G["kl_above_self_100x"].values()))
    G["pass"] = bool(all(checks))
    return G


def _build_smoke_ids(model_dir: pathlib.Path, out_path: pathlib.Path) -> int:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    rows = [tok.encode(txt, add_special_tokens=True) for txt in SMOKE_TEXTS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(" ".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    return 1 if tok.bos_token_id is not None and rows[0][0] == tok.bos_token_id else 0


def _load_hf_ref(model: str):
    ref_n, ref = {}, {}
    csvs = sorted([*(ROOT / "results/2026-12-22_bits/data").glob(f"{model}.*/windows.csv"), *(SUP / "data").glob(f"{model}.*/windows.csv")])
    for d in csvs:
        if ".rot" not in d.parent.name:
            for r in csv.DictReader(open(d)):
                if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"] == "fp":
                    ref[r["lang"], int(r["window"])] = float(r["nfp"])
                    ref_n[r["lang"], int(r["window"])] = int(r["n"])
    if not ref and DA12_HF_REF.exists():
        data = json.loads(DA12_HF_REF.read_text(encoding="utf-8"))["models"].get(model, {})
        for lang, wins in data.items():
            for i, (n, nfp) in enumerate(wins):
                ref_n[lang, i] = int(n)
                ref[lang, i] = float(nfp)
    return ref_n, ref


def _query_gpu_names(gpus: str) -> list[str] | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpus},
            timeout=10,
        )
        if r.returncode == 0:
            names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            return names or None
    except Exception:
        return None
    return None


def run(a):
    repo, rev, group, family = model_row(a.model)[:4]
    formats = tuple(x.strip() for x in a.formats.split(",") if x.strip())
    assert formats and all(q in FORMATS for q in formats), f"Invalid --formats: {formats}"
    groups = min(a.groups, len(formats))
    dev = "cuda" if a.cuda else "cpu"
    dst, w, ll = a.out / f"{a.model}.{dev}", a.work / a.model, a.work / "llama.cpp"
    dst.mkdir(parents=True, exist_ok=True)
    w.mkdir(parents=True, exist_ok=True)
    log = dst / "log.txt"
    t = time.time()
    f16 = w / "f16.gguf"
    src = w / "hf"
    skip = None
    if a.smoke_text:
        langs = ["smoke"]
        if a.model_dir:
            src, = {p.parent for p in pathlib.Path("/kaggle/input").glob(f"**/{a.model_dir}/**/config.json")}
        elif not src.exists():
            fetch(a.model, src, ["*.safetensors", *TOKENIZER])
        smoke_ids = w / "smoke_ids/smoke.ids"
        skip = _build_smoke_ids(src, smoke_ids)
        ids = {"smoke": smoke_ids}
    else:
        langs = a.langs.split(",")
        ids = {x: SUP / f"ids/ntrex_{group}_{x}.ids" for x in langs}
        ids = {x: p if p.exists() else ROOT / f"results/2026-12-22_bits/ids/{p.name}" for x, p in ids.items()}
        from bits_measure import read_ids
        skip, = {read_ids("ntrex", group, x, 0)[1] for x in langs}            # 1 when the windows start with BOS; checks the hashes of the ids too
    meta = dict(model=a.model, repo=repo, revision=rev, family=family, ids_group=group, device=dev, llama_commit=COMMIT, chunk=256, skip=skip, groups=groups, cublas_compute=a.cublas_compute, gpus=a.gpus if a.cuda else None, gpu_names=_query_gpu_names(a.gpus) if a.cuda else None, formats_requested=list(formats), smoke_text=bool(a.smoke_text), formats={}, seconds={})
    if not f16.exists():
        if not a.smoke_text:
            if a.model_dir:                                                  # the mount point of a dataset differs between Kaggle sessions
                src, = {p.parent for p in pathlib.Path("/kaggle/input").glob(f"**/{a.model_dir}/**/config.json")}
            else:
                fetch(a.model, src, ["*.safetensors", *TOKENIZER])
        sh([sys.executable, ll / "convert_hf_to_gguf.py", src, "--outtype", "f16", "--outfile", w / "tmp.gguf"], log)
        (w / "tmp.gguf").rename(f16)
        shutil.rmtree(w / "hf", ignore_errors=True)
    meta["formats"]["F16"] = audit(f16, ll)
    for q in formats:
        if not (w / f"{q}.gguf").exists():
            sh([a.work / "b_q/bin/llama-quantize", f16, w / "tmp.gguf", q, os.cpu_count()], log)
            (w / "tmp.gguf").rename(w / f"{q}.gguf")
        meta["formats"][q] = audit(w / f"{q}.gguf", ll)
        say(q, meta["formats"][q])
    meta["seconds"]["files"] = round(time.time() - t, 1)

    t = time.time()
    dump = w / "dump"
    dump_target = "Q4_K_M" if "Q4_K_M" in formats else formats[0]
    parts = [formats[i::groups] for i in range(groups)]
    for g, qs in enumerate(parts):
        (dst / f"g{g}").mkdir(exist_ok=True)
        dump.mkdir(exist_ok=True)
        cmd = [a.work / "b_kl/llamacpp_kl", "--base", f16, "--out", dst / f"g{g}", "--threads", os.cpu_count(), "--n-gpu-layers", 999 if a.cuda else 0, "--max-windows", a.max_windows, "--skip", skip]
        cmd += sum([["--quant", f"{q}={w / f'{q}.gguf'}"] for q in qs], []) + sum([["--ids", f"{x}={p}"] for x, p in ids.items()], [])
        cmd += ["--dump", dump] if dump_target in qs and not (dst / f"g{g}/ntrexgguf_{langs[0]}.csv").exists() else []
        # f16 weights are multiplied in fp16 on CUDA, results included, so an activation above 65504 overflows; f32 keeps the files and changes only the arithmetic
        sh(cmd, log, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": a.cublas_compute, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": a.gpus} if a.cuda else None)
    meta["seconds"]["kl"] = round(time.time() - t, 1)

    # merge the groups; the f16 sums of every group must be those of the first one
    S = {}
    for x in langs:
        rows = {}
        for g in range(groups):
            rows = {**read_sums(dst / f"g{g}/ntrexgguf_{x}.csv"), **rows}
        S[x] = rows
        with open(dst / f"ntrexgguf_{x}.csv", "w") as f:
            f.write("scheme,window,n,kl_sum,nfp,nq,top1\n")
            for k in ("self", *formats):
                for i, v in sorted(rows[k].items()):
                    f.write(f"{k},{i},{v['n']:.0f},{v['kl_sum']:.12g},{v['nfp']:.9f},{v['nq']:.9f},{v['top1']:.0f}\n")

    ref_n, ref = ({}, {}) if a.smoke_text else _load_hf_ref(a.model)
    numpy_rel = None
    if (dump / f"{dump_target}.f32").exists():
        first = list(map(int, open(ids[langs[0]]).readline().split()))
        nv = (dump / "f16.f32").stat().st_size // 4 // (len(first) - 1)
        numpy_rel = dump_kl(dump, first, dump_target, nv, skip) / S[langs[0]][dump_target][0]["kl_sum"] - 1
    G = compute_gates(S, langs, formats, meta["formats"], ref_n=ref_n, ref=ref, numpy_rel=numpy_rel, cuda=a.cuda, smoke_text=a.smoke_text)
    meta["gates"] = G
    (dst / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    say("gates", json.dumps(G))
    say("seconds", meta["seconds"])
    if not a.keep:
        shutil.rmtree(w)                                                 # our own files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("build", "vocab", "run"))
    ap.add_argument("--work", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--model", choices=SIX + SECOND + SIBLINGS_DA12)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--formats", default=",".join(FORMATS), help="comma-separated subset of FORMATS (e.g. Q4_K_M for D-A12)")
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--groups", type=int, default=1, help="run the formats in N passes, to need less memory")
    ap.add_argument("--cublas-compute", choices=("auto", "f32"), default="auto", help="arithmetic of the f16 products on CUDA; f32 when a model overflows fp16")
    ap.add_argument("--gpus", default="0", help="cards that llama.cpp may see; with two it splits the layers between them")
    ap.add_argument("--model-dir", help="slug of an attached Kaggle dataset with the weights, instead of the Hub")
    ap.add_argument("--second", action="store_true", help="vocab: the six models of D-A9 instead of those of D-A7")
    ap.add_argument("--da12", action="store_true", help="vocab: the six sibling models of D-A12")
    ap.add_argument("--smoke-text", action="store_true", help="run on two synthetic non-NTREX windows instead of corpus ids")
    ap.add_argument("--max-windows", type=int, default=0)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    {"build": build, "vocab": vocab, "run": run}[a.what](a)
