"""Score parallel windows of one model under several KV schemes and record what was run.

    python -m tenzo.kv.cli --model Qwen/Qwen2.5-0.5B --name qwen2.5-0.5b --schemes fp,S3+s4r32 --out out/qwen0.5 \
        --ids en=flores_qwen_en.ids --ids uk=flores_qwen_uk.ids --check

Instead of --ids, --texts windows.json --langs en,uk tokenizes on the spot with the model's tokenizer.json
(BOS = config.bos_token_id, or --bos); --texts-meta checks the texts against committed sha256 prefixes.
Writes <out>/<scheme>_<lang>.txt and <out>/meta.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

import torch

from .data import encode_parallel_windows, file_sha256, read_ids, write_ids
from .runners import BASE_SCHEMES, HFRunner
from .scoring import score_windows


def package_commit() -> str | None:
    root = pathlib.Path(__file__).resolve().parents[3]
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "python"], check=True,
                               capture_output=True, text=True)
        return head.stdout.strip() + ("+uncommitted" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def model_file(model: str, name: str, revision: str | None) -> str:
    if pathlib.Path(model).is_dir():
        return str(pathlib.Path(model) / name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model, name, revision=revision)


def main_llamacpp(a) -> int:
    from .llamacpp import LlamaCppRunner

    assert a.gguf and a.ids and not a.texts, "--engine llamacpp needs --gguf and --ids LANG=FILE (tokenize beforehand)"
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or pathlib.Path(a.gguf).stem.lower()
    runner = LlamaCppRunner(a.gguf, binary=a.llamacpp_bin, threads=a.threads, n_gpu_layers=a.n_gpu_layers, wtype=a.wtype,
                            backend=a.backend, name=name)
    ids_paths = {item.split("=", 1)[0]: pathlib.Path(item.split("=", 1)[1]) for item in a.ids}
    wins = {lang: read_ids(p) for lang, p in ids_paths.items()}
    schemes = [x.strip() for x in a.schemes.split(",") if x.strip()]
    score_windows(runner, ids_paths, schemes, out, model_name=name, chunk=max(a.chunk, 32), max_windows=a.max_windows,
                  fresh=a.fresh, log=lambda s: print(s, flush=True))
    meta = dict(name=name, schemes=schemes, commit=package_commit(), info=runner.info(),
                ids={lang: dict(file=p.name, sha256=file_sha256(p), windows=len(wins[lang]),
                                scored_tokens=sum(len(x) - 1 for x in wins[lang])) for lang, p in ids_paths.items()},
                max_windows=a.max_windows, elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = pathlib.Path(a.gguf).name
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[tenzo.kv] done {name} (llamacpp) in {meta['elapsed_s']}s", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="hf", choices=["hf", "llamacpp"],
                    help="hf: fake-quantization simulator; llamacpp: the real KV cache types of llama.cpp (--gguf, schemes fp,lcpp:K:V)")
    ap.add_argument("--gguf", default=None, help="with --engine llamacpp: the GGUF file (then --model is not needed)")
    ap.add_argument("--llamacpp-bin", default=None, help="with --engine llamacpp: path of llamacpp_score (default: $LLAMACPP_SCORE)")
    ap.add_argument("--wtype", default="", help="with --engine llamacpp: weight type label written into the headers, e.g. Q8_0")
    ap.add_argument("--backend", default="cpu", help="with --engine llamacpp: label cpu|cuda")
    ap.add_argument("--n-gpu-layers", type=int, default=0, help="with --engine llamacpp")
    ap.add_argument("--model", default=None, help="Hugging Face id or local directory")
    ap.add_argument("--name", default="", help="model name written into score headers")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "legacy", "legacy32", "fp32"])
    ap.add_argument("--device-map", default=None, help="e.g. auto, to split one model over several GPUs")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--schemes", required=True, help="comma separated; base is fp")
    ap.add_argument("--ids", action="append", default=[], metavar="LANG=FILE")
    ap.add_argument("--texts", default=None, help="JSON with parallel windows")
    ap.add_argument("--texts-meta", default=None)
    ap.add_argument("--bos", type=int, default=None, help="with --texts: BOS id if the config has none")
    ap.add_argument("--langs", default="en,uk", help="with --texts")
    ap.add_argument("--max-scored", type=int, default=0, help="with --texts: error if a window is longer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--check", action="store_true", help="parity checks on window 0 before scoring")
    ap.add_argument("--perturb-eps", type=float, default=0.0, help="numerical replicate: noise on the input embeddings")
    ap.add_argument("--perturb-seed", type=int, default=1)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    a = ap.parse_args(argv)
    if a.engine == "llamacpp":
        return main_llamacpp(a)
    assert a.model, "--model is required for --engine hf"

    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = a.name or pathlib.Path(a.model).name.lower()
    schemes = [s.strip() for s in a.schemes.split(",") if s.strip()]
    runner = HFRunner(a.model, device=a.device, dtype=a.dtype, threads=a.threads or None, device_map=a.device_map,
                      revision=a.revision, local_files_only=a.local_files_only)

    ids_paths: dict[str, pathlib.Path] = {}
    if a.texts:
        assert not a.ids, "give either --ids or --texts"
        langs = [x.strip() for x in a.langs.split(",") if x.strip()]
        bos = runner.config.bos_token_id if a.bos is None else a.bos
        assert bos is not None, "the config has no bos_token_id; pass --bos"
        seqs = encode_parallel_windows(a.texts, model_file(a.model, "tokenizer.json", a.revision), bos, langs=langs,
                                       meta_json=a.texts_meta, max_scored=a.max_scored or None)
        for lang, s in seqs.items():
            ids_paths[lang] = out / f"ids_{lang}.ids"
            write_ids(ids_paths[lang], s)
    else:
        for item in a.ids:
            lang, path = item.split("=", 1)
            ids_paths[lang] = pathlib.Path(path)
    assert ids_paths, "no windows given"
    wins = {lang: read_ids(p) for lang, p in ids_paths.items()}
    vocab = runner.lm_w.shape[0]
    assert max(max(map(max, w)) for w in wins.values()) < vocab, "token ids exceed the model vocabulary"

    meta = dict(name=name, schemes=schemes, commit=package_commit(), info=runner.info(), bos=sorted({s[0] for w in wins.values() for s in w}),
                ids={lang: dict(file=p.name, sha256=file_sha256(p), windows=len(wins[lang]),
                                scored_tokens=sum(len(s) - 1 for s in wins[lang])) for lang, p in ids_paths.items()},
                max_windows=a.max_windows)
    meta["info"]["model"] = meta["info"]["model"].replace(str(pathlib.Path.home()), "~")

    if a.check:
        pair = [wins[lang][0] for lang in list(wins)[:2]]
        # fp32 has no layer-major path, so for quantized schemes both sides would be the same code: base only there
        checked = ("fp",) if runner.regime == "fp32" else ("fp",) + tuple(s for s in schemes if s not in BASE_SCHEMES)
        meta["parity_max_abs_dlp"] = runner.check_parity(pair, checked, tol=1e-5 if runner.regime == "legacy" else 1e-4)
        if runner.regime == "fp32":
            meta["lm_head_vs_model_max_abs_dlp"] = runner.check_logits(pair[0])
        print("[tenzo.kv] checks", meta.get("parity_max_abs_dlp"), meta.get("lm_head_vs_model_max_abs_dlp"), flush=True)

    if a.perturb_eps:
        runner.perturb_embeddings(a.perturb_eps, a.perturb_seed)  # after the checks, which compare two forwards
        meta["perturbation"] = dict(eps=a.perturb_eps, seed=a.perturb_seed)

    score_windows(runner, ids_paths, schemes, out, model_name=name, chunk=a.chunk, max_windows=a.max_windows,
                  fresh=a.fresh, log=lambda s: print(s, flush=True))
    meta["elapsed_s"] = round(time.time() - t0, 1)
    if runner.device.type == "cuda":
        meta["peak_gpu_mem_gb"] = [round(torch.cuda.max_memory_allocated(i) / 1e9, 2)
                                   for i in range(torch.cuda.device_count())]
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[tenzo.kv] done {name} in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
