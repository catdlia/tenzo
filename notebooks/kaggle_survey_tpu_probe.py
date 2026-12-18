# Block 6 TPU Feasibility Probe on Kaggle (<= 1 TPU-hour, 0 GPU-hours).
# Checks:
#  1) Available Kaggle TPU device, XLA/JAX/torch_xla/vLLM environment & disk/RAM;
#  2) vLLM on TPU with quantized KV cache (fp8 / int8 / auto) and per-token prompt_logprobs on Qwen/Qwen2.5-0.5B;
#  3) tenzo.kv HFRunner (fp32) via torch_xla on tiny Llama & Qwen2 models from python/tests/test_hf_runner_tiny.py.
CONFIG = None  # filled by scripts/kaggle_push.py

import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

REPO = "https://github.com/catdlia/tenzo.git"
SRC = "/tmp/tenzo"
OUT = "/kaggle/working"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def run_out(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


res = {
    "env": {k: v for k, v in os.environ.items() if any(x in k for x in ("TPU", "PJRT", "XLA", "KAGGLE"))},
    "python": sys.version,
    "cpu": run_out("sh", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)'"),
    "ram": run_out("sh", "-c", "free -g | sed -n 2p"),
    "disk": run_out("sh", "-c", "df -h /tmp /kaggle/working"),
    "packages": {},
    "vllm_tpu": {},
    "tenzo_kv_xla": {},
}

for pkg in ("torch", "torch_xla", "jax", "jaxlib", "transformers", "vllm", "tpu_commons", "vllm_tpu"):
    spec = importlib.util.find_spec(pkg)
    if spec is not None:
        try:
            mod = __import__(pkg)
            res["packages"][pkg] = getattr(mod, "__version__", "installed(no __version__)")
        except Exception as e:
            res["packages"][pkg] = f"import_err: {e}"
    else:
        res["packages"][pkg] = None

say("ENV:", res["env"])
say("PACKAGES:", res["packages"])

# 1. JAX / XLA device discovery
try:
    import jax
    devs = [str(d) for d in jax.devices()]
    res["jax_devices"] = devs
    say("jax.devices:", devs)
except Exception as e:
    res["jax_devices_error"] = str(e)

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    xdev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    res["torch_xla_device"] = str(xdev)
    say("torch_xla device:", xdev)
except Exception as e:
    res["torch_xla_error"] = str(e)

# 2. vLLM on TPU check
try:
    if res["packages"].get("vllm") is None:
        say("vllm not preinstalled; probing pip dry-run / availability")
        # Try quick check of pip index without spending >3 min compiling
        p = subprocess.run([sys.executable, "-m", "pip", "index", "versions", "vllm"], capture_output=True, text=True, timeout=60)
        res["vllm_tpu"]["installed"] = False
        res["vllm_tpu"]["pip_index_rc"] = p.returncode
        res["vllm_tpu"]["pip_index_head"] = (p.stdout + p.stderr)[:600]
        # Attempt lightweight install ONLY if vllm-tpu or wheel exists fast (timeout 300s)
        say("attempting pip install -q vllm (timeout 300s) to check TPU support...")
        pi = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=True, text=True, timeout=300)
        res["vllm_tpu"]["pip_install_rc"] = pi.returncode
        res["vllm_tpu"]["pip_install_tail"] = (pi.stdout + pi.stderr)[-1200:]
    else:
        res["vllm_tpu"]["installed"] = True

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    res["vllm_tpu"]["version"] = getattr(vllm, "__version__", "unknown")
    for kv_dtype in ("fp8", "int8", "auto"):
        attempt = {}
        try:
            t1 = time.time()
            llm = LLM(model="Qwen/Qwen2.5-0.5B", kv_cache_dtype=kv_dtype, max_model_len=512, enforce_eager=False)
            sp = SamplingParams(max_tokens=1, prompt_logprobs=1)
            outs = llm.generate([TokensPrompt(prompt_token_ids=[151643, 9707, 198, 220])], sp)
            plp = outs[0].prompt_logprobs
            attempt = dict(ok=True, elapsed_s=round(time.time() - t1, 1), n_prompt_logprobs=len(plp) if plp else 0,
                           sample=str(plp[:3]) if plp else None)
            del llm
        except Exception as e:
            attempt = dict(ok=False, error=str(e)[-1000:], trace=traceback.format_exc()[-1000:])
        res["vllm_tpu"][f"kv_{kv_dtype}"] = attempt
        say(f"vllm kv={kv_dtype}:", attempt.get("ok"), attempt.get("error", "")[:200])
except Exception as e:
    res["vllm_tpu"]["fatal"] = str(e)
    res["vllm_tpu"]["trace"] = traceback.format_exc()[-1500:]
    say("vllm check failed:", e)

# 3. tenzo.kv HFRunner (fp32) via torch_xla on tiny model from test_hf_runner_tiny.py
try:
    subprocess.run(["git", "clone", "-q", REPO, SRC], check=True)
    subprocess.run(["git", "-C", SRC, "checkout", "-q", CONFIG["commit"]], check=True)
    sys.path.insert(0, f"{SRC}/python")
    import tempfile
    import torch
    import torch_xla.core.xla_model as xm
    import transformers
    from tenzo.kv import HFRunner

    SIZES = dict(vocab_size=200, hidden_size=128, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    gen = torch.Generator().manual_seed(1)
    seqs = [[1] + torch.randint(3, 200, (n,), generator=gen).tolist() for n in (47, 70)]

    with tempfile.TemporaryDirectory() as tmp:
        for arch_name, cfg_cls, mdl_cls in (
            ("llama", transformers.LlamaConfig, transformers.LlamaForCausalLM),
            ("qwen2", transformers.Qwen2Config, transformers.Qwen2ForCausalLM),
        ):
            d = os.path.join(tmp, arch_name)
            torch.manual_seed(0)
            mdl_cls(cfg_cls(**SIZES)).save_pretrained(d)

            cpu_r = HFRunner(d, device="cpu", dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
            cpu_scores = {}
            for sch in ("fp", "S3+s4r8", "tenzo_int8"):
                cpu_r.set_scheme(sch)
                cpu_scores[sch] = cpu_r.score_seqs(seqs)

            import torch_xla
            xdev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            t_xla = time.time()
            xla_r = HFRunner(d, device=xdev, dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
            xla_scores = {}
            scheme_timings = {}
            for sch in ("fp", "S3+s4r8", "tenzo_int8"):
                ts = time.time()
                xla_r.set_scheme(sch)
                xla_scores[sch] = xla_r.score_seqs(seqs)
                if hasattr(torch_xla, "sync"):
                    torch_xla.sync()
                else:
                    xm.mark_step()
                scheme_timings[sch] = round(time.time() - ts, 2)
            diffs = {
                sch: max(abs(a - b) for x, y in zip(cpu_scores[sch], xla_scores[sch]) for a, b in zip(x, y))
                for sch in ("fp", "S3+s4r8", "tenzo_int8")
            }
            res["tenzo_kv_xla"][arch_name] = dict(
                ok=True,
                total_s=round(time.time() - t_xla, 2),
                scheme_timings_s=scheme_timings,
                max_abs_dlp_vs_cpu=diffs,
            )
            say("tenzo_kv_xla", arch_name, "diffs:", diffs, "timings:", scheme_timings)
except Exception as e:
    res["tenzo_kv_xla"]["error"] = str(e)
    res["tenzo_kv_xla"]["trace"] = traceback.format_exc()[-2000:]
    say("tenzo_kv_xla failed:", e)

res["elapsed_s"] = round(time.time() - T0, 1)
with open(f"{OUT}/tpu_probe_result.json", "w") as f:
    json.dump(res, f, indent=1)
say("DONE in", res["elapsed_s"], "s")
