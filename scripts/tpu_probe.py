import json
import os
import platform
import subprocess
import sys


def out(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"ERROR: {e}"


def ver(name):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception as e:
        return f"NOT_FOUND: {e}"


info = {
    "python": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "nproc": out("nproc"),
    "free_g": out("free -g"),
    "lscpu": out("lscpu"),
    "pip_torch_xla": out(f"{sys.executable} -m pip show torch-xla torch_xla jax jaxlib 2>/dev/null"),
    "versions": {p: ver(p) for p in ("torch", "torch-xla", "torch_xla", "jax", "jaxlib", "transformers", "numpy", "libtpu", "libtpu-nightly")},
}

try:
    import torch
    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.cuda.is_available()
except Exception as e:
    info["torch_error"] = repr(e)

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    info["torch_xla"] = getattr(torch_xla, "__version__", "unknown")
    dev = xm.xla_device()
    info["torch_xla_device"] = str(dev)
    try:
        info["torch_xla_device_hw"] = xm.xla_device_hw(dev)
    except Exception as e:
        info["torch_xla_device_hw_error"] = repr(e)
    try:
        info["torch_xla_world_size"] = torch_xla.runtime.world_size()
    except Exception as e:
        info["torch_xla_world_size_error"] = repr(e)
    try:
        info["torch_xla_global_device_count"] = torch_xla.runtime.global_device_count()
    except Exception as e:
        info["torch_xla_global_device_count_error"] = repr(e)
    try:
        info["torch_xla_local_device_count"] = torch_xla.runtime.local_device_count()
    except Exception as e:
        info["torch_xla_local_device_count_error"] = repr(e)
    try:
        info["torch_xla_global_runtime_device_count"] = torch_xla.runtime.global_runtime_device_count()
    except Exception as e:
        info["torch_xla_global_runtime_device_count_error"] = repr(e)
    for fn in ("get_memory_info", "get_device_attributes"):
        try:
            info[f"xla_{fn}"] = str(getattr(xm, fn)(dev))
        except Exception as e:
            info[f"xla_{fn}_error"] = repr(e)
except Exception as e:
    info["torch_xla_error"] = repr(e)

try:
    import jax
    import jax.numpy as jnp
    jdevs = jax.devices()
    info["jax"] = jax.__version__
    info["jax_device_count"] = jax.device_count()
    info["jax_local_device_count"] = jax.local_device_count()
    info["jax_devices"] = [str(d) for d in jdevs]
    info["jax_device_kinds"] = [getattr(d, "device_kind", None) for d in jdevs]
    info["jax_local_devices"] = [str(d) for d in jax.local_devices()]
    stats = []
    for d in jax.local_devices():
        rec = {"device": str(d), "kind": getattr(d, "device_kind", None)}
        for attr in ("memory_stats", "memory_stats_", "runtime_memory_stats"):
            if hasattr(d, attr):
                try:
                    rec[attr] = getattr(d, attr)()
                except Exception as e:
                    rec[attr + "_error"] = repr(e)
        stats.append(rec)
    info["jax_memory_stats"] = stats
    try:
        x = jnp.ones((8, 8), dtype=jnp.float32)
        info["jax_matmul_sum"] = float(jnp.sum(x @ x))
    except Exception as e:
        info["jax_matmul_error"] = repr(e)
except Exception as e:
    info["jax_error"] = repr(e)

print(json.dumps(info, indent=2, default=str), flush=True)
with open("/kaggle/working/tpu_env.json", "w") as f:
    json.dump(info, f, indent=2, default=str)
