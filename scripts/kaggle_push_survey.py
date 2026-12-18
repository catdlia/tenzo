#!/usr/bin/env python3
"""Push a survey kernel to Kaggle (GPU T4 x2, TPU v5e-8, or CPU, private, internet on).

    python scripts/kaggle_push_survey.py notebooks/kaggle_jobs/survey_core1.json --dir /tmp/kaggle_push/core1 [--no-push]

The commit that the kernel checks out is the current HEAD; it must already be on origin.
"""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OWNER = "catdlia"
DATASET = f"{OWNER}/tenzo-realkv-texts"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", help="JSON job spec")
    ap.add_argument("--dir", required=True, help="working directory for the kernel files (outside the repository)")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    spec = json.loads(pathlib.Path(a.jobs).read_text(encoding="utf-8"))
    gpu = bool(spec.get("gpu", True))
    tpu = bool(spec.get("tpu", False))
    assert not (gpu and tpu), "Cannot enable both gpu and tpu"

    commit = git("rev-parse", "HEAD")
    assert git("branch", "-r", "--contains", commit), f"{commit} is not on origin; push first"
    config = dict(
        commit=commit,
        transformers="5.14.1",
        jobs=spec.get("jobs", []),
        parallel=spec.get("parallel", True),
        hf_secret=False,  # never use HF secrets on Kaggle
        **spec.get("config", {}),
    )

    template_path = ROOT / spec.get("template", "notebooks/kaggle_survey_run.py")
    template = template_path.read_text(encoding="utf-8")
    marker = "CONFIG = None  # filled by scripts/kaggle_push.py"
    assert template.count(marker) == 1, f"Marker not found in {template_path}"
    out = pathlib.Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "kaggle_kv_eval.py").write_text(
        template.replace(marker, f"CONFIG = __import__('json').loads({json.dumps(json.dumps(config))})"),
        encoding="utf-8",
    )
    meta = dict(
        id=f"{OWNER}/{spec['slug']}",
        title=spec["slug"],
        code_file="kaggle_kv_eval.py",
        language="python",
        kernel_type="script",
        is_private="true",
        enable_gpu="true" if gpu else "false",
        enable_tpu="true" if tpu else "false",
        enable_internet="true",
        dataset_sources=spec.get("dataset_sources", [DATASET]),
        competition_sources=[],
        kernel_sources=spec.get("kernel_sources", []),
        model_sources=[],
    )
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    elif tpu:
        meta["machine_shape"] = spec.get("machine_shape", "TpuV5E8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print("kernel", meta["id"], "commit", commit, "gpu" if gpu else ("tpu" if tpu else "cpu"))
    if a.no_push:
        return 0
    cmd = ["kaggle", "kernels", "push", "-p", str(out), "-t", str(spec["timeout_s"])]
    if gpu:
        cmd += ["--accelerator", "NvidiaTeslaT4"]
    elif tpu:
        cmd += ["--accelerator", spec.get("machine_shape", "TpuV5E8")]
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
