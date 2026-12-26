#!/usr/bin/env python3
"""Offline unit tests for notebooks/kaggle_da21.py and the four D-A21 Kaggle job configs.

CPU only; mocks huggingface_hub.snapshot_download and subprocess.run.
Run: python3 results/2026-12-25_ds/da21/test_kaggle_da21.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import types
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "notebooks/kaggle_da21.py"
JOBS = sorted((ROOT / "notebooks/kaggle_jobs").glob("bits_da21_*.json"))
MARKER = "CONFIG = None  # filled by scripts/kaggle_push.py"
ALLOW = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"]

CHECKS = []


def rec(name, cond, info=""):
    CHECKS.append((name, bool(cond), info))
    print(f"test {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
    return bool(cond)


class Done:
    def __init__(self, rc=0, out=""):
        self.returncode, self.stdout = rc, out


def run_template(config, gpus=("NVIDIA Tesla T4, 15360 MiB", "NVIDIA Tesla T4, 15360 MiB"), rc_by_cmd=None):
    """Execute the template in a temp OUT/SRC with mocked subprocess + snapshot_download."""
    config = dict(config)
    config.setdefault("commit", "deadbeef")
    config.setdefault("transformers", "5.14.1")
    td = pathlib.Path(tempfile.mkdtemp(prefix="kaggle_da21_test_"))
    out, src = td / "working", td / "tenzo"
    out.mkdir(); src.mkdir()
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count(MARKER) == 1
    text = text.replace(MARKER, "CONFIG = " + repr(config))
    old_line = 'REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", "/tmp/tenzo", "/kaggle/working"'
    assert old_line in text
    text = text.replace(old_line, f'REPO, SRC, OUT = "https://github.com/catdlia/tenzo.git", {str(src)!r}, {str(out)!r}')

    dl_calls = []
    mod = types.ModuleType("huggingface_hub")

    def snapshot_download(**kw):
        dl_calls.append(kw)
        d = pathlib.Path(kw.get("local_dir", "/tmp/model"))
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}")
        return str(d)
    mod.snapshot_download = snapshot_download

    calls = []
    rc_by_cmd = rc_by_cmd or {}

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        if kw.get("shell"):
            if isinstance(cmd, str) and cmd.startswith("nvidia-smi"):
                return Done(0, "\n".join(gpus) + "\n")
            if isinstance(cmd, str) and cmd.startswith("df "):
                return Done(0, "/dev/sda 100G 1G 99G 1% /tmp\n")
            if isinstance(cmd, str) and "import torch, transformers, numpy" in cmd:
                return Done(0, "2.8.0 5.14.1 2.0.0\n")
            rc = 0
            for key, val in rc_by_cmd.items():
                if key in cmd:
                    rc = val
            fh = kw.get("stdout")
            if fh is not None and hasattr(fh, "write"):
                fh.write(f"mock output for {cmd}\n")
            return Done(rc, "")
        # git clone / checkout / pip install
        assert kw.get("check") is True, cmd
        return Done(0, "")

    old_hf = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = mod
    ns = {"__name__": "__main__", "__file__": str(TEMPLATE)}
    try:
        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            try:
                exec(compile(text, str(TEMPLATE), "exec"), ns)
                code = 0
            except SystemExit as e:
                code = e.code
    finally:
        if old_hf is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = old_hf
    meta = None
    mp = out / "kernel_meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    return dict(code=code, dl=dl_calls, calls=calls, meta=meta, out=out, src=src)


def test_template():
    base = dict(need_gpus=2, commit="deadbeef", transformers="5.14.1", repo="org/model", revision="abc123",
                commands=["python3 scripts/bits_da21.py measure --model-dir /tmp/model --run-name x --out /kaggle/working/out/x --device cuda --split --rows 5 --extra \"\""])
    r = run_template(base)
    rec("exit_zero", r["code"] == 0, r["code"])
    dl = r["dl"]
    rec("snapshot_called_once", len(dl) == 1, dl)
    if dl:
        kw = dl[0]
        rec("snapshot_repo", kw.get("repo_id") == "org/model", kw.get("repo_id"))
        rec("snapshot_revision", kw.get("revision") == "abc123", kw.get("revision"))
        rec("snapshot_local_dir", kw.get("local_dir") == "/tmp/model", kw.get("local_dir"))
        rec("snapshot_allow_patterns", kw.get("allow_patterns") == ALLOW, kw.get("allow_patterns"))
    # template ran the command with cwd=SRC and PYTHONPATH
    cmd_calls = [(c, kw) for c, kw in r["calls"] if isinstance(c, str) and "bits_da21.py measure" in c]
    rec("command_ran_once", len(cmd_calls) == 1, len(cmd_calls))
    if cmd_calls:
        c, kw = cmd_calls[0]
        rec("command_model_dir", "--model-dir /tmp/model" in c, c)
        env = kw.get("env", {})
        rec("command_env", str(r["src"]) in env.get("PYTHONPATH", "") and
            env.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True", "PYTHONPATH ok")
        rec("command_cwd", kw.get("cwd") == str(r["src"]), kw.get("cwd"))
    meta = r["meta"]
    rec("kernel_meta_written", meta is not None and meta["config"]["repo"] == "org/model" and
        meta["results"][0]["exit"] == 0, meta and meta.get("results"))
    # nonzero command exit -> process exit 1
    r2 = run_template(base, rc_by_cmd={"bits_da21.py measure": 3})
    rec("nonzero_command_exit_1", r2["code"] == 1, r2["code"])
    rec("nonzero_command_meta", r2["meta"]["results"][0]["exit"] == 3, r2["meta"]["results"])
    # too few GPUs -> assertion
    failed = False
    try:
        run_template(base, gpus=("NVIDIA Tesla T4, 15360 MiB",))
    except AssertionError:
        failed = True
    rec("need_gpus_assertion", failed)
    # no repo -> no download
    cfg = dict(base); cfg.pop("repo"); cfg.pop("revision")
    r3 = run_template(cfg)
    rec("no_repo_no_download", r3["code"] == 0 and r3["dl"] == [], r3["dl"])
    # zero commands -> exit 0
    r4 = run_template(dict(base, commands=[]))
    rec("empty_commands_ok", r4["code"] == 0 and r4["meta"]["results"] == [], r4["meta"])


def test_job_configs():
    rec("four_job_configs", len(JOBS) == 4, [p.name for p in JOBS])
    expected = {
        "bits_da21_qwen38b.json": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", "qwen3-8b"),
        "bits_da21_qwen38b_de.json": ("lightonai/Qwen3-8B-DE", "fe14e4e54a5ad6dafbbbaed05b8ec4418097af6f", "qwen3-8b-de"),
        "bits_da21_qwen38b_fr.json": ("lightonai/Qwen3-8B-FR", "a53d601e18842b62bd43b3718cf3900ba2d7bbf6", "qwen3-8b-fr"),
        "bits_da21_probe_qwen38b.json": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", None),
    }
    rec("job_names", sorted(p.name for p in JOBS) == sorted(expected), [p.name for p in JOBS])
    for p in JOBS:
        spec = json.loads(p.read_text(encoding="utf-8"))
        cfg = spec["config"]
        rec(f"{p.name}_template", spec.get("template") == "notebooks/kaggle_da21.py", spec.get("template"))
        if p.name in expected:
            repo, rev, run = expected[p.name]
            rec(f"{p.name}_pinned", cfg.get("repo") == repo and cfg.get("revision") == rev, (cfg.get("repo"), cfg.get("revision")))
            cmds = cfg.get("commands", [])
            if run is None:
                rec(f"{p.name}_probe_cmds", len(cmds) == 2 and all("memory-probe --model-dir /tmp/model" in c and "--split" in c for c in cmds)
                    and "memory-probe --model-dir /tmp/model --device cuda --split --rows 2" in cmds[0]
                    and "memory-probe --model-dir /tmp/model --device cuda --split --rows 5" in cmds[1], cmds)
            else:
                cmd = cmds[0] if len(cmds) == 1 else ""
                rec(f"{p.name}_measure_cmd", len(cmds) == 1 and f"--run-name {run}" in cmd
                    and f"--out /kaggle/working/out/{run}" in cmd and "--device cuda --split --rows 5" in cmd
                    and "--extra" not in cmd, cmds)
        rec(f"{p.name}_model_dir", bool(cfg.get("commands")) and all("--model-dir /tmp/model" in c for c in cfg["commands"]),
            cfg.get("commands"))
        r = run_template(cfg)
        ok = r["code"] == 0 and len(r["dl"]) == 1 and r["dl"][0]["repo_id"] == cfg["repo"] and \
            r["dl"][0]["revision"] == cfg["revision"] and r["dl"][0]["allow_patterns"] == ALLOW and \
            r["dl"][0]["local_dir"] == "/tmp/model"
        rec(f"{p.name}_mock_run", ok, r["dl"])


def test_da21_measure_peak_target():
    sys.path.insert(0, str(ROOT / "scripts"))
    import bits_da21 as D21
    import bits_da16 as D16
    from types import SimpleNamespace
    tgt = D21.longest_qwen_wmt()
    rec("longest_qwen_wmt_ell", tgt[0] == "ell" and tgt[1] == 5 and tgt[2] == 1614, tgt)
    cap = {}
    orig = D16.measure_model
    def fake_measure(*args, **kwargs):
        cap.update(kwargs)
        return {"ok": True}
    try:
        D16.measure_model = fake_measure
        D21.measure_cmd(SimpleNamespace(corpora="ntrex:eng,deu,fra,pol,ces,bul,tur,ell,ukr",
                                        schemes="u16", model_dir="/tmp/model", out="/tmp/out", run_name="qwen3-8b",
                                        device="cuda", threads=0, eager_windows=0, rot_pre=0, rot_seed=0,
                                        ids_group="qwen_nobos", rows=5, split=True))
    finally:
        D16.measure_model = orig
    rec("measure_peak_target_wmt24pp", cap.get("peak_target") == ("wmt24pp", "ell", 5), cap.get("peak_target"))
    rec("measure_split_rows_legacy32", cap.get("split") is True and cap.get("rows") == 5 and cap.get("regime") == "legacy32",
        {k: cap.get(k) for k in ("split", "rows", "regime")})


def main():
    test_template()
    test_job_configs()
    test_da21_measure_peak_target()
    ok = all(c[1] for c in CHECKS)
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in CHECKS)}/{len(CHECKS)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
