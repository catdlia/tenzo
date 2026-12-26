#!/usr/bin/env python3
"""Offline unit tests for notebooks/kaggle_da20.py and krikri_vocab_check fallback.

CPU only; mocks huggingface_hub.snapshot_download, subprocess.run and urllib.request.urlopen.
Run: python3 results/2026-12-25_ds/da20/test_kaggle_da20.py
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
TEMPLATE = ROOT / "notebooks/kaggle_da20.py"
JOBS = sorted((ROOT / "notebooks/kaggle_jobs").glob("bits_da20_*.json"))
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
    td = pathlib.Path(tempfile.mkdtemp(prefix="kaggle_da20_test_"))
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
                commands=["python3 scripts/bits_da20.py measure --model-dir /tmp/model --run-name x --out /kaggle/working/out/x --device cuda --split --rows 5 --extra \"\""])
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
    cmd_calls = [(c, kw) for c, kw in r["calls"] if isinstance(c, str) and "bits_da20.py measure" in c]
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
    r2 = run_template(base, rc_by_cmd={"bits_da20.py measure": 3})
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
    for p in JOBS:
        spec = json.loads(p.read_text(encoding="utf-8"))
        cfg = spec["config"]
        rec(f"{p.name}_template", spec.get("template") == "notebooks/kaggle_da20.py", spec.get("template"))
        rec(f"{p.name}_pinned", bool(cfg.get("repo")) and bool(cfg.get("revision")), (cfg.get("repo"), cfg.get("revision")))
        rec(f"{p.name}_model_dir", bool(cfg.get("commands")) and all("--model-dir /tmp/model" in c for c in cfg["commands"]),
            cfg.get("commands"))
        r = run_template(cfg)
        ok = r["code"] == 0 and len(r["dl"]) == 1 and r["dl"][0]["repo_id"] == cfg["repo"] and \
            r["dl"][0]["revision"] == cfg["revision"] and r["dl"][0]["allow_patterns"] == ALLOW and \
            r["dl"][0]["local_dir"] == "/tmp/model"
        rec(f"{p.name}_mock_run", ok, r["dl"])


def test_krikri_fallback():
    sys.path.insert(0, str(ROOT / "scripts"))
    import bits_da20 as D20
    llama_local = pathlib.Path.home() / "tenzo-refs/hf-e13/unsloth__Meta-Llama-3.1-8B/tokenizer.json"
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        local = td / "local.json"; cache = td / "cache.json"
        with mock.patch.object(D20, "LLAMA_TOK_LOCAL", local), \
                mock.patch.object(D20, "LLAMA_TOK_CACHE", cache), \
                mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network allowed")):
            # offline, explicit path wins
            explicit = td / "explicit.json"; explicit.write_bytes(b"explicit")
            rec("offline_explicit_path", D20._llama_tokenizer_path(explicit) == explicit)
            # offline, local path exists, no network
            local.write_bytes(b"local")
            rec("offline_local_no_network", D20._llama_tokenizer_path() == local)
            # offline, only cache exists, no network
            local.unlink(); cache.write_bytes(b"cache")
            rec("offline_cache_no_network", D20._llama_tokenizer_path() == cache)
        # online fallback: both absent -> downloads and writes cache
        local.unlink(missing_ok=True); cache.unlink(missing_ok=True)
        urls = []

        class Resp:
            def read(self):
                return b"downloaded-tokenizer"

        def fake_urlopen(url, timeout=None):
            urls.append((url, timeout))
            return Resp()
        with mock.patch.object(D20, "LLAMA_TOK_LOCAL", local), \
                mock.patch.object(D20, "LLAMA_TOK_CACHE", cache), \
                mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            p = D20._llama_tokenizer_path()
            rec("online_download_fallback", p == cache and cache.read_bytes() == b"downloaded-tokenizer" and
                len(urls) == 1 and urls[0][0] == D20.LLAMA_TOK_URL and urls[0][1] == 120, urls)
        # krikri_vocab_check: missing krikri tokenizer -> clean ok=False
        md = td / "krikri"; md.mkdir()
        chk = D20.krikri_vocab_check(md)
        rec("missing_krikri_tokenizer", chk.get("ok") is False and "missing" in chk.get("error", ""), chk)
        # krikri_vocab_check: tokenizer present but llama tokenizer unreachable offline -> ok=False
        (md / "tokenizer.json").write_bytes(b"{}")
        local.unlink(missing_ok=True); cache.unlink(missing_ok=True)
        with mock.patch.object(D20, "LLAMA_TOK_LOCAL", local), \
                mock.patch.object(D20, "LLAMA_TOK_CACHE", cache), \
                mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            chk = D20.krikri_vocab_check(md)
            rec("vocab_check_offline_error", chk.get("ok") is False and "offline" in chk.get("error", ""), chk)
        # real tokenizers if available in environment: offline local fallback passes
        krikri_real = pathlib.Path("/tmp/opencode/krikri-tokenizer.json")
        if krikri_real.exists() and llama_local.exists():
            md2 = td / "krikri_real"; md2.mkdir()
            (md2 / "tokenizer.json").write_bytes(krikri_real.read_bytes())
            with mock.patch.object(D20, "LLAMA_TOK_LOCAL", llama_local), \
                    mock.patch.object(D20, "LLAMA_TOK_CACHE", cache), \
                    mock.patch("urllib.request.urlopen", side_effect=AssertionError("no network allowed")):
                chk = D20.krikri_vocab_check(md2)
            rec("vocab_check_real_offline_ok", chk.get("ok") is True and chk.get("n_tokens") == 128256, chk)
        else:
            rec("vocab_check_real_offline_ok", True, "skipped: real tokenizers not present")


def main():
    test_template()
    test_job_configs()
    test_krikri_fallback()
    ok = all(c[1] for c in CHECKS)
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in CHECKS)}/{len(CHECKS)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
