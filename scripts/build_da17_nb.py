#!/usr/bin/env python3
"""Build and validate notebooks/da17.ipynb: one self-contained Colab notebook for all four D-A17 pairs."""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/da17.ipynb"
TENZO_COMMIT = "00ad1fe7d78e7e5bb09acdbf944b1f5dec0e84f3"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
REPO_URL = "https://github.com/catdlia/tenzo.git"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
OLD_WORD = "\u0432\u043b\u0430\u0441\u043d\u0438\u043a"  # escaped: script must not contain the literal

MARKDOWN = """# Переклад текстів стисненими моделями

Один простий блокнот для перекладу текстів стисненими моделями (для наукової статті) на Google Colab.

1. **Файл → Зберегти копію на Диску** (працюйте у своїй копії).
2. **Середовище виконання → Змінити тип середовища виконання → A100 GPU → Зберегти**. Потрібна саме **A100**: на **L4** ця пара не запускається (якщо Colab зараз не дає A100, зачекайте й спробуйте пізніше).
3. **Середовище виконання → Виконати все** і дозволити доступ до Google Диска.
4. Надіслати підсумковий `.zip` Іллі (він завантажиться сам і збережеться на Диску в папці `tenzo_da17`).

Обірвалось — знову **A100** і "Виконати все", продовжиться саме.

Орієнтовний час: ≈ 8 год на A100 (можна за кілька разів); папка `tenzo_da17` на Диску.
"""

CELL1 = r'''#@title Підготовка
import os, time
SESSION_START_MONOTONIC = time.monotonic()
import hashlib, json, pathlib, re, shutil, subprocess, sys, tempfile, traceback, uuid, zipfile
from datetime import datetime, timezone

SMOKE = os.environ.get("DA17_SMOKE_MODE") == "1"
ABORT_RUN = False
SESSION_PAUSED = False
COMMON_ZIP_VERIFIED = False
SESSION_ID = uuid.uuid4().hex[:12]
SESSION_STARTED_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

TENZO_COMMIT = "__TENZO_COMMIT__"
REPO_URL = "__REPO_URL__"
FLORES_URL = "__FLORES_URL__"
FLORES_SHA256 = "__FLORES_SHA256__"
UNITS_PER_HOUR = 9.59
TOTAL_UNITS_CAP = 500.0
CHECKPOINT_EVERY = 32
BATCH_LADDER = (24, 16, 12, 8, 6, 4, 2, 1)
BATCH_GATE_MODE = "harm_equivalence"
os.environ["DA17_BATCH_GATE_MODE"] = BATCH_GATE_MODE
MAX_NEW_TOKENS = 256
REGIME = "legacy32"
SCHEMES = "fp,u16,u8"
PROMPT_EXAMPLES = 5

pair_order = ["9b"]
pair_specs = {
    "7b": {
        "order": 1, "estimate_hours": 6.2, "estimate_units": 59, "plan_watchdog_units": 118,
        "probe_model": "mistral-7b", "probe_langs": ["deu", "pol"], "pair_langs": ["pol", "deu"],
        "models": {"bielik-7b": "pol", "leolm-7b": "deu"},
        "batch_l4": 12, "batch_40gb": 12, "batch_80gb": 24,
    },
    "9b": {
        "order": 2, "estimate_hours": 8.0, "estimate_units": 77, "plan_watchdog_units": 154,
        "probe_model": "gemma-2-9b-it", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"},
        "batch_l4": None, "batch_40gb": 4, "batch_80gb": 8,
    },
    "llama2": {
        "order": 3, "estimate_hours": 7.8, "estimate_units": 75, "plan_watchdog_units": 150,
        "probe_model": "llama-2-7b", "probe_langs": ["pol", "deu"], "pair_langs": ["pol", "deu"],
        "models": {"qra-7b": "pol", "leolm-llama2-7b": "deu"},
        "batch_l4": 6, "batch_40gb": 8, "batch_80gb": 16,
    },
    "4b": {
        "order": 4, "estimate_hours": 4.0, "estimate_units": 38, "plan_watchdog_units": 76,
        "probe_model": "gemma-3-4b-pt", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-4b": "ukr", "bggpt-4b": "bul"},
        "batch_l4": 6, "batch_40gb": 8, "batch_80gb": 16,
    },
}
pair_titles = {
    "7b": "польська / німецька",
    "9b": "українська / болгарська",
    "4b": "українська / болгарська",
    "llama2": "польська / німецька",
}
MODEL_REPOS = {
    "gemma-3-4b-pt": "unsloth/gemma-3-4b-pt",
    "gemma-2-9b-it": "unsloth/gemma-2-9b-it",
    "mamaylm-9b": "INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1",
    "bggpt-9b": "INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0",
    "mamaylm-4b": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "bggpt-4b": "INSAIT-Institute/BgGPT-Gemma-3-4B-IT",
    "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "bielik-7b": "speakleash/Bielik-7B-v0.1",
    "leolm-7b": "LeoLM/leo-mistral-hessianai-7b",
    "llama-2-7b": "NousResearch/Llama-2-7b-hf",
    "qra-7b": "OPI-PG/Qra-7b",
    "leolm-llama2-7b": "LeoLM/leo-hessianai-7b",
}
TERMINAL_STATUSES = {"completed", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog",
                     "skipped_total_cap", "failed_gate"}

DRIVE_ROOT = None
LOG_DIR = None
REPO_DIR = None
FLORES_DIR = None
FLORES_TAR = None
GPU_NAME = ""
TOTAL_VRAM_GB = 0.0
GPU_COUNT = 0
GPU_KIND = ""
PACKAGE_INFO = {}
PACKAGE_ID = ""
run_state = {}
_PAIR_TIMERS = {}
_FIRST_PAIR_DONE = {}

def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _box(msg):
    line = "=" * 74
    print("\n" + line + "\n" + msg + "\n" + line + "\n", flush=True)

def _log(name, msg):
    try:
        if LOG_DIR is not None:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / name, "a", encoding="utf-8") as f:
                f.write(f"[{_utc()}] {msg}\n")
    except Exception:
        pass

def _atomic_write_text(path, text):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def _atomic_json(path, obj):
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")

def _load_json(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default

def _run_logged(cmd, log_name, cwd=None):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_DIR / log_name, "ab") as lf:
        lf.write((f"\n[{_utc()}] $ " + " ".join(str(x) for x in cmd) + "\n").encode("utf-8"))
        lf.flush()
        p = subprocess.run([str(x) for x in cmd], cwd=str(cwd) if cwd else None,
                           stdout=lf, stderr=subprocess.STDOUT, env=env)
    return int(p.returncode)

def _refresh_run_state():
    global run_state
    if not isinstance(run_state, dict) or not run_state:
        return run_state
    sessions = run_state.setdefault("sessions", [])
    if not isinstance(sessions, list):
        sessions = []
        run_state["sessions"] = sessions
    ent = next((s for s in sessions if s.get("id") == SESSION_ID), None)
    if ent is None:
        ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0,
               "rate_units_per_hour": UNITS_PER_HOUR, "gpu_name": GPU_NAME}
        sessions.append(ent)
    ent["started_utc"] = ent.get("started_utc") or SESSION_STARTED_UTC
    ent.setdefault("rate_units_per_hour", UNITS_PER_HOUR)
    ent.setdefault("gpu_name", GPU_NAME)
    ent["elapsed_s"] = max(0.0, time.monotonic() - SESSION_START_MONOTONIC)
    total = sum(float(s.get("elapsed_s", 0.0)) for s in sessions)
    total_units = sum(float(s.get("elapsed_s", 0.0)) / 3600.0 * float(s.get("rate_units_per_hour", 9.59)) for s in sessions)
    run_state["elapsed_seconds"] = total
    run_state["estimated_units"] = total_units
    run_state["accounting"] = "session_wall_time"
    return run_state

def _save_run_state():
    if DRIVE_ROOT is None or not isinstance(run_state, dict) or not run_state:
        return
    _refresh_run_state()
    _atomic_json(DRIVE_ROOT / "run_state.json", run_state)

_secret_patterns = {
    "hf_": re.compile(rb"hf_[A-Za-z0-9]{8,}"),
    "ghp_": re.compile(rb"ghp_[A-Za-z0-9]{8,}"),
    "github_pat_": re.compile(rb"github_pat_[A-Za-z0-9_]{10,}"),
    "AIza": re.compile(rb"AIza[0-9A-Za-z_-]{10,}"),
    "sk-": re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
}
_email_pattern = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

def _email_scope(rel):
    if rel == "outputs.jsonl" or rel.endswith("/outputs.jsonl"):
        return False
    if rel in ("manifest.json", "run_env.json", "watchdog_state.json", "run_state.json", "run_manifest.json"):
        return True
    if rel.startswith("logs/"):
        return True
    if rel.startswith("power_") and rel.endswith(".json"):
        return True
    if rel == "batch.json":
        return True
    return rel == "meta.json" or rel.endswith("/meta.json")

def _scan_leaks(files):
    leaks = []
    for rel, data in sorted(files.items()):
        for name, pat in _secret_patterns.items():
            if pat.search(data):
                leaks.append((rel, name))
        if _email_scope(rel) and _email_pattern.search(data):
            leaks.append((rel, "email"))
    return leaks

def _write_zip_atomic(zip_path, files, manifest_extra, manifest_name="manifest.json"):
    zip_path = pathlib.Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_files = {rel: hashlib.sha256(data).hexdigest() for rel, data in sorted(files.items())}
    manifest = dict(manifest_extra)
    manifest["files"] = manifest_files
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    scan_files = dict(files)
    scan_files[manifest_name] = manifest_bytes
    leaks = _scan_leaks(scan_files)
    if leaks:
        raise RuntimeError(f"LEAK_AUDIT_FAILED: {leaks}")
    tmp = zip_path.with_name(zip_path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as fz:
            with zipfile.ZipFile(fz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel in sorted(files):
                    zf.writestr(rel, files[rel])
                zf.writestr(manifest_name, manifest_bytes)
            fz.flush()
            os.fsync(fz.fileno())
        with zipfile.ZipFile(tmp, "r") as zf:
            if zf.testzip() is not None:
                raise RuntimeError("zip integrity check failed")
            got_manifest = zf.read(manifest_name)
            if got_manifest != manifest_bytes:
                raise RuntimeError("manifest roundtrip mismatch")
            names = set(zf.namelist())
            if not set(files).issubset(names):
                raise RuntimeError("zip missing files")
            m = json.loads(got_manifest.decode("utf-8"))
            for rel, sha in m.get("files", {}).items():
                if hashlib.sha256(zf.read(rel)).hexdigest() != sha:
                    raise RuntimeError(f"manifest hash mismatch: {rel}")
        os.replace(tmp, zip_path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
    disk_bytes = zip_path.read_bytes()
    with zipfile.ZipFile(zip_path, "r") as zf:
        if zf.testzip() is not None:
            raise RuntimeError("saved zip integrity check failed")
    return hashlib.sha256(manifest_bytes).hexdigest(), hashlib.sha256(disk_bytes).hexdigest()

def _pkgver(name):
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return "not installed"

def _run_env_dict(pair=None):
    return {
        "pair": pair, "smoke_mode": bool(SMOKE), "gpu_name": GPU_NAME,
        "gpu_kind": GPU_KIND, "units_per_hour": UNITS_PER_HOUR,
        "total_vram_gb": round(float(TOTAL_VRAM_GB), 3), "regime": REGIME,
        "code_commit": TENZO_COMMIT, "package_id": PACKAGE_ID,
        "batch_gate_mode": BATCH_GATE_MODE,
        "python": PACKAGE_INFO.get("python"), "torch": PACKAGE_INFO.get("torch"),
        "cuda": PACKAGE_INFO.get("cuda"), "transformers": PACKAGE_INFO.get("transformers"),
        "sacrebleu": PACKAGE_INFO.get("sacrebleu"), "numpy": PACKAGE_INFO.get("numpy"),
        "accounting": "session_wall_time",
    }

def _select_batch_size(pair, gpu_kind, total_vram_gb):
    spec = pair_specs[pair]
    if gpu_kind == "L4":
        b = spec.get("batch_l4")
        return int(b) if b is not None else None
    if gpu_kind == "A100":
        return int(spec["batch_80gb"] if float(total_vram_gb) >= 70.0 else spec["batch_40gb"])
    return int(spec["batch_40gb"])

def _hf_hub_cache_dir():
    if SMOKE:
        val = os.environ.get("DA17_SMOKE_HF_CACHE", "")
        return pathlib.Path(val).expanduser() if val else None
    if os.environ.get("HF_HUB_CACHE"):
        return pathlib.Path(os.environ["HF_HUB_CACHE"]).expanduser()
    return pathlib.Path(os.environ.get("HF_HOME", str(pathlib.Path.home() / ".cache/huggingface"))).expanduser() / "hub"

def _is_protected_path(path):
    try:
        p = pathlib.Path(path).resolve()
        roots = [pathlib.Path("/content/drive")]
        if DRIVE_ROOT is not None:
            roots.append(pathlib.Path(DRIVE_ROOT).resolve())
        for r in roots:
            try:
                p.relative_to(r)
                return True
            except ValueError:
                pass
        return False
    except Exception:
        return True

def _cache_targets(repo_id, cache_dir):
    if cache_dir is None:
        return []
    cache_dir = pathlib.Path(cache_dir)
    slug = str(repo_id).replace("/", "--")
    targets = []
    base = cache_dir / f"models--{slug}"
    if base.exists():
        targets.append(base)
    for p in cache_dir.glob(f"models--{slug}*.incomplete"):
        if p.exists():
            targets.append(p)
    lock = cache_dir / ".locks" / f"models--{slug}"
    if lock.exists():
        targets.append(lock)
    uniq = []
    for p in targets:
        if p not in uniq:
            uniq.append(p)
    return uniq

def _path_size(path):
    try:
        p = pathlib.Path(path)
        if p.is_file() or p.is_symlink():
            return p.stat().st_size
        if p.is_dir():
            total = 0
            for x in p.rglob("*"):
                if x.is_file() or x.is_symlink():
                    try:
                        total += x.stat().st_size
                    except Exception:
                        pass
            return total
    except Exception:
        pass
    return 0

def _cleanup_model_cache(repo_id, cache_dir, log_name=None, reason="after_run"):
    if cache_dir is None:
        return 0
    cache_dir = pathlib.Path(cache_dir)
    freed = 0
    if _is_protected_path(cache_dir):
        if log_name:
            _log(log_name, f"hf cache cleanup skipped protected cache dir {cache_dir}")
        return 0
    for p in _cache_targets(repo_id, cache_dir):
        if _is_protected_path(p):
            continue
        size = _path_size(p)
        try:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
            freed += size
        except Exception:
            pass
    if log_name:
        _log(log_name, f"hf cache cleanup {reason}: repo={repo_id} freed={freed/1e9:.3f} GB cache_dir={cache_dir}")
    return freed

def _cleanup_other_models(keep_repo_id, cache_dir, log_name=None, reason="disk_free"):
    if cache_dir is None:
        return 0
    cache_dir = pathlib.Path(cache_dir)
    if _is_protected_path(cache_dir):
        if log_name:
            _log(log_name, f"hf cache cleanup skipped protected cache dir {cache_dir}")
        return 0
    freed = 0
    for model_name, repo_id in MODEL_REPOS.items():
        if repo_id == keep_repo_id:
            continue
        freed += _cleanup_model_cache(repo_id, cache_dir, log_name=None, reason=reason)
    if log_name:
        _log(log_name, f"hf cache cleanup all-other {reason}: keep={keep_repo_id} freed={freed/1e9:.3f} GB cache_dir={cache_dir}")
    return freed

def _disk_free_gb(path):
    try:
        p = pathlib.Path(path)
        while not p.exists() and p != p.parent:
            p = p.parent
        return shutil.disk_usage(str(p)).free / 1e9
    except Exception:
        return 999.0

def _prepare_model_disk(model_name, log_name):
    repo_id = MODEL_REPOS.get(model_name)
    cache_dir = _hf_hub_cache_dir()
    if repo_id is None or cache_dir is None:
        return
    if _is_protected_path(cache_dir):
        _log(log_name, f"hf cache cleanup skipped protected cache dir {cache_dir}")
        return
    free_gb = float(os.environ.get("DA17_SMOKE_DISK_FREE_GB")) if (SMOKE and os.environ.get("DA17_SMOKE_DISK_FREE_GB")) else _disk_free_gb(cache_dir)
    _log(log_name, f"hf disk free before {model_name} ({repo_id}): {free_gb:.2f} GB threshold=35.0 GB cache_dir={cache_dir}")
    if free_gb < 35.0:
        _log(log_name, f"hf disk low before {model_name}: cleaning other model caches")
        _cleanup_other_models(repo_id, cache_dir, log_name=log_name, reason="disk_free")
        free_after = float(os.environ.get("DA17_SMOKE_DISK_FREE_GB")) if (SMOKE and os.environ.get("DA17_SMOKE_DISK_FREE_GB")) else _disk_free_gb(cache_dir)
        _log(log_name, f"hf disk free after cleanup before {model_name}: {free_after:.2f} GB")

# 1) Дозвіл на Google Диск
if SMOKE:
    if os.environ.get("DA17_SMOKE_DRIVE_FAIL") == "1":
        _box("Не вдалося підключити Google Диск. Дозвольте доступ до Диска і виконайте «Середовище виконання → Виконати все» ще раз.")
        ABORT_RUN = True
    else:
        DRIVE_ROOT = pathlib.Path(os.environ.get("DA17_SMOKE_DRIVE_DIR", "/tmp/opencode/da17_smoke_drive"))
else:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive/tenzo_da17")
    except Exception:
        _box("Не вдалося підключити Google Диск. Дозвольте доступ до Диска і виконайте «Середовище виконання → Виконати все» ще раз.")
        DRIVE_ROOT = None
        ABORT_RUN = True

# 2) Одна відеокарта A100
if not ABORT_RUN:
    try:
        if SMOKE:
            GPU_NAME = os.environ.get("DA17_SMOKE_GPU_NAME", "A100-SXM4-40GB")
            TOTAL_VRAM_GB = float(os.environ.get("DA17_SMOKE_VRAM_GB", "40"))
            GPU_COUNT = int(os.environ.get("DA17_SMOKE_GPU_COUNT", "1"))
        else:
            import torch
            GPU_COUNT = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if GPU_COUNT:
                GPU_NAME = torch.cuda.get_device_name(0)
                TOTAL_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
            else:
                GPU_NAME = ""
                TOTAL_VRAM_GB = 0.0
    except Exception:
        GPU_NAME = ""
        TOTAL_VRAM_GB = 0.0
        GPU_COUNT = 0
    if GPU_COUNT == 1 and "A100" in GPU_NAME and TOTAL_VRAM_GB >= 30:
        GPU_KIND = "A100"
        UNITS_PER_HOUR = 9.59
    elif GPU_COUNT == 1 and "L4" in GPU_NAME and TOTAL_VRAM_GB >= 20:
        GPU_KIND = "L4"
        UNITS_PER_HOUR = 2.74
    else:
        GPU_KIND = ""
        _box("Потрібна одна відеокарта A100 або L4. Виберіть «Середовище виконання → Змінити тип середовища виконання → A100 GPU» (або «L4 GPU», якщо A100 недоступна) → «Зберегти» і виконайте «Середовище виконання → Виконати все» ще раз.")
        ABORT_RUN = True

# 3) Підготовка коду, FLORES-200, selftest і стану
if not ABORT_RUN:
    try:
        print("Підготовка середовища (1–2 хв)...", flush=True)
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        LOG_DIR = DRIVE_ROOT / "logs"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        _log("setup.log", f"start session={SESSION_ID} smoke={SMOKE} gpu={GPU_NAME}")
        run_state_path = DRIVE_ROOT / "run_state.json"
        run_state = _load_json(run_state_path, None) or {
            "schema": 1, "created_utc": SESSION_STARTED_UTC, "sessions": [],
            "accounting": "session_wall_time", "TENZO_COMMIT": TENZO_COMMIT,
            "pair_order": pair_order, "pairs": {},
        }
        run_state["accounting"] = "session_wall_time"
        run_state["TENZO_COMMIT"] = TENZO_COMMIT
        run_state["pair_order"] = pair_order
        run_state["flores_sha256"] = FLORES_SHA256
        run_state["gpu_name"] = GPU_NAME
        run_state["gpu_kind"] = GPU_KIND
        run_state["units_per_hour"] = UNITS_PER_HOUR
        run_state["total_vram_gb"] = round(float(TOTAL_VRAM_GB), 3)
        if not isinstance(run_state.get("pairs"), dict):
            run_state["pairs"] = {}
        if not isinstance(run_state.get("sessions"), list):
            run_state["sessions"] = []
        if not any(s.get("id") == SESSION_ID for s in run_state["sessions"]):
            run_state["sessions"].append({"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0,
                                          "rate_units_per_hour": UNITS_PER_HOUR, "gpu_name": GPU_NAME})
        _refresh_run_state()
        _save_run_state()

        if SMOKE:
            REPO_DIR = pathlib.Path(os.environ.get("DA17_SMOKE_REPO", str(pathlib.Path.cwd())))
            FLORES_DIR = pathlib.Path(os.environ.get("DA17_SMOKE_FLORES_DIR", str(pathlib.Path.home() / "tenzo-refs/datasets/flores200")))
        else:
            REPO_DIR = pathlib.Path("/content/tenzo_da17_code")
            FLORES_DIR = pathlib.Path("/content/tenzo_flores")
        FLORES_TAR = FLORES_DIR / "flores200_dataset.tar.gz"

        if not SMOKE:
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            if not (REPO_DIR / ".git").exists():
                if _run_logged(["git", "init", "-q", str(REPO_DIR)], "setup.log") != 0:
                    raise RuntimeError("git init failed")
            _run_logged(["git", "-C", str(REPO_DIR), "remote", "remove", "origin"], "setup.log")
            if _run_logged(["git", "-C", str(REPO_DIR), "remote", "add", "origin", REPO_URL], "setup.log") != 0:
                raise RuntimeError("git remote add failed")
            if _run_logged(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", TENZO_COMMIT], "setup.log") != 0:
                raise RuntimeError("git fetch failed")
            if _run_logged(["git", "-C", str(REPO_DIR), "checkout", "-q", "--detach", "FETCH_HEAD"], "setup.log") != 0:
                raise RuntimeError("git checkout failed")
            head = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
            if head != TENZO_COMMIT:
                raise RuntimeError(f"HEAD {head} != {TENZO_COMMIT}")

        if not (REPO_DIR / "scripts/bits_da17.py").exists():
            raise RuntimeError(f"bits_da17.py not found in {REPO_DIR}")

        FLORES_DIR.mkdir(parents=True, exist_ok=True)
        if not FLORES_TAR.exists():
            if SMOKE:
                raise RuntimeError("smoke FLORES archive not found")
            import urllib.request
            _log("setup.log", "downloading FLORES-200")
            urllib.request.urlretrieve(FLORES_URL, str(FLORES_TAR))
        flores_hash = hashlib.sha256(FLORES_TAR.read_bytes()).hexdigest()
        if flores_hash != FLORES_SHA256:
            if not SMOKE:
                try:
                    FLORES_TAR.unlink()
                except Exception:
                    pass
                import urllib.request
                urllib.request.urlretrieve(FLORES_URL, str(FLORES_TAR))
                flores_hash = hashlib.sha256(FLORES_TAR.read_bytes()).hexdigest()
            if flores_hash != FLORES_SHA256:
                raise RuntimeError("FLORES-200 checksum mismatch")

        try:
            import sacrebleu as _sacrebleu_mod
        except Exception:
            if SMOKE:
                raise
            if _run_logged([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"], "setup.log") != 0:
                raise RuntimeError("pip install sacrebleu failed")
            import sacrebleu as _sacrebleu_mod

        if not (SMOKE and os.environ.get("DA17_SMOKE_SKIP_SELFTEST") == "1"):
            if _run_logged([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), "selftest"], "selftest.log") != 0:
                raise RuntimeError("bits_da17.py selftest failed")

        try:
            import torch as _torch_for_pkg
            _torch_ver = str(_torch_for_pkg.__version__)
            _cuda_ver = str(getattr(_torch_for_pkg.version, "cuda", None))
        except Exception:
            _torch_ver, _cuda_ver = "not installed", None
        PACKAGE_INFO = {
            "code_commit": TENZO_COMMIT, "flores_sha256": flores_hash,
            "python": sys.version.split()[0], "torch": _torch_ver, "cuda": _cuda_ver,
            "transformers": _pkgver("transformers"), "sacrebleu": _pkgver("sacrebleu"),
            "numpy": _pkgver("numpy"),
        }
        PACKAGE_ID = hashlib.sha256(json.dumps(PACKAGE_INFO, sort_keys=True).encode("utf-8")).hexdigest()
        run_state["package_id"] = PACKAGE_ID
        _save_run_state()
        _log("setup.log", f"setup ok package_id={PACKAGE_ID} head={TENZO_COMMIT} flores={flores_hash}")
        print("Підготовка завершена. Переходжу до 4 пар перекладу.", flush=True)
    except Exception:
        _log("setup.log", traceback.format_exc())
        _box("Підготовка не вдалася. Деталі в логах на Google Диску. Перевірте доступ до Диску та інтернету і виконайте «Середовище виконання → Виконати все» ще раз.")
        ABORT_RUN = True
'''

CELL2 = r'''#@title Виконання чотирьох пар
def _pair_out_root(pair):
    return DRIVE_ROOT / f"da17_{pair}"

def _pair_state_path(pair):
    return _pair_out_root(pair) / "watchdog_state.json"

def _tick_pair(pair, st):
    key = (pair, SESSION_ID)
    timer = _PAIR_TIMERS.get(key)
    sessions = st.setdefault("sessions", [])
    if not isinstance(sessions, list):
        sessions = []
        st["sessions"] = sessions
    ent = next((s for s in sessions if s.get("id") == SESSION_ID), None)
    if ent is None and timer is not None:
        ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0,
               "rate_units_per_hour": UNITS_PER_HOUR, "gpu_name": GPU_NAME}
        sessions.append(ent)
    if timer is not None and ent is not None:
        ent.setdefault("rate_units_per_hour", UNITS_PER_HOUR)
        ent.setdefault("gpu_name", GPU_NAME)
        ent["elapsed_s"] = max(0.0, float(timer[1]) + max(0.0, time.monotonic() - float(timer[0])))
    total = sum(float(s.get("elapsed_s", 0.0)) for s in sessions)
    total_units = sum(float(s.get("elapsed_s", 0.0)) / 3600.0 * float(s.get("rate_units_per_hour", 9.59)) for s in sessions)
    st["elapsed_seconds"] = total
    st["estimated_units"] = total_units
    st["accounting"] = "session_wall_time"
    return st

def _activate_pair_timer(pair, st):
    key = (pair, SESSION_ID)
    if key not in _PAIR_TIMERS:
        sessions = st.setdefault("sessions", [])
        ent = next((s for s in sessions if s.get("id") == SESSION_ID), None)
        if ent is None:
            ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0,
                   "rate_units_per_hour": UNITS_PER_HOUR, "gpu_name": GPU_NAME}
            sessions.append(ent)
        ent.setdefault("rate_units_per_hour", UNITS_PER_HOUR)
        ent.setdefault("gpu_name", GPU_NAME)
        base = float(ent.get("elapsed_s", 0.0))
        if not _FIRST_PAIR_DONE.get(SESSION_ID, False):
            start = SESSION_START_MONOTONIC
            _FIRST_PAIR_DONE[SESSION_ID] = True
        else:
            start = time.monotonic()
        _PAIR_TIMERS[key] = [start, base]
    _tick_pair(pair, st)

def _save_pair_state(pair, st):
    _tick_pair(pair, st)
    p = _pair_state_path(pair)
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(p, st)
    if isinstance(run_state, dict) and run_state:
        _refresh_run_state()
        run_state.setdefault("pairs", {})[pair] = {
            "status": st.get("status"), "estimated_units": float(st.get("estimated_units", 0.0)),
            "elapsed_seconds": float(st.get("elapsed_seconds", 0.0)),
            "zip": st.get("zip"), "zip_sha256": st.get("zip_sha256"),
        }
        _save_run_state()

def _ensure_pair_defaults(pair, st):
    st.setdefault("attempts", 0)
    st.setdefault("last_error_tail", "")
    if not isinstance(st.get("error_history"), list):
        st["error_history"] = []
    st.setdefault("gate_fail_sig", "")
    st.setdefault("gate_fail_count", 0)
    if not isinstance(st.get("sessions"), list):
        st["sessions"] = []
    if not st["sessions"] and float(st.get("estimated_units", 0.0)) > 0.0:
        st["sessions"].append({"id": "legacy", "started_utc": "",
                               "elapsed_s": float(st.get("estimated_units", 0.0)) / UNITS_PER_HOUR * 3600.0})
    if not st.get("elapsed_seconds"):
        st["elapsed_seconds"] = sum(float(s.get("elapsed_s", 0.0)) for s in st["sessions"])
    st["accounting"] = "session_wall_time"
    return st

def _fresh_pair_state(pair):
    spec = pair_specs[pair]
    return {
        "pair": pair, "status": "not_started", "sessions": [],
        "elapsed_seconds": 0.0, "estimated_units": 0.0,
        "accounting": "session_wall_time", "TENZO_COMMIT": TENZO_COMMIT,
        "package_id": PACKAGE_ID, "gpu_name": "", "batch_size": None,
        "watchdog_units_limit": None, "spent_before_units": 0.0,
        "estimate_units": spec["estimate_units"],
        "plan_watchdog_units": spec["plan_watchdog_units"], "runs": 0,
        "probe_chrf_fp": None, "low_chrf_langs": [],
        "attempts": 0, "last_error_tail": "", "error_history": [],
        "gate_fail_sig": "", "gate_fail_count": 0,
    }

def _unique_archive_path(dest_dir, name):
    dest_dir = pathlib.Path(dest_dir)
    cand = dest_dir / name
    if not cand.exists():
        return cand
    stem = name
    cand = dest_dir / f"{stem}_{SESSION_ID}"
    i = 1
    while cand.exists():
        cand = dest_dir / f"{stem}_{SESSION_ID}_{i}"
        i += 1
    return cand

def _move_archive(src, dest_dir):
    src = pathlib.Path(src)
    if not src.exists():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = _unique_archive_path(dest_dir, src.name)
    shutil.move(str(src), str(dst))
    return dst

def _archive_old_commit_pair(pair, idx, st, orig_commit, orig_gpu, status0, out_root):
    """Archive data from an older code commit before any terminal/GPU/env/resume check; reset st cleanly."""
    has_old_data = bool(
        orig_gpu or status0 not in ("not_started", "waiting_a100")
        or (out_root / "dev").exists() or (out_root / "devtest").exists()
        or (out_root / "batch.json").exists()
        or list(DRIVE_ROOT.glob(f"da17_{pair}_*.zip")))
    if not has_old_data:
        st["TENZO_COMMIT"] = TENZO_COMMIT
        _save_pair_state(pair, st)
        return st, False
    archive_root = DRIVE_ROOT / f"_old_{orig_commit[:8]}"
    archive_root.mkdir(parents=True, exist_ok=True)
    moved = []
    for folder in (DRIVE_ROOT / f"pair_{pair}", out_root):
        dst = _move_archive(folder, archive_root)
        if dst is not None:
            moved.append((str(folder), str(dst)))
    for z in sorted(DRIVE_ROOT.glob(f"da17_{pair}_*.zip")):
        dst = _move_archive(z, archive_root)
        if dst is not None:
            moved.append((str(z), str(dst)))
    if isinstance(run_state, dict) and isinstance(run_state.get("pairs"), dict):
        run_state["pairs"].pop(pair, None)
        _save_run_state()
    fresh = _fresh_pair_state(pair)
    _save_pair_state(pair, fresh)
    _log(f"pair_{pair}.log",
         f"archived old commit={orig_commit} status={status0} gpu={orig_gpu!r} into {archive_root}: {moved}")
    print(f"Пара {idx} з 4 ({pair_titles[pair]}): Знайшов дані від старої версії, відклав їх і починаю заново", flush=True)
    return fresh, True

def _smoke_batch_match(env_name, pair, batch):
    if not SMOKE:
        return False
    val = os.environ.get(env_name, "")
    if not val:
        return False
    entries = {}
    cur = None
    for tok in [x.strip() for x in val.split(",") if x.strip()]:
        if ":" in tok:
            p, rest = tok.split(":", 1)
            cur = p.strip()
            entries.setdefault(cur, [])
            entries[cur].extend([c.strip() for c in rest.split("+") if c.strip()])
        elif cur is not None:
            entries[cur].append(tok)
    vals = entries.get(pair, [])
    return "all" in vals or str(batch) in vals

def _batch_candidates(pair):
    if SMOKE and os.environ.get("DA17_SMOKE_BATCH_SIZE"):
        start_b = int(os.environ["DA17_SMOKE_BATCH_SIZE"])
    else:
        start_b = _select_batch_size(pair, GPU_KIND, TOTAL_VRAM_GB)
    if start_b is None:
        return [1]
    cands = [b for b in BATCH_LADDER if b <= int(start_b)]
    return cands or [1]

def _batch_summary(details):
    out = {}
    for sch, d in details.items():
        out[sch] = {
            "mode": d.get("mode"), "gate_ok": d.get("gate_ok"),
            "reproducible": d.get("reproducible"),
            "batch_equals_single": d.get("batch_equals_single"),
            "diff_outputs": d.get("diff_outputs"),
            "diff_outputs_fraction": d.get("diff_outputs_fraction"),
            "first_diff_position": d.get("first_diff_position"),
            "kl_single_batch_mean": d.get("kl_single_batch_mean"),
            "kl_fp_scheme_mean": d.get("kl_fp_scheme_mean"),
            "kl_fp_scheme_batch_mean": d.get("kl_fp_scheme_batch_mean"),
            "kl_fp_scheme_single_mean": d.get("kl_fp_scheme_single_mean"),
            "harm_ratio": d.get("harm_ratio"),
            "threshold_kl": d.get("threshold_kl"),
            "kl_ratio": d.get("kl_ratio"),
            "teacher_forcing_tokens": d.get("teacher_forcing_tokens"),
        }
    return out

def _batch_gate_child_code():
    return r"""
import json, pathlib, sys, traceback, os
repo, model, flores, pair, B, n_prompts, max_new, out_path, device, regime, model_dir, lang, prompt_examples, gate_mode = sys.argv[1:15]
sys.path[:0] = [str(pathlib.Path(repo) / "scripts"), str(pathlib.Path(repo) / "python")]
try:
    import torch
    import bits_da17 as D
    kw = dict(local_files_only=bool(model_dir))
    runner, tok = D.load_model_and_tokenizer(
        model, model_dir or None, device, regime, 0, log=lambda *a: print(*a, file=sys.stderr, flush=True))
    idx, srcs, refs, dev, hashes = D.load_split(pathlib.Path(flores), "dev", lang, skip=int(prompt_examples))
    n = min(len(srcs), int(n_prompts))
    ids = [D.tokenize_prompt(tok, D.build_prompt(dev, lang, srcs[i], int(prompt_examples))) for i in range(n)]
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    gbr = D.gate_batch_and_repro(runner, tok, ids[:n], schemes=("fp", "u16", "u8"),
                                 max_new_tokens=int(max_new), pad_id=tok.pad_token_id,
                                 eos_ids=eos, batch_size=int(B), mode=gate_mode)
    det = {}
    for sch, d in gbr.get("details", {}).items():
        det[sch] = {k: d.get(k) for k in (
            "mode", "gate_ok", "reproducible", "batch_equals_single", "diff_outputs",
            "diff_outputs_fraction", "first_diff_position", "kl_single_batch_mean",
            "kl_fp_scheme_mean", "kl_fp_scheme_batch_mean", "kl_fp_scheme_single_mean",
            "harm_ratio", "min_ratio", "max_ratio",
            "threshold_kl", "kl_ratio", "teacher_forcing_tokens")}
    payload = {"ok": bool(gbr.get("ok")), "mode": gbr.get("mode", gate_mode),
               "batch_size": gbr.get("batch_size", int(B)), "n_prompts": n, "details": det}
    pathlib.Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
except BaseException as e:
    print(traceback.format_exc(), file=sys.stderr, flush=True)
    pathlib.Path(out_path).write_text(json.dumps({"ok": False, "error": repr(e)}, ensure_ascii=False) + "\n", encoding="utf-8")
    raise
"""

def _run_batch_gate_subprocess(pair, B, n_prompts, max_new, log_name, timeout_s):
    import tempfile as _tempfile
    out_root = _pair_out_root(pair)
    spec = pair_specs[pair]
    model_dir = os.environ.get("DA17_SMOKE_MODEL_DIR", "") if SMOKE else ""
    result_path = out_root / f".batch_gate_{B}_{os.getpid()}.json"
    try:
        if result_path.exists():
            result_path.unlink()
    except Exception:
        pass
    cmd = [sys.executable, "-u", "-c", _batch_gate_child_code(),
           str(REPO_DIR), spec["probe_model"], str(FLORES_DIR), pair, str(int(B)), str(int(n_prompts)),
           str(int(max_new)), str(result_path), "cpu" if SMOKE else "cuda", REGIME, model_dir,
           spec["probe_langs"][0], str(PROMPT_EXAMPLES), BATCH_GATE_MODE]
    sub_env = os.environ.copy()
    sub_env["DA17_BATCH_GATE_MODE"] = BATCH_GATE_MODE
    log_path = LOG_DIR / log_name
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_offset = log_path.stat().st_size if log_path.exists() else 0
    t0 = time.time()
    with open(log_path, "ab") as lf:
        lf.write((f"\n[{_utc()}] $ batch_gate pair={pair} B={B} n_prompts={n_prompts} max_new={max_new} mode={BATCH_GATE_MODE}\n").encode())
        lf.flush()
        try:
            proc = subprocess.run(cmd, cwd=str(REPO_DIR), stdout=lf, stderr=subprocess.STDOUT,
                                  env=sub_env, timeout=max(1.0, float(timeout_s)))
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            lf.write((f"[{_utc()}] timeout after {timeout_s:.1f}s\n").encode())
            rc = 124
    text = _read_log_since(log_name, log_offset)
    elapsed = time.time() - t0
    payload = _load_json(result_path, None)
    try:
        result_path.unlink(missing_ok=True)
    except Exception:
        pass
    return rc, elapsed, payload, text, log_offset

def _save_batch_doc(out_root, doc):
    _atomic_json(out_root / "batch.json", doc)

def _select_or_verify_batch(pair, idx, st):
    """Pick fixed batch size by running the batch_repro gate per candidate before the probe."""
    out_root = _pair_out_root(pair)
    spec = pair_specs[pair]
    batch_path = out_root / "batch.json"
    existing = _load_json(batch_path, {}) or {}
    if st.get("batch_size") is not None and existing.get("selected_batch_size") is not None:
        st["batch_size"] = int(st["batch_size"])
        return None
    print(f"Пара {idx} з 4 ({pair_titles[pair]}): Підбираю розмір пакета (кілька хвилин)", flush=True)
    _prepare_model_disk(spec["probe_model"], f"pair_{pair}.log")
    candidates = _batch_candidates(pair)
    max_new = int(os.environ.get("DA17_SMOKE_MAX_NEW_TOKENS", "4")) if SMOKE else MAX_NEW_TOKENS
    gate_new = min(32, max_new)
    doc = {
        "pair": pair, "candidates": candidates, "attempts": [],
        "selected_batch_size": None, "status": "selecting",
        "batch_gate_mode": BATCH_GATE_MODE,
        "rule": "largest candidate whose batch_repro gate passes (harm_equivalence, fp/u16/u8, 32 dev prompts / 32 tokens, ratio in [0.75, 1.33])",
    }
    for B in candidates:
        rem = _remaining_pair_seconds(pair, st)
        if rem <= 0.0:
            st["status"] = "stopped_watchdog"
            _save_pair_state(pair, st)
            return "stopped_watchdog"
        n_prompts = max(4, min(32, int(os.environ.get("DA17_SMOKE_LIMIT", "4")))) if SMOKE else 32
        attempt = dict(batch_size=int(B), n_prompts=n_prompts, ok=False, reason="",
                       schemes={}, elapsed_s=0.0)
        t0 = time.time()
        if _smoke_batch_match("DA17_SMOKE_BATCH_FAIL_GATE", pair, B):
            attempt.update(ok=False, reason="gate_failed", elapsed_s=0.0,
                           error="smoke simulated gate_failed")
            doc["attempts"].append(attempt)
            _save_batch_doc(out_root, doc)
            continue
        if _smoke_batch_match("DA17_SMOKE_BATCH_OOM", pair, B):
            attempt.update(ok=False, reason="oom", elapsed_s=0.0,
                           error="smoke simulated out of memory")
            doc["attempts"].append(attempt)
            _save_batch_doc(out_root, doc)
            continue
        log_name = f"pair_{pair}_batch_{B}.log"
        _log(log_name, f"--- start batch selection B={B} n_prompts={n_prompts} max_new={gate_new} mode={BATCH_GATE_MODE} ---")
        rc, elapsed, payload, text, log_offset = _run_batch_gate_subprocess(pair, B, n_prompts, gate_new, log_name, rem)
        attempt["elapsed_s"] = round(float(elapsed), 3)
        if isinstance(payload, dict) and payload.get("n_prompts") is not None:
            attempt["n_prompts"] = int(payload["n_prompts"])
        if isinstance(payload, dict) and payload.get("ok") and all(
                payload.get("details", {}).get(s, {}).get("gate_ok") for s in ("fp", "u16", "u8")):
            attempt.update(ok=True, reason="ok", schemes=payload.get("details", {}))
            doc["attempts"].append(attempt)
            doc["selected_batch_size"] = int(B)
            doc["status"] = "selected"
            _save_batch_doc(out_root, doc)
            st["batch_size"] = int(B)
            _save_pair_state(pair, st)
            _log(f"pair_{pair}.log", f"batch selected B={B} n_prompts={attempt['n_prompts']} elapsed={attempt['elapsed_s']}s")
            return None
        low = (text or "").lower()
        is_oom = rc == 137 or "out of memory" in low or "outofmemoryerror" in low
        if _hf429(log_name, log_offset):
            attempt.update(ok=False, reason="hf429", error=_fresh_log_tail(log_name, log_offset, 600))
            doc["attempts"].append(attempt)
            doc["status"] = "hf429"
            _save_batch_doc(out_root, doc)
            _record_failure(pair, st, "підбір пакета", rc or 1, "hf429",
                            _fresh_log_tail(log_name, log_offset), model=spec["probe_model"])
            _box("Сервіс моделей тимчасово обмежив запити (429). Зачекайте 10–15 хв і виконайте «Середовище виконання → Виконати все» ще раз; прогрес збережено на Google Диску.")
            return "paused_hf429"
        if is_oom:
            attempt.update(ok=False, reason="oom", error=_fresh_log_tail(log_name, log_offset, 600))
            doc["attempts"].append(attempt)
            _save_batch_doc(out_root, doc)
            _log(f"pair_{pair}.log", f"batch B={B} OOM rc={rc}; trying smaller")
            continue
        if isinstance(payload, dict) and payload.get("details"):
            attempt.update(ok=False, reason="gate_failed", schemes=payload.get("details", {}),
                           error=_fresh_log_tail(log_name, log_offset, 600))
            doc["attempts"].append(attempt)
            _save_batch_doc(out_root, doc)
            _log(f"pair_{pair}.log", f"batch B={B} gate_failed rc={rc}; trying smaller")
            continue
        attempt.update(ok=False, reason="technical", error=_fresh_log_tail(log_name, log_offset, 600))
        doc["attempts"].append(attempt)
        doc["status"] = "technical_failed"
        _save_batch_doc(out_root, doc)
        _record_failure(pair, st, "підбір пакета", rc or 1, "technical",
                        _fresh_log_tail(log_name, log_offset), model=spec["probe_model"])
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): помилка під час підбору розміру пакета. Деталі в логах на Google Диску; переходжу до наступної пари.")
        return "failed"
    doc["selected_batch_size"] = None
    doc["status"] = "failed_gate"
    _save_batch_doc(out_root, doc)
    last_tail = doc["attempts"][-1].get("error", "") if doc["attempts"] else "all batch candidates failed"
    _record_failure(pair, st, "підбір пакета", 1, "gate", last_tail,
                    model=spec["probe_model"], gate_sig=f"batch_select:{pair}:all_failed")
    _log(f"pair_{pair}.log", f"batch selection failed for all candidates {candidates}")
    return "failed_gate"

def _sanitize_tail(text):
    txt = str(text or "")[-1500:]
    for pat in (r"hf_[A-Za-z0-9]{8,}", r"ghp_[A-Za-z0-9]{8,}", r"github_pat_[A-Za-z0-9_]{10,}",
                r"AIza[0-9A-Za-z_-]{10,}", r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}",
                r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"):
        txt = re.sub(pat, "[REDACTED]", txt)
    return txt[-1500:]

def _read_log_since(log_name, log_offset=0, max_bytes=400000):
    try:
        with open(LOG_DIR / log_name, "rb") as f:
            f.seek(max(0, int(log_offset)))
            return f.read()[-max_bytes:].decode("utf-8", errors="replace")
    except Exception:
        return ""

def _fresh_log_tail(log_name, log_offset=0, limit=1500):
    return _sanitize_tail(_read_log_since(log_name, log_offset)[-limit:])

def _gate_signature(log_name, log_offset, phase):
    text = _read_log_since(log_name, log_offset)
    lines = [ln for ln in text.splitlines() if re.search(r"(?:gate failed|KL guard failed)", ln, re.I)]
    if not lines:
        return None
    line = lines[-1]
    norm = re.sub(r"\[[^\]]*\]", "", line)
    norm = re.sub(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", "N", norm, flags=re.I)
    norm = re.sub(r"/\S+", "PATH", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return (str(phase) + "|" + norm)[:240]

def _record_failure(pair, st, phase, rc, kind, tail, model="", gate_sig=None):
    tail = _sanitize_tail(tail)
    st["last_error_tail"] = tail
    hist = st.setdefault("error_history", [])
    if not isinstance(hist, list):
        hist = []
        st["error_history"] = hist
    hist.append({"session_id": SESSION_ID, "utc": _utc(), "phase": phase,
                 "model": str(model or ""), "rc": int(rc), "kind": kind, "tail": tail})
    st["error_history"] = hist[-20:]
    if gate_sig is not None:
        if st.get("gate_fail_sig") == gate_sig:
            st["gate_fail_count"] = int(st.get("gate_fail_count", 0)) + 1
        else:
            st["gate_fail_sig"] = gate_sig
            st["gate_fail_count"] = 1
    _save_pair_state(pair, st)
    return int(st.get("gate_fail_count", 0))

def _retry_sleep_seconds():
    return int(os.environ.get("DA17_SMOKE_RETRY_SLEEP", "60")) if SMOKE else 60

def _smoke_fail_attempt_limit(pair):
    if not SMOKE:
        return None
    val = os.environ.get("DA17_SMOKE_FAIL_ATTEMPTS", "")
    for item in val.split(","):
        if ":" in item:
            p, n = item.split(":", 1)
            if p.strip() == pair:
                try:
                    return int(n)
                except Exception:
                    return None
    return None

def _smoke_gate_fail_pairs():
    if not SMOKE:
        return set()
    return {x.strip() for x in os.environ.get("DA17_SMOKE_GATE_FAIL_PAIRS", "").split(",") if x.strip()}

def _attempt_pair(pair, idx, st):
    st["attempts"] = int(st.get("attempts", 0)) + 1
    st["status"] = "running"
    _activate_pair_timer(pair, st)
    _save_pair_state(pair, st)
    try:
        fs = _run_pair_workflow(pair, idx, st)
    except Exception:
        tb = traceback.format_exc()
        _log(f"pair_{pair}.log", tb)
        _record_failure(pair, st, "неочікувано", 1, "technical", tb,
                        model=str(st.get("current_model", "")))
        fs = "failed"
    _tick_pair(pair, st)
    _PAIR_TIMERS.pop((pair, SESSION_ID), None)
    return fs

def _hf429(log_name, log_offset=0):
    try:
        with open(LOG_DIR / log_name, "rb") as f:
            f.seek(max(0, int(log_offset)))
            txt = f.read()[-40000:].decode("utf-8", errors="replace")
    except Exception:
        return False
    return bool(re.search(r"(HTTP[^\n]*429|429[^\n]*Too Many Requests|Too Many Requests|rate.?limit)", txt, re.I))

def _smoke_max_seconds_override(pair):
    if not SMOKE:
        return None
    val = os.environ.get("DA17_SMOKE_MAX_SECONDS_PAIRS", "")
    for item in val.split(","):
        if ":" in item:
            p, v = item.split(":", 1)
            if p.strip() == pair:
                try:
                    return float(v)
                except Exception:
                    return None
    v = os.environ.get("DA17_SMOKE_MAX_SECONDS")
    if v:
        try:
            return float(v)
        except Exception:
            return None
    return None

def _remaining_pair_seconds(pair, st):
    rem_units = max(0.0, float(st.get("watchdog_units_limit", 0.0)) - float(st.get("estimated_units", 0.0)))
    secs = rem_units / UNITS_PER_HOUR * 3600.0
    ov = _smoke_max_seconds_override(pair)
    if ov is not None:
        secs = min(secs, max(0.0, ov))
    return secs

def _progress_count(pair):
    out_root = _pair_out_root(pair)
    done = 0
    for base in ("dev", "devtest"):
        b = out_root / base
        if b.exists():
            for mp in b.rglob("meta.json"):
                if mp.name == "meta_gate.json":
                    continue
                m = _load_json(mp, {}) or {}
                try:
                    done += int(m.get("n_sentences", 0))
                except Exception:
                    pass
    for pp in out_root.rglob(".partial.jsonl"):
        try:
            lines = pp.read_text(encoding="utf-8").splitlines()
            if len(lines) > 1:
                done += sum(1 for x in lines[1:] if x.strip())
        except Exception:
            pass
    return done

def _print_progress(pair, idx, st):
    rows_dev = int(os.environ.get("DA17_SMOKE_LIMIT", "4")) if SMOKE else 992
    rows_test = rows_dev if SMOKE else 1012
    total = 6 * rows_dev + 12 * rows_test
    done = _progress_count(pair)
    pct = min(100.0, (done / total * 100.0) if total else 0.0)
    elapsed_s = float(st.get("elapsed_seconds", 0.0))
    if pct >= 100.0:
        rem_h = 0.0
    elif done > 0 and elapsed_s >= 30.0:
        rem_h = (elapsed_s / 3600.0) * (total - done) / done
    else:
        rem_h = float(pair_specs[pair]["estimate_units"]) / UNITS_PER_HOUR * (1.0 - pct / 100.0)
    print(f"Пара {idx} з 4: {pair_titles[pair]} — {pct:.0f} %, лишилось ~{rem_h:.1f} год", flush=True)

def _run_cli_progress(args, log_name, pair, idx, st):
    log_path = LOG_DIR / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _activate_pair_timer(pair, st)
    _log(log_name, f"--- start session={SESSION_ID} {_utc()} ---")
    _log(f"pair_{pair}.log", f"cli {log_name}: " + " ".join(str(x) for x in args))
    log_offset = log_path.stat().st_size if log_path.exists() else 0
    t0 = time.time()
    progress_every = float(os.environ.get("DA17_SMOKE_PROGRESS_EVERY", "30")) if SMOKE else 30.0
    with open(log_path, "ab") as lf:
        proc = subprocess.Popen([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), *args],
                                cwd=str(REPO_DIR), stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())
        last_print = 0.0
        last_save = time.time()
        _print_progress(pair, idx, st)
        last_print = time.time()
        while proc.poll() is None:
            time.sleep(0.5)
            now = time.time()
            if now - last_save >= 5.0:
                _save_pair_state(pair, st)
                last_save = now
            if now - last_print >= progress_every:
                _print_progress(pair, idx, st)
                last_print = now
        rc = int(proc.returncode)
    _log(log_name, f"--- rc={rc} in {time.time() - t0:.1f}s ---")
    st["runs"] = int(st.get("runs", 0)) + 1
    st["last_log"] = log_name
    st["last_rc"] = rc
    _save_pair_state(pair, st)
    _print_progress(pair, idx, st)
    return rc, log_offset

def _after_cli_rc(pair, idx, st, rc, log_name, log_offset, phase, model_name=""):
    if rc == 0:
        return None
    if rc == 42:
        _save_pair_state(pair, st)
        rem_units = max(0.0, float(st.get("watchdog_units_limit", 0.0)) - float(st.get("estimated_units", 0.0)))
        if rem_units <= 1e-6:
            return "stopped_watchdog"
        if _smoke_max_seconds_override(pair) is not None:
            return "paused_session"
        return "stopped_watchdog" if rem_units <= 0.05 else "paused_session"
    fresh_tail = _fresh_log_tail(log_name, log_offset)
    if _hf429(log_name, log_offset):
        _record_failure(pair, st, phase, rc, "hf429", fresh_tail, model=model_name)
        _box("Сервіс моделей тимчасово обмежив запити (429). Зачекайте 10–15 хв і виконайте «Середовище виконання → Виконати все» ще раз; прогрес збережено на Google Диску.")
        return "paused_hf429"
    sig = _gate_signature(log_name, log_offset, phase)
    if sig:
        cnt = _record_failure(pair, st, phase, rc, "gate", fresh_tail, model=model_name, gate_sig=sig)
        if cnt >= 2:
            _log(f"pair_{pair}.log", f"gate failed twice: sig={sig} count={cnt}")
            return "failed_gate"
        return "failed"
    _record_failure(pair, st, phase, rc, "technical", fresh_tail, model=model_name)
    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): помилка під час {phase}. Деталі в логах на Google Диску; повторюю спробу або переходжу до наступної пари.")
    return "failed"

def _run_pair_workflow(pair, idx, st):
    out_root = _pair_out_root(pair)
    out_root.mkdir(parents=True, exist_ok=True)
    spec = pair_specs[pair]
    device = "cpu" if SMOKE else "cuda"
    max_new = int(os.environ.get("DA17_SMOKE_MAX_NEW_TOKENS", "4")) if SMOKE else MAX_NEW_TOKENS
    ckpt = int(os.environ.get("DA17_SMOKE_CHECKPOINT_EVERY", "2")) if SMOKE else CHECKPOINT_EVERY
    batch = st.get("batch_size")
    def common_args(model, split, langs):
        a = ["run", "--model", model, "--langs", ",".join(langs), "--schemes", SCHEMES,
             "--split", split, "--flores-dir", str(FLORES_DIR), "--out", str(out_root),
             "--device", device, "--regime", REGIME, "--batch-size", str(batch),
             "--max-new-tokens", str(max_new), "--checkpoint-every", str(ckpt),
             "--package-id", PACKAGE_ID, "--code-commit", TENZO_COMMIT,
             "--batch-gate-mode", BATCH_GATE_MODE]
        if SMOKE:
            a += ["--model-dir", os.environ.get("DA17_SMOKE_MODEL_DIR", ""),
                  "--limit", os.environ.get("DA17_SMOKE_LIMIT", "4")]
        return a

    if SMOKE:
        lim_fail = _smoke_fail_attempt_limit(pair)
        if lim_fail is not None and int(st.get("attempts", 0)) <= lim_fail:
            msg = "simulated transient failure: connection reset while loading model"
            _log(f"pair_{pair}_probe.log", msg)
            _record_failure(pair, st, "завантаження моделі", 1, "technical", msg, model=spec["probe_model"])
            return "failed"
        if pair in _smoke_gate_fail_pairs():
            log_name = f"pair_{pair}_probe.log"
            log_path = LOG_DIR / log_name
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            msg = "AssertionError: fp prefill parity gate failed: simulated mismatch"
            _log(log_name, msg)
            sig = _gate_signature(log_name, log_offset, "проби")
            tail = _fresh_log_tail(log_name, log_offset)
            cnt = _record_failure(pair, st, "проби", 1, "gate", tail, model=spec["probe_model"], gate_sig=sig)
            _log(f"pair_{pair}.log", f"simulated gate failure sig={sig} count={cnt}")
            return "failed_gate" if cnt >= 2 else "failed"

    res_batch = _select_or_verify_batch(pair, idx, st)
    if res_batch:
        return res_batch
    batch = int(st["batch_size"])
    _log(f"pair_{pair}.log", f"batch selected fixed={batch} session={SESSION_ID}")

    if st.get("probe_completed") is not True:
        rem = _remaining_pair_seconds(pair, st)
        if rem <= 0.0:
            st["status"] = "stopped_watchdog"
            return "stopped_watchdog"
        log_name = f"pair_{pair}_probe.log"
        st["current_model"] = spec["probe_model"]
        _prepare_model_disk(spec["probe_model"], f"pair_{pair}.log")
        rc, log_offset = _run_cli_progress([*common_args(spec["probe_model"], "dev", spec["probe_langs"]),
                                "--max-seconds", f"{rem:.6f}"], log_name, pair, idx, st)
        res = _after_cli_rc(pair, idx, st, rc, log_name, log_offset, "проби", model_name=spec["probe_model"])
        if res:
            return res
        _cleanup_model_cache(MODEL_REPOS.get(spec["probe_model"], spec["probe_model"]),
                             _hf_hub_cache_dir(), log_name=f"pair_{pair}.log", reason="after_run")
        low_force = SMOKE and pair in [x.strip() for x in os.environ.get("DA17_SMOKE_LOW_CHRF_PAIRS", "").split(",") if x.strip()]
        if low_force:
            chrf = {lang: 0.0 for lang in spec["probe_langs"]}
        elif not SMOKE:
            chrf = {}
            for lang in spec["probe_langs"]:
                mp = out_root / "dev" / spec["probe_model"] / "fp" / lang / "meta.json"
                if not mp.exists():
                    msg = f"missing probe meta for {lang}"
                    _record_failure(pair, st, "перевірка проби", 1, "technical", msg, model=spec["probe_model"])
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): не знайдено результат проби; переходжу до наступної пари.")
                    return "failed"
                m_probe = _load_json(mp, {}) or {}
                if m_probe.get("regime") != REGIME:
                    msg = "probe meta regime mismatch"
                    _record_failure(pair, st, "перевірка проби", 1, "technical", msg, model=spec["probe_model"])
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): режим проби не збігається з потрібним; переходжу до наступної пари.")
                    return "failed"
                chrf[lang] = round(float(m_probe.get("chrf_fp", 0.0)), 4)
        else:
            chrf = {lang: 20.0 for lang in spec["probe_langs"]}
        st["probe_chrf_fp"] = chrf
        low = [lang for lang, val in chrf.items() if val < 20.0]
        if low:
            st["low_chrf_langs"] = low
            st["status"] = "stopped_low_chrf"
            _save_pair_state(pair, st)
            _box(f"Пара {idx} з 4 ({pair_titles[pair]}): якість перекладу проби занизька. Пара зупинена, її архів усе одно збережено; переходжу до наступної пари.")
            return "stopped_low_chrf"
        st["probe_completed"] = True
        _save_pair_state(pair, st)

    if st.get("power_done") is not True:
        power_path = out_root / f"power_{pair}.json"
        if SMOKE:
            power_path.write_text(json.dumps({"pair": pair, "smoke": True, "power": {
                "u16": {"probability": 1.0, "threshold": 0.8, "pass_": True},
                "u8": {"probability": 1.0, "threshold": 0.8, "pass_": True}}},
                ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        else:
            log_name = f"pair_{pair}_power.log"
            rc = _run_logged([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), "power",
                              "--probe-root", str(out_root), "--pair", pair,
                              "--flores-dir", str(FLORES_DIR), "--out", str(power_path)], log_name)
            if rc != 0:
                tail = _fresh_log_tail(log_name, 0)
                _record_failure(pair, st, "перевірка потужності", rc, "technical", tail,
                                model=spec["probe_model"])
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): не вдалося перевірити потужність проби; переходжу до наступної пари.")
                return "failed"
        pw = _load_json(power_path, {}) or {}
        if not pw.get("power", {}).get("u8", {}).get("pass_"):
            st["status"] = "stopped_no_power"
            _save_pair_state(pair, st)
            _box(f"Пара {idx} з 4 ({pair_titles[pair]}): проба не має достатньої потужності; пара зупинена, її архів збережено. Переходжу до наступної пари.")
            return "stopped_no_power"
        st["power_done"] = True
        _save_pair_state(pair, st)

    main_done = list(st.get("main_done_models", []))
    for model_name in spec["models"]:
        if model_name in main_done:
            continue
        rem = _remaining_pair_seconds(pair, st)
        if rem <= 0.0:
            st["status"] = "stopped_watchdog"
            return "stopped_watchdog"
        log_name = f"pair_{pair}_main_{model_name}.log"
        st["current_model"] = model_name
        _prepare_model_disk(model_name, f"pair_{pair}.log")
        rc, log_offset = _run_cli_progress([*common_args(model_name, "devtest", spec["pair_langs"]),
                                "--max-seconds", f"{rem:.6f}"], log_name, pair, idx, st)
        res = _after_cli_rc(pair, idx, st, rc, log_name, log_offset, "основного прогону", model_name=model_name)
        if res:
            return res
        _cleanup_model_cache(MODEL_REPOS.get(model_name, model_name), _hf_hub_cache_dir(),
                             log_name=f"pair_{pair}.log", reason="after_run")
        main_done.append(model_name)
        st["main_done_models"] = main_done
        _save_pair_state(pair, st)

    metas = []
    for base in ("dev", "devtest"):
        b = out_root / base
        if b.exists():
            for pth in sorted(b.rglob("meta.json")):
                if pth.name == "meta_gate.json":
                    continue
                metas.append(_load_json(pth, {}) or {})
    if not metas:
        _record_failure(pair, st, "перевірка метаданих", 1, "technical", "no cell meta.json produced", model="")
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): немає метаданих клітинок; переходжу до наступної пари.")
        return "failed"
    gpu_names = set(str(m.get("gpu_name")) for m in metas)
    for m in metas:
        if m.get("regime") != REGIME or m.get("package_id") != PACKAGE_ID or m.get("code_commit") != TENZO_COMMIT:
            _record_failure(pair, st, "перевірка метаданих", 1, "technical", "cell meta regime/package mismatch", model="")
            _box(f"Пара {idx} з 4 ({pair_titles[pair]}): метадані клітинок не збігаються з режимом/пакетом; переходжу до наступної пари.")
            return "failed"
    if len(gpu_names) != 1 or (not SMOKE and gpu_names != {GPU_NAME}):
        _record_failure(pair, st, "перевірка метаданих", 1, "technical", f"gpu mismatch: {sorted(gpu_names)}", model="")
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): клітинки пораховані на різних відеокартах; переходжу до наступної пари.")
        return "failed"
    expected_cells = 3 * len(spec["probe_langs"]) + 3 * len(spec["models"]) * len(spec["pair_langs"])
    if len(metas) != expected_cells:
        msg = f"expected {expected_cells} cells, found {len(metas)}"
        _record_failure(pair, st, "перевірка метаданих", 1, "technical", msg, model="")
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): очікувалося {expected_cells} клітинок, знайдено {len(metas)}; переходжу до наступної пари.")
        return "failed"
    return "completed"

def _collect_pair_logs(pair):
    out = {}
    if LOG_DIR is not None and LOG_DIR.exists():
        for p in sorted(LOG_DIR.iterdir()):
            if p.is_file() and (p.name.startswith(f"pair_{pair}_") or p.name == f"pair_{pair}.log" or p.name in ("setup.log", "selftest.log")):
                out[f"logs/{p.name}"] = p.read_bytes()
    out.setdefault("logs/setup.log", b"")
    return out

def _build_pair_zip(pair, st):
    out_root = _pair_out_root(pair)
    files = {}
    for base in ("dev", "devtest"):
        b = out_root / base
        if b.exists():
            for p in sorted(b.rglob("*")):
                if p.is_file():
                    files[str(pathlib.Path(base) / p.relative_to(b))] = p.read_bytes()
    for fname in ("watchdog_state.json", f"power_{pair}.json", "batch.json"):
        p = out_root / fname
        if p.exists():
            files[fname] = p.read_bytes()
    if "watchdog_state.json" not in files:
        p = _pair_state_path(pair)
        if p.exists():
            files["watchdog_state.json"] = p.read_bytes()
    if f"power_{pair}.json" not in files:
        files[f"power_{pair}.json"] = (json.dumps({"pair": pair, "status": st.get("status"),
            "note": "power not run"}, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    files.update(_collect_pair_logs(pair))
    files["run_env.json"] = (json.dumps(_run_env_dict(pair), ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    status = str(st.get("status"))
    zip_path = DRIVE_ROOT / f"da17_{pair}_{status}.zip"
    extra = {
        "pair": pair, "status": status, "TENZO_COMMIT": TENZO_COMMIT,
        "FLORES_SHA256": FLORES_SHA256, "gpu_name": GPU_NAME,
        "gpu_kind": GPU_KIND, "units_per_hour": UNITS_PER_HOUR, "regime": REGIME,
        "package_id": PACKAGE_ID, "accounting": "session_wall_time",
        "created_utc": _utc(), "sessions": st.get("sessions", []),
        "elapsed_seconds": float(st.get("elapsed_seconds", 0.0)),
        "estimated_units": float(st.get("estimated_units", 0.0)),
        "watchdog_units_limit": st.get("watchdog_units_limit"),
        "spent_before_units": float(st.get("spent_before_units", 0.0)),
        "attempts": int(st.get("attempts", 0)),
        "error_history": st.get("error_history", []),
        "gate_fail_sig": st.get("gate_fail_sig", ""),
        "gate_fail_count": int(st.get("gate_fail_count", 0)),
        "last_error_tail": st.get("last_error_tail", ""),
        "batch_size": st.get("batch_size"),
        "batch_gate_mode": BATCH_GATE_MODE,
        "smoke_mode": bool(SMOKE),
    }
    man_sha, zip_sha = _write_zip_atomic(zip_path, files, extra, manifest_name="manifest.json")
    for old in DRIVE_ROOT.glob(f"da17_{pair}_*.zip"):
        if old != zip_path:
            try:
                old.unlink()
            except Exception:
                pass
    st["zip"] = zip_path.name
    st["zip_sha256"] = zip_sha
    st["manifest_sha256"] = man_sha
    return zip_path

def _package_pair(pair, st):
    try:
        zp = _build_pair_zip(pair, st)
        _save_pair_state(pair, st)
        _log(f"pair_{pair}.log", f"LEAK_AUDIT: PASS zip={zp.name} sha256={st.get('zip_sha256')} manifest_sha256={st.get('manifest_sha256')}")
        print(f"Пара {pair_specs[pair]['order']} з 4 ({pair_titles[pair]}): архів збережено на Google Диску ({zp.name}).", flush=True)
        return zp
    except Exception:
        _log(f"pair_{pair}.log", traceback.format_exc())
        _box(f"Пара {pair_specs[pair]['order']} з 4 ({pair_titles[pair]}): не вдалося запакувати архів. Деталі в логах на Google Диску; переходжу до наступної пари.")
        return None

def _spent_other(pair):
    total = 0.0
    for other in pair_order:
        if other == pair:
            continue
        pst = _load_json(_pair_state_path(other), {}) or {}
        total += float(pst.get("estimated_units", 0.0))
    return total

def _gpu_advice(orig_gpu):
    if "L4" in str(orig_gpu):
        return "L4 GPU"
    if "A100" in str(orig_gpu):
        return "A100 GPU"
    return "A100 GPU"

def _gpu_mismatch_box(idx, pair, orig_gpu):
    advice = _gpu_advice(orig_gpu)
    _box(f"Пара {idx} з 4 ({pair_titles[pair]}) починалася на {orig_gpu}, а зараз доступна {GPU_NAME}. Щоб продовжити цю пару, виберіть {advice} (та сама карта: {orig_gpu}) або напишіть Іллі. Чекпойнт збережено; переходжу до наступних пар.")

if not globals().get("ABORT_RUN", True):
    try:
        _refresh_run_state()
        _save_run_state()
        for idx, pair in enumerate(pair_order, 1):
            if SESSION_PAUSED:
                break
            spec = pair_specs[pair]
            st = _load_json(_pair_state_path(pair), None)
            if not isinstance(st, dict):
                st = {
                    "pair": pair, "status": "not_started", "sessions": [],
                    "elapsed_seconds": 0.0, "estimated_units": 0.0,
                    "accounting": "session_wall_time", "TENZO_COMMIT": TENZO_COMMIT,
                    "package_id": PACKAGE_ID, "gpu_name": "", "watchdog_units_limit": None,
                    "spent_before_units": 0.0, "estimate_units": spec["estimate_units"],
                    "plan_watchdog_units": spec["plan_watchdog_units"], "runs": 0,
                    "probe_chrf_fp": None, "low_chrf_langs": [],
                    "attempts": 0, "last_error_tail": "", "error_history": [],
                    "gate_fail_sig": "", "gate_fail_count": 0,
                }
            _ensure_pair_defaults(pair, st)
            orig_gpu = str(st.get("gpu_name") or "")
            orig_pkg = str(st.get("package_id") or "")
            orig_commit = str(st.get("TENZO_COMMIT") or "")
            status0 = str(st.get("status", "not_started"))
            out_root_loop = _pair_out_root(pair)
            if _pair_state_path(pair).exists() and orig_commit and orig_commit != TENZO_COMMIT:
                st, _archived = _archive_old_commit_pair(pair, idx, st, orig_commit, orig_gpu,
                                                         status0, out_root_loop)
                _ensure_pair_defaults(pair, st)
                orig_gpu = str(st.get("gpu_name") or "")
                orig_pkg = str(st.get("package_id") or "")
                orig_commit = str(st.get("TENZO_COMMIT") or "")
                status0 = str(st.get("status", "not_started"))
            spent_before = _spent_other(pair)
            new_limit = min(float(spec["plan_watchdog_units"]),
                            max(0.0, TOTAL_UNITS_CAP - spent_before))
            compat_watchdog = False
            if status0 == "stopped_watchdog":
                env_ok = (orig_pkg == PACKAGE_ID and orig_commit == TENZO_COMMIT and
                          (not orig_gpu or orig_gpu == GPU_NAME))
                if (env_ok and new_limit > float(st.get("estimated_units", 0.0)) + 1e-6 and
                        spent_before + float(spec["estimate_units"]) <= TOTAL_UNITS_CAP):
                    compat_watchdog = True
            if status0 in TERMINAL_STATUSES and not compat_watchdog:
                if not (DRIVE_ROOT / f"da17_{pair}_{status0}.zip").exists():
                    _package_pair(pair, st)
                print(f"Пара {idx} з 4: {pair_titles[pair]} — уже завершена, пропускаю.", flush=True)
                continue
            if compat_watchdog:
                print(f"Пара {idx} з 4 ({pair_titles[pair]}): продовжую після старого сторожа з новою межею {new_limit:.0f}.", flush=True)

            if GPU_KIND == "L4" and pair == "9b":
                if orig_gpu and orig_gpu != GPU_NAME:
                    st["status"] = "paused_gpu_mismatch"
                    _save_pair_state(pair, st)
                    _gpu_mismatch_box(idx, pair, orig_gpu)
                    continue
                st["status"] = "waiting_a100"
                _save_pair_state(pair, st)
                print(f"Пара {idx} з 4 ({pair_titles[pair]}): цю пару порахуємо, коли дадуть A100. Переходжу до наступної пари.", flush=True)
                continue

            if orig_gpu and orig_gpu != GPU_NAME:
                st["status"] = "paused_gpu_mismatch"
                _save_pair_state(pair, st)
                _gpu_mismatch_box(idx, pair, orig_gpu)
                continue

            if orig_commit == TENZO_COMMIT and orig_pkg and orig_pkg != PACKAGE_ID:
                st["status"] = "paused_env_mismatch"
                _save_pair_state(pair, st)
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): середовище виконання (пакет або версія коду) відрізняється від попередньої сесії. Напишіть Іллі; чекпойнт збережено, переходжу до наступної пари.")
                continue

            st["pair"] = pair
            st["plan_watchdog_units"] = spec["plan_watchdog_units"]
            st["estimate_units"] = spec["estimate_units"]
            st["TENZO_COMMIT"] = TENZO_COMMIT
            st["package_id"] = PACKAGE_ID
            st["accounting"] = "session_wall_time"
            st["spent_before_units"] = spent_before
            st["watchdog_units_limit"] = new_limit
            if spent_before + float(spec["estimate_units"]) > TOTAL_UNITS_CAP or new_limit <= 0.0:
                st["status"] = "skipped_total_cap"
                _save_pair_state(pair, st)
                _package_pair(pair, st)
                continue
            if not orig_gpu:
                st["gpu_name"] = GPU_NAME
            _log(f"pair_{pair}.log", f"start pair={pair} session={SESSION_ID} gpu={GPU_NAME} spent_before={spent_before} limit={new_limit}")

            final_status = _attempt_pair(pair, idx, st)
            if final_status == "failed":
                sleep_s = _retry_sleep_seconds()
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): тимчасова помилка. Повторюю спробу через {sleep_s} с...")
                if sleep_s > 0:
                    time.sleep(sleep_s)
                final_status = _attempt_pair(pair, idx, st)
            if final_status == "paused_session":
                st["status"] = "paused"
                _save_pair_state(pair, st)
                SESSION_PAUSED = True
                print("Сесію зупинено на межі батча (код 42); прогрес збережено на Google Диску. Виберіть A100 (або L4) і виконайте «Середовище виконання → Виконати все» ще раз.", flush=True)
                break
            st["status"] = final_status
            _save_pair_state(pair, st)
            _package_pair(pair, st)
            _save_pair_state(pair, st)
            if final_status == "failed":
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): тимчасовий збій після двох спроб. Архів збережено; переходжу до наступної пари.")
            elif final_status == "failed_gate":
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): науковий гейт не пройдено двічі. Пара закрита, повторів більше не буде; архів збережено.")

        if not SESSION_PAUSED and not globals().get("ABORT_RUN", False):
            for idx, pair in enumerate(pair_order, 1):
                if SESSION_PAUSED:
                    break
                spec = pair_specs[pair]
                st = _load_json(_pair_state_path(pair), None)
                if not isinstance(st, dict):
                    continue
                _ensure_pair_defaults(pair, st)
                st["plan_watchdog_units"] = spec["plan_watchdog_units"]
                status0 = str(st.get("status"))
                if status0 not in ("failed", "paused_hf429"):
                    continue
                if GPU_KIND == "L4" and pair == "9b":
                    continue
                orig_gpu = str(st.get("gpu_name") or "")
                orig_pkg = str(st.get("package_id") or "")
                orig_commit = str(st.get("TENZO_COMMIT") or "")
                if orig_gpu and (orig_gpu != GPU_NAME or orig_pkg != PACKAGE_ID or orig_commit != TENZO_COMMIT):
                    continue
                spent_before = _spent_other(pair)
                new_limit = min(float(spec["plan_watchdog_units"]),
                                max(0.0, TOTAL_UNITS_CAP - spent_before))
                if (spent_before + float(spec["estimate_units"]) > TOTAL_UNITS_CAP or
                        new_limit <= float(st.get("estimated_units", 0.0)) + 1e-6):
                    continue
                st["spent_before_units"] = spent_before
                st["watchdog_units_limit"] = new_limit
                sleep_s = _retry_sleep_seconds()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                st["status"] = "running"
                _save_pair_state(pair, st)
                final_status = _attempt_pair(pair, idx, st)
                if final_status == "paused_session":
                    st["status"] = "paused"
                    _save_pair_state(pair, st)
                    SESSION_PAUSED = True
                    print("Сесію зупинено на межі батча (код 42); прогрес збережено на Google Диску. Виберіть A100 (або L4) і виконайте «Середовище виконання → Виконати все» ще раз.", flush=True)
                    break
                st["status"] = final_status
                _save_pair_state(pair, st)
                _package_pair(pair, st)
                _save_pair_state(pair, st)
                if final_status == "failed":
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): після повторного проходу ще тимчасова помилка; архів збережено.")
                elif final_status == "failed_gate":
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): науковий гейт не пройдено двічі; пару закрито.")
        _save_run_state()
    except Exception:
        _log("setup.log", traceback.format_exc())
        _box("Сталася неочікувана помилка під час виконання. Деталі в логах на Google Диску; напишіть Іллі.")
'''

CELL3 = r'''#@title Пакування і завершення
def _unassign_plan(abort_run, session_paused, pair_statuses, zip_ok, gpu_kind=None):
    if abort_run or session_paused or not zip_ok:
        return "none"
    if not isinstance(pair_statuses, dict) or set(pair_statuses.keys()) != set(pair_order):
        return "none"
    vals = set(str(v) for v in pair_statuses.values())
    if gpu_kind == "L4":
        if vals <= (TERMINAL_STATUSES | {"waiting_a100"}):
            return "immediate"
        if "failed" in vals and vals <= (TERMINAL_STATUSES | {"waiting_a100", "failed"}):
            return "delayed_30m"
        return "none"
    if vals <= TERMINAL_STATUSES:
        return "immediate"
    if "failed" in vals and vals <= (TERMINAL_STATUSES | {"failed"}):
        return "delayed_30m"
    return "none"

def _maybe_unassign(abort_run, smoke_mode, pair_statuses, zip_ok, mode="immediate", session_paused=False, gpu_kind=None):
    if abort_run or smoke_mode:
        return False
    plan = _unassign_plan(abort_run, session_paused, pair_statuses, zip_ok, gpu_kind=gpu_kind)
    if mode not in ("immediate", "delayed_30m") or plan != mode:
        return False
    try:
        os.sync()
    except Exception:
        pass
    try:
        from google.colab import drive
        drive.flush_and_unmount()
    except Exception as e:
        _log("package.log", f"drive flush/unmount skipped/failed: {e}")
    try:
        from google.colab import runtime
        runtime.unassign()
        return True
    except Exception as e:
        _log("package.log", f"unassign skipped/failed: {e}")
        return False

if globals().get("ABORT_RUN", True):
    pass
elif globals().get("SESSION_PAUSED", False):
    print("Сесію зупинено; прогрес збережено на Google Диску. Виберіть A100 (або L4) і виконайте «Середовище виконання → Виконати все» ще раз.", flush=True)
else:
    try:
        _refresh_run_state()
        _save_run_state()
        statuses = {}
        for pair in pair_order:
            st = _load_json(_pair_state_path(pair), None)
            statuses[pair] = str(st.get("status")) if isinstance(st, dict) else "not_started"
        files = {}
        for pair in pair_order:
            base = DRIVE_ROOT / f"da17_{pair}"
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file() and ".tmp." not in p.name:
                        files[str(p.relative_to(DRIVE_ROOT))] = p.read_bytes()
        if LOG_DIR is not None and LOG_DIR.exists():
            for p in sorted(LOG_DIR.iterdir()):
                if p.is_file() and ".tmp." not in p.name:
                    files[f"logs/{p.name}"] = p.read_bytes()
        if (DRIVE_ROOT / "run_state.json").exists():
            files["run_state.json"] = (DRIVE_ROOT / "run_state.json").read_bytes()
        files["run_env.json"] = (json.dumps(_run_env_dict(None), ensure_ascii=False, indent=1) + "\n").encode("utf-8")
        pairs_manifest = {}
        for pair in pair_order:
            st = _load_json(_pair_state_path(pair), {}) or {}
            pairs_manifest[pair] = {
                "status": statuses[pair],
                "estimated_units": float(st.get("estimated_units", 0.0)),
                "elapsed_seconds": float(st.get("elapsed_seconds", 0.0)),
                "watchdog_units_limit": st.get("watchdog_units_limit"),
                "attempts": int(st.get("attempts", 0)),
                "error_history": st.get("error_history", []),
                "gate_fail_sig": st.get("gate_fail_sig", ""),
                "gate_fail_count": int(st.get("gate_fail_count", 0)),
                "last_error_tail": st.get("last_error_tail", ""),
                "zip": st.get("zip"), "zip_sha256": st.get("zip_sha256"),
            }
        utc_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        zip_path = DRIVE_ROOT / f"da17_all_{utc_tag}.zip"
        extra = {
            "created_utc": _utc(), "TENZO_COMMIT": TENZO_COMMIT, "FLORES_SHA256": FLORES_SHA256,
            "gpu_name": GPU_NAME, "gpu_kind": GPU_KIND, "units_per_hour": UNITS_PER_HOUR,
            "regime": REGIME, "package_id": PACKAGE_ID,
            "accounting": "session_wall_time", "sessions": run_state.get("sessions", []),
            "elapsed_seconds": float(run_state.get("elapsed_seconds", 0.0)),
            "estimated_units": float(run_state.get("estimated_units", 0.0)),
            "pairs": pairs_manifest, "smoke_mode": bool(SMOKE),
        }
        man_sha, zip_sha = _write_zip_atomic(zip_path, files, extra, manifest_name="run_manifest.json")
        for old in DRIVE_ROOT.glob("da17_all_*.zip"):
            if old != zip_path:
                try:
                    old.unlink()
                except Exception:
                    pass
        disk_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        with zipfile.ZipFile(zip_path, "r") as zf:
            if zf.testzip() is not None:
                raise RuntimeError("common zip integrity check failed")
            rm = json.loads(zf.read("run_manifest.json").decode("utf-8"))
            for rel, sha in rm.get("files", {}).items():
                if hashlib.sha256(zf.read(rel)).hexdigest() != sha:
                    raise RuntimeError(f"common manifest hash mismatch: {rel}")
        if disk_sha != zip_sha:
            raise RuntimeError("common zip sha mismatch")
        COMMON_ZIP_VERIFIED = True
        _log("package.log", f"LEAK_AUDIT: PASS common_zip={zip_path.name} sha256={zip_sha} manifest={man_sha}")
        print(f"Підсумковий архів готовий: {zip_path.name} (на Google Диску в папці tenzo_da17).", flush=True)
        try:
            from google.colab import files as _colab_files
            _colab_files.download(str(zip_path))
        except Exception as e:
            _log("package.log", f"download skipped/failed: {e}")
        if not SMOKE:
            time.sleep(15)
        else:
            w = float(os.environ.get("DA17_SMOKE_SYNC_WAIT", "0"))
            if w > 0:
                time.sleep(w)
        plan = _unassign_plan(ABORT_RUN, SESSION_PAUSED, statuses, COMMON_ZIP_VERIFIED, gpu_kind=GPU_KIND)
        if plan == "delayed_30m":
            _box("Частина пар зупинилася через тимчасовий збій. Натисніть «Середовище виконання → Виконати все» ще раз або напишіть Іллі. Середовище вимкнеться автоматично через 30 хв.")
            if not SMOKE:
                time.sleep(1800)
            else:
                w = int(os.environ.get("DA17_SMOKE_FAIL_UNASSIGN_WAIT", "0"))
                if w > 0:
                    time.sleep(w)
            _maybe_unassign(ABORT_RUN, SMOKE, statuses, COMMON_ZIP_VERIFIED,
                            mode="delayed_30m", session_paused=SESSION_PAUSED, gpu_kind=GPU_KIND)
        elif plan == "immediate":
            if GPU_KIND == "L4" and "waiting_a100" in set(str(v) for v in statuses.values()):
                print("Усі пари для L4 готові; щоб порахувати пару 2 з 4 (українська / болгарська), виберіть A100 GPU, коли Colab її видасть, і виконайте «Виконати все».", flush=True)
            _maybe_unassign(ABORT_RUN, SMOKE, statuses, COMMON_ZIP_VERIFIED,
                            mode="immediate", session_paused=SESSION_PAUSED, gpu_kind=GPU_KIND)
    except Exception:
        _log("package.log", traceback.format_exc())
        _box("Не вдалося остаточно запакувати спільний архів. Деталі в логах на Google Диску; напишіть Іллі.")
'''


def cell_sources(commit: str = TENZO_COMMIT) -> list[str]:
    c1 = (CELL1.replace("__TENZO_COMMIT__", commit)
               .replace("__REPO_URL__", REPO_URL)
               .replace("__FLORES_URL__", FLORES_URL)
               .replace("__FLORES_SHA256__", FLORES_SHA256))
    return [c1, CELL2, CELL3]


def build_notebook(commit: str = TENZO_COMMIT) -> dict:
    text = MARKDOWN if commit == TENZO_COMMIT else MARKDOWN
    cells = [{
        "cell_type": "markdown", "id": "da17-intro", "metadata": {},
        "source": text.splitlines(keepends=True),
    }]
    for i, src in enumerate(cell_sources(commit), 1):
        cells.append({
            "cell_type": "code", "execution_count": None, "id": f"da17-cell-{i}",
            "metadata": {"cellView": "form"}, "outputs": [],
            "source": src.splitlines(keepends=True),
        })
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "colab": {"provenance": []},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def build_text(commit: str = TENZO_COMMIT) -> str:
    return json.dumps(build_notebook(commit), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


FORBIDDEN_MD = [
    "§", "PLAN", "D-A17", "core", "ds", "agy", "units", "сторож", "320", "74", "96", "47", "94",
    "ліценз", "gated", "HF_TOKEN", "SMOKE", "sha", "sha256", "legacy32", "chrF", "power",
    "bootstrap", OLD_WORD,
]


def validate_notebook(path: pathlib.Path = NB_PATH) -> list[str]:
    errs = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"invalid JSON: {e}"]
    if nb.get("nbformat") != 4 or nb.get("nbformat_minor") != 5:
        errs.append("unexpected nbformat")
    cells = nb.get("cells", [])
    if len(cells) != 4:
        errs.append(f"expected 4 cells (1 markdown + 3 code), got {len(cells)}")
        return errs
    if cells[0].get("cell_type") != "markdown":
        errs.append("cell 0 must be markdown")
    if any(c.get("cell_type") != "code" for c in cells[1:]):
        errs.append("cells 1-3 must be code")
    md = "".join(cells[0].get("source", []))
    md_lower = md.lower()
    for token in FORBIDDEN_MD:
        if token.lower() in md_lower:
            errs.append(f"markdown contains forbidden token: {token!r}")
    for required in ("Файл → Зберегти копію на Диску",
                     "Середовище виконання → Змінити тип середовища виконання → A100 GPU → Зберегти**. Потрібна саме **A100**: на **L4** ця пара не запускається",
                     "Середовище виконання → Виконати все", "Іллі", "tenzo_da17",
                     "Орієнтовний час: ≈ 8 год на A100 (можна за кілька разів); папка `tenzo_da17` на Диску.",
                     "Обірвалось — знову **A100** і \"Виконати все\", продовжиться саме.",
                     "перекладу текстів стисненими моделями (для наукової статті) на Google Colab."):
        if required not in md:
            errs.append(f"markdown missing required text: {required}")
    steps = re.findall(r"^\s*\d+\.\s", md, flags=re.M)
    if len(steps) != 4:
        errs.append(f"markdown must have 4 numbered steps, got {len(steps)}")

    code = ["".join(c.get("source", [])) for c in cells[1:]]
    text_all = md + "\n" + "\n".join(code)
    if OLD_WORD in text_all:
        errs.append("old word found in notebook")
    for i, c in enumerate(cells[1:], 1):
        src = code[i - 1]
        if not src.splitlines() or not src.splitlines()[0].startswith("#@title "):
            errs.append(f"cell{i} must start with #@title")
        if c.get("metadata", {}).get("cellView") != "form":
            errs.append(f"cell{i} metadata must have cellView=form")
        try:
            compile(src, f"cell{i}", "exec")
        except SyntaxError as e:
            errs.append(f"cell{i} syntax error: {e}")
    joined = "\n".join(code)
    for bad in ("SPENT_BEFORE_UNITS", "COLAB_BALANCE", "USE_GOOGLE_DRIVE", "HF_TOKEN", "SMOKE_MODE = False"):
        if bad in joined:
            errs.append(f"manual variable/forbidden text in code: {bad}")
    if re.search(r"\bPAIR\b", joined):
        errs.append("manual variable PAIR found in code")
    if not re.search(r'TENZO_COMMIT = "[0-9a-f]{40}"', joined):
        errs.append("missing 40-hex TENZO_COMMIT")
    if TENZO_COMMIT not in joined:
        errs.append("TENZO_COMMIT differs from expected")
    for required in (
        'os.environ.get("DA17_SMOKE_MODE") == "1"',
        "SESSION_START_MONOTONIC = time.monotonic()", "TOTAL_UNITS_CAP = 500.0",
        "UNITS_PER_HOUR = 9.59", '"session_wall_time"', "run_state.json", "watchdog_state.json",
        "sessions", "pair_order = [\"9b\"]",
        '"estimate_units": 59', '"estimate_units": 77', '"estimate_units": 38', '"estimate_units": 75',
        '"plan_watchdog_units": 118', '"plan_watchdog_units": 154', '"plan_watchdog_units": 76',
        '"plan_watchdog_units": 150', "skipped_total_cap", "paused_gpu_mismatch", "paused_hf429",
        "paused_env_mismatch", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog", "failed",
        "failed_gate", 'TERMINAL_STATUSES = {"completed", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog",',
        "attempts", "last_error_tail", "error_history", "gate_fail_sig", "gate_fail_count",
        '"model": str(model or "")', '"technical"', '"error_history": st.get("error_history", [])',
        '"gate_fail_count": int(st.get("gate_fail_count", 0))',
        "DA17_SMOKE_RETRY_SLEEP", "DA17_SMOKE_FAIL_UNASSIGN_WAIT", "time.sleep(1800)",
        "Частина пар зупинилася через тимчасовий збій", "30 хв.",
        "_hf_hub_cache_dir", "MODEL_REPOS", "models--", "hf cache cleanup", "35.0",
        "unsloth/gemma-3-4b-pt", "unsloth/gemma-2-9b-it",
        "INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1", "INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0",
        "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "INSAIT-Institute/BgGPT-Gemma-3-4B-IT",
        "mistralai/Mistral-7B-v0.1", "speakleash/Bielik-7B-v0.1", "LeoLM/leo-mistral-hessianai-7b",
        "NousResearch/Llama-2-7b-hf", "OPI-PG/Qra-7b", "LeoLM/leo-hessianai-7b",
        "orig_pkg", "orig_commit", "log_offset", "os.fsync", "os.sync", "flush_and_unmount",
        "_PAIR_TIMERS.pop", "expected_cells", "Підготовка середовища (1–2 хв)...",
        "Підготовка завершена. Переходжу до 4 пар перекладу.", "уже завершена, пропускаю",
        "(elapsed_s / 3600.0) * (total - done) / done", '["estimate_units"]) / UNITS_PER_HOUR * (1.0 - pct / 100.0)', 
        "GPU_KIND", '"A100"', '"L4"', "UNITS_PER_HOUR = 2.74", "rate_units_per_hour",
        "gpu_kind", "units_per_hour", "waiting_a100", "_spent_other", "_select_batch_size",
        '"batch_l4": 12', '"batch_l4": None', '"batch_l4": 6',
        "Потрібна одна відеокарта A100 або L4", "цю пару порахуємо, коли дадуть A100",
        "Усі пари для L4 готові; щоб порахувати пару 2 з 4 (українська / болгарська), виберіть A100 GPU, коли Colab її видасть, і виконайте «Виконати все».",
        "gpu_kind=None", "gpu_advice", "gpu_mismatch_box", "paused_gpu_mismatch",
        "MAX_NEW_TOKENS = 256", "CHECKPOINT_EVERY = 32", 'REGIME = "legacy32"',
        'SCHEMES = "fp,u16,u8"', FLORES_SHA256, REPO_URL, '"selftest"', '"--regime"', '"--schemes"',
        '"--max-new-tokens"', '"--checkpoint-every"', '"--package-id"', '"--code-commit"',
        "google.colab import drive", "google.colab import files", "google.colab import runtime",
        "runtime.unassign()", "_maybe_unassign(", "COMMON_ZIP_VERIFIED",
        "run_manifest.json", "manifest.json", "LEAK_AUDIT_FAILED", "email", "hf_", "ghp_",
        "github_pat_", "AIza", "sk-", "_email_scope", "outputs.jsonl",
        "da17_all_", "da17_{pair}_{status}.zip", "time.sleep(15)", "DA17_SMOKE_",
        "Пара {idx} з 4", "лишилось ~{rem_h:.1f} год", "ABORT_RUN = True",
        "BATCH_LADDER = (24, 16, 12, 8, 6, 4, 2, 1)",
        "Підбираю розмір пакета (кілька хвилин)",
        "selected_batch_size", "batch.json", "DA17_SMOKE_BATCH_FAIL_GATE",
        "DA17_SMOKE_BATCH_OOM", "_old_{orig_commit[:8]}",
        "Знайшов дані від старої версії, відклав їх і починаю заново",
        "batch_select:{pair}:all_failed", '"batch_size": st.get("batch_size")',
        'BATCH_GATE_MODE = "harm_equivalence"', 'os.environ["DA17_BATCH_GATE_MODE"] = BATCH_GATE_MODE',
        '"--batch-gate-mode"', '"batch_gate_mode": BATCH_GATE_MODE',
        "kl_fp_scheme_batch_mean", "kl_fp_scheme_single_mean", "harm_ratio",
    ):
        if required not in joined:
            errs.append(f"notebook code missing required text: {required}")
    if re.search(r'"verdict"|bits_da17\.py",\s*"verdict"', joined):
        errs.append("verdict must not be run")
    idx_checkout = code[0].find('"checkout"')
    idx_exists = code[0].find('(REPO_DIR / "scripts/bits_da17.py").exists()')
    if idx_checkout < 0 or idx_exists < 0 or idx_checkout > idx_exists:
        errs.append("cell1 must git checkout before checking bits_da17.py exists")
    idx_pair_write = code[1].find('_write_zip_atomic(zip_path, files, extra, manifest_name="manifest.json")')
    idx_pair_cleanup = code[1].find('for old in DRIVE_ROOT.glob(f"da17_{pair}_*.zip")')
    if idx_pair_write < 0 or idx_pair_cleanup < 0 or idx_pair_write > idx_pair_cleanup:
        errs.append("pair zip cleanup must follow successful atomic write")
    idx_common_write = code[2].find('_write_zip_atomic(zip_path, files, extra, manifest_name="run_manifest.json")')
    idx_common_cleanup = code[2].find('for old in DRIVE_ROOT.glob("da17_all_*.zip")')
    if idx_common_write < 0 or idx_common_cleanup < 0 or idx_common_write > idx_common_cleanup:
        errs.append("common zip cleanup must follow successful atomic write")
    if "da17_{pair}_*.zip" in code[2]:
        errs.append("common zip must not embed per-pair zip files")
    idx_sync = code[2].find("os.sync()")
    idx_unassign = code[2].find("runtime.unassign()")
    if idx_sync < 0 or idx_unassign < 0 or idx_sync > idx_unassign:
        errs.append("os.sync must precede runtime.unassign")
    idx_flush = code[2].find("flush_and_unmount()")
    if idx_flush < 0 or idx_flush > idx_unassign:
        errs.append("drive.flush_and_unmount must precede runtime.unassign")
    _bad_print = "pr" + 'int("LEAK_AUDIT' + ': PASS"'
    if _bad_print in code[2] or _bad_print in code[1]:
        errs.append("LEAK_AUDIT PASS must be logged, not printed")
    if "_unassign_plan" not in code[2] or 'mode="delayed_30m"' not in code[2]:
        errs.append("delayed unassign guard missing")
    if '"--limit"' in joined and "DA17_SMOKE_LIMIT" not in joined:
        errs.append("smoke limit missing")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(NB_PATH))
    b.add_argument("--commit", default=TENZO_COMMIT)
    v = sub.add_parser("validate")
    v.add_argument("--path", default=str(NB_PATH))
    a = ap.parse_args()
    if a.cmd == "build":
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build_text(a.commit), encoding="utf-8")
        errs = validate_notebook(out)
        if errs:
            print("VALIDATION FAILED:")
            for e in errs:
                print(" -", e)
            return 1
        print(f"wrote {out}; validation OK")
        return 0
    errs = validate_notebook(pathlib.Path(a.path))
    if errs:
        print("VALIDATION FAILED:")
        for e in errs:
            print(" -", e)
        return 1
    print("validation OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
