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
TENZO_COMMIT = "ac96cf3eaafa2531572ef9cb58c7feb10478e376"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
REPO_URL = "https://github.com/catdlia/tenzo.git"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
OLD_WORD = "\u0432\u043b\u0430\u0441\u043d\u0438\u043a"  # escaped: script must not contain the literal

MARKDOWN = """# Переклад текстів стисненими моделями

Один простий блокнот для перекладу текстів стисненими моделями (для наукової статті) на Google Colab з відеокартою A100.

1. **Файл → Зберегти копію на Диску** (працюйте у своїй копії).
2. **Середовище виконання → Змінити тип середовища виконання → A100 GPU → Зберегти**.
3. **Середовище виконання → Виконати все** і дозволити доступ до Google Диска.
4. Надіслати підсумковий `.zip` Іллі (він завантажиться сам і збережеться на Диску в папці `tenzo_da17`).

Обірвалось — знову A100 і "Виконати все", продовжиться саме.

Орієнтовний час: ~26 год на A100 (можна за кілька разів); папка `tenzo_da17` на Диску.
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
TOTAL_UNITS_CAP = 320.0
CHECKPOINT_EVERY = 32
MAX_NEW_TOKENS = 256
REGIME = "legacy32"
SCHEMES = "fp,u16,u8"
PROMPT_EXAMPLES = 5

pair_order = ["7b", "9b", "4b", "llama2"]
pair_specs = {
    "7b": {
        "order": 1, "estimate_hours": 6.2, "estimate_units": 59, "plan_watchdog_units": 74,
        "probe_model": "mistral-7b", "probe_langs": ["deu", "pol"], "pair_langs": ["pol", "deu"],
        "models": {"bielik-7b": "pol", "leolm-7b": "deu"},
        "batch_40gb": 12, "batch_80gb": 24,
    },
    "9b": {
        "order": 2, "estimate_hours": 8.0, "estimate_units": 77, "plan_watchdog_units": 96,
        "probe_model": "gemma-2-9b-it", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"},
        "batch_40gb": 4, "batch_80gb": 8,
    },
    "4b": {
        "order": 3, "estimate_hours": 4.0, "estimate_units": 38, "plan_watchdog_units": 47,
        "probe_model": "gemma-3-4b-pt", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-4b": "ukr", "bggpt-4b": "bul"},
        "batch_40gb": 8, "batch_80gb": 16,
    },
    "llama2": {
        "order": 4, "estimate_hours": 7.8, "estimate_units": 75, "plan_watchdog_units": 94,
        "probe_model": "llama-2-7b", "probe_langs": ["pol", "deu"], "pair_langs": ["pol", "deu"],
        "models": {"qra-7b": "pol", "leolm-llama2-7b": "deu"},
        "batch_40gb": 8, "batch_80gb": 16,
    },
}
pair_titles = {
    "7b": "польська / німецька",
    "9b": "українська / болгарська",
    "4b": "українська / болгарська",
    "llama2": "польська / німецька",
}
TERMINAL_STATUSES = {"completed", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog",
                     "skipped_total_cap", "failed"}

DRIVE_ROOT = None
LOG_DIR = None
REPO_DIR = None
FLORES_DIR = None
FLORES_TAR = None
GPU_NAME = ""
TOTAL_VRAM_GB = 0.0
GPU_COUNT = 0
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
        ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0}
        sessions.append(ent)
    ent["started_utc"] = ent.get("started_utc") or SESSION_STARTED_UTC
    ent["elapsed_s"] = max(0.0, time.monotonic() - SESSION_START_MONOTONIC)
    total = sum(float(s.get("elapsed_s", 0.0)) for s in sessions)
    run_state["elapsed_seconds"] = total
    run_state["estimated_units"] = total / 3600.0 * UNITS_PER_HOUR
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
        "total_vram_gb": round(float(TOTAL_VRAM_GB), 3), "regime": REGIME,
        "code_commit": TENZO_COMMIT, "package_id": PACKAGE_ID,
        "python": PACKAGE_INFO.get("python"), "torch": PACKAGE_INFO.get("torch"),
        "cuda": PACKAGE_INFO.get("cuda"), "transformers": PACKAGE_INFO.get("transformers"),
        "sacrebleu": PACKAGE_INFO.get("sacrebleu"), "numpy": PACKAGE_INFO.get("numpy"),
        "accounting": "session_wall_time",
    }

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
    if GPU_COUNT != 1 or "A100" not in GPU_NAME or TOTAL_VRAM_GB < 30:
        _box("Потрібна одна відеокарта A100. Виберіть «Середовище виконання → Змінити тип середовища виконання → A100 GPU → Зберегти» і виконайте «Середовище виконання → Виконати все» ще раз.")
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
        run_state["total_vram_gb"] = round(float(TOTAL_VRAM_GB), 3)
        if not isinstance(run_state.get("pairs"), dict):
            run_state["pairs"] = {}
        if not isinstance(run_state.get("sessions"), list):
            run_state["sessions"] = []
        if not any(s.get("id") == SESSION_ID for s in run_state["sessions"]):
            run_state["sessions"].append({"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0})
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
        ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0}
        sessions.append(ent)
    if timer is not None and ent is not None:
        ent["elapsed_s"] = max(0.0, float(timer[1]) + max(0.0, time.monotonic() - float(timer[0])))
    total = sum(float(s.get("elapsed_s", 0.0)) for s in sessions)
    st["elapsed_seconds"] = total
    st["estimated_units"] = total / 3600.0 * UNITS_PER_HOUR
    st["accounting"] = "session_wall_time"
    return st

def _activate_pair_timer(pair, st):
    key = (pair, SESSION_ID)
    if key not in _PAIR_TIMERS:
        sessions = st.setdefault("sessions", [])
        ent = next((s for s in sessions if s.get("id") == SESSION_ID), None)
        if ent is None:
            ent = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0}
            sessions.append(ent)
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
    elif pct >= 5.0 and elapsed_s >= 60.0:
        rem_h = (elapsed_s / 3600.0) * (100.0 - pct) / pct
    else:
        rem_h = float(pair_specs[pair]["estimate_hours"]) * (1.0 - pct / 100.0)
    print(f"Пара {idx} з 4: {pair_titles[pair]} — {pct:.0f} %, лишилось ~{rem_h:.1f} год", flush=True)

def _run_cli_progress(args, log_name, pair, idx, st):
    log_path = LOG_DIR / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _activate_pair_timer(pair, st)
    _log(log_name, f"--- start session={SESSION_ID} {_utc()} ---")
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

def _after_cli_rc(pair, idx, st, rc, log_name, log_offset, phase):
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
    if _hf429(log_name, log_offset):
        _box("Сервіс моделей тимчасово обмежив запити (429). Зачекайте 10–15 хв і виконайте «Середовище виконання → Виконати все» ще раз; прогрес збережено на Google Диску.")
        return "paused_hf429"
    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): помилка під час {phase}. Деталі в логах на Google Диску; переходжу до наступної пари.")
    return "failed"

def _run_pair_workflow(pair, idx, st):
    out_root = _pair_out_root(pair)
    out_root.mkdir(parents=True, exist_ok=True)
    spec = pair_specs[pair]
    device = "cpu" if SMOKE else "cuda"
    max_new = int(os.environ.get("DA17_SMOKE_MAX_NEW_TOKENS", "4")) if SMOKE else MAX_NEW_TOKENS
    ckpt = int(os.environ.get("DA17_SMOKE_CHECKPOINT_EVERY", "2")) if SMOKE else CHECKPOINT_EVERY
    if SMOKE:
        batch = int(os.environ.get("DA17_SMOKE_BATCH_SIZE", "1"))
    else:
        batch = int(spec["batch_40gb"] if TOTAL_VRAM_GB < 70 else spec["batch_80gb"])
    def common_args(model, split, langs):
        a = ["run", "--model", model, "--langs", ",".join(langs), "--schemes", SCHEMES,
             "--split", split, "--flores-dir", str(FLORES_DIR), "--out", str(out_root),
             "--device", device, "--regime", REGIME, "--batch-size", str(batch),
             "--max-new-tokens", str(max_new), "--checkpoint-every", str(ckpt),
             "--package-id", PACKAGE_ID, "--code-commit", TENZO_COMMIT]
        if SMOKE:
            a += ["--model-dir", os.environ.get("DA17_SMOKE_MODEL_DIR", ""),
                  "--limit", os.environ.get("DA17_SMOKE_LIMIT", "4")]
        return a

    if st.get("probe_completed") is not True:
        rem = _remaining_pair_seconds(pair, st)
        if rem <= 0.0:
            st["status"] = "stopped_watchdog"
            return "stopped_watchdog"
        log_name = f"pair_{pair}_probe.log"
        rc, log_offset = _run_cli_progress([*common_args(spec["probe_model"], "dev", spec["probe_langs"]),
                                "--max-seconds", f"{rem:.6f}"], log_name, pair, idx, st)
        res = _after_cli_rc(pair, idx, st, rc, log_name, log_offset, "проби")
        if res:
            return res
        low_force = SMOKE and pair in [x.strip() for x in os.environ.get("DA17_SMOKE_LOW_CHRF_PAIRS", "").split(",") if x.strip()]
        if low_force:
            chrf = {lang: 0.0 for lang in spec["probe_langs"]}
        elif not SMOKE:
            chrf = {}
            for lang in spec["probe_langs"]:
                mp = out_root / "dev" / spec["probe_model"] / "fp" / lang / "meta.json"
                if not mp.exists():
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): не знайдено результат проби; переходжу до наступної пари.")
                    return "failed"
                m_probe = _load_json(mp, {}) or {}
                if m_probe.get("regime") != REGIME:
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
        rc, log_offset = _run_cli_progress([*common_args(model_name, "devtest", spec["pair_langs"]),
                                "--max-seconds", f"{rem:.6f}"], log_name, pair, idx, st)
        res = _after_cli_rc(pair, idx, st, rc, log_name, log_offset, "основного прогону")
        if res:
            return res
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
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): немає метаданих клітинок; переходжу до наступної пари.")
        return "failed"
    gpu_names = set(str(m.get("gpu_name")) for m in metas)
    for m in metas:
        if m.get("regime") != REGIME or m.get("package_id") != PACKAGE_ID or m.get("code_commit") != TENZO_COMMIT:
            _box(f"Пара {idx} з 4 ({pair_titles[pair]}): метадані клітинок не збігаються з режимом/пакетом; переходжу до наступної пари.")
            return "failed"
    if len(gpu_names) != 1 or (not SMOKE and gpu_names != {GPU_NAME}):
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): клітинки пораховані на різних відеокартах; переходжу до наступної пари.")
        return "failed"
    expected_cells = 3 * len(spec["probe_langs"]) + 3 * len(spec["models"]) * len(spec["pair_langs"])
    if len(metas) != expected_cells:
        _box(f"Пара {idx} з 4 ({pair_titles[pair]}): очікувалося {expected_cells} клітинок, знайдено {len(metas)}; переходжу до наступної пари.")
        return "failed"
    return "completed"

def _collect_pair_logs(pair):
    out = {}
    if LOG_DIR is not None and LOG_DIR.exists():
        for p in sorted(LOG_DIR.iterdir()):
            if p.is_file() and (p.name.startswith(f"pair_{pair}_") or p.name in ("setup.log", "selftest.log")):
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
    for fname in ("watchdog_state.json", f"power_{pair}.json"):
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
        "FLORES_SHA256": FLORES_SHA256, "gpu_name": GPU_NAME, "regime": REGIME,
        "package_id": PACKAGE_ID, "accounting": "session_wall_time",
        "created_utc": _utc(), "sessions": st.get("sessions", []),
        "elapsed_seconds": float(st.get("elapsed_seconds", 0.0)),
        "estimated_units": float(st.get("estimated_units", 0.0)),
        "watchdog_units_limit": st.get("watchdog_units_limit"),
        "spent_before_units": float(st.get("spent_before_units", 0.0)),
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
                }
            orig_gpu = str(st.get("gpu_name") or "")
            status0 = str(st.get("status", "not_started"))
            if status0 in TERMINAL_STATUSES:
                if not (DRIVE_ROOT / f"da17_{pair}_{status0}.zip").exists():
                    _package_pair(pair, st)
                print(f"Пара {idx} з 4: {pair_titles[pair]} — уже завершена, пропускаю.", flush=True)
                continue

            if orig_gpu:
                orig_pkg = str(st.get("package_id") or "")
                orig_commit = str(st.get("TENZO_COMMIT") or "")
                if orig_pkg != PACKAGE_ID or orig_commit != TENZO_COMMIT:
                    st["status"] = "paused_env_mismatch"
                    _save_pair_state(pair, st)
                    _box(f"Пара {idx} з 4 ({pair_titles[pair]}): середовище виконання (пакет або версія коду) відрізняється від попередньої сесії. Напишіть Іллі; чекпойнт збережено, переходжу до наступної пари.")
                    continue

            st["pair"] = pair
            st["accounting"] = "session_wall_time"
            st["TENZO_COMMIT"] = TENZO_COMMIT
            st["package_id"] = PACKAGE_ID
            if orig_gpu and orig_gpu != GPU_NAME:
                st["status"] = "paused_gpu_mismatch"
                _save_pair_state(pair, st)
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}) уже запускалася на {orig_gpu}, а зараз доступна {GPU_NAME}. Перепідключіться до тієї самої моделі A100 або напишіть Іллі. Чекпойнт збережено; переходжу до наступної пари.")
                continue

            prev_pairs = pair_order[:idx - 1]
            spent_before = 0.0
            for prev in prev_pairs:
                pst = _load_json(_pair_state_path(prev), {}) or {}
                spent_before += float(pst.get("estimated_units", 0.0))
            st["spent_before_units"] = spent_before
            st["watchdog_units_limit"] = min(float(spec["plan_watchdog_units"]),
                                             max(0.0, TOTAL_UNITS_CAP - spent_before))
            if spent_before + float(spec["estimate_units"]) > TOTAL_UNITS_CAP or float(st["watchdog_units_limit"]) <= 0.0:
                st["status"] = "skipped_total_cap"
                _save_pair_state(pair, st)
                _package_pair(pair, st)
                continue
            if not orig_gpu:
                st["gpu_name"] = GPU_NAME
            st["status"] = "running"
            _activate_pair_timer(pair, st)
            _save_pair_state(pair, st)
            _log(f"pair_{pair}.log", f"start pair={pair} session={SESSION_ID} gpu={GPU_NAME} spent_before={spent_before}")
            try:
                final_status = _run_pair_workflow(pair, idx, st)
            except Exception:
                _log(f"pair_{pair}.log", traceback.format_exc())
                final_status = "failed"
                _box(f"Пара {idx} з 4 ({pair_titles[pair]}): неочікувана помилка; деталі в логах на Google Диску; переходжу до наступної пари.")
            _tick_pair(pair, st)
            _PAIR_TIMERS.pop((pair, SESSION_ID), None)
            if final_status == "paused_session":
                st["status"] = "paused"
                _save_pair_state(pair, st)
                SESSION_PAUSED = True
                print("Сесію зупинено на межі батча (код 42); прогрес збережено на Google Диску. Виберіть A100 і виконайте «Середовище виконання → Виконати все» ще раз.", flush=True)
                break
            st["status"] = final_status
            _save_pair_state(pair, st)
            _package_pair(pair, st)
            _save_pair_state(pair, st)
        _save_run_state()
    except Exception:
        _log("setup.log", traceback.format_exc())
        _box("Сталася неочікувана помилка під час виконання. Деталі в логах на Google Диску; напишіть Іллі.")
'''

CELL3 = r'''#@title Пакування і завершення
def _maybe_unassign(abort_run, smoke_mode, pair_statuses, zip_ok):
    if abort_run or smoke_mode or not zip_ok:
        return False
    if not isinstance(pair_statuses, dict) or set(pair_statuses.keys()) != set(pair_order):
        return False
    if not all(pair_statuses.get(p) in TERMINAL_STATUSES for p in pair_order):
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
    print("Сесію зупинено; прогрес збережено на Google Диску. Виберіть A100 і виконайте «Середовище виконання → Виконати все» ще раз.", flush=True)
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
                "zip": st.get("zip"), "zip_sha256": st.get("zip_sha256"),
            }
        utc_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        zip_path = DRIVE_ROOT / f"da17_all_{utc_tag}.zip"
        extra = {
            "created_utc": _utc(), "TENZO_COMMIT": TENZO_COMMIT, "FLORES_SHA256": FLORES_SHA256,
            "gpu_name": GPU_NAME, "regime": REGIME, "package_id": PACKAGE_ID,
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
        print("LEAK_AUDIT: PASS", flush=True)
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
        _maybe_unassign(ABORT_RUN, SMOKE, statuses, COMMON_ZIP_VERIFIED)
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
    for required in ("Файл → Зберегти копію на Диску", "A100 GPU", "Середовище виконання → Виконати все",
                     "Іллі", "tenzo_da17", "~26 год",
                     "перекладу текстів стисненими моделями (для наукової статті)"):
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
        "SESSION_START_MONOTONIC = time.monotonic()", "TOTAL_UNITS_CAP = 320.0",
        "UNITS_PER_HOUR = 9.59", '"session_wall_time"', "run_state.json", "watchdog_state.json",
        "sessions", "pair_order = [\"7b\", \"9b\", \"4b\", \"llama2\"]",
        '"estimate_units": 59', '"estimate_units": 77', '"estimate_units": 38', '"estimate_units": 75',
        '"plan_watchdog_units": 74', '"plan_watchdog_units": 96', '"plan_watchdog_units": 47',
        '"plan_watchdog_units": 94', "skipped_total_cap", "paused_gpu_mismatch", "paused_hf429",
        "paused_env_mismatch", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog", "failed",
        "orig_pkg", "orig_commit", "log_offset", "os.fsync", "os.sync", "flush_and_unmount",
        "_PAIR_TIMERS.pop", "expected_cells", "Підготовка середовища (1–2 хв)...",
        "Підготовка завершена. Переходжу до 4 пар перекладу.", "уже завершена, пропускаю",
        "(elapsed_s / 3600.0) * (100.0 - pct) / pct",
        "MAX_NEW_TOKENS = 256", "CHECKPOINT_EVERY = 32", 'REGIME = "legacy32"',
        'SCHEMES = "fp,u16,u8"', FLORES_SHA256, REPO_URL, '"selftest"', '"--regime"', '"--schemes"',
        '"--max-new-tokens"', '"--checkpoint-every"', '"--package-id"', '"--code-commit"',
        "google.colab import drive", "google.colab import files", "google.colab import runtime",
        "runtime.unassign()", "_maybe_unassign(", "COMMON_ZIP_VERIFIED",
        "run_manifest.json", "manifest.json", "LEAK_AUDIT_FAILED", "email", "hf_", "ghp_",
        "github_pat_", "AIza", "sk-", "_email_scope", "outputs.jsonl",
        "da17_all_", "da17_{pair}_{status}.zip", "time.sleep(15)", "DA17_SMOKE_",
        "Пара {idx} з 4", "лишилось ~{rem_h:.1f} год", "ABORT_RUN = True",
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
    if idx_flush < 0 or idx_flush > idx_unassign:
        errs.append("drive.flush_and_unmount must precede runtime.unassign")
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
