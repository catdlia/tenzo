#!/usr/bin/env python3
"""Deterministic builder and validator for notebooks/da17_friends_legacy32.ipynb.

Usage:
  python3 scripts/build_da17_friends_nb.py build
  python3 scripts/build_da17_friends_nb.py validate
  python3 scripts/build_da17_friends_nb.py build --out PATH

The notebook is self-contained for Colab A100 friends: fixed public commit checkout,
FLORES-200 SHA-256, legacy32 probe -> power -> main watchdog runs, one zip + leak audit.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks/da17_friends_legacy32.ipynb"
GUIDE_PATH = ROOT / "notebooks/DA17_FRIENDS_GUIDE_UK.md"
TENZO_COMMIT = "b1eafaf1515ad492c3fd5944a38ff856d9e5f3ed"
REPO_URL = "https://github.com/catdlia/tenzo.git"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
UNITS_PER_HOUR = 9.59

PAIR_CONFIG = {
    "7b": {
        "probe_model": "mistral-7b", "probe_langs": ["deu", "pol"], "pair_langs": ["pol", "deu"],
        "models": {"bielik-7b": "pol", "leolm-7b": "deu"},
        "max_hours": 6.5, "max_units": 62.5,
        "batch_40gb": 12, "batch_80gb": 24,
    },
    "9b": {
        "probe_model": "gemma-2-9b-it", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"},
        "max_hours": 6.5, "max_units": 62.5,
        "batch_40gb": 4, "batch_80gb": 8,
    },
    "4b": {
        "probe_model": "gemma-3-4b-pt", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-4b": "ukr", "bggpt-4b": "bul"},
        "max_hours": 6.5, "max_units": 62.5,
        "batch_40gb": 8, "batch_80gb": 16,
    },
    "llama2": {
        "probe_model": "llama-2-7b", "probe_langs": ["pol", "deu"], "pair_langs": ["pol", "deu"],
        "models": {"qra-7b": "pol", "leolm-llama2-7b": "deu"},
        "max_hours": 6.5, "max_units": 62.5,
        "batch_40gb": 8, "batch_80gb": 16,
    },
}

MODEL_REPOS = {
    "mistral-7b": ("mistralai/Mistral-7B-v0.1", "probe 7b"),
    "bielik-7b": ("speakleash/Bielik-7B-v0.1", "sibling 7b"),
    "leolm-7b": ("LeoLM/leo-mistral-hessianai-7b", "sibling 7b"),
    "gemma-2-9b-it": ("unsloth/gemma-2-9b-it", "probe 9b"),
    "mamaylm-9b": ("INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1", "sibling 9b"),
    "bggpt-9b": ("INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0", "sibling 9b"),
    "gemma-3-4b-pt": ("unsloth/gemma-3-4b-pt", "probe 4b"),
    "mamaylm-4b": ("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "sibling 4b"),
    "bggpt-4b": ("INSAIT-Institute/BgGPT-Gemma-3-4B-IT", "sibling 4b"),
    "llama-2-7b": ("NousResearch/Llama-2-7b-hf", "probe llama2"),
    "qra-7b": ("OPI-PG/Qra-7b", "sibling llama2"),
    "leolm-llama2-7b": ("LeoLM/leo-hessianai-7b", "sibling llama2"),
}


def top_markdown() -> str:
    rows = []
    for pair, cfg in PAIR_CONFIG.items():
        for model, repo_info in [(cfg["probe_model"], MODEL_REPOS[cfg["probe_model"]])]:
            rows.append(f"| {pair} | {model} (проба) | `{repo_info[0]}` | Ні (gated=False) |")
        for model in cfg["models"]:
            repo = MODEL_REPOS[model][0]
            rows.append(f"| {pair} | {model} (брат) | `{repo}` | Ні (gated=False) |")
    table = "\n".join(rows)
    return f"""# D-A17: запуск пари «братів» на Colab A100 (`legacy32`)

## Що зробити (6 кроків)

1. Відкрийте цей блокнот у Colab.
2. Виберіть GPU **A100**: `Runtime` → `Change runtime type` → `A100 GPU`.
3. За потреби (ліміти HF Hub) додайте `HF_TOKEN` у **Colab Secrets** (🔑). Токен читається лише з `google.colab.userdata.get("HF_TOKEN")`, ніколи не друкується і не пишеться у файли; без нього теж можна запускати поточні відкриті моделі.
4. У клітинці 1 у першому рядку вкажіть `PAIR` (`"7b"`, `"9b"`, `"4b"` або `"llama2"`). У клітинці 1 є словник `PAIR_CONFIG` з позначкою `SYNC WITH core_38_friends PLAN`; у ньому зараз орієнтовні межі годин/units з `PLAN.md` §21/§23, точні значення буде оновлено від `core_38_friends`. Опційно увімкніть `USE_GOOGLE_DRIVE = True` для збереження при обривах.
5. Натисніть **Execute all** (`Runtime` → `Run all`). Клітинка 4 сама робить проба (`dev`) → `power` → (якщо проба пройшла) основне (`devtest`); `verdict` не запускається. Сторож може зупинити запуск із кодом 42 — тоді просто повторно запустіть клітинку 4 (стан і `.partial.jsonl` зберігаються).
6. Після завершення клітинка 5 створить **один** `da17_<PAIR>_<status>_<UTC>.zip` і почне його завантаження; надішліть цей `.zip` власнику.

## Пари, моделі та ліцензії на HF

| Пара | Модель | HF repository | Чи потрібна ліцензія на HF |
|---|---|---|---|
{table}

Примітка: усі 12 поточних моделей `BM.MODELS` мають `gated=False, private=False` (перевірено на HF API); `HF_TOKEN` рекомендовано лише проти лімітів запитів Hub. Якщо план `core` додасть обмежені моделі, таблицю буде оновлено. Один запуск = одна пара; не запускайте кілька пар одночасно.
"""


CELL1 = f'''PAIR = "7b"

# SYNC WITH core_38_friends PLAN
# Provisional values from PLAN.md §21/§23; replace thresholds/order/hours/units when core_38_friends arrives.
TENZO_COMMIT = "{TENZO_COMMIT}"
REPO_URL = "{REPO_URL}"
FLORES_URL = "{FLORES_URL}"
FLORES_SHA256 = "{FLORES_SHA256}"
UNITS_PER_HOUR = {UNITS_PER_HOUR}
CHECKPOINT_EVERY = 32
SMOKE_MODE = False
USE_GOOGLE_DRIVE = False
DRIVE_DIR = "/content/drive/MyDrive/tenzo_da17"

PAIR_CONFIG = {json.dumps(PAIR_CONFIG, ensure_ascii=False, indent=4)}

import hashlib, json, logging, os, pathlib, re, shutil, subprocess, sys, time, urllib.request, zipfile
from datetime import datetime, timezone

if PAIR not in PAIR_CONFIG:
    raise ValueError(f"Невідома пара: {{PAIR!r}}. Допустимі: {{sorted(PAIR_CONFIG)}}")
PC = PAIR_CONFIG[PAIR]
if SMOKE_MODE:
    GPU_TOTAL_GB = 0.0
    BATCH_SIZE = 1
    CHECKPOINT_EVERY = int(os.environ.get("DA17_SMOKE_CHECKPOINT_EVERY", "2"))
    OUT_ROOT = pathlib.Path(os.environ.get("DA17_SMOKE_WORKDIR", "/tmp/opencode/da17_smoke")) / f"da17_{{PAIR}}"
else:
    try:
        import torch
        GPU_TOTAL_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    except Exception:
        GPU_TOTAL_GB = 0.0
    BATCH_SIZE = PC["batch_40gb"] if GPU_TOTAL_GB < 70 else PC["batch_80gb"]
    OUT_ROOT = pathlib.Path("/content/da17_friends") / f"da17_{{PAIR}}"
'''


CELL2 = '''# Перевірка A100 + оцінка бюджету + безпечний HF_TOKEN
if not SMOKE_MODE:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Потрібен GPU A100: CUDA недоступна. Виберіть Runtime → Change runtime type → A100 GPU. Зупинка до завантаження моделей.")
    gpu_name = torch.cuda.get_device_name(0)
    if "A100" not in gpu_name:
        raise RuntimeError(f"Потрібен GPU A100, а обрано: {gpu_name}. Зупинка до завантаження моделей.")
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_vram_gb < 30:
        raise RuntimeError(f"Замало VRAM для A100-режиму: {total_vram_gb:.1f} GB")
else:
    gpu_name = "SMOKE_CPU"
    total_vram_gb = 0.0

if USE_GOOGLE_DRIVE and not SMOKE_MODE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT_ROOT = pathlib.Path(DRIVE_DIR) / f"da17_{PAIR}"

OUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_DIR = OUT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_HF_TOKEN_VALUE = ""
if not SMOKE_MODE:
    try:
        from google.colab import userdata
        _tok = userdata.get("HF_TOKEN")
        if _tok:
            _HF_TOKEN_VALUE = str(_tok)
    except Exception:
        _HF_TOKEN_VALUE = ""
if _HF_TOKEN_VALUE:
    os.environ["HF_TOKEN"] = _HF_TOKEN_VALUE

class _ScrubFilter(logging.Filter):
    def filter(self, record):
        try:
            msg = record.getMessage()
            if _HF_TOKEN_VALUE and _HF_TOKEN_VALUE in msg:
                record.msg = msg.replace(_HF_TOKEN_VALUE, "[REDACTED]")
                record.args = ()
        except Exception:
            pass
        return True

for _h in list(logging.getLogger().handlers):
    _h.addFilter(_ScrubFilter())
for _name in ("huggingface_hub", "transformers", "tenacity"):
    logging.getLogger(_name).addFilter(_ScrubFilter())

_free_gb = shutil.disk_usage(str(OUT_ROOT)).free / 1e9 if hasattr(shutil, "disk_usage") else -1.0
print(f"PAIR={PAIR} gpu={gpu_name} VRAM={total_vram_gb:.1f} GB batch_size={BATCH_SIZE}")
print(f"HF_TOKEN: {'present' if _HF_TOKEN_VALUE else 'absent'}")
_pair_budget_sec = min(PC["max_hours"] * 3600.0, PC["max_units"] / UNITS_PER_HOUR * 3600.0)
print(f"Оцінка пари: {PC['max_hours']:.2f} год A100 / {PC['max_units']:.1f} units (межа сторожa; {UNITS_PER_HOUR} units/год)")
print(f"Сторож: до {_pair_budget_sec:.0f} с; вільно на диску: {_free_gb:.1f} GB")
print(f"OUT_ROOT={OUT_ROOT}")
'''


CELL3 = '''# Фіксований checkout + залежності + FLORES-200 SHA-256 + selftest
if SMOKE_MODE:
    REPO_DIR = pathlib.Path(os.environ.get("DA17_SMOKE_REPO", str(pathlib.Path.cwd())))
    FLORES_DIR = pathlib.Path(os.environ.get("DA17_SMOKE_FLORES_DIR", str(pathlib.Path.home() / "tenzo-refs/datasets/flores200")))
    flores_tgz = FLORES_DIR / "flores200_dataset.tar.gz"
    if not (REPO_DIR / "scripts/bits_da17.py").exists():
        raise RuntimeError(f"SMOKE_REPO не містить scripts/bits_da17.py: {REPO_DIR}")
    if not flores_tgz.exists():
        raise RuntimeError(f"SMOKE_FLORES не містить flores200_dataset.tar.gz: {FLORES_DIR}")
else:
    REPO_DIR = pathlib.Path("/content/da17_friends/code")
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    if not (REPO_DIR / ".git").exists():
        subprocess.run(["git", "init", "-q", str(REPO_DIR)], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "remote", "remove", "origin"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "-C", str(REPO_DIR), "remote", "add", "origin", REPO_URL], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", "origin", TENZO_COMMIT], check=True)
    subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
    head = subprocess.check_output(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], text=True).strip()
    if head != TENZO_COMMIT:
        raise RuntimeError(f"HEAD {head} != TENZO_COMMIT {TENZO_COMMIT}")
    FLORES_DIR = pathlib.Path("/content/da17_friends/flores200")
    FLORES_DIR.mkdir(parents=True, exist_ok=True)
    flores_tgz = FLORES_DIR / "flores200_dataset.tar.gz"
    if not flores_tgz.exists():
        print("Завантаження FLORES-200...")
        urllib.request.urlretrieve(FLORES_URL, str(flores_tgz))

h = hashlib.sha256(flores_tgz.read_bytes()).hexdigest()
if h != FLORES_SHA256:
    if not SMOKE_MODE:
        flores_tgz.unlink(missing_ok=True)
        urllib.request.urlretrieve(FLORES_URL, str(flores_tgz))
        h = hashlib.sha256(flores_tgz.read_bytes()).hexdigest()
    if h != FLORES_SHA256:
        raise RuntimeError(f"FLORES-200 SHA-256 mismatch: {h} != {FLORES_SHA256}")
print(f"FLORES-200 SHA-256 OK: {h}")

try:
    import sacrebleu  # noqa: F401
except Exception:
    if SMOKE_MODE:
        raise
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"], check=True)

if not (SMOKE_MODE and os.environ.get("DA17_SMOKE_SKIP_SELFTEST", "0") == "1"):
    _st = subprocess.run([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), "selftest"], cwd=str(REPO_DIR))
    if _st.returncode != 0:
        raise RuntimeError("bits_da17.py selftest failed")
print("selftest PASS")
'''


CELL4 = '''# Прогін пари під сторожем: Probe -> power -> Main (verdict не запускається)
WATCHDOG_PATH = OUT_ROOT / "watchdog_state.json"
POWER_PATH = OUT_ROOT / f"power_{PAIR}.json"

def _save_state(st):
    tmp = WATCHDOG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\\n", encoding="utf-8")
    tmp.replace(WATCHDOG_PATH)

def _load_state():
    if WATCHDOG_PATH.exists():
        st = json.loads(WATCHDOG_PATH.read_text(encoding="utf-8"))
    else:
        st = {"pair": PAIR, "elapsed_seconds": 0.0, "estimated_units": 0.0,
              "max_hours": PC["max_hours"], "max_units": PC["max_units"],
              "runs": 0, "status": "not_started"}
    if st.get("pair") != PAIR:
        raise RuntimeError(f"watchdog_state pair mismatch: {st.get('pair')} != {PAIR}")
    st.setdefault("elapsed_seconds", 0.0)
    st.setdefault("estimated_units", 0.0)
    st.setdefault("runs", 0)
    st["TENZO_COMMIT"] = TENZO_COMMIT
    return st

def _remaining_seconds(st):
    budget = min(PC["max_hours"] * 3600.0, PC["max_units"] / UNITS_PER_HOUR * 3600.0)
    return max(0.0, budget - float(st.get("elapsed_seconds", 0.0)))

def _cli_limit(st):
    rem = _remaining_seconds(st)
    if SMOKE_MODE and os.environ.get("DA17_SMOKE_MAX_SECONDS"):
        rem = min(rem, max(0.0, float(os.environ["DA17_SMOKE_MAX_SECONDS"])))
    return rem

def _run_cli(st, args, log_name):
    t0 = time.time()
    log_path = LOG_DIR / log_name
    with open(log_path, "ab") as lf:
        p = subprocess.run([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), *args],
                           cwd=str(REPO_DIR), stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())
    elapsed = time.time() - t0
    st["elapsed_seconds"] = float(st.get("elapsed_seconds", 0.0)) + elapsed
    st["estimated_units"] = st["elapsed_seconds"] / 3600.0 * UNITS_PER_HOUR
    st["runs"] = int(st.get("runs", 0)) + 1
    st["last_log"] = log_name
    st["last_rc"] = int(p.returncode)
    _save_state(st)
    return int(p.returncode)

def run_cell4():
    st = _load_state()
    if st.get("status") == "completed":
        print(f"PAIR={PAIR}: уже completed")
        return "completed"
    if _remaining_seconds(st) <= 0.0:
        st["status"] = "stopped_budget"
        _save_state(st)
        print(f"PAIR={PAIR}: бюджет вичерпано, зупинка")
        return "stopped_budget"
    device = "cpu" if SMOKE_MODE else "cuda"
    max_new = int(os.environ.get("DA17_SMOKE_MAX_NEW_TOKENS", "4")) if SMOKE_MODE else 256
    smoke_model = os.environ.get("DA17_SMOKE_MODEL_DIR", "")
    smoke_limit = int(os.environ.get("DA17_SMOKE_LIMIT", "4"))
    def common_args(model_name, split, langs, limit_override=None):
        a = ["--model", model_name, "--langs", ",".join(langs), "--schemes", "fp,u16,u8",
             "--split", split, "--flores-dir", str(FLORES_DIR), "--out", str(OUT_ROOT),
             "--device", device, "--regime", "legacy32", "--batch-size", str(BATCH_SIZE),
             "--max-new-tokens", str(max_new), "--checkpoint-every", str(CHECKPOINT_EVERY)]
        if SMOKE_MODE:
            a += ["--model-dir", smoke_model, "--limit", str(limit_override if limit_override is not None else smoke_limit)]
        return a

    probe_model = PC["probe_model"]
    probe_langs = list(PC["probe_langs"])
    log_name = f"probe_{probe_model}.log"
    lim = _cli_limit(st)
    if lim <= 0.0:
        st["status"] = "paused"
        _save_state(st)
        return "paused"
    rc = _run_cli(st, ["run", *common_args(probe_model, "dev", probe_langs), "--max-seconds", f"{lim:.6f}"], log_name)
    if rc == 42:
        st["status"] = "paused"
        _save_state(st)
        print("PAIR: сторож зупинив probe (exit 42); перезапустіть клітинку 4 для продовження")
        return "paused"
    if rc != 0:
        raise RuntimeError(f"probe run failed rc={rc}; див. {LOG_DIR / log_name}")
    if not SMOKE_MODE:
        for lang in probe_langs:
            mp = OUT_ROOT / "dev" / probe_model / "fp" / lang / "meta.json"
            if not mp.exists():
                raise RuntimeError(f"missing probe meta: {mp}")
            chrf_fp = json.loads(mp.read_text(encoding="utf-8")).get("chrf_fp", 0.0)
            if chrf_fp < PC.get("probe_chrf_fp_min", 20.0):
                st["status"] = "stopped_probe_chrf"
                _save_state(st)
                print(f"PAIR: probe chrF_fp={chrf_fp:.2f} < 20 для {lang} -> стоп")
                return "stopped_probe_chrf"
    if SMOKE_MODE:
        POWER_PATH.write_text(json.dumps({"pair": PAIR, "smoke": True,
            "power": {"u16": {"probability": 1.0, "threshold": 0.8, "pass_": True},
                      "u8": {"probability": 1.0, "threshold": 0.8, "pass_": True}}},
            ensure_ascii=False, indent=1) + "\\n", encoding="utf-8")
    else:
        if not POWER_PATH.exists():
            _rcp = subprocess.run([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), "power",
                                   "--probe-root", str(OUT_ROOT), "--pair", PAIR, "--flores-dir", str(FLORES_DIR),
                                   "--out", str(POWER_PATH)], cwd=str(REPO_DIR), env=os.environ.copy())
            if _rcp.returncode != 0:
                raise RuntimeError("bits_da17.py power failed")
    pw = json.loads(POWER_PATH.read_text(encoding="utf-8"))
    if not pw.get("power", {}).get("u8", {}).get("pass_"):
        st["status"] = "stopped_no_power"
        _save_state(st)
        print("PAIR: u8 power < 0.8 -> стоп")
        return "stopped_no_power"
    for model_name in PC["models"]:
        lim = _cli_limit(st)
        if lim <= 0.0:
            st["status"] = "paused"
            _save_state(st)
            print("PAIR: час/бюджет вичерпано перед main; перезапустіть клітинку 4")
            return "paused"
        log_name = f"main_{model_name}.log"
        rc = _run_cli(st, ["run", *common_args(model_name, "devtest", list(PC["pair_langs"])),
                           "--max-seconds", f"{lim:.6f}"], log_name)
        if rc == 42:
            st["status"] = "paused"
            _save_state(st)
            print(f"PAIR: сторож зупинив main {model_name} (exit 42); перезапустіть клітинку 4")
            return "paused"
        if rc != 0:
            raise RuntimeError(f"main run failed for {model_name} rc={rc}; див. {LOG_DIR / log_name}")
    st["status"] = "completed"
    _save_state(st)
    print(f"PAIR={PAIR}: completed, elapsed={st['elapsed_seconds']:.1f}s, units~{st['estimated_units']:.1f}")
    return "completed"

RUN_STATUS = run_cell4()
'''


CELL5 = '''# Один zip + manifest + run_env + очищені логи + автоматичний аудит витоків
def run_cell5():
    import tempfile
    st = json.loads(WATCHDOG_PATH.read_text(encoding="utf-8")) if WATCHDOG_PATH.exists() else {"status": globals().get("RUN_STATUS", "unknown")}
    status = str(st.get("status", globals().get("RUN_STATUS", "unknown")))
    token_b = _HF_TOKEN_VALUE.encode("utf-8") if _HF_TOKEN_VALUE else b""

    def _scrub(data, rel):
        if token_b:
            data = data.replace(token_b, b"[REDACTED]")
        return data

    def _pkgver(name):
        try:
            mod = __import__(name)
            return str(getattr(mod, "__version__", "unknown"))
        except Exception:
            return "not installed"

    run_env = {
        "pair": PAIR, "smoke_mode": bool(SMOKE_MODE), "gpu_name": gpu_name,
        "total_vram_gb": round(float(total_vram_gb), 3),
        "python": sys.version.split()[0],
        "torch": _pkgver("torch"), "cuda": getattr(__import__("torch").version, "cuda", None) if _pkgver("torch") != "not installed" else None,
        "transformers": _pkgver("transformers"), "sacrebleu": _pkgver("sacrebleu"),
        "numpy": _pkgver("numpy"),
    }
    stage = pathlib.Path(tempfile.mkdtemp(prefix="da17_pkg_", dir=str(OUT_ROOT.parent)))
    try:
        files = {}
        for base_name in ("dev", "devtest"):
            base = OUT_ROOT / base_name
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file():
                        rel = str(p.relative_to(OUT_ROOT))
                        files[rel] = _scrub(p.read_bytes(), rel)
        for fname in ("watchdog_state.json", f"power_{PAIR}.json"):
            p = OUT_ROOT / fname
            if p.exists():
                files[fname] = _scrub(p.read_bytes(), fname)
        if LOG_DIR.exists():
            for p in sorted(LOG_DIR.iterdir()):
                if p.is_file():
                    rel = f"logs/{p.name}"
                    files[rel] = _scrub(p.read_bytes(), rel)
        env_bytes = (json.dumps(run_env, ensure_ascii=False, indent=1) + "\\n").encode("utf-8")
        files["run_env.json"] = env_bytes

        patterns = {
            "hf_": re.compile(rb"hf_[A-Za-z0-9]{8,}"),
            "ghp_": re.compile(rb"ghp_[A-Za-z0-9]{8,}"),
            "github_pat_": re.compile(rb"github_pat_[A-Za-z0-9_]{10,}"),
            "AIza": re.compile(rb"AIza[0-9A-Za-z_-]{10,}"),
            "sk-": re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
            "email": re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}"),
        }
        leaks = []
        for rel, data in sorted(files.items()):
            if token_b and token_b in data:
                leaks.append((rel, "HF_TOKEN_VALUE"))
            for name, pat in patterns.items():
                m = pat.search(data)
                if m:
                    leaks.append((rel, name))
        manifest_files = {}
        for rel, data in sorted(files.items()):
            manifest_files[rel] = hashlib.sha256(data).hexdigest()
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {"pair": PAIR, "status": status, "TENZO_COMMIT": TENZO_COMMIT,
                    "FLORES_SHA256": FLORES_SHA256, "created_utc": created,
                    "smoke_mode": bool(SMOKE_MODE), "files": manifest_files}
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\\n").encode("utf-8")
        for name, pat in patterns.items():
            if pat.search(manifest_bytes):
                leaks.append(("manifest.json", name))
        if token_b and token_b in manifest_bytes:
            leaks.append(("manifest.json", "HF_TOKEN_VALUE"))
        if leaks:
            raise RuntimeError(f"LEAK AUDIT FAILED: {leaks}")
        (stage / "manifest.json").write_bytes(manifest_bytes)
        utc_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for old in OUT_ROOT.parent.glob(f"da17_{PAIR}_*.zip"):
            old.unlink()
        zip_path = OUT_ROOT.parent / f"da17_{PAIR}_{status}_{utc_tag}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel in sorted(files):
                zf.write(stage / rel, rel)
            zf.write(stage / "manifest.json", "manifest.json")
        print(f"LEAK_AUDIT: PASS")
        print(f"ZIP: {zip_path}")
        print(f"MANIFEST_SHA256: {hashlib.sha256(manifest_bytes).hexdigest()}")
        print(f"ZIP_SHA256: {hashlib.sha256(zip_path.read_bytes()).hexdigest()}")
        if not SMOKE_MODE:
            try:
                from google.colab import files as _colab_files
                _colab_files.download(str(zip_path))
            except Exception as e:
                print(f"Colab download недоступний: {e}; завантажте {zip_path} вручну")
        return {"zip": str(zip_path), "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
                "leak_audit": "PASS", "status": status}
    finally:
        shutil.rmtree(stage, ignore_errors=True)

PACKAGE_RESULT = run_cell5()
'''


def build_notebook(commit: str = TENZO_COMMIT) -> dict:
    c1 = CELL1.replace(TENZO_COMMIT, commit)
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": top_markdown().splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c1.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL2.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL3.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL4.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": CELL5.splitlines(keepends=True)},
    ]
    for i, c in enumerate(cells):
        c["id"] = f"da17-friends-{i}"
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python", "version": "3"}, "colab": {"provenance": []}},
        "nbformat": 4, "nbformat_minor": 5,
    }


def build_text(commit: str = TENZO_COMMIT) -> str:
    return json.dumps(build_notebook(commit), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def guide_text() -> str:
    return """# D-A17: інструкція для друзів (Colab A100, legacy32)

1. Відкрийте `notebooks/da17_friends_legacy32.ipynb` у Colab.
2. Виберіть **GPU A100** (`Runtime` → `Change runtime type` → `A100 GPU`).
3. За бажанням додайте `HF_TOKEN` у **Colab Secrets** (🔑) — він читається лише з `google.colab.userdata`, не друкується і не потрапляє в zip. Для поточних 12 відкритих моделей (`gated=False`) токен не обов'язковий; рекомендований лише проти лімітів HF Hub.
4. У клітинці 1 перший рядок — `PAIR = "7b"` (або `"9b"`, `"4b"`, `"llama2"`). Словник `PAIR_CONFIG` має позначку `SYNC WITH core_38_friends PLAN`; зараз у ньому орієнтовні межі годин/units, їх буде оновлено після `core_38_friends`. За бажанням увімкніть `USE_GOOGLE_DRIVE = True` для збереження при обривах.
5. Запустіть `Run all`. Клітинка 4 виконує: проба (`dev`) → `power` → (якщо u8 power ≥ 0.8 і chrF_fp ≥ 20) основне (`devtest`) для обох моделей пари. `verdict` не запускається. Якщо сторож зупинив запуск (exit 42), просто повторно запустіть клітинку 4; `watchdog_state.json` і `.partial.jsonl` збережуть прогрес.
6. Клітинка 5 створює один `da17_<PAIR>_<status>_<UTC>.zip`, перевіряє всі файли на витоки токенів/email і починає завантаження. Надішліть цей `.zip` власнику. Не запускайте кілька пар в одному акаунті одночасно.

`SMOKE_MODE = True` призначено лише для локального CPU-димовика на крихітній моделі; друзі залишають `SMOKE_MODE = False`.
"""


def validate_notebook(path: pathlib.Path = NB_PATH) -> list[str]:
    errs = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"invalid JSON: {e}"]
    if nb.get("nbformat") != 4 or nb.get("nbformat_minor") != 5:
        errs.append("unexpected nbformat")
    cells = nb.get("cells", [])
    if len(cells) != 6:
        errs.append(f"expected 6 cells, got {len(cells)}")
        return errs
    if cells[0].get("cell_type") != "markdown" or cells[1].get("cell_type") != "code":
        errs.append("cell 0 must be markdown and cells 1-5 code")
    if any(c.get("cell_type") != "code" for c in cells[1:]):
        errs.append("cells 1-5 must be code")
    text_all = "\n".join("".join(c.get("source", [])) for c in cells)
    for forbidden in ("claude/", "agent2/", "master", "release/"):
        if forbidden in text_all:
            errs.append(f"forbidden private-branch/reference string in notebook: {forbidden}")
    md = "".join(cells[0].get("source", []))
    for repo, _ in MODEL_REPOS.values():
        if repo not in md:
            errs.append(f"markdown table missing repo {repo}")
    if "gated=False" not in md or "6 кроків" not in md:
        errs.append("markdown missing license note or 6 steps")
    code = ["".join(c.get("source", [])) for c in cells[1:]]
    for i, src in enumerate(code, 1):
        try:
            compile(src, f"cell{i}", "exec")
        except SyntaxError as e:
            errs.append(f"cell{i} syntax error: {e}")
    if not code[0].splitlines() or not code[0].splitlines()[0].startswith('PAIR = "'):
        errs.append("cell1 must start with PAIR = ...")
    if "# SYNC WITH core_38_friends PLAN" not in code[0]:
        errs.append("cell1 missing SYNC WITH core_38_friends PLAN")
    if not re.search(r'TENZO_COMMIT = "[0-9a-f]{40}"', code[0]):
        errs.append("cell1 missing 40-hex TENZO_COMMIT")
    if "SMOKE_MODE = False" not in code[0]:
        errs.append("cell1 missing SMOKE_MODE = False")
    if "--checkpoint-every" not in code[3] or "--max-seconds" not in code[3]:
        errs.append("cell4 missing watchdog/checkpoint CLI flags")
    if "--regime" not in code[3] or "legacy32" not in code[3]:
        errs.append("cell4 missing legacy32 regime")
    if '"verdict"' in code[3] or " bits_da17.py\", \"verdict" in code[3]:
        errs.append("cell4 must not run verdict")
    if "LEAK_AUDIT" not in code[4] or "manifest.json" not in code[4]:
        errs.append("cell5 missing leak audit/manifest")
    for pat in ("hf_", "ghp_", "github_pat_", "AIza", "sk-"):
        if pat not in code[4]:
            errs.append(f"cell5 leak patterns missing {pat}")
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
        GUIDE_PATH.write_text(guide_text(), encoding="utf-8")
        errs = validate_notebook(out)
        if errs:
            print("VALIDATION FAILED:", errs)
            return 1
        print(f"wrote {out} and {GUIDE_PATH}; validation OK")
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
