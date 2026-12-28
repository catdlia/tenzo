#!/usr/bin/env python3
"""Deterministic builder and validator for notebooks/da17_friends_legacy32.ipynb.

Usage:
  python3 scripts/build_da17_friends_nb.py build
  python3 scripts/build_da17_friends_nb.py validate
  python3 scripts/build_da17_friends_nb.py build --out PATH

The notebook is self-contained for Colab A100 friends: fixed public commit checkout,
FLORES-200 SHA-256, legacy32 probe -> power -> main watchdog runs under PLAN §27,
per-cell checkpoints/hashes, one zip + leak audit.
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
TENZO_COMMIT = "ac96cf3eaafa2531572ef9cb58c7feb10478e376"
REPO_URL = "https://github.com/catdlia/tenzo.git"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
UNITS_PER_HOUR = 9.59
TOTAL_UNITS_CAP = 320.0
PAIR_ORDER = ["7b", "9b", "4b", "llama2"]

PAIR_CONFIG = {
    "7b": {
        "order": 1, "probe_model": "mistral-7b", "probe_langs": ["deu", "pol"], "pair_langs": ["pol", "deu"],
        "models": {"bielik-7b": "pol", "leolm-7b": "deu"},
        "estimate_hours": 6.2, "probe_units": 19, "main_units": 40, "estimate_units": 59,
        "cumulative_after_units": 59, "plan_watchdog_units": 74,
        "batch_40gb": 12, "batch_80gb": 24,
    },
    "9b": {
        "order": 2, "probe_model": "gemma-2-9b-it", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"},
        "estimate_hours": 8.0, "probe_units": 25, "main_units": 52, "estimate_units": 77,
        "cumulative_after_units": 136, "plan_watchdog_units": 96,
        "batch_40gb": 4, "batch_80gb": 8,
    },
    "4b": {
        "order": 3, "probe_model": "gemma-3-4b-pt", "probe_langs": ["ukr", "bul"], "pair_langs": ["ukr", "bul"],
        "models": {"mamaylm-4b": "ukr", "bggpt-4b": "bul"},
        "estimate_hours": 4.0, "probe_units": 12, "main_units": 26, "estimate_units": 38,
        "cumulative_after_units": 174, "plan_watchdog_units": 47,
        "batch_40gb": 8, "batch_80gb": 16,
    },
    "llama2": {
        "order": 4, "probe_model": "llama-2-7b", "probe_langs": ["pol", "deu"], "pair_langs": ["pol", "deu"],
        "models": {"qra-7b": "pol", "leolm-llama2-7b": "deu"},
        "estimate_hours": 7.8, "probe_units": 25, "main_units": 50, "estimate_units": 75,
        "cumulative_after_units": 249, "plan_watchdog_units": 94,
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
    model_rows = []
    for pair in PAIR_ORDER:
        cfg = PAIR_CONFIG[pair]
        rows = [(cfg["probe_model"], "проба")]
        rows += [(m, "брат") for m in cfg["models"]]
        for model, role in rows:
            repo = MODEL_REPOS[model][0]
            model_rows.append(f"| {pair} | {model} ({role}) | `{repo}` | Ні (gated=False) |")
    model_table = "\n".join(model_rows)
    budget_rows = []
    for pair in PAIR_ORDER:
        c = PAIR_CONFIG[pair]
        budget_rows.append(
            f"| {c['order']} | {pair} | {', '.join(c['pair_langs'])} | {c['probe_model']} | "
            f"{c['estimate_hours']:.1f} | {c['probe_units']} / {c['main_units']} / **{c['estimate_units']}** | "
            f"{c['plan_watchdog_units']} | {c['cumulative_after_units']} |")
    budget_table = "\n".join(budget_rows)
    return f"""# D-A17: запуск пари «братів» на Colab A100 (`legacy32`)

## Що зробити (6 кроків)

1. Відкрийте цей блокнот у Colab і зробіть **Файл → Зберегти копію на Диску**.
2. Виберіть GPU **A100**: `Runtime` → `Change runtime type` → `A100 GPU` (A100-SXM4-40GB).
3. Токен HF не потрібен: усі 12 моделей відкриті (`gated=False`). Якщо HF Hub поверне 429 (ліміт запитів), блокнот попросить повторити клітинку 4 пізніше.
4. У клітинці 1 вкажіть `PAIR` (`"7b"`, `"9b"`, `"4b"`, `"llama2"`), `SPENT_BEFORE_UNITS` і за потреби `COLAB_BALANCE_BEFORE` з інтерфейсу Colab. **значення `SPENT_BEFORE_UNITS` вам надішле власник; не міняйте `PAIR_UNIT_LIMIT`**. Заповніть `COLAB_BALANCE_BEFORE` у клітинці 1 і `COLAB_BALANCE_AFTER` у клітинці 5 (баланс units з інтерфейсу Colab). Значення за парами: 7b — 0, 9b — 74, 4b — 170, llama2 — 217. Порядок пар жорсткий: 1) 7B, 2) 9B, 3) 4B, 4) Llama-2. Пара не стартує, якщо `витрачене + оцінка > 320`. `USE_GOOGLE_DRIVE = True` обов'язкове: без Google Drive клітинка 2 зупиняється, бо обрив сесії обнулив би стан і сторожа.
5. Натисніть **Середовище виконання → Виконати все**. Облік units іде від старту клітинки 1 (увесь стінний час сесії, як списує Colab) і додається між сесіями. Клітинка 4 виконує пробу (`dev`, `legacy32`) → `power` → (якщо u8 power ≥ 0.8 і chrF_fp ≥ 20) основне (`devtest`, `legacy32`) для обох моделей пари. `verdict` не запускається. Якщо сесія обірвалася, виберіть ту саму `PAIR` і виконайте **Середовище виконання → Виконати все** з початку (не лише клітинку 4): нова сесія не має змінних. Якщо лише сторож/пауза зупинили запуск у тій самій сесії, можна повторити клітинку 4: стан, завершені клітинки та `.partial.jsonl` на Drive зберігаються. Сторож пари = `min(1.25 × оцінка, 320 − витрачене)`; перевищив — пара зупиняється цілою («не виміряно»).
6. Після завершення впишіть у клітинці 5 `COLAB_BALANCE_AFTER` з інтерфейсу Colab (якщо доступно) і виконайте клітинку 5: вона створить **один** `da17_<PAIR>_<status>_<UTC>.zip` з виходами, meta, гейтами, sha256-маніфестом і почне завантаження; надішліть цей `.zip` власнику.

## Пари, порядок і ціна (PLAN.md §27, оцінка)

| № | пара | мови (код) | проба (база) | A100, год | units: проба / основне / разом | сторож | наростаючим |
|---|---|---|---:|---:|---|---:|---:|
{budget_table}

Межа **320 units** на все D-A17; центральна оцінка чотирьох пар 249. `PAIR_CONFIG` має позначку `# SYNC WITH core_38_friends PLAN`; після першої проби `core` перерахує оцінки пар 2–4, межа/порядок не змінюються.

## Моделі, HF repository та ліцензії

| Пара | Модель | HF repository | Чи потрібна ліцензія на HF |
|---|---|---|---|
{model_table}

Примітка: усі 12 поточних моделей `BM.MODELS` мають `gated=False, private=False` (перевірено на HF API), токен не потрібен; при 429 HF Hub блокнот просить повторити пізніше. Якщо план `core` додасть обмежені моделі, таблицю буде оновлено. Один запуск = одна пара; не запускайте кілька пар одночасно.
"""


CELL1 = f'''PAIR = "7b"

# SYNC WITH core_38_friends PLAN
# PLAN.md §27 (04f6831a): exact pair order, estimates, 320-unit cap and pair watchdog.
SPENT_BEFORE_UNITS = 0.0  # надішле власник; не міняйте PAIR_UNIT_LIMIT
PAIR_UNIT_LIMIT = None
COLAB_BALANCE_BEFORE = None  # units баланс з інтерфейсу Colab до старту (число або None)
TOTAL_UNITS_CAP = {TOTAL_UNITS_CAP}
TENZO_COMMIT = "{TENZO_COMMIT}"
REPO_URL = "{REPO_URL}"
FLORES_URL = "{FLORES_URL}"
FLORES_SHA256 = "{FLORES_SHA256}"
UNITS_PER_HOUR = {UNITS_PER_HOUR}
CHECKPOINT_EVERY = 32
SMOKE_MODE = False
USE_GOOGLE_DRIVE = True
DRIVE_DIR = "/content/drive/MyDrive/tenzo_da17"
PAIR_ORDER = {json.dumps(PAIR_ORDER)}

PAIR_CONFIG = {json.dumps(PAIR_CONFIG, ensure_ascii=False, indent=4)}

import hashlib, json, os, pathlib, re, shutil, subprocess, sys, time, urllib.request, uuid, zipfile
from datetime import datetime, timezone

SESSION_START_MONOTONIC = time.monotonic()
SESSION_ID = uuid.uuid4().hex[:12]
SESSION_STARTED_UTC = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
if PAIR not in PAIR_CONFIG:
    raise ValueError(f"Невідома пара: {{PAIR!r}}. Допустимі: {{PAIR_ORDER}}")
PC = PAIR_CONFIG[PAIR]
_WATCHDOG_CAP = TOTAL_UNITS_CAP - float(SPENT_BEFORE_UNITS)
_WATCHDOG_FORMULA = min(1.25 * float(PC["estimate_units"]), _WATCHDOG_CAP)
PAIR_WATCHDOG_UNITS = _WATCHDOG_FORMULA if PAIR_UNIT_LIMIT is None else min(float(PAIR_UNIT_LIMIT), _WATCHDOG_CAP)
PAIR_FITS_TOTAL = (float(SPENT_BEFORE_UNITS) + float(PC["estimate_units"]) <= TOTAL_UNITS_CAP)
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


CELL2 = '''# Перевірка Drive, A100 + оцінка бюджету (без HF-токена)
if not SMOKE_MODE and not USE_GOOGLE_DRIVE:
    raise RuntimeError("USE_GOOGLE_DRIVE має бути True: без Google Drive обрив сесії обнулить watchdog_state.json і завершені клітинки. Увімкніть USE_GOOGLE_DRIVE = True і перезапустіть, або запустіть у SMOKE_MODE.")
if not PAIR_FITS_TOTAL:
    raise RuntimeError(f"Пара {PAIR} не стартує: витрачено {SPENT_BEFORE_UNITS:.1f} + оцінка {PC['estimate_units']} > {TOTAL_UNITS_CAP:.0f} units")
if PAIR_WATCHDOG_UNITS <= 0:
    raise RuntimeError(f"Пара {PAIR}: сторож {PAIR_WATCHDOG_UNITS:.2f} units <= 0 (перевірте SPENT_BEFORE_UNITS і PAIR_UNIT_LIMIT)")
if not SMOKE_MODE:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Потрібен GPU A100: CUDA недоступна. Виберіть Runtime → Change runtime type → A100 GPU. Зупинка до завантаження моделей.")
    gpu_name = torch.cuda.get_device_name(0)
    if "A100" not in gpu_name:
        raise RuntimeError(f"Потрібен GPU A100, а обрано: {gpu_name}. Зупинка до завантаження моделей.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Потрібна одна карта A100 на пару, а видно {torch.cuda.device_count()} GPU")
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

_free_gb = shutil.disk_usage(str(OUT_ROOT)).free / 1e9 if hasattr(shutil, "disk_usage") else -1.0
print(f"PAIR={PAIR} (order {PC['order']}/{len(PAIR_ORDER)}) gpu={gpu_name} VRAM={total_vram_gb:.1f} GB batch_size={BATCH_SIZE}")
print(f"HF Hub: без токена; 12 моделей gated=False; при 429 — повторіть пізніше")
print(f"Облік: стінний час сесії SESSION_ID={SESSION_ID} від {SESSION_STARTED_UTC}; COLAB_BALANCE_BEFORE={COLAB_BALANCE_BEFORE}")
print(f"Оцінка пари: {PC['estimate_hours']:.1f} год A100 / {PC['estimate_units']} units "
      f"(проба {PC['probe_units']}, основне {PC['main_units']}); витрачено до: {SPENT_BEFORE_UNITS:.1f} units")
print(f"Сторож пари: {PAIR_WATCHDOG_UNITS:.2f} units = {PAIR_WATCHDOG_UNITS/UNITS_PER_HOUR:.2f} год A100; "
      f"межа 320, наростаючим після пари {PC['cumulative_after_units']}")
print(f"Сторож: до {PAIR_WATCHDOG_UNITS/UNITS_PER_HOUR*3600:.0f} с; вільно на диску: {_free_gb:.1f} GB")
print(f"OUT_ROOT={OUT_ROOT}")
'''


CELL3 = '''# Фіксований checkout + залежності + FLORES-200 SHA-256 + selftest + PACKAGE_ID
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
    import sacrebleu as _sacrebleu_mod
except Exception:
    if SMOKE_MODE:
        raise
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"], check=True)
    import sacrebleu as _sacrebleu_mod

if not (SMOKE_MODE and os.environ.get("DA17_SMOKE_SKIP_SELFTEST", "0") == "1"):
    _st = subprocess.run([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), "selftest"], cwd=str(REPO_DIR))
    if _st.returncode != 0:
        raise RuntimeError("bits_da17.py selftest failed")
print("selftest PASS")

def _ver(name):
    try:
        m = __import__(name)
        return str(getattr(m, "__version__", "unknown"))
    except Exception:
        return "not installed"
import numpy as _np
try:
    import torch as _torch_for_pkg
    _torch_ver = str(_torch_for_pkg.__version__)
    _cuda_ver = str(getattr(_torch_for_pkg.version, "cuda", None))
except Exception:
    _torch_ver, _cuda_ver = "not installed", None
PACKAGE_INFO = {"code_commit": TENZO_COMMIT, "flores_sha256": h,
                "python": sys.version.split()[0], "torch": _torch_ver, "cuda": _cuda_ver,
                "transformers": _ver("transformers"), "sacrebleu": _ver("sacrebleu"),
                "numpy": _ver("numpy")}
PACKAGE_ID = hashlib.sha256(json.dumps(PACKAGE_INFO, sort_keys=True).encode("utf-8")).hexdigest()
print(f"PACKAGE_ID: {PACKAGE_ID}")
'''


CELL4 = '''# Прогін пари під сторожем: Probe -> power -> Main (verdict не запускається)
WATCHDOG_PATH = OUT_ROOT / "watchdog_state.json"
POWER_PATH = OUT_ROOT / f"power_{PAIR}.json"

def _session_entry(st):
    sessions = st.setdefault("sessions", [])
    for s in sessions:
        if s.get("id") == SESSION_ID:
            return s
    entry = {"id": SESSION_ID, "started_utc": SESSION_STARTED_UTC, "elapsed_s": 0.0,
             "balance_before": None if COLAB_BALANCE_BEFORE is None else float(COLAB_BALANCE_BEFORE),
             "balance_after": None}
    sessions.append(entry)
    return entry

def _refresh_clock(st):
    cur = _session_entry(st)
    cur["elapsed_s"] = max(0.0, time.monotonic() - SESSION_START_MONOTONIC)
    total = sum(float(s.get("elapsed_s", 0.0)) for s in st.get("sessions", []))
    st["elapsed_seconds"] = total
    st["estimated_units"] = total / 3600.0 * UNITS_PER_HOUR
    st["colab_balance_before"] = None if COLAB_BALANCE_BEFORE is None else float(COLAB_BALANCE_BEFORE)
    _after = globals().get("COLAB_BALANCE_AFTER")
    st["colab_balance_after"] = None if _after is None else float(_after)
    if st["colab_balance_before"] is not None and st["colab_balance_after"] is not None:
        st["colab_balance_diff"] = round(st["colab_balance_before"] - st["colab_balance_after"], 4)
    else:
        st["colab_balance_diff"] = None
    return st

def _save_state(st):
    _refresh_clock(st)
    tmp = WATCHDOG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1) + "\\n", encoding="utf-8")
    tmp.replace(WATCHDOG_PATH)

def _load_state():
    if WATCHDOG_PATH.exists():
        st = json.loads(WATCHDOG_PATH.read_text(encoding="utf-8"))
        if st.get("pair") != PAIR:
            raise RuntimeError(f"watchdog_state pair mismatch: {st.get('pair')} != {PAIR}")
        if st.get("gpu_name") != gpu_name:
            raise RuntimeError(f"watchdog_state gpu_name mismatch: {st.get('gpu_name')} != {gpu_name}")
        if st.get("package_id") != PACKAGE_ID:
            raise RuntimeError(f"watchdog_state package_id mismatch: {st.get('package_id')} != {PACKAGE_ID}")
        if st.get("TENZO_COMMIT") != TENZO_COMMIT:
            raise RuntimeError(f"watchdog_state TENZO_COMMIT mismatch: {st.get('TENZO_COMMIT')} != {TENZO_COMMIT}")
        if abs(float(st.get("watchdog_units_limit", PAIR_WATCHDOG_UNITS)) - float(PAIR_WATCHDOG_UNITS)) > 1e-9:
            raise RuntimeError(f"watchdog_state limit mismatch: {st.get('watchdog_units_limit')} != {PAIR_WATCHDOG_UNITS}")
        st.setdefault("runs", 0)
        st.setdefault("sessions", [])
        if not st["sessions"] and float(st.get("elapsed_seconds", 0.0)) > 0:
            st["sessions"].append({"id": "previous", "started_utc": "", "elapsed_s": float(st["elapsed_seconds"]),
                                   "balance_before": st.get("colab_balance_before"),
                                   "balance_after": st.get("colab_balance_after")})
    else:
        st = {"pair": PAIR, "gpu_name": gpu_name, "package_id": PACKAGE_ID, "TENZO_COMMIT": TENZO_COMMIT,
              "sessions": [], "elapsed_seconds": 0.0, "estimated_units": 0.0,
              "colab_balance_before": None if COLAB_BALANCE_BEFORE is None else float(COLAB_BALANCE_BEFORE),
              "colab_balance_after": None, "colab_balance_diff": None,
              "spent_before_units": SPENT_BEFORE_UNITS, "watchdog_units_limit": PAIR_WATCHDOG_UNITS,
              "runs": 0, "status": "not_started"}
    _refresh_clock(st)
    return st

def _remaining_seconds(st):
    _refresh_clock(st)
    budget = float(PAIR_WATCHDOG_UNITS) / UNITS_PER_HOUR * 3600.0
    return max(0.0, budget - float(st.get("elapsed_seconds", 0.0)))

def _cli_limit(st):
    rem = _remaining_seconds(st)
    if SMOKE_MODE and os.environ.get("DA17_SMOKE_MAX_SECONDS"):
        rem = min(rem, max(0.0, float(os.environ["DA17_SMOKE_MAX_SECONDS"])))
    return rem

def _run_cli(st, args, log_name):
    log_path = LOG_DIR / log_name
    with open(log_path, "ab") as lf:
        p = subprocess.run([sys.executable, str(REPO_DIR / "scripts/bits_da17.py"), *args],
                           cwd=str(REPO_DIR), stdout=lf, stderr=subprocess.STDOUT, env=os.environ.copy())
    st["runs"] = int(st.get("runs", 0)) + 1
    st["last_log"] = log_name
    st["last_rc"] = int(p.returncode)
    _save_state(st)
    return int(p.returncode)

def _is_hf_429(log_name):
    try:
        txt = (LOG_DIR / log_name).read_text(encoding="utf-8", errors="replace")[-40000:]
    except Exception:
        return False
    return bool(re.search(r"(HTTP[^\\n]*429|429[^\\n]*Too Many Requests|Too Many Requests|rate.?limit)", txt, re.I))

def run_cell4():
    st = _load_state()
    if st.get("status") in ("completed", "stopped_watchdog", "stopped_low_chrf", "stopped_no_power"):
        print(f"PAIR={PAIR}: статус уже {st.get('status')}; нових units не витрачаю, переходьте до клітинки 5")
        return st.get("status")
    if _remaining_seconds(st) <= 0.0:
        st["status"] = "stopped_watchdog"
        _save_state(st)
        print(f"PAIR={PAIR}: сторож {PAIR_WATCHDOG_UNITS:.2f} units вичерпано; пара зупинена цілою (не виміряно)")
        return "stopped_watchdog"
    device = "cpu" if SMOKE_MODE else "cuda"
    max_new = int(os.environ.get("DA17_SMOKE_MAX_NEW_TOKENS", "4")) if SMOKE_MODE else 256
    smoke_model = os.environ.get("DA17_SMOKE_MODEL_DIR", "")
    smoke_limit = int(os.environ.get("DA17_SMOKE_LIMIT", "4"))
    def common_args(model_name, split, langs, limit_override=None):
        a = ["--model", model_name, "--langs", ",".join(langs), "--schemes", "fp,u16,u8",
             "--split", split, "--flores-dir", str(FLORES_DIR), "--out", str(OUT_ROOT),
             "--device", device, "--regime", "legacy32", "--batch-size", str(BATCH_SIZE),
             "--max-new-tokens", str(max_new), "--checkpoint-every", str(CHECKPOINT_EVERY),
             "--package-id", PACKAGE_ID, "--code-commit", TENZO_COMMIT]
        if SMOKE_MODE:
            a += ["--model-dir", smoke_model, "--limit", str(limit_override if limit_override is not None else smoke_limit)]
        return a

    def _after_rc(rc, phase):
        if rc != 42 and rc != 0:
            if _is_hf_429(st.get("last_log", "")):
                st["status"] = "paused_hf429"
                _save_state(st)
                print("HF Hub повернув 429 (ліміт запитів). Зачекайте 10–15 хв і перезапустіть клітинку 4; прогрес збережено на Drive.")
                return "paused_hf429"
            raise RuntimeError(f"{phase} failed rc={rc}; див. {LOG_DIR / st.get('last_log', 'log')}")
        if rc == 42:
            if _remaining_seconds(st) <= 0.0:
                st["status"] = "stopped_watchdog"
                _save_state(st)
                print(f"PAIR={PAIR}: сторож {PAIR_WATCHDOG_UNITS:.2f} units перевищено; пара зупинена цілою (не виміряно)")
                return "stopped_watchdog"
            st["status"] = "paused"
            _save_state(st)
            print(f"PAIR: сторож зупинив {phase} (exit 42); перезапустіть клітинку 4 для продовження")
            return "paused"
        if _remaining_seconds(st) <= 0.0:
            st["status"] = "stopped_watchdog"
            _save_state(st)
            print(f"PAIR={PAIR}: сторож {PAIR_WATCHDOG_UNITS:.2f} units перевищено після {phase}; пара зупинена цілою")
            return "stopped_watchdog"
        return None

    probe_model = PC["probe_model"]
    probe_langs = list(PC["probe_langs"])
    log_name = f"probe_{probe_model}.log"
    lim = _cli_limit(st)
    if lim <= 0.0:
        st["status"] = "stopped_watchdog" if _remaining_seconds(st) <= 0.0 else "paused"
        _save_state(st)
        print(f"PAIR={PAIR}: {st['status']}")
        return st["status"]
    rc = _run_cli(st, ["run", *common_args(probe_model, "dev", probe_langs), "--max-seconds", f"{lim:.6f}"], log_name)
    stop = _after_rc(rc, "probe")
    if stop:
        return stop
    probe_chrf = {}
    if SMOKE_MODE and os.environ.get("DA17_SMOKE_LOW_CHRF") == "1":
        probe_chrf = {lang: 0.0 for lang in probe_langs}
    elif not SMOKE_MODE:
        for lang in probe_langs:
            mp = OUT_ROOT / "dev" / probe_model / "fp" / lang / "meta.json"
            if not mp.exists():
                raise RuntimeError(f"missing probe meta: {mp}")
            m_probe = json.loads(mp.read_text(encoding="utf-8"))
            if m_probe.get("regime") != "legacy32":
                raise RuntimeError("probe meta regime is not legacy32")
            probe_chrf[lang] = round(float(m_probe.get("chrf_fp", 0.0)), 4)
    if probe_chrf:
        st["probe_chrf_fp"] = probe_chrf
        low_langs = [lang for lang, val in probe_chrf.items() if val < 20.0]
        if low_langs:
            st["status"] = "stopped_low_chrf"
            st["low_chrf_langs"] = low_langs
            _save_state(st)
            vals = ", ".join(f"{lang}={probe_chrf[lang]:.2f}" for lang in low_langs)
            print(f"PAIR: проба chrF_fp < 20 ({vals}) -> стоп без power (немає потужності); переходьте до клітинки 5, zip проби збережеться")
            return "stopped_low_chrf"
        _save_state(st)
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
        print("PAIR: u8 power < 0.8 -> стоп (немає потужності)")
        return "stopped_no_power"
    for model_name in PC["models"]:
        lim = _cli_limit(st)
        if lim <= 0.0:
            st["status"] = "stopped_watchdog" if _remaining_seconds(st) <= 0.0 else "paused"
            _save_state(st)
            print(f"PAIR={PAIR}: {st['status']} перед main")
            return st["status"]
        log_name = f"main_{model_name}.log"
        rc = _run_cli(st, ["run", *common_args(model_name, "devtest", list(PC["pair_langs"])),
                           "--max-seconds", f"{lim:.6f}"], log_name)
        stop = _after_rc(rc, f"main {model_name}")
        if stop:
            return stop
    # Verify every produced meta: legacy32, same package/code, same GPU name in normal mode.
    metas = []
    for pth in sorted((OUT_ROOT / "dev").rglob("meta.json")) + sorted((OUT_ROOT / "devtest").rglob("meta.json")):
        if pth.name == "meta_gate.json":
            continue
        metas.append(json.loads(pth.read_text(encoding="utf-8")))
    if not metas:
        raise RuntimeError("no cell meta.json produced")
    gpu_names = set()
    for mm in metas:
        if mm.get("regime") != "legacy32":
            raise RuntimeError(f"meta regime {mm.get('regime')} != legacy32")
        if mm.get("package_id") != PACKAGE_ID or mm.get("code_commit") != TENZO_COMMIT:
            raise RuntimeError("meta package_id/code_commit mismatch")
        gpu_names.add(str(mm.get("gpu_name")))
    if len(gpu_names) != 1:
        raise RuntimeError(f"different GPU names across cells: {sorted(gpu_names)}")
    if not SMOKE_MODE and gpu_names != {gpu_name}:
        raise RuntimeError(f"cell GPU {gpu_names} != current GPU {gpu_name}")
    st["status"] = "completed"
    _save_state(st)
    print(f"PAIR={PAIR}: completed, session_wall={st['elapsed_seconds']:.1f}s, units~{st['estimated_units']:.1f}, sessions={len(st.get('sessions', []))}")
    return "completed"

RUN_STATUS = run_cell4()
'''


CELL5 = '''# Один zip + manifest + run_env + очищені логи + автоматичний аудит витоків
# Впишіть баланс units з інтерфейсу Colab після сесії (число або None) і виконайте клітинку.
COLAB_BALANCE_AFTER = None

def _balance_values():
    before = None if COLAB_BALANCE_BEFORE is None else float(COLAB_BALANCE_BEFORE)
    after = None if COLAB_BALANCE_AFTER is None else float(COLAB_BALANCE_AFTER)
    diff = round(before - after, 4) if (before is not None and after is not None) else None
    if before is not None and after is not None and after > before:
        print(f"Увага: COLAB_BALANCE_AFTER ({after}) > COLAB_BALANCE_BEFORE ({before}); перевірте значення балансу.")
    return before, after, diff

def run_cell5():
    import tempfile
    if COLAB_BALANCE_AFTER is None:
        print("УВАГА: COLAB_BALANCE_AFTER = None. Впишіть баланс units з інтерфейсу Colab у клітинку 5 і перезапустіть клітинку 5 перед надсиланням zip власнику.")
    if WATCHDOG_PATH.exists():
        st = json.loads(WATCHDOG_PATH.read_text(encoding="utf-8"))
    else:
        st = {"status": globals().get("RUN_STATUS", "unknown"), "sessions": []}
    status = str(st.get("status", globals().get("RUN_STATUS", "unknown")))
    _before, _after, _diff = _balance_values()
    st["colab_balance_before"] = _before
    st["colab_balance_after"] = _after
    st["colab_balance_diff"] = _diff
    for _sess in st.get("sessions", []):
        if _sess.get("id") == SESSION_ID:
            _sess["balance_before"] = _before
            _sess["balance_after"] = _after
    if WATCHDOG_PATH.exists():
        _save_state(st)
    _wall_units = float(st.get("estimated_units", 0.0))
    _accounted_units = float(_diff) if _diff is not None else _wall_units

    run_env = {
        "pair": PAIR, "smoke_mode": bool(SMOKE_MODE), "gpu_name": gpu_name,
        "total_vram_gb": round(float(total_vram_gb), 3), "regime": "legacy32",
        "code_commit": TENZO_COMMIT, "package_id": PACKAGE_ID,
        "python": PACKAGE_INFO["python"], "torch": PACKAGE_INFO["torch"], "cuda": PACKAGE_INFO["cuda"],
        "transformers": PACKAGE_INFO["transformers"], "sacrebleu": PACKAGE_INFO["sacrebleu"],
        "numpy": PACKAGE_INFO["numpy"],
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
                        files[rel] = p.read_bytes()
        for fname in ("watchdog_state.json", f"power_{PAIR}.json"):
            p = OUT_ROOT / fname
            if p.exists():
                files[fname] = p.read_bytes()
        if LOG_DIR.exists():
            for p in sorted(LOG_DIR.iterdir()):
                if p.is_file():
                    rel = f"logs/{p.name}"
                    files[rel] = p.read_bytes()
        env_bytes = (json.dumps(run_env, ensure_ascii=False, indent=1) + "\\n").encode("utf-8")
        files["run_env.json"] = env_bytes

        secret_patterns = {
            "hf_": re.compile(rb"hf_[A-Za-z0-9]{8,}"),
            "ghp_": re.compile(rb"ghp_[A-Za-z0-9]{8,}"),
            "github_pat_": re.compile(rb"github_pat_[A-Za-z0-9_]{10,}"),
            "AIza": re.compile(rb"AIza[0-9A-Za-z_-]{10,}"),
            "sk-": re.compile(rb"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
        }
        email_pat = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")

        def _email_scope(rel):
            if rel in ("manifest.json", "run_env.json", "watchdog_state.json"):
                return True
            if rel.startswith("logs/"):
                return True
            if rel.startswith("power_") and rel.endswith(".json"):
                return True
            return rel == "meta.json" or rel.endswith("/meta.json")

        leaks = []
        for rel, data in sorted(files.items()):
            for name, pat in secret_patterns.items():
                if pat.search(data):
                    leaks.append((rel, name))
            if _email_scope(rel) and email_pat.search(data):
                leaks.append((rel, "email"))
        manifest_files = {}
        for rel, data in sorted(files.items()):
            manifest_files[rel] = hashlib.sha256(data).hexdigest()
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {"pair": PAIR, "status": status, "TENZO_COMMIT": TENZO_COMMIT,
                    "code_commit": TENZO_COMMIT, "FLORES_SHA256": FLORES_SHA256,
                    "gpu_name": gpu_name, "regime": "legacy32", "package_id": PACKAGE_ID,
                    "created_utc": created, "smoke_mode": bool(SMOKE_MODE),
                    "elapsed_seconds": float(st.get("elapsed_seconds", 0.0)),
                    "estimated_units": _wall_units,
                    "sessions": st.get("sessions", []),
                    "sessions_count": len(st.get("sessions", [])),
                    "accounting": "colab_balance_diff" if _diff is not None else "session_wall_time",
                    "accounted_units": _accounted_units,
                    "colab_balance_before": _before,
                    "colab_balance_after": _after,
                    "colab_balance_diff": _diff,
                    "watchdog_units_limit": float(PAIR_WATCHDOG_UNITS),
                    "spent_before_units": float(SPENT_BEFORE_UNITS),
                    "files": manifest_files}
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\\n").encode("utf-8")
        for name, pat in secret_patterns.items():
            if pat.search(manifest_bytes):
                leaks.append(("manifest.json", name))
        if email_pat.search(manifest_bytes):
            leaks.append(("manifest.json", "email"))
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

1. Відкрийте `notebooks/da17_friends_legacy32.ipynb` у Colab і зробіть **Файл → Зберегти копію на Диску**.
2. Виберіть **GPU A100** (`Runtime` → `Change runtime type` → `A100 GPU`, одна карта A100-SXM4-40GB).
3. Токен HF не потрібен: усі 12 моделей відкриті (`gated=False`). Якщо HF Hub поверне 429, блокнот попросить повторити клітинку 4 пізніше.
4. У клітинці 1 вкажіть `PAIR` (`"7b"`, `"9b"`, `"4b"` або `"llama2"`; жорсткий порядок 1) 7B, 2) 9B, 3) 4B, 4) Llama-2), `SPENT_BEFORE_UNITS` і за потреби `COLAB_BALANCE_BEFORE` з інтерфейсу Colab. **значення `SPENT_BEFORE_UNITS` вам надішле власник; не міняйте `PAIR_UNIT_LIMIT`**. Заповніть `COLAB_BALANCE_BEFORE` у клітинці 1 і `COLAB_BALANCE_AFTER` у клітинці 5 (баланс units з інтерфейсу Colab). Значення за парами: 7b — 0, 9b — 74, 4b — 170, llama2 — 217. Пара не стартує, якщо `SPENT_BEFORE_UNITS + estimate_units > 320`. Сторож пари = `min(1.25 × estimate_units, 320 − SPENT_BEFORE_UNITS)` units; перевищив — пара зупиняється цілою. `PAIR_CONFIG` має позначку `SYNC WITH core_38_friends PLAN` (точні оцінки з §27; після першої проби core перерахує пари 2–4). `USE_GOOGLE_DRIVE = True` обов'язкове: без Google Drive клітинка 2 зупиняється, бо обрив сесії обнулив би стан і сторожа.
5. Запустіть **Середовище виконання → Виконати все**. Облік units іде від старту клітинки 1 (увесь стінний час сесії, як списує Colab) і додається між сесіями; якщо заповнено `COLAB_BALANCE_BEFORE`/`COLAB_BALANCE_AFTER`, в облік береться їх різниця. Клітинка 4 виконує: проба (`dev`, `legacy32`, `fp,u16,u8`) → `power` → якщо `u8 power ≥ 0.8` і `chrF_fp ≥ 20`, основне (`devtest`, `legacy32`) для обох моделей пари. `verdict` не запускається. Якщо сесія обірвалася, виберіть ту саму `PAIR` і виконайте **Середовище виконання → Виконати все** з початку (не лише клітинку 4): нова сесія не має змінних. Якщо лише сторож/пауза зупинили запуск у тій самій сесії, можна повторити клітинку 4: `watchdog_state.json`, завершені клітинки з sha256 і `.partial.jsonl` на Drive продовжать із того самого місця (та сама карта, той самий код/пакет).
6. Після завершення впишіть у клітинці 5 `COLAB_BALANCE_AFTER` з інтерфейсу Colab (якщо доступно) і виконайте клітинку 5: вона створює один `da17_<PAIR>_<status>_<UTC>.zip` (виходи перекладів, meta з комітом/картою/режимом/пакетом/часом/units/гейтами, sha256-маніфест), перевіряє всі файли на токени/логіни/email і починає завантаження. Надішліть цей `.zip` власнику. Не запускайте кілька пар одночасно.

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
    if "bf16" in text_all:
        errs.append("notebook must not mention bf16/bf16_kv32 (only legacy32)")
    for forbidden in ("HF_TOKEN", "userdata.get", "Colab Secrets"):
        if forbidden in text_all:
            errs.append(f"notebook must not mention token/Secrets: {forbidden}")
    if "userdata" in text_all:
        errs.append("notebook must not use google.colab.userdata")
    md = "".join(cells[0].get("source", []))
    for repo, _ in MODEL_REPOS.values():
        if repo not in md:
            errs.append(f"markdown table missing repo {repo}")
    if "gated=False" not in md or "6 кроків" not in md or "320" not in md:
        errs.append("markdown missing license note, 6 steps or 320-unit cap")
    md_plain = md.replace("`", "").replace("**", "").lower()
    if "значення spent_before_units вам надішле власник; не міняйте pair_unit_limit" not in md_plain:
        errs.append("markdown missing owner-spent/PAIR_UNIT_LIMIT instruction")
    if "COLAB_BALANCE_BEFORE" not in md or "COLAB_BALANCE_AFTER" not in md:
        errs.append("markdown missing COLAB balance instruction")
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
    if "SPENT_BEFORE_UNITS" not in code[0] or "PAIR_UNIT_LIMIT" not in code[0] or "PAIR_WATCHDOG_UNITS" not in code[0]:
        errs.append("cell1 missing spent/limit/watchdog arguments")
    if "COLAB_BALANCE_BEFORE" not in code[0]:
        errs.append("cell1 missing COLAB_BALANCE_BEFORE")
    if "USE_GOOGLE_DRIVE = True" not in code[0]:
        errs.append("cell1 must default USE_GOOGLE_DRIVE = True")
    for sess_tok in ("SESSION_START_MONOTONIC = time.monotonic()", "SESSION_ID = uuid.uuid4().hex[:12]", "SESSION_STARTED_UTC"):
        if sess_tok not in code[0]:
            errs.append(f"cell1 missing session token: {sess_tok}")
    if "USE_GOOGLE_DRIVE" not in code[1] or "Google Drive" not in code[1]:
        errs.append("cell2 missing Google Drive requirement stop")
    if "SESSION_START_MONOTONIC" not in code[3] or '"sessions"' not in code[3] or "elapsed_s" not in code[3]:
        errs.append("cell4 missing session-list wall-clock accounting")
    if "paused_hf429" not in code[3] or "429" not in code[3] or "10–15 хв" not in code[3]:
        errs.append("cell4 missing HF 429 retry-later handling")
    for chk in ("gpu_name mismatch", "package_id mismatch", "TENZO_COMMIT mismatch"):
        if chk not in code[3]:
            errs.append(f"cell4 _load_state missing fail-fast check: {chk}")
    if "stopped_low_chrf" not in code[3] or "probe_chrf_fp" not in code[3]:
        errs.append("cell4 missing stopped_low_chrf branch")
    if "stopped_watchdog" not in code[3]:
        errs.append("cell4 missing stopped_watchdog terminal handling")
    for pair in PAIR_ORDER:
        if pair not in code[0]:
            errs.append(f"PAIR_CONFIG missing pair {pair}")
    if "--checkpoint-every" not in code[3] or "--max-seconds" not in code[3]:
        errs.append("cell4 missing watchdog/checkpoint CLI flags")
    if "--regime" not in code[3] or "legacy32" not in code[3]:
        errs.append("cell4 missing legacy32 regime")
    if "--package-id" not in code[3] or "--code-commit" not in code[3]:
        errs.append("cell4 missing package/commit binding")
    if '"verdict"' in code[3] or " bits_da17.py\", \"verdict" in code[3]:
        errs.append("cell4 must not run verdict")
    if "LEAK_AUDIT" not in code[4] or "manifest.json" not in code[4]:
        errs.append("cell5 missing leak audit/manifest")
    if "COLAB_BALANCE_AFTER" not in code[4]:
        errs.append("cell5 missing COLAB_BALANCE_AFTER")
    for field in ("gpu_name", "regime", "package_id", "elapsed_seconds", "estimated_units",
                  "colab_balance_before", "colab_balance_after", "colab_balance_diff",
                  "accounted_units", "sessions"):
        if f'"{field}"' not in code[4]:
            errs.append(f"cell5 manifest missing field {field}")
    if "_email_scope" not in code[4] or "COLAB_BALANCE_AFTER = None" not in code[4]:
        errs.append("cell5 missing email scope or COLAB_BALANCE_AFTER")
    if "COLAB_BALANCE_AFTER = None" in code[4] and "перезапустіть клітинку 5" not in code[4]:
        errs.append("cell5 missing reminder to fill COLAB_BALANCE_AFTER")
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
