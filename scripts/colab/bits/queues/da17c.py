#!/usr/bin/env python3
"""Order D-A17 of core (29 Dec, cloud_req_core_34; PLAN support section 27): the pairs 4B and Llama-2 in legacy32 on one card each,
code 99907ecc (cloud_req_core_44: the batch gate is harm equivalence; scripts/bits_da17.py is not changed here). Run from the
clone at that commit. Amended by cloud_req_core_35: the pair 9B on
an A100 (limit 96), a memory probe of 9B on the L4 before 4B; every pair's limit is also min(.., balance - 20). cloud_req_core_38:
with no A100 or L4 by 29.12 18:00, 4B runs whole on a T4 (limit 60). cloud_req_core_39: after the batch step a pair is not started
if its forecast ends after 05.01 20:00 EET or needs more units than its limit leaves.

  da17c.py run               the whole order: selftest, then per pair batch test -> probe (dev) -> power -> devtest of both models
  da17c.py batch PAIR        (child) largest batch <= 32 whose worst case fits; writes W/PAIR/batch.json
  da17c.py cells PAIR MODEL  (child) gates of the six devtest cells of a main model; exit 1 when red
  da17c.py mem9b             (child; done on 29.12, no session asks for it now) memory peak and seconds per step of mamaylm-9b on the longest dev prompts; no chrF, no texts
  da17c.py selftest          the order's rules on made-up runs (no GPU, no model)

Rules: pair limits 50 (4B) and 95 (Llama-2) units, 140 together; u8 power >= 0.8 and probe chrF_fp >= 20 to go on; a red gate stops
its pair (the next pair goes); a technical failure is repeated once; verdict is never run. Batch <= 32: with --checkpoint-every 32
bits_da17 hands at most 32 prompts to one call. State, outputs and logs are in W; the laptop mirrors W, and after a lost session
it goes back to a card of the same model, where `run` continues (finished cells are skipped, partial ones resumed by bits_da17).
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

W = pathlib.Path(os.environ.get("DA17C_W", "/content/da17c"))
CODE = os.environ.get("DA17C_CODE", "99907ecccd46c470845a36c57df8361874ceba33")      # core 51: a new one comes by letter
FLORES = "/content/flores"
FLORES_SHA = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
SELFTEST = os.environ.get("DA17C_SELFTEST", "selftest RESULT: PASS (131/131 checks)")
LIMIT = {"4b": 50.0, "9b": 96.0, "llama2": 95.0, "7b": float(os.environ.get("DA17C_LIMIT_7B", "95"))}
TOTAL = float(os.environ.get("DA17C_TOTAL", "134.65"))      # 140 of the order less the 5.35 units spent on 29.12 (ac96cf3e, 41df5a69 and the diagnostic)
RESERVE = 20.0      # the balance never goes under it
T4_LIMIT = 60.0     # core 38: the 4B pair on a T4
DEADLINE = 1799172000         # 05.01.2027 18:00 UTC = 20:00 EET: core 39, a later forecast end and the pair is not started
CHECKPOINT = 32
FIXED_BATCH = {k: int(v) for k, v in (x.split(":") for x in os.environ.get("DA17C_BATCH", "").split())}      # "4b:32": core 45
PARTIAL = os.environ.get("DA17C_PARTIAL") == "1"      # core 53 (Modal): start though the forecast does not fit, continue later
RESUME = os.environ.get("DA17C_RESUME") == "1"      # core 53: a pair stopped by the clock goes on from its finished cells
PROBE_ONLY = os.environ.get("DA17C_PROBE_ONLY") == "1"      # core 69, 70: probe and power, the mains are not started
MAIN_CARD = os.environ.get("DA17C_MAIN_CARD") == "1"      # core 70: the mains on another card, their batch chosen there
PAIRS = {   # as in bits_da17.PAIRS at 99907ecc, models in the order of notebooks/da17.ipynb (033b1826)
    "4b": dict(probe="gemma-3-4b-pt", probe_langs=("ukr", "bul"), models=("mamaylm-4b", "bggpt-4b"), langs=("ukr", "bul")),
    "9b": dict(probe="gemma-2-9b-it", probe_langs=("ukr", "bul"), models=("mamaylm-9b", "bggpt-9b"), langs=("ukr", "bul")),
    "llama2": dict(probe="llama-2-7b", probe_langs=("pol", "deu"), models=("qra-7b", "leolm-llama2-7b"), langs=("pol", "deu")),
    "7b": dict(probe="mistral-7b", probe_langs=("deu", "pol"), models=("bielik-7b", "leolm-7b"), langs=("pol", "deu")),
}
GATE_RE = re.compile(r"gates? failed|KL guard failed", re.I)
# core 71 (Modal): the seconds of this card the free credit still pays for; the balance file there only covers one segment
MONEY_S = float(os.environ.get("DA17C_MONEY_S") or 0) or None
NIGHT = os.environ.get("DA17C_PLAN", "")      # core 71: "A100=9b,7b;L4=7b", what each card takes; a card not named takes nothing


def plan(gpu, pairs, override=None):
    """What this session does (core 44). A100: 9B, then 4B. L4: 4B, then Llama-2. T4: 4B only.
    A pair whose status is final is skipped by pair_flow."""
    if override:
        return override
    if NIGHT:
        return next((names.split(",") for card, names in (part.split("=") for part in NIGHT.split(";")) if card in gpu), [])
    if "T4" in gpu:
        return ["4b"]
    if "A100" in gpu:
        return ["9b", "4b"]
    return ["4b", "llama2"]


ECHO_RE = re.compile(r"^\s+(saved|skip|resume|gate)|sentences, prompt tokens|Error|out of memory|^DA17C|^power ")
TERMINAL = ("completed", "stopped_no_power", "stopped_low_chrf", "stopped_watchdog", "not_started_forecast", "failed_gate",
            "failed_technical")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(msg):
    print(msg, flush=True)


def load(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def dump(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def echo(line):
    if ECHO_RE.search(line):
        say(re.sub(r", chrF\+\+ [0-9.]+", "", line.rstrip())[:220])      # no chrF of a main run on the screen


class Order:
    def __init__(self, rate, gpu, package, overhead_s, balance):
        self.rate, self.gpu, self.package = rate, gpu, package
        self.balance, self.started = balance, time.time() - overhead_s      # balance of the account when the session began
        self.pid = hashlib.sha256(json.dumps(package, sort_keys=True).encode()).hexdigest()
        self.state = load(W / "state.json") or dict(order="D-A17 cloud_req_core_34", code=CODE, sessions=[], pairs={})
        self.state["sessions"].append(dict(start=utc(), gpu=gpu, rate_units_per_hour=rate, package_id=self.pid, package=package,
                                           overhead_s=round(overhead_s), balance=balance))
        self.overhead = overhead_s      # goes on the clock of the first pair worked on in this session
        self.pair = self.mark = None
        self.save()

    # ---- state and clock
    def save(self):
        self.tick()
        dump(W / "state.json", self.state)

    def tick(self):
        if self.pair and self.mark is not None:
            now = time.time()
            p = self.state["pairs"][self.pair]
            p["used_s"] = round(p["used_s"] + now - self.mark, 1)
            self.mark = now
            p["used_units"] = round(p["used_s"] * self.rate / 3600, 2)

    def units(self, pair):
        return self.state["pairs"].get(pair, {}).get("used_s", 0.0) * self.rate / 3600

    def limit_s(self, pair):
        others = sum(self.units(x) for x in self.state["pairs"] if x != pair) + self.state.get("mem9b", {}).get("units", 0.0)
        return min(self.cap(pair), TOTAL - others) * 3600 / self.rate

    def cap(self, pair):
        return T4_LIMIT if pair == "4b" and "T4" in self.gpu else LIMIT[pair]

    def left(self, pair):
        self.tick()
        to_reserve = (self.balance - RESERVE) * 3600 / self.rate - (time.time() - self.started)
        return min(self.limit_s(pair) - self.state["pairs"][pair]["used_s"], to_reserve)

    def event(self, pair, **kw):
        self.state["pairs"][pair]["events"].append(dict(utc=utc(), **kw))
        self.save()

    def finish(self, pair, status, why=""):
        p = self.state["pairs"][pair]
        p["status"], p["why"] = status, why
        self.save()
        self.tick()
        self.pair = None
        root = W / pair
        dump(root / "pair_meta.json", {**p, "pair": pair, "code_commit": CODE, "package": self.package,
                                       "checkpoint_every": CHECKPOINT, "limit_units": self.cap(pair), "sessions": self.state["sessions"]})
        files = sorted(f for f in root.rglob("*") if f.is_file() and f.name not in ("manifest.sha256", ".partial.jsonl", "pair.done")
                       and not f.name.endswith(".tmp"))
        (root / "manifest.sha256").write_text("".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}\n" for f in files))
        (root / "pair.done").write_text(status + "\n")
        say(f"DA17C PAIR {pair} {status.upper()} {why} | {p['used_units']:.2f} units, {p['used_s'] / 3600:.2f} h, batch {p.get('batch')}")

    def first_rows(self, pair):
        """core 66: the run that started a main model's generation first is the main set. Seen at most one poll (5 s) late."""
        rec = self.state["pairs"][pair].setdefault("first_row", {})
        new = False
        for m in PAIRS[pair]["models"]:
            r = rec.setdefault(m, {})
            # .partial.jsonl: a header line, then a row per checkpoint; outputs.jsonl: a finished cell
            for key, name, need in (("generated", ".partial.jsonl", 2), ("generated", "outputs.jsonl", 1),
                                    ("outputs_jsonl", "outputs.jsonl", 1)):
                if key in r:
                    continue
                for f in sorted((W / pair / "devtest" / m).glob(f"*/*/{name}")):
                    try:
                        lines = f.read_bytes().count(b"\n")
                    except OSError:      # replaced between the listing and the read
                        continue
                    if lines >= need:
                        r[key], new = utc(), True
                        say(f"DA17C {pair} FIRSTROW {m} {key} {r[key]} {f.parent.parent.name}/{f.parent.name}")
                        break
        if new:
            self.save()

    # ---- one child process
    def child(self, pair, label, argv, timeout_s):
        log = W / pair / "logs" / f"{label}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as lf:
            lf.write(f"\n[{utc()}] $ {' '.join(argv)}\n".encode())
            lf.flush()
            start = lf.tell()
            proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT)
        t0, pos, saved, rc = time.time(), start, time.time(), None
        while rc is None:
            time.sleep(5)
            rc = proc.poll()
            with open(log, "rb") as f:
                f.seek(pos)
                new = f.read()
            cut = new.rfind(b"\n") + 1 if rc is None else len(new)
            for line in new[:cut].decode(errors="replace").splitlines():
                echo(line)
            pos += cut
            self.first_rows(pair)
            if time.time() - saved > 30:
                self.save()
                saved = time.time()
            if rc is None and time.time() - t0 > timeout_s:
                proc.kill()
                proc.wait()
                rc = 124
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode(errors="replace")
        with open(log, "ab") as lf:
            lf.write(f"[{utc()}] rc={rc} in {time.time() - t0:.0f} s\n".encode())
        self.save()
        return rc, text

    def step(self, pair, label, argv, seconds_flag=False):
        """'ok', 'watchdog', 'gate' or 'technical' (technical = failed twice)."""
        p = self.state["pairs"][pair]
        if label in p["done"]:
            return "ok"
        while True:
            left = self.left(pair)
            if left <= 60:
                return "watchdog"
            a = argv + ["--max-seconds", f"{left:.0f}"] if seconds_flag else argv
            say(f"DA17C {pair} {label} start, {left / 3600:.2f} h left of the pair's limit")
            t = time.time()
            rc, text = self.child(pair, label, a, left + 900)
            say(f"DA17C {pair} {label} rc={rc} in {time.time() - t:.0f} s")
            if rc == 0:
                p["done"].append(label)
                self.save()
                return "ok"
            if rc in (42, 124):
                return "watchdog"
            kind = "gate" if GATE_RE.search(text) else "technical"
            tail = "\n".join(text.strip().splitlines()[-12:])[-1500:]
            p["failures"][label] = p["failures"].get(label, 0) + 1
            self.event(pair, step=label, kind=kind, rc=rc, attempt=p["failures"][label], tail=tail)
            say(f"DA17C {pair} {label} FAILED ({kind}, attempt {p['failures'][label]}): {tail.splitlines()[-1][:300] if tail else ''}")
            if kind == "gate":
                return "gate"
            if p["failures"][label] >= 2:
                return "technical"

    # ---- one pair
    def run_args(self, pair, model, split, langs):
        return [sys.executable, "-u", "scripts/bits_da17.py", "run", "--model", model, "--langs", ",".join(langs),
                "--schemes", "fp,u16,u8", "--split", split, "--flores-dir", FLORES, "--out", str(W / pair), "--device", "cuda",
                "--regime", "legacy32", "--batch-gate-mode", "harm_equivalence", "--batch-size", str((split == "devtest" and self.state["pairs"][pair].get("main_batch"))
                                                                       or self.state["pairs"][pair]["batch"]), "--max-new-tokens", "256",
                "--checkpoint-every", str(CHECKPOINT), "--package-id", self.pid, "--code-commit", CODE]

    def clean_models(self):
        if os.environ.get("DA17C_KEEP") == "1":      # Modal: the weights stay on the volume between segments
            return
        hub = pathlib.Path(os.environ.get("HF_HOME", "/content/hf")) / "hub"
        for d in hub.glob("models--*"):
            shutil.rmtree(d, ignore_errors=True)

    def reconcile(self, pair):
        """A restored tree may lack files of a step that state.json already marks done: that step runs again (bits_da17 skips the
        cells that are there)."""
        p, spec, root = self.state["pairs"][pair], PAIRS[pair], W / pair
        def cells_there(split, model, langs):
            return all((root / split / model / s / l / f).exists() for s in ("fp", "u16", "u8") for l in langs
                       for f in ("meta.json", "outputs.jsonl"))
        gone = []
        if "probe" in p["done"] and not cells_there("dev", spec["probe"], spec["probe_langs"]):
            gone += ["probe", "power"]
        if "power" in p["done"] and not (root / f"power_{pair}.json").exists():
            gone.append("power")
        for m in spec["models"]:
            if f"main_{m}" in p["done"] and not cells_there("devtest", m, spec["langs"]):
                gone += [f"main_{m}", f"cells_{m}"]
        for label in gone:
            if label in p["done"]:
                p["done"].remove(label)
                self.event(pair, kind="rerun", step=label, note="its files are missing in the restored tree")

    def pair_flow(self, pair):
        spec, root = PAIRS[pair], W / pair
        p = self.state["pairs"].setdefault(pair, dict(status="new", used_s=0.0, used_units=0.0, batch=None, done=[], failures={},
                                                      events=[], gpu=self.gpu, package_id=self.pid))
        if p["status"] in TERMINAL and not (p["status"] == "stopped_watchdog" and RESUME):
            say(f"DA17C PAIR {pair} already {p['status']}")
            return
        if MAIN_CARD and p["gpu"] != self.gpu:      # a probe with missing files is redone, and only on its own card
            self.reconcile(pair)
        probed = "probe" in p["done"] and "power" in p["done"]
        if MAIN_CARD and probed and p["package_id"] == self.pid and p["gpu"] != self.gpu:
            p.setdefault("main_gpu", self.gpu)
        if p.get("main_gpu", p["gpu"]) != self.gpu or p["package_id"] != self.pid or (p["gpu"] != self.gpu and not probed):
            say(f"DA17C FAIL {pair}: started on {p['gpu']} with package {p['package_id'][:12]}, this is {self.gpu} {self.pid[:12]}; not continued here")
            return
        if p["status"] != "new":
            p["events"].append(dict(utc=utc(), kind="restart", note="continued in a new session"))
        p["status"] = "running"
        self.pair, self.mark = pair, time.time() - self.overhead
        self.overhead = 0.0
        self.save()
        say(f"DA17C PAIR {pair} start: limit {self.limit_s(pair) * self.rate / 3600:.1f} units = {self.limit_s(pair) / 3600:.2f} h")

        def stop(res, what):
            status = dict(watchdog="stopped_watchdog", gate="failed_gate", technical="failed_technical")[res]
            self.finish(pair, status, what)

        if pair in FIXED_BATCH and p["batch"] is None:
            p["batch"] = FIXED_BATCH[pair]
            p["done"].append("batch")
            dump(root / "batch.json", dict(pair=pair, batch=p["batch"], rule="chosen by the driver's rule in the start gates, not tested again (core 65)" if pair == "llama2"
                 else "accepted without a new test (core 45, 53)"))
        if p["batch"] is None and not (root / "batch.json").exists() and "batch" in p["done"]:
            p["done"].remove("batch")
        res = self.step(pair, "batch", [sys.executable, "-u", __file__, "batch", pair])
        if res != "ok":
            return stop(res, "batch test")
        if p["batch"] is None:      # fixed once, before the probe, for the whole pair
            p["batch"] = load(root / "batch.json")["batch"]
        self.save()
        fc = load(root / "batch.json") or {}
        if "probe" not in p["done"] and "forecast_probe_s" in fc:
            sec = fc["forecast_probe_s"] + fc["forecast_main_s"]
            end = time.time() + sec + 900      # power and model downloads
            left = self.left(pair)             # min(pair limit, 140 together, balance - 20), less what is spent
            first = "forecast" not in p        # a restarted probe keeps the first decision: less money, the same full forecast
            units = (p["used_s"] + sec) * self.rate / 3600
            p["forecast"] = dict(seconds=sec, units_total=round(units, 1), limit_units=round((p["used_s"] + left) * self.rate / 3600, 1),
                                 end_utc=time.strftime("%d.%m %H:%M", time.gmtime(end)))
            say(f"DA17C {pair} forecast of the whole pair: {sec / 3600:.1f} h more, end {p['forecast']['end_utc']} UTC, "
                f"{units:.1f} units of {p['forecast']['limit_units']}")
            # core 72: PARTIAL (Modal) does not let a pair start whose first forecast the free credit does not pay for
            broke = first and MONEY_S and not PROBE_ONLY and sec > MONEY_S - (time.time() - self.started)
            if end > DEADLINE or (sec > left and not PARTIAL) or broke:      # the calendar stop stays
                return self.finish(pair, "not_started_forecast", f"end {p['forecast']['end_utc']} UTC (latest 05.01 18:00), "
                                   f"{units:.1f} units of {p['forecast']['limit_units']}")
        self.reconcile(pair)
        res = self.step(pair, "probe", self.run_args(pair, spec["probe"], "dev", spec["probe_langs"]), seconds_flag=True)
        if res != "ok":
            return stop(res, f"probe {spec['probe']}")
        self.clean_models()
        chrf = {l: load(root / "dev" / spec["probe"] / "fp" / l / "meta.json")["chrf_fp"] for l in spec["probe_langs"]}
        p["probe_chrf_fp"] = {l: round(v, 2) for l, v in chrf.items()}
        say(f"DA17C {pair} probe chrF_fp {p['probe_chrf_fp']}")
        if min(chrf.values()) < 20.0:
            return self.finish(pair, "stopped_low_chrf", f"probe chrF_fp {p['probe_chrf_fp']}")
        res = self.step(pair, "power", [sys.executable, "-u", "scripts/bits_da17.py", "power", "--probe-root", str(root), "--pair", pair,
                                        "--flores-dir", FLORES, "--out", str(root / f"power_{pair}.json")])
        if res != "ok":
            return stop(res, "power")
        pw = load(root / f"power_{pair}.json")["power"]
        p["power"] = {k: pw[k]["probability"] for k in ("u16", "u8")}
        say(f"DA17C {pair} power u8 {pw['u8']['probability']:.3f} pass={pw['u8']['pass_']}, u16 {pw['u16']['probability']:.3f}")
        if not pw["u8"]["pass_"]:
            return self.finish(pair, "stopped_no_power", f"u8 power {pw['u8']['probability']:.3f} < 0.8")
        if PROBE_ONLY:
            p["status"], p["why"] = "probe_done", "probe and power done, the mains are not started in this run"
            self.save()
            self.tick()
            self.pair = None
            say(f"DA17C PAIR {pair} PROBE_DONE | {p['used_units']:.2f} units, batch {p.get('batch')}")
            return
        if "main_gpu" in p and p.get("main_batch") is None:      # one batch by the rule on that card, before any translation
            if (root / "batch.json").exists() and not (root / "batch_probe.json").exists():
                (root / "batch.json").rename(root / "batch_probe.json")
            res = self.step(pair, "main_batch", [sys.executable, "-u", __file__, "batch", pair])
            if res != "ok":
                return stop(res, "batch test on the mains' card")
            p["main_batch"] = load(root / "batch.json")["batch"]
            self.save()
        if "main_gpu" in p and not p.get("main_forecast"):      # core 71: before the mains, whatever PARTIAL says
            need = (load(root / "batch.json") or {}).get("forecast_main_s")
            have = MONEY_S - (time.time() - self.started) if MONEY_S else self.left(pair)
            if need is None or need > have:
                p["status"], p["why"] = "probe_done", f"mains not started: forecast {need} s, money or limit for {have:.0f} s"
                self.save()
                self.tick()
                self.pair = None
                say(f"DA17C PAIR {pair} MAINS_NOT_STARTED | {p['why']} | batch {p['main_batch']}")
                return
            p["main_forecast"] = dict(need_s=round(need), have_s=round(have))
            self.save()
        for model in spec["models"]:
            res = self.step(pair, f"main_{model}", self.run_args(pair, model, "devtest", spec["langs"]), seconds_flag=True)
            if res != "ok":
                return stop(res, f"main run of {model}")
            self.clean_models()
            res = self.step(pair, f"cells_{model}", [sys.executable, "-u", __file__, "cells", pair, model])
            if res != "ok":
                return stop(res, f"cells of {model}")
        metas = [(f.relative_to(root).parts[0], load(f)) for f in sorted(root.glob("d*/*/*/*/meta.json"))]
        want = 3 * len(spec["probe_langs"]) + 3 * len(spec["models"]) * len(spec["langs"])
        bad = [k for k, v in (("regime", "legacy32"), ("package_id", self.pid), ("code_commit", CODE))
               if any(m.get(k) != v for _, m in metas)]
        cards = dict(dev=p["gpu"], devtest=p.get("main_gpu", p["gpu"]))      # probe cells and main cells
        if any(m.get("gpu_name") != cards[split] for split, m in metas):
            bad.append("gpu_name")
        batches = dict(dev=p["batch"], devtest=p.get("main_batch") or p["batch"])
        if any(((m.get("gates") or {}).get("batch_repro") or {}).get("batch_size") != batches[split] for split, m in metas):
            bad.append("batch_size")
        if len(metas) != want or bad:
            return self.finish(pair, "failed_gate", f"cells {len(metas)} of {want}, mismatching meta: {bad}")
        self.finish(pair, "completed")

    def mem9b(self):
        """Core 35, item 2: does 9B fit the L4 in legacy32? At most 15 minutes, once; only memory and seconds per step."""
        if "mem9b" in self.state:
            return
        t = time.time()
        rc, text = self.child("mem9b", "mem9b", [sys.executable, "-u", __file__, "mem9b"], 900)
        used = time.time() - t
        if rc == 0 and not (W / "mem9b" / "mem9b.json").exists():
            rc, text = 1, "no mem9b.json written"
        self.state["mem9b"] = dict(rc=rc, seconds=round(used), units=round(used * self.rate / 3600, 2))
        self.save()
        self.clean_models()
        say(f"DA17C mem9b end rc={rc}, {used:.0f} s, {self.state['mem9b']['units']} units"
            + ("" if rc == 0 else ": " + (text.strip().splitlines() or [""])[-1][:300]))

    def run(self, tasks):
        say(f"DA17C tasks of this session: {tasks}")
        for task in tasks:
            if task == "mem9b":
                self.mem9b()
            else:
                self.pair_flow(task)
        say("DA17C ORDER END: " + ", ".join(f"{k} {v['status']} {v['used_units']:.1f} units" for k, v in self.state["pairs"].items()))


# ---------------------------------------------------------------- children
def real_batch(D, GEN, torch, runner, tok, dev, langs, b):
    """Seconds of a real batch of b dev prompts (cache u8, the slowest scheme; stops as in the run), per language. The outputs are
    dropped: only the time and the mean number of new tokens are kept."""
    secs, toks = [], []
    for lang in langs:
        ids = [D.tokenize_prompt(tok, D.build_prompt(dev, lang, x)) for x in dev["eng"][D.PROMPT_EXAMPLES:][:b]]
        t = time.time()
        res = GEN.generate_batch(runner, tok, ids, scheme="u8", max_new_tokens=256, batch_size=b, stop_on_newline=True,
                                 eos_token_ids=[tok.eos_token_id], pad_id=tok.pad_token_id)
        torch.cuda.synchronize()
        secs.append(time.time() - t)
        toks.append(sum(len(r["ids"]) for r in res) / len(res))
    return sum(secs) / len(secs), round(sum(toks) / len(toks), 1)


def fit_batch(pair):
    import gc
    import torch
    sys.path[:0] = [os.path.abspath("scripts"), os.path.abspath("python")]
    import bits_da17 as D
    from tenzo.kv import generate as GEN
    spec = PAIRS[pair]
    model, langs = spec["probe"], spec["probe_langs"]
    assert D.PAIRS[pair]["probe_model"] == model and tuple(D.PAIRS[pair]["models"]) == spec["models"]
    t0 = time.time()
    runner, tok = D.load_model_and_tokenizer(model, None, "cuda", "legacy32", 0)
    loaded = time.time() - t0
    dev = {l: D.load_flores(pathlib.Path(FLORES), "dev", l)[0] for l in ("eng",) + langs}
    src = dev["eng"][D.PROMPT_EXAMPLES:] + D.load_flores(pathlib.Path(FLORES), "devtest", "eng")[0]
    prompts = sorted((D.tokenize_prompt(tok, D.build_prompt(dev, l, s)) for l in langs for s in src), key=len, reverse=True)
    total = torch.cuda.get_device_properties(0).total_memory

    def gen(b, n):
        t = time.time()
        GEN.generate_batch(runner, tok, prompts[:b], scheme="u8", max_new_tokens=n, batch_size=b, stop_on_newline=False,
                           eos_token_ids=[-1], pad_id=tok.pad_token_id)      # no stop: the cache grows to prompt + n
        torch.cuda.synchronize()
        return time.time() - t

    def gate_at(b):
        """The gate every `bits_da17.py run` of this pair starts with, at batch size b, on the probe model: the first 32 dev
        prompts of the pair's first language, 32 new tokens, harm equivalence (core 44). Every field but the token ids."""
        ids = [D.tokenize_prompt(tok, D.build_prompt(dev, langs[0], x)) for x in dev["eng"][D.PROMPT_EXAMPLES:][:32]]
        t = time.time()
        g = D.gate_batch_and_repro(runner, tok, ids, schemes=("fp", "u16", "u8"), max_new_tokens=32, pad_id=tok.pad_token_id,
                                   eos_ids=[tok.eos_token_id], batch_size=b, mode="harm_equivalence")
        return dict(ok=g["ok"], mode=g["mode"], prompts=len(ids), new_tokens=32, batch_size=g["batch_size"],
                    seconds=round(time.time() - t), schemes={
                        k: {x: y for x, y in v.items() if x not in ("batch_ids", "single_ids")} for k, v in g["details"].items()})

    def short(g):
        return " ".join(f"{k} {'ok' if v['gate_ok'] else 'RED'}"
                        + (f" (harm {v['harm_ratio']:.3f})" if v.get("harm_ratio") is not None else "")
                        for k, v in g["schemes"].items())

    info = dict(pair=pair, rule="largest of 32,24,16,12,8,6,4,2,1 whose 32-or-fewer longest-prompt worst case (u8 cache, 256 new "
                "tokens) keeps 1.5 GiB free and where the run's own gate passes at that size in all schemes (core 37, 44); <= 32 "
                "because of --checkpoint-every 32",
                longest_prompt_tokens=len(prompts[0]), total_gib=round(total / 2 ** 30, 2))
    gen(1, 4)
    tried, red, fitted, pre, whole = [], False, False, 0.0, 0.0
    top = int(os.environ.get("DA17C_BATCH_MAX", "32"))      # core 61: Llama-2 on the A10G starts at 8
    info["batch_max"] = top
    for b in (x for x in (32, 24, 16, 12, 8, 6, 4, 2, 1) if x <= top):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if fitted:      # a smaller batch of one that fits, fits
            entry = dict(batch=b, fits=True, memory_test="not repeated")
            tried.append(entry)
        else:
            fits, pre, whole = True, 0.0, 0.0
            try:
                pre = gen(b, 1)
                whole = gen(b, 256)
            except torch.cuda.OutOfMemoryError:
                fits = False
            peak = torch.cuda.max_memory_allocated()
            ok = fits and peak <= total - int(1.5 * 2 ** 30)
            entry = dict(batch=b, out_of_memory=not fits, peak_gib=round(peak / 2 ** 30, 2), fits=ok)
            tried.append(entry)
            say(f"DA17C batch {pair} B={b}: {'out of memory' if not fits else f'peak {peak / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB'}"
                f"{', fits' if ok else ''}")
            if not ok:
                continue
            fitted, fitted_b = True, b
        try:
            entry["batch_repro"] = gate_at(b)
        except torch.cuda.OutOfMemoryError:
            entry["batch_repro"] = dict(ok=False, out_of_memory=True)
            say(f"DA17C batch {pair} batch_repro at B={b}: out of memory in the gate itself")
            continue
        say(f"DA17C batch {pair} batch_repro at B={b}: {'PASS' if entry['batch_repro']['ok'] else 'not passed'} "
            f"{short(entry['batch_repro'])}, {entry['batch_repro']['seconds']} s")
        if entry["batch_repro"]["ok"]:
            break
        red = True
    else:
        dump(W / pair / "batch.json", dict(info, batch=None, tried=tried))
        raise SystemExit("DA17C batch_repro gate failed at every batch that fits, B=1 included" if red else "no batch size fits this card")
    step = (whole - pre) / 255      # of the batch whose memory was tested (fitted_b)
    batch_s, new_tokens = real_batch(D, GEN, torch, runner, tok, dev, langs, b)
    one = batch_s / b
    gate_s = entry["batch_repro"]["seconds"]      # each of the three runs of the pair starts with that gate
    probe, main = 5952 * one * 1.05 + 300 + gate_s, 12144 * one * 1.05 + 900 + 2 * gate_s
    rate = float(os.environ.get("DA17C_RATE", "0"))
    say(f"DA17C forecast {pair} (cache u8): load {loaded:.0f} s, step {step:.3f} s at B={fitted_b} longest, real batch {batch_s:.1f} s "
        f"({new_tokens} new tokens on average), {one:.3f} s per sentence: probe "
        f"{probe / 3600:.1f} h = {probe * rate / 3600:.1f} units, main {main / 3600:.1f} h = {main * rate / 3600:.1f} units, "
        f"limit {LIMIT[pair]:.0f} units")
    dump(W / pair / "batch.json", dict(info, batch=b, tried=tried, prefill_s=round(pre, 2), step_s=round(step, 4), step_batch=fitted_b,
                                       real_batch_s=round(batch_s, 2), real_batch_new_tokens=new_tokens, gate_s=gate_s,
                                       forecast_probe_s=round(probe), forecast_main_s=round(main)))


def mem9b():
    import gc
    import torch
    sys.path[:0] = [os.path.abspath("scripts"), os.path.abspath("python")]
    import bits_da17 as D
    from tenzo.kv import generate as GEN
    spec, t0 = PAIRS["9b"], time.time()
    runner, tok = D.load_model_and_tokenizer("mamaylm-9b", None, "cuda", "legacy32", 0)
    loaded = time.time() - t0
    dev = {l: D.load_flores(pathlib.Path(FLORES), "dev", l)[0] for l in ("eng",) + spec["probe_langs"]}
    prompts = sorted((D.tokenize_prompt(tok, D.build_prompt(dev, l, s)) for l in spec["probe_langs"]
                      for s in dev["eng"][D.PROMPT_EXAMPLES:]), key=len, reverse=True)
    total = torch.cuda.get_device_properties(0).total_memory
    out = dict(model="mamaylm-9b", regime="legacy32", gpu=torch.cuda.get_device_name(0), total_gib=round(total / 2 ** 30, 2),
               longest_dev_prompt_tokens=len(prompts[0]), load_s=round(loaded), tried=[], fits=None)

    def gen(b, n):
        t = time.time()
        GEN.generate_batch(runner, tok, prompts[:b], scheme="u8", max_new_tokens=n, batch_size=b, stop_on_newline=False,
                           eos_token_ids=[-1], pad_id=tok.pad_token_id)      # nothing is kept of the output
        torch.cuda.synchronize()
        return time.time() - t

    say(f"DA17C mem9b: loaded in {loaded:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB")
    for b in (8, 4, 2, 1):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        fits, pre, whole = True, 0.0, 0.0
        try:
            pre = gen(b, 1)
            whole = gen(b, 256)
        except torch.cuda.OutOfMemoryError:
            fits = False
        peak = torch.cuda.max_memory_allocated()
        step = (whole - pre) / 255 if fits else None
        ok = fits and peak <= total - int(1.5 * 2 ** 30)
        out["tried"].append(dict(batch=b, out_of_memory=not fits, peak_gib=round(peak / 2 ** 30, 2), prefill_s=round(pre, 2),
                                 step_s=None if step is None else round(step, 4), margin_ok=ok))
        say(f"DA17C mem9b B={b}: {'out of memory' if not fits else f'peak {peak / 2 ** 30:.1f} GiB, {step:.3f} s per step'}"
            f"{', fits with 1.5 GiB free' if ok else ''}")
        if ok:
            batch_s, new_tokens = real_batch(D, GEN, torch, runner, tok, dev, spec["probe_langs"], b)
            one = batch_s / b
            seconds = (5952 + 12144) * one * 1.05 + 1800
            rate = float(os.environ.get("DA17C_RATE", "0"))
            out["fits"] = dict(batch=b, real_batch_s=round(batch_s, 2), real_batch_new_tokens=new_tokens, seconds_per_sentence=round(one, 3), pair_hours=round(seconds / 3600, 1),
                               pair_units=round(seconds * rate / 3600, 1), rate_units_per_hour=rate)
            say(f"DA17C mem9b: whole pair 9B at B={b} about {seconds / 3600:.1f} h = {seconds * rate / 3600:.1f} units")
            break
    else:
        say("DA17C mem9b: no batch of 9B fits this card with 1.5 GiB free")
    dump(W / "mem9b" / "mem9b.json", out)


def cells(pair, model):
    sys.path[:0] = [os.path.abspath("scripts"), os.path.abspath("python")]
    import bits_da17 as D
    spec, bad = PAIRS[pair], []
    for lang in spec["langs"]:
        refs = D.load_flores(pathlib.Path(FLORES), "devtest", lang)[0]
        sets = set()
        for sch in ("fp", "u16", "u8"):
            rows, meta = D.load_cell(W / pair, "devtest", model, sch, lang)
            why = D.gate_cell(rows, meta, model, lang)
            if [r["index"] for r in rows] != list(range(len(refs))):
                why.append(f"{len(rows)} rows instead of 0..{len(refs) - 1}")
            elif any(r["ref_sha256"] != D.sha256_text(refs[r["index"]]) for r in rows):
                why.append("reference hash mismatch")
            need = ("fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16", "prefill_kl_u8",
                    "no_double_quant_u8")
            why += [f"gate {k} not passed" for k in need if not meta.get("gates", {}).get(k, {}).get("ok")]
            if meta.get("regime") != "legacy32":
                why.append(f"regime {meta.get('regime')}")
            sets.add(meta.get("sentence_set_sha256"))
            bad += [f"{sch}/{lang}: {w}" for w in why]
        if len(sets) != 1:
            bad.append(f"{lang}: the three schemes have different sentence sets")
    say(f"DA17C cells {model} devtest: {'PASS' if not bad else 'cells gate failed: ' + str(bad)[:900]}")
    raise SystemExit(1 if bad else 0)


# ---------------------------------------------------------------- the whole order
def versions():
    import numpy
    import sacrebleu
    import torch
    import transformers
    return dict(code_commit=CODE, flores_sha256=FLORES_SHA, python=sys.version.split()[0], torch=str(torch.__version__),
                cuda=str(torch.version.cuda), transformers=transformers.__version__, sacrebleu=sacrebleu.__version__,
                numpy=numpy.__version__)


def run():
    W.mkdir(parents=True, exist_ok=True)
    uptime = float(os.environ.get("DA17C_OVERHEAD_S") or pathlib.Path("/proc/uptime").read_text().split()[0])
    rate = float(pathlib.Path("/content/queues/rate").read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()
    assert head == CODE and not dirty, (head, dirty)
    got = hashlib.sha256((pathlib.Path(FLORES) / "flores200_dataset.tar.gz").read_bytes()).hexdigest()
    assert got == FLORES_SHA, f"FLORES archive {got}"
    balance = float(pathlib.Path("/content/queues/balance").read_text())
    override = pathlib.Path("/content/queues/order")
    os.environ["DA17C_RATE"] = str(rate)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    say(f"DA17C card {gpu}, {rate} units per hour")
    log, rc = W / "selftest.log", 0
    once = os.environ.get("DA17C_SELFTEST_ONCE") == "1" and log.exists() and SELFTEST in log.read_text(errors="replace")
    if not once:      # Modal: a later segment of the same code and image does not pay for it again
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable, "scripts/bits_da17.py", "selftest"], stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace")
    if rc != 0 or SELFTEST not in text:
        say("DA17C FAIL selftest rc=%s: %s" % (rc, "\n".join(text.strip().splitlines()[-5:])[:900]))
        raise SystemExit(1)
    say(f"DA17C {SELFTEST}")
    import torch
    assert torch.cuda.get_device_name(0) == gpu
    o = Order(rate, torch.cuda.get_device_name(0), versions(), uptime, balance)
    o.run(plan(o.gpu, o.state["pairs"], override.read_text().split() if override.exists() else None))


# ---------------------------------------------------------------- selftest of the rules
def selftest():
    global W, FIXED_BATCH, RESUME, PARTIAL, DEADLINE
    import contextlib
    import io
    import tempfile
    results = []

    def scenario(name, script, expect, rate=2.73, state=None, used=None, tasks=("4b", "llama2"), balance=500.0, gpu="Tesla L4"):
        global W
        with tempfile.TemporaryDirectory() as t:
            W = pathlib.Path(t)
            if state:
                dump(W / "state.json", state)
            calls = []

            class Fake(Order):
                def clean_models(self):
                    pass

                def child(self, pair, label, argv, timeout_s):
                    calls.append(f"{pair}:{label}")
                    # every child command the order starts must exist on the command line (mem9b once ran the selftest instead)
                    cmd = argv[argv.index(__file__) + 1] if __file__ in argv else None
                    if cmd is not None and cmd not in COMMANDS:
                        raise AssertionError(f"no such command: {cmd}")
                    if pair == "mem9b":
                        dump(W / "mem9b" / "mem9b.json", dict(fits=None))
                        return 0, "fine\n"
                    spec, root = PAIRS[pair], W / pair
                    acts = script.get(f"{pair}:{label}")
                    act = acts.pop(0) if acts else "ok"
                    if used and label in used:
                        self.state["pairs"][pair]["used_s"] += used[label]
                    if act == "tech":
                        return 1, "Traceback\nRuntimeError: connection reset\n"
                    if act == "oom_gate_word":
                        return 1, "AssertionError: batch/reproducibility gate failed: {}\n"
                    if act == "time":
                        return 42, "time limit reached\n"
                    if label in ("batch", "main_batch"):
                        dump(root / "batch.json", dict(batch=16, forecast_probe_s={"slow": 10 ** 7, "dear": 40000}.get(act, 100),
                                                       forecast_main_s=40000 if act == "dear" else 200))
                    if label == "power":
                        dump(root / f"power_{pair}.json", dict(power=dict(u16=dict(probability=0.5, pass_=False),
                                                                          u8=dict(probability=0.3 if act == "low" else 0.95,
                                                                                  pass_=act != "low"))))
                    if label == "probe" or label.startswith("main_"):
                        split, model, langs = ("dev", spec["probe"], spec["probe_langs"]) if label == "probe" else (
                            "devtest", label[5:], spec["langs"])
                        for sch in ("fp", "u16", "u8"):
                            for lang in langs:
                                dump(root / split / model / sch / lang / "meta.json", dict(
                                    regime="legacy32", package_id=self.pid, code_commit=CODE, gpu_name=self.gpu,
                                    gates=dict(batch_repro=dict(batch_size=int(argv[argv.index("--batch-size") + 1]))),
                                    chrf_fp=12.0 if act == "lowchrf" and lang == "pol" else 40.0))
                    return 0, "fine\n"

            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                o = Fake(rate, gpu, dict(torch="x"), 0.0, balance)
                o.run(plan(gpu, o.state["pairs"]) if tasks is None else list(tasks))
            got = {k: v["status"] for k, v in o.state["pairs"].items()}
            ok = expect(got, calls, o, W)
            results.append(ok)
            if not ok:
                say(f"selftest FAIL {name}: {got} {calls}\n{out.getvalue()[-1500:]}")

    scenario("all ok", {}, lambda g, c, o, w: g == {"4b": "completed", "llama2": "completed"} and (w / "4b" / "pair.done").exists()
             and len(c) == 14 and "batch.json" in (w / "4b" / "manifest.sha256").read_text())
    scenario("one technical failure is repeated", {"4b:probe": ["tech"]},
             lambda g, c, o, w: g["4b"] == "completed" and c.count("4b:probe") == 2 and len(o.state["pairs"]["4b"]["events"]) == 1)
    scenario("two technical failures stop the pair, the next goes", {"4b:main_mamaylm-4b": ["tech", "tech"]},
             lambda g, c, o, w: g == {"4b": "failed_technical", "llama2": "completed"} and "4b:main_bggpt-4b" not in c)
    scenario("a red gate is not repeated", {"4b:probe": ["oom_gate_word"]},
             lambda g, c, o, w: g == {"4b": "failed_gate", "llama2": "completed"} and c.count("4b:probe") == 1)
    scenario("red cells stop the pair", {"llama2:cells_qra-7b": ["oom_gate_word"]},
             lambda g, c, o, w: g["llama2"] == "failed_gate" and "llama2:main_leolm-llama2-7b" not in c)
    scenario("low chrF stops before power", {"llama2:probe": ["lowchrf"]},
             lambda g, c, o, w: g["llama2"] == "stopped_low_chrf" and "llama2:power" not in c)
    scenario("no u8 power, no main runs", {"4b:power": ["low"]},
             lambda g, c, o, w: g["4b"] == "stopped_no_power" and not any(x.startswith("4b:main") for x in c))
    scenario("time limit of bits_da17", {"4b:main_bggpt-4b": ["time"]}, lambda g, c, o, w: g["4b"] == "stopped_watchdog")
    scenario("pair limit 50 units: no new step after it", {}, lambda g, c, o, w: g["4b"] == "stopped_watchdog" and "4b:power" not in c,
             used={"probe": 51 * 3600 / 2.73})
    scenario("140 together: Llama-2 gets what 4B left", {}, lambda g, c, o, w: g["llama2"] == "completed"
             and abs(o.limit_s("llama2") * o.rate / 3600 - 84.65) < 0.1, used={"batch": 0},
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(status="completed", used_s=50 * 3600 / 2.73, used_units=50.0)}))
    pid = hashlib.sha256(json.dumps(dict(torch="x"), sort_keys=True).encode()).hexdigest()
    half = dict(status="running", used_s=100.0, used_units=0.1, batch=16, done=["batch", "probe", "power"], failures={}, events=[],
                gpu="Tesla L4", package_id=pid)
    scenario("continue on the same card: the batch stays", {}, lambda g, c, o, w: g["4b"] == "completed" and "4b:batch" not in c
             and "4b:probe" in c and o.state["pairs"]["4b"]["batch"] == 16 and o.state["pairs"]["4b"]["events"][0]["kind"] == "restart",
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(half, done=["batch"])}))
    scenario("another card does not continue the pair", {}, lambda g, c, o, w: g["4b"] == "running" and not any(x.startswith("4b:") for x in c),
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(half, gpu="NVIDIA A100-SXM4-40GB")}))
    scenario("a done probe whose files are missing runs again", {}, lambda g, c, o, w: g["4b"] == "completed" and "4b:probe" in c
             and "4b:power" in c, state=dict(code=CODE, sessions=[], pairs={"4b": dict(half)}))
    DEADLINE = time.time() + 30 * 3600
    scenario("T4: 4B only, limit 60", {}, lambda g, c, o, w: g == {"4b": "completed"} and c[0] == "4b:batch"
             and abs(o.limit_s("4b") * o.rate / 3600 - 60.0) < 0.1, gpu="Tesla T4", tasks=None, rate=1.32)
    scenario("a forecast past the deadline: not started", {"4b:batch": ["slow"]},
             lambda g, c, o, w: g == {"4b": "not_started_forecast"} and c == ["4b:batch"], gpu="Tesla T4", tasks=None, rate=1.32)
    scenario("more units than the limit: not started, the next pair goes", {"4b:batch": ["dear"]},
             lambda g, c, o, w: g == {"4b": "not_started_forecast", "llama2": "completed"} and "4b:probe" not in c
             and (w / "4b" / "pair.done").exists())
    scenario("the same forecast within the limit of 9B", {"9b:batch": ["dear"]}, lambda g, c, o, w: g["9b"] == "completed",
             tasks=("9b",))
    a100 = "NVIDIA A100-SXM4-40GB"
    scenario("A100: 9B then 4B", {}, lambda g, c, o, w: g == {"9b": "completed", "4b": "completed"} and c[0] == "9b:batch",
             gpu=a100, tasks=None, rate=9.59)
    scenario("L4: 4B, then Llama-2 on the same card", {}, lambda g, c, o, w: g == {"4b": "completed", "llama2": "completed"}
             and c[0] == "4b:batch" and "mem9b" not in o.state, tasks=None)
    scenario("L4 after an A100 session: Llama-2 is still ours", {}, lambda g, c, o, w: g.get("llama2") == "completed", tasks=None,
             state=dict(code=CODE, sessions=[], pairs={"9b": dict(status="completed", used_s=100.0, used_units=0.1)}))
    scenario("L4 after 4B: Llama-2", {}, lambda g, c, o, w: g == {"4b": "completed", "llama2": "completed"}, tasks=None,
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(status="completed", used_s=100.0, used_units=0.1)}))
    scenario("L4 with 4B and 9B done: Llama-2", {}, lambda g, c, o, w: g["llama2"] == "completed" and c[0] == "llama2:batch",
             tasks=None,
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(status="completed", used_s=100.0, used_units=0.1),
                                                       "9b": dict(status="completed", used_s=100.0, used_units=0.1)}))
    scenario("balance - 20 ends a pair before its own limit", {}, lambda g, c, o, w: g["4b"] == "stopped_watchdog",
             balance=30.0, used={"probe": 0}, tasks=("4b",), rate=2.73 * 1e6)
    FIXED_BATCH = {"4b": 32}
    scenario("a fixed batch: no batch test", {}, lambda g, c, o, w: g["4b"] == "completed" and "4b:batch" not in c
             and o.state["pairs"]["4b"]["batch"] == 32 and (w / "4b" / "batch.json").exists(), tasks=("4b",))
    FIXED_BATCH = {}
    was = DEADLINE
    PARTIAL, DEADLINE = True, 0
    scenario("partial does not pass the calendar stop", {"batch": (0, dict(batch=32, forecast_probe_s=100, forecast_main_s=100), 10, "")},
             lambda g, c, o, w: g["4b"] == "not_started_forecast" and "4b:probe" not in c, tasks=("4b",))
    PARTIAL, DEADLINE = False, was
    RESUME = True
    scenario("a pair stopped by the clock continues", {}, lambda g, c, o, w: g["4b"] == "completed" and "4b:batch" not in c,
             tasks=("4b",), state=dict(code=CODE, sessions=[], pairs={"4b": dict(half, status="stopped_watchdog", done=["batch"])}))
    RESUME = False
    scenario("killed by the container's clock (still 'running'): goes on, same batch, no batch test", {},
             lambda g, c, o, w: g["4b"] == "completed" and "4b:batch" not in c and o.state["pairs"]["4b"]["batch"] == 32,
             tasks=("4b",), state=dict(code=CODE, sessions=[], pairs={"4b": dict(half, status="running", batch=32, done=["batch"])}))
    scenario("without RESUME it stays stopped", {}, lambda g, c, o, w: g["4b"] == "stopped_watchdog" and not c, tasks=("4b",),
             state=dict(code=CODE, sessions=[], pairs={"4b": dict(half, status="stopped_watchdog")}))
    with tempfile.TemporaryDirectory() as t:      # core 66: the first row of each main model, header lines not counted
        W = pathlib.Path(t)
        with contextlib.redirect_stdout(io.StringIO()):
            o = Order(2.73, "Tesla L4", dict(torch="x"), 0.0, 500.0)
            o.state["pairs"]["4b"] = dict(used_s=0.0, done=[], events=[])
            cell = W / "4b" / "devtest" / "mamaylm-4b" / "fp" / "ukr"
            cell.mkdir(parents=True)
            (cell / ".partial.jsonl").write_text("{}\n")
            o.first_rows("4b")
            header_only = dict(o.state["pairs"]["4b"]["first_row"]["mamaylm-4b"])
            (cell / ".partial.jsonl").write_text("{}\n{}\n")
            o.first_rows("4b")
        got = o.state["pairs"]["4b"]["first_row"]
        results.append(header_only == {} and list(got["mamaylm-4b"]) == ["generated"] and got["bggpt-4b"] == {}
                       and load(W / "state.json")["pairs"]["4b"]["first_row"] == got)
    global PROBE_ONLY, MAIN_CARD, NIGHT, MONEY_S
    NIGHT = "A100=9b,7b;L4=7b"      # core 71
    scenario("night plan, A100: 9B then 7B", {}, lambda g, c, o, w: g == {"9b": "completed", "7b": "completed"} and c[0] == "9b:batch",
             gpu=a100, tasks=None, rate=9.59)
    scenario("night plan, L4: 7B only", {}, lambda g, c, o, w: g == {"7b": "completed"}, tasks=None)
    scenario("night plan, T4: nothing", {}, lambda g, c, o, w: g == {} and not c, gpu="Tesla T4", tasks=None, rate=1.32)
    NIGHT = ""
    PROBE_ONLY = True
    scenario("probe only: no main model", {}, lambda g, c, o, w: g["llama2"] == "probe_done" and c == ["llama2:batch", "llama2:probe", "llama2:power"]
             and not (w / "llama2" / "pair.done").exists(), tasks=("llama2",))
    PROBE_ONLY = False
    probed = dict(status="probe_done", used_s=100.0, used_units=0.1, batch=4, done=["batch", "probe", "power"], failures={}, events=[],
                  gpu="NVIDIA A10", package_id=hashlib.sha256(json.dumps(dict(torch="x"), sort_keys=True).encode()).hexdigest())

    def probe_tree(w):      # what the A10 run left behind, so that nothing is run again
        for sch in ("fp", "u16", "u8"):
            for lang in ("pol", "deu"):
                cell = w / "llama2" / "dev" / "llama-2-7b" / sch / lang
                dump(cell / "meta.json", dict(regime="legacy32", package_id=probed["package_id"], code_commit=CODE, gpu_name="NVIDIA A10",
                                              gates=dict(batch_repro=dict(batch_size=4)), chrf_fp=40.0))
                (cell / "outputs.jsonl").write_text("{}\n")
        dump(w / "llama2" / "power_llama2.json", dict(power=dict(u16=dict(probability=0.5, pass_=False), u8=dict(probability=0.95, pass_=True))))
        dump(w / "llama2" / "batch.json", dict(batch=4))

    odd = [None]      # a main model whose cells report another batch than its run was given
    for flag, name in ((True, "mains on another card: own batch, probe kept"), (False, "another card without the flag is refused")):
        MAIN_CARD = flag
        with tempfile.TemporaryDirectory() as t:
            W = pathlib.Path(t)
            dump(W / "state.json", dict(code=CODE, sessions=[], pairs={"llama2": json.loads(json.dumps(probed))}))
            probe_tree(W)
            seen = []

            class Other(Order):
                def clean_models(self):
                    pass

                def child(self, pair, label, argv, timeout_s):
                    seen.append((label, argv[argv.index("--batch-size") + 1] if "--batch-size" in argv else None))
                    if label == "main_batch":
                        dump(W / pair / "batch.json", dict(batch=16, forecast_main_s=200))
                    if label.startswith("main_") and label != "main_batch":
                        for sch in ("fp", "u16", "u8"):
                            for lang in ("pol", "deu"):
                                cell = W / pair / "devtest" / label[5:] / sch / lang
                                b = int(argv[argv.index("--batch-size") + 1]) + (label[5:] == odd[0])
                                dump(cell / "meta.json", dict(regime="legacy32", package_id=self.pid, code_commit=CODE,
                                                              gpu_name=self.gpu, gates=dict(batch_repro=dict(batch_size=b)), chrf_fp=40.0))
                    return 0, "fine\n"

            with contextlib.redirect_stdout(io.StringIO()):
                o = Other(2.54, "NVIDIA A100-SXM4-40GB", dict(torch="x"), 0.0, 500.0)
                o.run(["llama2"])
            p = o.state["pairs"]["llama2"]
            ok = (p["status"] == "completed" and [s[0] for s in seen] == ["main_batch", "main_qra-7b", "cells_qra-7b",
                  "main_leolm-llama2-7b", "cells_leolm-llama2-7b"] and seen[1][1] == "16" and p["batch"] == 4 and p["main_batch"] == 16
                  and load(W / "llama2" / "batch_probe.json")["batch"] == 4) if flag else p["status"] == "probe_done" and not seen
            results.append(ok)
            if not ok:
                say(f"selftest FAIL {name}: {p['status']} {seen}")
    MAIN_CARD = True
    MONEY_S = 100.0      # less than the mains' forecast of 200 s
    with tempfile.TemporaryDirectory() as t:
        W = pathlib.Path(t)
        dump(W / "state.json", dict(code=CODE, sessions=[], pairs={"llama2": json.loads(json.dumps(probed))}))
        probe_tree(W)
        seen = []
        with contextlib.redirect_stdout(io.StringIO()):
            o = Other(2.54, "NVIDIA A100-SXM4-40GB", dict(torch="x"), 0.0, 500.0)
            o.run(["llama2"])
        p = o.state["pairs"]["llama2"]
        results.append([s[0] for s in seen] == ["main_batch"] and p["status"] == "probe_done" and "forecast" in p["why"]
                       and not (W / "llama2" / "pair.done").exists())
        if not results[-1]:
            say(f"selftest FAIL mains that do not fit are not started: {p['status']} {seen}")
    MONEY_S = None
    for name, extra in (("probe files gone: the other card does not redo the probe", {}),
                        ("the same after the mains' card was chosen", dict(main_gpu="NVIDIA A100-SXM4-40GB", main_batch=16))):
        with tempfile.TemporaryDirectory() as t:
            W = pathlib.Path(t)
            dump(W / "state.json", dict(code=CODE, sessions=[], pairs={"llama2": {**json.loads(json.dumps(probed)), **extra}}))
            probe_tree(W)
            (W / "llama2" / "dev" / "llama-2-7b" / "u8" / "pol" / "outputs.jsonl").unlink()
            seen = []
            with contextlib.redirect_stdout(io.StringIO()):
                o = Other(2.54, "NVIDIA A100-SXM4-40GB", dict(torch="x"), 0.0, 500.0)
                o.run(["llama2"])
            p = o.state["pairs"]["llama2"]
            results.append(not seen and p["status"] == "probe_done" and "probe" not in p["done"])
            if not results[-1]:
                say(f"selftest FAIL {name}: {p['status']} {p['done']} {seen}")
    odd[0] = "leolm-llama2-7b"
    with tempfile.TemporaryDirectory() as t:
        W = pathlib.Path(t)
        dump(W / "state.json", dict(code=CODE, sessions=[], pairs={"llama2": json.loads(json.dumps(probed))}))
        probe_tree(W)
        seen = []
        with contextlib.redirect_stdout(io.StringIO()):
            o = Other(2.54, "NVIDIA A100-SXM4-40GB", dict(torch="x"), 0.0, 500.0)
            o.run(["llama2"])
        p = o.state["pairs"]["llama2"]
        results.append(p["status"] == "failed_gate" and "batch_size" in p["why"])
        if not results[-1]:
            say(f"selftest FAIL main models with two batches: {p['status']} {p.get('why')}")
    odd[0] = None
    MAIN_CARD = False
    was, PARTIAL, MONEY_S = PARTIAL, True, 100.0      # Modal: less money than the forecast of 300 s
    scenario("Modal: a pair the money does not pay for is not started", {},
             lambda g, c, o, w: g == {"7b": "not_started_forecast"} and c == ["7b:batch"], tasks=("7b",))
    scenario("Modal: a restarted probe is not stopped by the smaller money", {}, lambda g, c, o, w: g == {"7b": "completed"}
             and "7b:probe" in c, tasks=("7b",), state=dict(code=CODE, sessions=[], pairs={"7b": dict(
                 status="running", used_s=100.0, used_units=0.1, batch=16, done=[], failures={}, events=[], gpu="Tesla L4",
                 package_id=probed["package_id"], forecast=dict(seconds=300))}))
    PARTIAL, MONEY_S = was, None
    ran = []
    real, COMMANDS["mem9b"] = COMMANDS["mem9b"], lambda: ran.append("mem9b")
    main(["mem9b"])
    COMMANDS["mem9b"] = real
    results.append(ran == ["mem9b"] and set(COMMANDS) == {"run", "batch", "cells", "mem9b", "selftest"})
    say(f"da17c selftest: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)})")
    raise SystemExit(0 if all(results) else 1)


COMMANDS = {"run": run, "batch": fit_batch, "cells": cells, "mem9b": mem9b, "selftest": selftest}


def main(argv):
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(f"unknown command {argv}: one of {sorted(COMMANDS)}")
    COMMANDS[argv[0]](*argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
