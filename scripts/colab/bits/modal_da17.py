#!/usr/bin/env python3
"""D-A17 on a Modal L4: the pair 4B whole, on the workspace's free credits only (core letters 51-53, 30.12; PLAN support
section 27). The order's driver (queues/da17c.py) runs inside the container as on Colab; this file adds the card, the volume,
the money watchdog and the chain of segments. Coordinator's rules for Modal: no deploy, no web address, no region, no
nonpreemptible, no tokens; no function runs longer than 2 h.

  DA17_CODE=<sha> modal run scripts/colab/bits/modal_da17.py::prepare --selftest "selftest RESULT: PASS (N/N checks)"
                  CPU only: image, weights to the volume, selftest, can a container read the bill
  DA17_CODE=<sha> modal run --detach scripts/colab/bits/modal_da17.py::chaintest        CPU: does a spawned call outlive the laptop
  DA17_CODE=<sha> modal run --detach scripts/colab/bits/modal_da17.py::launch --selftest "..."
                  L4: segments of at most 2 h, each spawns the next; the state is on the volume, finished cells are skipped
  modal volume get tenzo-cloud-da17 da17c_<sha8> DIR                                     results
  stop by hand:   modal.Dict.from_name("tenzo-cloud-da17")["stop"] = "why"
  python scripts/colab/bits/modal_da17.py selftest        the segment loop with a stub driver, on the laptop, no Modal calls
  DA17_CODE=<sha> modal run scripts/colab/bits/modal_da17.py::loadtest                  CPU: the three models load from the volume
A new code commit must be in this repository (git fetch) before DA17_CODE names it (40 hex digits). DA17_TIMEOUT_S lengthens a
segment beyond 2 h, only with core's word. DA17_GPU=A10G asks for that card instead of the L4 (core 57: only if no L4 by 30.12
16:30 and agy agrees); a pair begun on one card is not continued on another (the driver refuses).

Money, two layers: a meter of this launch (METER_H dollars per hour of the container, against the balance read at the launch)
and, where the container may read it, the real balance every 5 minutes. Either at FLOOR stops the run; so does the end of the
credit month, 10 minutes early, and any billed cost above zero.
"""
import datetime as dt
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import modal

APP = "tenzo-cloud-da17"
CREDIT = 30.0           # $ of free credits a month (Starter)
FLOOR = 0.5             # $ that stay unused (core 52, 53)
# the card, read on the laptop at the launch: L4, or A10G when no L4 is given (core 57, with agy's consent); never T4
GPU = os.environ.get("DA17_GPU", "L4")
assert GPU in ("L4", "A10G", "A100-40GB"), GPU
# $/h of the meter: the card (0.74, 0.99) + the 2 cores and 16 GiB asked for (0.22); the real balance is read as well
METER_H = {"L4": 0.99, "A10G": 1.24, "A100-40GB": 2.54}[GPU]      # A100 40 GB: 2.19 + 2 cores + 32 GiB (30.12)
# the L4 takes batch 32 without a new test (core 45); on another card the driver's batch rule runs first (core 57)
BATCH = {"L4": "4b:32", "A10G": "", "A100-40GB": ""}[GPU]
TIMEOUT_S = int(os.environ.get("DA17_TIMEOUT_S", "7200"))      # of one segment; read on the laptop at the launch
DEADLINE = 1799172000      # 05.01.2027 18:00 UTC, the order's last moment (core 39)
MARGIN_S = 300             # the loop ends a segment this long before the function's timeout
BOOT_S = 60             # charged to the meter for the start of a container
MODELS = ("gemma-3-4b-pt", "mamaylm-4b", "bggpt-4b")
FLORES = pathlib.Path.home() / "tenzo-refs/datasets/flores200/flores200_dataset.tar.gz"

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
flags = modal.Dict.from_name(APP, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.13").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.14.1", "sacrebleu==2.6.0", "numpy==2.4.6", "huggingface_hub", "hf_xet"))


def clone(code):
    """A clean checkout of the code commit on the laptop: what the run reads, nothing else."""
    assert len(code) == 40, "DA17_CODE must be a full commit hash"
    d = pathlib.Path(f"/tmp/tenzo-colab-scratch/modal_clone_{code[:8]}")
    repo = pathlib.Path(__file__).resolve().parents[3]
    git = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True).stdout.strip()
    if not (d / ".git").exists() or subprocess.run(["git", "-C", str(d), "rev-parse", "-q", "--verify", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip() != code:
        d.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", f"file://{repo}", code)
        git("sparse-checkout", "set", "scripts", "python", "results/2026-12-22_bits/ids")
        git("checkout", "-q", "--detach", code)
    assert git("rev-parse", "HEAD") == code, d
    return d


if modal.is_local():
    code = os.environ.get("DA17_CODE", "")
    if code:
        here = pathlib.Path(__file__).resolve().parent
        image = (image.add_local_dir(clone(code), "/root/tenzo")
                 .add_local_file(here / "queues/da17c.py", "/root/da17c.py")
                 .add_local_file(here / "queues/preflight_da17.py", "/root/preflight_da17.py")
                 .add_local_file(FLORES, "/content/flores/flores200_dataset.tar.gz"))
KW = dict(image=image, volumes={"/vol": vol}, max_containers=1)


def load(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text())
    except FileNotFoundError:
        return default


def dump(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def bill():
    """(dollars of free credit left this month, billed dollars, end of the month as a timestamp, dollars of credit used)."""
    s = modal.Workspace.from_context().billing.summary()
    used = -float(s.adjustments.get("Credits", 0))
    return CREDIT - used, float(s.billed_cost), s.end.timestamp(), used


def git_setup():
    pathlib.Path("/root/tenzo/.git/refs").mkdir(exist_ok=True)      # empty directories are not uploaded; git needs this one
    for k, v in (("safe.directory", "/root/tenzo"), ("core.fileMode", "false")):
        subprocess.run(["git", "config", "--global", "--add", k, v], check=True)


@app.function(cpu=(1.0, 2.0), memory=(2048, 12288), timeout=1800, **KW)
def prepare_remote(code, selftest):
    git_setup()
    os.environ["HF_HOME"] = "/vol/hf"
    out = {}
    try:
        out["bill_in_container"] = bill()
    except Exception as e:
        out["bill_in_container_error"] = repr(e)[:300]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd="/root/tenzo", capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], cwd="/root/tenzo", capture_output=True, text=True).stdout.strip()
    out["head_ok"], out["dirty"] = head == code, dirty[:300]
    sys.path[:0] = ["/root/tenzo/scripts", "/root/tenzo/python"]
    import bits_measure as BM
    from huggingface_hub import snapshot_download
    for m in MODELS:
        t = time.time()
        repo, rev, *_ = BM.MODELS[m]
        snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model*.safetensors", "tokenizer*"])
        out[f"weights_{m}_s"] = round(time.time() - t)
        vol.commit()
    r = subprocess.run([sys.executable, "scripts/bits_da17.py", "selftest"], cwd="/root/tenzo", capture_output=True, text=True)
    out["selftest_cpu"] = "PASS" if r.returncode == 0 and selftest in r.stdout else (r.stdout + r.stderr)[-1500:]
    r = subprocess.run([sys.executable, "/root/da17c.py", "selftest"], capture_output=True, text=True)
    out["driver_selftest"] = (r.stdout + r.stderr).strip()[-300:]
    return out


@app.function(cpu=0.125, memory=128, timeout=300, **KW)
def hop(tag, n):
    time.sleep(40)
    dump(f"/vol/chain/{tag}_{n}.json", dict(n=n, at=time.time()))
    vol.commit()
    if n < 2:
        hop.spawn(tag, n + 1)


def run_segment(job, root, argv, cwd, q, base_env, bill_fn, stop_fn, commit_fn, spawn_fn,
                poll_s=10, meter_s=60, bill_s=300, margin_s=MARGIN_S, grace_s=600, min_s=1200, boot_s=BOOT_S):
    """One segment: the driver as a child, the meter, the stops, the next segment. No Modal call of its own (selftest)."""
    t0 = time.time()
    code, k = job["code"], job["k"]
    w = pathlib.Path(root) / f"da17c_{code[:8]}"
    mpath = w / f"meter_{job['launch']}.json"
    meter = load(mpath, dict(spent=0.0, segments=[]))      # a preempted segment restarts on the same meter
    rate = job.get("rate", METER_H)      # of the launch: the container does not see the laptop's environment
    meter["spent"] += boot_s * rate / 3600
    seen = dict(actual=None, billed=0.0, stop=None)

    def safe(what, fn):
        """A network error must not end the chain or leave the child running."""
        try:
            return True, fn()
        except Exception as e:
            print(f"{what}: {e!r}"[:300], flush=True)
            return False, None

    def read_bill():
        ok, v = safe("bill", bill_fn)
        if ok:
            seen["actual"], seen["billed"] = v[0], v[1]

    def read_stop():
        ok, v = safe("stop flag", stop_fn)
        if ok:
            seen["stop"] = v

    def budget():
        return min(job["left"] - meter["spent"], seen["actual"] if seen["actual"] is not None else 1e9) - FLOOR

    def save():
        safe("meter", lambda: (dump(mpath, meter), commit_fn()))

    read_bill()
    read_stop()
    seg_s = min(job["timeout_s"] - margin_s, budget() * 3600 / rate, job["stop_at"] - time.time())
    meter["segments"].append(dict(k=k, start=time.time(), seconds_allowed=round(seg_s), actual_left=seen["actual"]))

    def note(why):
        meter["segments"][-1].update(end=why, seconds=round(time.time() - t0))
        save()
        print(f"SEGMENT {k} END: {why}; meter {meter['spent']:.2f} $ of {job['left'] - FLOOR:.2f}", flush=True)
        return why

    if seg_s < min_s or seen["billed"] >= 0.01 or seen["stop"]:
        return note(f"not started: {seg_s:.0f} s allowed, billed {seen['billed']}, stop flag {seen['stop']}")
    q = pathlib.Path(q)
    q.mkdir(parents=True, exist_ok=True)
    (q / "rate").write_text(str(rate))
    # the run stops itself (exit 42, partial rows saved) grace_s before the loop would kill it; the driver keeps 20 units back
    driver_s = min(seg_s, job["timeout_s"] - margin_s - grace_s)
    (q / "balance").write_text(str(20 + rate * driver_s / 3600))
    pair = job.get("pair", "4b")
    (q / "order").write_text(pair)
    env = dict(base_env, DA17C_W=str(w), DA17C_CODE=code, DA17C_SELFTEST=job["selftest"], DA17C_BATCH=job.get("batch", "4b:32"),
               DA17C_BATCH_MAX=str(job.get("batch_max", 32)),
               DA17C_PROBE_ONLY="1" if job.get("probe_only") else "", DA17C_MAIN_CARD="1" if job.get("main_card") else "",
               DA17C_MONEY_S=str(round(budget() * 3600 / rate)),
               DA17C_PARTIAL="1", DA17C_RESUME="1", DA17C_KEEP="1", DA17C_SELFTEST_ONCE="1", DA17C_OVERHEAD_S=str(time.time() - t0))
    p = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True)
    last, asked, why = time.time(), time.time(), None
    try:
        while p.poll() is None:
            time.sleep(poll_s)
            now = time.time()
            if now - last >= meter_s:
                meter["spent"] += (now - last) * rate / 3600
                last = now
                save()
            if now - asked >= bill_s:
                asked = now
                read_bill()
            read_stop()
            if seen["stop"]:
                why = "stop flag"
            elif seen["billed"] >= 0.01:
                why = "a billed cost appeared"
            elif now >= job["stop_at"]:
                why = "end of the credit month or of the order"
            elif budget() - (now - last) * rate / 3600 <= 0:
                why = "money"
            elif now - t0 >= job["timeout_s"] - margin_s:
                why = "segment clock"
            if why:
                break
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)      # the driver and its children, nothing else
            p.wait()
    meter["spent"] += (time.time() - last) * rate / 3600
    status = ((load(w / "state.json") or {}).get("pairs", {}).get(pair) or {}).get("status")
    again = (why == "segment clock" or (why is None and p.returncode == 0 and status == "stopped_watchdog")) and k < 12
    why = note(f"{why or 'driver ended'} rc={p.returncode} pair={status}{', next segment' if again else ''}")
    if again:
        spawn_fn(dict(job, k=k + 1))
    return why


@app.function(gpu=GPU, cpu=(2.0, 3.0), memory=(16384, 49152), timeout=TIMEOUT_S, **KW)
def segment(job):
    git_setup()
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    run_segment(job, "/vol", [sys.executable, "-u", "/root/da17c.py", "run"], "/root/tenzo", "/content/queues",
                dict(os.environ, HF_HOME="/vol/hf"), bill, lambda: flags.get("stop"), vol.commit, segment.spawn)


@app.function(cpu=(2.0, 4.0), memory=(16384, 49152), timeout=1800, **KW)
def load_remote():
    import gc
    import resource
    git_setup()
    os.environ["HF_HOME"] = "/vol/hf"
    os.chdir("/root/tenzo")
    sys.path[:0] = ["/root/tenzo/scripts", "/root/tenzo/python"]
    import bits_da17 as D
    out = {}
    for m in MODELS:
        t = time.time()
        runner, tok = D.load_model_and_tokenizer(m, None, "cpu", "legacy32", 0)
        out[m] = dict(seconds=round(time.time() - t), peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1))
        print(m, out[m], flush=True)
        del runner, tok
        gc.collect()
    return out


# ---------------------------------------------------------------- the 7B start gates (queues/preflight_da17.py, set 7b), only with core's word
G7_TIMEOUT_S = 5400      # the money watchdog of this short job: 1.5 h of an A10G with 32 GiB is about 2 $
G7_MODELS = ("mistral-7b", "bielik-7b", "leolm-7b")


L2_MODELS = ("llama-2-7b", "qra-7b", "leolm-llama2-7b")


@app.function(cpu=(2.0, 4.0), memory=(4096, 16384), timeout=3600, **KW)
def fetch7_remote(models=G7_MODELS, home="/vol/hf7"):      # hf7: the preflight deletes a model's weights after its gates
    git_setup()
    os.environ["HF_HOME"] = home
    sys.path[:0] = ["/root/tenzo/scripts", "/root/tenzo/python"]
    import bits_measure as BM
    from huggingface_hub import snapshot_download
    out = {}
    for m in models:
        t = time.time()
        repo, rev, *_ = BM.MODELS[m]
        d = pathlib.Path(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model*.safetensors", "tokenizer*",
                                                                               "pytorch_model*.bin"]))
        out[m] = dict(seconds=round(time.time() - t), gib=round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2 ** 30, 1),
                      weights=sorted(f.name for f in d.iterdir() if f.suffix in (".safetensors", ".bin")))
        vol.commit()
    return out


@app.function(gpu="A10G", cpu=(2.0, 3.0), memory=(32768, 65536), timeout=G7_TIMEOUT_S, **KW)
def gates7_remote(which="7b", out="/vol/da17g7", home="/vol/hf7", keep="", code="", more=None, min_left=3.0):
    left, billed, _, _ = bill()
    assert billed < 0.01 and left > min_left, ("not started", left, billed)
    git_setup()
    q = pathlib.Path("/content/queues")
    q.mkdir(parents=True, exist_ok=True)
    up = float(pathlib.Path("/proc/uptime").read_text().split()[0])
    (q / "deadline").write_text(str(up + G7_TIMEOUT_S - 600))      # what the preflight reads before a long gate
    card = "A10G (не карта друга)" if which == "7b" else "A10G"
    env = dict(os.environ, HF_HOME=home, DA17P_SET=which, DA17P_OUT=out, DA17P_CARD=card, DA17P_KEEP=keep, DA17P_CODE=code, **(more or {}),
               PYTHONPATH="/root/tenzo/scripts:/root/tenzo/python")
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    p = subprocess.Popen([sys.executable, "-u", "/root/preflight_da17.py", "run"], cwd="/root/tenzo", env=env)
    while p.poll() is None:
        time.sleep(30)
        try:
            vol.commit()
        except Exception as e:
            print("commit:", repr(e)[:200], flush=True)
    vol.commit()
    return p.returncode


@app.local_entrypoint()
def fetch7():
    print(json.dumps(fetch7_remote.remote(), indent=1))


@app.local_entrypoint()
def gates7():
    print("launched", gates7_remote.spawn().object_id)


@app.local_entrypoint()
def fetchl2():
    print(json.dumps(fetch7_remote.remote(L2_MODELS, "/vol/hf"), indent=1))


@app.local_entrypoint()
def gatesl2():
    print("launched", gates7_remote.spawn("l2", "/vol/da17gl", "/vol/hf", "1").object_id)


@app.local_entrypoint()
def fetchdiag():
    print(json.dumps(fetch7_remote.remote(("bielik-7b",), "/vol/hf"), indent=1))


@app.local_entrypoint()
def gatesdiag():
    code = os.environ["DA17_CODE"]
    print("launched", gates7_remote.spawn("diag", f"/vol/da17d_{code[:8]}", "/vol/hf", "1", code).object_id)


@app.local_entrypoint()
def gatesl2full():
    code, models = os.environ["DA17_CODE"], os.environ.get("DA17_MODELS", "")
    more = dict(DA17P_SELFTEST=os.environ["DA17_SELFTEST"], DA17P_MODELS=models, DA17P_BATCH=os.environ.get("DA17_BATCH", ""))
    tag = models.split(",")[0].replace("-", "") if models else "all"
    print("launched", gates7_remote.spawn("l2full", f"/vol/da17gf_{code[:8]}_{tag}", "/vol/hf", "1", code, more, 1.0).object_id)


@app.local_entrypoint()
def loadtest():
    print(json.dumps(load_remote.remote(), indent=1))


@app.local_entrypoint()
def prepare(selftest: str):
    print(json.dumps(prepare_remote.remote(os.environ["DA17_CODE"], selftest), indent=1))


@app.local_entrypoint()
def chaintest():
    tag = time.strftime("%H%M%S")
    hop.spawn(tag, 0)
    print("chain", tag)


@app.local_entrypoint()
def launch(selftest: str):
    left, billed, month_end, used = bill()
    stop_at = min(month_end - 600, DEADLINE)
    print(f"free credit left {left:.2f} $, billed {billed}, hard stop {time.strftime('%d.%m %H:%M', time.gmtime(stop_at))} UTC, "
          f"segment timeout {TIMEOUT_S} s")
    # used > 0: this month's bill is seen to be covered by credits (on the 1st run a tiny CPU job first)
    assert billed < 0.01 and used > 0 and left > FLOOR + 1 and stop_at - time.time() > 900, "not started"
    flags["stop"] = None
    print(f"card {GPU}, meter {METER_H} $/h, batch {BATCH or 'by the rule'}")
    pair = os.environ.get("DA17_PAIR", "4b")
    assert pair != "4b" or GPU != "A100-40GB", "the 4B pair is closed"
    extra = dict(rate=METER_H, batch=BATCH)
    if pair in ("llama2", "7b"):      # core 61, 70: a 7B model asks for 32 GiB of host memory, hence the rate
        assert GPU in ("A10G", "A100-40GB"), GPU
        fixed = os.environ.get("DA17_BATCH", "")      # core 65: the batch the start gates chose by that rule, "llama2:4"
        assert not fixed or fixed.startswith(pair + ":"), fixed
        # core 70: the Llama-2 probe stays on the A10G and its mains go to the A100, so there the probe run stops after power
        probe_only = os.environ.get("DA17_PROBE_ONLY", "1" if (pair, GPU) == ("llama2", "A10G") else "0") == "1"
        extra = dict(rate=1.36 if GPU == "A10G" else METER_H, batch=fixed, batch_max=8 if GPU == "A10G" else 32,
                     probe_only=probe_only, main_card=os.environ.get("DA17_MAIN_CARD") == "1")
    print(f"pair {pair}, {extra}")
    job = dict(code=os.environ["DA17_CODE"], selftest=selftest, left=left, stop_at=stop_at, k=0, timeout_s=TIMEOUT_S, pair=pair,
               **extra,
               launch=time.strftime("%m%d_%H%M"))
    call = segment.spawn(job)
    print("launched", job["launch"], call.object_id)


# ---------------------------------------------------------------- the segment loop with a stub driver, on the laptop
STUB = """import json, os, pathlib, sys, time
w = pathlib.Path(os.environ["DA17C_W"]); w.mkdir(parents=True, exist_ok=True)
status, sleep, rc = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
(w / "state.json").write_text(json.dumps({"pairs": {"4b": {"status": "running"}}}))
time.sleep(sleep)
(w / "state.json").write_text(json.dumps({"pairs": {"4b": {"status": status}}}))
sys.exit(rc)
"""


def selftest():
    import tempfile
    root = pathlib.Path(tempfile.mkdtemp(prefix="modal_da17_"))
    stub = root / "stub.py"
    stub.write_text(STUB)
    results = []

    def fail():
        raise ConnectionError("made up")

    def case(name, want, spawns, status="stopped_watchdog", sleep=0.2, rc=0, left=8.0, actual=8.0, billed=0.0, stop=None,
             commit=lambda: None, timeout_s=100.0, stop_at=None, launch=None, bill_fn=None):
        spawned = []
        job = dict(code="c" * 40, selftest="x", left=left, stop_at=stop_at or time.time() + 3600, k=0, timeout_s=timeout_s,
                   launch=launch or name.replace(" ", "_"))
        why = run_segment(job, root, [sys.executable, str(stub), status, str(sleep), str(rc)], str(root), root / "q",
                          dict(os.environ), bill_fn or (lambda: (actual, billed, 0, 1.0)), lambda: stop, commit, spawned.append,
                          poll_s=0.05, meter_s=0.1, bill_s=0.1, margin_s=1.0, grace_s=0.0, min_s=1.0, boot_s=0)
        ok = why.startswith(want) and len(spawned) == spawns and all(j["k"] == 1 for j in spawned)
        results.append(ok)
        print(("ok  " if ok else "BAD ") + f"{name}: {why} | spawned {len(spawned)}")

    case("stopped by the pair clock", "driver ended", 1)
    case("completed", "driver ended", 0, status="completed")
    case("driver crash", "driver ended rc=1", 0, rc=1, status="running")
    case("segment clock", "segment clock", 1, sleep=30, timeout_s=2.5, launch="carry")
    before = load(root / ("da17c_" + "c" * 8) / "meter_carry.json")["spent"]
    case("same launch keeps the meter", "segment clock", 1, sleep=30, timeout_s=2.5, launch="carry")
    after = load(root / ("da17c_" + "c" * 8) / "meter_carry.json")["spent"]
    results.append(after > before > 0)
    print(("ok  " if results[-1] else "BAD ") + f"meter carried: {before:.6f} -> {after:.6f}")
    case("stop flag", "not started", 0, stop="by hand")
    case("billed cost", "not started", 0, billed=0.5)
    case("a rounding remainder is no bill", "driver ended", 1, billed=0.001)
    case("end of the month", "end of the credit month", 0, sleep=30, stop_at=time.time() + 1.5)
    case("money by the meter", "money", 0, sleep=30, left=FLOOR + METER_H * 1.5 / 3600)
    seq = iter([(8.0, 0.0, 0, 1.0)])
    case("money by the real balance", "money", 0, sleep=30, bill_fn=lambda: next(seq, (0.4, 0.0, 0, 1.0)))
    case("commit and bill errors are survived", "driver ended", 1, sleep=0.5, commit=fail, bill_fn=fail)
    print(f"modal_da17 selftest: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)})")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] != ["selftest"]:
        raise SystemExit("usage: modal_da17.py selftest (everything else goes through `modal run`)")
    sys.exit(0 if selftest() else 1)
