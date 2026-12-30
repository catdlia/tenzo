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
METER_H = 1.03          # $/h: L4 0.74 + 2 cores + 16 GiB = 0.96, the rest is margin
SEG_S, TIMEOUT_S = 6300, 7200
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
    d = pathlib.Path(f"/tmp/tenzo-colab-scratch/modal_clone_{code[:8]}")
    if not d.exists():
        repo = pathlib.Path(__file__).resolve().parents[3]
        git = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True)
        d.mkdir(parents=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", f"file://{repo}", code)
        git("sparse-checkout", "set", "scripts", "python", "results/2026-12-22_bits/ids")
        git("checkout", "-q", "--detach", code)
    return d


if modal.is_local():
    code = os.environ.get("DA17_CODE", "")
    if code:
        here = pathlib.Path(__file__).resolve().parent
        image = (image.add_local_dir(clone(code), "/root/tenzo")
                 .add_local_file(here / "queues/da17c.py", "/root/da17c.py")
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
    """(dollars of free credit left this month, billed dollars, end of the month as a timestamp)."""
    s = modal.Workspace.from_context().billing.summary()
    return CREDIT + float(s.adjustments.get("Credits", 0)), float(s.billed_cost), s.end.timestamp()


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


@app.function(gpu="L4", cpu=(2.0, 3.0), memory=(16384, 24576), timeout=TIMEOUT_S, **KW)
def segment(job):
    t0 = time.time()
    code, k = job["code"], job["k"]
    w = pathlib.Path(f"/vol/da17c_{code[:8]}")
    mpath = w / f"meter_{job['launch']}.json"
    meter = load(mpath, dict(spent=0.0, segments=[]))      # a preempted segment restarts on the same meter
    meter["spent"] += BOOT_S * METER_H / 3600
    readable = True
    try:
        actual, billed, _ = bill()
    except Exception as e:
        readable, actual, billed = False, None, 0.0
        print("the container cannot read the bill:", repr(e)[:200], flush=True)

    def budget():
        return min(job["left"] - meter["spent"], actual if actual is not None else 1e9) - FLOOR

    seg_s = min(SEG_S, budget() * 3600 / METER_H, job["stop_at"] - time.time())
    meter["segments"].append(dict(k=k, start=time.time(), seconds_allowed=round(seg_s), actual_left=actual))

    def note(why):
        meter["segments"][-1].update(end=why, seconds=round(time.time() - t0))
        dump(mpath, meter)
        vol.commit()
        print(f"SEGMENT {k} END: {why}; meter {meter['spent']:.2f} $ of {job['left'] - FLOOR:.2f}", flush=True)

    if seg_s < 600 or billed > 0 or flags.get("stop"):
        return note(f"not started: {seg_s:.0f} s allowed, billed {billed}, stop flag {flags.get('stop')}")
    git_setup()
    q = pathlib.Path("/content/queues")
    q.mkdir(parents=True, exist_ok=True)
    (q / "rate").write_text(str(METER_H))
    (q / "balance").write_text(str(20 + METER_H * seg_s / 3600))      # the driver keeps 20 units back
    (q / "order").write_text("4b")
    env = dict(os.environ, HF_HOME="/vol/hf", DA17C_W=str(w), DA17C_CODE=code, DA17C_SELFTEST=job["selftest"], DA17C_BATCH="4b:32",
               DA17C_PARTIAL="1", DA17C_RESUME="1", DA17C_KEEP="1", DA17C_SELFTEST_ONCE="1", DA17C_OVERHEAD_S=str(time.time() - t0))
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    p = subprocess.Popen([sys.executable, "-u", "/root/da17c.py", "run"], cwd="/root/tenzo", env=env, start_new_session=True)
    last, asked, why = t0, t0, None
    while p.poll() is None:
        time.sleep(10)
        now = time.time()
        if now - last >= 60 or why:
            meter["spent"] += (now - last) * METER_H / 3600
            last = now
            dump(mpath, meter)
            vol.commit()
        if readable and now - asked >= 300:
            asked = now
            try:
                actual, billed, _ = bill()
            except Exception as e:
                print("bill:", repr(e)[:200], flush=True)
        if flags.get("stop"):
            why = "stop flag"
        elif billed > 0:
            why = "a billed cost appeared"
        elif now >= job["stop_at"]:
            why = "end of the credit month"
        elif budget() <= 0:
            why = "money"
        elif now - t0 >= TIMEOUT_S - 300:
            why = "segment clock"
        if why:
            os.killpg(p.pid, signal.SIGKILL)      # the driver and its children, nothing else
            p.wait()
            break
    meter["spent"] += (time.time() - last) * METER_H / 3600
    status = ((load(w / "state.json") or {}).get("pairs", {}).get("4b") or {}).get("status")
    again = (why == "segment clock" or (why is None and p.returncode == 0 and status == "stopped_watchdog")) and k < 12
    note(f"{why or 'driver ended'} rc={p.returncode} pair={status}{', next segment' if again else ''}")
    if again:
        segment.spawn(dict(job, k=k + 1))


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
    left, billed, month_end = bill()
    stop_at = month_end - 600
    print(f"free credit left {left:.2f} $, billed {billed}, hard stop {time.strftime('%d.%m %H:%M', time.gmtime(stop_at))} UTC")
    assert billed == 0 and left > FLOOR + 1 and stop_at - time.time() > 900, "not started"
    flags["stop"] = None
    job = dict(code=os.environ["DA17_CODE"], selftest=selftest, left=left, stop_at=stop_at, k=0, launch=time.strftime("%m%d_%H%M"))
    call = segment.spawn(job)
    print("launched", job["launch"], call.object_id)
