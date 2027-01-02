#!/usr/bin/env python3
"""D-A22 part A on a Modal L4, one container, on the free credits only (core letter 79, 02.01): the pairs D-A20 (pllum-8b,
krikri-8b) and CoT-SFT (qwen3-8b-de, qwen3-8b-fr). The script of the order (scripts/bits_da22_mmlu.py at DA22_CODE) runs as it
is; this file adds the card, the volume, the money watchdog and the chain of segments. No GPU starts before core's start letter.

  DA22_CODE=<sha> modal run scripts/colab/bits/modal_da22.py::prepare
        CPU only: image, weights and Global-MMLU to the volume, the script's selftest, the answer tokens of every question
  DA22_CODE=<sha> modal run --detach scripts/colab/bits/modal_da22.py::launch --plan plan.json
        L4: the plan is a JSON list of argument lists of the script, run one after the other; {OUT} is the run directory on the
        volume. A finished step is not run again; an unfinished one resumes from its jsonl files. A failed step ends the run.
  modal volume get tenzo-cloud-da22 runs/<tag> DIR                                        results
  stop by hand:   modal.Dict.from_name("tenzo-cloud-da22")["stop"] = "why"
  python scripts/colab/bits/modal_da22.py selftest        the segment loop with a stub, on the laptop, no Modal calls

Money: a meter of the container's seconds (RATE) summed over every launch of one tag, against LIMIT (core 79: 20 $), and the
real credit balance every 5 minutes. Either at its floor stops the run; so does the order's last moment and any billed cost.
Coordinator's rules for Modal: no deploy, no web address, no region, no nonpreemptible, no tokens; a function runs 2 h at most.
"""
import datetime as dt
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import modal

APP = "tenzo-cloud-da22"
CREDIT = 30.0           # $ of free credits a month (Starter)
FLOOR = 0.5             # $ of the credit that stay unused
LIMIT = 20.0            # $ for all Modal work of this order (core 79)
GPU = os.environ.get("DA22_GPU", "L4")      # core 85: "A10" for the whole pair (check and main) if no L4 starts by 12:00 on 02.01
# $/h: card (modal.com/pricing 02.01: L4 0.000206 and A10 0.000275 $/s) + the 2 cores (0.0000131 each) and 16 GiB (0.00000222 each) asked for
RATES = {"L4": 0.99, "A10": 1.24}
RATE = RATES[GPU]
TIMEOUT_S = int(os.environ.get("DA22_TIMEOUT_S", "7200"))      # of one segment; read on the laptop at the launch
DEADLINE = dt.datetime(2027, 1, 5, 4, 0, tzinfo=dt.timezone.utc).timestamp()      # 05.01 06:00 EET (core 78)
MARGIN_S = 300          # the loop ends a segment this long before the function's timeout
BOOT_S = 60             # charged to the meter for the start of a container
PAIR_LANGS = {"pllum-8b": ("pol", "ell"), "krikri-8b": ("pol", "ell"), "qwen3-8b-de": ("deu", "fra"), "qwen3-8b-fr": ("deu", "fra")}
SCRIPT = "/root/tenzo/scripts/bits_da22_mmlu.py"

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
flags = modal.Dict.from_name(APP, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.13").apt_install("git")
         .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu130")
         .pip_install("transformers==5.14.1", "sacrebleu==2.6.0", "numpy==2.4.6", "huggingface_hub", "hf_xet", "pandas", "pyarrow"))


def clone(code):
    """A clean checkout of the code commit on the laptop: what the run reads, nothing else."""
    assert len(code) == 40, "DA22_CODE must be a full commit hash"
    d = pathlib.Path(f"/tmp/tenzo-colab-scratch/modal_clone22_{code[:8]}")
    repo = pathlib.Path(__file__).resolve().parents[3]
    git = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True).stdout.strip()
    if not (d / ".git").exists() or subprocess.run(["git", "-C", str(d), "rev-parse", "-q", "--verify", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip() != code:
        d.mkdir(parents=True, exist_ok=True)
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", f"file://{repo}", code)
        git("sparse-checkout", "set", "scripts", "python")
        git("checkout", "-q", "--detach", code)
    assert git("rev-parse", "HEAD") == code, d
    return d


if modal.is_local():
    if os.environ.get("DA22_CODE"):
        image = image.add_local_dir(clone(os.environ["DA22_CODE"]), "/root/tenzo")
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


def git_setup():
    pathlib.Path("/root/tenzo/.git/refs").mkdir(exist_ok=True)      # empty directories are not uploaded; git needs this one
    for k, v in (("safe.directory", "/root/tenzo"), ("core.fileMode", "false")):      # git ignores safe.directory given with -c
        subprocess.run(["git", "config", "--global", "--add", k, v], check=True)


def clear_orphan(argv, dest):
    """The script refuses jsonl files without a meta.json, and --mode check writes meta.json only after its first cell: a step
    killed before that is begun again, the files moved out of the run."""
    if "--out" in argv:
        out = pathlib.Path(argv[argv.index("--out") + 1])
        if out.is_dir() and not (out / "meta.json").exists() and any(out.rglob("*.jsonl")):
            dest.parent.mkdir(parents=True, exist_ok=True)
            out.rename(dest)
            print(f"orphan {out} -> {dest}", flush=True)


def bill():
    """(dollars of free credit left this month, billed dollars, end of the month as a timestamp, dollars of credit used)."""
    s = modal.Workspace.from_context().billing.summary()
    used = -float(s.adjustments.get("Credits", 0))
    return CREDIT - used, float(s.billed_cost), s.end.timestamp(), used


@app.function(cpu=(2.0, 4.0), memory=(4096, 16384), timeout=3600, **KW)
def prepare_remote(code):
    import types
    os.environ["HF_HOME"] = "/vol/hf"
    git_setup()
    sys.path[:0] = ["/root/tenzo/scripts", "/root/tenzo/python"]
    import bits_da22_mmlu as S
    from huggingface_hub import snapshot_download
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd="/root/tenzo", capture_output=True, text=True).stdout.strip()
    out = {"head_ok": head == code}
    try:
        out["bill_in_container"] = bill()
    except Exception as e:
        out["bill_in_container_error"] = repr(e)[:300]
    for m in PAIR_LANGS:
        t = time.time()
        repo, rev = S.A_MODELS_LOCAL[m][:2]
        d = pathlib.Path(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model*.safetensors", "tokenizer*"]))
        out[f"weights {m}"] = dict(seconds=round(time.time() - t), gib=round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2 ** 30, 1))
        vol.commit()
    for lang in ("eng", "deu", "pol", "ell", "fra", "ukr"):
        S._table(lang)
    vol.commit()
    r = subprocess.run([sys.executable, SCRIPT, "selftest"], cwd="/root/tenzo", capture_output=True, text=True)
    out["selftest"] = dict(rc=r.returncode, tail=(r.stderr[-300:] + r.stdout[-700:]))
    for m, langs in PAIR_LANGS.items():      # the run checks this again; here it costs no GPU time
        tok, src = S.load_tokenizer(model=m)
        expected = S.EXPECTED_ANSWER_IDS[hashlib.sha256(pathlib.Path(src).read_bytes()).hexdigest()]
        data = S.load_filtered(langs=langs)
        sel = S.select_indices(len(data["ids"]), 0, 0)
        for lang in langs:
            seqs = S.MMLURunner.tokenize_prompts(types.SimpleNamespace(tok=tok), S.build_prompts(data, lang, sel), data["ids"], expected)
            out[f"tokens {m} {lang}"] = dict(questions=len(seqs), max_len=max(map(len, seqs)), total=sum(map(len, seqs)))
    return out


def run_segment(job, root, base_argv, cwd, env, bill_fn, stop_fn, commit_fn, spawn_fn,
                poll_s=10, meter_s=60, bill_s=300, margin_s=MARGIN_S, min_s=600, boot_s=BOOT_S):
    """One segment: the plan's unfinished steps as children, the meter, the stops, the next segment. No Modal call of its own."""
    t0 = time.time()
    k = job["k"]
    run = pathlib.Path(root) / "runs" / job["tag"]
    run.mkdir(parents=True, exist_ok=True)
    meter = load(run / "meter.json", dict(spent=0.0, segments=[]))      # every launch of the tag adds to one meter
    state = load(run / "state.json", dict(done=[], status="running"))
    rate = job.get("rate", RATE)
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
        return min(job["limit"] - meter["spent"], seen["actual"] - FLOOR if seen["actual"] is not None else 1e9)

    def save():
        safe("save", lambda: (dump(run / "meter.json", meter), dump(run / "state.json", state), commit_fn()))

    def stopper(spent_since):
        now = time.time()
        if seen["stop"]:
            return "stop flag"
        if seen["billed"] >= 0.01:
            return "a billed cost appeared"
        if now >= job["stop_at"]:
            return "end of the credit month or of the order"
        if budget() - spent_since <= 0:
            return "money"
        if now - t0 >= job["timeout_s"] - margin_s:
            return "segment clock"
        return None

    def end(why, status):
        state["status"] = status
        meter["segments"][-1].update(end=why, seconds=round(time.time() - t0))
        save()
        print(f"SEGMENT {k} END: {why}; meter {meter['spent']:.2f} $ of {job['limit']:.2f}; done {len(state['done'])}/{len(job['plan'])}", flush=True)
        return why

    read_bill()
    read_stop()
    meter["segments"].append(dict(k=k, start=time.time(), actual_left=seen["actual"]))
    seg_s = min(job["timeout_s"] - margin_s, budget() * 3600 / rate, job["stop_at"] - time.time())
    if seg_s < min_s or seen["billed"] >= 0.01 or seen["stop"]:
        return end(f"not started: {seg_s:.0f} s allowed, billed {seen['billed']}, stop flag {seen['stop']}", "stopped")
    last, asked = time.time(), time.time()
    for i, step in enumerate(job["plan"]):
        key = hashlib.sha256(json.dumps(step).encode()).hexdigest()[:16]
        if key in state["done"]:
            continue
        argv = base_argv + [a.replace("{OUT}", str(run)) for a in step]
        print(f"STEP {i + 1}/{len(job['plan'])}: {' '.join(argv[len(base_argv):])}", flush=True)
        clear_orphan(argv, pathlib.Path(root) / "orphans" / f"{job['tag']}_{i + 1}_{time.time_ns()}")
        p = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True)
        why = None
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
                why = stopper((now - last) * rate / 3600)
                if why:
                    break
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)      # the script and its children, nothing else
                p.wait()
        now = time.time()
        meter["spent"] += (now - last) * rate / 3600
        last = now
        if why == "segment clock" and k < 40:
            why = end("segment clock, next segment", "running")
            spawn_fn(dict(job, k=k + 1))
            return why
        if why:
            return end(why, "stopped")
        if p.returncode != 0:
            return end(f"step {i + 1} failed rc={p.returncode}", "failed")
        state["done"].append(key)
        save()
    return end("plan completed", "completed")


@app.function(gpu=GPU, cpu=(2.0, 3.0), memory=(16384, 49152), timeout=TIMEOUT_S, **KW)
def segment(job):
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    git_setup()
    env = dict(os.environ, HF_HOME="/vol/hf", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    mem = pathlib.Path("/vol/runs") / job["tag"] / f"mem_{job['k']}.csv"      # core 84 asks for the peak card memory per model
    mem.parent.mkdir(parents=True, exist_ok=True)
    with open(mem, "a") as f:
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used", "--format=csv,noheader,nounits", "-lms", "1000"], stdout=f)
        try:
            run_segment(job, "/vol", [sys.executable, "-u", SCRIPT], "/root/tenzo", env, bill,
                        lambda: flags.get("stop"), vol.commit, segment.spawn)
        finally:
            smi.kill()
            smi.wait()
    vol.commit()


@app.local_entrypoint()
def prepare():
    print(json.dumps(prepare_remote.remote(os.environ["DA22_CODE"]), indent=1))


@app.local_entrypoint()
def launch(plan: str, tag: str = "a1"):
    steps = json.loads(pathlib.Path(plan).read_text())
    assert steps and all(isinstance(s, list) and all(isinstance(a, str) for a in s) and s[0] == "run" for s in steps), "bad plan"
    left, billed, month_end, used = bill()
    stop_at = min(month_end - 600, DEADLINE)
    print(f"free credit left {left:.2f} $, billed {billed}, hard stop {time.strftime('%d.%m %H:%M', time.gmtime(stop_at))} UTC, "
          f"segment timeout {TIMEOUT_S} s, limit {LIMIT} $, card {GPU} at {RATE} $/h, {len(steps)} steps")
    assert billed < 0.01 and used > 0 and left > FLOOR + 1 and stop_at - time.time() > 900, "not started"
    flags["stop"] = None
    call = segment.spawn(dict(plan=steps, tag=tag, k=0, limit=LIMIT, stop_at=stop_at, timeout_s=TIMEOUT_S, rate=RATE))      # later segments keep it
    print("launched", tag, call.object_id)


# ---------------------------------------------------------------- the segment loop with a stub, on the laptop
STUB = """import pathlib, sys, time
out, sleep, rc = pathlib.Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
time.sleep(sleep)
with open(out, "a") as f:
    f.write(out.name + chr(10))
sys.exit(rc)
"""


def selftest():
    import tempfile
    root = pathlib.Path(tempfile.mkdtemp(prefix="modal_da22_"))
    stub = root / "stub.py"
    stub.write_text(STUB)
    results = []

    def fail():
        raise ConnectionError("made up")

    def case(name, tag, plan, want, spawns, done, limit=20.0, actual=20.0, billed=0.0, stop=None, commit=lambda: None,
             timeout_s=100.0, stop_at=None, bill_fn=None):
        spawned = []
        job = dict(plan=plan, tag=tag, k=0, limit=limit, stop_at=stop_at or time.time() + 3600, timeout_s=timeout_s)
        why = run_segment(job, root, [sys.executable, str(stub)], str(root), dict(os.environ),
                          bill_fn or (lambda: (actual, billed, 0, 1.0)), lambda: stop, commit, spawned.append,
                          poll_s=0.05, meter_s=0.1, bill_s=0.1, margin_s=1.0, min_s=1.0, boot_s=0)
        n = len((load(root / "runs" / tag / "state.json") or {}).get("done", []))
        ok = why.startswith(want) and len(spawned) == spawns and n == done and all(j["k"] == 1 for j in spawned)
        results.append(ok)
        print(("ok  " if ok else "BAD ") + f"{name}: {why} | spawned {len(spawned)}, done {n}")

    s = lambda f, sleep=0.2, rc=0: ["run", "{OUT}/" + f, str(sleep), str(rc)]
    case("two steps complete", "t1", [s("a"), s("b")], "plan completed", 0, 2)
    case("finished steps are not run again", "t1", [s("a"), s("b"), s("c")], "plan completed", 0, 3)
    results.append((root / "runs/t1/a").read_text() == "a\n" and (root / "runs/t1/c").read_text() == "c\n")
    print(("ok  " if results[-1] else "BAD ") + "each step ran once, {OUT} is the run directory")
    case("a failed step ends the run", "t2", [s("a"), s("b", rc=1), s("c")], "step 2 failed", 0, 1)
    case("segment clock", "t3", [s("a"), s("b", sleep=30)], "segment clock", 1, 1, timeout_s=3.0)
    before = load(root / "runs/t3/meter.json")["spent"]
    case("the next segment finishes the plan", "t3", [s("a"), s("b", sleep=30), s("d")], "segment clock", 1, 1, timeout_s=2.5)
    results.append(load(root / "runs/t3/meter.json")["spent"] > before > 0)
    print(("ok  " if results[-1] else "BAD ") + "the meter is carried over")
    case("stop flag", "t4", [s("a")], "not started", 0, 0, stop="by hand")
    case("billed cost", "t5", [s("a")], "not started", 0, 0, billed=0.5)
    case("a rounding remainder is no bill", "t6", [s("a")], "plan completed", 0, 1, billed=0.001)
    case("the order's last moment", "t7", [s("a", sleep=30)], "end of the credit month", 0, 0, stop_at=time.time() + 1.5)
    case("money by the limit", "t8", [s("a", sleep=30)], "money", 0, 0, limit=RATE * 1.5 / 3600)
    orphan = root / "runs/t11/check/m"
    (orphan / "pol").mkdir(parents=True)
    (orphan / "pol/fp.jsonl").write_text("{}\n")
    case("a check step left without meta.json starts again", "t11", [s("a") + ["--out", "{OUT}/check/m"]], "plan completed", 0, 1)
    results.append(not orphan.exists() and len(list((root / "orphans").glob("t11_1_*/pol/fp.jsonl"))) == 1)
    print(("ok  " if results[-1] else "BAD ") + "its files are moved out of the run, not deleted")
    seq = iter([(20.0, 0.0, 0, 1.0)])
    case("money by the real balance", "t9", [s("a", sleep=30)], "money", 0, 0, bill_fn=lambda: next(seq, (0.4, 0.0, 0, 1.0)))
    case("commit and bill errors are survived", "t10", [s("a", sleep=0.5)], "plan completed", 0, 1, commit=fail, bill_fn=fail)
    print(f"modal_da22 selftest: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)})")
    return all(results)


if __name__ == "__main__":
    if sys.argv[1:] != ["selftest"]:
        raise SystemExit("usage: modal_da22.py selftest (everything else goes through `modal run`)")
    sys.exit(0 if selftest() else 1)
