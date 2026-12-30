#!/usr/bin/env python3
"""Order D-A17 preflight (core, cloud_req_core_46): every start gate of `bits_da17.py run` for nine models on one L4, each run to
the end whatever an earlier one says. A diagnostic, not a run: no translation is written, no threshold is changed here, token ids
are dropped. Run from the clone at CODE.

  preflight_da17.py run           selftest, then one child per model in ORDER; everything in OUT/preflight.json
  preflight_da17.py model NAME    (child) the gates of one model

The gates, their inputs and their order are those of bits_da17.generate_cells: prefill fp, then per u16/u8 prefill KL and
no-double-quant, fp parity, batch/repro (harm equivalence at the pair's batch), with the same Meter alive. Probes: dev, mains:
devtest, the pair's first language. The 7B batch is chosen on mistral-7b by the driver's rule (largest of 32..1 whose longest
prompts fit with 1.5 GiB free and where the batch gate passes). The probe batch gates of 4B and Llama-2 were green on this card
type with code 99907ecc and the same gate code: they are copied from PREV, not run again. A batch gate that would not end before
DA17P_DEADLINE (seconds of VM uptime) is recorded as not_run_budget.
"""
import gc
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

OUT = pathlib.Path(os.environ.get("DA17P_OUT", "/content/da17p"))
CODE = "b376c6763279ebaf385b9fd972d86f00eac57f0d"
SELFTEST = "selftest RESULT: PASS (132/132 checks)"
FLORES = os.environ.get("DA17P_FLORES", "/content/flores")
FLORES_SHA = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
PREV = pathlib.Path(os.environ.get("DA17P_PREV", "/content/queues/preflight_da17_prev.json"))
PAIR = {
    "4b": dict(probe_langs=("ukr", "bul"), langs=("ukr", "bul"), batch=32),
    "llama2": dict(probe_langs=("pol", "deu"), langs=("pol", "deu"), batch=6),
    "7b": dict(probe_langs=("deu", "pol"), langs=("pol", "deu"), batch=None),      # chosen on mistral-7b
}
ORDER = [("gemma-3-4b-pt", "4b", "probe"), ("llama-2-7b", "llama2", "probe"),      # the two that were red, first
         ("mamaylm-4b", "4b", "main"), ("bggpt-4b", "4b", "main"), ("qra-7b", "llama2", "main"),
         ("leolm-llama2-7b", "llama2", "main"), ("mistral-7b", "7b", "probe"), ("bielik-7b", "7b", "main"), ("leolm-7b", "7b", "main")]
COPIED = ("gemma-3-4b-pt", "llama-2-7b")
SET = os.environ.get("DA17P_SET", "")
if SET == "7b":      # core 56: only the 7B gates, on the code with the pooled prefill gate; batch 12 as chosen on mistral-7b
    CODE = "2259e6a42b4df6f576c0e6bd0cb93988dff19ca3"
    SELFTEST = "selftest RESULT: PASS (135/135 checks)"
    ORDER = [("mistral-7b", "7b", "probe"), ("bielik-7b", "7b", "main"), ("leolm-7b", "7b", "main")]
    PAIR["7b"]["batch"] = 12
if SET == "l2":      # core 61: the pooled prefill gate alone, on the three Llama-2 models
    CODE = "2259e6a42b4df6f576c0e6bd0cb93988dff19ca3"
    SELFTEST = "selftest RESULT: PASS (135/135 checks)"
    ORDER = [("llama-2-7b", "llama2", "probe"), ("qra-7b", "llama2", "main"), ("leolm-llama2-7b", "llama2", "main")]
if SET == "diag":      # core 62, 63: only the pooled prefill gate on two models, for the run's code and for ds's diagnostic patch
    CODE = os.environ["DA17P_CODE"]
    SELFTEST = "selftest RESULT: PASS (135/135 checks)"
    ORDER = [("leolm-llama2-7b", "llama2", "main"), ("bielik-7b", "7b", "main"), ("llama-2-7b", "llama2", "probe")]      # core 64
    PAIR["7b"]["batch"] = 12
if SET == "l2full":      # core 65: every start gate on the three Llama-2 models before the pair, on the code with the fix
    CODE = os.environ["DA17P_CODE"]
    SELFTEST = os.environ["DA17P_SELFTEST"]
    ORDER = [("llama-2-7b", "llama2", "probe"), ("qra-7b", "llama2", "main"), ("leolm-llama2-7b", "llama2", "main")]
    if os.environ.get("DA17P_MODELS"):      # one container per model may run beside each other, each with its own OUT
        ORDER = [o for o in ORDER if o[0] in os.environ["DA17P_MODELS"].split(",")]
    PAIR["llama2"]["batch"] = int(os.environ["DA17P_BATCH"]) if os.environ.get("DA17P_BATCH") else None
EST_GATE_S = {"4b": 850, "llama2": 1850, "7b": 1850}      # measured on the L4: 755 s (4B, B=32), 1749 s (Llama-2, B=6)
DROP = ("batch_ids", "single_ids", "ours", "reference")


def say(msg):
    print("PF " + msg, flush=True)


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    tmp.replace(path)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in DROP}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def uptime():
    return float(pathlib.Path("/proc/uptime").read_text().split()[0])


def left():
    f = pathlib.Path("/content/queues/deadline")      # core 49: the cap went from 10 to 14 units while the session ran
    return float(f.read_text() if f.exists() else os.environ.get("DA17P_DEADLINE", "1e12")) - uptime()


def short(g):
    """One line of a gate result."""
    if g.get("not_run"):
        return g["not_run"]
    if g.get("error"):
        return "RED " + g["error"][:160]
    s = "ok" if g.get("ok") else "RED"
    if "rel_diff" in g:
        s += f" rel {g['rel_diff']:.4f} (ours {g['mean_ours']:.6f}, bits_measure {g['mean_bits_measure']:.6f}, max {g['max_abs_diff']:.4f})"
    elif "max_abs_diff" in g:
        s += f" max_abs_diff {g['max_abs_diff']:.2e}"
    elif "details" in g:
        s += " B=%s " % g.get("batch_size") + " ".join(
            f"{k} {'ok' if v['gate_ok'] else 'RED'}" + (f" harm {v['harm_ratio']:.3f}" if v.get("harm_ratio") is not None else "")
            for k, v in g["details"].items())
    elif "max_token_diff" in g:
        s += f" max_token_diff {g['max_token_diff']}"
    return s


# ---------------------------------------------------------------- child
def model_gates(name):
    pair, role = next((p, r) for n, p, r in ORDER if n == name)
    sys.path[:0] = [os.path.abspath("scripts"), os.path.abspath("python")]
    import torch
    import bits_da17 as D
    import bits_measure as BM
    from tenzo.kv import generate as GEN
    spec = D.PAIRS[pair]
    split = "dev" if role == "probe" else "devtest"
    langs = tuple(PAIR[pair]["probe_langs" if role == "probe" else "langs"])
    assert langs == tuple(spec["probe_langs" if role == "probe" else "pair_langs"]), (pair, langs, spec)
    assert (name == spec["probe_model"]) if role == "probe" else (name in spec["models"]), (name, spec)
    state = load(OUT / "preflight.json")
    batch = PAIR[pair]["batch"] if pair != "7b" else state.get("batch_7b")
    if SET == "l2full" and batch is None:
        batch = state.get("batch_l2")
    rec = state["models"].setdefault(name, dict(pair=pair, role=role, split=split, lang=langs[0], batch=batch, regime="legacy32",
                                                gates={}))

    gpu = torch.cuda.get_device_name(0)      # core 50: a record of another card is kept beside the new one
    old = rec.get("gpu", state.get("gpu", gpu))
    if rec["gates"] and old != gpu:
        rec.setdefault("gates_other_card", {})[old] = rec["gates"]
        rec["gates"] = {}
    rec["gpu"] = gpu
    if os.environ.get("DA17P_CARD"):      # core 60: e.g. a card that is not the one the runs will use
        rec["card"] = os.environ["DA17P_CARD"]
    rec.pop("not_run", None)      # left by an earlier session that had no time for it
    rec.pop("error", None)
    same = [m["gates"]["batch_repro"]["seconds"] for m in state["models"].values() if m.get("done") and m.get("role") == "main"
            and m.get("pair") == pair and m.get("gpu") == gpu and m["gates"].get("batch_repro", {}).get("seconds")]
    est_gate = 1.05 * max(same) if same else EST_GATE_S[pair] * (0.35 if "A100" in gpu else 1.0)

    def save():
        state["models"][name] = rec
        dump(OUT / "preflight.json", state)

    t0 = time.time()
    runner, tok = D.load_model_and_tokenizer(name, None, "cuda", "legacy32", 0)
    rec["load_s"] = round(time.time() - t0)
    flores = pathlib.Path(FLORES)
    idx, srcs, refs, dev, _ = D.load_split(flores, split, langs[0], skip=(D.PROMPT_EXAMPLES if split == "dev" else 0))
    ids = [D.tokenize_prompt(tok, D.build_prompt(dev, langs[0], s, D.PROMPT_EXAMPLES)) for s in srcs]
    seq = ids[0][:min(64, len(ids[0]))]
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    say(f"{name} ({role}, {split}/{langs[0]}, B={batch}): loaded in {rec['load_s']} s, {len(ids)} prompts")

    def gate(key, fn):
        t = time.time()
        try:
            g = clean(fn())
        except Exception as e:      # a red or broken gate never stops the next one
            g = dict(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}", out_of_memory=isinstance(e, torch.cuda.OutOfMemoryError))
        g.setdefault("seconds", round(time.time() - t, 1))
        rec["gates"][key] = g
        save()
        say(f"{name} {key}: {short(g)} [{g['seconds']} s]")
        runner.state.hook = runner.state.masks = None      # a gate that raised may leave its hook on
        gc.collect()
        torch.cuda.empty_cache()
        return g

    meter = BM.Meter(runner, 64)      # alive for all gates, as in the run
    kl = seq
    if SET in ("7b", "l2", "diag", "l2full"):      # as generate_cells at 2259e6a4: 16 full dev prompts of the pair's first language, pooled
        kl = [D.tokenize_prompt(tok, D.build_prompt(dev, langs[0], s, D.PROMPT_EXAMPLES))
              for s in list(dev["eng"])[D.PROMPT_EXAMPLES:][:16]]
    if SET in ("l2", "diag"):
        for sch in ("u16", "u8"):
            gate(f"prefill_kl_{sch}", lambda: D.gate_prefill_kl(runner, kl, sch, meter=meter))
        del meter
        rec["done"] = True
        rec["seconds"] = round(time.time() - t0)
        save()
        return
    gate("fp_prefill", lambda: D.gate_prefill_fp(runner, seq))
    for sch in ("u16", "u8"):
        gate(f"prefill_kl_{sch}", lambda: D.gate_prefill_kl(runner, kl, sch, meter=meter))
        gate(f"no_double_quant_{sch}", lambda: D.gate_no_double_quant(runner, seq, sch))
    gate("fp_parity", lambda: D.gate_fp_parity(runner, ids[:2], tok, max_new_tokens=16, pad_id=tok.pad_token_id, eos_ids=eos))

    gate_ids = [D.tokenize_prompt(tok, D.build_prompt(dev, langs[0], s, D.PROMPT_EXAMPLES))
                for s in list(dev["eng"])[D.PROMPT_EXAMPLES:][:32]]

    def batch_repro(b):
        return D.gate_batch_and_repro(runner, tok, gate_ids, schemes=["fp", "u16", "u8"], max_new_tokens=32,
                                      pad_id=tok.pad_token_id, eos_ids=eos, batch_size=b, mode="harm_equivalence")

    if name == "llama-2-7b" and SET == "l2full" and batch is None:
        ladder(name, rec, gate, batch_repro, save, D, GEN, torch, runner, tok, flores, dev, langs, state, "llama2", 8)
    elif name in COPIED and SET != "l2full":
        rec["gates"]["batch_repro"] = load(PREV)[name]
        say(f"{name} batch_repro: copied, {short(rec['gates']['batch_repro'])}")
    elif name == "mistral-7b" and SET == "7b":
        rec["gates"]["batch_repro"] = dict(ok=None, not_run="not asked (core 56): green at B=12 with b376c676, batch gate code unchanged")
    elif name == "mistral-7b":
        ladder(name, rec, gate, batch_repro, save, D, GEN, torch, runner, tok, flores, dev, langs, state)
    elif batch is None:
        rec["gates"]["batch_repro"] = dict(ok=None, not_run="not_run_no_batch (mistral-7b gave none)")
    elif left() < est_gate:
        rec["gates"]["batch_repro"] = dict(ok=None, not_run="not_run_budget")
        say(f"{name} batch_repro: not_run_budget, {left():.0f} s left")
    else:
        gate("batch_repro", lambda: batch_repro(batch))
    del meter
    rec["done"] = True
    rec["seconds"] = round(time.time() - t0)
    save()


def ladder(name, rec, gate, batch_repro, save, D, GEN, torch, runner, tok, flores, dev, langs, state, key="7b", top=32):
    """The driver's batch rule (scripts/colab/bits/queues/da17c.py fit_batch) on the 7B probe."""
    probe_langs = tuple(PAIR[key]["probe_langs"])
    lines = {l: D.load_flores(flores, "dev", l)[0] for l in ("eng",) + probe_langs}
    src = lines["eng"][D.PROMPT_EXAMPLES:] + D.load_flores(flores, "devtest", "eng")[0]
    prompts = sorted((D.tokenize_prompt(tok, D.build_prompt(lines, l, s)) for l in probe_langs for s in src), key=len, reverse=True)
    total = torch.cuda.get_device_properties(0).total_memory

    def gen(b, n):
        GEN.generate_batch(runner, tok, prompts[:b], scheme="u8", max_new_tokens=n, batch_size=b, stop_on_newline=False,
                           eos_token_ids=[-1], pad_id=tok.pad_token_id)      # nothing is kept of the output
        torch.cuda.synchronize()

    gen(1, 4)
    tried, fitted = [], False
    rec["ladder"] = tried
    for b in (x for x in (32, 24, 16, 12, 8, 6, 4, 2, 1) if x <= top):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = dict(batch=b)
        tried.append(entry)
        if not fitted:
            try:
                gen(b, 1)
                gen(b, 256)
                fits = True
            except torch.cuda.OutOfMemoryError:
                fits = False
            peak = torch.cuda.max_memory_allocated()
            fitted = fits and peak <= total - int(1.5 * 2 ** 30)
            entry.update(out_of_memory=not fits, peak_gib=round(peak / 2 ** 30, 2), fits=fitted)
            say(f"{name} ladder B={b}: {'out of memory' if not fits else f'peak {peak / 2 ** 30:.1f} GiB'}{', fits' if fitted else ''}")
            if not fitted:
                save()
                continue
        if left() < EST_GATE_S["7b"]:
            entry["not_run"] = "not_run_budget"
            rec["gates"]["batch_repro"] = dict(ok=None, not_run="not_run_budget")
            say(f"{name} batch_repro at B={b}: not_run_budget, {left():.0f} s left")
            return
        g = gate("batch_repro", lambda: batch_repro(b))
        entry.update(gate_ok=g.get("ok"), gate=g)
        if g.get("ok"):
            state["batch_l2" if key == "llama2" else "batch_7b"] = rec["batch"] = b
            save()
            return
        save()


# ---------------------------------------------------------------- parent
def run():
    import hashlib
    OUT.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True).stdout.strip()
    assert head == CODE and not dirty, (head, dirty)
    got = hashlib.sha256((pathlib.Path(FLORES) / "flores200_dataset.tar.gz").read_bytes()).hexdigest()
    assert got == FLORES_SHA, f"FLORES archive {got}"
    lim = pathlib.Path("/content/queues/lim")      # the session's watchdog, seconds: the gates must end before it
    w = float(lim.read_text()) if lim.exists() else 14100.0
    deadline = w - max(240.0, min(900.0, 0.1 * w))      # an A100 session is short (core 50)
    os.environ["DA17P_DEADLINE"] = str(deadline)
    with open(OUT / "selftest.log", "w") as f:
        rc = subprocess.run([sys.executable, "scripts/bits_da17.py", "selftest"], stdout=f, stderr=subprocess.STDOUT).returncode
    text = (OUT / "selftest.log").read_text(errors="replace")
    if rc != 0 or SELFTEST not in text:
        say("FAIL selftest rc=%s: %s" % (rc, "\n".join(text.strip().splitlines()[-5:])[:900]))
        raise SystemExit(1)
    say(SELFTEST)
    import numpy
    import torch
    import transformers
    gpu = torch.cuda.get_device_name(0)
    state = load(OUT / "preflight.json") if (OUT / "preflight.json").exists() else dict(
        order={"7b": "D-A17 7B gates, cloud_req_core_56", "l2": "D-A17 Llama-2 prefill gates, cloud_req_core_61",
               "diag": "D-A17 bielik-7b prefill diagnostic, cloud_req_core_62",
               "l2full": "D-A17 Llama-2 start gates, cloud_req_core_65"}.get(
            SET, "D-A17 preflight, cloud_req_core_46"), code=CODE, gpu=gpu, selftest=SELFTEST, torch=str(torch.__version__),
        transformers=transformers.__version__, numpy=numpy.__version__, batch_7b=PAIR["7b"]["batch"], models={}, complete=False)
    assert state["code"] == CODE, state["code"]
    state.setdefault("cards", [state["gpu"]])      # core 50: L4 or A100, whichever comes first; the card is on every record
    if gpu not in state["cards"]:
        state["cards"].append(gpu)
    for m in state["models"].values():
        if m.get("done"):
            m.setdefault("gpu", state["gpu"])
    if os.environ.get("DA17P_CARD"):
        state["card"] = os.environ["DA17P_CARD"]
    dump(OUT / "preflight.json", state)
    say(f"card {gpu}, deadline at uptime {deadline:.0f} s ({left():.0f} s from now), disk free {shutil.disk_usage(OUT).free / 1e9:.0f} GB")
    for name, pair, role in ORDER:
        state = load(OUT / "preflight.json")
        if state["models"].get(name, {}).get("done"):
            continue
        if left() < 420:
            state["models"][name] = dict(pair=pair, role=role, gates={}, not_run="not_run_budget")
            dump(OUT / "preflight.json", state)
            say(f"{name}: not_run_budget, {left():.0f} s left")
            continue
        log = OUT / "logs" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        with open(log, "a") as lf:
            proc = subprocess.Popen([sys.executable, "-u", __file__, "model", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1"))
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if line.startswith("PF ") or "Error" in line:
                    print(line.rstrip()[:300], flush=True)
            rc = proc.wait()
        if rc != 0:
            state = load(OUT / "preflight.json")
            tail = "\n".join(log.read_text(errors="replace").strip().splitlines()[-6:])[-800:]
            state["models"].setdefault(name, dict(pair=pair, role=role, gates={}))["error"] = f"child rc={rc}: {tail}"
            dump(OUT / "preflight.json", state)
        say(f"{name} child rc={rc} in {time.time() - t:.0f} s")
        for d in (pathlib.Path(os.environ.get("HF_HOME", "/content/hf")) / "hub").glob("models--*"):
            if not os.environ.get("DA17P_KEEP"):      # Modal: the run that follows uses the same weights
                shutil.rmtree(d, ignore_errors=True)
    state = load(OUT / "preflight.json")
    state["complete"] = True
    dump(OUT / "preflight.json", state)
    for name, _, _ in ORDER:
        m = state["models"].get(name, {})
        red = [k for k, g in m.get("gates", {}).items() if g.get("ok") is False]
        skipped = [k for k, g in m.get("gates", {}).items() if g.get("ok") is None]
        say(f"END {name}: " + (m.get("not_run") or ("error " if m.get("error") else "")
                                + (f"RED {red}" if red else "green" if m.get("done") else "incomplete") + (f", not run {skipped}" if skipped else "")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["model"]:
        model_gates(sys.argv[2])
    else:
        raise SystemExit("run | model NAME")
