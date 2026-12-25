#!/usr/bin/env python3
"""D-A17 helpers on the VM (cloud), around core's scripts/bits_da17.py (not changed). No chrF number is printed but a red gate's.

  da17_check.py step1 DIR          core's first check: the bf16 gates in the meta.json of the six 4-sentence cells of
                                   gemma-2-9b-it (prefill KL and fp prefill < 1e-5, bf16/legacy32 ratio in [0.75, 1.35]), s per step
  da17_check.py time PAIR LIM_S [UNITS]  batch size for the pair from its longest FLORES prompts (bf16, cache u8), seconds per
                                   prefill and per decode step, forecast of probe and main; writes /content/da17/batch.PAIR, fc.PAIR
  da17_check.py total LIM_S ELAPSED UNITS  the forecast of the whole order from the fc.PAIR files; exit 3 when over LIM_S
  da17_check.py selftest           checks step1 and total on made-up files
  da17_check.py power POWER.json   probability of the probe at u8 and u16; exit 0 when u8 passes (core: >= 0.8)
  da17_check.py cells MODEL LANGS  gates of the six devtest cells of a main model (bits_da17.gate_cell, recorded run gates,
                                   sentence and reference hashes), which `run` itself does not check; exit 1 when red
"""
import json
import pathlib
import sys
import time

sys.path[:0] = ["scripts", "python"]      # run from the clone at core's commit
W = pathlib.Path("/content/da17")
FL = pathlib.Path("/content/flores")
NEED = ("fp_prefill", "regime_check", "fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16", "prefill_kl_u8",
        "no_double_quant_u8")


def timing(pair, lim):
    import torch
    import bits_da17 as D
    from tenzo.kv import generate as GEN
    spec = D.PAIRS[pair]
    model, langs = spec["probe_model"], spec["probe_langs"]
    t0 = time.time()
    runner, tok = D.load_model_and_tokenizer(model, None, "cuda", "bf16", 0, log=lambda *a: None)
    loaded = time.time() - t0
    dev = {l: D.load_flores(FL, "dev", l)[0] for l in ("eng",) + langs}
    src = dev["eng"][D.PROMPT_EXAMPLES:] + D.load_flores(FL, "devtest", "eng")[0]
    prompts = sorted((D.tokenize_prompt(tok, D.build_prompt(dev, l, s)) for l in langs for s in src), key=len, reverse=True)
    cfg = runner.config.get_text_config() if hasattr(runner.config, "get_text_config") else runner.config
    heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_token = cfg.num_hidden_layers * 2 * heads * head * 2          # bytes, bf16 cache
    total = torch.cuda.get_device_properties(0).total_memory

    def gen(b, n):
        t = time.time()
        res = GEN.generate_batch(runner, tok, prompts[:b], scheme="u8", max_new_tokens=n, batch_size=b, stop_on_newline=False,
                                 pad_id=tok.pad_token_id)
        torch.cuda.synchronize()
        return time.time() - t, max(len(r["ids"]) for r in res)

    gen(1, 4)
    for b in ((64, 48, 32, 24) if total > 30 * 2 ** 30 else ()) + (16, 12, 8, 6, 4, 2, 1):   # large ones only on a 40 GB card
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            pre, _ = gen(b, 1)
            whole, steps = gen(b, 25)
            peak = torch.cuda.max_memory_reserved()
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"DA17TIME {pair} B={b}: out of memory", flush=True)
            continue
        grow = int(1.5 * b * 200 * kv_token)      # the cache of the longest translations still grows after these steps
        if peak + grow > total - 2 * 2 ** 30:
            print(f"DA17TIME {pair} B={b}: too tight, peak {peak / 2 ** 30:.1f} + growth {grow / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB", flush=True)
            continue
        break
    else:
        print(f"DA17TIME {pair}: no batch size fits this card", flush=True)
        sys.exit(2)
    step = (whole - pre) / max(steps - 1, 1)
    lens = [[len(tok(r, add_special_tokens=False)["input_ids"]) + 2 for r in dev[l][D.PROMPT_EXAMPLES:]] for l in langs]
    mx = [max(x[i:i + b]) for x in lens for i in range(0, len(x), b)]
    typ = sum(mx) / len(mx)
    one = (pre + typ * step) / b
    probe, main = 5952 * one * 1.05 + 120, 12144 * one * 1.05 + 480
    u = float(sys.argv[4]) if len(sys.argv) > 4 else 35.0      # the order's units on this card
    print(f"DA17TIME {pair} ({model}): load {loaded:.0f} s, B={b}, peak {peak / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB, longest prompt {len(prompts[0])} tokens, "
          f"prefill {pre:.1f} s, step {step:.3f} s, steps per batch ~{typ:.0f}, {one:.2f} s per sentence: "
          f"probe {probe:.0f} s = {probe * u / lim:.1f} units, main {main:.0f} s = {main * u / lim:.1f} units", flush=True)
    (W / f"batch.{pair}").write_text(str(b))
    (W / f"fc.{pair}").write_text(f"{probe:.0f} {main:.0f}\n")


def step1(d):
    root = pathlib.Path(d) / "dev" / "gemma-2-9b-it"
    bad, speed, shown = [], [], None
    for sch in ("fp", "u16", "u8"):
        for lang in ("ukr", "bul"):
            cell = root / sch / lang
            if not (cell / "meta.json").exists():
                bad.append(f"{sch}/{lang}: no meta.json")
                continue
            meta = json.loads((cell / "meta.json").read_text(encoding="utf-8"))
            g = meta.get("gates", {})
            if meta.get("regime") != "bf16":
                bad.append(f"{sch}/{lang}: regime {meta.get('regime')}")
            bad += [f"{sch}/{lang}: gate {k} not passed" for k in NEED if not g.get(k, {}).get("ok")]
            for k in ("fp_prefill", "prefill_kl_u16", "prefill_kl_u8"):
                v = g.get(k, {}).get("max_abs_diff")
                if not (isinstance(v, (int, float)) and v < 1e-5):
                    bad.append(f"{sch}/{lang}: {k} max_abs_diff {v}")
            for q in ("u16", "u8"):
                v = g.get("regime_check", {}).get("schemes", {}).get(q, {}).get("ratio")
                if not (isinstance(v, (int, float)) and 0.75 <= v <= 1.35):
                    bad.append(f"{sch}/{lang}: bf16/legacy32 ratio {q} {v}")
            shown = shown or g
            rows = [json.loads(x) for x in (cell / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
            tokens = sum(len(r["ids"]) for r in rows)
            speed.append(f"{sch}/{lang} {meta.get('seconds', 0) / max(tokens, 1):.3f}")
    if shown:
        f = lambda k: shown.get(k, {}).get("max_abs_diff", float("nan"))
        r = lambda q: shown.get("regime_check", {}).get("schemes", {}).get(q, {}).get("ratio", float("nan"))
        print(f"DA17STEP1 gates: max diff fp prefill {f('fp_prefill'):.1e}, prefill KL u16 {f('prefill_kl_u16'):.1e}, "
              f"u8 {f('prefill_kl_u8'):.1e} (< 1e-5); bf16/legacy32 KL u16 {r('u16'):.3f}, u8 {r('u8'):.3f} (0.75..1.35)", flush=True)
    print(f"DA17STEP1 s per generated token at batch 1: {', '.join(speed)}", flush=True)
    print(f"DA17STEP1 {'PASS' if not bad else 'FAIL ' + str(sorted(set(bad)))[:500]}", flush=True)
    sys.exit(1 if bad else 0)


def total(lim, elapsed, units):
    parts, s, missing = [], elapsed, []
    for pair in ("7b", "9b", "4b", "llama2"):
        f = W / f"fc.{pair}"
        if not f.exists():
            missing.append(pair)
            continue
        probe, main = (float(x) for x in f.read_text().split())
        s += probe + main + 200      # 200 s: the power bootstrap of the pair, on the CPU while the card waits
        parts.append(f"{pair} {(probe + main + 200) * units / lim:.1f}")
    u = lambda x: x * units / lim
    print(f"DA17FORECAST units: spent {u(elapsed):.1f}, probe + main per pair: {', '.join(parts) or 'none'}"
          f"{'; NO TIMING for ' + ','.join(missing) if missing else ''}; whole order {u(s):.1f} of {units:.0f} "
          f"({s:.0f} s of {lim:.0f}): {'fits' if s <= lim else 'OVER'}", flush=True)
    sys.exit(0 if s <= lim and parts else 3)


def selftest():
    import contextlib
    import io
    import tempfile
    global W
    ok = []

    def rc(fn, *a):
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                fn(*a)
        except SystemExit as e:
            return e.code, out.getvalue()
        return None, out.getvalue()

    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        gates = {k: dict(ok=True, max_abs_diff=1e-7) for k in NEED}
        gates["regime_check"] = dict(ok=True, schemes={q: dict(ratio=1.01) for q in ("u16", "u8")})

        def cells_(g, regime="bf16"):
            for sch in ("fp", "u16", "u8"):
                for lang in ("ukr", "bul"):
                    d = t / "dev" / "gemma-2-9b-it" / sch / lang
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "meta.json").write_text(json.dumps(dict(regime=regime, gates=g, seconds=4.0)))
                    (d / "outputs.jsonl").write_text(json.dumps(dict(ids=[1] * 40)) + "\n")

        cells_(gates)
        c, out = rc(step1, t)
        ok.append(c == 0 and "0.100" in out and "PASS" in out)
        cells_({**gates, "prefill_kl_u8": dict(ok=True, max_abs_diff=2e-5)})
        ok.append(rc(step1, t)[0] == 1)
        cells_({**gates, "regime_check": dict(ok=True, schemes={"u16": dict(ratio=1.4), "u8": dict(ratio=1.0)})})
        ok.append(rc(step1, t)[0] == 1)
        cells_(gates, "legacy32")
        ok.append(rc(step1, t)[0] == 1)
        W = t
        for pair in ("7b", "9b", "4b", "llama2"):
            (t / f"fc.{pair}").write_text("1000 2000\n")
        c, out = rc(total, 13138.0, 300.0, 35.0)
        ok.append(c == 0 and "fits" in out and "of 35" in out)
        ok.append(rc(total, 13138.0, 900.0, 35.0)[0] == 3)
    print(f"da17_check selftest: {'PASS' if all(ok) else 'FAIL ' + str(ok)} ({sum(ok)}/{len(ok)})")
    sys.exit(0 if all(ok) else 1)


def power(path):
    d = json.loads(pathlib.Path(path).read_text())
    u8, u16 = d["power"]["u8"], d["power"]["u16"]
    print(f"DA17POWER {d['pair']}: u8 probability {u8['probability']:.3f} pass={u8['pass_']}, u16 probability {u16['probability']:.3f} "
          f"pass={u16['pass_']}", flush=True)
    sys.exit(0 if u8["pass_"] else 1)


def cells(model, langs):
    import bits_da17 as D
    bad = []
    for lang in langs.split(","):
        refs = D.load_flores(FL, "devtest", lang)[0]
        sets = set()
        for sch in ("fp", "u16", "u8"):
            rows, meta = D.load_cell(W / "out", "devtest", model, sch, lang)
            why = D.gate_cell(rows, meta, model, lang)
            if [r["index"] for r in rows] != list(range(len(refs))):
                why.append(f"{len(rows)} rows instead of 0..{len(refs) - 1}")
            elif any(r["ref_sha256"] != D.sha256_text(refs[r["index"]]) for r in rows):
                why.append("reference hash mismatch")
            why += [f"gate {k} not passed" for k in NEED if not meta.get("gates", {}).get(k, {}).get("ok")]
            if meta.get("regime") != "bf16":
                why.append(f"regime {meta.get('regime')}")
            sets.add(meta.get("sentence_set_sha256"))
            bad += [f"{sch}/{lang}: {w}" for w in why]
        if len(sets) != 1:
            bad.append(f"{lang}: the three schemes have different sentence sets")
    print(f"DA17GATE {model} devtest: {'PASS' if not bad else 'FAIL ' + str(bad)[:600]}", flush=True)
    sys.exit(1 if bad else 0)


if sys.argv[1] == "time":
    timing(sys.argv[2], float(sys.argv[3]))
elif sys.argv[1] == "step1":
    step1(sys.argv[2])
elif sys.argv[1] == "total":
    total(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
elif sys.argv[1] == "selftest":
    selftest()
elif sys.argv[1] == "power":
    power(sys.argv[2])
else:
    cells(sys.argv[2], sys.argv[3])
