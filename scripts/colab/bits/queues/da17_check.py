#!/usr/bin/env python3
"""D-A17 helpers on the VM (cloud), around core's scripts/bits_da17.py (not changed). No chrF number is printed but a red gate's.

  da17_check.py time PAIR LIM_S    batch size for the pair from its longest FLORES prompts (cache u8), seconds per prefill and
                                   per decode step, forecast of probe and main; writes /content/da17/batch.PAIR and fc.PAIR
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
NEED = ("fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16", "prefill_kl_u8", "no_double_quant_u8")


def timing(pair, lim):
    import torch
    import bits_da17 as D
    from tenzo.kv import generate as GEN
    spec = D.PAIRS[pair]
    model, langs = spec["probe_model"], spec["probe_langs"]
    runner, tok = D.load_model_and_tokenizer(model, None, "cuda", "legacy32", 0, log=lambda *a: None)
    dev = {l: D.load_flores(FL, "dev", l)[0] for l in ("eng",) + langs}
    src = dev["eng"][D.PROMPT_EXAMPLES:] + D.load_flores(FL, "devtest", "eng")[0]
    prompts = sorted((D.tokenize_prompt(tok, D.build_prompt(dev, l, s)) for l in langs for s in src), key=len, reverse=True)
    cfg = runner.config.get_text_config() if hasattr(runner.config, "get_text_config") else runner.config
    heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_token = cfg.num_hidden_layers * 2 * heads * head * 4          # bytes, fp32 cache
    total = torch.cuda.get_device_properties(0).total_memory

    def gen(b, n):
        t = time.time()
        res = GEN.generate_batch(runner, tok, prompts[:b], scheme="u8", max_new_tokens=n, batch_size=b, stop_on_newline=False,
                                 pad_id=tok.pad_token_id)
        torch.cuda.synchronize()
        return time.time() - t, max(len(r["ids"]) for r in res)

    gen(1, 4)
    for b in ((32, 24) if total > 30 * 2 ** 30 else ()) + (16, 12, 8, 6, 4, 2, 1):   # 32, 24 only on a 40 GB card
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
        grow = b * 200 * kv_token      # the cache of the longest translations still grows after these steps
        if peak + grow > total - 2 ** 30:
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
    u = float(sys.argv[4]) if len(sys.argv) > 4 else 23.0      # the order's units on this card
    print(f"DA17TIME {pair} ({model}): B={b}, peak {peak / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GiB, longest prompt {len(prompts[0])} tokens, "
          f"prefill {pre:.1f} s, step {step:.3f} s, steps per batch ~{typ:.0f}, {one:.2f} s per sentence: "
          f"probe {probe:.0f} s = {probe * u / lim:.1f} units, main {main:.0f} s = {main * u / lim:.1f} units", flush=True)
    (W / f"batch.{pair}").write_text(str(b))
    (W / f"fc.{pair}").write_text(f"{probe:.0f} {main:.0f}\n")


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
            sets.add(meta.get("sentence_set_sha256"))
            bad += [f"{sch}/{lang}: {w}" for w in why]
        if len(sets) != 1:
            bad.append(f"{lang}: the three schemes have different sentence sets")
    print(f"DA17GATE {model} devtest: {'PASS' if not bad else 'FAIL ' + str(bad)[:600]}", flush=True)
    sys.exit(1 if bad else 0)


if sys.argv[1] == "time":
    timing(sys.argv[2], float(sys.argv[3]))
elif sys.argv[1] == "power":
    power(sys.argv[2])
else:
    cells(sys.argv[2], sys.argv[3])
