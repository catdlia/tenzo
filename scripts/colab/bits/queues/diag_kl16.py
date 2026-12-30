#!/usr/bin/env python3
"""Order D-A17 diagnostic (core, cloud_req_core_47): the spread of gate_prefill_kl of llama-2-7b over 16 dev sentences, u16 and u8.
cloud_req_core_48 added the whole prompts.
A measurement only: no threshold or code of bits_da17 is changed. Run from the clone at CODE after preflight_da17.py's children
(never beside one: one model on the card at a time); the result is a block of preflight.json.

The gate takes the first 64 tokens of a prompt. A prompt starts with the five few-shot examples, so those 64 tokens are the same
for every sentence: the literal 16 sequences are counted in `first64_distinct`, and the spread is measured on two sentence-specific
64-token windows of the same 16 gate prompts:  bos_tail = BOS + the last 63 tokens (starts as the gate's sequence does),
tail = the last 64 tokens;
full = the whole prompt (BOS, the five examples, the sentence), the context a run really has."""
import os
import pathlib
import statistics
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.abspath("scripts"), os.path.abspath("python")]
import bits_da17 as D
import bits_measure as BM
import preflight_da17 as P

t0 = time.time()
head = os.popen("git rev-parse HEAD").read().strip()
assert head == P.CODE, head
runner, tok = D.load_model_and_tokenizer("llama-2-7b", None, "cuda", "legacy32", 0)
idx, srcs, refs, dev, _ = D.load_split(pathlib.Path(P.FLORES), "dev", "pol", skip=D.PROMPT_EXAMPLES)
prompts = [D.tokenize_prompt(tok, D.build_prompt(dev, "pol", s, D.PROMPT_EXAMPLES)) for s in srcs[:16]]
assert len(prompts) == 16 and all(p[0] == tok.bos_token_id and len(p) > 64 for p in prompts)
meter = BM.Meter(runner, 64)
out = dict(order="cloud_req_core_47, _48", model="llama-2-7b", lang="pol", regime="legacy32", code=head, dev_indices=list(map(int, idx[:16])),
           prompt_tokens=[len(p) for p in prompts], first64_distinct=len({tuple(p[:64]) for p in prompts}),
           rel="mean_ours / mean_bits_measure - 1 (signed)", variants={})
P.say(f"diag: loaded in {time.time() - t0:.0f} s, distinct first-64 sequences among 16: {out['first64_distinct']}")

variants = dict(first64=[prompts[0][:64]], bos_tail=[[p[0]] + p[-63:] for p in prompts], tail=[p[-64:] for p in prompts],
                full=prompts)
done = P.load(P.OUT / "preflight.json").get("diag_prefill_kl_llama2_16", {}).get("variants", {})      # a second pass adds only what is new
for name, seqs in variants.items():
    if name in done:
        out["variants"][name] = done[name]
        continue
    block = out["variants"][name] = {}
    for sch in ("u16", "u8"):
        rows = []
        for i, seq in enumerate(seqs):
            g = D.gate_prefill_kl(runner, seq, sch, meter=meter)
            rows.append(dict(i=i, mean_ours=g["mean_ours"], mean_bits_measure=g["mean_bits_measure"],
                             rel=g["mean_ours"] / g["mean_bits_measure"] - 1, max_abs_diff=g["max_abs_diff"]))
        rel = [r["rel"] for r in rows]
        ours, ref = sum(r["mean_ours"] for r in rows) / len(rows), sum(r["mean_bits_measure"] for r in rows) / len(rows)
        s = dict(n=len(rows), rel_mean=statistics.mean(rel), rel_std=statistics.stdev(rel) if len(rel) > 1 else 0.0, rel_min=min(rel),
                 rel_max=max(rel), over_5_percent=sum(abs(x) > 0.05 for x in rel), above_zero=sum(x > 0 for x in rel), mean_ours=ours, mean_bits_measure=ref,
                 pooled_rel=ours / ref - 1)
        block[sch] = dict(summary=s, rows=rows)
        P.say(f"diag {name} {sch}: n={s['n']} rel mean {s['rel_mean']:+.4f} std {s['rel_std']:.4f} min {s['rel_min']:+.4f} "
              f"max {s['rel_max']:+.4f}, over 5%: {s['over_5_percent']}, above 0: {s['above_zero']}, pooled {s['pooled_rel']:+.4f}")
out["seconds"] = round(time.time() - t0)
state = P.load(P.OUT / "preflight.json")
state["diag_prefill_kl_llama2_16"] = out
P.dump(P.OUT / "preflight.json", state)
P.say(f"diag written, {out['seconds']} s")
