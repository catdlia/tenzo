"""Diagnostic of D-A17's batch gate (core, cloud_req_core_43): the gate of bits_da17 @41df5a69 on its own four dev prompts, cut to
the length of the shortest, so that a batch has no padding; batches of 4 and 2, fp/u16/u8. One padded run at batch 4 is the control
on the same card. No translations are written: token ids are dropped, only their counts stay.
Run from the clone at that commit:  diag_nopad.py MODEL OUT.json"""
import hashlib
import json
import pathlib
import sys

sys.path[:0] = [str(pathlib.Path.cwd() / "scripts"), str(pathlib.Path.cwd() / "python")]
import torch
import transformers

import bits_da17 as D

CODE = "41df5a69e292e8d91cf63169cb4ec74dbd8bfd61"
FLORES = pathlib.Path("/content/flores")
FLORES_SHA = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"

model, out = sys.argv[1], pathlib.Path(sys.argv[2])
assert hashlib.sha256((FLORES / "flores200_dataset.tar.gz").read_bytes()).hexdigest() == FLORES_SHA
runner, tok = D.load_model_and_tokenizer(model, None, "cuda", "legacy32", 0)
dev = {l: D.load_flores(FLORES, "dev", l)[0] for l in ("eng", "ukr")}
ids = [D.tokenize_prompt(tok, D.build_prompt(dev, "ukr", x)) for x in dev["eng"][D.PROMPT_EXAMPLES:][:4]]
L = min(map(len, ids))
cut = [p[:1] + p[len(p) - L + 1:] for p in ids]
assert [len(p) for p in cut] == [L] * 4 and all(c[0] == p[0] for c, p in zip(cut, ids))


def strip(g, prompts, batch):
    res = {}
    for sch, v in g["details"].items():
        r = {k: x for k, x in v.items() if k not in ("batch_ids", "single_ids", "teacher_forcing")}
        lens = [len(c) for c in v["single_ids"]]
        r["single_lengths"], r["batch_lengths"] = lens, [len(c) for c in v["batch_ids"]]
        if sch != "fp" and len(set(lens)) > 1:      # the teacher-forced batch would pad: the continuations are cut too
            m = min(lens)
            t = D.teacher_forcing_batch_kl(runner, prompts, [c[:m] for c in v["single_ids"]], sch, tok.pad_token_id, batch)
            r["equal_length_continuations"] = {k: t[k] for k in ("ok", "kl_single_batch_mean", "kl_fp_scheme_mean", "ratio",
                                                                 "tokens")}
        res[sch] = r
    return res


res = dict(order="cloud_req_core_43", model=model, code_commit=CODE, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
           transformers=transformers.__version__, regime="legacy32", split="dev", lang="ukr", max_new_tokens=16,
           prompt_tokens=[len(p) for p in ids], cut_to=L, cut_rule="first token (BOS) and the last L-1 tokens of each prompt", runs={})
for name, prompts, batches in (("nopad", cut, (4, 2)), ("padded_control", ids, (4,))):
    for b in batches:
        g = D.gate_batch_and_repro(runner, tok, prompts, schemes=("fp", "u16", "u8"), max_new_tokens=16, pad_id=tok.pad_token_id,
                                   eos_ids=[tok.eos_token_id], batch_size=b)
        run = res["runs"][f"{name}_b{b}"] = dict(ok=g["ok"], schemes=strip(g, prompts, b))
        out.write_text(json.dumps(res, indent=1) + "\n")
        line = []
        for s, v in run["schemes"].items():
            eq = v.get("equal_length_continuations")
            line.append(f"{s} ratio {v['kl_ratio']:.3f}" if "kl_ratio" in v else f"{s} same={v['batch_equals_single']}")
            line[-1] += f" diff {v['diff_outputs']}/4 lengths {v['single_lengths']}" + (f" (equal length {eq['ratio']:.3f})" if eq else "")
        print(f"DIAG {model} {name} batch {b}: " + "; ".join(line), flush=True)
