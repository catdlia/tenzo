#!/usr/bin/env python3
"""Token ids of the study of large models (results/2026-12-23_big): NTREX windows for the tokenizers that the earlier studies do not have.

    python scripts/big_make_ids.py --tok-dir DIR --refs ~/tenzo-refs/datasets        DIR/<model>/tokenizer.json

Same windows, same code (bits_make_ids.build) and same gate as before: decode(encode(x)) == x on every window. Models whose tokenizer is already known are checked by ids.
Raw text is never written.
"""
import argparse
import json
import pathlib

from tokenizers import Tokenizer

import bits_make_ids as B

OUT = B.ROOT / "results/2026-12-23_big/ids"
# group: (bos = bos_token_id of the config, the model whose tokenizer.json is used)
NEW = {"nemo": (1, "nemo-12b"), "phi4": (100257, "phi-4-14b"), "mistral_small": (1, "mistral-small-24b")}
CHECK = {"gemma-3-12b-pt": "gemma3", "gemma-3-12b-it": "gemma3", "mamaylm-12b": "gemma3", "gemma-3-27b-pt": "gemma3", "qwen3-14b": "qwen_nobos", "falcon3-10b": "falcon3", "olmo-2-13b": "olmo2",
         "pllum-12b": "nemo", "phi-4-unsloth": "phi4"}
BOS = {**{g: v[0] for g, v in {**B.GROUPS, **B.SUPPORT}.items()}, **{g: v[0] for g, v in NEW.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", required=True, type=pathlib.Path)
    ap.add_argument("--refs", required=True, type=pathlib.Path)
    a = ap.parse_args()
    dump = json.loads((a.refs / "ntrex128/ntrex_s1v_windows_texts.json").read_text(encoding="utf-8"))
    s1v = json.loads(B.git_show(f"{B.E13}/s1v/meta.json"))
    T = {s: [w["texts"][s] for w in dump["windows"]] for s in B.CODES}
    for s in T:
        for t, w in zip(T[s], s1v["windows"], strict=True):
            assert B.sha(t.encode()) == w["langs"][s]["sha256"], (s, w["wid"])
    load = lambda m: (lambda raw: (B.sha(raw), Tokenizer.from_str(raw.decode("utf-8"))))((a.tok_dir / m / "tokenizer.json").read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(groups={}, checks={}, chars=dict(ntrex={s: [len(t) for t in ts] for s, ts in T.items()}))
    for g, (bos, m) in NEW.items():
        h, tok = load(m)
        gm = meta["groups"][g] = dict(tokenizer_json_sha256=h, bos=bos, tokenizer_of=m, files={})
        for s, ts in T.items():
            body, ok = B.build(tok, bos, ts)
            assert ok == len(ts), f"decode not exact: {g} {s} {ok}"
            (OUT / f"ntrex_{g}_{s}.ids").write_bytes(body)
            n = [len(r.split()) for r in body.decode().splitlines()]
            gm["files"][f"ntrex_{g}_{s}.ids"] = dict(sha256=B.sha(body), tokens=sum(n), max_tokens=max(n))
        print(g, {k[-7:-4]: (v["tokens"], v["max_tokens"]) for k, v in gm["files"].items()})
    for m, g in CHECK.items():
        h, tok = load(m)
        diff = {}
        for s, ts in T.items():
            p = next(d / f"ntrex_{g}_{s}.ids" for d in (OUT, B.ROOT / "results/2026-12-22_bits/ids", B.ROOT / "results/2026-12-22_support/ids") if (d / f"ntrex_{g}_{s}.ids").exists())
            want = p.read_bytes()
            got = B.build(tok, BOS[g], ts)[0]
            diff[s] = sum(x != y for x, y in zip(got.splitlines(), want.splitlines(), strict=True))
        meta["checks"][m] = dict(group=g, tokenizer_json_sha256=h, windows_with_other_ids=diff)
        print(m, g, "same ids" if not any(diff.values()) else diff)
    (OUT.parent / "ids_meta.json").write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
