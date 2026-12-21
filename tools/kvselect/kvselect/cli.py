"""python -m kvselect offline|online ... (run from tools/kvselect or with tools/kvselect on PYTHONPATH)."""
from __future__ import annotations

import argparse
import json
import sys

from . import core


def _fmt(ch: core.Choice) -> str:
    d = ch.as_dict()
    tag = " [FALLBACK f16/f16: " + d["note"] + "]" if d["fallback"] else ""
    return (f"{d['config']}: {d['bytes_per_token']:.0f} B/token, worst upper bound {d['worst_upper_bound']:.3f}%{tag}\n"
            f"    llama.cpp: {d['command']}")


def offline(a) -> int:
    rows = core.load_rows(a.csv)
    a1 = core.load_a1_n_ctx(a.a1_meta) if a.a1_meta else None
    n_ctx_report = {}
    tab = core.table_for(rows, a.model, a.weights, a.device, a.source, a.allow_na_v2lite,
                         a1=a1, n_ctx_report=n_ctx_report)
    langs = [x for x in a.langs.split(",") if x]
    out = {"model": a.model, "langs": langs, "pareto": core.pareto(tab, langs), "choices": {}}
    if n_ctx_report:
        out["n_ctx_rule"] = n_ctx_report
    for x in a.x:
        out["choices"][f"quality X={x}%"] = core.choose_quality(tab, langs, x).as_dict()
        if a.gap is not None:
            out["choices"][f"gap X={x}%, R<={a.gap}pp"] = core.choose_quality(tab, langs, x, a.gap).as_dict()
    if a.budget is not None:
        out["choices"][f"memory B={a.budget} B/token"] = core.choose_memory(tab, langs, a.budget).as_dict()
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{a.model} languages {','.join(langs)}\nPareto front (bytes/token, worst upper bound of rel %):")
    for p in out["pareto"]:
        print(f"  {p['config']:<22} {p['bytes_per_token']:>9.0f}  {p['worst_upper_bound']:>8.3f}")
    for k, v in out["choices"].items():
        print(f"{k}\n  {v['config']}: {v['bytes_per_token']:.0f} B/token, worst upper bound {v['worst_upper_bound']:.3f}%"
              + (f"  [FALLBACK: {v['note']}]" if v["fallback"] else "") + f"\n    llama.cpp: {v['command']}")
    return 0


def online(a) -> int:
    from . import online as on
    ids = dict(kv.split("=", 1) for kv in a.ids)
    chars = {}
    for kv in a.chars:  # lang=file with one character count per window
        l, p = kv.split("=", 1)
        chars[l] = [int(x) for x in open(p).read().split()]
    rows = on.run_online(a.binary, a.gguf, a.name, list(ids), ids, chars, a.grid, a.out, a.n_layer, a.n_kv_head, a.head_dim,
                         weights=a.weights, device=a.device, engine_commit=a.engine_commit, threads=a.threads, ngl=a.ngl, backend=a.backend)
    print(f"{len(rows)} rows -> {a.out}/rows.csv; now: python -m kvselect offline --csv {a.out}/rows.csv --model {a.name} ...")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kvselect")
    sp = p.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("offline")
    o.add_argument("--csv", nargs="+", required=True)
    o.add_argument("--model", required=True)
    o.add_argument("--weights")
    o.add_argument("--device")
    o.add_argument("--source")
    o.add_argument("--langs", required=True, help="comma separated, e.g. en,uk or eng_Latn,ukr_Cyrl")
    o.add_argument("--x", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="quality thresholds in percent (rel upper bound)")
    o.add_argument("--budget", type=float, help="memory mode: bytes of KV per token")
    o.add_argument("--gap", type=float, help="gap mode: also R upper bound <= GAP percentage points")
    o.add_argument("--allow-na-v2lite", action="store_true")
    o.add_argument("--a1-meta", default=str(core.DEFAULT_A1_META), help="ids_meta.json with A1 n_ctx per (model,language); empty disables the A3 n_ctx rule")
    o.add_argument("--json", action="store_true")
    o.set_defaults(f=offline)
    n = sp.add_parser("online")
    n.add_argument("--binary", required=True)
    n.add_argument("--gguf", required=True)
    n.add_argument("--name", required=True)
    n.add_argument("--ids", nargs="+", required=True, help="lang=ids_file ...")
    n.add_argument("--chars", nargs="+", required=True, help="lang=file with characters per window")
    n.add_argument("--grid", choices=["C", "G"], default="C")
    n.add_argument("--out", required=True)
    n.add_argument("--n-layer", type=int, required=True)
    n.add_argument("--n-kv-head", type=int, required=True)
    n.add_argument("--head-dim", type=int, required=True)
    n.add_argument("--weights", default="Q8_0")
    n.add_argument("--device", default="cpu")
    n.add_argument("--backend", default="cpu")
    n.add_argument("--engine-commit", default="")
    n.add_argument("--threads", type=int, default=0)
    n.add_argument("--ngl", type=int, default=0)
    n.set_defaults(f=online)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
