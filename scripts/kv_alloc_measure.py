#!/usr/bin/env python3
"""KL of a KV cache whose level differs per layer, separately for K and V (results/2026-12-22_fix/PLAN.md).

    python scripts/kv_alloc_measure.py sens  --model eurollm-1.7b --out OUT                      # one element compressed at a time, NTREX 0-15
    python scripts/kv_alloc_measure.py sens  --model eurollm-1.7b --base 4 --out OUT             # the rest at u4 (fallback of gate G2)
    python scripts/kv_alloc_measure.py plans --model eurollm-1.7b --plans P.json --corpus ntrex --windows 16:32 --out OUT
    python scripts/kv_alloc_measure.py gate  --model eurollm-1.7b --out OUT                      # gate G0 against bits_measure.py

P.json: {"<lang>" | "*": {name: {"K": [level per layer], "V": [...]}}}; level 0 = left alone. Output: OUT/<model>/<tag>_<corpus>_<lang>.csv
with the sum of KL per window and scheme, over all tokens and over the first n_eq = (tokens of the English window). A finished file is skipped on restart.

Quantizer, rotation, ids and the LM head are those of bits_measure.py. Layers before the first compressed one are not computed again: the fp pass keeps
the input of every decoder layer, and a batch of rows starts from there.
"""
import argparse
import csv
import io
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bits_measure as bm  # noqa: E402  (also puts python/ on the path)
from tenzo.kv import alloc, ggml_quant  # noqa: E402

ENGINE = ("q4_0", "q5_0", "q8_0")      # cache types of llama.cpp with its own attention rotation; in a table they are -1, -2, -3


def code(level):
    return -1 - ENGINE.index(level) if level in ENGINE else int(level)


class TableHook:
    """levels: int array [rows, layers, 2] (K, V); 0 = the tensor passes through untouched."""

    def __init__(self, levels, device, norm=False):
        self.t = np.asarray(levels)
        self.engine = [(ggml_quant.k_function(t, norm=norm, hada=True), ggml_quant.v_function(t, hada=True)) for t in ENGINE]
        self.device = device

    def _q(self, x, col, kind):
        out = self._uniform(x, col)
        for j, fn in enumerate(self.engine):
            rows = np.flatnonzero(col == -1 - j)
            if len(rows):
                idx = torch.as_tensor(rows, device=x.device)
                out = out.clone() if out is x else out
                out[idx] = fn[kind](x[idx])
        return out

    def _uniform(self, x, col):
        rows = np.flatnonzero(col > 0)
        if not len(rows):
            return x
        n = torch.tensor(col[rows] - 1, dtype=torch.float32, device=x.device).view(-1, 1, 1, 1, 1)
        idx = torch.as_tensor(rows, device=x.device)
        R = bm.rotation(x)
        y = x[idx] @ R
        shp = y.shape
        q = bm.uniform_levels(y.reshape(*shp[:-1], shp[-1] // bm.G, bm.G), n).reshape(shp)
        out = x.clone()
        out[idx] = q @ R.T
        return out

    def __call__(self, k, v, layer):
        return self._q(k, self.t[:, layer, 0], 0), self._q(v, self.t[:, layer, 1], 1)


class Sweeper:
    def __init__(self, runner, chunk):
        self.r, self.meter = runner, bm.Meter(runner, chunk)
        self.layers, self.norm = runner.inner.layers, runner.inner.norm
        self.n_layers = len(self.layers)

    def fp(self, seq):
        """fp pass; keeps the input and the keyword arguments of every decoder layer."""
        self.inputs = [None] * self.n_layers
        handles = []
        for i, layer in enumerate(self.layers):
            def pre(module, args, kwargs, i=i):
                h = args[0] if args else kwargs["hidden_states"]
                self.inputs[i] = (h, args[1:], {k: v for k, v in kwargs.items() if k != "hidden_states"})
            handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        st = self.r.state
        st.hook, st.masks = None, None
        h = self.r.inner(input_ids=torch.tensor([seq], device=self.r.device), use_cache=False).last_hidden_state
        for x in handles:
            x.remove()
        self.h_fp = self.meter.h_fp = h[0, :-1].float()
        return self.h_fp

    def hidden(self, table, start=None):
        """Last hidden states [rows, T-1, D] for levels [rows, layers, 2]."""
        table = np.asarray(table)
        used = np.flatnonzero(table.any((0, 2)))
        if start is None:
            start = int(used[0]) if len(used) else self.n_layers - 1
        self.r.state.hook = TableHook(table, self.r.device, self.r.config.get_text_config().model_type in bm.NORM_ROPE)
        h = self.inputs[start][0].expand(len(table), -1, -1)
        for i in range(start, self.n_layers):
            _, args, kw = self.inputs[i]
            h = self.layers[i](h, *args, **kw)
            h = h[0] if isinstance(h, tuple) else h
        self.r.state.hook = None
        return self.norm(h)[:, :-1].float()

    def kl(self, tables, skip, rows, start=None):
        """KL [tables, scored positions] (index >= skip); call `fp` first. Rows are batched in order of their first layer."""
        tables = np.asarray(tables)
        first = [int(np.flatnonzero(t.any(1))[0]) if t.any() else self.n_layers - 1 for t in tables]
        order = np.argsort(first, kind="stable")
        n, c = len(self.h_fp), self.meter.chunk
        out = torch.zeros(len(tables), n - skip, dtype=torch.float64, device=self.h_fp.device)
        ref = []
        for a in range(skip, n, c):
            ref.append(torch.log_softmax(self.meter.logits(self.h_fp[a:a + c]), -1))
        for b in range(0, len(order), rows):
            sel = order[b:b + rows]
            h = self.hidden(tables[sel], start)
            for j, row in enumerate(sel):
                for lp0, a in zip(ref, range(skip, n, c)):
                    lp = torch.log_softmax(self.meter.logits(h[j, a:a + c]), -1)
                    out[row, a - skip:a - skip + c] = (lp0.exp() * (lp0 - lp)).sum(-1)
        return out.cpu().numpy()


def sens_tables(n_layers, levels, base=0):
    """{name: table}: every element alone at every level, the others at `base`."""
    out = {}
    if base:
        out["base"] = np.full((n_layers, 2), base)
    for e, kind in enumerate("KV"):
        for layer in range(n_layers):
            for level in levels:
                if level != base:
                    t = np.full((n_layers, 2), base)
                    t[layer, e] = code(level)
                    out[f"{kind}{layer}:{level}"] = t
    return out


def plan_table(p, n_layers):
    t = np.array([[code(x) for x in p["K"]], [code(x) for x in p["V"]]]).T
    assert t.shape == (n_layers, 2), t.shape
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sens", "plans", "gate"))
    ap.add_argument("--model", required=True, choices=list(bm.MODELS))
    ap.add_argument("--model-dir", help="local directory with the weights instead of the Hub")
    ap.add_argument("--langs", default=",".join(bm.LANGS))
    ap.add_argument("--corpus", default="ntrex", choices=("ntrex", "flores"))
    ap.add_argument("--windows", default="0:16")
    ap.add_argument("--levels", default=",".join(map(str, alloc.MEASURED)))
    ap.add_argument("--scheme-filter", default="", help="comma list: keep only plans whose name ends with one of these")
    ap.add_argument("--base", type=int, default=0)
    ap.add_argument("--plans")
    ap.add_argument("--tag", help="name of the output files; default: the mode")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--rot-seed", type=int, default=0, help="another rotation; give another --out as well")
    ap.add_argument("--regime", default="legacy32", choices=("legacy32", "fp32"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo, rev, group, _, _ = bm.MODELS[a.model]
    bm.ROT_SEED = a.rot_seed
    out = pathlib.Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*x):
        print(f"[{time.time() - t0:6.0f}s] {a.model}", *x, flush=True)

    runner = bm.HFRunner(a.model_dir or repo, a.device, a.regime, a.threads or None, revision=None if a.model_dir else rev, local_files_only=bool(a.model_dir))
    sw = Sweeper(runner, a.chunk)
    lo, hi = map(int, a.windows.split(":"))
    tag = a.tag or (a.mode + (f"-base{a.base}" if a.base else ""))

    if a.mode == "gate":
        res = {}
        with torch.no_grad():
            for lang in a.langs.split(","):
                seqs, off = bm.read_ids(a.corpus, group, lang, lo + 1)
                seq = seqs[lo]
                names = ["fp", "u4", "u16", "fp"]      # the same batch size as below: rounding depends on it
                old = sw.meter.window(seq, names, bm.MainHook(names, runner.device))["kl"][:2, off:].sum(-1)
                sw.fp(seq)
                n = sw.n_layers
                late = np.zeros((n, 2), int)
                late[n // 2, 0] = 4
                zero = np.zeros((n, 2), int)
                same = sw.kl([zero, np.full((n, 2), 4), np.full((n, 2), 16), zero], off, 4, start=0).sum(-1)     # the same rows quantized in every layer as in `old`
                full = [None] * 3 + [sw.kl([late] * 4, off, 4, start=0).sum(-1)[0]]
                new = [same[1], same[2], same[0], sw.kl([late] * 4, off, 4).sum(-1)[0]]       # the last one from the layer in the middle
                again = sw.meter.window(seq, names, bm.MainHook(names, runner.device))["kl"][:2, off:].sum(-1)     # is the old path itself repeatable
                alone = [sw.kl([np.full((n, 2), x)], off, 1, start=0).sum(-1)[0] for x in (4, 16)]                  # rounding floor: another batch shape
                _, eager = sw.meter.eager_check(seq)
                res[lang] = dict(u4=[old[0], new[0]], u16=[old[1], new[1]], untouched=new[2], suffix=[new[3], full[3]], eager_mean_kl=eager, old_again=list(again), batch_of_one=alone)
                ok = (abs(new[0] / old[0] - 1) <= 1e-3 and abs(new[1] / old[1] - 1) <= 1e-3 and abs(new[2]) <= 1e-8 * len(seq) and abs(new[3] / full[3] - 1) <= 1e-3
                      and abs(eager) < 1e-8)
                res[lang]["pass"] = bool(ok)
                log("gate", lang, json.dumps(res[lang], default=float))
        bm.atomic(out / f"gate_{a.device}.json", lambda f: f.write((json.dumps(res, indent=1, default=float) + "\n").encode()))
        sys.exit(0 if all(r["pass"] for r in res.values()) else 1)

    plans = json.loads(pathlib.Path(a.plans).read_text()) if a.mode == "plans" else None
    for lang in a.langs.split(","):
        path = out / f"{tag}_{a.corpus}_{lang}.csv"
        if path.exists():
            log("skip", path.name)
            continue
        if plans is None:
            tables = sens_tables(sw.n_layers, [x if x in ENGINE else int(x) for x in a.levels.split(",")], a.base)
        else:
            tables = {k: plan_table(p, sw.n_layers) for k, p in {**plans.get("*", {}), **plans.get(lang, {})}.items() if k.endswith(tuple(a.scheme_filter.split(",")))}
        seqs, off = bm.read_ids(a.corpus, group, lang, hi)
        assert len(seqs) == hi, (len(seqs), hi)
        n_eng = [len(x) - 1 - off for x in bm.read_ids(a.corpus, group, "eng", hi)[0]]
        unique, index = np.unique(np.array(list(tables.values())), axis=0, return_inverse=True)   # equal plans are computed once
        index = index.reshape(-1)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["corpus", "lang", "scheme", "window", "n", "kl_sum", "n_eq", "kl_sum_eq"])
        t1 = time.time()
        with torch.no_grad():
            for wi in range(lo, hi):
                if time.time() > float(os.environ.get("KV_DEADLINE", "inf")):     # nothing of this language is written
                    log("out of time in", path.name, "window", wi)
                    sys.exit(3)
                sw.fp(seqs[wi])
                kl = sw.kl(unique, off, a.rows)
                m = min(n_eng[wi], kl.shape[1])          # as many tokens as the English window has: equal amount of calibration data (M2, M4)
                w.writerows([a.corpus, lang, name, wi, kl.shape[1], f"{kl[i].sum():.10g}", m, f"{kl[i, :m].sum():.10g}"] for name, i in zip(tables, index))
                if wi == lo:
                    log(lang, len(unique), "rows, first window", round(time.time() - t1, 1), "s")
        if not path.exists():             # a helper on another card may have finished it meanwhile
            tmp = path.with_name(f"{path.name}.{os.getpid()}")
            tmp.write_text(buf.getvalue())
            tmp.rename(path)
        gb = round(torch.cuda.max_memory_allocated() / 1e9, 2) if a.device == "cuda" else None
        log("done", path.name, round(time.time() - t1), "s, peak GB", gb)
    log("ALL DONE")


if __name__ == "__main__":
    main()
