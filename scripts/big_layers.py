#!/usr/bin/env python3
"""Where the damage of the cache sits (row 10 of results/2026-12-23_big/PLAN.md, description): KL when only the keys or only the values of one layer are quantized to L = 16.

    python scripts/big_layers.py --model qwen3-14b --langs eng,ukr --out OUT       NTREX windows 0-15, as results/2026-12-22_fix; CSV per language and the share of each element in the sum
    python scripts/big_layers.py --compare REF_DIR ...                             afterwards against sens_ntrex_<lang>.csv of the fix study (gate: qwen3-1.7b)
"""
import argparse
import csv
import json
import pathlib

import torch

import big_measure as S
import bits_measure as B


class ElementHook(B.MainHook):
    """rows: 'fp' | 'K<layer>' | 'V<layer>'; everything else in the row stays as it is."""

    def __init__(self, rows, device, L=16):
        super().__init__(["fp"], device)
        self.rows, self.levels = rows, torch.tensor(L - 1, dtype=torch.float32, device=device)

    def _q(self, x):
        R = B.rotation(x)
        y = x @ R
        return B.uniform_levels(y.reshape(*y.shape[:-1], y.shape[-1] // B.G, B.G), self.levels).reshape(y.shape) @ R.T

    def __call__(self, k, v, layer):
        kh, vh = k.clone(), v.clone()
        for i, r in enumerate(self.rows):
            if r == f"K{layer}":
                kh[i:i + 1] = self._q(k[i:i + 1])
            elif r == f"V{layer}":
                vh[i:i + 1] = self._q(v[i:i + 1])
        self.ek, self.ev, self.calls = B.rel_err(kh, k).to(self.home) + self.ek, B.rel_err(vh, v).to(self.home) + self.ev, self.calls + 1
        return kh, vh


def shares(path, suffix=""):
    s = {}
    for r in csv.DictReader(open(path)):
        if not suffix or r["scheme"].endswith(suffix):
            k = r["scheme"].removesuffix(suffix) if suffix else r["scheme"]
            s[k] = s.get(k, 0.0) + float(r["kl_sum"])
    t = sum(s.values())
    return {k: v / t for k, v in sorted(s.items(), key=lambda x: -x[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(B.MODELS))
    ap.add_argument("--model-dir")
    ap.add_argument("--langs", default="eng,ukr")
    ap.add_argument("--rows", type=int, default=10)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compare", help="directory with sens_ntrex_<lang>.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    B.read_ids = S.read_ids
    repo, rev, group, *_ = B.MODELS[a.model]
    out = pathlib.Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    r = S.StreamRunner(a.model_dir or repo, a.device, "legacy32", revision=None if a.model_dir else rev)
    names = [f"{t}{i}" for i in range(len(r.layers)) for t in "KV"]
    res = {}
    for lang in a.langs.split(","):
        if not (out / f"ntrex_{lang}.csv").exists():
            batches = [(rows, ElementHook(rows, r.device)) for rows in B.split_rows(names, a.rows)]
            with torch.no_grad():
                info = S.run_pair(B.Meter(r, 64), "ntrex", lang, group, batches, out, a.windows, 1, lambda *x: print(*x, flush=True))
            print(lang, info["seconds"], "s, eager KL", info["eager_mean_kl"])
        s = shares(out / f"ntrex_{lang}.csv")
        res[lang] = dict(K0=s["K0"], rank_K0=list(s).index("K0") + 1, largest=dict(list(s.items())[:6]), elements=len(s), keys=sum(v for k, v in s.items() if k[0] == "K"))
        if a.compare:
            ref = shares(pathlib.Path(a.compare) / f"sens_ntrex_{lang}.csv", ":16")
            res[lang]["reference_K0"], res[lang]["largest_difference_of_shares"] = ref["K0"], max(abs(ref[k] - s[k]) for k in s)
    (out / "shares.json").write_text(json.dumps(dict(model=a.model, revision=rev, windows=a.windows, languages=res), indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
