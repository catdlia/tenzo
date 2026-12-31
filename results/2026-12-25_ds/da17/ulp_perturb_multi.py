#!/usr/bin/env python3
"""Full CPU ULP perturbation matrix (PLAN §27 21:20 / 21:35).

Fixed before data: NTREX, window 0 (the first sequence of each language), languages
eng,ukr,deu,pol,ces,bul,tur,ell.  Perturb at +/-1 fp32 ULP separately the grid
difference (x - min) and the grid step s:
  - uniform +1 and -1 ULP for the whole tensor (diff_plus, diff_minus, step_plus,
    step_minus);
  - alternating +/-1 ULP per element in a random permutation with exactly half plus
    and half minus, seeds 0..4, separately for diff and step (diff_alt_s*, step_alt_s*).
Both u16 (n=15) and u8 (n=7) are evaluated for the original and all 14 variants
(original + 14 variants = 15 rows per scheme, 31 rows with fp).  Delta is
0.5*log2(KL_lang/KL_eng) in the same model and scheme; delta_change is the difference
against the original row of that scheme.  Rows are processed in batches of --rows
(each batch has its own fp row) to keep CPU attention memory bounded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
import bits_measure as BM  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

ULP = 2.0 ** -23


def make_specs(seeds):
    """Return list of (name, site, mode, seed, n) for variants, grouped by scheme."""
    schemes = (("u16", 15), ("u8", 7))
    rows = []
    for sch, n in schemes:
        rows.append((f"orig_{sch}", "orig", "orig", 0, n))
    for seed in seeds:
        for site in ("diff", "step"):
            for sch, n in schemes:
                if seed == 0:
                    rows.append((f"{site}_plus_{sch}", site, "plus", 0, n))
                    rows.append((f"{site}_minus_{sch}", site, "minus", 0, n))
                rows.append((f"{site}_alt_s{seed}_{sch}", site, "alt", seed, n))
    return rows


class MultiHook:
    """Rows in one forward batch: row 0 is fp, the others use the given specs."""

    def __init__(self, specs, device):
        self.specs = specs
        self.device = device
        self.cache = {}
        self.ek = 0.0
        self.ev = 0.0
        self.calls = 0

    def _signs(self, key, shape, seed):
        if key not in self.cache:
            numel = math.prod(shape)
            g = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(numel, generator=g)
            alt = torch.ones(numel, dtype=torch.float32)
            alt[1::2] = -1.0
            signs = torch.empty(numel, dtype=torch.float32)
            signs[perm] = alt
            self.cache[key] = signs.view(shape).to(self.device)
        return self.cache[key]

    def _quant_rows(self, x, rows_idx):
        """Quantize k or v rows x [M, H, T, D] for the non-fp specs at rows_idx."""
        xf = x.float()
        R = BM.rotation(xf)
        y = xf @ R
        shp = y.shape
        d = shp[-1]
        G = BM.G
        assert d % G == 0, (d, G)
        yg = y.reshape(*shp[:-1], d // G, G)
        lo = yg.amin(-1, keepdim=True)
        hi = yg.amax(-1, keepdim=True)
        n = torch.tensor([self.specs[i][4] for i in rows_idx], dtype=yg.dtype,
                         device=yg.device).view(-1, 1, 1, 1, 1)
        s = ((hi - lo) / n).clamp(min=1e-8)
        parts = []
        for j, i in enumerate(rows_idx):
            name, site, mode, seed, ns = self.specs[i]
            nti = torch.tensor(float(ns), dtype=yg.dtype, device=yg.device)
            if site == "orig" or mode == "orig":
                q = torch.minimum(torch.round((yg[j] - lo[j]) / s[j]).clamp(min=0), nti) * s[j] + lo[j]
            elif site == "diff":
                if mode == "plus":
                    factor = torch.tensor(1.0 + ULP, dtype=yg.dtype, device=yg.device)
                elif mode == "minus":
                    factor = torch.tensor(1.0 - ULP, dtype=yg.dtype, device=yg.device)
                else:
                    signs = self._signs((i, "diff", seed, tuple(yg[j].shape)), yg[j].shape, seed)
                    factor = (1.0 + signs * ULP).to(yg.dtype)
                dval = (yg[j] - lo[j]) * factor
                q = torch.minimum(torch.round(dval / s[j]).clamp(min=0), nti) * s[j] + lo[j]
            elif site == "step":
                if mode == "plus":
                    factor = torch.tensor(1.0 + ULP, dtype=yg.dtype, device=yg.device)
                elif mode == "minus":
                    factor = torch.tensor(1.0 - ULP, dtype=yg.dtype, device=yg.device)
                else:
                    signs = self._signs((i, "step", seed, tuple(s[j].shape)), s[j].shape, seed)
                    factor = (1.0 + signs * ULP).to(yg.dtype)
                sp = s[j] * factor
                q = torch.minimum(torch.round((yg[j] - lo[j]) / sp).clamp(min=0), nti) * sp + lo[j]
            else:
                raise ValueError(site)
            parts.append(q)
        q = torch.stack(parts)
        return (q.reshape(shp) @ R.T).to(x.dtype)

    def __call__(self, k, v, layer):
        if len(self.specs) <= 1:
            self.calls += 1
            return k, v
        kh, vh = k.clone(), v.clone()
        rows = list(range(1, len(self.specs)))
        kh[rows] = self._quant_rows(k[rows], rows)
        vh[rows] = self._quant_rows(v[rows], rows)
        self.calls += 1
        return kh, vh


def measure_lang(seq, specs, runner, meter, chunk=64, skip=0):
    """Mean KL(fp || row) over positions skip..n for each variant row; returns dict name -> float."""
    names = [s[0] for s in specs]
    n = len(seq) - 1
    assert n > skip
    acc = torch.zeros(len(names), dtype=torch.float64, device=runner.device)
    with torch.no_grad():
        inp = torch.tensor([seq] * (len(names) + 1), dtype=torch.long, device=runner.device)
        hook = MultiHook([("fp", "orig", "orig", 0, 0)] + list(specs), runner.device)
        st = runner.state
        st.hook, st.masks = hook, None
        h = runner.inner(input_ids=inp, use_cache=False).last_hidden_state[:, :-1].float()
        del inp
        for s in range(skip, n, chunk):
            e = min(s + chunk, n)
            z0 = meter.logits(h[0, s:e])
            lp0 = torch.log_softmax(z0, -1)
            p0 = lp0.exp()
            del z0
            for j in range(1, len(names) + 1):
                z = meter.logits(h[j, s:e])
                lp = torch.log_softmax(z, -1)
                acc[j - 1] += (p0 * (lp0 - lp)).sum(-1).sum().double()
                del z, lp
            del lp0, p0
        del h, hook
        st.hook = None
    if runner.device.type == "cuda":
        torch.cuda.empty_cache()
    vals = acc / float(n - skip)
    return {name: float(vals[i]) for i, name in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="eng,ukr,deu,pol,ces,bul,tur,ell")
    ap.add_argument("--corpus", default="ntrex")
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = full window 0")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rows", type=int, default=8, help="variant rows per forward batch")
    ap.add_argument("--regime", default="fp32")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    repo, rev, group, family, pool = BM.MODELS[a.model]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runner = HFRunner(a.model_dir, "cpu", a.regime, a.threads, revision=None, local_files_only=True)
    print(f"loaded {a.model} in {time.time()-t0:.1f}s", flush=True)
    meter = BM.Meter(runner, 64)
    seeds = [int(x) for x in a.seeds.split(",")]
    all_specs = make_specs(seeds)
    names = [s[0] for s in all_specs]
    result = dict(
        model=a.model, family=family, pool=pool, repo=repo, revision=rev, regime=a.regime,
        corpus=a.corpus, langs=a.langs.split(","), window=0,
        max_tokens=a.max_tokens, seeds=seeds, schemes=["u16", "u8"],
        rows=["fp"] + names,
        method=dict(
            sites=["diff", "step"],
            uniform=["plus", "minus"],
            alt="random permutation, exactly half +1 and half -1, seeds 0-4",
            ulp=ULP,
        ),
        data={}, ratio_delta={}, delta_change={}, complete=False,
    )
    out_json = out / f"{a.model}.json"
    for lang in result["langs"]:
        seqs, off = BM.read_ids(a.corpus, group, lang, 1)
        seq = seqs[0] if a.max_tokens <= 0 else seqs[0][:a.max_tokens]
        if a.max_tokens > 0:
            off = min(off, len(seq) - 1)
        vals = {}
        t_lang = time.time()
        for i in range(0, len(all_specs), a.rows):
            chunk_specs = all_specs[i:i + a.rows]
            part = measure_lang(seq, chunk_specs, runner, meter, skip=off)
            vals.update(part)
            print(f"{lang} rows {i + len(chunk_specs)}/{len(all_specs)} "
                  f"elapsed {time.time() - t_lang:.1f}s total {time.time() - t0:.1f}s", flush=True)
        result["data"][lang] = vals
        print(lang, "tokens", len(seq), "orig", {k: vals[k] for k in ("orig_u16", "orig_u8")},
              f"elapsed {time.time() - t0:.1f}s", flush=True)
        langs = result["langs"]
        if "eng" in result["data"] and len(result["data"]) >= 2:
            for sch in result["schemes"]:
                base_key = f"orig_{sch}"
                for l2 in result["data"]:
                    result["ratio_delta"].setdefault(l2, {})[base_key] = float(
                        0.5 * np.log2(result["data"][l2][base_key] / result["data"]["eng"][base_key]))
                for key in names:
                    if not key.endswith(f"_{sch}"):
                        continue
                    for l2 in result["data"]:
                        d = float(0.5 * np.log2(result["data"][l2][key] / result["data"]["eng"][key]))
                        result["ratio_delta"].setdefault(l2, {})[key] = d
                        result["delta_change"].setdefault(l2, {})[key] = d - result["ratio_delta"][l2][base_key]
            changes16 = [abs(v) for l2, ds in result["delta_change"].items()
                         for k, v in ds.items() if k.endswith("_u16") and not k.startswith("orig_")]
            changes8 = [abs(v) for l2, ds in result["delta_change"].items()
                        for k, v in ds.items() if k.endswith("_u8") and not k.startswith("orig_")]
            result["max_abs_delta_change_u16"] = max(changes16) if changes16 else 0.0
            result["max_abs_delta_change_u8"] = max(changes8) if changes8 else 0.0
            allch = changes16 + changes8
            result["max_abs_delta_change"] = max(allch) if allch else 0.0
        result["seconds"] = round(time.time() - t0, 1)
        tmp = out_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, out_json)
    result["complete"] = True
    result["seconds"] = round(time.time() - t0, 1)
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out_json)
    print(json.dumps({k: result.get(k) for k in (
        "max_abs_delta_change_u16", "max_abs_delta_change_u8", "max_abs_delta_change", "seconds")}))


if __name__ == "__main__":
    main()
