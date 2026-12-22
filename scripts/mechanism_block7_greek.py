#!/usr/bin/env python3
"""Block 7 task 4: descriptive EN vs EL per-layer attention error, tokens and positions for Qwen3-1.7B under A0."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_block7_common as B7  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.mechanism import MechanismRunner  # noqa: E402


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def ranks(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); sa = a[o]; i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r


def corr(a, b, spearman=False):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    if spearman:
        a = ranks(a); b = ranks(b)
    return float(np.corrcoef(a, b)[0, 1])


class Observer:
    def __init__(self, runner, lang: str, n_windows: int, n_layers: int):
        self.runner = runner; self.lang = lang; self.n_windows = n_windows; self.n_layers = n_layers
        self.data = {l: dict(e2=0.0, s2=0.0, rel_e2=[0.0] * 4, rel_s2=[0.0] * 4,
                             abs_e2=defaultdict(float), abs_s2=defaultdict(float),
                             win_e2=[0.0] * n_windows, win_s2=[0.0] * n_windows,
                             tok_e2=[], tok_s2=[], tok_pos=[], tok_rel=[]) for l in range(n_layers)}

    def __call__(self, module, q, k, khat, vhat):
        layer = int(module.layer_idx)
        q = q[0]; k = k[0]; khat = khat[0]
        T = q.shape[1]; Hq = q.shape[0]; Hkv = k.shape[0]; n_rep = Hq // Hkv; D = q.shape[-1]
        if T <= 2:
            return
        scale = D ** -0.5
        dk = (khat - k).float()
        kf = k.float(); qf = q.float()
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))[2:]  # [T-2, T]
        e2_t = torch.zeros(T - 2, dtype=torch.float64)
        s2_t = torch.zeros(T - 2, dtype=torch.float64)
        for hq in range(Hq):
            kv = hq // n_rep
            qq = qf[hq]
            sc = (qq @ kf[kv].T) * scale
            es = (qq @ dk[kv].T) * scale
            cnt = mask.sum(-1, keepdim=True).float()
            scm = (sc[2:] * mask).sum(-1, keepdim=True) / cnt
            esm = (es[2:] * mask).sum(-1, keepdim=True) / cnt
            sc_c = torch.where(mask, sc[2:] - scm, torch.zeros_like(sc[2:]))
            es_c = torch.where(mask, es[2:] - esm, torch.zeros_like(es[2:]))
            e2_t += (es_c.double() ** 2).sum(-1).cpu()
            s2_t += (sc_c.double() ** 2).sum(-1).cpu()
        d = self.data[layer]
        wid = int(self.runner.state.idx)
        tot_e = float(e2_t.sum()); tot_s = float(s2_t.sum())
        d["e2"] += tot_e; d["s2"] += tot_s
        d["win_e2"][wid] += tot_e; d["win_s2"][wid] += tot_s
        pos = np.arange(2, T, dtype=float)
        rel = pos / max(T - 1, 1)
        # relative position bins [0, .25), [.25, .5), [.5, .75), [.75, 1.0]
        for b in range(4):
            lo, hi = b * 0.25, (b + 1) * 0.25
            m = (rel >= lo) & ((rel < hi) if b < 3 else (rel <= hi))
            if m.any():
                d["rel_e2"][b] += float(e2_t[m].sum()); d["rel_s2"][b] += float(s2_t[m].sum())
        for t, e, s in zip(pos.astype(int), e2_t.numpy(), s2_t.numpy()):
            b = t // 64
            d["abs_e2"][b] += float(e); d["abs_s2"][b] += float(s)
        d["tok_e2"].append(e2_t.numpy()); d["tok_s2"].append(s2_t.numpy())
        d["tok_pos"].append(pos); d["tok_rel"].append(rel)


def summarize(lang_data: dict, lang: str, n_layers: int, n_windows: int, win_T: list[int], base_nll, a0_nll):
    out = dict(lang=lang, n_windows=n_windows, n_tokens=sum(win_T), window_tokens=win_T,
               base_nll=[float(x) for x in base_nll], a0_nll=[float(x) for x in a0_nll],
               rel_a0_pp=float(100.0 * (sum(a0_nll) - sum(base_nll)) / sum(base_nll)),
               per_window=[dict(w=w, n_tokens=win_T[w], base_nll=float(base_nll[w]), a0_nll=float(a0_nll[w]),
                                rel_a0_pp=float(100.0 * (a0_nll[w] - base_nll[w]) / base_nll[w]),
                                R_att_layer_pooled=None) for w in range(n_windows)], layers=[])
    for l in range(n_layers):
        d = lang_data[l]
        e2, s2 = d["e2"], d["s2"]
        R = math.sqrt(e2 / s2) if s2 > 0 else None
        te2 = np.concatenate(d["tok_e2"]) if d["tok_e2"] else np.array([])
        ts2 = np.concatenate(d["tok_s2"]) if d["tok_s2"] else np.array([])
        tpos = np.concatenate(d["tok_pos"]) if d["tok_pos"] else np.array([])
        trel = np.concatenate(d["tok_rel"]) if d["tok_rel"] else np.array([])
        with np.errstate(divide="ignore", invalid="ignore"):
            Rt = np.sqrt(te2 / ts2)
        ok = np.isfinite(Rt)
        # per-token mean squared error: e2_t / (Hq * n_visible_keys) -- Hq/nvis inferred from s2? use e2_t / count_t; store via R and raw e2
        # report quantiles of R_t and e2_t per token (raw); mean e2 per token is the per-token error measure
        def qs(x):
            return dict(mean=float(np.mean(x)), median=float(np.median(x)), p95=float(np.percentile(x, 95))) if len(x) else None
        abs_bins = []
        for b in sorted(set(d["abs_e2"]) | set(d["abs_s2"])):
            ee = d["abs_e2"].get(b, 0.0); ss = d["abs_s2"].get(b, 0.0)
            abs_bins.append(dict(bin=b, lo=b * 64, hi=(b + 1) * 64 - 1, e2=float(ee), s2=float(ss),
                                 R_att=math.sqrt(ee / ss) if ss > 0 else None))
        rel_bins = []
        for b in range(4):
            ee = d["rel_e2"][b]; ss = d["rel_s2"][b]
            rel_bins.append(dict(bin=b, lo=b * 0.25, hi=(b + 1) * 0.25, e2=float(ee), s2=float(ss),
                                 R_att=math.sqrt(ee / ss) if ss > 0 else None))
        row = dict(layer=l, e2=float(e2), s2=float(s2), R_att=R,
                   token_R_att=qs(Rt[ok]) if ok.any() else None,
                   token_e2=qs(te2[ok]) if ok.any() else None,
                   pearson_R_vs_abspos=corr(Rt[ok], tpos[ok]) if ok.any() else None,
                   spearman_R_vs_abspos=corr(Rt[ok], tpos[ok], True) if ok.any() else None,
                   pearson_R_vs_relpos=corr(Rt[ok], trel[ok]) if ok.any() else None,
                   spearman_R_vs_relpos=corr(Rt[ok], trel[ok], True) if ok.any() else None,
                   rel_bins=rel_bins, abs_bins=abs_bins,
                   window_R_att=[math.sqrt(d["win_e2"][w] / d["win_s2"][w]) if d["win_s2"][w] > 0 else None for w in range(n_windows)])
        out["layers"].append(row)
    # fill per-window pooled R across layers
    for w in range(n_windows):
        e = sum(d["win_e2"][w] for d in lang_data.values()); s = sum(d["win_s2"][w] for d in lang_data.values())
        out["per_window"][w]["R_att_layer_pooled"] = math.sqrt(e / s) if s > 0 else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b", choices=["qwen3-1.7b"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="legacy32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-windows", type=int, default=16)
    ap.add_argument("--langs", default="en,el")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(max(1, a.threads))
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    spec = B7.MODELS[a.model]
    runner = MechanismRunner(spec["repo"], device=a.device, dtype=a.dtype, threads=a.threads, revision=spec["rev"],
                             log=lambda *x: print(*x, flush=True))
    result = dict(plan="results/2026-12-22_mechanism/PLAN.md", block="7.4", model=a.model, scheme="mech:q4_0:f16:A0:on",
                  windows=f"first {a.n_windows} windows EN and EL", n_windows=a.n_windows, per_lang={})
    csv_rows = []
    for lang in [x.strip() for x in a.langs.split(",") if x.strip()]:
        ids_path = ROOT / f"results/2026-12-22_mechanism/block7/ids/{a.model}_{lang}.ids"
        seqs = read_ids(ids_path)[:a.n_windows]
        win_T = [len(s) - 1 for s in seqs]
        print(f"[b7-greek] {lang}: {len(seqs)} windows, {sum(win_T)} tokens", flush=True)
        runner.state.observe = None
        runner.set_scheme("ggml:f16:f16")
        base_lps = runner.score_seqs(seqs)
        base_nll = [-sum(x) for x in base_lps]
        obs = Observer(runner, lang, a.n_windows, runner.n_layers)
        runner.set_scheme("mech:q4_0:f16:A0:on")
        runner.state.observe = obs
        a0_lps = runner.score_seqs(seqs)
        runner.state.observe = None
        a0_nll = [-sum(x) for x in a0_lps]
        summ = summarize(obs.data, lang, runner.n_layers, a.n_windows, win_T, base_nll, a0_nll)
        result["per_lang"][lang] = summ
        for row in summ["layers"]:
            csv_rows.append(dict(model=a.model, lang=lang, layer=row["layer"], R_att=row["R_att"],
                                 token_R_mean=(row["token_R_att"] or {}).get("mean"),
                                 token_R_median=(row["token_R_att"] or {}).get("median"),
                                 pearson_R_vs_abspos=row["pearson_R_vs_abspos"],
                                 spearman_R_vs_relpos=row["spearman_R_vs_relpos"]))
        (out / "greek_diag.json").write_text(json.dumps(result, indent=1, default=_json_default) + "\n", encoding="utf-8")
        print(f"[b7-greek] {lang} done t={time.time() - t0:.0f}s", flush=True)
    if csv_rows:
        with open(out / "greek_diag_layers.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0])); w.writeheader(); w.writerows(csv_rows)
    meta = dict(config=vars(a), elapsed_s=round(time.time() - t0, 1), info=runner.info())
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"[b7-greek] done in {meta['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
