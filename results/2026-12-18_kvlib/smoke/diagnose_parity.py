#!/usr/bin/env python3
"""Why did the K3 smoke (T4 vs CPU, Qwen2.5-0.5B) exceed its tolerances? Two tests on the CPU, same 4 windows.

1. Baseline: the CPU fp32 log-softmax against the same logits normalised in fp64. If the T4-CPU offset is the CPU's
   fp32 summation over the vocabulary, T4 scores must agree with the fp64-normalised CPU scores.
2. Quantized: multiply the input embeddings by (1 + 1e-6 * noise). If S3+s4r32 is chaotically sensitive, the CPU must
   move against itself by about as much as it differs from the T4, while the baseline barely moves.

Run from the repository root: python results/2026-12-18_kvlib/smoke/diagnose_parity.py
"""
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv import HFRunner  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402

SMOKE = ROOT / "results" / "2026-12-18_kvlib" / "smoke"
H3 = ROOT / "results" / "2026-11-24_agent2" / "H3"


def t4(name):
    rows, w = {}, None
    for ln in (SMOKE / "t4" / "qwen2.5-0.5b" / f"{name}.txt").read_text().splitlines():
        if ln.startswith("w "):
            w = int(ln.split()[1])
        elif ln.startswith("lp "):
            rows[w] = np.array(ln.split()[1:], float)
    return rows


runner = HFRunner("Qwen/Qwen2.5-0.5B", device="cpu", dtype="fp32", threads=6, local_files_only=True)
report = {"softmax": {}, "perturbation": {}}


def scores(seq, double):
    inp = torch.tensor([seq])
    with torch.no_grad():
        h = runner.inner(input_ids=inp, use_cache=False).last_hidden_state[0, :-1]
        lg = F.linear(h, runner.lm_w)
        lg = lg.double() if double else lg
        return torch.log_softmax(lg, -1).gather(1, inp[0, 1:, None])[:, 0].double().numpy()


runner.set_scheme("fp")
for lang in ("en", "uk"):
    wins = read_ids(H3 / f"flores_qwen_{lang}.ids")[:4]
    ref, c32, c64 = t4(f"fp_{lang}"), [], []
    for w, seq in enumerate(wins):
        c32.append(scores(seq, False))
        c64.append(scores(seq, True))
    a = np.concatenate(c32) - np.concatenate(c64)
    b = np.concatenate([ref[w] for w in range(4)]) - np.concatenate(c64)
    report["softmax"][lang] = dict(
        cpu32_minus_cpu64_mean=float(a.mean()), t4_minus_cpu64_mean=float(b.mean()),
        t4_minus_cpu64_max_abs=float(np.abs(b).max()),
        max_abs_window_dnll_t4_vs_cpu32=float(max(abs(ref[w].sum() - c32[w].sum()) for w in range(4))),
        max_abs_window_dnll_t4_vs_cpu64=float(max(abs(ref[w].sum() - c64[w].sum()) for w in range(4))))
    print(lang, report["softmax"][lang], flush=True)

wins = {lang: read_ids(H3 / f"flores_qwen_{lang}.ids")[:4] for lang in ("en", "uk")}
clean = {}
for sch in ("fp", "S3+s4r32"):
    runner.set_scheme(sch)
    clean[sch] = {lang: runner.score_seqs(w) for lang, w in wins.items()}
gen = torch.Generator().manual_seed(0)
hook = runner.model.get_input_embeddings().register_forward_hook(
    lambda m, i, o: o * (1.0 + 1e-6 * torch.randn(o.shape, generator=gen)))
for sch in ("fp", "S3+s4r32"):
    runner.set_scheme(sch)
    for lang, w in wins.items():
        noisy = runner.score_seqs(w)
        d = [float(sum(clean[sch][lang][i]) - sum(noisy[i])) for i in range(4)]
        dlp = np.abs(np.concatenate(noisy) - np.concatenate(clean[sch][lang]))
        report["perturbation"][f"{sch} {lang}"] = dict(window_dnll=d, max_abs_window_dnll=max(map(abs, d)),
                                                      median_abs_dlp=float(np.median(dlp)), max_abs_dlp=float(dlp.max()))
        print(sch, lang, report["perturbation"][f"{sch} {lang}"], flush=True)
hook.remove()
(SMOKE / "diagnose_parity.json").write_text(json.dumps(report, indent=1) + "\n")
