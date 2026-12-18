#!/usr/bin/env python3
"""R1.1 of the T53 task: is a per-window NLL under `S3+s4r32` chaotic on the models of the paper, too?

Golden BitNet (fp32) and EuroLLM-1.7B (`legacy`), CPU, FLORES-32 windows 0-3, EN and UK, schemes `fp` and `S3+s4r32`,
embeddings x (1 + 1e-6 * N(0, 1)), seed 1 (the replicate of amendment A1 of results/2026-12-18_kvlib/PLAN.md). Descriptive:
per-window |dNLL| against the committed scores and the change of the pooled relative loss.

    PYTHONPATH=python python scripts/kvlib_chaos_check.py --model eurollm|bitnet
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv.runners import BitNetRunner, HFRunner  # noqa: E402
from tenzo.kv.scoring import score_windows  # noqa: E402

H3 = ROOT / "results/2026-11-24_agent2/H3"
OUT = ROOT / "results/2026-12-19_realkv/chaos_check"
MODELS = {
    "eurollm": dict(base="fp", ids="flores_eurollm_{lang}.ids", committed=H3 / "scores/eurollm"),
    "bitnet": dict(base="fp32", ids="flores_bitnet_{lang}.ids", committed=H3 / "scores/bitnet"),
}
SCHEME = "S3+s4r32"
STEM = "S3_s4r32"
NW = 4


def read(p):
    out, cur = {}, None
    for ln in pathlib.Path(p).read_text().splitlines():
        if ln.startswith("w "):
            cur = int(ln.split()[1])
        elif ln.startswith("lp ") and cur is not None:
            out[cur] = np.array(ln.split()[1:], float)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix of the output directory (e.g. _control for --eps 0: no noise, the same code)")
    a = ap.parse_args()
    cfg = MODELS[a.model]
    out = OUT / (a.model + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    ids = {lang: H3 / cfg["ids"].format(lang=lang) for lang in ("en", "uk")}
    if a.model == "eurollm":
        runner = HFRunner(str(pathlib.Path("~/tenzo-refs/hf/eurollm-1.7b").expanduser()), device="cpu", dtype="legacy",
                          threads=a.threads, local_files_only=True)
        chunk = 8
    else:
        runner = BitNetRunner(threads=min(a.threads, 4))  # the golden runs used 4 threads
        chunk = 4
    runner.perturb_embeddings(a.eps, a.seed)
    score_windows(runner, ids, [cfg["base"], SCHEME], out, model_name=a.model, chunk=chunk, max_windows=NW, fresh=True)

    summary: dict = {"model": a.model, "eps": a.eps, "seed": a.seed, "windows": NW, "regime": "legacy" if a.model == "eurollm" else "fp32",
                     "langs": {}}
    for lang in ("en", "uk"):
        res = {}
        for tag, stem in (("base", cfg["base"]), ("S3+s4r32", STEM)):
            new, old = read(out / f"{stem}_{lang}.txt"), read(cfg["committed"] / f"{stem}_{lang}.txt")
            ws = list(range(NW))
            nn = np.array([-new[w].sum() for w in ws])
            no = np.array([-old[w].sum() for w in ws])
            res[tag] = dict(nll_new=nn.tolist(), nll_committed=no.tolist(), dNLL=(nn - no).tolist(),
                            max_abs_dNLL=float(np.max(np.abs(nn - no))), pooled_ratio=float(nn.sum() / no.sum()))
        rel = lambda b, s: float(100 * (np.sum(s) - np.sum(b)) / np.sum(b))  # noqa: E731
        res["rel_pct_new"] = rel(res["base"]["nll_new"], res["S3+s4r32"]["nll_new"])
        res["rel_pct_committed"] = rel(res["base"]["nll_committed"], res["S3+s4r32"]["nll_committed"])
        res["rel_pp_difference"] = res["rel_pct_new"] - res["rel_pct_committed"]
        summary["langs"][lang] = res
    (out / "chaos_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({lang: dict(base_max=r["base"]["max_abs_dNLL"], S3_max=r["S3+s4r32"]["max_abs_dNLL"],
                                 rel_pp_diff=round(r["rel_pp_difference"], 4)) for lang, r in summary["langs"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
