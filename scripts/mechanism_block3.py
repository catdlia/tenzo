#!/usr/bin/env python3
"""Block 3 of results/2026-12-22_mechanism/PLAN.md: reverse shift experiment on healthy models (Llama-3.2-3B, OLMo-2-1B, EuroLLM-1.7B).

Layer 0, K=q4_0, V=f16, engine rotation on: add R_t c before quantization and subtract after, with c[h',:] = alpha * rho[q] * s_h'^H * u[q],
q = h' mod 2, from the committed Qwen2.5-1.5B layer-0 bias profile (block3/qwen_bias_profile.json) and the healthy model's own pre-RoPE K
temporal spread on the 32 WikiText calibration windows. Also runs the no-quantization gate on the first 4 EN/UK windows for every alpha.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402
from tenzo.kv.mechanism import MechanismRunner  # noqa: E402
from tenzo.kv.scoring import score_windows  # noqa: E402

ALPHAS = (0.25, 0.5, 1.0, 2.0)
PROFILE = ROOT / "results/2026-12-22_mechanism/block3/qwen_bias_profile.json"


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def prepare_local_model(cand: str, name: str, expected_sha: str) -> str:
    import glob
    if not cand or not pathlib.Path(cand).is_dir():
        hits = sorted(glob.glob("/kaggle/input/**/pytorch_model.bin", recursive=True))
        if len(hits) != 1:
            raise AssertionError(f"local model dir missing: {cand}; hits={hits[:5]}; input={sorted(glob.glob('/kaggle/input/*/*'))[:20]}")
        cand = str(pathlib.Path(hits[0]).parent)
    wbin = pathlib.Path(cand) / "pytorch_model.bin"
    assert wbin.exists(), f"pytorch_model.bin missing in {cand}: {list(pathlib.Path(cand).iterdir())[:20]}"
    got = file_sha256(wbin)
    assert got == expected_sha, f"local sha256 mismatch: {got} != {expected_sha}"
    tmp = pathlib.Path(f"/tmp/mech_local_{name}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for fn in sorted(pathlib.Path(cand).iterdir()):
        if fn.is_file() and (fn.name.endswith(".json") or fn.name in ("tokenizer.model", "tokenizer.json")):
            shutil.copy2(fn, tmp / fn.name)
    from safetensors.torch import save_file
    sd = torch.load(wbin, map_location="cpu", weights_only=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, tmp / "model.safetensors")
    del sd
    return str(tmp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--local-model-dir", default="")
    ap.add_argument("--local-model-sha256", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device-map", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prof = json.loads(PROFILE.read_text())
    profile_sha = hashlib.sha256(PROFILE.read_bytes()).hexdigest()
    u = torch.tensor(prof["u"], dtype=torch.float32)  # [Hq_kv=2, D]
    rho = torch.tensor(prof["rho"], dtype=torch.float32)  # [2]
    if a.local_model_dir:
        model_arg = prepare_local_model(a.local_model_dir, a.name, a.local_model_sha256)
        rev = None
        local_only = True
    else:
        model_arg, rev, local_only = a.repo, a.revision, False
    kw = dict(device=a.device, dtype=a.dtype, threads=a.threads or None, revision=rev, local_files_only=local_only,
              log=lambda *x: print(*x, flush=True))
    if a.device_map:
        kw["device_map"] = a.device_map
    if a.device.startswith("cpu"):
        kw["device_map"] = None
    runner = MechanismRunner(model_arg, **kw)
    assert runner.D == 128 and u.shape[-1] == runner.D, (runner.D, u.shape)
    cal, cal_meta = C.load_wikitext_calibration(model_arg, rev, local_files_only=local_only)
    stats = runner.calibrate_pre_rope_stats(cal, layers=(0,))
    var = stats[0]["var"]  # [Hkv, D]
    sH = torch.sqrt(var.mean(dim=-1))  # [Hkv]
    Hkv = runner.Hkv
    cvec = {}
    for alpha in ALPHAS:
        c = torch.empty(Hkv, runner.D, dtype=torch.float32)
        for h in range(Hkv):
            q = h % 2
            c[h, :] = float(alpha) * rho[q] * sH[h] * u[q, :]
        cvec[alpha] = c
        runner.set_c_profile(alpha, c)
    (out / "c_vectors.json").write_text(json.dumps(dict(model=a.name, alphas=list(ALPHAS), Hkv=Hkv, D=runner.D,
                                                         sH=sH.tolist(), c={str(al): cvec[al].tolist() for al in ALPHAS}), indent=1) + "\n")
    # no-quantization gate on fixed first 4 EN/UK windows, every alpha
    if a.name == "llama-3.2-3b":
        en_ids, uk_ids = ROOT / "results/2026-12-22_mechanism/ids/flores32e13_llama3_eng.ids", ROOT / "results/2026-12-22_mechanism/ids/flores32e13_llama3_ukr.ids"
    elif a.name == "olmo-2-1b":
        en_ids, uk_ids = ROOT / "results/2026-12-19_ggmlbridge/ids/flores32_olmo2_en.ids", ROOT / "results/2026-12-19_ggmlbridge/ids/flores32_olmo2_uk.ids"
    else:
        en_ids, uk_ids = ROOT / "results/2026-11-24_agent2/H3/flores_eurollm_en.ids", ROOT / "results/2026-11-24_agent2/H3/flores_eurollm_uk.ids"
    ids_p = {"en": en_ids, "uk": uk_ids}
    wins = {lg: read_ids(p) for lg, p in ids_p.items()}
    seqs, labels = [], []
    for lg in ("en", "uk"):
        seqs += wins[lg][:4]
        labels += [lg] * 4
    runner.set_scheme("fp")
    base = runner.score_seqs(seqs)
    gate = {}
    for alpha in ALPHAS:
        sch = f"mech:fp:f16:C{alpha}:on"
        runner.set_scheme(sch)
        got = runner.score_seqs(seqs)
        mx = max(max(abs(x - y) for x, y in zip(r, g)) for r, g in zip(base, got))
        d = sum((-sum(g)) - (-sum(r)) for r, g in zip(base, got))
        nt = sum(len(g) for g in got)
        mean_d = abs(d / nt)
        gate[str(alpha)] = dict(scheme=sch, max_abs_dlp=float(mx), mean_abs_dNLL_per_token=float(mean_d), ok=bool(mx <= 1e-3 and mean_d <= 1e-4))
    # scoring
    schemes = ["ggml:f16:f16", "mech:q4_0:f16:A0:on"] + [f"mech:q4_0:f16:C{al}:on" for al in ALPHAS]
    score_windows(runner, ids_p, schemes, out, model_name=a.name, chunk=4, log=lambda *x: print(*x, flush=True))
    meta = dict(plan="results/2026-12-22_mechanism/PLAN.md", model=a.name, repo=a.repo, revision=a.revision, local_model_dir=a.local_model_dir,
                local_model_sha256=a.local_model_sha256, regime=a.dtype, device=a.device, device_map=a.device_map,
                info=runner.info(), calibration=cal_meta, qwen_profile_sha256=profile_sha, alphas=list(ALPHAS),
                sH=sH.tolist(), schemes=schemes, gate_noquant=gate,
                ids={lg: dict(file=str(p.relative_to(ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest(), windows=len(wins[lg])) for lg, p in ids_p.items()},
                elapsed_s=round(time.time() - t0, 1))
    meta["info"]["model"] = a.name
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"[block3] done {a.name} in {meta['elapsed_s']}s gates={ {k:v['ok'] for k,v in gate.items()} }", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
