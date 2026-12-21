#!/usr/bin/env python3
"""Block 3 pre-score constants (results/2026-12-22_mechanism/PLAN.md, section 4): Qwen2.5-1.5B layer-0 bias profile.

Computes u_q, rho_q, s_q^Q from b_K of layer 0 and the temporal spread of the pre-RoPE layer-0 key on the 32 WikiText-103
calibration windows (Qwen tokenizer). Must be committed before the first score of block 3. CPU only (no weights written to the repo).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
import mechanism_common as C  # noqa: E402
import mechanism_tensors as MT  # noqa: E402

REPO = "Qwen/Qwen2.5-1.5B"
REV = "8faed761d45a263340a0528343f099c05c9a4323"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(4)
    w = MT.layer0_weights(REPO, REV)
    Hkv, D = w["Hkv"], w["D"]
    bk = w["bk"].float().reshape(Hkv, D)
    cal, cal_meta = C.load_wikitext_calibration(REPO, REV)
    proj = MT.layer0_projection(w, cal)
    sums = torch.zeros(Hkv, D, dtype=torch.float64)
    sq = torch.zeros(Hkv, D, dtype=torch.float64)
    n = 0
    for p in proj:
        kp = p["kpre"].double()  # [T, Hkv, D]
        sums += kp.sum(0)
        sq += (kp ** 2).sum(0)
        n += kp.shape[0]
    mean = sums / n
    var = (sq / n - mean ** 2).clamp_min(0)
    s_q = torch.sqrt(var.mean(dim=-1))  # [Hkv]
    rms = torch.sqrt((bk ** 2).mean(dim=-1))  # [Hkv]
    u = bk / rms[:, None]
    rho = rms / s_q
    # identity check: rho * s_q * u == b_K
    recon = (rho * s_q)[:, None] * u
    max_diff = float((recon - bk).abs().max())
    out = dict(plan="results/2026-12-22_mechanism/PLAN.md", model="qwen2.5-1.5b", repo=REPO, revision=REV,
               tensor_names=w["tensor_names"], tensor_sha256=w["tensor_sha256"], bytes_fetched=w["bytes_fetched"],
               calibration=cal_meta, Hkv=Hkv, D=D, n_cal_tokens=int(n),
               s_q=s_q.tolist(), rms_bk=rms.tolist(), rho=rho.tolist(), u=u.tolist(),
               identity_rho_s_u_minus_bk_max_abs=max_diff,
               note="u_q is the unit-RMS channel profile of b_K (per head); s_q is the temporal spread (sqrt of mean over channels of temporal variance) of the pre-RoPE layer-0 key on calibration windows; rho = rms(b_K)/s_q. For a healthy model: c[h',:] = alpha * rho[q(h')] * s_h'^H * u[q(h')], q(h') = h' mod 2.",
               elapsed_s=round(time.time() - t0, 1))
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("profile written", p, "identity max diff", max_diff, "elapsed", out["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
