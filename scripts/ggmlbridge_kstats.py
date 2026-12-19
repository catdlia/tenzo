#!/usr/bin/env python3
"""Descriptive diagnostics of PLAN.md section 7 (none of them is a test): per-channel K statistics before and after RoPE, outlier blocks of 32,
the reconstruction error of ggml q4_0 / q8_0 per block position, and the overlap of the channels of large K with the channels of large `k_proj.bias`.

HFRunner, regime `legacy32`, CPU, the first --windows windows (EN) of an ids file. `k_proj` output (bias included) is read by a forward hook; K after RoPE and V by
replacing the attention hook with a recorder that returns K and V unchanged (so the forward is the base `fp` forward).
With --norm the 32-blocks are formed in the channel order of the llama.cpp cache of a NORM-rope architecture (EuroLLM; PLAN section 1), not in the HF order.
Outputs a JSON (per layer summaries and global numbers); nothing here is compared to a threshold.

    python scripts/ggmlbridge_kstats.py --model Qwen/Qwen2.5-0.5B --name qwen2.5-0.5b --ids results/2026-11-24_agent2/H3/flores_qwen_en.ids --out kstats_qwen2.5-0.5b.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv import HFRunner  # noqa: E402
from tenzo.kv import ggml_quant as G  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402


def rank(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[o]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def channel_stats(x):
    """x: [T, H, D] -> per channel over tokens: max|x|, median|x|, excess kurtosis (each [H, D])."""
    a = x.abs()
    mx = a.max(0).values
    md = a.median(0).values
    c = x - x.mean(0, keepdim=True)
    m2 = (c ** 2).mean(0)
    m4 = (c ** 4).mean(0)
    kurt = m4 / m2.clamp_min(1e-30) ** 2 - 3.0
    return mx, md, kurt


def block_share(x, perm=None, thr=8.0):
    """share of 32-blocks (one token, one head) with max|x| > thr * median|x|; also per block position within the head. x: [T, H, D]."""
    if perm is not None:
        x = x[..., perm]
    T, H, D = x.shape
    b = x.reshape(T, H, D // 32, 32).abs()
    mx = b.max(-1).values
    md = b.median(-1).values
    flag = (mx > thr * md.clamp_min(1e-30)).float()
    return float(flag.mean()), [float(flag[:, :, p].mean()) for p in range(D // 32)]


def summ(v):
    v = v.flatten().double().numpy()
    return dict(p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)), max=float(v.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--dtype", default="legacy32")
    ap.add_argument("--norm", action="store_true", help="blocks in the llama.cpp channel order of a NORM-rope architecture")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    r = HFRunner(a.model, device="cpu", dtype=a.dtype, threads=a.threads or None, revision=a.revision, local_files_only=a.local_files_only, log=lambda *x: print(*x, flush=True))
    r.set_scheme("fp")
    tc = r.config.get_text_config()
    L, Hkv = tc.num_hidden_layers, tc.num_key_value_heads
    D = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
    pre, post, vv = [[] for _ in range(L)], [[] for _ in range(L)], [[] for _ in range(L)]
    biases = {}
    handles = []
    for name, mod in r.model.named_modules():
        if name.endswith("self_attn.k_proj") and isinstance(mod, torch.nn.Linear):
            li = int(name.split(".layers.")[1].split(".")[0])
            if mod.bias is not None:
                biases[li] = mod.bias.detach().float().reshape(Hkv, D).clone()

            def hook(module, inputs, output, li=li):
                pre[li].append(output.detach().float().reshape(output.shape[1], Hkv, D).clone())

            handles.append(mod.register_forward_hook(hook))

    def recorder(k, v, layer):
        post[layer].append(k.detach().float()[0].transpose(0, 1).clone())  # [T, Hkv, D]
        vv[layer].append(v.detach().float()[0].transpose(0, 1).clone())
        return k, v

    r.state.hook = recorder
    wins = read_ids(a.ids)[: a.windows]
    for i, w in enumerate(wins):
        r.score_seqs([w])
        print(f"window {i} done ({len(w)} tokens)", flush=True)
    for h in handles:
        h.remove()

    perm = G.norm_perm(D)[0] if a.norm else None
    layers = []
    err = {t: {"K": np.zeros((L, D // 32)), "V": np.zeros((L, D // 32))} for t in ("q4_0", "q8_0")}
    den = {"K": np.zeros((L, D // 32)), "V": np.zeros((L, D // 32))}
    glob_x, glob_y, top_overlap = [], [], []
    # amendment B-A4 (descriptive only): the same errors after the engine's own rotation (ggml_quant.fwht; K: n_rot_k of the head, in the cache channel order; V: n_rot_v)
    nk, nv = G.n_rot_k(D), G.n_rot_v(D)
    herr = {t: {"K": 0.0, "V": 0.0} for t in ("q4_0", "q8_0")}
    hden = {"K": 0.0, "V": 0.0}
    hshare = []
    for li in range(L):
        p0, p1, v1 = torch.cat(pre[li]), torch.cat(post[li]), torch.cat(vv[li])  # [Ttot, Hkv, D]
        row = dict(layer=li)
        for tag, lst, x in (("pre_rope", pre[li], p0), ("post_rope", post[li], p1)):
            mx, md, ku = channel_stats(x)
            ratio = mx / md.clamp_min(1e-30)
            x_no0 = torch.cat([t[1:] for t in lst])  # without the first token of every window (the attention sink)
            mx2, md2, ku2 = channel_stats(x_no0)
            share, by_pos = block_share(x, perm)
            row[tag] = dict(max_over_median=summ(ratio), kurtosis=summ(ku), max_abs=summ(mx), block_share_gt8=share, block_share_gt8_by_position=by_pos,
                            excluding_first_token=dict(max_over_median=summ(mx2 / md2.clamp_min(1e-30)), kurtosis=summ(ku2), max_abs=summ(mx2), block_share_gt8=block_share(x_no0, perm)[0]))
        # K and V reconstruction error per block position (what the cache stores: K after RoPE, V)
        for nm, x in (("K", p1), ("V", v1)):
            xp = x[..., perm] if (perm is not None and nm == "K") else x
            den[nm][li] = (xp.double() ** 2).reshape(xp.shape[0], Hkv, D // 32, 32).sum((0, 1, 3)).numpy()
            for t, fn in (("q4_0", G.ggml_q4_0), ("q8_0", G.ggml_q8_0)):
                e = (xp - fn(xp)).double() ** 2
                err[t][nm][li] = e.reshape(xp.shape[0], Hkv, D // 32, 32).sum((0, 1, 3)).numpy()
        if nk and nv:
            xr = G.fwht(p1[..., perm] if perm is not None else p1, nk)
            hshare.append(block_share(xr)[0])
            for nm, x in (("K", xr), ("V", G.fwht(v1, nv))):
                hden[nm] += float((x.double() ** 2).sum())
                for t, fn in (("q4_0", G.ggml_q4_0), ("q8_0", G.ggml_q8_0)):
                    herr[t][nm] += float(((x - fn(x)).double() ** 2).sum())
        # bias overlap (before RoPE: the bias is added in k_proj)
        if li in biases:
            mx0 = channel_stats(p0)[0]  # [H, D]
            b = biases[li].abs()
            glob_x.append(b.flatten().numpy())
            glob_y.append(mx0.flatten().numpy())
            ov = []
            for h in range(Hkv):
                tb = set(torch.topk(b[h], 8).indices.tolist())
                tk = set(torch.topk(mx0[h], 8).indices.tolist())
                ov.append(len(tb & tk))
            row["bias_overlap_top8"] = dict(mean_shared=float(np.mean(ov)), per_head=ov, chance=8 * 8 / D)
            top_overlap += ov
        layers.append(row)
    res = dict(model=a.name, regime=a.dtype, windows=len(wins), tokens=int(sum(len(w) for w in wins)), n_layers=L, n_kv_heads=Hkv, head_dim=D, block_order="llama.cpp NORM (permuted)" if a.norm else "HF",
               layers=layers, scored_tokens_note="statistics over all tokens of the windows, including the first (BOS/first) token of each window",
               recon_error={t: {nm: dict(per_layer_by_block_position=(err[t][nm] / np.maximum(den[nm], 1e-30)).tolist(),
                                         overall_by_block_position=(err[t][nm].sum(0) / den[nm].sum(0)).tolist(), overall=float(err[t][nm].sum() / den[nm].sum()))
                                for nm in ("K", "V")} for t in ("q4_0", "q8_0")})
    if hshare:
        res["after_engine_rotation_B_A4"] = dict(n_rot_k=nk, n_rot_v=nv, K_block_share_max_over_median_gt8_mean_over_layers=float(np.mean(hshare)), K_block_share_max_over_median_gt8_max_over_layers=float(np.max(hshare)),
                                                 recon_error={t: {nm: herr[t][nm] / hden[nm] for nm in ("K", "V")} for t in ("q4_0", "q8_0")})
    if glob_x:
        gx, gy = np.concatenate(glob_x), np.concatenate(glob_y)
        sp = float(np.corrcoef(rank(gx), rank(gy))[0, 1]) if gx.std() > 0 and gy.std() > 0 else None  # None: constant bias
        res["bias_vs_max_k_pre_rope"] = dict(spearman_all_channels=sp, n_channels=int(len(gx)),
                                             mean_shared_top8=float(np.mean(top_overlap)), chance_shared_top8=8 * 8 / D, n_head_layers=len(top_overlap))
    else:
        res["bias_vs_max_k_pre_rope"] = "no k_proj bias in this architecture"
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1) + "\n")
    if "after_engine_rotation_B_A4" in res:
        print("after the engine's rotation:", res["after_engine_rotation_B_A4"])
    print("done", a.name, "tokens", res["tokens"], "K q4_0 err", res["recon_error"]["q4_0"]["K"]["overall"], "V q4_0 err", res["recon_error"]["q4_0"]["V"]["overall"], res["bias_vs_max_k_pre_rope"])


if __name__ == "__main__":
    main()
