#!/usr/bin/env python3
"""Block 7 task 1: layer-0 R_att prediction for 8 architectures without loading full models (HTTP Range tensors only)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
import mechanism_block7_common as B7  # noqa: E402
import mechanism_tensors as MT  # noqa: E402
from tenzo.kv import ggml_quant as G  # noqa: E402

REG_META = ROOT / "results/2026-12-22_mechanism/block1/block1.json"
THRESH_HEALTHY = 0.176
THRESH_COLLAPSE = 0.698
THRESH_BORDER = 0.70


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, plus_one: bool = False) -> torch.Tensor:
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    ww = w.float()
    if plus_one:
        ww = 1.0 + ww
    return y * ww


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # v [T, H, D], cos/sin [1, T, D] or [T, D]
    if cos.ndim == 3:
        cos = cos[0]
        sin = sin[0]
    return v * cos[:, None, :] + rotate_half(v) * sin[:, None, :]


def find_layer0(repo: str, rev: str):
    from transformers import AutoConfig
    cfg_obj = AutoConfig.from_pretrained(repo, revision=rev)
    tc_obj = cfg_obj.get_text_config()
    cfg = cfg_obj.to_dict()
    tc = tc_obj.to_dict()
    rd = MT.ShardReader(repo, rev)
    names = {}
    prefix = None
    for pref in ("model.", "language_model.model.", "language_model."):
        if rd.has(pref + "embed_tokens.weight"):
            prefix = pref
            break
    assert prefix is not None, f"embed_tokens not found in {repo}"
    names["embed"] = prefix + "embed_tokens.weight"
    lay = prefix + "layers.0."
    for key, cand in (("norm", ["input_layernorm.weight", "attention_layernorm.weight"]),
                      ("wq", ["self_attn.q_proj.weight"]), ("wk", ["self_attn.k_proj.weight"]),
                      ("bq", ["self_attn.q_proj.bias"]), ("bk", ["self_attn.k_proj.bias"]),
                      ("qn", ["self_attn.q_norm.weight"]), ("kn", ["self_attn.k_norm.weight"])):
        for n in cand:
            if rd.has(lay + n):
                names[key] = lay + n
                break
    Hq = int(tc["num_attention_heads"]); Hkv = int(tc["num_key_value_heads"])
    hidden = int(tc["hidden_size"]); D = int(tc.get("head_dim") or hidden // Hq)
    out = {}
    for key in ("embed", "norm", "wq", "wk", "bq", "bk", "qn", "kn"):
        if key in names:
            out[key] = rd.tensor(names[key])
    out.update(Hq=Hq, Hkv=Hkv, D=D, hidden=hidden, eps=float(tc.get("rms_norm_eps", 1e-6)),
               model_type=cfg.get("model_type"), tc=tc, tc_obj=tc_obj, cfg=cfg, tensor_names=names,
               tensor_sha256=dict(rd.tensor_sha_parts), bytes_fetched=rd.bytes_fetched,
               has_bias_k="bk" in names, has_bias_q="bq" in names)
    return out


def make_rotary(arch: str, tc: dict):
    mod = importlib.import_module(f"transformers.models.{arch}.modeling_{arch}")
    cls = [getattr(mod, n) for n in dir(mod) if n.endswith("RotaryEmbedding")][0]
    try:
        return cls(config=tc)
    except TypeError:
        return cls(tc)


def rope_cos_sin(arch: str, tc_obj, T: int, hidden: int):
    rot = make_rotary(arch, tc_obj)
    x = torch.zeros(1, T, hidden, dtype=torch.float32)
    pos = torch.arange(T, dtype=torch.long).unsqueeze(0)
    if arch == "gemma3":
        cos, sin = rot(x, pos, layer_type="sliding_attention")
    else:
        cos, sin = rot(x, pos)
    return cos.float(), sin.float()


def project(w: dict, arch: str, ids: list[int], cos: torch.Tensor, sin: torch.Tensor):
    tc = w["tc"]
    Hq, Hkv, D = w["Hq"], w["Hkv"], w["D"]
    T = len(ids)
    emb = w["embed"]
    x = emb[torch.tensor(ids, dtype=torch.long)].float()
    if arch == "gemma3":
        x = x * float(w["hidden"] ** 0.5)
    if arch == "granite":
        x = x * float(tc.get("embedding_multiplier", 1.0))
    h = rmsnorm(x, w["norm"], w["eps"], plus_one=(arch == "gemma3"))
    wq = w["wq"].float().reshape(Hq * D, w["hidden"])
    wk = w["wk"].float().reshape(Hkv * D, w["hidden"])
    bq = w["bq"].float() if "bq" in w else None
    bk = w["bk"].float() if "bk" in w else None
    qpre = torch.nn.functional.linear(h, wq, bq).reshape(T, Hq, D)
    kpre = torch.nn.functional.linear(h, wk, bk).reshape(T, Hkv, D)
    if "qn" in w:
        qpre = rmsnorm(qpre, w["qn"], w["eps"], plus_one=(arch == "gemma3"))
    if "kn" in w:
        kpre = rmsnorm(kpre, w["kn"], w["eps"], plus_one=(arch == "gemma3"))
    q = apply_rope(qpre, cos, sin)
    k = apply_rope(kpre, cos, sin)
    return dict(T=T, q=q, k=k, kpre=kpre, h=h)


def metrics_for_window(p: dict, D: int, window: int | None):
    k = p["k"]; q = p["q"]
    T, Hkv, _ = k.shape
    Hq = q.shape[1]; n_rep = Hq // Hkv
    out = {}
    e_k = (k.double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    out["e_k"] = e_k
    q4 = G.ggml_q4_0
    n = G.n_rot_k(D)
    out["err_off"] = ((q4(k) - k).double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    out["err_on"] = (((G.fwht(q4(G.fwht(k, n)), n) if n else q4(k)) - k).double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    s = D ** -0.5
    # mask [T,T]
    i = torch.arange(T)[:, None]; j = torch.arange(T)[None, :]
    mask = (j <= i)
    if window is not None:
        mask = mask & (j > i - window)
    att = {}
    for rot, khat in (("off", q4(k)), ("on", G.fwht(q4(G.fwht(k, n)), n) if n else q4(k))):
        dk = (khat - k).float()
        we2 = np.zeros((Hkv,), dtype=np.float64); ws2 = np.zeros((Hkv,), dtype=np.float64)
        for hq in range(Hq):
            kv = hq // n_rep
            qq = q[:, hq, :].float()
            sc = (qq @ k[:, kv, :].float().T) * s
            es = (qq @ dk[:, kv, :].T) * s
            if T <= 2:
                continue
            mm = mask[2:]
            cnt = mm.sum(-1, keepdim=True).float()
            if (cnt == 0).any():
                mm = mm & (cnt > 0)
                cnt = cnt.clamp_min(1)
            scm = (sc[2:] * mm).sum(-1, keepdim=True) / cnt
            esm = (es[2:] * mm).sum(-1, keepdim=True) / cnt
            sc_c = torch.where(mm, sc[2:] - scm, torch.zeros_like(sc[2:]))
            es_c = torch.where(mm, es[2:] - esm, torch.zeros_like(es[2:]))
            ws2[kv] += float((sc_c.double() ** 2).sum())
            we2[kv] += float((es_c.double() ** 2).sum())
        att[rot] = dict(we2=we2, ws2=ws2)
    out["att"] = att
    return out


def run_model(name: str, texts_path: str, ids_by_lang: dict | None = None):
    t0 = time.time()
    m = B7.MODELS[name]
    arch = m["arch"]
    w = find_layer0(m["repo"], m["rev"])
    D = w["D"]
    tc = w["tc"]
    if ids_by_lang is None:
        ids_by_lang, tok_meta = B7.tokenize_model(name, texts_path, langs=("en", "uk", "el"), n_windows=32)
    else:
        tok_meta = dict(ids={lg: dict(n_windows=len(v), n_tokens_sum=int(sum(len(s) - 1 for s in v))) for lg, v in ids_by_lang.items()})
    langs = ("en", "uk", "el")
    proj = {}
    for lg in langs:
        seqs = ids_by_lang[lg]
        maxT = max(len(s) for s in seqs)
        cos, sin = rope_cos_sin(arch, w["tc_obj"], maxT, w["hidden"])
        proj[lg] = []
        for ids in seqs:
            T = len(ids)
            proj[lg].append(project(w, arch, ids, cos[:, :T], sin[:, :T]))
    w.pop("embed", None)
    Hkv, Hq = w["Hkv"], w["Hq"]
    window = int(tc.get("sliding_window", 1024)) if arch == "gemma3" and tc.get("layer_types", [None])[0] == "sliding_attention" else None
    res = dict(model=name, repo=m["repo"], revision=m["rev"], arch=arch, model_type=w["model_type"], layers=int(tc.get("num_hidden_layers", -1)),
               heads=Hq, kv_heads=Hkv, head_dim=D, hidden=w["hidden"], eps=w["eps"],
               rope_theta=float(tc.get("rope_theta", 0.0)), rope_scaling=tc.get("rope_parameters", tc.get("rope_scaling")),
               sliding_window_layer0=window, n_rot_k=G.n_rot_k(D), has_bias_k=w["has_bias_k"], has_bias_q=w["has_bias_q"],
               tensor_names=w["tensor_names"], tensor_sha256=w["tensor_sha256"], bytes_fetched=w["bytes_fetched"],
               tokenizer=tok_meta, langs={})
    for lg in langs:
        ws = proj[lg]
        heads = [dict(e_k=0.0, err_off=0.0, err_on=0.0, e_bias=0.0, att_off_e2=0.0, att_off_s2=0.0, att_on_e2=0.0, att_on_s2=0.0) for _ in range(Hkv)]
        win_on_e2, win_on_s2, win_off_e2, win_off_s2 = [], [], [], []
        total_tok = 0
        sum_kpre = torch.zeros(Hkv, D, dtype=torch.float64)
        sum_sq = torch.zeros(Hkv, dtype=torch.float64)
        for wi in ws:
            met = metrics_for_window(wi, D, window)
            for h in range(Hkv):
                hh = heads[h]
                hh["e_k"] += float(met["e_k"][h]); hh["err_off"] += float(met["err_off"][h]); hh["err_on"] += float(met["err_on"][h])
                hh["att_off_e2"] += float(met["att"]["off"]["we2"][h]); hh["att_off_s2"] += float(met["att"]["off"]["ws2"][h])
                hh["att_on_e2"] += float(met["att"]["on"]["we2"][h]); hh["att_on_s2"] += float(met["att"]["on"]["ws2"][h])
            win_on_e2.append(float(met["att"]["on"]["we2"].sum())); win_on_s2.append(float(met["att"]["on"]["ws2"].sum()))
            win_off_e2.append(float(met["att"]["off"]["we2"].sum())); win_off_s2.append(float(met["att"]["off"]["ws2"].sum()))
            kp = wi["kpre"].double()
            sum_kpre += kp.sum(0).cpu(); sum_sq += (kp ** 2).sum(dim=(0, 2)).cpu(); total_tok += wi["T"]
        per_head = []
        for h in range(Hkv):
            hh = heads[h]
            per_head.append(dict(head=h, q4_rel_err_off=hh["err_off"] / hh["e_k"] if hh["e_k"] > 0 else None,
                                 q4_rel_err_on=hh["err_on"] / hh["e_k"] if hh["e_k"] > 0 else None,
                                 att_ratio_off=math.sqrt(hh["att_off_e2"] / hh["att_off_s2"]) if hh["att_off_s2"] > 0 else None,
                                 att_ratio_on=math.sqrt(hh["att_on_e2"] / hh["att_on_s2"]) if hh["att_on_s2"] > 0 else None))
        sum_e_k = sum(x["e_k"] for x in heads); sum_e_bias = 0.0
        sum_err_off = sum(x["err_off"] for x in heads); sum_err_on = sum(x["err_on"] for x in heads)
        att_on = math.sqrt(sum(win_on_e2) / sum(win_on_s2)) if sum(win_on_s2) > 0 else None
        att_off = math.sqrt(sum(win_off_e2) / sum(win_off_s2)) if sum(win_off_s2) > 0 else None
        # pre-RoPE mean-key energy fraction pooled over tokens of all windows
        mean_k = (sum_kpre / max(total_tok, 1)).float()
        num = float((mean_k.double() ** 2).sum())
        den = float((sum_sq / max(total_tok, 1)).sum())
        res["langs"][lg] = dict(n_windows=len(ws), n_tokens=int(sum(x["T"] for x in ws)),
                               bias_energy_fraction=(sum_e_bias / sum_e_k if sum_e_k > 0 else None),
                               q4_rel_err_off=sum_err_off / sum_e_k if sum_e_k > 0 else None,
                               q4_rel_err_on=sum_err_on / sum_e_k if sum_e_k > 0 else None,
                               att_ratio_off=att_off, att_ratio_on=att_on,
                               pre_rope_mean_energy_fraction=(num / den if den > 0 else None),
                               window_att_on_e2=win_on_e2, window_att_on_s2=win_on_s2,
                               window_att_off_e2=win_off_e2, window_att_off_s2=win_off_s2,
                               per_head=per_head)
    vals = [res["langs"][lg]["att_ratio_on"] for lg in langs]
    mn, mx = min(vals), max(vals)
    if mn >= THRESH_COLLAPSE:
        cls = "collapse"
    elif mx <= THRESH_HEALTHY:
        cls = "healthy"
    else:
        cls = "gray"
    res["prediction"] = dict(min_R_att_on=mn, max_R_att_on=mx, classification=cls,
                             borderline=bool(mn < THRESH_BORDER <= mn + 1e-12 or (mn >= THRESH_COLLAPSE and mn < THRESH_BORDER)),
                             thresholds=dict(healthy_le=THRESH_HEALTHY, collapse_ge=THRESH_COLLAPSE))
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def regression(texts_path: str) -> dict:
    """Qwen2.5-3B R_att vs committed block1.json (1e-5) and Qwen3-0.6B QK-norm path vs HF layer-0 hooks (1e-4)."""
    out = {}
    b1 = json.loads(REG_META.read_text(encoding="utf-8"))["models"]["qwen2.5-3b"]
    ids = {
        "en": [list(map(int, ln.split())) for ln in (ROOT / "results/2026-11-24_agent2/H3/flores_qwen_en.ids").read_text().splitlines() if ln.strip()],
        "uk": [list(map(int, ln.split())) for ln in (ROOT / "results/2026-11-24_agent2/H3/flores_qwen_uk.ids").read_text().splitlines() if ln.strip()],
        "el": [list(map(int, ln.split())) for ln in (ROOT / "results/2026-12-19_ggmlbridge/ids/flores32_qwen_el.ids").read_text().splitlines() if ln.strip()],
    }
    B7.MODELS["_qwen2.5-3b"] = dict(repo="Qwen/Qwen2.5-3B", rev="3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", bos=151643, arch="qwen2")
    try:
        r = run_model("_qwen2.5-3b", texts_path, ids_by_lang=ids)
        diffs = {lg: abs(r["langs"][lg]["att_ratio_on"] - b1["langs"][lg]["att_ratio_on"]) for lg in ("en", "uk", "el")}
        out["qwen2.5-3b"] = dict(diffs=diffs, max_diff=max(diffs.values()), ok=bool(max(diffs.values()) <= 1e-5),
                                 got={lg: r["langs"][lg]["att_ratio_on"] for lg in diffs},
                                 want={lg: b1["langs"][lg]["att_ratio_on"] for lg in diffs})
    finally:
        B7.MODELS.pop("_qwen2.5-3b", None)
    # Qwen3-0.6B: compare our layer-0 pre-RoPE q/k (QK-norm path) with HF layer-0 q_norm/k_norm hook outputs on 8 tokens
    from transformers import AutoModelForCausalLM
    m = B7.MODELS["qwen3-0.6b"]
    w = find_layer0(m["repo"], m["rev"])
    tok_ids, _ = B7.tokenize_model("qwen3-0.6b", texts_path, langs=("en",), n_windows=1)
    ids = tok_ids["en"][0][:8]
    cos, sin = rope_cos_sin("qwen3", w["tc_obj"], len(ids), w["hidden"])
    p = project(w, "qwen3", ids, cos, sin)
    model = AutoModelForCausalLM.from_pretrained(m["repo"], revision=m["rev"], dtype=torch.float32,
                                                 attn_implementation="eager", low_cpu_mem_usage=True)
    model = model.float()  # ensure HF layer-0 hooks run in fp32 even if the loader kept bf16
    model.eval()
    cap = {}
    attn = model.model.layers[0].self_attn
    norm0 = model.model.layers[0].input_layernorm
    def mk(name):
        def h(mod, inp, output):
            cap[name] = output.detach().float()
        return h
    h0 = norm0.register_forward_hook(mk("norm0"))
    h1 = attn.q_norm.register_forward_hook(mk("q")); h2 = attn.k_norm.register_forward_hook(mk("k"))
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
    finally:
        h0.remove(); h1.remove(); h2.remove()
    dq = float((cap["q"][0] - p["q"] / 1.0).abs().max()) if False else None
    # compare pre-RoPE captured q/k with our qpre/kpre (q_norm output is [B,T,Hq,D])
    q_hf_pre = cap["q"][0]  # [T,Hq,D] after q_norm before transpose/RoPE
    k_hf_pre = cap["k"][0]
    # our project applied rope; recompute pre-rope by inverse? simpler: compute pre-rope from h directly as in project before rope
    tc = w["tc"]; Hq, Hkv, D = w["Hq"], w["Hkv"], w["D"]
    x = w["embed"][torch.tensor(ids)].float() * float(w["hidden"] ** 0.5)
    h = rmsnorm(x, w["norm"], w["eps"], plus_one=False)
    dh = float((h - cap["norm0"][0]).abs().max()) if "norm0" in cap else None
    qpre = torch.nn.functional.linear(h, w["wq"].float().reshape(Hq * D, w["hidden"]), None).reshape(len(ids), Hq, D)
    kpre = torch.nn.functional.linear(h, w["wk"].float().reshape(Hkv * D, w["hidden"]), None).reshape(len(ids), Hkv, D)
    qpre = rmsnorm(qpre, w["qn"], w["eps"], plus_one=False)
    kpre = rmsnorm(kpre, w["kn"], w["eps"], plus_one=False)
    dqp = float((qpre - q_hf_pre).abs().max()); dkp = float((kpre - k_hf_pre).abs().max())
    # post-RoPE compare with our project q/k
    dq = float((p["q"] - apply_rope(q_hf_pre, cos, sin)).abs().max())
    dk = float((p["k"] - apply_rope(k_hf_pre, cos, sin)).abs().max())
    out["qwen3-0.6b"] = dict(norm0_max_abs=dh, pre_q_max_abs=dqp, pre_k_max_abs=dkp, rope_q_max_abs=dq, rope_k_max_abs=dk,
                             ok=bool(max(dqp, dkp, dq, dk) <= 1e-4))
    out["ok"] = bool(out["qwen2.5-3b"]["ok"] and out["qwen3-0.6b"]["ok"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(B7.MODELS))
    ap.add_argument("--regress", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    out_p = pathlib.Path(a.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    out = {"plan": "results/2026-12-22_mechanism/PLAN.md", "block": "7.1", "script": "scripts/mechanism_block7_predict.py",
           "texts_sha256": B7.TEXTS_SHA256, "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "models": {}}
    if a.regress:
        reg = regression(a.texts)
        out["regression"] = reg
        out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("[predict] regression", reg, flush=True)
        if not reg["ok"]:
            print("REGRESSION FAILED", flush=True)
            return 1
    for name in [x.strip() for x in a.models.split(",") if x.strip()]:
        print(f"[predict] {name} ...", flush=True)
        try:
            r = run_model(name, a.texts)
            out["models"][name] = r
            print(f"[predict] {name} done in {r['elapsed_s']}s pred={r['prediction']}", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            out["models"][name] = dict(status="not_run", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
            print(f"[predict] {name} FAILED: {e}", flush=True)
        out_p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
