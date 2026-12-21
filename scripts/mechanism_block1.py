#!/usr/bin/env python3
"""Block 1 of results/2026-12-22_mechanism/PLAN.md: cheap layer-0 check of all Qwen2.5 sizes and Qwen2-1.5B (CPU).

Only config/tokenizer and the layer-0 tensors (embed, input_layernorm, q_proj, k_proj and their biases) are fetched from the HF
safetensors shards over HTTP Range requests (scripts/mechanism_tensors.py). Metrics are computed on the 32 FLORES windows of
EN/UK/EL (T53/E13 A1): per KV head bias energy share, q4_0 reconstruction error without/with the engine FWHT, and the pooled
attention-score error q.(k_hat-k)/sqrt(D) relative to the spread of q.k/sqrt(D) across visible key positions. No weights are written.

    python scripts/mechanism_block1.py --texts <ggmlbridge_flores8_texts.json> --out results/2026-12-22_mechanism/block1/block1.json
"""
from __future__ import annotations

import argparse
import hashlib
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
import mechanism_tensors as MT  # noqa: E402
from tenzo.kv import ggml_quant as G  # noqa: E402
from tenzo.kv.data import read_ids  # noqa: E402

MODELS = [
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "qwen2.5"),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323", "qwen2.5"),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", "qwen2.5"),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", "qwen2.5"),
    ("qwen2.5-14b", "Qwen/Qwen2.5-14B", "97e1e76335b7017d8f67c08a19d103c0504298c9", "qwen2.5"),
    ("qwen2.5-32b", "Qwen/Qwen2.5-32B", "1818d35814b8319459f4bd55ed1ac8709630f003", "qwen2.5"),
    ("qwen2.5-72b", "Qwen/Qwen2.5-72B", "efba10c8e54e91e0d9570ab5f7b51a958474d4cb", "qwen2.5"),
    ("qwen2-1.5b", "Qwen/Qwen2-1.5B", "8a16abf2848eda07cc5253dec660bf1ce007ad7a", "qwen2"),
]
LANGS = ("en", "uk", "el")
QWEN25_IDS = {
    "en": "results/2026-11-24_agent2/H3/flores_qwen_en.ids",
    "uk": "results/2026-11-24_agent2/H3/flores_qwen_uk.ids",
    "el": "results/2026-12-19_ggmlbridge/ids/flores32_qwen_el.ids",
}
BOS_QWEN = 151643


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_ids_and_texts(texts_path: pathlib.Path, tokenizer_bytes: bytes | None, model_kind: str):
    texts = json.loads(texts_path.read_text(encoding="utf-8"))["windows"]
    meta = json.loads((ROOT / "results/2026-11-24_agent2/H3/flores_windows_meta.json").read_text())["windows"]
    assert len(texts) == len(meta) == 32
    for w, m in zip(texts, meta):
        assert int(w["wid"]) == int(m["wid"])
        for lg in ("en", "uk"):
            assert sha16(w[f"{lg}_text"]) == m[f"{lg}_sha256_16"], f"text hash mismatch window {w['wid']} {lg}"
    if model_kind == "qwen2.5":
        ids = {}
        for lg in LANGS:
            p = ROOT / QWEN25_IDS[lg]
            ids[lg] = read_ids(p)
            assert len(ids[lg]) == 32
        return ids, {lg: hashlib.sha256((ROOT / QWEN25_IDS[lg]).read_bytes()).hexdigest() for lg in LANGS}
    # Qwen2-1.5B: tokenize the same window texts with the Qwen2 tokenizer (BOS 151643 as in T53/Qwen convention)
    from tokenizers import Tokenizer
    tmp = pathlib.Path("/tmp/mech_qwen2_tokenizer.json")
    tmp.write_bytes(tokenizer_bytes)
    tok = Tokenizer.from_file(str(tmp))
    ids = {lg: [] for lg in LANGS}
    for w in texts:
        for lg in LANGS:
            ids[lg].append([BOS_QWEN] + list(tok.encode(w[f"{lg}_text"], add_special_tokens=False).ids))
    shas = {lg: hashlib.sha256(("\n".join(" ".join(map(str, s)) for s in ids[lg]) + "\n").encode()).hexdigest() for lg in LANGS}
    return ids, shas


def metrics_for_window(w: dict, D: int):
    k = w["k"]  # [T, Hkv, D] fp32
    q = w["q"]  # [T, Hq, D]
    rb = w["rb"]  # [T, Hkv, D]
    T, Hkv, _ = k.shape
    Hq = q.shape[1]
    n_rep = Hq // Hkv
    n = G.n_rot_k(D)
    out = {}
    # per KV head: energy fraction, q4 reconstruction error off/on
    e_bias = (rb.double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    e_k = (k.double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    q4 = G.ggml_q4_0
    err_off = ((q4(k) - k).double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    if n:
        kh = G.fwht(k, n)
        err_on = ((G.fwht(q4(kh), n) - k).double() ** 2).sum(dim=(0, 2)).cpu().numpy()
    else:
        err_on = err_off
    out["e_bias"], out["e_k"], out["err_off"], out["err_on"] = e_bias, e_k, err_off, err_on
    # attention-score error (centered over visible keys), per query head and rotation
    s = D ** -0.5
    att = {}
    for rot, khat in (("off", q4(k)), ("on", G.fwht(q4(G.fwht(k, n)), n) if n else q4(k))):
        dk = (khat - k).float()
        we2 = np.zeros((Hkv,), dtype=np.float64)
        ws2 = np.zeros((Hkv,), dtype=np.float64)
        for hq in range(Hq):
            kv = hq // n_rep
            qq = q[:, hq, :].float()
            sc = (qq @ k[:, kv, :].float().T) * s  # [T,T]
            es = (qq @ dk[:, kv, :].T) * s
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
            if T <= 2:
                continue
            mm = mask[2:]  # queries t=2..T-1 (at least 3 visible keys)
            cnt = mm.sum(-1, keepdim=True).float()
            scm = (sc[2:] * mm).sum(-1, keepdim=True) / cnt
            esm = (es[2:] * mm).sum(-1, keepdim=True) / cnt
            sc_c = torch.where(mm, sc[2:] - scm, torch.zeros_like(sc[2:]))
            es_c = torch.where(mm, es[2:] - esm, torch.zeros_like(es[2:]))
            ws2[kv] += float((sc_c.double() ** 2).sum())
            we2[kv] += float((es_c.double() ** 2).sum())
        att[rot] = dict(we2=we2, ws2=ws2)
    out["att"] = att
    return out


def run_model(name, repo, rev, kind, texts_path, tokenizer_bytes):
    t0 = time.time()
    w = MT.layer0_weights(repo, rev)
    D = w["D"]
    if kind == "qwen2.5":
        ids, id_sha = load_ids_and_texts(texts_path, None, kind)
    else:
        ids, id_sha = load_ids_and_texts(texts_path, tokenizer_bytes, kind)
    proj = {lg: MT.layer0_projection(w, ids[lg]) for lg in LANGS}
    # delete big embedding early
    w.pop("embed", None)
    Hkv, Hq = w["Hkv"], w["Hq"]
    res = dict(model=name, repo=repo, revision=rev, model_type=w["model_type"], layers=int(w["config"].get("num_hidden_layers", -1)),
               heads=Hq, kv_heads=Hkv, head_dim=D, hidden=w["hidden"], eps=w["eps"], rope_theta=w["rope_theta"],
               n_rot_k=G.n_rot_k(D), ids_sha256=id_sha, tensor_names=w["tensor_names"], tensor_sha256=w["tensor_sha256"],
               bytes_fetched=w["bytes_fetched"], has_bias_k="bk" in w["tensor_names"], has_bias_q="bq" in w["tensor_names"])
    bk = w["bk"].float().reshape(Hkv, D)
    res["bk_rms_global"] = float(torch.sqrt((bk ** 2).mean()))
    res["bk_max_abs_global"] = float(bk.abs().max())
    lang_out = {}
    for lg in LANGS:
        ws = proj[lg]
        heads = [dict(e_bias=0.0, e_k=0.0, err_off=0.0, err_on=0.0, att_off_e2=0.0, att_off_s2=0.0,
                      att_on_e2=0.0, att_on_s2=0.0) for _ in range(Hkv)]
        win_att_on_e2, win_att_on_s2 = [], []
        win_att_off_e2, win_att_off_s2 = [], []
        for wi in ws:
            m = metrics_for_window(wi, D)
            for h in range(Hkv):
                hh = heads[h]
                hh["e_bias"] += float(m["e_bias"][h]); hh["e_k"] += float(m["e_k"][h])
                hh["err_off"] += float(m["err_off"][h]); hh["err_on"] += float(m["err_on"][h])
                hh["att_off_e2"] += float(m["att"]["off"]["we2"][h]); hh["att_off_s2"] += float(m["att"]["off"]["ws2"][h])
                hh["att_on_e2"] += float(m["att"]["on"]["we2"][h]); hh["att_on_s2"] += float(m["att"]["on"]["ws2"][h])
            win_att_on_e2.append(float(m["att"]["on"]["we2"].sum())); win_att_on_s2.append(float(m["att"]["on"]["ws2"].sum()))
            win_att_off_e2.append(float(m["att"]["off"]["we2"].sum())); win_att_off_s2.append(float(m["att"]["off"]["ws2"].sum()))
        per_head = []
        for h in range(Hkv):
            hh = heads[h]
            per_head.append(dict(head=h,
                                 bias_energy_fraction=hh["e_bias"] / hh["e_k"] if hh["e_k"] > 0 else None,
                                 q4_rel_err_off=hh["err_off"] / hh["e_k"] if hh["e_k"] > 0 else None,
                                 q4_rel_err_on=hh["err_on"] / hh["e_k"] if hh["e_k"] > 0 else None,
                                 att_ratio_off=math.sqrt(hh["att_off_e2"] / hh["att_off_s2"]) if hh["att_off_s2"] > 0 else None,
                                 att_ratio_on=math.sqrt(hh["att_on_e2"] / hh["att_on_s2"]) if hh["att_on_s2"] > 0 else None))
        sum_e_k = sum(h["e_k"] for h in heads)
        sum_e_bias = sum(h["e_bias"] for h in heads)
        sum_err_off = sum(h["err_off"] for h in heads)
        sum_err_on = sum(h["err_on"] for h in heads)
        att_on = math.sqrt(sum(win_att_on_e2) / sum(win_att_on_s2)) if sum(win_att_on_s2) > 0 else None
        att_off = math.sqrt(sum(win_att_off_e2) / sum(win_att_off_s2)) if sum(win_att_off_s2) > 0 else None
        lang_out[lg] = dict(
            n_windows=len(ws), n_tokens=int(sum(x["T"] for x in ws)),
            bias_energy_fraction=sum_e_bias / sum_e_k if sum_e_k > 0 else None,
            q4_rel_err_off=sum_err_off / sum_e_k if sum_e_k > 0 else None,
            q4_rel_err_on=sum_err_on / sum_e_k if sum_e_k > 0 else None,
            att_ratio_off=att_off, att_ratio_on=att_on,
            window_att_on_e2=win_att_on_e2, window_att_on_s2=win_att_on_s2,
            window_att_off_e2=win_att_off_e2, window_att_off_s2=win_att_off_s2,
            per_head=per_head,
        )
    res["langs"] = lang_out
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    out = {"plan": "results/2026-12-22_mechanism/PLAN.md", "script": "scripts/mechanism_block1.py",
           "time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "models": {}}
    tok_qwen2 = MT.fetch_tokenizer_bytes("Qwen/Qwen2-1.5B", "8a16abf2848eda07cc5253dec660bf1ce007ad7a")
    for name, repo, rev, kind in MODELS:
        try:
            print(f"[block1] {name} ...", flush=True)
            r = run_model(name, repo, rev, kind, pathlib.Path(a.texts), tok_qwen2)
            out["models"][name] = r
            print(f"[block1] {name} done in {r['elapsed_s']}s", flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            out["models"][name] = dict(status="not_run", repo=repo, revision=rev, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
            print(f"[block1] {name} FAILED: {e}", flush=True)
        p = pathlib.Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
