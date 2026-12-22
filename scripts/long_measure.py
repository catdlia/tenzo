#!/usr/bin/env python3
"""KL of a quantized KV cache on one scored block behind contexts of different length (results/2026-12-22_long/PLAN.md, part 1).

    python scripts/long_measure.py --model llama-3.2-3b --ntrex /tmp/ntrex --out OUT                # 24 windows, 5 languages, all arms
    python scripts/long_measure.py --model qwen3-0.6b --device cpu --windows 1 --langs eng,ukr --out OUT    # smoke

Same quantizers, regime and KL as scripts/bits_measure.py; what differs is the memory: attention runs through scaled_dot_product_attention on the already
quantized K and V (no T x T matrix) and logits are made for the scored block only. OUT/<model>/<lang>_<window>.npz is written after every window, so a killed
session continues where it stopped; --collect sums them into blocks.csv (for git).
"""
import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]
import bits_measure as bm  # noqa: E402
import long_windows as lw  # noqa: E402
from tenzo.kv import attention as att  # noqa: E402

SCHEMES = ("u8", "u16", "u32", "u64", "q4_0")
ARMS = tuple(f"A{c}" for c in lw.LENGTHS) + ("F4096", "P4096")
LANGS = ("eng", "ukr", "pol", "ces", "deu")


def linear_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, sliding_window=None, **kw):
    """attention.attention_forward for plain hooks, with memory linear in the length. The mask is None (causal) or a boolean / additive one (sliding layers)."""
    assert not dropout and softcap is None
    state = getattr(module, "_tenzo_kv", None)
    k, v = key, value
    if state is not None and state.hook is not None:
        assert query.shape[2] == key.shape[2]
        k, v = state.hook(key.float(), value.float(), module.layer_idx)
        k, v = k.to(query.dtype), v.to(query.dtype)
    n = module.num_key_value_groups
    k, v = att.repeat_kv(k, n), att.repeat_kv(v, n)
    if attention_mask is not None:
        attention_mask = attention_mask[..., :k.shape[-2]]
    o = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=attention_mask, is_causal=attention_mask is None and query.shape[2] > 1,
                                                         scale=module.head_dim ** -0.5 if scaling is None else scaling)
    return o.transpose(1, 2).contiguous(), None


COMPARE = None      # a list: linear_attention also runs the old matrix code on the same quantized K, V and appends the relative difference of every layer


def both(module, query, key, value, attention_mask, **kw):
    """Gate G-L1 (amendment L-A3): old and new attention code on identical inputs of a layer, largest relative difference over the rows."""
    state = module._tenzo_kv
    k, v = state.hook(key.float(), value.float(), module.layer_idx)
    hook, state.hook = state.hook, None
    new = linear_attention(module, query, k.to(query.dtype), v.to(query.dtype), attention_mask, **kw)[0]
    T, inf = query.shape[2], torch.finfo(query.dtype).min
    keep = torch.ones(T, T, dtype=torch.bool, device=query.device).tril()[None, None] if attention_mask is None else attention_mask
    old = att.attention_forward(module, query, k.to(query.dtype), v.to(query.dtype), torch.zeros(keep.shape, dtype=query.dtype, device=query.device).masked_fill(~keep, inf), **kw)[0]
    state.hook = hook
    COMPARE.append(float(((new - old).double().pow(2).sum((1, 2)) / old.double().pow(2).sum((1, 2))).sqrt().max()))
    return new, None


def use(linear):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, sdpa_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS.register(att.ATTN_NAME, linear_attention if linear else att.attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(att.ATTN_NAME, sdpa_mask if linear else eager_mask)


class Long(bm.Meter):
    def block(self, ids, shift, nb, rows, hook, h0=None):
        """Arrays over the nb scored tokens: kl, lp, top1 [scheme, nb]; lp_fp, ent, p2 [nb]. Row 0 is fp unless its hidden states h0 come from an earlier batch."""
        r = self.r
        hook.reset()
        r.state.hook, r.state.masks = hook, None
        T = len(ids)
        inp = torch.tensor([ids] * len(rows), device=r.device)
        pos = torch.arange(shift, shift + T, device=r.device)[None].expand(len(rows), T)
        h = r.inner(input_ids=inp, position_ids=pos, use_cache=False).last_hidden_state[:, T - nb - 1:T - 1].float()
        if h0 is not None:
            h, rows = torch.cat([h0[None], h]), ["fp"] + rows
        tgt = inp[0, T - nb:, None]
        out = {k: torch.zeros(len(rows) - 1, nb, dtype=torch.float64) for k in ("kl", "lp", "top1")}
        f = {k: torch.zeros(nb, dtype=torch.float64) for k in ("lp_fp", "ent", "p2")}
        for a in range(0, nb, self.chunk):
            s = slice(a, min(nb, a + self.chunk))
            lp0 = torch.log_softmax(self.logits(h[0, s]), -1)
            p0 = lp0.exp()
            f["lp_fp"][s], f["ent"][s], f["p2"][s] = lp0.gather(1, tgt[s])[:, 0].cpu(), -(p0 * lp0).sum(-1).cpu(), (p0 * p0).sum(-1).cpu()
            for j in range(1, len(rows)):
                lp = torch.log_softmax(self.logits(h[j, s]), -1)
                out["kl"][j - 1, s] = (p0 * (lp0 - lp)).sum(-1).cpu()
                out["lp"][j - 1, s] = lp.gather(1, tgt[s])[:, 0].cpu()
                out["top1"][j - 1, s] = (lp.argmax(-1) != lp0.argmax(-1)).double().cpu()
        self.lp0_last = h[0]
        return {k: v.numpy() for k, v in {**out, **f}.items()}


CAPS = {}           # {length: batch size that fitted}: a long context lowers the batch only for contexts at least as long


def measure(m, ids, shift, nb, names, full, size):
    """All schemes `names`; the fp row runs once, in the first batch."""
    T, parts, i, h0 = len(ids), [], 0, None
    size = min([size] + [v for k, v in CAPS.items() if k <= T])
    while i < len(names):
        rows = [full.get(x, x) for x in names[i:i + size]]
        try:
            parts.append(m.block(ids, shift, nb, ["fp"] + rows, bm.MainHook(["fp"] + rows, m.r.device)) if h0 is None else
                         m.block(ids, shift, nb, rows, bm.MainHook(rows, m.r.device), h0))
            h0 = m.lp0_last.clone()
            i += size
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = CAPS[T] = max(1, size - 1)
            torch.cuda.empty_cache()
    if m.r.device.type == "cuda" and T > 6000:
        torch.cuda.empty_cache()
    return {k: np.concatenate([p[k] for p in parts]) if k in ("kl", "lp", "top1") else parts[0][k] for k in parts[0]}, size


def tf32(on):
    """TF32 products (amendment L-A4). The weights hold bf16 values, which TF32 represents exactly; only the activations entering a product are rounded."""
    torch.backends.cuda.matmul.allow_tf32 = on


def gates(m, arms, nb, full):
    """G-L1 (old attention code and HF eager on A256), G-L2 (shifted positions, fp), G-L5 (noq on A4096)."""
    ids, _ = arms["A256"]
    g = {}
    tf32(False)              # the comparisons with the old code and with HF eager are in full fp32
    new, _ = measure(m, ids, 0, nb, ["u16", "q4_0"], full, 2)
    h_new = m.lp0_last
    use(False)
    m.r.model.set_attn_implementation(att.ATTN_NAME)
    rows = ["fp", "u16", full["q4_0"]]
    old = m.window(ids, rows, bm.MainHook(rows, m.r.device))
    _, g["eager_mean_kl"] = m.eager_check(ids)
    use(True)
    m.r.model.set_attn_implementation(att.ATTN_NAME)
    g["rel_u16"], g["rel_q4_0"] = (float(new["kl"][j].sum() / old["kl"][j, -nb:].sum() - 1) for j in (0, 1))

    def kl(a, b):
        t = 0.0
        for i in range(0, nb, m.chunk):
            la, lb = (torch.log_softmax(m.logits(x[i:i + m.chunk]), -1) for x in (a, b))
            t += float((la.exp() * (la - lb)).sum())
        return t / nb

    global COMPARE
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    COMPARE = []
    ALL_ATTENTION_FUNCTIONS.register(att.ATTN_NAME, both)
    measure(m, ids, 0, nb, ["u16", "q4_0"], full, 2)
    ALL_ATTENTION_FUNCTIONS.register(att.ATTN_NAME, linear_attention)
    g["layers_compared"], g["layer_rel_max"], COMPARE = len(COMPARE), max(COMPARE), None
    reps, emb = [], m.r.model.get_input_embeddings()          # numerical replicates: a relative 1e-7 noise on the embeddings
    for seed in range(1, 9):
        gen = torch.Generator().manual_seed(seed)
        hh = emb.register_forward_hook(lambda mod, i, o: o * (1 + 1e-7 * torch.randn(o.shape[1:], generator=gen).to(o.device)))
        x, _ = measure(m, ids, 0, nb, ["u16", "q4_0"], full, 2)
        hh.remove()
        reps.append([float(x["kl"][j].sum() / new["kl"][j].sum() - 1) for j in (0, 1)])
    g["replicates_rel"], g["replicate_sd"] = reps, [float(np.std([x[j] for x in reps] + [0.0], ddof=1)) for j in (0, 1)]
    tf32(m.use_tf32)         # from here on: the arithmetic of the measurement
    m.block(ids, 0, nb, ["fp"], bm.MainHook(["fp"], m.r.device))
    h_run = m.lp0_last
    g["kl_fp32_vs_run"] = kl(h_new, h_run)
    m.block(ids, arms["P4096"][1], nb, ["fp"], bm.MainHook(["fp"], m.r.device))
    g["kl_fp_shifted"] = kl(h_run, m.lp0_last)
    u32a, _ = measure(m, ids, 0, nb, ["u32"], full, 1)
    g["shift_over_u32"], g["tf32_over_u32"] = g["kl_fp_shifted"] / float(u32a["kl"].mean()), g["kl_fp32_vs_run"] / float(u32a["kl"].mean())
    r, _ = measure(m, *arms["A4096"], nb, ["u32", "noq"], full, 2)
    g["noq_over_u32"] = float(r["kl"][1].sum() / r["kl"][0].sum())
    g["ok"] = bool(g["layer_rel_max"] <= 1e-5 and g["layers_compared"] == m.r.config.get_text_config().num_hidden_layers
                   and all(abs(g[k]) <= max(0.01, 4 * g["replicate_sd"][j]) for j, k in enumerate(("rel_u16", "rel_q4_0"))) and abs(g["eager_mean_kl"]) <= 1e-8
                   and abs(g["shift_over_u32"]) <= 0.01 and abs(g["tf32_over_u32"]) <= 0.01 and g["noq_over_u32"] <= 0.01)
    return g


def collect(out):
    rows = [["model", "lang", "window", "arm", "scheme", "n", "context_tokens", "kl_sum", "lp_q_sum", "top1_changes", "lp_fp_sum", "ent_sum", "p2_sum"]]
    for p in sorted(out.glob("*_[0-9][0-9].npz")):
        lang, w = p.stem.split("_")
        z = np.load(p)
        for a in ARMS:
            for j, s in enumerate(SCHEMES):
                rows.append([out.name, lang, int(w), a, s, z[f"{a}.kl"].shape[1], int(z[f"{a}.context"])] + [f"{x:.10g}" for x in (
                    z[f"{a}.kl"][j].sum(), z[f"{a}.lp"][j].sum(), z[f"{a}.top1"][j].sum(), z[f"{a}.lp_fp"].sum(), z[f"{a}.ent"].sum(), z[f"{a}.p2"].sum())])
    with open(out / "blocks.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return len(rows) - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ntrex", default="/tmp/ntrex", help="downloaded from the NTREX repository when absent, checked by sha256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--windows", default="0:24", help="first:last+1 in the order of windows.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--regime", default="legacy32")
    ap.add_argument("--rows", type=int, default=5, help="schemes per batch next to the fp row; halved after an out-of-memory error")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gate-windows", type=int, default=2)
    ap.add_argument("--no-tf32", dest="tf32", action="store_false", help="full fp32 products (twice as slow)")
    ap.add_argument("--gpu-gb", type=float, default=0, help="limit of this process on a shared card; batches are halved when it is reached")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    import hashlib

    repo, rev, group, family, _ = bm.MODELS[a.model]
    out = pathlib.Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lines, doc = lw.load(a.ntrex, download=True)
    tp = hf_hub_download(repo, "tokenizer.json", revision=rev)
    im = json.loads(lw.META.read_text())[group]
    same = hashlib.sha256(pathlib.Path(tp).read_bytes()).hexdigest() == im["tokenizer_json_sha256"]
    W = json.loads(lw.WIN.read_text())["windows"]
    langs, arms_wanted = a.langs.split(","), a.arms.split(",")
    built = {}
    for lang in langs:
        P = lw.Pieces(Tokenizer.from_file(tp), lines[lang], doc)
        built[lang] = [lw.build(P, w, im["bos"]) for w in W]
        assert hashlib.sha256("".join(lw.digest(x[0]) for x in built[lang]).encode()).hexdigest() == im["langs"][lang]["sha256"], f"ids differ: {lang}"   # G-L3
    use(True)
    if a.gpu_gb:
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    # weights go straight to the card: a 4B model does not have to fit the RAM of a small machine
    r = bm.HFRunner(repo, a.device, a.regime, a.threads or None, device_map={"": 0} if a.device == "cuda" else None, revision=rev)
    use(True)                      # the runner registers the matrix version when it attaches
    r.model.set_attn_implementation(att.ATTN_NAME)
    longest = max(len(x[0][k][0]) for v in built.values() for x in v for k in arms_wanted)
    assert longest <= r.config.get_text_config().max_position_embeddings, longest
    norm = ":norm" if r.config.get_text_config().model_type in bm.NORM_ROPE else ""
    full = {"q4_0": f"ggml:q4_0:q4_0:hada{norm}"}
    m = Long(r, a.chunk)
    m.use_tf32 = a.tf32 and a.device == "cuda"
    if m.use_tf32:
        linear = [x for x in r.inner.modules() if isinstance(x, torch.nn.Linear)]
        assert all(x.weight.dtype == torch.bfloat16 for x in linear), "TF32 is exact only for bf16 weights"
    mp = out / "meta.json"
    meta = json.loads(mp.read_text()) if mp.exists() else dict(model=a.model, repo=repo, revision=rev, family=family, ids_group=group, gates={}, seconds={})
    meta.update(info={**r.info(), "model": repo}, tokenizer_json_same_file=same, tf32=m.use_tf32)

    def save():
        bm.atomic(mp, lambda f: f.write((json.dumps(meta, indent=1) + "\n").encode()))

    lo, hi = map(int, a.windows.split(":")) if ":" in a.windows else (0, int(a.windows))
    size = a.rows
    tf32(m.use_tf32)
    with torch.no_grad():
        for lang in [x for x in langs if x in ("eng", "ukr")]:
            for wi in range(lo, min(hi, a.gate_windows)):
                key = f"{lang}_{wi:02d}"
                if key not in meta["gates"]:
                    meta["gates"][key] = gates(m, *built[lang][wi], full)
                    save()
                    print(f"[{time.time() - t0:6.0f}s] gate {key} {meta['gates'][key]}", flush=True)
                    if a.device == "cuda":
                        torch.cuda.empty_cache()
                if not meta["gates"][key]["ok"]:
                    sys.exit(f"GATE FAILED {key}: {meta['gates'][key]}")
        for wi in range(lo, hi):
            for lang in langs:
                key = f"{lang}_{wi:02d}"
                if (out / f"{key}.npz").exists():
                    continue
                arms, nb = built[lang][wi]
                t, z = time.time(), {}
                for arm in arms_wanted:
                    ids, shift = arms[arm]
                    res, used = measure(m, ids, shift, nb, list(SCHEMES), full, size)
                    z.update({f"{arm}.{k}": v.astype(np.float64 if k in ("kl", "lp", "lp_fp") else np.float32) for k, v in res.items()})
                    z[f"{arm}.context"] = np.array(len(ids) - nb)
                if a.device == "cuda":
                    torch.cuda.synchronize()
                bm.atomic(out / f"{key}.npz", lambda f: np.savez_compressed(f, **z))
                n = sum(len(arms[x][0]) for x in arms_wanted) * (len(SCHEMES) + 1)
                meta["seconds"][key] = round(time.time() - t, 1)
                if a.device == "cuda":
                    meta["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                save()
                print(f"[{time.time() - t0:6.0f}s] {key} {meta['seconds'][key]}s {n / (time.time() - t):.0f} tok/s rows {used} peak {meta.get('peak_gb')} u16/tok " +
                      " ".join(f"{x}:{z[x + '.kl'][1].mean():.2e}" for x in arms_wanted), flush=True)
    if set(arms_wanted) == set(ARMS):
        print("rows", collect(out))
    print("ALL DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
