#!/usr/bin/env python3
"""KL(p_fp || p_q) of a fake-quantized KV cache per token, on parallel windows (results/2026-12-22_bits/PLAN.md).

    python scripts/bits_measure.py --model gemma-2-9b-it --device cuda --out OUT                 # FLORES grid, 8 languages, then L* and NTREX
    python scripts/bits_measure.py --model olmo-2-1b --device cpu --langs eng,ukr,deu --stage flores --regime fp32 --out OUT

One file per (model, corpus, language): OUT/<model>.<regime>/<corpus>_<lang>.npz (per token, keep out of git) and .csv (sums per window, for git). A finished pair is
skipped on restart, files are written under a temporary name and renamed. Needs the tenzo repository (python/tenzo/kv) and results/2026-12-22_bits/ids.

All schemes of a window run as rows of one batch: row 0 is fp, every other row is one scheme; the hook sees the whole batch, so each row keeps its own hidden
states. KIVI needs two versions of the keys per query (complete / incomplete token group) and runs in its own batch with its own fp row.
"""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv import ggml_quant, schemes  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

IDS = ROOT / "results/2026-12-22_bits/ids"
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
LEVELS = (3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256)
NTREX_LEVELS = (8, 11, 16, 23, 32)
DIRECTION = (("revces", ("ces",)), ("revdeu", ("deu",)), ("revtur", ("tur",)), ("fwd18", ("ces", "deu", "tur")), ("revpol", ("pol",)), ("revukr", ("ukr",)))      # amendment D-A11, bits_make_wmtrev.py
G = 32
ROT_SEED = 0     # --rot-seed: signs of the randomized Hadamard rotation of u<L> and noq


ROT_PRE = 0      # --rot-pre: seed of diag(signs) * H, signs BEFORE the Hadamard matrix. In schemes.hadamard they stand after it, so other seeds
                 # only flip the sign of already mixed channels and their quantization errors stay correlated


def rotation(x):
    if ROT_PRE:
        h = schemes.hadamard(0, x.shape[-1]) * schemes.hadamard(0, x.shape[-1])[:1].sign()   # H without its signs
        s = torch.randint(0, 2, (x.shape[-1],), generator=torch.Generator().manual_seed(ROT_PRE)).float() * 2 - 1
        return (h * s[:, None]).to(x)
    return schemes.hadamard_like(x) if ROT_SEED == 0 else schemes.hadamard(ROT_SEED, x.shape[-1]).to(x)


# name: (repo, revision, ids group, family, in the pool of B1)
MODELS = {
    "olmo-2-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", "olmo2", "OLMo-2", 1),
    "eurollm-1.7b": ("utter-project/EuroLLM-1.7B", "539c08ef31de5392f8795c36ac2251f1386c8b1d", "eurollm", "EuroLLM", 1),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", "qwen_nobos", "Qwen3", 1),
    "llama-3.2-3b": ("unsloth/Llama-3.2-3B", "d4446454d87d51aa42e1fb174f25acc5f8762331", "llama3", "Llama-3", 1),
    "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B-Base", "d78a42f79198603e614095753484a04c10c2b940", "smollm3", "SmolLM3", 1),
    "gemma-3-4b-pt": ("unsloth/gemma-3-4b-pt", "52aba93981c6ad7712b030eb6dd496ece1d279d6", "gemma3", "Gemma-3", 1),
    "gemma-2-9b-it": ("unsloth/gemma-2-9b-it", "fc7d4737cda11c3a19af2b722319e846670b4d89", "gemma2", "Gemma-2", 1),
    "mamaylm-9b": ("INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1", "c6f0a6d999c433b2a2d727e95c288255c157c303", "gemma2", "Gemma-2", 1),
    "bggpt-9b": ("INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0", "ce97d72567883ef36a5c3effcfa6b17b5840c6e5", "gemma2", "Gemma-2", 1),
    "qwen3-8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", "qwen_nobos", "Qwen3", 1),
    "llama-3.1-8b": ("unsloth/Meta-Llama-3.1-8B", "e9a141a2091ea561b96483212645a2a05e6f99fc", "llama3", "Llama-3", 1),
    "eurollm-9b-it": ("adamo1139/EuroLLM-9B-Instruct-ungated", "0143ff1d1114705534f5494d319c20ad39e2b871", "eurollm9", "EuroLLM", 1),
    "gemma-3-12b-pt": ("unsloth/gemma-3-12b-pt", "54ba4a26535408ddf5747cb9f7a5c16816659564", "gemma3", "Gemma-3", 1),
    "qwen3-14b": ("Qwen/Qwen3-14B-Base", "0b0bd3732e2c374d483664439ea334928b65f304", "qwen_nobos", "Qwen3", 1),
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "qwen", "Qwen2.5", 0),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323", "qwen", "Qwen2.5", 0),
    # second study: results/2026-12-22_support/PLAN.md (pool 0: never in B1-B7)
    "granite-3.3-2b": ("ibm-granite/granite-3.3-2b-base", "c15dc681f4b2aeb4e576cdaae5434edfc17ed14d", "granite", "Granite", 0),
    "llama-3.2-1b": ("unsloth/Llama-3.2-1B", "9535bd9b1d1dea6acafbdc4813b728796aeb28da", "llama3", "Llama-3", 0),
    "phi-4-mini": ("microsoft/Phi-4-mini-instruct", "cfbefacb99257ffa30c83adab238a50856ac3083", "phi4mini", "Phi", 0),
    "salamandra-2b": ("BSC-LT/salamandra-2b", "f3a6092c93948fea08ab618388d7b78c40ad63df", "salamandra", "Salamandra", 0),
    "falcon3-3b": ("tiiuae/Falcon3-3B-Base", "092c29e3114ff551bd06b93b85424cdb525d227c", "falcon3", "Falcon3", 0),
    "gemma-3-4b-it": ("unsloth/gemma-3-4b-it", "bf46152c47f5dd20b896357cb51abc4c03b8ee8c", "gemma3", "Gemma-3", 0),
    "mamaylm-4b": ("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "d412311be458242624cf1206c0679fa2fd0defdb", "gemma3", "Gemma-3", 0),
    "gemma-2-2b-it": ("unsloth/gemma-2-2b-it", "457f2e15bf550c227ce6ad86e2ec108d3e42c106", "gemma2", "Gemma-2", 0),
    "bggpt-2.6b": ("INSAIT-Institute/BgGPT-Gemma-2-2.6B-IT-v1.0", "ce5ffcc870170903a38c7819506b4c72725ad39c", "gemma2", "Gemma-2", 0),
    "bggpt-4b": ("INSAIT-Institute/BgGPT-Gemma-3-4B-IT", "7a911c47ed3dd37ad923c5286cf0bfe6a3eea6f2", "gemma3", "Gemma-3", 0),
    "tinyllama-1.1b": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "59f6f375b26bde864a6ca194a9a3044570490064", "llama2", "TinyLlama", 0),
    "qra-1b": ("OPI-PG/Qra-1b", "a273489ac073c443d5d9e51b0435c3dd7ffcf55c", "llama2", "TinyLlama", 0),
    "granite-3.3-8b": ("ibm-granite/granite-3.3-8b-base", "cfb7adb44a974653cbb2ff883653971c54dba578", "granite", "Granite", 0),
    "teuken-7b": ("openGPT-X/Teuken-7B-base-v0.6", "d1c92bd5fcb00cfe1f87ba3354908a801fe2b291", "teuken", "Teuken", 0),
    "krikri-8b": ("ilsp/Llama-Krikri-8B-Base", "0383614fccad6679644b03319b3841d927a0db3f", "krikri", "Llama-3", 0),
    "pllum-8b": ("CYFRAGOVPL/Llama-PLLuM-8B-base", "5f6d2690f0011813f7b5ac445057dac0fb13fcfc", "llama3", "Llama-3", 0),
    "mistral-7b": ("mistralai/Mistral-7B-v0.1", "27d67f1b5f57dc0953326b2601d68371d40ea8da", "mistral", "Mistral", 0),
    "bielik-7b": ("speakleash/Bielik-7B-v0.1", "ac6440afc74b8184953716e909563efd987607c8", "mistral", "Mistral", 0),
    "leolm-7b": ("LeoLM/leo-mistral-hessianai-7b", "1912201933c0def04742efb5760ddc490474a503", "mistral", "Mistral", 0),
    # amendment D-A13. The weights of the mirror have the sha256 of meta-llama/Llama-2-7b-hf; LeoLM on Llama-2 has rope_scaling linear 2.0, applied by transformers from its config
    "llama-2-7b": ("NousResearch/Llama-2-7b-hf", "8efe6c9b93655b934e27bd9981e3ec13e55aee9d", "llama2", "Llama-2", 0),
    "qra-7b": ("OPI-PG/Qra-7b", "638ecc88465b01129541b97df38a6467c256d963", "llama2", "Llama-2", 0),
    "leolm-llama2-7b": ("LeoLM/leo-hessianai-7b", "88c5ac07006ea8f1b5d10aa4f03f0d624dd27e56", "llama2", "Llama-2", 0),
    "occiglot-7b": ("occiglot/occiglot-7b-de-en", "38ade6647746e49e5ac9c1075dda757f19bdb5f0", "mistral", "Mistral", 0),   # amendment D-A14: a second German adaptation, by another group
    "bggpt-7b": ("INSAIT-Institute/BgGPT-7B-Instruct-v0.2", "27d7711b0afb0aa2d5edb6a0b5780aff371b662a", "mistral_bg", "Mistral", 0),
    "meltemi-7b": ("ilsp/Meltemi-7B-v1.5", "5995431a43ac3a9ddbeed156167505032eaa52bc", "meltemi", "Mistral", 0),
    # architecture checks only (gate G7), never in a result
    "gemma-2-2b": ("unsloth/gemma-2-2b", "25319945f7fd83b8b903e12081777b7eef2ba993", "gemma2", "check", 0),
    "gemma-3-1b-pt": ("unsloth/gemma-3-1b-pt", "34a98bf3eaecc08c699516f625eb5e56e4c5d99d", "gemma3", "check", 0),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "qwen_nobos", "check", 0),
}
NORM_ROPE = ("llama", "smollm3", "granite", "mistral")  # architectures whose llama.cpp cache has the permuted channel order (LlamaModel converter)


# ---------------------------------------------------------------- delta (shared with bits_analyze.py)
def b_at(target, bits, logkl):
    """Bits at which the curve log KL(b) crosses log `target` (largest crossing, linear interpolation); (b, extrapolated).
    Arrays: target [...], logkl [..., n_levels]; bits ascending."""
    t = np.log(np.asarray(target, float))[..., None]
    y = np.asarray(logkl, float)
    b = np.asarray(bits, float)
    n = len(b)
    above = y > t                                             # above the target: too few bits
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)                               # segment i..i+1; the end segments are also used for extrapolation
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    out = b[i] + (t[..., 0] - y0) * (b[i + 1] - b[i]) / (y1 - y0)
    return out, (last < 0) | (last > n - 2)


# ---------------------------------------------------------------- quantizers on a batch of rows
uniform_levels = schemes.uniform_levels


def rel_err(xh, x):
    """||xh - x||^2 / ||x||^2 per (row, token) over heads and channels: [R, H, T, D] -> [R, T]."""
    return ((xh - x).double().pow(2).sum((1, 3)) / x.double().pow(2).sum((1, 3)).clamp(min=1e-30))


class MainHook:
    """rows: 'fp' | 'noq' | 'u<L>' | 'ggml:...' -> K_hat, V_hat."""

    def __init__(self, rows, device):
        self.rows, self.home = rows, device    # home: where the sums live when the model is split over two cards
        self.u = [i for i, r in enumerate(rows) if r[0] == "u"]
        self.n = torch.tensor([int(rows[i][1:]) - 1 for i in self.u], dtype=torch.float32, device=device).view(-1, 1, 1, 1, 1)
        self.noq = [i for i, r in enumerate(rows) if r == "noq"]
        self.named = {i: schemes.make_hook(r)[0] for i, r in enumerate(rows) if r.startswith("ggml:")}
        self.reset()

    def reset(self):
        self.ek = self.ev = 0.0
        self.calls = 0

    def _u(self, x):
        R = rotation(x)
        y = x @ R
        shp = y.shape
        q = uniform_levels(y.reshape(*shp[:-1], shp[-1] // G, G), self.n.to(y.device)).reshape(shp)
        return q @ R.T

    def __call__(self, k, v, layer):
        kh, vh = k.clone(), v.clone()
        if self.u:
            kh[self.u], vh[self.u] = self._u(k[self.u]), self._u(v[self.u])
        for i in self.noq:
            R = rotation(k)
            kh[i], vh[i] = (k[i] @ R) @ R.T, (v[i] @ R) @ R.T
        for i, h in self.named.items():
            kh[i:i + 1], vh[i:i + 1] = h(k[i:i + 1], v[i:i + 1], layer)
        self.ek, self.ev, self.calls = rel_err(kh, k).to(self.home) + self.ek, rel_err(vh, v).to(self.home) + self.ev, self.calls + 1
        return kh, vh


class KiviHook(MainHook):
    """rows: 'fp' | 'kivi<bits>'. K per channel over complete groups of 32 tokens, V per token over the head; a group is served unquantized until the query
    sees its last token (alt tensors = the raw K and V), so no range contains a future token."""

    def __init__(self, rows, device):
        self.rows, self.home = rows, device
        self.q = [i for i, r in enumerate(rows) if r != "fp"]
        self.n = torch.tensor([2 ** int(rows[i][4:]) - 1 for i in self.q], dtype=torch.float32, device=device).view(-1, 1, 1, 1, 1)
        self.reset()

    def __call__(self, k, v, layer):
        kh, vh = k.clone(), v.clone()
        kh[self.q] = schemes.per_channel_token_groups(lambda y: uniform_levels(y, self.n.to(y.device)), k[self.q], G)
        vh[self.q] = uniform_levels(v[self.q], self.n[..., 0].to(v.device))
        full = (k.shape[2] // G) * G
        vh[:, :, full:] = v[:, :, full:]
        self.ek, self.ev, self.calls = rel_err(kh, k).to(self.home) + self.ek, rel_err(vh, v).to(self.home) + self.ev, self.calls + 1
        return {"k": kh, "v": vh, "k_alt": k, "v_alt": v, "alt_mask": schemes.incomplete_group_mask(k.shape[2], G, device=k.device)}


# ---------------------------------------------------------------- measurement
ISO = [0.0004 * 4 ** i for i in range(5)]      # ||noise||^2 / ||h||^2: one bit apart
ROW_KEYS = ("kl", "lp", "top1", "dh_rel", "var", "ek", "ev", "correct", "correct_to_incorrect", "incorrect_to_correct")
FP_KEYS = ("lp_fp", "ent", "gap", "p2", "correct_fp")


class Meter:
    def __init__(self, runner, chunk):
        self.r, self.chunk = runner, chunk
        self.wlevel = [0]      # stage wq: levels of the linear layers' weights, 0 = as loaded

    def install_weight_quantizer(self):
        """Every linear layer but the LM head: rows of the weight in groups of 32 inputs, the grid of u<L> (asymmetric, min-max), no rotation; quantized on the fly in fp32."""
        for name, m in self.r.model.named_modules():
            if isinstance(m, torch.nn.Linear) and name != "lm_head" and "vision_tower" not in name:     # Gemma-3 carries an image encoder that never runs on text
                assert m.weight.shape[1] % G == 0, (name, m.weight.shape)

                def fwd(x, m=m):
                    w = m.weight.float()
                    if self.wlevel[0]:
                        n = torch.tensor(self.wlevel[0] - 1, dtype=torch.float32, device=w.device)
                        w = uniform_levels(w.reshape(w.shape[0], -1, G), n).reshape(w.shape)
                    return torch.nn.functional.linear(x.float(), w, None if m.bias is None else m.bias.float()).to(x.dtype)

                m.forward = fwd

    def hidden(self, seq, rows, hook):
        st = self.r.state
        st.hook, st.masks = hook, None
        inp = torch.tensor([seq] * len(rows), dtype=torch.long, device=self.r.device)
        return self.r.inner(input_ids=inp, use_cache=False).last_hidden_state

    def logits(self, h):
        r = self.r
        w = r.lm_w
        z = torch.empty(h.shape[0], w.shape[0], dtype=torch.float32, device=h.device)
        for v0 in range(0, w.shape[0], 32768):
            b = None if r.lm_b is None else r.lm_b[v0:v0 + 32768].to(h.device).float()
            z[:, v0:v0 + 32768] = torch.nn.functional.linear(h, w[v0:v0 + 32768].to(h.device).float(), b)
        if r.logit_softcap is not None:
            z = torch.tanh(z / r.logit_softcap) * r.logit_softcap
        scale = getattr(r.config.get_text_config(), "logits_scaling", None)   # Granite
        return z.double() if scale is None else z.double() / scale

    def window(self, seq, rows, hook):
        """dict of arrays: ROW_KEYS [len(rows) - 1, n - 1], FP_KEYS [n - 1]; position i predicts token i + 1. Row 0 is fp."""
        assert rows[0] == "fp"
        hook.reset()
        iso = [float(r[3:]) for r in rows if r.startswith("iso")]    # stage iso: no cache error at all, equal noise put on the last hidden state
        wq = [int(r[1:]) for r in rows if r[0] == "w"]               # stage wq: quantized weights, raw cache
        assert not iso + wq or len(iso + wq) == len(rows) - 1, rows
        h = self.hidden(seq, rows[:1] if iso or wq else rows, hook)[:, :-1].float()
        if wq:
            hs = [h]
            for self.wlevel[0] in wq:
                hs.append(self.hidden(seq, rows[:1], hook)[:, :-1].float())
            self.wlevel[0] = 0
            h = torch.cat(hs)
        if iso:
            g = torch.randn(len(iso), *h.shape[1:], generator=torch.Generator().manual_seed(sum(seq) % 2 ** 31)).to(h.device)
            g = g * (h.norm(dim=-1, keepdim=True) / g.norm(dim=-1, keepdim=True)) * torch.tensor(iso, device=h.device).sqrt().view(-1, 1, 1)
            h = torch.cat([h, h + g])
        self.h_fp = h[0]
        n = len(seq) - 1
        tgt = torch.tensor(seq[1:], device=h.device)[:, None]
        q = {k: torch.zeros(len(rows) - 1, n, dtype=torch.float64, device=h.device) for k in ROW_KEYS}
        f = {k: torch.zeros(n, dtype=torch.float64, device=h.device) for k in FP_KEYS}
        h2 = h[0].double().pow(2).sum(-1)
        q["dh_rel"] = (h[1:].double() - h[0].double()).pow(2).sum(-1) / h2
        if not iso + wq:
            q["ek"], q["ev"] = (hook.ek / hook.calls)[1:, :-1].to(h.device), (hook.ev / hook.calls)[1:, :-1].to(h.device)
        for a in range(0, n, self.chunk):
            s = slice(a, min(a + self.chunk, n))
            z0 = self.logits(h[0, s])
            lp0 = torch.log_softmax(z0, -1)
            p0 = lp0.exp()
            f["lp_fp"][s] = lp0.gather(1, tgt[s])[:, 0]
            f["ent"][s] = -(p0 * lp0).sum(-1)
            f["p2"][s] = (p0 * p0).sum(-1)
            top = lp0.topk(2, -1)
            f["gap"][s] = top.values[:, 0] - top.values[:, 1]
            fp_correct = (top.indices[:, 0] == tgt[s][:, 0])
            f["correct_fp"][s] = fp_correct.double()
            for j in range(1, len(rows)):
                z = self.logits(h[j, s])
                lp = torch.log_softmax(z, -1)
                q["kl"][j - 1, s] = (p0 * (lp0 - lp)).sum(-1)
                q["lp"][j - 1, s] = lp.gather(1, tgt[s])[:, 0]
                topq = lp.argmax(-1)
                q["top1"][j - 1, s] = (topq != top.indices[:, 0]).double()
                q_correct = (topq == tgt[s][:, 0])
                q["correct"][j - 1, s] = q_correct.double()
                q["correct_to_incorrect"][j - 1, s] = (fp_correct & ~q_correct).double()
                q["incorrect_to_correct"][j - 1, s] = (~fp_correct & q_correct).double()
                d = z - z0
                m = (p0 * d).sum(-1, keepdim=True)
                q["var"][j - 1, s] = 0.5 * (p0 * (d - m).pow(2)).sum(-1)
        return {k: t.cpu().numpy() for k, t in {**q, **f}.items()}

    def eager_check(self, seq):
        """(logp of the targets, mean KL(fp row || eager)) from HF's own eager attention, batch of one (gates G1, G6); call it right after `window`."""
        r = self.r
        r.set_scheme("eager")
        inp = torch.tensor([seq], device=r.device)
        if r.regime == "fp32":  # the model's own LM head and logit post-processing
            z = r.model(input_ids=inp, use_cache=False).logits[0, :-1]
            part = lambda s: z[s].double()
        else:                   # its Linear head is bf16 in memory: own head on HF's hidden states
            h = r.inner(input_ids=inp, use_cache=False).last_hidden_state[0, :-1].float()
            part = lambda s: self.logits(h[s])
        ref, kl, n = [], 0.0, len(seq) - 1
        for i in range(0, n, 64):   # in slices: fp64 logits of a whole Greek window over 262k words do not fit a T4
            s = slice(i, min(i + 64, n))
            lp0 = torch.log_softmax(self.logits(self.h_fp[s]), -1)
            lp = torch.log_softmax(part(s), -1).to(lp0.device)
            ref.append(lp.gather(1, inp[0, 1:][s][:, None].to(lp.device))[:, 0].cpu().numpy())
            kl += float((lp0.exp() * (lp0 - lp)).sum())
        ref, kl = np.concatenate(ref), kl / n
        r.set_scheme("fp")
        return ref, kl


def read_ids(corpus, group, lang, limit, ids_dir=None):
    if ids_dir is not None:
        p = pathlib.Path(ids_dir) / f"{corpus}_{group}_{lang}.ids"
    else:
        p = IDS / f"{corpus}_{group}_{lang}.ids"
        if not p.exists():
            p = IDS.parents[1] / "2026-12-22_support" / ("wmt24pp/ids" if corpus == "wmt24pp" else "wmtrev/ids" if corpus in dict(DIRECTION) else "ids") / p.name
    raw = p.read_bytes()
    meta_p = p.parents[1] / "ids_meta.json"
    if not meta_p.exists():
        meta_p = p.parent / "ids_meta.json"
    meta = json.loads(meta_p.read_text())["groups"][group]
    assert hashlib.sha256(raw).hexdigest() == meta["files"][p.name]["sha256"], p.name
    seqs = [list(map(int, x.split())) for x in raw.decode().splitlines()]
    off = 0 if meta["bos"] is None else 1
    assert off == 0 or all(s[0] == meta["bos"] for s in seqs)
    return (seqs[:limit] if limit else seqs), off


def atomic(path, write):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_pair(meter, corpus, lang, group, batches, out, limit, eager, log, ids_dir=None):
    """batches: [(rows, hook)]. Writes <corpus>_<lang>.npz / .csv."""
    seqs, off = read_ids(corpus.removesuffix("iso").removesuffix("wq"), group, lang, limit, ids_dir)
    names = [r for rows, _ in batches for r in rows[1:]]
    acc, t0, eag = [], time.time(), []
    for wi, seq in enumerate(seqs):
        parts = [meter.window(seq, rows, hook) for rows, hook in batches]
        w = {k: np.concatenate([p[k] for p in parts]) for k in ROW_KEYS}
        w.update({k: parts[0][k] for k in FP_KEYS})
        n = len(seq) - 1
        w["window"], w["pos"], w["target"] = np.full(n, wi), np.arange(n) - off, np.array(seq[1:])
        acc.append(w)
        if wi < eager:
            ref, kl = meter.eager_check(seq)
            eag.append((float(np.abs(ref - w["lp_fp"]).max()), kl))
        if wi % 8 == 7:
            log(f"{corpus} {lang} {wi + 1}/{len(seqs)} {time.time() - t0:.0f}s")
    cat = {k: np.concatenate([w[k] for w in acc], axis=-1) for k in acc[0]}
    dt = {"kl": np.float64, "lp": np.float64, "lp_fp": np.float64, "top1": np.int8, "window": np.int16, "pos": np.int16, "target": np.int32,
          "correct": np.int8, "correct_fp": np.int8, "correct_to_incorrect": np.int8, "incorrect_to_correct": np.int8}
    cat = {k: v.astype(dt.get(k, np.float32)) for k, v in cat.items()}
    atomic(out / f"{corpus}_{lang}.npz", lambda f: np.savez_compressed(f, schemes=np.array(names), **cat))
    lines = [["corpus", "lang", "scheme", "window", "n", "kl_sum", "lp_fp_sum", "lp_q_sum", "ent_sum", "top1_changes",
              "correct_fp", "correct_q", "correct_to_incorrect", "incorrect_to_correct",
              "dh_rel_sum", "var_half_sum", "ek_sum", "ev_sum", "p2_sum"]]
    for wi in range(len(seqs)):
        m = (cat["window"] == wi) & (cat["pos"] >= 0)   # scored: the context holds at least one text token
        for j, s in enumerate(names):
            lines.append([corpus, lang, s, wi, int(m.sum())] + [f"{x:.10g}" for x in (
                cat["kl"][j, m].sum(), cat["lp_fp"][m].sum(), cat["lp"][j, m].sum(), cat["ent"][m].sum(dtype=np.float64), cat["top1"][j, m].sum(dtype=int),
                cat["correct_fp"][m].sum(dtype=int), cat["correct"][j, m].sum(dtype=int),
                cat["correct_to_incorrect"][j, m].sum(dtype=int), cat["incorrect_to_correct"][j, m].sum(dtype=int),
                cat["dh_rel"][j, m].sum(dtype=np.float64), cat["var"][j, m].sum(dtype=np.float64), cat["ek"][j, m].sum(dtype=np.float64), cat["ev"][j, m].sum(dtype=np.float64), cat["p2"][m].sum(dtype=np.float64))])
    import io
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(lines)
    atomic(out / f"{corpus}_{lang}.csv", lambda f: f.write(buf.getvalue().encode()))
    return dict(seconds=round(time.time() - t0, 1), windows=len(seqs), schemes=names, eager_max_abs_dlp=max(e[0] for e in eag) if eag else None, eager_mean_kl=max(e[1] for e in eag) if eag else None,
                npz_sha256=hashlib.sha256((out / f"{corpus}_{lang}.npz").read_bytes()).hexdigest())


def curve(out, corpus, lang, levels):
    """(sum KL / scored tokens) at each level from the committed CSV."""
    s, n = {}, {}
    for r in csv.DictReader(open(out / f"{corpus}_{lang}.csv")):
        s[r["scheme"]] = s.get(r["scheme"], 0.0) + float(r["kl_sum"])
        n[r["scheme"]] = n.get(r["scheme"], 0) + int(r["n"])
    return np.array([s[f"u{L}"] / n[f"u{L}"] for L in levels])


def split_rows(names, size):
    return [["fp"] + names[i:i + size] for i in range(0, len(names), size)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--model-dir", help="local directory with the weights instead of the Hub")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--stage", default="flores,ntrex", help="comma list of flores (grid), ntrex (after L* of rule B3), flores48 (EN and UK only), wmt24pp, iso (equal noise on the last hidden state), wq (weights quantized to --levels, raw cache)")
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--extra", default="noq,q4_0,q8_0,kivi2,kivi4", help="schemes besides u<L>")
    ap.add_argument("--regime", choices=("legacy32", "fp32"), default="legacy32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", action="store_true", help="spread the layers over all visible cards (7-9B on two T4)")
    ap.add_argument("--rows", type=int, default=18, help="schemes per batch; lower it when out of memory")
    ap.add_argument("--chunk", type=int, default=64, help="positions per LM-head chunk")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--eager-windows", type=int, default=2, help="windows per language compared with HF eager (gate G6)")
    ap.add_argument("--rot-seed", type=int, default=0, help="replicate with another rotation (amendment B-A1)")
    ap.add_argument("--no-lstar", action="store_true", help="NTREX on the grid of --levels and --extra, no L* (second study)")
    ap.add_argument("--rot-pre", type=int, default=0, help="replicate with signs before the Hadamard matrix, which really mixes other channels (after the note of the critic)")
    ap.add_argument("--perturb", type=int, default=0, help="replicate: seed of a relative 1e-7 noise on the input embeddings (amendment B-A1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-dir", default=None, help="directory with <corpus>_<group>_<lang>.ids and adjacent ids_meta.json (D-A22 full windows)")
    a = ap.parse_args()

    repo, rev, group, family, pool = MODELS[a.model]
    global ROT_SEED, ROT_PRE
    ROT_SEED, ROT_PRE = a.rot_seed, a.rot_pre
    out = pathlib.Path(a.out) / (f"{a.model}.{a.regime}" + (f".rot{a.rot_seed}" if a.rot_seed else "") + (f".rotpre{a.rot_pre}" if a.rot_pre else "") + (f".eps{a.perturb}" if a.perturb else ""))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*x):
        print(f"[{time.time() - t0:6.0f}s] {a.model}", *x, flush=True)

    runner = HFRunner(a.model_dir or repo, a.device, a.regime, a.threads or None, device_map="balanced" if a.split else None, revision=None if a.model_dir else rev, local_files_only=bool(a.model_dir))
    if a.perturb:
        runner.perturb_embeddings(1e-7, a.perturb)
    info = runner.info()
    info["model"] = repo  # not a local path
    assert info["head_dim"] & (info["head_dim"] - 1) == 0, info["head_dim"]
    norm = ":norm" if runner.config.get_text_config().model_type in NORM_ROPE else ""
    full = {"f16": "ggml:f16:f16", "q4_0": f"ggml:q4_0:q4_0:hada{norm}", "q8_0": f"ggml:q8_0:q8_0:hada{norm}"}
    meter = Meter(runner, a.chunk)
    langs = a.langs.split(",")
    levels = [int(x) for x in a.levels.split(",")]
    stages = a.stage.split(",")
    assert set(stages) <= {"flores", "ntrex", "flores48", "wmt24pp", "iso", "wq", "wmtrev", "ntrex_full", "wmt24pp_full"}, stages
    extra = [x for x in a.extra.split(",") if x]

    def batches(names):
        main_names = [full.get(n, n) for n in names if not n.startswith("kivi")]
        kivi = [n for n in names if n.startswith("kivi")]
        b = [(rows, MainHook(rows, runner.device)) for rows in split_rows(main_names, a.rows)]
        if kivi:
            b.append((["fp"] + kivi, KiviHook(["fp"] + kivi, runner.device)))
        return b

    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else dict(model=a.model, family=family, pool=pool, repo=repo, revision=rev, ids_group=group, runs={})
    meta["info"], meta["args"] = info, {k: v for k, v in vars(a).items() if k not in ("out", "model_dir")}

    def do(corpus, lang, names):
        key = f"{corpus}_{lang}"
        if key in meta["runs"] and (out / f"{key}.npz").exists() and (out / f"{key}.csv").exists():
            log("skip", key)
            return
        with torch.no_grad():
            meta["runs"][key] = run_pair(meter, corpus, lang, group, batches(names), out, a.max_windows, a.eager_windows, log, a.ids_dir)
        if a.device == "cuda":
            meta["runs"][key]["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        atomic(meta_p, lambda f: f.write((json.dumps(meta, indent=1) + "\n").encode()))
        log("done", key, meta["runs"][key]["seconds"], "s, eager", meta["runs"][key]["eager_max_abs_dlp"])

    if "flores" in stages:
        for lang in langs:
            do("flores", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    if "ntrex" in stages and (a.rot_seed or a.rot_pre or a.no_lstar):            # replicates: no L*, the grid of --levels
        for lang in langs:
            do("ntrex", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    elif "ntrex" in stages:
        # rule B3: L* of every language from the FLORES point estimate, on disk before any NTREX window is read
        star_p = out / "lstar.json"
        star = json.loads(star_p.read_text()) if star_p.exists() else {}
        new = [x for x in langs if x not in star]          # a resumed run may add languages; existing entries never change
        if new:
            bits = np.log2(levels)
            en = curve(out, "flores", "eng", levels)
            for lang in new:
                b, ex = b_at(en[levels.index(16)], bits, np.log(curve(out, "flores", lang, levels)))
                d = float(b) - 4.0
                star[lang] = dict(delta=d, extrapolated=bool(ex), L=min(256, max(3, round(16 * 2 ** d))))
            atomic(star_p, lambda f: f.write((json.dumps(star, indent=1) + "\n").encode()))
            log("L*", {k: v["L"] for k, v in star.items()})
        for lang in langs:
            do("ntrex", lang, ["fp", "noq"] + [f"u{L}" for L in sorted({*NTREX_LEVELS, star[lang]["L"]})] + ["q4_0"])
    if "iso" in stages:                 # amendment D-A5: equal relative noise on the last hidden state of NTREX windows
        for lang in langs:
            do("ntrexiso", lang, [f"iso{e:g}" for e in ISO])
    if "wq" in stages:                  # amendment D-A6: weights quantized, cache untouched
        meter.install_weight_quantizer()
        for lang in langs:
            do("ntrexwq", lang, [f"w{L}" for L in levels])
    if "wmt24pp" in stages:             # third corpus of the support study (amendment D-A4), the grid of --levels
        for lang in langs:
            do("wmt24pp", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    if "wmtrev" in stages:              # amendment D-A11: originals that are not English, each corpus with its own English side
        for corpus, xs in DIRECTION:
            for lang in ("eng", *xs):
                do(corpus, lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    if "flores48" in stages:
        for lang in ("eng", "ukr"):
            do("flores48", lang, ["fp"] + [f"u{L}" for L in (levels if a.rot_seed else NTREX_LEVELS)] + (extra if a.rot_seed else ["noq", "q4_0"]))
    for full_corpus in ("ntrex_full", "wmt24pp_full"):      # D-A22 part B: full NTREX / WMT24++ windows, fp + u16 + u8
        if full_corpus in stages:
            for lang in langs:
                do(full_corpus, lang, ["fp", "u16", "u8"])
    log("ALL DONE")


if __name__ == "__main__":
    main()
