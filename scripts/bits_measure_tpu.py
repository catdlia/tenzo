#!/usr/bin/env python3
"""TPU port of bits_measure.py: KL(p_fp || p_q) of a fake-quantized KV cache per token on parallel windows.

CPU/host fp64: log-softmax, KL and all downstream metrics are computed in fp64 on the host CPU from logits transferred
from TPU. Model: Linear weights bf16 in memory (legacy32) or fp32 (regime fp32), all model arithmetic fp32 on TPU with
the highest fp32 matmul precision; logits are computed in fixed-shape chunks, sequences are padded to one fixed length
per language/corpus so XLA compiles one graph per shape rather than per window."""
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
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from tenzo.kv import ggml_quant, schemes  # noqa: E402
from tenzo.kv.attention import ATTN_NAME, KVState, attach  # noqa: E402

IDS = ROOT / "results/2026-12-22_bits/ids"
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
LEVELS = (3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256)
NTREX_LEVELS = (8, 11, 16, 23, 32)
G = 32
ROT_SEED = 0     # --rot-seed: signs of the randomized Hadamard rotation of u<L> and noq


def rotation(x):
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
def uniform_levels(x, n):
    """schemes.uniform_asym with n = levels - 1 given per row: x [R, ..., group], n [R, 1, ...]."""
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((hi - lo) / n).clamp(min=1e-8)
    return torch.minimum(torch.round((x - lo) / s).clamp(min=0), n) * s + lo


def rel_err(xh, x):
    """||xh - x||^2 / ||x||^2 per (row, token) over heads and channels: [R, H, T, D] -> [R, T] (fp32 on TPU)."""
    return ((xh - x).pow(2).sum((1, 3)) / x.pow(2).sum((1, 3)).clamp(min=1e-30))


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
ROW_KEYS = ("kl", "lp", "top1", "dh_rel", "var", "ek", "ev")
FP_KEYS = ("lp_fp", "ent", "gap", "p2")


class TpuRunner:
    """Hugging Face causal LM on a TPU XLA device with the same legacy32/fp32 regimes as HFRunner."""

    def __init__(self, model_id_or_dir, dtype="legacy32", revision=None, local_files_only=False, chip=None, log=print):
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        import torch_xla
        import torch_xla.core.xla_model as xm
        from transformers import AutoConfig, AutoModelForCausalLM

        self.model_id = str(model_id_or_dir)
        assert dtype in ("legacy32", "fp32"), dtype
        self.regime = dtype
        torch.set_float32_matmul_precision("highest")
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass
        if chip is None:
            chip = os.environ.get("TENZO_TPU_CHIP")
        self.device = xm.xla_device(int(chip)) if chip not in (None, "") else xm.xla_device()
        kw = dict(revision=revision, local_files_only=local_files_only)
        self.config = AutoConfig.from_pretrained(self.model_id, **kw)
        load_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
        log(f"[tenzo.kv.tpu] loading {self.model_id} regime={dtype} device={self.device}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=load_dtype, attn_implementation="eager", low_cpu_mem_usage=True, **kw)
        if dtype == "legacy32":
            self._upcast_non_linear(self.model)
            self._install_fp32_linear_cast(self.model)
        self.model.to(self.device)
        self.model.eval()
        self.inner = self.model.get_decoder()
        self.state = KVState()
        attach(self.model, self.state)
        self._eager = False
        head = self.model.get_output_embeddings()
        self.lm_w = head.weight
        self.lm_b = getattr(head, "bias", None)
        self.logit_softcap = getattr(self.config.get_text_config(), "final_logit_softcapping", None)
        self.logits_scaling = getattr(self.config.get_text_config(), "logits_scaling", None)

    @staticmethod
    def _upcast_non_linear(model) -> None:
        emb = model.get_input_embeddings()
        emb.weight.data = emb.weight.data.float()
        linear_w = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
        for p in model.parameters():
            if id(p) not in linear_w and p.dtype != torch.float32:
                p.data = p.data.float()

    @staticmethod
    def _install_fp32_linear_cast(model) -> None:
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name != "lm_head":
                def _fwd(x, m=mod):
                    w = m.weight.float()
                    b = m.bias.float() if m.bias is not None else None
                    return F.linear(x.float(), w, b).to(x.dtype)
                mod.forward = _fwd

    def set_scheme(self, scheme: str) -> None:
        want_eager = scheme == "eager"
        if want_eager != self._eager:
            self.model.set_attn_implementation("eager" if want_eager else ATTN_NAME)
            self._eager = want_eager
        self.state.masks = None
        if scheme in ("fp", "fp32", "eager"):
            self.state.hook = None
        else:
            if schemes.make_q_hook(scheme) is not None:
                raise ValueError(f"{scheme} quantizes the query, not supported by bits_measure_tpu")
            self.state.hook = schemes.make_hook(scheme)[0]

    def info(self) -> dict:
        import numpy
        import transformers
        cfg = self.config.get_text_config()
        d = dict(model=self.model_id, revision=getattr(self.config, "_commit_hash", None),
                 model_type=self.config.model_type, layers=cfg.num_hidden_layers, heads=cfg.num_attention_heads,
                 kv_heads=cfg.num_key_value_heads,
                 head_dim=getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads,
                 regime=self.regime, layer_major=False, device=str(self.device),
                 torch=torch.__version__, transformers=transformers.__version__, numpy=numpy.__version__, tf32=False)
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm
            d["torch_xla"] = getattr(torch_xla, "__version__", "unknown")
            d["xla_device_hw"] = xm.xla_device_hw(self.device)
            try:
                d["torch_xla_world_size"] = torch_xla.runtime.world_size()
            except Exception:
                pass
        except Exception as e:
            d["torch_xla_error"] = repr(e)
        return d


class Meter:
    def __init__(self, runner, chunk):
        self.r, self.chunk = runner, chunk
        self.last_h0 = None

    def hidden(self, padded, rows, hook):
        st = self.r.state
        st.hook, st.masks = hook, None
        inp = torch.tensor([padded] * len(rows), dtype=torch.long, device=self.r.device)
        return self.r.inner(input_ids=inp, use_cache=False).last_hidden_state

    def logits_cpu(self, h):
        r = self.r
        w = r.lm_w
        R, T, _ = h.shape
        V = w.shape[0]
        z = torch.empty(R, T, V, dtype=torch.float32)
        for v0 in range(0, V, 32768):
            v1 = min(v0 + 32768, V)
            wc = w[v0:v1].float()
            bc = None if r.lm_b is None else r.lm_b[v0:v1].float()
            zc = F.linear(h, wc, bc)
            if r.logit_softcap is not None:
                zc = torch.tanh(zc / r.logit_softcap) * r.logit_softcap
            z[:, :, v0:v1] = zc.detach().cpu()
        return z

    def window(self, padded, n, rows, hook):
        """dict of arrays for the REAL positions (n = original length - 1); row 0 is fp."""
        assert rows[0] == "fp"
        Lpad = len(padded)
        R = len(rows)
        hook.reset()
        h_xla = self.hidden(padded, rows, hook)
        self.last_h0 = h_xla[0:1]
        h_cpu = h_xla.detach().cpu()
        q = {k: torch.zeros(R - 1, n, dtype=torch.float64) for k in ROW_KEYS}
        f = {k: torch.zeros(n, dtype=torch.float64) for k in FP_KEYS}
        tgt_all = torch.zeros(Lpad, dtype=torch.long)
        if n > 0:
            tgt_all[:n] = torch.tensor(padded[1:n + 1], dtype=torch.long)
        scale = getattr(self.r.config.get_text_config(), "logits_scaling", None)
        for a in range(0, Lpad, self.chunk):
            h_chunk = h_xla[:, a:a + self.chunk]
            z_cpu = self.logits_cpu(h_chunk)
            valid = max(0, min(self.chunk, n - a))
            if valid <= 0:
                continue
            z = z_cpu[:, :valid, :].double()
            if scale is not None:
                z = z / scale
            z0 = z[0]
            lp0 = torch.log_softmax(z0, -1)
            p0 = lp0.exp()
            tgt = tgt_all[a:a + valid]
            f["lp_fp"][a:a + valid] = lp0.gather(1, tgt[:, None])[:, 0]
            f["ent"][a:a + valid] = -(p0 * lp0).sum(-1)
            f["p2"][a:a + valid] = (p0 * p0).sum(-1)
            top = lp0.topk(2, -1)
            f["gap"][a:a + valid] = top.values[:, 0] - top.values[:, 1]
            for j in range(1, R):
                lp = torch.log_softmax(z[j], -1)
                q["kl"][j - 1, a:a + valid] = (p0 * (lp0 - lp)).sum(-1)
                q["lp"][j - 1, a:a + valid] = lp.gather(1, tgt[:, None])[:, 0]
                q["top1"][j - 1, a:a + valid] = (lp.argmax(-1) != top.indices[:, 0]).double()
                d = z[j] - z0
                m = (p0 * d).sum(-1, keepdim=True)
                q["var"][j - 1, a:a + valid] = 0.5 * (p0 * (d - m).pow(2)).sum(-1)
            del z, z_cpu
        if R > 1 and n > 0:
            # host fp64 already (h_cpu is fp32 CPU; cast to double)
            h = h_cpu[:, :n, :].double()
            h2 = h[0].pow(2).sum(-1)
            q["dh_rel"][:] = (h[1:] - h[0]).pow(2).sum(-1) / h2
            ek = hook.ek
            ev = hook.ev
            if isinstance(ek, torch.Tensor):
                e = (ek.detach().cpu().double() / hook.calls)[1:, :n]
                q["ek"][:] = e
            if isinstance(ev, torch.Tensor):
                e = (ev.detach().cpu().double() / hook.calls)[1:, :n]
                q["ev"][:] = e
        return {k: v.numpy() for k, v in {**q, **f}.items()}

    def fp_separate_kl(self, padded, n):
        """G1(b): mean/max KL between the fp row of the full batch and a separate fp batch=1 forward."""
        if self.last_h0 is None or n <= 0:
            return 0.0, 0.0
        h_full = self.last_h0
        h_s = self.hidden(padded, ["fp"], MainHook(["fp"], self.r.device))
        scale = getattr(self.r.config.get_text_config(), "logits_scaling", None)
        kl_sum, kl_max, cnt = 0.0, 0.0, 0
        for a in range(0, len(padded), self.chunk):
            valid = max(0, min(self.chunk, n - a))
            if valid <= 0:
                continue
            zf = self.logits_cpu(h_full[:, a:a + self.chunk])[0].double()
            zs = self.logits_cpu(h_s[:, a:a + self.chunk])[0].double()
            if scale is not None:
                zf, zs = zf / scale, zs / scale
            lpf = torch.log_softmax(zf[:valid], -1)
            lps = torch.log_softmax(zs[:valid], -1)
            kl = (lpf.exp() * (lpf - lps)).sum(-1)
            kl_sum += float(kl.sum())
            kl_max = max(kl_max, float(kl.max()))
            cnt += int(kl.numel())
        return (kl_sum / cnt if cnt else 0.0), kl_max

    def eager_check(self, padded, n):
        """(logp of the targets, mean KL(fp row || eager)) from HF eager attention, batch 1 (gates G1, G6)."""
        r = self.r
        r.set_scheme("eager")
        inp = torch.tensor([padded], dtype=torch.long, device=r.device)
        tgt_all = torch.zeros(len(padded), dtype=torch.long)
        tgt_all[:n] = torch.tensor(padded[1:n + 1], dtype=torch.long)
        scale = getattr(r.config.get_text_config(), "logits_scaling", None)
        if r.regime == "fp32":
            z = r.model(input_ids=inp, use_cache=False).logits[0, :n].detach().cpu().double()
        else:
            h = r.inner(input_ids=inp, use_cache=False).last_hidden_state[0, :n]
            z = self.logits_cpu(h[None, :, :])[0].double()
            if scale is not None:
                z = z / scale
        lp_e = torch.log_softmax(z, -1)
        tgt = tgt_all[:n]
        ref = lp_e.gather(1, tgt[:, None])[:, 0].cpu().numpy()
        r.set_scheme("fp")
        h0 = self.last_h0[:, :n, :]
        z0 = self.logits_cpu(h0)[0].double()
        if scale is not None:
            z0 = z0 / scale
        lp0 = torch.log_softmax(z0, -1)
        kl = float((lp0.exp() * (lp0 - lp_e)).sum(-1).mean())
        return ref, kl


def read_ids(corpus, group, lang, limit):
    p = IDS / f"{corpus}_{group}_{lang}.ids"
    if not p.exists():
        p = IDS.parents[1] / "2026-12-22_support" / ("wmt24pp/ids" if corpus == "wmt24pp" else "ids") / p.name
    raw = p.read_bytes()
    meta = json.loads((p.parents[1] / "ids_meta.json").read_text())["groups"][group]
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


def run_pair(meter, corpus, lang, group, batches, out, limit, eager, log):
    """batches: [(rows, hook)]. Writes <corpus>_<lang>.npz / .csv. Sequenced padded to one fixed length per language/corpus."""
    seqs, off = read_ids(corpus, group, lang, limit)
    names = [r for rows, _ in batches for r in rows[1:]]
    max_len = max(len(s) for s in seqs)
    chunk = meter.chunk
    pad_len = max(chunk, ((max_len + chunk - 1) // chunk) * chunk)
    acc, t0, eag = [], time.time(), []
    sep_kl_sum, sep_kl_max, sep_kl_n, sep_win = 0.0, 0.0, 0, 0
    for wi, seq in enumerate(seqs):
        n = len(seq) - 1
        padded = seq + [0] * (pad_len - len(seq))
        parts = [meter.window(padded, n, rows, hook) for rows, hook in batches]
        w = {k: np.concatenate([p[k] for p in parts]) for k in ROW_KEYS}
        w.update({k: parts[0][k] for k in FP_KEYS})
        w["window"], w["pos"], w["target"] = np.full(n, wi), np.arange(n) - off, np.array(seq[1:])
        acc.append(w)
        if getattr(meter, "g1_separate", False):
            mkl, xkl = meter.fp_separate_kl(padded, n)
            sep_kl_sum += mkl * n
            sep_kl_max = max(sep_kl_max, xkl)
            sep_kl_n += n
            sep_win += 1
        if wi < eager:
            ref, kl = meter.eager_check(padded, n)
            eag.append((float(np.abs(ref - w["lp_fp"]).max()), kl))
        if wi % 8 == 7:
            log(f"{corpus} {lang} {wi + 1}/{len(seqs)} {time.time() - t0:.0f}s")
    cat = {k: np.concatenate([w[k] for w in acc], axis=-1) for k in acc[0]}
    dt = {"kl": np.float64, "lp": np.float64, "lp_fp": np.float64, "top1": np.int8, "window": np.int16, "pos": np.int16, "target": np.int32}
    cat = {k: v.astype(dt.get(k, np.float32)) for k, v in cat.items()}
    atomic(out / f"{corpus}_{lang}.npz", lambda f: np.savez_compressed(f, schemes=np.array(names), **cat))
    lines = [["corpus", "lang", "scheme", "window", "n", "kl_sum", "lp_fp_sum", "lp_q_sum", "ent_sum", "top1_changes", "dh_rel_sum", "var_half_sum", "ek_sum", "ev_sum", "p2_sum"]]
    for wi in range(len(seqs)):
        m = (cat["window"] == wi) & (cat["pos"] >= 0)   # scored: the context holds at least one text token
        for j, s in enumerate(names):
            lines.append([corpus, lang, s, wi, int(m.sum())] + [f"{x:.10g}" for x in (
                cat["kl"][j, m].sum(), cat["lp_fp"][m].sum(), cat["lp"][j, m].sum(), cat["ent"][m].sum(dtype=np.float64), cat["top1"][j, m].sum(dtype=int),
                cat["dh_rel"][j, m].sum(dtype=np.float64), cat["var"][j, m].sum(dtype=np.float64), cat["ek"][j, m].sum(dtype=np.float64), cat["ev"][j, m].sum(dtype=np.float64), cat["p2"][m].sum(dtype=np.float64))])
    import io
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(lines)
    atomic(out / f"{corpus}_{lang}.csv", lambda f: f.write(buf.getvalue().encode()))
    out = dict(seconds=round(time.time() - t0, 1), windows=len(seqs), schemes=names, pad_len=pad_len,
               eager_max_abs_dlp=max(e[0] for e in eag) if eag else None, eager_mean_kl=max(e[1] for e in eag) if eag else None,
               npz_sha256=hashlib.sha256((out / f"{corpus}_{lang}.npz").read_bytes()).hexdigest())
    if sep_win:
        out.update(g1_sep_mean_kl=sep_kl_sum / max(1, sep_kl_n), g1_sep_max_kl=sep_kl_max, g1_sep_windows=sep_win)
    return out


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
    ap.add_argument("--stage", default="flores,ntrex", help="comma list of flores, ntrex, wmt24pp")
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--extra", default="noq,q4_0,q8_0,kivi2,kivi4", help="schemes besides u<L>")
    ap.add_argument("--regime", choices=("legacy32", "fp32"), default="legacy32")
    ap.add_argument("--device", default="tpu", help="kept for CLI compatibility; TPU XLA is used")
    ap.add_argument("--chip", default=None, help="TPU chip ordinal (or TENZO_TPU_CHIP env)")
    ap.add_argument("--rows", type=int, default=18, help="schemes per batch")
    ap.add_argument("--chunk", type=int, default=64, help="positions per LM-head chunk (fixed shape)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--eager-windows", type=int, default=2, help="windows per language compared with HF eager (gate G6)")
    ap.add_argument("--rot-seed", type=int, default=0, help="replicate with another rotation; production is 0")
    ap.add_argument("--no-lstar", action="store_true", help="NTREX on the grid of --levels and --extra, no L*")
    ap.add_argument("--perturb", type=int, default=0, help="replicate seed (not used in this probe)")
    ap.add_argument("--g1-separate", action="store_true", help="also compute G1(b) KL(fp full batch || fp batch=1)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.device not in ("tpu", "xla"):
        raise SystemExit(f"bits_measure_tpu supports only TPU/XLA, got --device {a.device}")
    if a.perturb:
        raise SystemExit("--perturb is not ported to TPU in this probe")
    if "kivi" in a.extra or any(x.startswith("kivi") for x in a.extra.split(",")):
        raise SystemExit("KIVI is not ported to TPU in this probe")

    repo, rev, group, family, pool = MODELS[a.model]
    global ROT_SEED
    ROT_SEED = a.rot_seed
    out = pathlib.Path(a.out) / (f"{a.model}.{a.regime}" + (f".rot{a.rot_seed}" if a.rot_seed else "") + (f".eps{a.perturb}" if a.perturb else ""))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*x):
        print(f"[{time.time() - t0:6.0f}s] {a.model}", *x, flush=True)

    runner = TpuRunner(a.model_dir or repo, a.regime, revision=None if a.model_dir else rev,
                       local_files_only=bool(a.model_dir), chip=a.chip, log=log)
    info = runner.info()
    info["model"] = repo  # not a local path
    assert info["head_dim"] & (info["head_dim"] - 1) == 0, info["head_dim"]
    norm = ":norm" if runner.config.get_text_config().model_type in NORM_ROPE else ""
    full = {"f16": "ggml:f16:f16", "q4_0": f"ggml:q4_0:q4_0:hada{norm}", "q8_0": f"ggml:q8_0:q8_0:hada{norm}"}
    meter = Meter(runner, a.chunk)
    meter.g1_separate = bool(a.g1_separate)
    langs = a.langs.split(",")
    levels = [int(x) for x in a.levels.split(",")]
    stages = a.stage.split(",")
    assert set(stages) <= {"flores", "ntrex", "wmt24pp", "flores48"}, stages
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
            meta["runs"][key] = run_pair(meter, corpus, lang, group, batches(names), out, a.max_windows, a.eager_windows, log)
        atomic(meta_p, lambda f: f.write((json.dumps(meta, indent=1) + "\n").encode()))
        log("done", key, meta["runs"][key]["seconds"], "s, eager", meta["runs"][key]["eager_max_abs_dlp"])

    if "flores" in stages:
        for lang in langs:
            do("flores", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    if "ntrex" in stages and (a.rot_seed or a.no_lstar):
        for lang in langs:
            do("ntrex", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    elif "ntrex" in stages:
        star_p = out / "lstar.json"
        star = json.loads(star_p.read_text()) if star_p.exists() else {}
        new = [x for x in langs if x not in star]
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
    if "wmt24pp" in stages:
        for lang in langs:
            do("wmt24pp", lang, ["fp"] + [f"u{L}" for L in levels] + extra)
    if "flores48" in stages:
        for lang in ("eng", "ukr"):
            do("flores48", lang, ["fp"] + [f"u{L}" for L in (levels if a.rot_seed else NTREX_LEVELS)] + (extra if a.rot_seed else ["noq", "q4_0"]))
    log("ALL DONE")


if __name__ == "__main__":
    main()
