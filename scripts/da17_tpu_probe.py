#!/usr/bin/env python3
"""D-A17 short TPU suitability probe: static KV cache and legacy32/fp32 precision.

Backends:
  --backend cpu : local PyTorch reference (CPU legacy32 or fp32)
  --backend xla : torch_xla device (PJRT_DEVICE=CPU for local development or TPU on Kaggle)

The probe checks gemma-3-4b-pt against committed legacy32 references:
  1. fp NLL delta <= 0.005 on two FLORES windows;
  2. u16/u8 KL ratio TPU/GPU in [0.75, 1.35];
  3. greedy fp translation tokens for 4 dev ukr sentences equal to the CPU/ref-json reference;
  4. warm decode s/step and projected hours for the 4b pair <= 48.0.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import time

os.environ["XLA_USE_BF16"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODEL_REPO = "unsloth/gemma-3-4b-pt"
MODEL_REV = "52aba93981c6ad7712b030eb6dd496ece1d279d6"
IDS_DIR = ROOT / "results/2026-12-22_bits/ids"
IDS_META = ROOT / "results/2026-12-22_bits/ids_meta.json"
WINDOWS_CSV = ROOT / "results/2026-12-22_bits/data/gemma-3-4b-pt.legacy32/windows.csv"
WINDOWS_SHA256 = "f0e25300238c893254596565571ef7de258bf7b6cee7140a56ee514d61777515"
REF_SHA256 = {
    "flores_eng": "a6e001cfdf0970de8260cd5f1d6cdc2d0535c61ef24ecb14ead01a3e9d223f6f",
    "flores_ukr": "24be1bd3062462806be7eb564c249ebffa375d5b3f0ae7e2270924928860dac8",
}
REF_WINDOWS = {
    ("eng", 0): dict(n=162, nfp=394.261514, kl_u16=1.0599153, kl_u8=10.7511696),
    ("ukr", 0): dict(n=256, nfp=572.683378, kl_u16=2.35531611, kl_u8=11.5546927),
}
FP_NLL_TOL = 0.005
KL_RATIO_MIN = 0.75
KL_RATIO_MAX = 1.35
MAX_PROJECTED_HOURS = 48.0
SENTENCES_4B_PAIR = 18096
STEPS_PER_BATCH_4B = 62.0
G = 32
ATTN_IMPL = "da17_static"
VOCAB_CHUNK = 16384
POS_CHUNK = 16
XLA_MARK_STEPS = True


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- quantizer / cache / attention
def quantize_u(x: torch.Tensor, levels: int, rot: torch.Tensor) -> torch.Tensor:
    """u<L> per-token asymmetric grid with randomized Hadamard rotation, in fp32 (same as bits_measure/u16)."""
    orig = x.dtype
    xf = x.float()
    n = float(levels - 1)
    y = xf @ rot
    shp = y.shape
    d = shp[-1]
    assert d % G == 0, f"head dim {d} is not a multiple of {G}"
    yg = y.reshape(*shp[:-1], d // G, G)
    lo = yg.amin(-1, keepdim=True)
    hi = yg.amax(-1, keepdim=True)
    s = ((hi - lo) / n).clamp(min=1e-8)
    n_t = torch.tensor(n, device=yg.device, dtype=yg.dtype)
    q = torch.minimum(torch.round((yg - lo) / s).clamp(min=0), n_t) * s + lo
    return (q.reshape(shp) @ rot.T).to(orig)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, n_kv, slen, head_dim = x.shape
    if n_rep == 1:
        return x
    return x[:, :, None, :, :].expand(batch, n_kv, n_rep, slen, head_dim).reshape(batch, n_kv * n_rep, slen, head_dim)


def static_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None,
                             sliding_window=None, **kwargs):
    assert not dropout, "probe attention is evaluation-only"
    if scaling is None:
        scaling = module.head_dim ** -0.5
    k = _repeat_kv(key, module.num_key_value_groups)
    v = _repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, k.transpose(2, 3)) * scaling
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, :k.shape[-2]]
    p = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(p, v).transpose(1, 2).contiguous()
    return out, p


def register_static_attention() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS.register(ATTN_IMPL, static_attention_forward)
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
        ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_IMPL, eager_mask)
    except Exception:
        pass


def build_model_load_kwargs(load_dtype, revision: str | None, local_files_only: bool) -> dict:
    """Single source of kwargs for AutoModelForCausalLM.from_pretrained (no duplicate keys)."""
    return dict(
        dtype=load_dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        revision=revision,
        local_files_only=bool(local_files_only),
    )


def configure_xla_precision(torch_xla) -> dict:
    """Force highest fp32 matmul precision on CPU and XLA MXU (when the XLA setter exists)."""
    torch.set_float32_matmul_precision("highest")
    out = dict(torch_precision=torch.get_float32_matmul_precision(),
               xla_setter_present=False, xla_set_called=False)
    try:
        xlac = getattr(torch_xla, "_XLAC", None)
        setter = getattr(xlac, "_xla_set_mat_mul_precision", None)
        if callable(setter):
            out["xla_setter_present"] = True
            setter("highest")
            out["xla_set_called"] = True
    except Exception as e:
        out["error"] = repr(e)
    return out


class StaticKVCache:
    """Preallocated fixed-shape KV cache updated by static-index scatter (index_copy)."""

    def __init__(self, n_layers: int, B: int, n_kv_heads: int, head_dim: int, max_len: int,
                 device, levels: int | None = None, rot: torch.Tensor | None = None):
        self.n_layers = int(n_layers)
        self.B = int(B)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.max_len = int(max_len)
        self.device = device
        self.levels = None if not levels else int(levels)
        self.rot = rot
        self.keys = [torch.zeros(self.B, self.n_kv_heads, self.max_len, self.head_dim,
                                 dtype=torch.float32, device=device) for _ in range(self.n_layers)]
        self.values = [torch.zeros(self.B, self.n_kv_heads, self.max_len, self.head_dim,
                                   dtype=torch.float32, device=device) for _ in range(self.n_layers)]
        self.updates = 0
        self.current_position = None

    @torch.no_grad()
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if cache_kwargs is not None and "cache_position" in cache_kwargs:
            cp = cache_kwargs["cache_position"]
        else:
            cp = self.current_position
        assert cp is not None, "cache_position was not supplied to StaticKVCache"
        cp = cp.to(device=self.device, dtype=torch.long)
        k = key_states.float()
        v = value_states.float()
        if self.levels is not None:
            assert self.rot is not None
            k = quantize_u(k, self.levels, self.rot)
            v = quantize_u(v, self.levels, self.rot)
        self.keys[layer_idx].index_copy_(2, cp, k)
        self.values[layer_idx].index_copy_(2, cp, v)
        self.updates += 1
        return self.keys[layer_idx], self.values[layer_idx]


def build_static_mask(valid_keys: torch.Tensor, cache_position: torch.Tensor, key_len: int,
                      sliding_window: int | None = None) -> torch.Tensor:
    """4D additive mask [B,1,T,Lk] from static slot ids; valid_keys [B,Lk] is a static tensor."""
    q_idx = cache_position.to(torch.long)
    k_idx = torch.arange(key_len, device=valid_keys.device, dtype=torch.long)
    causal = k_idx[None, :] <= q_idx[:, None]
    valid = valid_keys.to(torch.bool)[:, None, None, :]
    m = causal[None, None, :, :] & valid
    if sliding_window is not None:
        window = int(sliding_window)
        m = m & (k_idx[None, None, None, :] > (q_idx[None, None, :, None] - window))
    min_v = torch.finfo(torch.float32).min
    return torch.where(m, torch.zeros((), dtype=torch.float32, device=valid_keys.device),
                       torch.full((), min_v, dtype=torch.float32, device=valid_keys.device))


# ---------------------------------------------------------------- model runner
class ProbeRunner:
    def __init__(self, model_id_or_dir: str, backend: str = "cpu", regime: str = "legacy32",
                 revision: str | None = None, local_files_only: bool = False, threads: int = 0,
                 chip: str | None = None, log=print):
        assert backend in ("cpu", "xla"), backend
        assert regime in ("legacy32", "fp32"), regime
        register_static_attention()
        self.backend = backend
        self.regime = regime
        self.model_id = str(model_id_or_dir)
        if threads:
            torch.set_num_threads(threads)
        torch.set_float32_matmul_precision("highest")
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass
        self._torch_xla = None
        self._xla_precision_info = None
        if backend == "xla":
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            try:
                import torch_xla
                import torch_xla.core.xla_model as xm
            except Exception as e:  # pragma: no cover - depends on environment
                raise RuntimeError("backend xla requested but torch_xla is not importable") from e
            self._torch_xla = torch_xla
            self._xm = xm
            # set precision again after importing torch_xla and configure XLA MXU precision explicitly
            self._xla_precision_info = configure_xla_precision(torch_xla)
            if chip not in (None, ""):
                self.device = xm.xla_device(int(chip))
            else:
                self.device = xm.xla_device()
        else:
            self.device = torch.device("cpu")
        from transformers import AutoConfig, AutoModelForCausalLM

        kw = dict(revision=revision, local_files_only=local_files_only)
        self.config = AutoConfig.from_pretrained(self.model_id, **kw)
        self.text_config = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
        load_dtype = torch.float32 if regime == "fp32" else torch.bfloat16
        load_kw = build_model_load_kwargs(load_dtype, revision, local_files_only)
        log(f"[probe] loading {self.model_id} regime={regime} backend={backend} device={self.device}")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kw)
        if regime == "legacy32":
            self._upcast_non_linear(self.model)
            self._install_fp32_linear_cast(self.model)
        self.model.to(self.device)
        self.model.eval()
        self.model.set_attn_implementation(ATTN_IMPL)
        self.inner = self.model.get_decoder()
        head = self.model.get_output_embeddings()
        self.lm_w = head.weight
        self.lm_b = getattr(head, "bias", None)
        self.logit_softcap = getattr(self.text_config, "final_logit_softcapping", None)
        self.logits_scaling = getattr(self.text_config, "logits_scaling", None)
        mt = str(getattr(self.text_config, "model_type", getattr(self.config, "model_type", "")))
        self.arch = "gemma3" if ("gemma3" in mt or hasattr(self.inner, "rotary_emb_local")) else "llama"
        cfg_lts = getattr(self.text_config, "layer_types", None)
        if cfg_lts is not None and len(cfg_lts) >= len(self.inner.layers):
            self.layer_types = list(cfg_lts[:len(self.inner.layers)])
        else:
            self.layer_types = [
                getattr(layer, "attention_type",
                        getattr(getattr(layer, "self_attn", None), "layer_type", "full_attention"))
                for layer in self.inner.layers
            ]
        self.has_sliding = any(x == "sliding_attention" for x in self.layer_types)
        self.sliding_window = getattr(self.text_config, "sliding_window", None)
        self.n_layers = int(self.text_config.num_hidden_layers)
        self.n_heads = int(self.text_config.num_attention_heads)
        self.n_kv_heads = int(self.text_config.num_key_value_heads)
        self.head_dim = int(getattr(self.text_config, "head_dim", None) or
                            self.text_config.hidden_size // self.text_config.num_attention_heads)
        from tenzo.kv import schemes as _schemes
        rot = _schemes.hadamard(0, self.head_dim).float()
        self.rot = rot.to(device=self.device, dtype=torch.float32)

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

    def mark_step(self) -> None:
        if self.backend == "xla" and XLA_MARK_STEPS:
            sync_fn = getattr(self._torch_xla, "sync", None)
            if callable(sync_fn):
                sync_fn()
            else:
                self._xm.mark_step()

    def make_cache(self, B: int, max_len: int, scheme: str = "fp") -> StaticKVCache:
        levels = None
        if scheme.startswith("u") and scheme[1:].isdigit():
            levels = int(scheme[1:])
        elif scheme not in ("fp", "fp32", "eager", "none", None):
            raise ValueError(f"unsupported scheme {scheme!r}")
        return StaticKVCache(self.n_layers, B, self.n_kv_heads, self.head_dim, max_len,
                             self.device, levels=levels, rot=self.rot if levels else None)

    @torch.no_grad()
    def forward_hidden(self, input_ids: torch.Tensor, cache: StaticKVCache, cache_position: torch.Tensor,
                       position_ids: torch.Tensor, valid_keys: torch.Tensor) -> torch.Tensor:
        cache.current_position = cache_position
        full_mask = build_static_mask(valid_keys, cache_position, cache.max_len, sliding_window=None)
        if self.arch == "gemma3":
            masks = {"full_attention": full_mask, "sliding_attention": full_mask}
            if self.has_sliding and self.sliding_window is not None:
                masks["sliding_attention"] = build_static_mask(
                    valid_keys, cache_position, cache.max_len, sliding_window=self.sliding_window)
            out = self.inner(input_ids=input_ids, attention_mask=masks, position_ids=position_ids,
                             past_key_values=cache, use_cache=True, cache_position=cache_position)
        else:
            out = self.inner(input_ids=input_ids, attention_mask=full_mask, position_ids=position_ids,
                             past_key_values=cache, use_cache=True, cache_position=cache_position)
        return out.last_hidden_state

    def _logits_chunk(self, h: torch.Tensor, v0: int, v1: int) -> torch.Tensor:
        w = self.lm_w
        hf = h.float()
        wc = w[v0:v1].to(self.device).float()
        bc = None if self.lm_b is None else self.lm_b[v0:v1].to(self.device).float()
        z = F.linear(hf, wc, bc)
        if self.logit_softcap is not None:
            z = torch.tanh(z / self.logit_softcap) * self.logit_softcap
        return z

    @torch.no_grad()
    def logits_cpu_chunk(self, h: torch.Tensor) -> torch.Tensor:
        """fp32 logits [B,T,V] on host (computed on device in fixed vocab chunks, softcap applied)."""
        B, T, _ = h.shape
        V = self.lm_w.shape[0]
        out = torch.empty((B, T, V), dtype=torch.float32)
        for v0 in range(0, V, VOCAB_CHUNK):
            v1 = min(v0 + VOCAB_CHUNK, V)
            z = self._logits_chunk(h, v0, v1)
            out[:, :, v0:v1] = z.detach().cpu()
            self.mark_step()
        return out

    @torch.no_grad()
    def argmax_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Greedy next-token id [B,1] computed on device by chunked fp32 LM head."""
        B, T, _ = h.shape
        V = self.lm_w.shape[0]
        best_val = None
        best_idx = None
        for v0 in range(0, V, VOCAB_CHUNK):
            v1 = min(v0 + VOCAB_CHUNK, V)
            z = self._logits_chunk(h, v0, v1)
            if self.logits_scaling is not None:
                z = z / self.logits_scaling
            val, idx = z.max(dim=-1)
            idx = idx + v0
            if best_val is None:
                best_val, best_idx = val, idx
            else:
                better = val > best_val
                best_val = torch.where(better, val, best_val)
                best_idx = torch.where(better, idx, best_idx)
        return best_idx.to(torch.long)

    def device_info(self) -> dict:
        import transformers
        d = dict(
            model=self.model_id if not pathlib.Path(self.model_id).exists() else "<local>",
            revision=getattr(self.config, "_commit_hash", None),
            model_type=self.config.model_type,
            text_model_type=self.text_config.model_type,
            arch=self.arch,
            layers=self.n_layers,
            heads=self.n_heads,
            kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            regime=self.regime,
            backend=self.backend,
            device=str(self.device),
            torch=torch.__version__,
            transformers=transformers.__version__,
            numpy=np.__version__,
            matmul_precision=torch.get_float32_matmul_precision(),
            xla_use_bf16=os.environ.get("XLA_USE_BF16"),
            pjrt_device=os.environ.get("PJRT_DEVICE"),
        )
        if self.backend == "xla":
            try:
                torch_xla = self._torch_xla
                d["torch_xla"] = getattr(torch_xla, "__version__", "unknown")
                d["xla_precision_config"] = self._xla_precision_info
                try:
                    getter = getattr(torch_xla._XLAC, "_xla_get_mat_mul_precision", None)
                    if callable(getter):
                        d["xla_matmul_precision"] = getter()
                except Exception as e:
                    d["xla_matmul_precision_error"] = repr(e)
                try:
                    d["xla_device_hw"] = self._xm.xla_device_hw(self.device)
                except Exception as e:
                    d["xla_device_hw_error"] = repr(e)
                try:
                    import torch_xla.runtime as xr
                    d["world_size"] = xr.world_size()
                except Exception:
                    pass
            except Exception as e:
                d["torch_xla_error"] = repr(e)
        return d


# ---------------------------------------------------------------- references and data
def load_windows_reference(csv_path: pathlib.Path = WINDOWS_CSV, verify: bool = True) -> dict:
    """Read committed legacy32 reference rows, verify file SHA-256, fall back to fixed values."""
    ref = {k: dict(v) for k, v in REF_WINDOWS.items()}
    if csv_path.exists():
        if verify:
            got = sha256_file(csv_path)
            assert got == WINDOWS_SHA256, f"windows.csv sha256 mismatch: {got} != {WINDOWS_SHA256}"
        import csv
        seen = set()
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("corpus") == "flores" and r.get("variant") == "a" and r.get("window") == "0" \
                        and r.get("scheme") in ("fp", "u16", "u8"):
                    key = (r["lang"], 0)
                    if key in ref:
                        if r["scheme"] == "fp":
                            ref[key]["n"] = int(r["n"])
                            ref[key]["nfp"] = float(r["nfp"])
                        else:
                            ref[key][f"kl_{r['scheme']}"] = float(r["kl"])
                        seen.add((key, r["scheme"]))
        assert all((k, s) in seen for k in (("eng", 0), ("ukr", 0)) for s in ("fp", "u16", "u8")), \
            "windows.csv lacks flores eng/ukr w0 rows"
    elif verify:
        raise FileNotFoundError(f"missing reference windows.csv: {csv_path}")
    for key, v in ref.items():
        assert v["n"] > 0 and v["nfp"] > 0 and v["kl_u16"] > 0 and v["kl_u8"] > 0, (key, v)
    return {f"flores_{lang}_w0": v for (lang, _), v in ref.items()}


def read_ids(lang: str, ids_dir: pathlib.Path = IDS_DIR, meta_path: pathlib.Path = IDS_META):
    p = ids_dir / f"flores_gemma3_{lang}.ids"
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    meta_all = json.loads(meta_path.read_text(encoding="utf-8"))
    meta = meta_all["groups"]["gemma3"]
    assert got == meta["files"][p.name]["sha256"], f"{p} sha256 mismatch: {got}"
    assert got == REF_SHA256[f"flores_{lang}"], f"{p} differs from pinned reference hash"
    seqs = [list(map(int, x.split())) for x in raw.decode().splitlines()]
    bos = meta.get("bos")
    off = 0 if bos is None else 1
    if off:
        assert all(s[0] == bos for s in seqs), "BOS missing in ids"
    return seqs[0], off


def prefill_hidden_window(runner: ProbeRunner, seq: list[int], scheme: str, pad_len: int) -> torch.Tensor:
    assert len(seq) <= pad_len, (len(seq), pad_len)
    padded = seq + [0] * (pad_len - len(seq))
    ids = torch.tensor([padded], dtype=torch.long, device=runner.device)
    cache = runner.make_cache(1, pad_len, scheme)
    pos = torch.arange(pad_len, dtype=torch.long, device=runner.device)
    valid = torch.zeros(1, pad_len, dtype=torch.bool, device=runner.device)
    valid[0, :len(seq)] = True
    h = runner.forward_hidden(ids, cache, pos, pos[None, :], valid)
    runner.mark_step()
    return h


def score_window(runner: ProbeRunner, seq: list[int], off: int, pad_len: int,
                 schemes=("u16", "u8"), pos_chunk: int = POS_CHUNK) -> dict:
    """Static prefill metrics on one window: fp NLL, KL for schemes vs fp (host fp64 log-softmax).

    Hidden states are prefill-ed at one fixed padded length; the LM head is evaluated on the full fixed
    shape in one device graph (vocab chunks are fixed), then host fp64 log-softmax/KL uses only scored slots.
    """
    # scored positions i = off .. len(seq)-2, target seq[i+1]
    start = off
    end = len(seq) - 1
    n = end - start
    assert n > 0
    ws = ["fp"] + list(schemes)
    z_cpu = {}
    for s in ws:
        h = prefill_hidden_window(runner, seq, s, pad_len)
        z_cpu[s] = runner.logits_cpu_chunk(h)
        del h
    tgt = torch.tensor(seq[start + 1:end + 1], dtype=torch.long)
    scale = float(runner.logits_scaling) if runner.logits_scaling is not None else None
    nll_sum = 0.0
    kl_sum = {s: 0.0 for s in schemes}
    for q0 in range(0, n, pos_chunk):
        valid = min(pos_chunk, n - q0)
        a = start + q0
        z = {s: z_cpu[s][0, a:a + valid, :].double() for s in ws}
        if scale is not None:
            z = {s: v / scale for s, v in z.items()}
        lp0 = torch.log_softmax(z["fp"], dim=-1)
        p0 = lp0.exp()
        t = tgt[q0:q0 + valid]
        nll_sum += float((-lp0.gather(1, t[:, None])[:, 0]).sum())
        for s in schemes:
            lp = torch.log_softmax(z[s], dim=-1)
            kl_sum[s] += float((p0 * (lp0 - lp)).sum(-1).sum())
        del z, lp0, p0
    del z_cpu
    return dict(n=n, fp_nll_sum=nll_sum, fp_mean_nll=nll_sum / n,
                kl_sum={s: kl_sum[s] for s in schemes},
                kl_mean={s: kl_sum[s] / n for s in schemes})


def compare_window_metrics(windows_metrics: dict, ref_windows: dict, *, fp_tol: float = FP_NLL_TOL,
                           min_ratio: float = KL_RATIO_MIN, max_ratio: float = KL_RATIO_MAX):
    """Compare measured means against reference windows stored as sums (windows.csv format).

    windows.csv stores nfp and kl as sums over n scored tokens, while score_window returns both
    sums and means. Ratios always compare mean KL to mean KL (equivalently sum to sum).
    """
    fp_deltas = {}
    kl_details = {}
    for key, m in windows_metrics.items():
        ref = ref_windows[key]
        n = int(m["n"])
        ref_n = int(ref["n"])
        assert n == ref_n, (key, n, ref_n)
        ref_nll = float(ref["nfp"]) / ref_n
        ours_nll = float(m["fp_mean_nll"])
        delta = abs(ours_nll - ref_nll)
        ours_nfp = float(m.get("fp_nll_sum", ours_nll * n))
        fp_deltas[key] = dict(
            n=n,
            ours_fp_nll=ours_nll, ref_fp_nll=ref_nll, abs_delta=delta,
            ours_nfp=ours_nfp, ref_nfp=float(ref["nfp"]),
        )
        kl_details[key] = {}
        for sch in ("u16", "u8"):
            if "kl_sum" in m:
                ours_kl_sum = float(m["kl_sum"][sch])
                ours_kl_mean = ours_kl_sum / n
            else:
                ours_kl_mean = float(m["kl_mean"][sch])
                ours_kl_sum = ours_kl_mean * n
            ref_kl_sum = float(ref[f"kl_{sch}"])
            ref_kl_mean = ref_kl_sum / ref_n
            ratio = ours_kl_mean / ref_kl_mean if ref_kl_mean else float("nan")
            kl_details[key][sch] = dict(
                ours_kl_sum=ours_kl_sum, ref_kl_sum=ref_kl_sum,
                ours_kl_mean=ours_kl_mean, ref_kl_mean=ref_kl_mean,
                ratio=ratio,
                in_range=bool(math.isfinite(ratio) and min_ratio <= ratio <= max_ratio),
            )
    fp_ok = all(v["abs_delta"] <= fp_tol for v in fp_deltas.values())
    kl_ok = all(v["in_range"] for w in kl_details.values() for v in w.values())
    return dict(fp_deltas=fp_deltas, kl_details=kl_details, fp_ok=bool(fp_ok), kl_ok=bool(kl_ok))


def load_translation_prompts(flores_dir: pathlib.Path, tokenizer, n_prompts: int = 4,
                             prompt_examples: int = 5) -> tuple[list[list[int]], dict]:
    import bits_da17 as DA17
    flores_dir = pathlib.Path(flores_dir).expanduser()
    idx, srcs, _refs, dev, hashes = DA17.load_split(flores_dir, "dev", "ukr", skip=prompt_examples)
    take = min(n_prompts, len(srcs))
    prompts = [DA17.build_prompt(dev, "ukr", srcs[i], k=prompt_examples) for i in range(take)]
    prompt_ids = [DA17.tokenize_prompt(tokenizer, p) for p in prompts]
    meta = dict(flores_dir=str(flores_dir), split="dev", lang="ukr", prompt_examples=prompt_examples,
                indices=[int(idx[i]) for i in range(take)], flores_hashes=hashes,
                prompt_sha256=[DA17.sha256_text(p) for p in prompts])
    return prompt_ids, meta


# ---------------------------------------------------------------- static generation
def _left_pad(seqs: list[list[int]], pad_id: int) -> tuple[list[list[int]], list[list[int]]]:
    P = max(len(s) for s in seqs)
    ids, mask = [], []
    for s in seqs:
        pad = P - len(s)
        ids.append([pad_id] * pad + list(s))
        mask.append([0] * pad + [1] * len(s))
    return ids, mask


def _newline_ids(tokenizer) -> set[int]:
    ids = set()
    if tokenizer is None:
        return ids
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        vocab = {}
    for tok, tid in vocab.items():
        if "\n" in tok or "Ċ" in tok or "<0x0A>" in tok:
            ids.add(int(tid))
    for frag in ("\n", "\n\n", ".\n", ":\n", "!\n", "?\n", "\n ", " \n"):
        try:
            out = tokenizer(frag, add_special_tokens=False)
            toks = out["input_ids"] if isinstance(out, dict) else out.input_ids
            for tid in toks:
                if "\n" in tokenizer.decode([tid], skip_special_tokens=False):
                    ids.add(int(tid))
        except Exception:
            pass
    return ids


@torch.no_grad()
def generate_static(runner: ProbeRunner, tokenizer, prompts_ids: list[list[int]], scheme: str = "fp",
                    max_new_tokens: int = 16, stop_on_newline: bool = True, eos_token_ids=None,
                    pad_id: int | None = None, return_timings: bool = False,
                    force_steps: bool = False):
    if eos_token_ids is None:
        eos_token_ids = []
    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    eos = set(int(x) for x in eos_token_ids if x is not None)
    if not eos and tokenizer is not None and tokenizer.eos_token_id is not None:
        eos.add(int(tokenizer.eos_token_id))
    if pad_id is None:
        pad_id = tokenizer.pad_token_id if tokenizer is not None and tokenizer.pad_token_id is not None else (
            tokenizer.eos_token_id if tokenizer is not None and tokenizer.eos_token_id is not None else 0)
    B = len(prompts_ids)
    P = max(len(p) for p in prompts_ids)
    ids_cpu, mask_cpu = _left_pad(prompts_ids, pad_id)
    # same as left_pad_batch: cumsum(mask)-1, clamped at 0
    pos_cpu = []
    for row in mask_cpu:
        acc = 0
        pos = []
        for m in row:
            acc += m
            pos.append(max(acc - 1, 0))
        pos_cpu.append(pos)
    actual_lens = [sum(row) for row in mask_cpu]
    max_len = P + max_new_tokens
    cache = runner.make_cache(B, max_len, scheme)
    ids = torch.tensor(ids_cpu, dtype=torch.long, device=runner.device)
    valid_prefill = torch.zeros(B, max_len, dtype=torch.bool, device=runner.device)
    for b in range(B):
        valid_prefill[b, :P] = torch.tensor(mask_cpu[b], dtype=torch.bool, device=runner.device)
    pos = torch.tensor(pos_cpu, dtype=torch.long, device=runner.device)
    cache_pos = torch.arange(P, dtype=torch.long, device=runner.device)
    h = runner.forward_hidden(ids, cache, cache_pos, pos, valid_prefill)
    runner.mark_step()
    next_tokens = runner.argmax_hidden(h[:, -1:, :])
    runner.mark_step()

    valid_decode = torch.zeros(B, max_len, dtype=torch.bool, device=runner.device)
    for b in range(B):
        valid_decode[b, :P] = torch.tensor(mask_cpu[b], dtype=torch.bool, device=runner.device)
        valid_decode[b, P:] = True
    slot = torch.full((1,), P, dtype=torch.long, device=runner.device)
    pos_dec = torch.tensor([[x] for x in actual_lens], dtype=torch.long, device=runner.device)
    runner.mark_step()   # materialize decode constants before the first decode graph
    nl_ids = _newline_ids(tokenizer) if stop_on_newline else set()
    gen_ids = [[] for _ in range(B)]
    stopped = [False] * B
    stop_reason = ["max"] * B
    step_times = []
    token_fetch_s = 0.0
    for step in range(max_new_tokens):
        if force_steps:
            toks_cpu = next_tokens[:, 0].detach().cpu().tolist()
        else:
            t_cpu = time.perf_counter()
            toks_cpu = next_tokens[:, 0].detach().cpu().tolist()
            token_fetch_s += time.perf_counter() - t_cpu
        for i in range(B):
            if stopped[i]:
                continue
            tok = int(toks_cpu[i])
            gen_ids[i].append(tok)
            if tok in eos:
                stopped[i] = True
                stop_reason[i] = "eos"
            elif stop_on_newline and (
                    tok in nl_ids or (tokenizer is not None and "\n" in tokenizer.decode([tok], skip_special_tokens=False))):
                stopped[i] = True
                stop_reason[i] = "newline"
        if not force_steps and (all(stopped) or step == max_new_tokens - 1):
            break
        if step == max_new_tokens - 1:
            break
        t_step = time.perf_counter()
        h = runner.forward_hidden(next_tokens, cache, slot, pos_dec, valid_decode)
        next_tokens = runner.argmax_hidden(h[:, -1:, :])
        slot = slot + 1
        pos_dec = pos_dec + 1
        runner.mark_step()
        step_times.append(time.perf_counter() - t_step)
    results = []
    for i in range(B):
        raw_ids = gen_ids[i]
        raw_text = tokenizer.decode(raw_ids, skip_special_tokens=True) if tokenizer is not None else ""
        text = raw_text.split("\n")[0] if stop_on_newline else raw_text
        results.append(dict(ids=raw_ids, text=text, raw_text=raw_text,
                            truncated=stop_reason[i] == "max", stop=stop_reason[i]))
    if return_timings:
        return results, dict(step_times=step_times, token_fetch_s=token_fetch_s)
    return results


# ---------------------------------------------------------------- CPU reference translation
def cpu_reference_generate(model_ref: str, revision: str | None, local_files_only: bool, tokenizer,
                           prompts_ids: list[list[int]], max_new_tokens: int, regime: str = "legacy32",
                           threads: int = 0, log=print):
    import bits_da17 as DA17
    from tenzo.kv import generate as GEN
    log(f"[probe] CPU reference generation: regime={regime} prompts={len(prompts_ids)} max_new_tokens={max_new_tokens}")
    runner = None
    try:
        runner, tok2 = DA17.load_model_and_tokenizer(
            "gemma-3-4b-pt" if not local_files_only else "gemma-3-4b-pt",
            model_ref if local_files_only else None, "cpu", regime, threads=threads, log=log)
        # use the same tokenizer object for decoding/stop checks; token ids are identical
        eos = [tokenizer.eos_token_id] if tokenizer is not None and tokenizer.eos_token_id is not None else []
        pad = tokenizer.pad_token_id if tokenizer is not None and tokenizer.pad_token_id is not None else (
            tokenizer.eos_token_id if tokenizer is not None else 0)
        res = GEN.generate_batch(runner, tokenizer, prompts_ids, scheme="fp", max_new_tokens=max_new_tokens,
                                 batch_size=len(prompts_ids), stop_on_newline=True, eos_token_ids=eos,
                                 pad_id=pad)
        out = ([r["ids"] for r in res], [r["text"] for r in res])
    finally:
        runner = None
        tok2 = None
        gc.collect()
    return out


def load_or_make_reference(args, tokenizer, prompts_ids: list[list[int]], prompt_meta: dict, log):
    if args.ref_json:
        ref_p = pathlib.Path(args.ref_json).expanduser()
        ref = json.loads(ref_p.read_text(encoding="utf-8"))
        assert ref.get("prompt_ids") == prompts_ids, "ref-json prompt_ids do not match current prompts"
        assert int(ref.get("max_new_tokens", -1)) == int(args.max_new_tokens), \
            f"ref-json max_new_tokens {ref.get('max_new_tokens')} != --max-new-tokens {args.max_new_tokens}"
        log(f"[probe] loaded translation reference from {ref_p}")
        return ref["tokens"], dict(source="ref-json", path=str(ref_p), regime=ref.get("regime"))
    model_ref = args.model_dir or MODEL_REPO
    tokens, texts = cpu_reference_generate(
        model_ref, None if args.model_dir else MODEL_REV, bool(args.model_dir), tokenizer, prompts_ids,
        args.max_new_tokens, regime=args.ref_regime, threads=args.threads, log=log)
    gc.collect()
    ref = dict(model=MODEL_REPO if not args.model_dir else "<local>", revision=MODEL_REV if not args.model_dir else None,
               max_new_tokens=args.max_new_tokens, regime=args.ref_regime, scheme="fp",
               prompt_ids=prompts_ids, tokens=tokens, texts=texts, prompt_meta=prompt_meta)
    if args.save_ref:
        p = pathlib.Path(args.save_ref).expanduser()
        atomic_write(p, json.dumps(ref, ensure_ascii=False, indent=1) + "\n")
        log(f"[probe] saved translation reference to {p}")
    return tokens, dict(source="cpu", regime=args.ref_regime)


# ---------------------------------------------------------------- speed benchmark
def _xla_compile_time_metric(runner: ProbeRunner):
    if runner.backend != "xla":
        return None
    try:
        import torch_xla.debug.metrics as metrics
        m = metrics.metric_data("CompileTime")
        if m is None:
            return None
        return float(m.counter) if hasattr(m, "counter") else float(m)
    except Exception:
        return None


@torch.no_grad()
def benchmark_decode_speed(runner: ProbeRunner, prompts_ids: list[list[int]], scheme: str = "fp",
                           warmup_steps: int = 2, timed_steps: int = 5, pad_id: int = 0,
                           bench_cache_tokens: int = 256, log=print) -> dict:
    B = len(prompts_ids)
    P = max(len(p) for p in prompts_ids)
    ids_cpu, mask_cpu = _left_pad(prompts_ids, pad_id)
    actual_lens = [sum(row) for row in mask_cpu]
    pos_cpu = []
    for row in mask_cpu:
        acc = 0
        pos = []
        for m in row:
            acc += m
            pos.append(max(acc - 1, 0))
        pos_cpu.append(pos)
    max_len = P + max(warmup_steps + timed_steps + 3, int(bench_cache_tokens))
    ids = torch.tensor(ids_cpu, dtype=torch.long, device=runner.device)
    valid_prefill = torch.zeros(B, max_len, dtype=torch.bool, device=runner.device)
    for b in range(B):
        valid_prefill[b, :P] = torch.tensor(mask_cpu[b], dtype=torch.bool, device=runner.device)
    pos = torch.tensor(pos_cpu, dtype=torch.long, device=runner.device)
    cache_pos = torch.arange(P, dtype=torch.long, device=runner.device)

    cache = runner.make_cache(B, max_len, scheme)
    runner.mark_step()   # materialize cache/input constants before timing the prefill graph
    t0 = time.perf_counter()
    h = runner.forward_hidden(ids, cache, cache_pos, pos, valid_prefill)
    next_tokens = runner.argmax_hidden(h[:, -1:, :])
    runner.mark_step()
    toks = next_tokens[:, 0].detach().cpu()
    prefill_cold = time.perf_counter() - t0
    # warm prefill timing with a fresh cache (same graph shape)
    cache_w = runner.make_cache(B, max_len, scheme)
    runner.mark_step()
    t0 = time.perf_counter()
    h = runner.forward_hidden(ids, cache_w, cache_pos, pos, valid_prefill)
    next_tokens = runner.argmax_hidden(h[:, -1:, :])
    runner.mark_step()
    toks = next_tokens[:, 0].detach().cpu()
    prefill_warm = time.perf_counter() - t0
    del cache_w

    valid_decode = torch.zeros(B, max_len, dtype=torch.bool, device=runner.device)
    for b in range(B):
        valid_decode[b, :P] = torch.tensor(mask_cpu[b], dtype=torch.bool, device=runner.device)
        valid_decode[b, P:] = True
    slot = torch.full((1,), P, dtype=torch.long, device=runner.device)
    pos_dec = torch.tensor([[x] for x in actual_lens], dtype=torch.long, device=runner.device)
    runner.mark_step()   # materialize decode constants so step 0 and warm steps share one graph

    def decode_once():
        nonlocal next_tokens, slot, pos_dec
        t = time.perf_counter()
        hh = runner.forward_hidden(next_tokens, cache, slot, pos_dec, valid_decode)
        nt = runner.argmax_hidden(hh[:, -1:, :])
        next_tokens = nt
        slot = slot + 1
        pos_dec = pos_dec + 1
        runner.mark_step()
        _ = nt[:, 0].detach().cpu()
        return time.perf_counter() - t

    first_decode = decode_once()
    warm = []
    for _ in range(max(0, warmup_steps)):
        warm.append(decode_once())
    compile_before = _xla_compile_time_metric(runner)
    timed = []
    for _ in range(max(1, timed_steps)):
        timed.append(decode_once())
    compile_after = _xla_compile_time_metric(runner)
    compile_delta = (compile_after - compile_before
                     if compile_before is not None and compile_after is not None else None)
    s_per_step = float(np.median(timed))
    warm_floor = float(np.median(warm)) if warm else s_per_step
    compile_s = 0.0
    if runner.backend == "xla":
        compile_s = max(0.0, prefill_cold - prefill_warm) + max(0.0, first_decode - warm_floor)
    out = dict(prefill_cold_s=prefill_cold, prefill_warm_s=prefill_warm, first_decode_s=first_decode,
               warmup_decode_s=warm, timed_decode_s=timed, s_per_step=s_per_step, compile_s=compile_s,
               xla_compile_time_before=compile_before, xla_compile_time_after=compile_after,
               xla_compile_time_delta=compile_delta,
               batch_size=B, prompt_len_fixed=P, cache_len=max_len, scheme=scheme)
    log(f"[probe] speed: s/step={s_per_step:.6f} compile_s={compile_s:.3f} "
        f"xla_compile_time_delta={compile_delta} "
        f"(prefill cold {prefill_cold:.3f}s warm {prefill_warm:.3f}s, first decode {first_decode:.3f}s)")
    del cache
    gc.collect()
    return out


# ---------------------------------------------------------------- selftest
def _make_tiny_model(root: pathlib.Path, kind: str) -> pathlib.Path:
    from transformers import (LlamaConfig, LlamaForCausalLM, Gemma3TextConfig, Gemma3ForCausalLM,
                              Gemma3Config, Gemma3ForConditionalGeneration, SiglipVisionConfig)
    torch.manual_seed(0)
    out = root / f"tiny_{kind}"
    if kind == "llama":
        cfg = LlamaConfig(
            vocab_size=257, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=256,
            rms_norm_eps=1e-6, attention_bias=False, rope_theta=10000.0, tie_word_embeddings=False,
            pad_token_id=0, bos_token_id=1, eos_token_id=2)
        LlamaForCausalLM(cfg).save_pretrained(out)
    elif kind in ("gemma", "gemma_cond"):
        text_cfg = Gemma3TextConfig(
            vocab_size=257, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=256,
            sliding_window=4, layer_types=["sliding_attention", "full_attention"],
            query_pre_attn_scalar=32, rms_norm_eps=1e-6, attention_bias=False, rope_theta=10000.0,
            rope_local_base_freq=10000.0, pad_token_id=0, bos_token_id=2, eos_token_id=1,
            tie_word_embeddings=True)
        if kind == "gemma":
            Gemma3ForCausalLM(text_cfg).save_pretrained(out)
        else:
            vision_cfg = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                            num_attention_heads=2, image_size=16, patch_size=8, num_channels=3)
            cfg = Gemma3Config(text_config=text_cfg, vision_config=vision_cfg, image_token_index=256,
                               boi_token_index=254, eoi_token_index=255, mm_tokens_per_image=1)
            Gemma3ForConditionalGeneration(cfg).save_pretrained(out)
    else:
        raise ValueError(kind)
    return out


def run_selftest(backend: str, keep_tmp: bool = False, log=print) -> dict:
    import bits_da17 as DA17
    from tenzo.kv import generate as GEN
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="da17_tpu_selftest_", dir="/tmp/opencode" if pathlib.Path("/tmp/opencode").exists() else None))
    report = {"backend": backend, "checks": {}, "all_pass": False}
    try:
        # unit check: windows.csv stores KL/NLL sums; comparison must use KL means on both sides
        fake_m = {"w": dict(n=10, fp_nll_sum=15.0, fp_mean_nll=1.5,
                            kl_sum={"u16": 5.0, "u8": 2.0}, kl_mean={"u16": 0.5, "u8": 0.2})}
        fake_ref = {"w": dict(n=10, nfp=15.0, kl_u16=5.0, kl_u8=2.0)}
        cmp = compare_window_metrics(fake_m, fake_ref)
        r16 = cmp["kl_details"]["w"]["u16"]
        r8 = cmp["kl_details"]["w"]["u8"]
        bad_ref = {"w": dict(n=10, nfp=15.0, kl_u16=10.0, kl_u8=2.0)}
        cmp_bad = compare_window_metrics(fake_m, bad_ref)
        unit_ok = (cmp["fp_ok"] and cmp["kl_ok"]
                   and abs(r16["ratio"] - 1.0) < 1e-12
                   and abs(r8["ratio"] - 1.0) < 1e-12
                   and abs(r16["ref_kl_mean"] - 0.5) < 1e-12
                   and r16["ours_kl_sum"] == 5.0 and r16["ref_kl_sum"] == 5.0
                   and not cmp_bad["kl_ok"]
                   and abs(cmp_bad["kl_details"]["w"]["u16"]["ratio"] - 0.5) < 1e-12)
        report["checks"]["unit_compare_window_metrics"] = dict(
            ok=bool(unit_ok), ratio_u16=r16["ratio"], ratio_u8=r8["ratio"],
            ours_kl_sum=r16["ours_kl_sum"], ref_kl_sum=r16["ref_kl_sum"],
            ours_kl_mean=r16["ours_kl_mean"], ref_kl_mean=r16["ref_kl_mean"],
            bad_ref_ratio=cmp_bad["kl_details"]["w"]["u16"]["ratio"])
        log(f"[selftest] unit compare_window_metrics: ok={unit_ok} ratio_u16={r16['ratio']} ratio_u8={r8['ratio']}")

        # unit check: from_pretrained kwargs have no duplicate attn_implementation for both local flags
        kw_local = build_model_load_kwargs(torch.bfloat16, None, True)
        kw_remote = build_model_load_kwargs(torch.bfloat16, "rev-test", False)
        def _fake_from_pretrained(model_id, **kwargs):
            return model_id, kwargs
        _mid1, got_local = _fake_from_pretrained("m", **kw_local)
        _mid2, got_remote = _fake_from_pretrained("m", **kw_remote)
        kwargs_ok = (
            list(kw_local).count("attn_implementation") == 1
            and list(kw_remote).count("attn_implementation") == 1
            and got_local["attn_implementation"] == "eager" and got_remote["attn_implementation"] == "eager"
            and got_local["local_files_only"] is True and got_remote["local_files_only"] is False
            and got_local["revision"] is None and got_remote["revision"] == "rev-test"
            and got_local["dtype"] is torch.bfloat16 and got_remote["dtype"] is torch.bfloat16
        )
        report["checks"]["unit_load_kwargs_no_duplicates"] = dict(
            ok=bool(kwargs_ok), local_keys=sorted(kw_local), remote_keys=sorted(kw_remote),
            local_files_only=[got_local["local_files_only"], got_remote["local_files_only"]])
        log(f"[selftest] unit load kwargs: ok={kwargs_ok} local={sorted(kw_local)}")

        # unit check: XLA matmul precision setter is called when present
        class _FakeXLAC:
            def __init__(self):
                self.calls = []
            def _xla_set_mat_mul_precision(self, p):
                self.calls.append(p)
        class _FakeTorchXLA:
            def __init__(self):
                self._XLAC = _FakeXLAC()
        fake_xla = _FakeTorchXLA()
        prec = configure_xla_precision(fake_xla)
        prec_missing = configure_xla_precision(object())
        prec_ok = (prec["xla_setter_present"] and prec["xla_set_called"]
                   and fake_xla._XLAC.calls == ["highest"]
                   and torch.get_float32_matmul_precision() == "highest"
                   and not prec_missing["xla_setter_present"])
        report["checks"]["unit_xla_precision_config"] = dict(
            ok=bool(prec_ok), calls=fake_xla._XLAC.calls, precision=prec["torch_precision"],
            missing_setter_ok=not prec_missing["xla_setter_present"])
        log(f"[selftest] unit xla precision config: ok={prec_ok} calls={fake_xla._XLAC.calls}")
        seqs = [[2, 5, 7, 11, 13, 17, 19, 23, 29, 31], [2, 6, 9, 12, 15, 18, 21, 24, 27, 30]]
        prompts = [[2, 5, 7], [2, 5, 7, 11, 13]]
        for kind in ("llama", "gemma", "gemma_cond"):
            md = _make_tiny_model(tmp, kind)
            log(f"[selftest] {kind}: tiny model at {md}")
            ref_runner = DA17.HFRunner(str(md), device="cpu", dtype="legacy32", threads=2,
                                       local_files_only=True, log=lambda *x: None)
            probe = ProbeRunner(str(md), backend=backend, regime="legacy32", local_files_only=True,
                                threads=2, log=lambda *x: None)
            # 1) prefill logits parity fp/u16/u8 vs bits_da17 full forward/MainHook
            seq = seqs[0]
            pad_len = len(seq) + 6
            hids = torch.tensor([seq + [0] * (pad_len - len(seq))], dtype=torch.long, device=probe.device)
            for scheme in ("fp", "u16", "u8"):
                cache = probe.make_cache(1, pad_len, scheme)
                pos = torch.arange(pad_len, dtype=torch.long, device=probe.device)
                valid = torch.zeros(1, pad_len, dtype=torch.bool, device=probe.device)
                valid[0, :len(seq)] = True
                h_static = probe.forward_hidden(hids, cache, pos, pos[None, :], valid)
                probe.mark_step()
                z_static = probe.logits_cpu_chunk(h_static)[0, :len(seq), :].double()
                z_ref = DA17._full_logits_b1(ref_runner, seq, None if scheme == "fp" else scheme)[0, :len(seq), :].double()
                if probe.logits_scaling is not None:
                    z_static = z_static / probe.logits_scaling
                max_abs = float((z_static - z_ref).abs().max())
                # log-prob NLL difference
                lp_s = torch.log_softmax(z_static, -1)
                lp_r = torch.log_softmax(z_ref, -1)
                nll_diff = float((lp_s - lp_r).abs().max())
                ok = max_abs < 2e-4 and nll_diff < 2e-5
                report["checks"][f"{kind}_prefill_{scheme}"] = dict(
                    ok=ok, max_abs_logit_diff=max_abs, max_abs_logprob_diff=nll_diff,
                    ref="bits_da17._full_logits_b1/MainHook")
                log(f"[selftest] {kind} prefill {scheme}: ok={ok} logit={max_abs:.3e} logprob={nll_diff:.3e}")
            # 2) greedy decode token identity fp/u16/u8 vs bits_da17/GEN
            M = 6
            for scheme in ("fp", "u16", "u8"):
                ours = generate_static(probe, None, prompts, scheme=scheme, max_new_tokens=M,
                                       stop_on_newline=False, eos_token_ids=[], pad_id=0)
                ref = GEN.generate_batch(ref_runner, None, prompts, scheme=scheme, max_new_tokens=M,
                                         batch_size=len(prompts), stop_on_newline=False,
                                         eos_token_ids=[], pad_id=0)
                ours_ids = [r["ids"] for r in ours]
                ref_ids = [r["ids"] for r in ref]
                ok = ours_ids == ref_ids
                report["checks"][f"{kind}_greedy_{scheme}"] = dict(
                    ok=ok, ours=ours_ids, reference=ref_ids, max_new_tokens=M)
                log(f"[selftest] {kind} greedy {scheme}: ok={ok} ours={ours_ids} ref={ref_ids}")
            # 3) batch vs single identity for static cache
            ours_b = generate_static(probe, None, prompts, scheme="fp", max_new_tokens=M,
                                     stop_on_newline=False, eos_token_ids=[], pad_id=0)
            singles = [generate_static(probe, None, [p], scheme="fp", max_new_tokens=M,
                                       stop_on_newline=False, eos_token_ids=[], pad_id=0)[0] for p in prompts]
            ok = [r["ids"] for r in ours_b] == [r["ids"] for r in singles]
            report["checks"][f"{kind}_batch_equals_single"] = dict(
                ok=ok, batch=[r["ids"] for r in ours_b], single=[r["ids"] for r in singles])
            log(f"[selftest] {kind} batch==single: ok={ok}")
        report["all_pass"] = all(v["ok"] for v in report["checks"].values())
        report["n_checks"] = len(report["checks"])
        report["n_pass"] = sum(1 for v in report["checks"].values() if v["ok"])
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            log(f"[selftest] kept tmp dir {tmp}")
    log(f"[selftest] RESULT all_pass={report['all_pass']} {report.get('n_pass')}/{report.get('n_checks')}")
    return report


# ---------------------------------------------------------------- main probe
def run_probe(args, log=print) -> dict:
    from transformers import AutoTokenizer
    torch.set_float32_matmul_precision("highest")
    assert "XLA_USE_BF16" in os.environ and os.environ["XLA_USE_BF16"] == "0"
    ref_windows = load_windows_reference(pathlib.Path(args.windows_csv).expanduser() if args.windows_csv else WINDOWS_CSV)
    if not args.windows_csv:
        p = WINDOWS_CSV
        assert sha256_file(p) == WINDOWS_SHA256
    log(f"[probe] reference windows: {json.dumps(ref_windows, sort_keys=True)}")

    model_ref = args.model_dir or MODEL_REPO
    revision = None if args.model_dir else MODEL_REV
    local_only = bool(args.model_dir)
    runner = ProbeRunner(model_ref, backend=args.backend, regime=args.regime, revision=revision,
                         local_files_only=local_only, threads=args.threads, chip=args.chip, log=log)
    info = runner.device_info()
    log(f"[probe] device_info: {json.dumps(info, sort_keys=True)}")

    tok_dir = args.model_dir or MODEL_REPO
    tok_kw = dict(local_files_only=local_only)
    if not local_only:
        tok_kw["revision"] = MODEL_REV
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, **tok_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token
    tokenizer.padding_side = "left"

    # translate prompts and reference need the same tokenizer; load prompts lazily only if FLORES exists
    prompts_ids = None
    prompt_meta = {}
    flores_dir = pathlib.Path(args.flores_dir).expanduser() if args.flores_dir else None
    if flores_dir is not None and flores_dir.exists():
        prompts_ids, prompt_meta = load_translation_prompts(flores_dir, tokenizer, n_prompts=4,
                                                             prompt_examples=args.prompt_examples)
        log(f"[probe] translation prompts: {len(prompts_ids)} prompts, lengths={[len(x) for x in prompts_ids]}, "
            f"indices={prompt_meta['indices']}")
    else:
        raise FileNotFoundError(f"FLORES dir not found: {flores_dir}")

    # ---- checks 1 & 2: fp NLL and KL u16/u8 on two windows
    t_checks = time.perf_counter()
    windows_metrics = {}
    checks = {}
    pad_len = int(args.pad_len)
    for lang in ("eng", "ukr"):
        seq, off = read_ids(lang)
        pad_len_use = pad_len
        assert len(seq) <= pad_len_use, f"{lang} window length {len(seq)} exceeds --pad-len {pad_len_use}"
        log(f"[probe] scoring flores_{lang} w0: tokens={len(seq)} off={off} pad_len={pad_len_use}")
        m = score_window(runner, seq, off, pad_len_use, schemes=("u16", "u8"), pos_chunk=args.pos_chunk)
        windows_metrics[f"flores_{lang}_w0"] = m
        log(f"[probe] flores_{lang} w0: n={m['n']} fp_nll={m['fp_mean_nll']:.9f} "
            f"kl_sum_u16={m['kl_sum']['u16']:.9f} kl_u16_mean={m['kl_mean']['u16']:.9f} "
            f"kl_sum_u8={m['kl_sum']['u8']:.9f} kl_u8_mean={m['kl_mean']['u8']:.9f}")
    cmp = compare_window_metrics(windows_metrics, ref_windows, fp_tol=FP_NLL_TOL,
                                 min_ratio=KL_RATIO_MIN, max_ratio=KL_RATIO_MAX)
    fp_deltas, kl_details, fp_ok, kl_ok = cmp["fp_deltas"], cmp["kl_details"], cmp["fp_ok"], cmp["kl_ok"]
    checks["1_fp_nll"] = dict(ok=bool(fp_ok), tol=FP_NLL_TOL, windows=fp_deltas)
    checks["2_kl_ratio"] = dict(ok=bool(kl_ok), min_ratio=KL_RATIO_MIN, max_ratio=KL_RATIO_MAX,
                                reference_format="windows.csv sums divided by n to means", windows=kl_details)
    log(f"[probe] check1 fp NLL: ok={fp_ok} {json.dumps(fp_deltas, sort_keys=True)}")
    log(f"[probe] check2 KL ratios: ok={kl_ok} {json.dumps(kl_details, sort_keys=True)}")

    # ---- check 3: greedy fp translation tokens
    ref_tokens, ref_source = load_or_make_reference(args, tokenizer, prompts_ids, prompt_meta, log)
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (
        tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    t_trans = time.perf_counter()
    ours_res = generate_static(runner, tokenizer, prompts_ids, scheme="fp", max_new_tokens=args.max_new_tokens,
                               stop_on_newline=True, eos_token_ids=eos, pad_id=pad)
    trans_s = time.perf_counter() - t_trans
    ours_tokens = [r["ids"] for r in ours_res]
    trans_ok = ours_tokens == ref_tokens
    checks["3_greedy_translation"] = dict(
        ok=bool(trans_ok), max_new_tokens=args.max_new_tokens, reference=ref_source,
        tokens=ours_tokens, ref_tokens=ref_tokens, texts=[r["text"] for r in ours_res],
        prompts_ids=prompts_ids, prompt_meta=prompt_meta, seconds=trans_s)
    log(f"[probe] check3 greedy translation: ok={trans_ok} ours={ours_tokens} ref={ref_tokens}")

    # ---- check 4: speed and projection (fp and u8, with prefill)
    gc.collect()
    bench_fp = benchmark_decode_speed(runner, prompts_ids, scheme="fp", warmup_steps=args.warmup_steps,
                                      timed_steps=args.bench_steps, pad_id=pad,
                                      bench_cache_tokens=args.bench_cache_tokens, log=log)
    bench_u8 = benchmark_decode_speed(runner, prompts_ids, scheme="u8", warmup_steps=args.warmup_steps,
                                      timed_steps=args.bench_steps, pad_id=pad,
                                      bench_cache_tokens=args.bench_cache_tokens, log=log)
    project_batch = int(args.project_batch_size) if args.project_batch_size else len(prompts_ids)
    n_batches = int(math.ceil(args.project_sentences / project_batch))
    total_steps = n_batches * float(args.project_steps_per_batch)

    def _project(b: dict) -> dict:
        decode_h = total_steps * float(b["s_per_step"]) / 3600.0
        with_prefill_h = n_batches * (float(b["prefill_warm_s"]) +
                                      float(args.project_steps_per_batch) * float(b["s_per_step"])) / 3600.0
        return dict(s_per_step=float(b["s_per_step"]), compile_s=float(b["compile_s"]),
                    prefill_warm_s=float(b["prefill_warm_s"]),
                    projected_4b_hours=decode_h,
                    projected_4b_hours_with_prefill=with_prefill_h)

    proj_fp = _project(bench_fp)
    proj_u8 = _project(bench_u8)
    worst_with_prefill = max(proj_fp["projected_4b_hours_with_prefill"],
                             proj_u8["projected_4b_hours_with_prefill"])
    finite_ok = all(math.isfinite(x) and x > 0 for x in (
        proj_fp["s_per_step"], proj_u8["s_per_step"],
        proj_fp["projected_4b_hours_with_prefill"], proj_u8["projected_4b_hours_with_prefill"]))
    speed_ok = bool(finite_ok and worst_with_prefill <= args.max_projected_hours)
    checks["4_speed_projection"] = dict(
        ok=speed_ok,
        s_per_step=proj_fp["s_per_step"], s_per_step_fp=proj_fp["s_per_step"],
        s_per_step_u8=proj_u8["s_per_step"],
        compile_s_fp=proj_fp["compile_s"], compile_s_u8=proj_u8["compile_s"],
        projected_4b_hours=proj_fp["projected_4b_hours"],
        projected_4b_hours_fp=proj_fp["projected_4b_hours"],
        projected_4b_hours_fp_with_prefill=proj_fp["projected_4b_hours_with_prefill"],
        projected_4b_hours_u8=proj_u8["projected_4b_hours"],
        projected_4b_hours_u8_with_prefill=proj_u8["projected_4b_hours_with_prefill"],
        projected_4b_hours_worst_with_prefill=worst_with_prefill,
        ok_basis="max(fp_with_prefill, u8_with_prefill) <= max_projected_hours",
        max_projected_hours=args.max_projected_hours,
        sentences=args.project_sentences, batch_size=project_batch,
        steps_per_batch=args.project_steps_per_batch, total_batches=n_batches,
        total_steps=total_steps, bench_fp=bench_fp, bench_u8=bench_u8)
    log(f"[probe] check4 speed: ok={speed_ok} "
        f"fp s/step={proj_fp['s_per_step']:.6f} hours={proj_fp['projected_4b_hours']:.3f} "
        f"with_prefill={proj_fp['projected_4b_hours_with_prefill']:.3f}; "
        f"u8 s/step={proj_u8['s_per_step']:.6f} hours={proj_u8['projected_4b_hours']:.3f} "
        f"with_prefill={proj_u8['projected_4b_hours_with_prefill']:.3f}; "
        f"worst={worst_with_prefill:.3f}h (limit {args.max_projected_hours}h)")

    all_4_pass = all(checks[k]["ok"] for k in
                     ("1_fp_nll", "2_kl_ratio", "3_greedy_translation", "4_speed_projection"))
    compile_total = proj_fp["compile_s"] + proj_u8["compile_s"]
    report = dict(
        probe="da17_tpu_probe",
        all_4_pass=bool(all_4_pass),
        backend=args.backend,
        regime=args.regime,
        model=MODEL_REPO if not args.model_dir else "<local>",
        revision=None if args.model_dir else MODEL_REV,
        device_info=info,
        compile_s=compile_total,
        compile_s_fp=proj_fp["compile_s"],
        compile_s_u8=proj_u8["compile_s"],
        s_per_step=proj_fp["s_per_step"],
        s_per_step_u8=proj_u8["s_per_step"],
        projected_4b_hours=proj_fp["projected_4b_hours"],
        projected_4b_hours_fp_with_prefill=proj_fp["projected_4b_hours_with_prefill"],
        projected_4b_hours_u8=proj_u8["projected_4b_hours"],
        projected_4b_hours_u8_with_prefill=proj_u8["projected_4b_hours_with_prefill"],
        projected_4b_hours_worst_with_prefill=worst_with_prefill,
        checks=checks,
        windows=windows_metrics,
        total_seconds=time.perf_counter() - t_checks,
        argv=sys.argv[1:],
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="fast CPU/XLA checks on tiny synthetic models")
    ap.add_argument("--backend", choices=("cpu", "xla"), default="cpu")
    ap.add_argument("--regime", choices=("legacy32", "fp32"), default="legacy32")
    ap.add_argument("--model-dir", default=None, help="local weights directory instead of the Hub")
    ap.add_argument("--revision", default=MODEL_REV, help="model revision on the Hub (default pinned)")
    ap.add_argument("--chip", default=None, help="TPU chip ordinal")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--flores-dir", default="~/tenzo-refs/datasets/flores200")
    ap.add_argument("--prompt-examples", type=int, default=5)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--pad-len", type=int, default=272,
                    help="fixed padded prefill length for NLL/KL windows (covers eng/ukr w0)")
    ap.add_argument("--pos-chunk", type=int, default=POS_CHUNK)
    ap.add_argument("--windows-csv", default="", help="optional windows.csv (SHA-256 verified)")
    ap.add_argument("--ref-json", default="", help="precomputed greedy token reference JSON")
    ap.add_argument("--save-ref", default="", help="write greedy token reference JSON from CPU run")
    ap.add_argument("--ref-regime", choices=("legacy32", "fp32"), default="legacy32")
    ap.add_argument("--warmup-steps", type=int, default=2)
    ap.add_argument("--bench-steps", type=int, default=5)
    ap.add_argument("--bench-cache-tokens", type=int, default=256,
                    help="decode cache headroom for speed benchmark (matches D-A17 max_new_tokens)")
    ap.add_argument("--project-sentences", type=int, default=SENTENCES_4B_PAIR)
    ap.add_argument("--project-steps-per-batch", type=float, default=STEPS_PER_BATCH_4B)
    ap.add_argument("--project-batch-size", type=int, default=4)
    ap.add_argument("--max-projected-hours", type=float, default=MAX_PROJECTED_HOURS)
    ap.add_argument("--json-out", default="", help="write machine-readable JSON report to this path")
    ap.add_argument("--keep-tmp", action="store_true")
    a = ap.parse_args()

    t0 = time.perf_counter()
    if a.selftest:
        rep = run_selftest(a.backend, keep_tmp=a.keep_tmp)
        print("SELFTEST_JSON " + json.dumps(rep, ensure_ascii=False, sort_keys=True))
        sys.exit(0 if rep["all_pass"] else 1)
    if a.model_dir is None:
        assert a.revision == MODEL_REV, "pinned revision is required for the production probe"
    rep = run_probe(a)
    rep["wall_seconds"] = time.perf_counter() - t0
    if a.json_out:
        p = pathlib.Path(a.json_out).expanduser()
        atomic_write(p, json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        print(f"REPORT_JSON_PATH {p}", flush=True)
    print("REPORT_JSON " + json.dumps(rep, ensure_ascii=False, sort_keys=True), flush=True)
    sys.exit(0 if rep["all_4_pass"] else 2)


if __name__ == "__main__":
    main()
