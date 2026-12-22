"""Mechanism experiments of results/2026-12-22_mechanism/PLAN.md: shift interventions around the engine's q4_0/q8_0 KV quantizer.

New, additive schemes of HFRunner (names start with `mech:`); existing schemes and ggml_quant primitives are unchanged.

Scheme name: `mech:<K>:<V>:<arm>:<rot>` with K,V in {f16, q8_0, q4_0, fp}; arm in
  A0  engine-like quantization, no shift
  A1  subtract R_t b_K in all layers (before quantization), restore after
  A2  only layer 0
  A3  all layers except layer 0
  A4  placebo: R_t (P b_K), P a fixed permutation of channels (numpy default_rng(0).permutation(D))
  A5  empirical pre-RoPE mean of W_K h (without b_K) on separate English calibration windows; shift R_t mu
  A6  layer 0 K in q8_0, other layers K in <K>, no shift
  C<alpha>  reverse experiment: add alpha * R_t c before quantization, subtract after (c set by set_c_vector)
rot in {on, off}: `on` applies the engine FWHT (ggml_quant.fwht, n_rot_k(D) for K, n_rot_v(D) for V) as in ggml_quant `hada`.
K=fp is for the no-quantization gate: no f16 rounding and no q4_0/q8_0; the shift operations are still applied.
"""
from __future__ import annotations

import re

import numpy as np
import torch

from . import ggml_quant as G
from .attention import ATTN_NAME
from .runners import HFRunner


class MechanismRunner(HFRunner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        tc = self.config.get_text_config()
        self.n_layers = int(tc.num_hidden_layers)
        self.Hq = int(tc.num_attention_heads)
        self.Hkv = int(tc.num_key_value_heads)
        self.D = int(getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads)
        self.hidden = int(tc.hidden_size)
        self.n_rot_k = int(G.n_rot_k(self.D))
        self.n_rot_v = int(G.n_rot_v(self.D))
        self._kproj = {}
        for name, mod in self.model.named_modules():
            if name.endswith("k_proj") and isinstance(mod, torch.nn.Linear):
                m = re.search(r"layers\.(\d+)\.", name)
                if m:
                    self._kproj[int(m.group(1))] = mod
        assert sorted(self._kproj) == list(range(self.n_layers)), (len(self._kproj), self.n_layers)
        self._bk = {}
        for li, mod in self._kproj.items():
            if mod.bias is not None:
                self._bk[li] = mod.bias.detach().float().reshape(self.Hkv, self.D).cpu()
            else:
                self._bk[li] = torch.zeros(self.Hkv, self.D)
        self._perm = torch.from_numpy(np.random.default_rng(0).permutation(self.D).astype(np.int64))
        self._bk_perm = {li: b[:, self._perm].contiguous() for li, b in self._bk.items()}
        self._mean_wkh = None
        self._mean_key = None
        self._c = None
        self._c_profiles = {}
        self._cos_sin_cache = {}
        self._cur_arm = "A0"
        self._cur_rot = "on"
        self._cur_K = "q4_0"
        self._cur_V = "f16"

    # ------------------------------------------------------------ calibration helpers
    def calibrate_mean_wkh(self, windows: list[list[int]]) -> dict[int, torch.Tensor]:
        """mu_l = mean over all tokens of W_K h (pre-RoPE, WITHOUT the k_proj bias) on the calibration windows."""
        sums = {li: None for li in range(self.n_layers)}
        cnt = 0
        handles = []
        for li, mod in self._kproj.items():
            def hook(module, inputs, output, li=li):
                b = module.bias
                y = output.detach().float()
                if b is not None:
                    y = y - b.detach().float()
                s = y.reshape(-1, y.shape[-1]).sum(0).double().cpu()
                sums[li] = s if sums[li] is None else sums[li] + s
            handles.append(mod.register_forward_hook(hook))
        self.set_scheme("fp")
        try:
            with torch.no_grad():
                for w in windows:
                    inp = self._ids(w)
                    self.inner(input_ids=inp, use_cache=False)
                    cnt += len(w)
        finally:
            for h in handles:
                h.remove()
        assert cnt > 0
        self._mean_wkh = {li: (sums[li] / cnt).float().reshape(self.Hkv, self.D) for li in range(self.n_layers)}
        return self._mean_wkh

    def calibrate_pre_rope_stats(self, windows: list[list[int]], layers=(0,)) -> dict[int, dict]:
        """Per-channel temporal mean/variance of the actual pre-RoPE K entering attention (after QK-norm if present), on calibration windows."""
        layers = set(layers)
        targets = {}
        for name, mod in self.model.named_modules():
            m = re.search(r"layers\.(\d+)\.", name)
            if not m:
                continue
            li = int(m.group(1))
            if li not in layers:
                continue
            if name.endswith(".self_attn.k_norm"):
                targets[li] = ("k_norm", mod)
            elif name.endswith(".self_attn.k_proj") and li not in targets:
                targets[li] = ("k_proj", mod)
        for li in layers:
            assert li in targets, f"no pre-RoPE K module for layer {li}"
        sums = {li: None for li in layers}
        sq = {li: None for li in layers}
        cnt = 0
        handles = []
        for li, (kind, mod) in targets.items():
            def hook(module, inputs, output, li=li, kind=kind):
                y = output.detach().float()
                if kind == "k_norm" and self.config.model_type in ("apertus", "gemma3", "gemma3_text") and y.ndim == 4:
                    # Apertus/Gemma3 apply k_norm after transpose(1, 2): [B, Hkv, T, D] -> [B, T, Hkv, D]
                    y = y.transpose(1, 2)
                y = y.reshape(-1, self.Hkv, self.D)
                if kind == "k_proj" and getattr(module, "bias", None) is not None:
                    y = y - module.bias.detach().float().reshape(1, self.Hkv, self.D)
                s = y.sum(0).double().cpu()
                q = (y.double() ** 2).sum(0).cpu()
                sums[li] = s if sums[li] is None else sums[li] + s
                sq[li] = q if sq[li] is None else sq[li] + q
                return output
            handles.append(mod.register_forward_hook(hook))
        self.set_scheme("fp")
        try:
            with torch.no_grad():
                for w in windows:
                    inp = self._ids(w)
                    self.inner(input_ids=inp, use_cache=False)
                    cnt += len(w)
        finally:
            for h in handles:
                h.remove()
        out = {}
        for li in layers:
            mean = sums[li] / cnt
            var = (sq[li] / cnt - mean ** 2).clamp_min(0)
            out[li] = dict(mean=mean.float(), var=var.float(), count=cnt)
        return out

    def calibrate_mean_key(self, windows: list[list[int]], layers=None) -> dict[int, torch.Tensor]:
        """M arm (block 7): mean of the actual pre-RoPE key entering RoPE (after QK-norm if present), per layer/head/channel."""
        if layers is None:
            layers = range(self.n_layers)
        layers = tuple(layers)
        stats = self.calibrate_pre_rope_stats(windows, layers=layers)
        self._mean_key = {li: stats[li]["mean"].float().reshape(self.Hkv, self.D) for li in layers}
        return self._mean_key

    def set_mean_key(self, means: dict[int, torch.Tensor]):
        self._mean_key = {int(li): v.detach().float().reshape(self.Hkv, self.D).cpu() for li, v in means.items()}

    def set_c_vector(self, c: torch.Tensor):
        assert c.shape == (self.Hkv, self.D)
        self._c = c.detach().float().cpu()

    def set_c_profile(self, alpha: float, c: torch.Tensor):
        assert c.shape == (self.Hkv, self.D)
        self._c_profiles[float(alpha)] = c.detach().float().cpu()

    # ------------------------------------------------------------ rope
    def _cos_sin(self, T: int, device):
        key = (T, str(device))
        if key not in self._cos_sin_cache:
            rot = getattr(self.inner, "rotary_emb", None)
            if rot is None:
                rot = getattr(self.model, "rotary_emb", None)
            assert rot is not None, "rotary_emb not found on the model"
            try:
                rdev = next(rot.parameters()).device
            except StopIteration:
                rdev = next(rot.buffers()).device
            h = torch.zeros(1, T, self.hidden, dtype=torch.float32, device=rdev)
            pos = torch.arange(T, dtype=torch.long, device=rdev).unsqueeze(0)
            cos, sin = rot(h, pos)
            if cos.ndim == 3:
                cos, sin = cos[:, None, :, :], sin[:, None, :, :]
            self._cos_sin_cache[key] = (cos.detach().float(), sin.detach().float())
        c, s = self._cos_sin_cache[key]
        return c.to(device), s.to(device)

    def _rotate(self, vec: torch.Tensor, T: int) -> torch.Tensor:
        """vec [Hkv, D] -> [1, Hkv, T, D] = R_t vec (HF split-half RoPE with the model's own cos/sin)."""
        dev = vec.device
        cos, sin = self._cos_sin(T, dev)
        v = vec.float().reshape(1, self.Hkv, 1, self.D).expand(1, self.Hkv, T, self.D)
        x1, x2 = v[..., : self.D // 2], v[..., self.D // 2 :]
        rh = torch.cat((-x2, x1), dim=-1)
        return v * cos + rh * sin

    def _shift_for(self, layer: int, T: int, device):
        arm = self._cur_arm
        if arm.startswith(("L", "Q")):
            return None
        if arm.startswith("C"):
            alpha = float(arm[1:])
            vec = self._c_profiles.get(alpha, self._c)
            assert vec is not None, "C arm requires set_c_vector or set_c_profile"
            return self._rotate(vec.to(device), T) * alpha
        if arm in ("A0", "A6"):
            return None
        if arm == "M":
            assert self._mean_key is not None, "M arm requires calibrate_mean_key or set_mean_key"
            return self._rotate(self._mean_key[layer].to(device), T)
        if arm == "A2" and layer != 0:
            return None
        if arm == "A3" and layer == 0:
            return None
        if arm in ("A1", "A2", "A3"):
            vec = self._bk[layer].to(device)
        elif arm == "A4":
            vec = self._bk_perm[layer].to(device)
        elif arm == "A5":
            assert self._mean_wkh is not None, "A5 requires calibrate_mean_wkh"
            vec = self._mean_wkh[layer].to(device)
        else:
            raise ValueError(arm)
        return self._rotate(vec, T)

    # ------------------------------------------------------------ quantization
    def _quant(self, x: torch.Tensor, typ: str, rot: str, n: int) -> torch.Tensor:
        x = x.float()
        if typ == "fp":
            return x
        if typ == "f16":
            return G.ggml_f16(x)
        q = G.QUANT[typ]
        if rot == "on" and n:
            return G.fwht(q(G.fwht(x, n)), n)
        return q(x)

    def _make_hook(self):
        def hook(k, v, layer):
            K, V, arm, rot = self._cur_K, self._cur_V, self._cur_arm, self._cur_rot
            T = k.shape[2]
            k = k.float()
            v = v.float()
            nk = self.n_rot_k if K != "f16" else 0
            nv = self.n_rot_v if V != "f16" else 0
            # V
            if V == "fp":
                vh = v
            else:
                vh = self._quant(v, V, rot, nv)
            # K with shift
            s = self._shift_for(layer, T, k.device)
            if K == "fp":
                # keep the shift arithmetic observable for the no-quantization gate
                if s is None:
                    kh = k
                elif arm.startswith("C"):
                    kh = (k + s) - s
                else:
                    kh = (k - s) + s
            elif arm.startswith("L"):
                # block 7: q4_0 in layer <l> only, f16 (or the declared K) elsewhere
                l_sel = int(arm[1:])
                kh = self._quant(k, "q4_0", rot, nk) if layer == l_sel else self._quant(k, "f16", rot, 0)
            elif arm.startswith("Q"):
                # block 7: q8_0 in the listed layers, the declared K (q4_0) elsewhere
                q_layers = {int(x) for x in arm[1:].split("-") if x != ""}
                kh = self._quant(k, "q8_0" if layer in q_layers else K, rot, nk)
            elif arm == "A6":
                typ = "q8_0" if layer == 0 else K
                kh = self._quant(k, typ, rot, nk)
            elif s is None:
                kh = self._quant(k, K, rot, nk)
            elif arm.startswith("C"):
                kh = self._quant(k + s, K, rot, nk) - s
            else:
                kh = self._quant(k - s, K, rot, nk) + s
            return kh, vh

        return hook

    def set_scheme(self, scheme: str) -> None:
        if not scheme.startswith("mech:"):
            return super().set_scheme(scheme)
        p = scheme.split(":")
        assert len(p) == 5, scheme
        _, K, V, arm, rot = p
        assert K in ("fp", "f16", "q8_0", "q4_0") and V in ("fp", "f16", "q8_0", "q4_0")
        assert rot in ("on", "off")
        assert (arm in ("A0", "A1", "A2", "A3", "A4", "A5", "A6", "M") or re.fullmatch(r"C[0-9.]+", arm)
                or re.fullmatch(r"L[0-9]+", arm) or re.fullmatch(r"Q[0-9]+(-[0-9]+)*", arm)), arm
        self._cur_K, self._cur_V, self._cur_arm, self._cur_rot = K, V, arm, rot
        self._eager = False
        self.model.set_attn_implementation(ATTN_NAME)
        self.state.masks = None
        self.state.hook = self._make_hook()
        self._set_prerope(None)
