"""Runners: teacher-forced per-token log-probabilities under a KV scheme.

`HFRunner` works with any causal LM that uses the Hugging Face attention interface. `BitNetRunner` wraps the golden
BitNet reference (tools/reference/golden_bitnet.py), which keeps its own forward pass.

Compute regimes of HFRunner:

  legacy  weights bf16, every Linear computed in fp32 and cast back to bf16, so activations (and Q, K, V, attention
          matmuls) are bf16; softmax and log-softmax in fp32. This is what the committed CPU results used.
  fp32    weights and all activations fp32, log-softmax in fp64. Use it on GPUs without bf16 (T4) and for GPU-to-CPU
          comparisons (an fp32 sum over a 150k vocabulary differs between CPU and GPU by about 5e-5 per token).
  legacy32  diagnostic regime (T53 amendment A4): weights stay bf16 in memory and every Linear casts its weight to fp32 per
          call (as in legacy), but embeddings, norms and all activations are fp32, log-softmax in fp32. It is the same
          computation as fp32 on bf16-valued weights, in the memory of legacy: a 7B model needs ~17 GB instead of 31 GB.
  bf16    weights and activations bf16, no fp32 upcast/casts (D-A17 generation): TF32 disabled; the u<L> quantizer keeps
          its Hadamard/grid arithmetic in fp32 and returns bf16; logits, log-softmax and KL are computed in fp32/fp64.
  bf16_kv32  weights stay bf16 in memory; embeddings, norms, residual stream, MLP and o_proj run in bf16, while q_proj,
          k_proj and v_proj upcast input/weight/bias to fp32 per call and RoPE returns fp32 cos/sin, so Q, K, V,
          attention matmuls and KV-cache quantization (including HF eager) run in fp32.

`dtype="auto"` picks legacy on CPU and fp32 on CUDA. Scores of the two regimes are not interchangeable.
"""
from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys

import torch
import torch.nn.functional as F

from . import ggml_quant, schemes
from .attention import ATTN_NAME, KVState, attach

# architectures whose forward the layer-major loop reproduces; others are scored with one full forward per sequence
LAYER_MAJOR_TYPES = ("llama", "qwen2", "olmo2")
BASE_SCHEMES = ("fp", "fp32", "eager")


def disable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class HFRunner:
    def __init__(self, model_id_or_dir, device: str = "cpu", dtype: str = "auto", threads: int | None = None,
                 device_map=None, revision: str | None = None, local_files_only: bool = False, log=print):
        from transformers import AutoConfig, AutoModelForCausalLM

        self.model_id = str(model_id_or_dir)
        self.device = torch.device(device)
        if dtype == "auto":
            dtype = "legacy" if self.device.type == "cpu" and device_map is None else "fp32"
        assert dtype in ("legacy", "legacy32", "fp32", "bf16", "bf16_kv32"), dtype
        self.regime = dtype
        if threads:
            torch.set_num_threads(threads)
        disable_tf32()

        kw = dict(revision=revision, local_files_only=local_files_only)
        self.config = AutoConfig.from_pretrained(self.model_id, **kw)
        load_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
        log(f"[tenzo.kv] loading {self.model_id} regime={dtype} device={device} device_map={device_map}")
        if device_map is not None:
            kw["device_map"] = device_map
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=load_dtype, attn_implementation="eager", low_cpu_mem_usage=True, **kw)
        if device_map is None:
            self.model.to(self.device)
        else:
            offloaded = {str(v) for v in self.model.hf_device_map.values()} & {"cpu", "disk"}
            assert self.device.type != "cuda" or not offloaded, f"device_map put layers on {offloaded}: the model does not fit"
            self.device = self.model.get_input_embeddings().weight.device
        self.model.eval()
        self.inner = self.model.get_decoder()

        self.state = KVState()
        attach(self.model, self.state)
        self._eager = False
        self._layer_f32: dict = {}
        self._prerope_handles: list = []
        if dtype in ("bf16", "bf16_kv32"):
            bad = sorted({str(p.dtype) for p in self.model.parameters()})
            assert bad == ["torch.bfloat16"], f"{dtype} regime expects all parameters bf16, got {bad}"
        if dtype == "legacy32":
            self._upcast_non_linear()
        if dtype in ("legacy", "legacy32"):
            self._install_fp32_linear_cast()
        self._kv32_forwards: dict = {}
        if dtype == "bf16_kv32":
            self._install_bf16_kv32()

        head = self.model.get_output_embeddings()
        self.lm_w = head.weight
        bias = getattr(head, "bias", None)
        self.lm_b = bias
        self.logit_softcap = getattr(self.config.get_text_config(), "final_logit_softcapping", None)
        self.logits_scaling = getattr(self.config.get_text_config(), "logits_scaling", None)  # Granite divides the logits
        self.layer_major = dtype in ("legacy", "legacy32") and self.config.model_type in LAYER_MAJOR_TYPES

    # ------------------------------------------------------------ setup
    def _upcast_non_linear(self) -> None:
        """legacy32: everything except the Linear weights (embeddings, norms, biases) becomes fp32, so the residual stream
        and every activation are fp32; the Linear weights stay bf16 and are cast per call."""
        emb = self.model.get_input_embeddings()
        emb.weight.data = emb.weight.data.float()  # (tied to lm_head in some models: the head casts its chunks anyway)
        linear_w = {id(m.weight) for m in self.model.modules() if isinstance(m, torch.nn.Linear)}
        for p in self.model.parameters():
            if id(p) not in linear_w and p.dtype != torch.float32:
                p.data = p.data.float()

    def _install_fp32_linear_cast(self) -> None:
        cache = self._layer_f32
        for name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name != "lm_head":
                def _fwd(x, m=mod):
                    cached = cache.get(m)
                    if cached is not None:
                        w, b = cached
                    else:
                        w = m.weight.float()
                        b = m.bias.float() if m.bias is not None else None
                    return F.linear(x.float(), w, b).to(x.dtype)

                mod.forward = _fwd

    def _install_bf16_kv32(self) -> None:
        """bf16_kv32: q/k/v projections return fp32 (input, weight and bias upcast per call), o_proj casts the fp32
        attention output back to bf16, and rotary embeddings return fp32 cos/sin. All weights stay bf16 in memory."""
        def qkv_fwd(m):
            def _fwd(x):
                w = m.weight.float()
                b = m.bias.float() if m.bias is not None else None
                return F.linear(x.float(), w, b)
            return _fwd

        def o_fwd(m):
            def _fwd(x):
                return F.linear(x.to(m.weight.dtype), m.weight, m.bias)
            return _fwd

        for name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                base = name.rsplit(".", 1)[-1]
                if base in ("q_proj", "k_proj", "v_proj"):
                    fwd = qkv_fwd(mod)
                elif base == "o_proj":
                    fwd = o_fwd(mod)
                else:
                    continue
                self._kv32_forwards[mod] = fwd
                mod.forward = fwd
        for name, mod in self.model.named_modules():
            if mod in self._kv32_forwards:
                continue
            if name.endswith("rotary_emb") or name.endswith("rotary_emb_local") or type(mod).__name__.endswith("RotaryEmbedding"):
                orig = mod.forward

                def _rf(x, position_ids, *args, _orig=orig, **kwargs):
                    cos, sin = _orig(x.float(), position_ids, *args, **kwargs)
                    return cos.float(), sin.float()

                self._kv32_forwards[mod] = _rf
                mod.forward = _rf

    def enter_legacy32(self) -> None:
        """Temporarily turn this bf16 / bf16_kv32 runner into the legacy32 computation for the descriptive KL guard.

        Weights in bf16 memory (except the upcast non-linear parameters) are cast to fp32 per Linear call,
        exactly as a freshly loaded legacy32 runner; exit_legacy32 restores the previous regime bit for bit.
        """
        assert self.regime in ("bf16", "bf16_kv32"), f"enter_legacy32 needs a bf16 or bf16_kv32 runner, got {self.regime}"
        self._sw_regime = self.regime
        self._sw_layer_major = self.layer_major
        self._sw_forwards = {}
        for name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name != "lm_head":
                self._sw_forwards[mod] = mod.forward
        self._sw_upcast = []

        def upcast(p):
            if p.dtype != torch.float32:
                p.data = p.data.float()
                self._sw_upcast.append(p)

        upcast(self.model.get_input_embeddings().weight)
        linear_w = {id(m.weight) for m in self.model.modules() if isinstance(m, torch.nn.Linear)}
        for p in self.model.parameters():
            if id(p) not in linear_w:
                upcast(p)
        self._layer_f32.clear()
        self._install_fp32_linear_cast()
        self.regime = "legacy32"
        self.layer_major = self.config.model_type in LAYER_MAJOR_TYPES

    def exit_legacy32(self) -> None:
        """Undo enter_legacy32 and return to the previous bf16 / bf16_kv32 runner bit for bit."""
        assert getattr(self, "_sw_regime", None) in ("bf16", "bf16_kv32"), "enter_legacy32 was not called"
        saved = self._sw_regime
        for mod, fwd in self._sw_forwards.items():
            mod.forward = fwd
        self._layer_f32.clear()
        for p in self._sw_upcast:
            p.data = p.data.to(torch.bfloat16)
        self._sw_upcast = []
        self._sw_forwards = {}
        self.regime = saved
        self.layer_major = self._sw_layer_major
        self._sw_layer_major = False
        bad = sorted({str(p.dtype) for p in self.model.parameters()})
        assert bad == ["torch.bfloat16"], f"exit_legacy32 left parameters {bad}"
        self.state.hook = None
        self.state.masks = None

    def _set_prerope(self, fn) -> None:
        """T54 ablation D: quantize K before RoPE (after the bias) with `fn` on [..., head_dim] by a forward hook on every k_proj."""
        for h in self._prerope_handles:
            h.remove()
        self._prerope_handles = []
        if fn is None:
            return
        tc = self.config.get_text_config()
        hd = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads

        def hook(module, inputs, output):
            shp = output.shape
            return fn(output.reshape(*shp[:-1], -1, hd)).reshape(shp).to(output.dtype)

        for name, mod in self.model.named_modules():
            if name.endswith("k_proj") and isinstance(mod, torch.nn.Linear):
                self._prerope_handles.append(mod.register_forward_hook(hook))

    def set_scheme(self, scheme: str) -> None:
        want_eager = scheme == "eager"
        if want_eager != self._eager:
            self.model.set_attn_implementation("eager" if want_eager else ATTN_NAME)
            self._eager = want_eager
        self.state.masks = None
        if scheme in BASE_SCHEMES:
            self.state.hook = None
        elif schemes.is_char_window_scheme(scheme):
            self.state.hook = schemes.make_char_hook(scheme.startswith("K8V:"), self.state)
        else:
            if schemes.make_q_hook(scheme) is not None:
                raise ValueError(f"{scheme} also quantizes the query, which HFRunner does not do")
            self.state.hook = schemes.make_hook(scheme)[0]
        self._set_prerope(ggml_quant.prerope_fn(scheme))

    def perturb_embeddings(self, eps: float, seed: int) -> None:
        """Numerical replicate: multiply the input embeddings of every later forward by 1 + eps * N(0, 1)."""
        gen = torch.Generator().manual_seed(seed)

        def noise(module, inputs, output):
            # the noise is applied in fp32 and the result is rounded back to the activation dtype: in bf16 a factor
            # 1 + 1e-6 * N(0, 1) is exactly 1, so a bf16 multiplication would silently be the identity (legacy regime).
            # In fp32 this is the same computation as before (same draws, same bits).
            noisy = output.float() * (1.0 + eps * torch.randn(output.shape, generator=gen).to(output.device))
            return noisy.to(output.dtype)

        self.model.get_input_embeddings().register_forward_hook(noise)

    # ------------------------------------------------------------ scoring
    def _ids(self, seq: list[int]) -> torch.Tensor:
        return torch.tensor([seq], dtype=torch.long, device=self.device)

    def _hidden_to_lps(self, inp: torch.Tensor, last_h: torch.Tensor) -> list[float]:
        """LM head in fp32, 128 rows and 16384 vocabulary entries at a time; log-softmax in fp32 (legacy) or fp64."""
        hb = last_h[0, :-1].float()
        tgt = inp[0, 1:, None].to(hb.device)
        vocab = self.lm_w.shape[0]
        lps: list[float] = []
        for r0 in range(0, hb.shape[0], 128):
            hc = hb[r0:r0 + 128]
            lg = torch.empty(hc.shape[0], vocab, dtype=torch.float32, device=hc.device)
            for v0 in range(0, vocab, 16384):
                wc = self.lm_w[v0:v0 + 16384].to(hc.device).float()
                bc = None if self.lm_b is None else self.lm_b[v0:v0 + 16384].to(hc.device).float()
                lg[:, v0:v0 + 16384] = F.linear(hc, wc, bc)
            if self.logit_softcap is not None:
                lg = torch.tanh(lg / self.logit_softcap) * self.logit_softcap
            if self.logits_scaling is not None:
                lg = lg / self.logits_scaling
            if self.regime == "fp32":
                lg = lg.double()
            lps.extend(torch.log_softmax(lg, dim=-1).gather(1, tgt[r0:r0 + 128])[:, 0].tolist())
            del lg
        return lps

    def score_b1(self, seq: list[int], mask: torch.Tensor | None = None) -> list[float]:
        """One full forward of the model on one sequence."""
        if mask is not None:
            self.state.masks, self.state.idx = [mask], 0
        inp = self._ids(seq)
        with torch.no_grad():
            h = self.inner(input_ids=inp, use_cache=False).last_hidden_state
            return self._hidden_to_lps(inp, h)

    def score_seqs(self, seqs: list[list[int]], seq_masks: list | None = None) -> list[list[float]]:
        self.state.masks = seq_masks
        if self.layer_major and not self._eager:
            return self._score_layer_major(seqs)
        out = []
        for i, seq in enumerate(seqs):
            self.state.idx = i
            out.append(self.score_b1(seq))
        return out

    def _score_layer_major(self, seqs: list[list[int]]) -> list[list[float]]:
        """All sequences through layer l before layer l+1, each unpadded, so the fp32 copy of a layer's weights is
        made once per group of sequences instead of once per sequence."""
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        inner = self.inner
        # transformers 4.x names the argument `input_embeds` and also wants `cache_position`
        params = inspect.signature(create_causal_mask).parameters
        embeds_arg = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
        with torch.no_grad():
            inps = [self._ids(s) for s in seqs]
            hs = [inner.embed_tokens(inp) for inp in inps]
            pos = [torch.arange(len(s), dtype=torch.long, device=self.device).unsqueeze(0) for s in seqs]
            pos_embs = [inner.rotary_emb(h, p) for h, p in zip(hs, pos)]
            sliding = bool(getattr(inner, "has_sliding_layers", False))
            masks = []
            for h, p in zip(hs, pos):
                mk = dict(config=inner.config, attention_mask=None, past_key_values=None, position_ids=p)
                mk[embeds_arg] = h
                if "cache_position" in params:
                    mk["cache_position"] = p[0]
                m = {"full_attention": create_causal_mask(**mk)}
                if sliding:
                    m["sliding_attention"] = create_sliding_window_causal_mask(**mk)
                masks.append(m)

            for layer in inner.layers[: inner.config.num_hidden_layers]:
                self._layer_f32.clear()
                for sub in layer.modules():
                    if isinstance(sub, torch.nn.Linear):
                        self._layer_f32[sub] = (sub.weight.float(), None if sub.bias is None else sub.bias.float())
                att_type = getattr(layer, "attention_type", "full_attention")
                for i in range(len(hs)):
                    self.state.idx = i
                    out = layer(hs[i], attention_mask=masks[i][att_type], position_ids=pos[i], past_key_values=None,
                                use_cache=False, position_embeddings=pos_embs[i])
                    hs[i] = out[0] if isinstance(out, tuple) else out
                self._layer_f32.clear()

            return [self._hidden_to_lps(inp, inner.norm(h)) for inp, h in zip(inps, hs)]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Full-vocabulary fp64 logits of hidden states h [B, T, D]: fp32 LM-head chunks, softcap, logits_scaling."""
        w = self.lm_w
        z = torch.empty(h.shape[0], h.shape[1], w.shape[0], dtype=torch.float32, device=h.device)
        for v0 in range(0, w.shape[0], 32768):
            b = None if self.lm_b is None else self.lm_b[v0:v0 + 32768].to(h.device).float()
            z[:, :, v0:v0 + 32768] = F.linear(h.float(), w[v0:v0 + 32768].to(h.device).float(), b)
        if self.logit_softcap is not None:
            z = torch.tanh(z / self.logit_softcap) * self.logit_softcap
        if self.logits_scaling is not None:
            return z.double() / self.logits_scaling
        return z.double()

    # ------------------------------------------------------------ checks
    def check_logits(self, seq: list[int], tol: float = 1e-4) -> float:
        """The chunked LM head against the model's own forward (catches post-processing of logits). fp32 regime only:
        in the legacy regime the model's own LM head runs in bf16."""
        assert self.regime == "fp32"
        self.set_scheme("eager")
        inp = self._ids(seq)
        with torch.no_grad():
            lg = self.model(input_ids=inp, use_cache=False).logits[0, :-1].double()
            ref = torch.log_softmax(lg, -1).gather(1, inp[0, 1:, None].to(lg.device))[:, 0].tolist()
        got = self.score_b1(seq)
        md = max(abs(a - b) for a, b in zip(ref, got))
        assert md < tol, f"chunked LM head differs from the model forward: {md}"
        return md

    def check_parity(self, seqs: list[list[int]], scheme_list=("fp", "S3+s4r32"), tol: float = 1e-5) -> dict:
        """score_seqs against one full forward per sequence; for the base scheme the reference is HF eager."""
        out = {}
        for sch in scheme_list:
            self.set_scheme("eager" if sch in BASE_SCHEMES else sch)
            ref = [self.score_b1(s) for s in seqs]
            self.set_scheme(sch)
            got = self.score_seqs(seqs)
            md = max(max(abs(a - b) for a, b in zip(r, g)) for r, g in zip(ref, got))
            out[sch] = md
            assert md < tol, f"parity failed for {sch}: max |dlp| = {md}"
        return out

    def info(self) -> dict:
        import numpy
        import transformers

        cfg = self.config.get_text_config()
        d = dict(model=self.model_id, revision=getattr(self.config, "_commit_hash", None),
                 model_type=self.config.model_type, layers=cfg.num_hidden_layers, heads=cfg.num_attention_heads,
                 kv_heads=cfg.num_key_value_heads,
                 head_dim=getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads,
                 regime=self.regime, layer_major=self.layer_major, device=str(self.device),
                 threads=torch.get_num_threads(), torch=torch.__version__, transformers=transformers.__version__,
                 numpy=numpy.__version__, tf32=False)
        if self.device.type == "cuda":
            d["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            d["cuda"] = torch.version.cuda
        hf_map = getattr(self.model, "hf_device_map", None)
        if hf_map:
            d["device_map"] = sorted({str(v) for v in hf_map.values()})
        return d


# ---------------------------------------------------------------- BitNet golden
def load_golden(path=None):
    """Import tools/reference/golden_bitnet.py from the repository checkout this package is installed from."""
    if path is None:
        path = pathlib.Path(__file__).resolve().parents[3] / "tools" / "reference" / "golden_bitnet.py"
    if "golden_bitnet" in sys.modules:
        return sys.modules["golden_bitnet"]
    path = pathlib.Path(path)
    assert path.exists(), f"{path} not found: BitNetRunner needs a repository checkout (pip install -e .)"
    spec = importlib.util.spec_from_file_location("golden_bitnet", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["golden_bitnet"] = mod
    spec.loader.exec_module(mod)
    return mod


class BitNetRunner:
    """microsoft/bitnet-b1.58-2B-4T through the golden reference, CPU fp32."""

    def __init__(self, threads: int = 4, snapshot_dir=None, golden_path=None):
        GB = load_golden(golden_path)
        GB.VERBOSE = False
        self.GB = GB
        self.g = GB.Golden(str(snapshot_dir or GB.SNAP), torch.float32, threads)
        self.quiet = GB.Dumper(None, 0, [], [])
        self.state = KVState()

    def set_scheme(self, scheme: str) -> None:
        GB = self.GB
        GB.q_quant = None
        self.state.masks = None
        if scheme in BASE_SCHEMES:
            GB.kv_quant = GB.kv_quant_identity
        elif schemes.is_char_window_scheme(scheme):
            GB.kv_quant = schemes.make_char_hook(scheme.startswith("K8V:"), self.state)
        else:
            schemes.install(scheme, GB)

    def perturb_embeddings(self, eps: float, seed: int) -> None:
        """Numerical replicate: multiply the embeddings of every later forward by 1 + eps * N(0, 1) (fp32 here)."""
        gen = torch.Generator().manual_seed(seed)
        orig = self.g.embed_ids

        def noisy(inp):
            x = orig(inp)
            return x * (1.0 + eps * torch.randn(x.shape, generator=gen).to(x.device, x.dtype))

        self.g.embed_ids = noisy

    def _lm(self, hn: torch.Tensor, tgt: torch.Tensor) -> list[float]:
        lps: list[float] = []
        for r0 in range(0, hn.shape[0], 256):
            lg = self.g.lm_logits_rows(hn[r0:r0 + 256])
            lps.extend(torch.log_softmax(lg.double(), -1).gather(1, tgt[r0:r0 + 256])[:, 0].tolist())
            del lg
        return lps

    def score_b1(self, seq: list[int], mask: torch.Tensor | None = None) -> list[float]:
        if mask is not None:
            self.state.masks, self.state.idx = [mask], 0
        inp = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            hn = self.g.hidden(inp, self.quiet)[0, :-1]
            return self._lm(hn, inp[0, 1:, None])

    def score_seqs(self, seqs: list[list[int]], seq_masks: list | None = None) -> list[list[float]]:
        """Layer-major: layer weights are unpacked once for all sequences."""
        g = self.g
        self.state.masks = seq_masks
        tmax = max(len(s) for s in seqs)
        cos_all, sin_all = g.rope(tmax)
        inps = [torch.tensor([s], dtype=torch.long) for s in seqs]
        with torch.no_grad():
            xs = [g.embed_ids(inp) for inp in inps]
            for layer in range(g.L):
                pre = f"model.layers.{layer}."
                w_in = g.vec(pre + "input_layernorm.weight")
                wq = g.load_lin(pre + "self_attn.q_proj")
                wk = g.load_lin(pre + "self_attn.k_proj")
                wv = g.load_lin(pre + "self_attn.v_proj")
                w_asn = g.vec(pre + "self_attn.attn_sub_norm.weight")
                wo = g.load_lin(pre + "self_attn.o_proj")
                w_pan = g.vec(pre + "post_attention_layernorm.weight")
                wg = g.load_lin(pre + "mlp.gate_proj")
                wu = g.load_lin(pre + "mlp.up_proj")
                w_fsn = g.vec(pre + "mlp.ffn_sub_norm.weight")
                wd = g.load_lin(pre + "mlp.down_proj")
                for idx_s, x in enumerate(xs):
                    self.state.idx = idx_s
                    bsz, t_len, _ = x.shape
                    h = g.rmsnorm(x, w_in)
                    q = g.bitlinear(h, wq).view(bsz, t_len, g.H, g.D).transpose(1, 2)
                    k = g.bitlinear(h, wk).view(bsz, t_len, g.Hkv, g.D).transpose(1, 2)
                    v = g.bitlinear(h, wv).view(bsz, t_len, g.Hkv, g.D).transpose(1, 2)
                    c, s = cos_all[:t_len][None, None], sin_all[:t_len][None, None]
                    q = q * c + g.rotate_half(q) * s
                    k = k * c + g.rotate_half(k) * s
                    a = g.attention(q, k, v, layer)
                    a = g.rmsnorm(a, w_asn)
                    x = x + g.bitlinear(a, wo)
                    h = g.rmsnorm(x, w_pan)
                    m = torch.square(F.relu(g.bitlinear(h, wg))) * g.bitlinear(h, wu)
                    m = g.rmsnorm(m, w_fsn)
                    xs[idx_s] = x + g.bitlinear(m, wd)
                del w_in, wq, wk, wv, w_asn, wo, w_pan, wg, wu, w_fsn, wd

            w_fn = g.vec("model.norm.weight")
            return [self._lm(g.rmsnorm(x, w_fn)[0, :-1], inp[0, 1:, None]) for inp, x in zip(inps, xs)]

    def check_parity(self, seqs: list[list[int]], scheme_list=("fp32", "S3+s4r32"), tol: float = 1e-6) -> dict:
        out = {}
        for sch in scheme_list:
            self.set_scheme(sch)
            ref = [self.score_b1(s) for s in seqs]
            got = self.score_seqs(seqs)
            md = max(max(abs(a - b) for a, b in zip(r, q)) for r, q in zip(ref, got))
            out[sch] = md
            assert md < tol, f"parity failed for {sch}: max |dlp| = {md}"
        return out

    def info(self) -> dict:
        import transformers

        return dict(model="microsoft/bitnet-b1.58-2B-4T", runner="golden_bitnet", regime="fp32", device="cpu",
                    threads=torch.get_num_threads(), torch=torch.__version__, transformers=transformers.__version__)
