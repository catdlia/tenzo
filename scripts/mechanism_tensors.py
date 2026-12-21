#!/usr/bin/env python3
"""Cheap access to a few tensors of a HF safetensors checkpoint over HTTP Range requests (no full weight download, no weights in the repo).

Used by block 1 of results/2026-12-22_mechanism (layer 0 of Qwen2.5 sizes and Qwen2-1.5B) and by block 3 (profile of b_K of Qwen2.5-1.5B).
Only config.json, tokenizer.json, the safetensors header(s) and the requested tensors are fetched; raw bytes are not written to the repository.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
import urllib.error
import urllib.request

import numpy as np
import torch

HUB = "https://huggingface.co"
UA = {"User-Agent": "tenzo-klib-mechanism/1.0"}


def _get(url: str, start: int | None = None, end: int | None = None, tries: int = 4) -> bytes:
    last = None
    for t in range(tries):
        try:
            h = dict(UA)
            if start is not None:
                h["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
                status = r.status
            if start is not None:
                if status != 206:
                    raise RuntimeError(f"range request got status {status}, len {len(data)} for {url}")
                want = end - start + 1
                if len(data) != want:
                    raise RuntimeError(f"range returned {len(data)} bytes, wanted {want}")
            return data
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (t + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def fetch_small(repo: str, revision: str, filename: str) -> bytes:
    return _get(f"{HUB}/{repo}/resolve/{revision}/{filename}")


def fetch_config(repo: str, revision: str) -> dict:
    return json.loads(fetch_small(repo, revision, "config.json"))


def fetch_tokenizer_bytes(repo: str, revision: str) -> bytes:
    return fetch_small(repo, revision, "tokenizer.json")


class ShardReader:
    """Header cache + range fetch of named tensors from a HF safetensors repo."""

    def __init__(self, repo: str, revision: str):
        self.repo, self.revision = repo, revision
        self.headers: dict[str, tuple[int, dict]] = {}
        self.bytes_fetched = 0
        self.tensor_sha_parts: dict[str, str] = {}
        try:
            idx = json.loads(fetch_small(repo, revision, "model.safetensors.index.json"))
            self.weight_map = idx["weight_map"]
        except Exception:  # noqa: BLE001
            self.weight_map = None

    def _url(self, fname: str) -> str:
        return f"{HUB}/{self.repo}/resolve/{self.revision}/{fname}"

    def _head(self, fname: str) -> tuple[int, dict]:
        if fname not in self.headers:
            url = self._url(fname)
            n = struct.unpack("<Q", _get(url, 0, 7))[0]
            hdr = json.loads(_get(url, 8, 8 + n - 1).decode("utf-8"))
            self.headers[fname] = (8 + n, hdr)
            self.bytes_fetched += 8 + n
        return self.headers[fname]

    def shard_of(self, name: str) -> str:
        if self.weight_map is not None:
            if name not in self.weight_map:
                raise KeyError(f"{name} not in index of {self.repo}@{self.revision}")
            return self.weight_map[name]
        return "model.safetensors"

    def names(self) -> list[str]:
        if self.weight_map is not None:
            return sorted(self.weight_map)
        return []

    def has(self, name: str) -> bool:
        try:
            f = self.shard_of(name)
        except KeyError:
            return False
        _, hdr = self._head(f)
        return name in hdr

    def tensor(self, name: str) -> torch.Tensor:
        f = self.shard_of(name)
        data_start, hdr = self._head(f)
        if name not in hdr:
            raise KeyError(f"{name} not in {f}")
        meta = hdr[name]
        a, b = meta["data_offsets"]
        raw = _get(self._url(f), data_start + a, data_start + b - 1)
        self.bytes_fetched += len(raw)
        self.tensor_sha_parts[name] = hashlib.sha256(raw).hexdigest()
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        if dt == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
        elif dt == "F16":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy()).reshape(shape)
        elif dt == "F32":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).reshape(shape)
        elif dt == "F64":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float64).copy()).reshape(shape)
        elif dt == "I64":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.int64).copy()).reshape(shape)
        elif dt == "I32":
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.int32).copy()).reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {dt} for {name}")
        return t


def layer0_weights(repo: str, revision: str) -> dict:
    """config + selected layer-0 tensors (embed, input_layernorm, q_proj, k_proj, biases if present)."""
    cfg = fetch_config(repo, revision)
    tc = cfg.get("text_config", cfg)
    rd = ShardReader(repo, revision)
    names = {}
    for key, cands in {
        "embed": ["model.embed_tokens.weight"],
        "norm": ["model.layers.0.input_layernorm.weight"],
        "wq": ["model.layers.0.self_attn.q_proj.weight"],
        "bq": ["model.layers.0.self_attn.q_proj.bias"],
        "wk": ["model.layers.0.self_attn.k_proj.weight"],
        "bk": ["model.layers.0.self_attn.k_proj.bias"],
    }.items():
        for n in cands:
            if rd.has(n):
                names[key] = n
                break
    out = {}
    for key, n in names.items():
        out[key] = rd.tensor(n)
    Hq = int(tc["num_attention_heads"])
    Hkv = int(tc["num_key_value_heads"])
    hidden = int(tc["hidden_size"])
    D = int(tc.get("head_dim") or hidden // Hq)
    out["Hq"], out["Hkv"], out["D"], out["hidden"] = Hq, Hkv, D, hidden
    out["eps"] = float(tc.get("rms_norm_eps", 1e-6))
    out["rope_theta"] = float(tc.get("rope_theta", 10000.0))
    out["model_type"] = tc.get("model_type")
    out["config"] = cfg
    out["tensor_names"] = names
    out["tensor_sha256"] = dict(rd.tensor_sha_parts)
    out["bytes_fetched"] = rd.bytes_fetched
    if "bq" not in out:
        out["bq"] = torch.zeros(Hq * D, dtype=torch.float32)
    if "bk" not in out:
        out["bk"] = torch.zeros(Hkv * D, dtype=torch.float32)
    return out


def layer0_projection(w: dict, ids_list: list[list[int]]) -> list[dict]:
    """For each window: h = RMSNorm(embed), pre-RoPE q/k, post-RoPE q/k (fp32, HF split-half RoPE)."""
    Hq, Hkv, D = w["Hq"], w["Hkv"], w["D"]
    resp = D % 2
    assert resp == 0
    inv_freq = 1.0 / (w["rope_theta"] ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    norm = w["norm"].float().reshape(-1)
    wq = w["wq"].float().reshape(Hq * D, w["hidden"])
    wk = w["wk"].float().reshape(Hkv * D, w["hidden"])
    bq = w["bq"].float().reshape(Hq * D)
    bk = w["bk"].float().reshape(Hkv * D)
    emb = w["embed"]
    out = []
    for ids in ids_list:
        inp = torch.tensor(ids, dtype=torch.long)
        x = emb[inp].float()  # [T, hidden]
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + w["eps"]) * norm
        qpre = (h @ wq.T + bq).reshape(len(ids), Hq, D)
        kpre = (h @ wk.T + bk).reshape(len(ids), Hkv, D)
        pos = torch.arange(len(ids), dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb_cos = torch.cat((freqs, freqs), dim=-1).cos()
        emb_sin = torch.cat((freqs, freqs), dim=-1).sin()

        def rot(v):
            x1, x2 = v[..., : D // 2], v[..., D // 2:]
            rh = torch.cat((-x2, x1), dim=-1)
            return v * emb_cos[:, None, :] + rh * emb_sin[:, None, :]

        q = rot(qpre)
        k = rot(kpre)
        # R_t b_K: rotate the bias vector at every absolute position (per KV head)
        bkv = bk.reshape(1, Hkv, D).expand(len(ids), Hkv, D)
        rb = rot(bkv)
        out.append(dict(T=len(ids), q=q, k=k, kpre=kpre, rb=rb, h=h))
    return out
