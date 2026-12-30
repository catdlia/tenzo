#!/usr/bin/env python3
"""D-A17: sibling models on translation (FLORES-200, chrF++), PLAN.md section 21 and its amendments.

Subcommands:
  selftest                 CPU checks on tiny random models + synthetic data; corrupted inputs must fail the gates
  run                      generate translations with tenzo.kv cache schemes fp / u16 / u8
  power                    probe analysis on dev (992 sentences): sentence spread, bootstrap loss, paired-bootstrap power
  verdict                  analyze devtest runs: gates, corpus chrF++, paired sentence bootstrap, verdicts

The full plan is in results/2026-12-22_support/PLAN.md sections 21-22 (branch claude/2026-12-22-bits).
Texts, model weights and raw translations are never written by this script into tracked paths unless --out
points there; the caller (cloud) chooses an output directory outside git as for the other bits jobs.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import re
import sys
import tarfile
import time
import unicodedata

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from tenzo.kv.runners import HFRunner  # noqa: E402
from tenzo.kv import generate as GEN  # noqa: E402
import bits_measure as BM  # noqa: E402

SEED = 0
B = 10000
PROMPT_EXAMPLES = 5
MAX_NEW_TOKENS = 256
LANG_CODES = dict(eng="eng_Latn", ukr="ukr_Cyrl", bul="bul_Cyrl", pol="pol_Latn", deu="deu_Latn")
LANG_NAMES = dict(eng="English", ukr="Ukrainian", bul="Bulgarian", pol="Polish", deu="German")
PAIRS = {
    "7b": dict(models={"bielik-7b": "pol", "leolm-7b": "deu"}, probe_model="mistral-7b", probe_langs=("deu", "pol"), pair_langs=("pol", "deu")),
    "9b": dict(models={"mamaylm-9b": "ukr", "bggpt-9b": "bul"}, probe_model="gemma-2-9b-it", probe_langs=("ukr", "bul"), pair_langs=("ukr", "bul")),
    "4b": dict(models={"mamaylm-4b": "ukr", "bggpt-4b": "bul"}, probe_model="gemma-3-4b-pt", probe_langs=("ukr", "bul"), pair_langs=("ukr", "bul")),
    "llama2": dict(models={"qra-7b": "pol", "leolm-llama2-7b": "deu"}, probe_model="llama-2-7b", probe_langs=("pol", "deu"), pair_langs=("pol", "deu")),
}
INSTRUCT_MODELS = {"mamaylm-9b", "bggpt-9b", "mamaylm-4b", "bggpt-4b", "gemma-2-9b-it"}
REFUSAL_PATTERNS = (r"\bi\s+(cannot|can't|won't|am unable to)\b", r"\bsorry\b", r"\bas an ai\b", r"не можу", r"не могу", r"съжалявам")


# ---------------------------------------------------------------- inputs / prompt
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def flores_archive_path(flores_dir: pathlib.Path) -> pathlib.Path:
    return flores_dir / "flores200_dataset.tar.gz"


def load_flores(flores_dir: pathlib.Path, split: str, lang: str) -> tuple[list[str], str]:
    """Return lines of FLORES-200 `split` for short language `lang` and a provenance hash."""
    code = LANG_CODES[lang]
    p = flores_dir / f"{code}.{split}"
    if p.exists():
        lines = p.read_text(encoding="utf-8").splitlines()
        return lines, sha256_bytes(p.read_bytes())
    tgz = flores_archive_path(flores_dir)
    assert tgz.exists(), f"missing {p} and {tgz}"
    with tarfile.open(tgz) as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(f"/{split}/{code}.{split}") or m.name.endswith(f"/{code}.{split}")]
        assert members, f"{code}.{split} not in {tgz}"
        data = tf.extractfile(members[0]).read()
    return data.decode("utf-8").splitlines(), sha256_bytes(data)


def build_prompt(dev_lines: dict[str, list[str]], tgt_lang: str, src_en: str, k: int = PROMPT_EXAMPLES) -> str:
    parts = []
    for i in range(k):
        parts.append(f"English: {dev_lines['eng'][i].strip()}\n{LANG_NAMES[tgt_lang]}: {dev_lines[tgt_lang][i].strip()}")
    parts.append(f"English: {src_en.strip()}\n{LANG_NAMES[tgt_lang]}:")
    return "\n\n".join(parts)


def tokenize_prompt(tokenizer, prompt: str) -> list[int]:
    out = tokenizer(prompt, add_special_tokens=True)
    return list(out["input_ids"]) if isinstance(out, dict) else list(out.input_ids)


def load_split(flores_dir: pathlib.Path, split: str, lang: str, skip: int | None = None):
    """Return (indices, src_en, refs_target, dev_lines, archive_hashes) for a split."""
    want_skip = PROMPT_EXAMPLES if (skip is None and split == "dev") else (0 if skip is None else skip)
    dev = {}
    hashes = {}
    for l in {lang, "eng"}:
        dev[l], hashes[f"dev_{l}"] = load_flores(flores_dir, "dev", l)
    if split == "dev":
        lines, h = dev[lang], hashes[f"dev_{lang}"]
        lines_en = dev["eng"]
    else:
        lines, h = load_flores(flores_dir, split, lang)
        lines_en, h_en = load_flores(flores_dir, split, "eng")
        hashes[f"{split}_{lang}"] = h
        hashes[f"{split}_eng"] = h_en
    idx = list(range(want_skip, len(lines)))
    assert len(lines_en) == len(lines), (split, lang, len(lines_en), len(lines))
    return idx, [lines_en[i] for i in idx], [lines[i] for i in idx], dev, hashes


def wrong_script(text: str, lang: str) -> bool:
    if lang not in ("ukr", "bul"):
        return False
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if not letters:
        return True
    cyr = sum(1 for c in letters if "CYRILLIC" in unicodedata.name(c, ""))
    return cyr / len(letters) < 0.5


def refusal_like(text: str) -> bool:
    t = text.strip().lower()
    if not t:
        return False
    return any(re.search(p, t) for p in REFUSAL_PATTERNS)


def hash_sentence(indices, srcs, refs, prompts):
    h = hashlib.sha256()
    for i, s, r, p in zip(indices, srcs, refs, prompts):
        h.update(f"{i}\0{sha256_text(s)}\0{sha256_text(r)}\0{p}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------- chrF++ statistics (sacrebleu, fast bootstrap)
def _chrf_metric(word_order: int = 2):
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=word_order)


def sentence_stats(hyps: list[str], refs: list[str], word_order: int = 2):
    """Per-sentence chrF++ [hyp,ref,match]*order statistics; corpus score is computed from their sum."""
    m = _chrf_metric(word_order)
    ref_cache = m._cache_references([refs])
    out = np.zeros((len(hyps), 3 * m.order), dtype=np.float64)
    for i, h in enumerate(hyps):
        out[i] = m._compute_segment_statistics(m._preprocess_segment(h), ref_cache[i])
    return out, m.order


def chrf_from_stats(stats: np.ndarray, order: int, word_order: int = 2) -> np.ndarray:
    """Vectorized sacrebleu CHRF._compute_f_score on stats [..., 3*order]."""
    stats = np.asarray(stats, dtype=np.float64)
    beta = 2.0
    factor = beta ** 2
    eps = 1e-16
    score = np.zeros(stats.shape[:-1], dtype=np.float64)
    avg_p = np.zeros_like(score)
    avg_r = np.zeros_like(score)
    eff = np.zeros_like(score)
    for i in range(order):
        n_hyp = stats[..., 3 * i]
        n_ref = stats[..., 3 * i + 1]
        n_match = stats[..., 3 * i + 2]
        prec = np.where(n_hyp > 0, n_match / np.maximum(n_hyp, 1), eps)
        rec = np.where(n_ref > 0, n_match / np.maximum(n_ref, 1), eps)
        denom = factor * prec + rec
        term = np.where(denom > 0, (1 + factor) * prec * rec / np.maximum(denom, eps), eps)
        score += term
        avg_p += prec
        avg_r += rec
        eff += (n_hyp > 0) & (n_ref > 0)
    avg_p = np.where(eff > 0, avg_p / np.maximum(eff, 1), 0.0)
    avg_r = np.where(eff > 0, avg_r / np.maximum(eff, 1), 0.0)
    denom = factor * avg_p + avg_r
    out = np.where(denom > 0, (1 + factor) * avg_p * avg_r / np.maximum(denom, eps), 0.0)
    return 100.0 * out


def corpus_chrf(hyps: list[str], refs: list[str], word_order: int = 2) -> float:
    from sacrebleu import corpus_chrf
    return float(corpus_chrf(hyps, [refs], word_order=word_order).score)


def chrf_signature(word_order: int = 2) -> str:
    import sacrebleu
    return f"chrF++ (sacrebleu {sacrebleu.__version__}, word_order={word_order}, beta=2)"


def sentence_chrf_losses(fp_hyps, cmp_hyps, refs, word_order: int = 2):
    s_fp, order = sentence_stats(fp_hyps, refs, word_order)
    s_cm, _ = sentence_stats(cmp_hyps, refs, word_order)
    a = chrf_from_stats(s_fp, order, word_order)
    b = chrf_from_stats(s_cm, order, word_order)
    return a - b, s_fp, s_cm


def draws_counts(rng, n: int, b: int = B):
    """[1+B, n] counts matrix; row 0 is the full sample; rows 1.. are paired sentence bootstraps."""
    idx = rng.integers(0, n, (b, n))
    C = np.zeros((b + 1, n), dtype=np.float64)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), n), idx.ravel()), 1.0)
    return C


def ci_from_draws(arr):
    arr = np.asarray(arr)
    x = arr[1:]
    return dict(point=float(arr[0]), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)))


# ---------------------------------------------------------------- gates (D-A17)
def _full_logits_b1(runner: HFRunner, seq: list[int], scheme: str | None = None):
    """B=1 full forward without cache: fp (scheme None) or one scheme through MainHook of bits_measure."""
    GEN.ensure_tenzo_attention(runner.model)
    runner.state.masks = None
    runner.state.hook = None if scheme is None else BM.MainHook([scheme], runner.device)
    inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
    with torch.no_grad():
        h = runner.inner(input_ids=inp, use_cache=False).last_hidden_state
        z = runner.logits(h)
    runner.state.hook = None
    return z


def _full_hidden_b1(runner: HFRunner, seq: list[int], scheme: str | None = None):
    """B=1 full forward without cache returning only hidden states (fp or scheme through MainHook)."""
    GEN.ensure_tenzo_attention(runner.model)
    runner.state.masks = None
    runner.state.hook = None if scheme is None else BM.MainHook([scheme], runner.device)
    inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
    try:
        with torch.no_grad():
            h = runner.inner(input_ids=inp, use_cache=False).last_hidden_state
    finally:
        runner.state.hook = None
    return h


def _cached_hidden_b1(runner: HFRunner, inp: torch.Tensor, scheme: str):
    """B=1 quantized-cache prefill returning hidden states only."""
    GEN.ensure_tenzo_attention(runner.model)
    q = GEN.make_quantizer(scheme)
    cache = GEN.QuantizedKVCache(config=runner.config, quantizer=q)
    with torch.no_grad():
        h = runner.inner(input_ids=inp, past_key_values=cache, use_cache=True).last_hidden_state
    del cache
    return h


def _chunked_kl_from_hidden(runner: HFRunner, h_fp: torch.Tensor, h_q: torch.Tensor, chunk: int = 64):
    """Per-token KL(fp || q) from hidden states, computing LM-head logits in fixed chunks of <=64 positions."""
    n = int(h_fp.shape[1]) - 1
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    out = []
    with torch.no_grad():
        for a in range(0, n, int(chunk)):
            b = min(a + int(chunk), n)
            z0 = runner.logits(h_fp[:, a:b, :])
            lp0 = torch.log_softmax(z0, -1)
            p0 = lp0.exp()
            del z0
            z1 = runner.logits(h_q[:, a:b, :])
            lp1 = torch.log_softmax(z1, -1)
            del z1
            out.append((p0 * (lp0 - lp1)).sum(-1)[0].cpu().numpy())
            del lp0, p0, lp1
    return np.concatenate(out)


def prefill_kl_relative_gate(mean_ours: float, mean_bits_measure: float, tol: float = 0.05):
    """Mean KL equivalence gate for prefill: |mean_ours / mean_bits_measure - 1| <= tol (same seq, B=1)."""
    mo, mr = float(mean_ours), float(mean_bits_measure)
    if not (np.isfinite(mo) and np.isfinite(mr)):
        rel = float("nan")
    elif mr == 0.0:
        rel = 0.0 if mo == 0.0 else float("inf")
    else:
        rel = abs(mo / mr - 1.0)
    ok = bool(np.isfinite(rel) and rel <= float(tol))
    return dict(ok=ok, rel_diff=float(rel), mean_rel_tol=float(tol))


def prefill_kl_pooled_gate(prompt_sums, tol: float = 0.05):
    """Pooled prefill KL gate: pooled_rel = sum KL_ours / sum KL_bits_measure - 1 over all prompt tokens.
    prompt_sums: iterable of (ours_token_sum, bits_measure_token_sum) per prompt."""
    pairs = [(float(a), float(b)) for a, b in prompt_sums]
    assert pairs, "no prompts for pooled prefill KL gate"
    rels = []
    for a, b in pairs:
        if not (np.isfinite(a) and np.isfinite(b)):
            rels.append(float("nan"))
        elif b == 0.0:
            rels.append(0.0 if a == 0.0 else float("inf"))
        else:
            rels.append(a / b - 1.0)
    sum_ours = sum(a for a, _ in pairs)
    sum_bm = sum(b for _, b in pairs)
    if not (np.isfinite(sum_ours) and np.isfinite(sum_bm)):
        pooled = float("nan")
    elif sum_bm == 0.0:
        pooled = 0.0 if sum_ours == 0.0 else float("inf")
    else:
        pooled = sum_ours / sum_bm - 1.0
    ok = bool(np.isfinite(pooled) and abs(pooled) <= float(tol))
    return dict(ok=ok, pooled_rel=float(pooled), rel_diff=float(abs(pooled)),
                prompt_rel=[float(x) for x in rels],
                sum_ours=float(sum_ours), sum_bits_measure=float(sum_bm),
                mean_rel_tol=float(tol), n_prompts=len(pairs))


def gate_prefill_kl(runner: HFRunner, seqs, scheme: str, meter=None, tol: float = 0.05,
                    reference_scheme: str | None = None):
    """Teacher-forced prefill through our cache must reproduce bits_measure.py pooled KL within 5% for u16/u8.

    `seqs` is a list of full prompts (e.g. 16 first dev prompts); a single list[int] is accepted as one prompt.
    Both sides use B=1 per prompt: the reference is a full forward with MainHook([reference_scheme]) on one row.
    Gate: |sum_tokens KL_ours / sum_tokens KL_bits_measure - 1| <= tol. Per-prompt rel, max_abs_diff and lengths
    are reported alongside and are not part of the gate. reference_scheme is for corrupted-data selftest."""
    ref_scheme = reference_scheme or scheme
    if not seqs:
        raise ValueError("gate_prefill_kl needs at least one sequence")
    if isinstance(seqs[0], int):
        seq_list = [list(seqs)]
    else:
        seq_list = [list(s) for s in seqs]
    prompt_records = []
    pairs = []
    max_diff_all = 0.0
    total_tokens = 0
    with torch.no_grad():
        for idx, seq in enumerate(seq_list):
            h_fp_ref = _full_hidden_b1(runner, seq, None)
            h_q_ref = _full_hidden_b1(runner, seq, ref_scheme)
            ref_kl = _chunked_kl_from_hidden(runner, h_fp_ref, h_q_ref, chunk=64)
            del h_fp_ref, h_q_ref
            inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
            h_fp = _cached_hidden_b1(runner, inp, "fp")
            h_q = _cached_hidden_b1(runner, inp, scheme)
            kl = _chunked_kl_from_hidden(runner, h_fp, h_q, chunk=64)
            del h_fp, h_q, inp
            diff_i = float(np.max(np.abs(kl - ref_kl))) if kl.size else 0.0
            mean_o, mean_r = float(kl.mean()), float(ref_kl.mean())
            if mean_r != 0.0:
                rel_i = mean_o / mean_r - 1.0
            else:
                rel_i = 0.0 if mean_o == 0.0 else float("inf")
            prompt_records.append(dict(i=idx, tokens=len(seq), n=int(kl.size),
                                       mean_ours=mean_o, mean_bits_measure=mean_r,
                                       rel=rel_i, max_abs_diff=diff_i))
            pairs.append((float(kl.sum()), float(ref_kl.sum())))
            total_tokens += int(kl.size)
            max_diff_all = max(max_diff_all, diff_i)
            del ref_kl, kl
    mg = prefill_kl_pooled_gate(pairs, tol)
    sum_ours, sum_bm = mg["sum_ours"], mg["sum_bits_measure"]
    mean_ours = sum_ours / total_tokens if total_tokens else 0.0
    mean_bm = sum_bm / total_tokens if total_tokens else 0.0
    return dict(ok=bool(mg["ok"]), pooled_rel=mg["pooled_rel"], rel_diff=mg["rel_diff"],
                max_abs_diff=max_diff_all, mean_ours=mean_ours, mean_bits_measure=mean_bm,
                sum_ours=sum_ours, sum_bits_measure=sum_bm,
                prompt_rel=mg["prompt_rel"], lengths=[len(s) for s in seq_list],
                prompts=prompt_records, n_prompts=len(seq_list), tokens=total_tokens,
                mean_rel_tol=mg["mean_rel_tol"], tol=tol, reference_batch=1)


def gate_prefill_fp(runner: HFRunner, seq: list[int], tol: float = 1e-5):
    """B=1 fp prefill parity: QuantizedKVCache(None) against the no-cache full forward on token log-probs."""
    with torch.no_grad():
        lref = _full_logits_b1(runner, seq, None)
        inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
        lours, _ = GEN.prefill_logits(runner, inp, "fp")
        tgt = torch.tensor(seq[1:], dtype=torch.long, device=lref.device)[:, None]
        lp_ref = torch.log_softmax(lref[0, :-1], -1).gather(1, tgt)[:, 0]
        lp_ours = torch.log_softmax(lours[0, :-1], -1).gather(1, tgt)[:, 0]
        diff = float((lp_ref - lp_ours).abs().max().cpu())
    return dict(ok=bool(diff < tol), max_abs_diff=diff, tol=tol, reference_batch=1)


def gate_regime_bf16_vs_legacy32(runner: HFRunner, seq: list[int], schemes=("u16", "u8"),
                                 min_ratio: float = 0.75, max_ratio: float = 1.35):
    """Descriptive bf16 vs legacy32 KL guard (same weights, same sequence, same B=2 meter batch): ratio in [0.75, 1.35]."""
    assert runner.regime in ("bf16", "bf16_kv32"), f"regime guard needs bf16 or bf16_kv32 runner, got {runner.regime}"
    schemes = [s for s in schemes if s.startswith("u")]
    meter = BM.Meter(runner, 64)
    res = {s: {} for s in schemes}
    with torch.no_grad():
        for sch in schemes:
            w = meter.window(seq, ["fp", sch], BM.MainHook(["fp", sch], runner.device))
            res[sch]["mean_kl_bf16"] = float(w["kl"][0].mean())
    runner.enter_legacy32()
    try:
        with torch.no_grad():
            for sch in schemes:
                w = meter.window(seq, ["fp", sch], BM.MainHook(["fp", sch], runner.device))
                res[sch]["mean_kl_legacy32"] = float(w["kl"][0].mean())
    finally:
        runner.exit_legacy32()
    ok = True
    for sch in schemes:
        a, b = res[sch]["mean_kl_bf16"], res[sch]["mean_kl_legacy32"]
        ratio = a / b if b > 0 else float("nan")
        good = bool(np.isfinite(ratio) and min_ratio <= ratio <= max_ratio)
        res[sch].update(ratio=ratio, in_range=good)
        ok = ok and good
    return dict(ok=bool(ok), min_ratio=min_ratio, max_ratio=max_ratio, schemes=res)


def gate_no_double_quant(runner: HFRunner, seq: list[int], scheme: str):
    """Saved K/V must not be re-quantized on later decode steps; quantizer is called once per new token per layer."""
    ensure = GEN.ensure_tenzo_attention(runner.model)
    q = GEN.make_quantizer(scheme)
    cache = GEN.QuantizedKVCache(config=runner.config, quantizer=q)
    inp = torch.tensor([seq], dtype=torch.long, device=runner.device)
    with torch.no_grad():
        out = runner.inner(input_ids=inp, past_key_values=cache, use_cache=True)
        n_layers = len(cache.layers)
        before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        tok = runner.logits(out.last_hidden_state)[:, -1, :].argmax(-1, keepdim=True)
        _ = runner.inner(input_ids=tok, past_key_values=cache, use_cache=True)
        prefix_ok = True
        max_prefix_diff = 0.0
        for (kb, vb), layer in zip(before, cache.layers):
            # sliding-window layers may drop oldest token(s) when the new token pushes past the window
            drop = max(0, kb.shape[-2] + 1 - layer.keys.shape[-2])
            klen = kb.shape[-2] - drop
            vlen = vb.shape[-2] - drop
            if klen > 0 and vlen > 0:
                d = max(float((layer.keys[:, :, :klen, :] - kb[:, :, drop:, :]).abs().max()),
                        float((layer.values[:, :, :vlen, :] - vb[:, :, drop:, :]).abs().max()))
            else:
                d = 0.0
            max_prefix_diff = max(max_prefix_diff, d)
            prefix_ok &= d == 0.0
        expected_calls = n_layers * 2
        expected_tokens = n_layers * (len(seq) + 1)
        calls_ok = (q.calls == expected_calls) and (q.tokens == expected_tokens)
        # double quantization is actually detectable on this tensor distribution
        x = torch.randn(1, 2, len(seq), 64, generator=torch.Generator().manual_seed(1))
        once = q._q(x)
        twice = q._q(once)
        detectable = float((once - twice).abs().max()) > 0
    ok = bool(prefix_ok and calls_ok and detectable)
    return dict(ok=ok, prefix_ok=prefix_ok, max_prefix_diff=max_prefix_diff, calls=q.calls, expected_calls=expected_calls,
                tokens=q.tokens, expected_tokens=expected_tokens, double_quant_detectable=detectable)


def reference_generate(runner: HFRunner, prompts_ids: list[list[int]], max_new_tokens: int, pad_id: int,
                       eos_ids: list[int], stop_on_newline_ids: list[int] | None = None):
    """HF model.generate (greedy, eager attention) on the same prompts, for the fp parity gate."""
    model = runner.model
    old_impl = model.config._attn_implementation
    old_lm_fwd = None
    lm = model.get_output_embeddings()
    if runner.regime != "fp32" and lm is not None:
        old_lm_fwd = lm.forward

        def lm_fwd(h):
            return runner.logits(h).to(h.dtype)
        lm.forward = lm_fwd
    model.set_attn_implementation("eager")
    w = model.get_input_embeddings().weight
    try:
        ids, attn, _ = GEN.left_pad_batch(prompts_ids, pad_id, device=runner.device)
        T = ids.shape[1]
        eos = list(eos_ids)
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos if eos else None)
        out = model.generate(input_ids=ids, attention_mask=attn, **gen_cfg)
        res = []
        for i, p in enumerate(prompts_ids):
            got = out[i, T:].tolist()
            # trim at first eos if generate returned it
            for j, t in enumerate(got):
                if t in eos:
                    got = got[:j + 1]
                    break
                if stop_on_newline_ids and t in stop_on_newline_ids:
                    got = got[:j + 1]
                    break
            res.append(got)
        return res
    finally:
        model.set_attn_implementation(old_impl)
        if old_lm_fwd is not None:
            lm.forward = old_lm_fwd


def gate_fp_parity(runner: HFRunner, prompts_ids: list[list[int]], tokenizer, max_new_tokens: int = 16,
                   pad_id: int = 0, eos_ids: list[int] | None = None):
    """Generation without compression through our cache must be byte-identical to model.generate."""
    eos_ids = eos_ids if eos_ids is not None else ([tokenizer.eos_token_id] if tokenizer is not None and tokenizer.eos_token_id is not None else [])
    pad = pad_id if pad_id is not None else 0
    ours = GEN.generate_batch(runner, tokenizer, prompts_ids, scheme="fp", max_new_tokens=max_new_tokens,
                              batch_size=len(prompts_ids), stop_on_newline=False, eos_token_ids=eos_ids, pad_id=pad)
    ref = reference_generate(runner, prompts_ids, max_new_tokens, pad, eos_ids)
    ok = all(a["ids"] == b for a, b in zip(ours, ref))
    diffs = [max((abs(x - y) for x, y in zip(a["ids"], b)), default=0) for a, b in zip(ours, ref)]
    return dict(ok=bool(ok), ours=[a["ids"] for a in ours], reference=ref, max_token_diff=max(diffs or [0]))


BATCH_KL_THRESHOLD = 0.05
HARM_RATIO_MIN = 0.75
HARM_RATIO_MAX = 1.33


def _batch_gate_mode(mode: str | None = None) -> str:
    val = str(mode or os.environ.get("DA17_BATCH_GATE_MODE") or "harm_equivalence").lower()
    if val in ("harm", "harm_equivalence", "equality"):
        return "harm_equivalence"
    if val in ("kl", "padding", "teacher_forced_kl"):
        return "kl"
    raise ValueError(f"unknown batch gate mode: {mode!r}")


def harm_equivalence_from_logits(fp_batch_logits, scheme_batch_logits, fp_single_logits,
                                 scheme_single_logits, min_ratio: float = HARM_RATIO_MIN,
                                 max_ratio: float = HARM_RATIO_MAX):
    """Harm-equivalence gate: mean_tok KL(fp||scheme, batch) / mean_tok KL(fp||scheme, single) in [0.75, 1.33]."""
    assert fp_batch_logits.shape == scheme_batch_logits.shape == fp_single_logits.shape == scheme_single_logits.shape
    n = int(fp_batch_logits.shape[0])
    assert n > 0, "no teacher-forced tokens"
    with torch.no_grad():
        lp_fb = torch.log_softmax(fp_batch_logits.double(), dim=-1)
        lp_sb = torch.log_softmax(scheme_batch_logits.double(), dim=-1)
        lp_fs = torch.log_softmax(fp_single_logits.double(), dim=-1)
        lp_ss = torch.log_softmax(scheme_single_logits.double(), dim=-1)
        kl_b = (lp_fb.exp() * (lp_fb - lp_sb)).sum(-1)
        kl_s = (lp_fs.exp() * (lp_fs - lp_ss)).sum(-1)
        kl_diag = (lp_ss.exp() * (lp_ss - lp_sb)).sum(-1)
        mean_b = float(kl_b.mean().item())
        mean_s = float(kl_s.mean().item())
        mean_diag = float(kl_diag.mean().item())
    ratio = (mean_b / mean_s) if mean_s > 0 else None
    ok = bool(np.isfinite(mean_b) and np.isfinite(mean_s) and mean_s > 0
              and ratio is not None and min_ratio <= ratio <= max_ratio)
    return dict(ok=ok, ratio=ratio, kl_fp_batch_mean=mean_b, kl_fp_single_mean=mean_s,
                kl_single_batch_mean=mean_diag, min_ratio=float(min_ratio), max_ratio=float(max_ratio),
                tokens=n)


def batch_kl_gate_from_logits(single_logits, batch_logits, fp_logits, threshold: float = BATCH_KL_THRESHOLD):
    """Gate krok 3 for u<L>: mean_tok KL(single || batch) <= threshold * mean_tok KL(fp || scheme_single).

    All three tensors are logits [N, V] on the same teacher-forced tokens/positions; fp_logits is the
    uncompressed single-sequence pass on the scheme's single-generated continuation.
    """
    assert single_logits.shape == batch_logits.shape == fp_logits.shape, (
        single_logits.shape, batch_logits.shape, fp_logits.shape)
    n = int(single_logits.shape[0])
    assert n > 0, "no teacher-forced tokens"
    with torch.no_grad():
        lp_s = torch.log_softmax(single_logits.double(), dim=-1)
        lp_b = torch.log_softmax(batch_logits.double(), dim=-1)
        lp_f = torch.log_softmax(fp_logits.double(), dim=-1)
        kl_sb = (lp_s.exp() * (lp_s - lp_b)).sum(-1)
        kl_fs = (lp_f.exp() * (lp_f - lp_s)).sum(-1)
        mean_sb = float(kl_sb.mean().item())
        mean_fs = float(kl_fs.mean().item())
    thresh_kl = threshold * mean_fs
    ok = bool(np.isfinite(mean_sb) and np.isfinite(mean_fs) and mean_sb <= thresh_kl)
    ratio = (mean_sb / mean_fs) if mean_fs > 0 else None
    return dict(ok=ok, kl_single_batch_mean=mean_sb, kl_fp_scheme_mean=mean_fs,
                threshold_frac=float(threshold), threshold_kl=float(thresh_kl),
                ratio=ratio, tokens=n)


def _output_diff_stats(batch_ids, single_ids):
    """Diagnostic only: fraction of differing outputs and first differing token position (0-based)."""
    diff_outputs = 0
    first_positions = []
    for b, s in zip(batch_ids, single_ids):
        if b != s:
            diff_outputs += 1
            n = min(len(b), len(s))
            pos = next((j for j in range(n) if b[j] != s[j]), n)
            first_positions.append(pos)
    first = min(first_positions) if first_positions else None
    total = len(batch_ids)
    return dict(diff_outputs=diff_outputs, diff_outputs_fraction=(diff_outputs / total if total else 0.0),
                first_diff_position=first, first_diff_positions=first_positions)


@torch.no_grad()
def _teacher_forced_logits(runner: HFRunner, seqs: list[list[int]], select_positions: list[list[int]],
                           scheme: str, pad_id: int):
    """One teacher-forced prefill of `seqs` (left-padded within this call), returning logits at
    select_positions per row as [B, max_c, V] fp64 and a valid-position mask [B, max_c]."""
    B = len(seqs)
    assert B == len(select_positions) and B > 0
    max_c = max(len(p) for p in select_positions)
    assert max_c > 0
    T = max(len(s) for s in seqs)
    ids = torch.full((B, T), pad_id, dtype=torch.long, device=runner.device)
    attn = torch.zeros((B, T), dtype=torch.long, device=runner.device)
    for b, s in enumerate(seqs):
        if s:
            off = T - len(s)
            ids[b, off:] = torch.tensor(s, dtype=torch.long, device=runner.device)
            attn[b, off:] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    GEN.ensure_tenzo_attention(runner.model)
    q = GEN.make_quantizer(scheme)
    cache = GEN.QuantizedKVCache(config=runner.config, quantizer=q)
    out = runner.inner(input_ids=ids, attention_mask=attn, position_ids=pos,
                       past_key_values=cache, use_cache=True)
    h = out.last_hidden_state
    hsel = torch.zeros(B, max_c, h.shape[-1], dtype=h.dtype, device=h.device)
    valid = torch.zeros(B, max_c, dtype=torch.bool)
    for b, inds in enumerate(select_positions):
        if not inds:
            continue
        off = T - len(seqs[b])
        idx = torch.tensor([off + i for i in inds], dtype=torch.long, device=h.device)
        hsel[b, :len(inds)] = h[b, idx]
        valid[b, :len(inds)] = True
    V = int(runner.lm_w.shape[0])
    z = torch.zeros(B, max_c, V, dtype=torch.float64)
    for b in range(B):
        zb = runner.logits(hsel[b:b + 1])[0].detach().cpu()
        z[b] = zb
        del zb
    del out, h, hsel, cache
    return z, valid


@torch.no_grad()
def teacher_forcing_batch_kl(runner: HFRunner, prompts_ids: list[list[int]], single_ids: list[list[int]],
                             scheme: str, pad_id: int, batch_size: int):
    """Teacher-force the single-generated continuations both singly (B=1) and in batches of batch_size,
    and compare mean_tok KL(single || batch) with 0.05 * mean_tok KL(fp || scheme_single)."""
    items = []
    for prompt, cont in zip(prompts_ids, single_ids):
        if not cont:
            continue
        full = list(prompt) + list(cont)
        sel = [len(prompt) - 1 + j for j in range(len(cont))]
        items.append((full, sel))
    if not items:
        raise AssertionError("teacher forcing got no continuation tokens")
    B_eff = max(1, int(batch_size))
    total_tokens = 0
    sum_sb = 0.0
    sum_fs = 0.0
    for start in range(0, len(items), B_eff):
        chunk = items[start:start + B_eff]
        c_seqs = [x[0] for x in chunk]
        c_sel = [x[1] for x in chunk]
        z_b, _valid = _teacher_forced_logits(runner, c_seqs, c_sel, scheme, pad_id)
        for local, (full, sel) in enumerate(chunk):
            n = len(sel)
            z_s, _ = _teacher_forced_logits(runner, [full], [sel], scheme, pad_id)
            z_f, _ = _teacher_forced_logits(runner, [full], [sel], "fp", pad_id)
            zs = z_s[0, :n, :]
            zb = z_b[local, :n, :]
            zf = z_f[0, :n, :]
            g = batch_kl_gate_from_logits(zs, zb, zf, BATCH_KL_THRESHOLD)
            total_tokens += n
            sum_sb += g["kl_single_batch_mean"] * n
            sum_fs += g["kl_fp_scheme_mean"] * n
            del z_s, z_f, zs, zb, zf, g
        del z_b, _valid
    mean_sb = sum_sb / total_tokens
    mean_fs = sum_fs / total_tokens
    thresh_kl = BATCH_KL_THRESHOLD * mean_fs
    ok = bool(np.isfinite(mean_sb) and np.isfinite(mean_fs) and mean_sb <= thresh_kl)
    ratio = (mean_sb / mean_fs) if mean_fs > 0 else None
    return dict(ok=ok, kl_single_batch_mean=mean_sb, kl_fp_scheme_mean=mean_fs,
                threshold_frac=float(BATCH_KL_THRESHOLD), threshold_kl=float(thresh_kl),
                ratio=ratio, tokens=int(total_tokens), batch_size=B_eff,
                fp_reference="teacher_forced_single", scheme_mode="teacher_forced_single_vs_batch")


@torch.no_grad()
def harm_equivalence_batch_kl(runner: HFRunner, prompts_ids: list[list[int]], fp_single_ids: list[list[int]],
                              schemes: list[str], pad_id: int, batch_size: int):
    """Teacher-force the single-generated fp continuations through fp and each u<L> scheme both
    singly (B=1) and in batches of batch_size; check harm ratio KL(fp||scheme, batch)/KL(fp||scheme, single)
    in [0.75, 1.33]; also return diagnostic mean KL(scheme single || scheme batch) per scheme."""
    items = []
    for prompt, cont in zip(prompts_ids, fp_single_ids):
        if not cont:
            continue
        full = list(prompt) + list(cont)
        sel = [len(prompt) - 1 + j for j in range(len(cont))]
        items.append((full, sel))
    if not items:
        raise AssertionError("harm equivalence got no fp continuation tokens")
    B_eff = max(1, int(batch_size))
    acc = {s: dict(tokens=0, sum_b=0.0, sum_s=0.0, sum_diag=0.0) for s in schemes}
    for start in range(0, len(items), B_eff):
        chunk = items[start:start + B_eff]
        c_seqs = [x[0] for x in chunk]
        c_sel = [x[1] for x in chunk]
        z_fb, _ = _teacher_forced_logits(runner, c_seqs, c_sel, "fp", pad_id)
        z_fs_list = []
        for full, sel in chunk:
            n = len(sel)
            z_fs, _ = _teacher_forced_logits(runner, [full], [sel], "fp", pad_id)
            z_fs_list.append(z_fs[0, :n, :].clone())
            del z_fs
        for s in schemes:
            z_sb_s, _ = _teacher_forced_logits(runner, c_seqs, c_sel, s, pad_id)
            for local, (full, sel) in enumerate(chunk):
                n = len(sel)
                z_ss, _ = _teacher_forced_logits(runner, [full], [sel], s, pad_id)
                g = harm_equivalence_from_logits(z_fb[local, :n, :], z_sb_s[local, :n, :],
                                                 z_fs_list[local], z_ss[0, :n, :])
                acc[s]["tokens"] += n
                acc[s]["sum_b"] += g["kl_fp_batch_mean"] * n
                acc[s]["sum_s"] += g["kl_fp_single_mean"] * n
                acc[s]["sum_diag"] += g["kl_single_batch_mean"] * n
                del z_ss, g
            del z_sb_s
        del z_fb, z_fs_list
    out = {}
    for s in schemes:
        n = acc[s]["tokens"]
        mean_b = acc[s]["sum_b"] / n
        mean_s = acc[s]["sum_s"] / n
        mean_diag = acc[s]["sum_diag"] / n
        ratio = (mean_b / mean_s) if mean_s > 0 else None
        ok = bool(np.isfinite(mean_b) and np.isfinite(mean_s) and mean_s > 0
                  and ratio is not None and HARM_RATIO_MIN <= ratio <= HARM_RATIO_MAX)
        out[s] = dict(ok=ok, ratio=ratio, kl_fp_batch_mean=mean_b, kl_fp_single_mean=mean_s,
                      kl_single_batch_mean=mean_diag, min_ratio=HARM_RATIO_MIN, max_ratio=HARM_RATIO_MAX,
                      tokens=int(n), batch_size=B_eff, fp_reference="teacher_forced_fp_single_continuations")
    return out


def gate_batch_and_repro(runner: HFRunner, tokenizer, prompts_ids: list[list[int]],
                         schemes=("fp", "u16", "u8"), max_new_tokens: int = 32,
                         pad_id: int = 0, eos_ids: list[int] | None = None,
                         batch_size: int | None = None, mode: str | None = None):
    """Reader gate: fp batch == single bytewise; every scheme's repeat is byte-identical.
    Part 3 for u16/u8 has two prepared modes:
      harm_equivalence (default): on single fp continuations, mean_tok KL(fp||scheme, batch) /
        mean_tok KL(fp||scheme, single) in [0.75, 1.33]; KL(scheme single||batch) and diff outputs
        are diagnostics only.
      kl: old 41df5a69 gate, mean_tok KL(scheme single||scheme batch) <= 0.05 * mean_tok KL(fp||scheme single)."""
    gate_mode = _batch_gate_mode(mode)
    pad = pad_id if pad_id is not None else 0
    eos = eos_ids if eos_ids is not None else ([tokenizer.eos_token_id] if tokenizer is not None and tokenizer.eos_token_id is not None else [])
    B_eff = len(prompts_ids) if batch_size is None else max(1, int(batch_size))
    details = {}
    ok = True
    generated = {}
    for sch in schemes:
        b1 = GEN.generate_batch(runner, tokenizer, prompts_ids, scheme=sch, max_new_tokens=max_new_tokens,
                                batch_size=B_eff, stop_on_newline=True, eos_token_ids=eos, pad_id=pad)
        b2 = GEN.generate_batch(runner, tokenizer, prompts_ids, scheme=sch, max_new_tokens=max_new_tokens,
                                batch_size=B_eff, stop_on_newline=True, eos_token_ids=eos, pad_id=pad)
        singles = [GEN.generate_batch(runner, tokenizer, [p], scheme=sch, max_new_tokens=max_new_tokens, batch_size=1,
                                      stop_on_newline=True, eos_token_ids=eos, pad_id=pad)[0] for p in prompts_ids]
        batch_ids = [r["ids"] for r in b1]
        single_ids = [r["ids"] for r in singles]
        same_batch = batch_ids == single_ids
        same_repro = json.dumps(b1, sort_keys=True, ensure_ascii=False) == json.dumps(b2, sort_keys=True, ensure_ascii=False)
        diffs = _output_diff_stats(batch_ids, single_ids)
        generated[sch] = dict(batch_ids=batch_ids, single_ids=single_ids, same_batch=same_batch,
                              same_repro=same_repro, diffs=diffs)
        details[sch] = dict(batch_equals_single=bool(same_batch), reproducible=bool(same_repro),
                            batch_ids=batch_ids, single_ids=single_ids, **diffs)

    u_schemes = [s for s in schemes if s.startswith("u") and s[1:].isdigit()]
    fp_single_ids = generated.get("fp", {}).get("single_ids")
    if gate_mode == "harm_equivalence" and u_schemes and fp_single_ids is None:
        fp_single_ids = [GEN.generate_batch(runner, tokenizer, [p], scheme="fp", max_new_tokens=max_new_tokens,
                                            batch_size=1, stop_on_newline=True, eos_token_ids=eos, pad_id=pad)[0]["ids"]
                         for p in prompts_ids]
    harm = None
    if gate_mode == "harm_equivalence" and u_schemes:
        harm = harm_equivalence_batch_kl(runner, prompts_ids, fp_single_ids, u_schemes, pad, B_eff)

    for sch in schemes:
        g = generated[sch]
        same_batch, same_repro, batch_ids, single_ids = g["same_batch"], g["same_repro"], g["batch_ids"], g["single_ids"]
        detail = details[sch]
        if sch.startswith("u") and sch[1:].isdigit():
            if gate_mode == "harm_equivalence":
                h = harm[sch]
                gate_ok = bool(same_repro and h["ok"])
                detail.update(
                    mode="harm_equivalence", gate_ok=gate_ok, teacher_forcing=h,
                    kl_single_batch_mean=h["kl_single_batch_mean"],
                    kl_fp_scheme_batch_mean=h["kl_fp_batch_mean"],
                    kl_fp_scheme_single_mean=h["kl_fp_single_mean"],
                    kl_fp_scheme_mean=h["kl_fp_single_mean"],
                    harm_ratio=h["ratio"], min_ratio=HARM_RATIO_MIN, max_ratio=HARM_RATIO_MAX,
                    teacher_forcing_tokens=h["tokens"],
                    kl_single_batch_basis="scheme single vs batch on fp single continuations")
            else:
                tf = teacher_forcing_batch_kl(runner, prompts_ids, single_ids, sch, pad, B_eff)
                gate_ok = bool(same_repro and tf["ok"])
                detail.update(mode="teacher_forcing_kl", teacher_forcing=tf,
                              kl_single_batch_mean=tf["kl_single_batch_mean"],
                              kl_fp_scheme_mean=tf["kl_fp_scheme_mean"],
                              threshold_kl=tf["threshold_kl"], kl_ratio=tf["ratio"],
                              teacher_forcing_tokens=tf["tokens"], gate_ok=gate_ok)
        else:
            gate_ok = bool(same_batch and same_repro)
            detail.update(mode="byte_identity", gate_ok=gate_ok)
        ok = ok and gate_ok
    out = dict(ok=bool(ok), schemes=list(schemes), batch_size=B_eff, mode=gate_mode, details=details)
    if gate_mode == "harm_equivalence":
        out.update(harm_ratio_min=HARM_RATIO_MIN, harm_ratio_max=HARM_RATIO_MAX)
    else:
        out.update(threshold_frac=BATCH_KL_THRESHOLD)
    return out


# ---------------------------------------------------------------- run command
def resolve_model(name: str, model_dir: str | None):
    if model_dir:
        return model_dir, None, name
    assert name in BM.MODELS, f"unknown model {name}"
    repo, rev, group, family, pool = BM.MODELS[name]
    return repo, rev, name


def load_model_and_tokenizer(name: str, model_dir: str | None, device: str, regime: str, threads: int, log=print,
                             device_map=None):
    repo, rev, short = resolve_model(name, model_dir)
    kw = dict(local_files_only=bool(model_dir))
    tok_dir = model_dir or repo
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, revision=None if model_dir else rev, **kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token
    tokenizer.padding_side = "left"
    runner = HFRunner(model_dir or repo, device=device, dtype=regime, threads=threads or None,
                      device_map=device_map, revision=None if model_dir else rev, local_files_only=bool(model_dir), log=log)
    return runner, tokenizer


TIME_LIMIT_EXIT = 42


class TimeLimitReached(Exception):
    """Raised at a chunk boundary when --max-seconds is reached; partial progress is saved."""


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _partial_path(cell: pathlib.Path) -> pathlib.Path:
    return cell / ".partial.jsonl"


def _write_partial(cell: pathlib.Path, header: dict, rows: list[dict]) -> None:
    h = dict(header)
    h["_da17_partial"] = 1
    lines = [json.dumps(h, ensure_ascii=False, separators=(",", ":"))]
    lines += [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
    _atomic_write_text(_partial_path(cell), "\n".join(lines) + "\n")


def _load_partial(cell: pathlib.Path, header: dict, idx: list[int], prompts: list[str]) -> tuple[list[dict], int] | None:
    p = _partial_path(cell)
    if not p.exists():
        return None
    try:
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError("empty file")
        h = json.loads(lines[0])
        rows = [json.loads(ln) for ln in lines[1:]]
    except Exception as e:
        raise RuntimeError(f"partial checkpoint unreadable or malformed ({p}): {e}") from e
    if not isinstance(h, dict) or h.get("_da17_partial") != 1:
        raise RuntimeError(f"partial checkpoint header missing/invalid ({p})")
    for key in ("model", "scheme", "lang", "split", "regime", "sentence_set_sha256", "n_sentences",
                "gpu_name", "package_id", "code_commit"):
        if h.get(key) != header.get(key):
            raise RuntimeError(f"partial checkpoint mismatch for {key} ({p}): {h.get(key)!r} != {header.get(key)!r}")
    if len(rows) > len(idx):
        raise RuntimeError(f"partial checkpoint has more rows than sentences ({p}): {len(rows)} > {len(idx)}")
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            raise RuntimeError(f"partial checkpoint row {pos} is not an object ({p})")
        if row.get("index") != int(idx[pos]):
            raise RuntimeError(f"partial checkpoint index prefix mismatch at {pos} ({p}): {row.get('index')!r} != {int(idx[pos])}")
        if row.get("prompt_sha256") != sha256_text(prompts[pos]):
            raise RuntimeError(f"partial checkpoint prompt hash mismatch at {pos} ({p})")
    return rows, int(h.get("restarts", 0)) + 1


def generate_cells(runner, tokenizer, model_name, langs, split, flores_dir, out_root, schemes, max_new_tokens=MAX_NEW_TOKENS,
                   batch_size=1, regime="legacy32", device="cuda", limit=0, prompt_examples=PROMPT_EXAMPLES, log=print,
                   gate_only=False, checkpoint_every=0, max_seconds=None, clock=None, package_id=None, code_commit=None,
                   batch_gate_mode=None):
    flores_dir = pathlib.Path(flores_dir).expanduser()
    out_root = pathlib.Path(out_root)
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be >= 0")
    now = clock or time.monotonic
    t_start = now()
    deadline = (t_start + max_seconds) if (max_seconds is not None and max_seconds > 0) else None
    log(f"[D-A17] {model_name} {split} langs={langs} schemes={schemes} regime={regime} device={device}")
    # Load dev once for few-shot examples
    data = {}
    for lang in langs:
        idx, srcs, refs, dev, hashes = load_split(flores_dir, split, lang, skip=(prompt_examples if split == "dev" else 0))
        if limit:
            idx, srcs, refs = idx[:limit], srcs[:limit], refs[:limit]
        prompts = [build_prompt(dev, lang, s, prompt_examples) for s in srcs]
        prompt_ids = [tokenize_prompt(tokenizer, p) for p in prompts]
        assert all(len(p) > 0 for p in prompt_ids)
        max_pos = getattr(runner.config.get_text_config(), "max_position_embeddings", None)
        assert max_pos is None or max(len(p) for p in prompt_ids) < max_pos, (lang, max(len(p) for p in prompt_ids), max_pos)
        data[lang] = dict(idx=idx, srcs=srcs, refs=refs, prompts=prompts, prompt_ids=prompt_ids,
                          hashes=hashes, dev=dev)
        log(f"  {lang}: {len(idx)} sentences, prompt tokens max {max(len(p) for p in prompt_ids)}")

    # Pre-generation gates for each compressed scheme (on a short real sequence) and fp parity once
    gates = {}
    seq_gate = data[langs[0]]["prompt_ids"][0][:min(64, len(data[langs[0]]["prompt_ids"][0]))]
    dev_lines_gate = data[langs[0]].get("dev") or {}
    gate_kl_srcs = list(dev_lines_gate.get("eng", []))[prompt_examples:prompt_examples + 16]
    if gate_kl_srcs:
        gate_kl_prompt_ids = [tokenize_prompt(tokenizer, build_prompt(dev_lines_gate, langs[0], s, prompt_examples))
                              for s in gate_kl_srcs]
    else:
        gate_kl_prompt_ids = data[langs[0]]["prompt_ids"][:16]
    log(f"  prefill KL gate prompts: {len(gate_kl_prompt_ids)} dev prompts, lengths={[len(x) for x in gate_kl_prompt_ids]}")
    meter = BM.Meter(runner, 64)
    gfp = gate_prefill_fp(runner, seq_gate)
    log(f"  gate prefill fp (B=1): {gfp}")
    gates["fp_prefill"] = gfp
    assert gfp["ok"], f"fp prefill parity gate failed: {gfp}"
    if regime in ("bf16", "bf16_kv32"):
        grc = gate_regime_bf16_vs_legacy32(runner, seq_gate, tuple(x for x in ("u16", "u8") if x in schemes))
        log(f"  gate {regime} vs legacy32: {grc}")
        gates["regime_check"] = grc
        assert grc["ok"], f"{regime} vs legacy32 KL guard failed: {grc}"
    for sch in schemes:
        if sch.startswith("u"):
            g = gate_prefill_kl(runner, gate_kl_prompt_ids, sch, meter=meter)
            log(f"  gate prefill KL {sch}: {g}")
            gates[f"prefill_kl_{sch}"] = g
            assert g["ok"], f"prefill KL gate failed for {sch}: {g}"
            g2 = gate_no_double_quant(runner, seq_gate, sch)
            log(f"  gate no-double-quant {sch}: {g2}")
            gates[f"no_double_quant_{sch}"] = g2
            assert g2["ok"], f"no-double-quant gate failed for {sch}: {g2}"
    sig = chrf_signature()
    runner_info = runner.info()
    gpu_name = (torch.cuda.get_device_name(0) if str(device).startswith("cuda") and torch.cuda.is_available() else str(device))
    if gate_only:
        gate_dir = out_root / split / model_name
        gate_dir.mkdir(parents=True, exist_ok=True)
        gate_meta = dict(experiment="D-A17", model=model_name, split=split, regime=regime, device=device,
                         gate_only=True, gates=gates, runner_info=runner_info, gpu_name=gpu_name)
        (gate_dir / "meta_gate.json").write_text(json.dumps(gate_meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(gate_meta, ensure_ascii=False), flush=True)
        return gates
    if "fp" in schemes:
        eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        pids = data[langs[0]]["prompt_ids"][:2]
        gpar = gate_fp_parity(runner, pids, tokenizer, max_new_tokens=min(16, max_new_tokens),
                              pad_id=tokenizer.pad_token_id, eos_ids=eos)
        log(f"  gate fp parity: {gpar['ok']} max_token_diff={gpar['max_token_diff']}")
        gates["fp_parity"] = gpar
        assert gpar["ok"], f"fp generation parity gate failed: {gpar}"

    if len(data[langs[0]]["prompt_ids"]) >= 4:
        bschemes = [x for x in ("fp", "u16", "u8") if x in schemes]
        if bschemes:
            eff_mode = _batch_gate_mode(batch_gate_mode)
            if eff_mode == "harm_equivalence":
                n_gate = 32 if not limit else max(4, min(32, int(limit)))
                dev_lines = data[langs[0]].get("dev") or {}
                gate_srcs = list(dev_lines.get("eng", []))[prompt_examples:prompt_examples + n_gate]
                if not gate_srcs:
                    gate_srcs = data[langs[0]]["srcs"][:n_gate]
                gate_prompts = [build_prompt(dev_lines, langs[0], s, prompt_examples) for s in gate_srcs]
                gate_prompt_ids = [tokenize_prompt(tokenizer, p) for p in gate_prompts]
                gate_new = min(32, max_new_tokens)
            else:
                gate_prompt_ids = data[langs[0]]["prompt_ids"][:4]
                gate_new = min(16, max_new_tokens)
            eos_g = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
            gbr = gate_batch_and_repro(runner, tokenizer, gate_prompt_ids, schemes=bschemes,
                                       max_new_tokens=gate_new, pad_id=tokenizer.pad_token_id, eos_ids=eos_g,
                                       batch_size=batch_size, mode=eff_mode)
            summary = {sch: {k: d.get(k) for k in (
                "mode", "gate_ok", "reproducible", "batch_equals_single", "diff_outputs", "diff_outputs_fraction",
                "first_diff_position", "kl_single_batch_mean", "kl_fp_scheme_mean",
                "kl_fp_scheme_batch_mean", "kl_fp_scheme_single_mean", "harm_ratio",
                "threshold_kl", "kl_ratio")}
                for sch, d in gbr["details"].items()}
            log(f"  gate batch/repro: {gbr['ok']} mode={gbr.get('mode')} batch_size={gbr['batch_size']} "
                f"prompts={len(gate_prompt_ids)} max_new_tokens={gate_new} {json.dumps(summary, sort_keys=True)}")
            gates["batch_repro"] = gbr
            assert gbr["ok"], f"batch/reproducibility gate failed: {gbr}"
    for sch in schemes:
        for lang in langs:
            d = data[lang]
            cell = out_root / split / model_name / sch / lang
            ssha = hash_sentence(d["idx"], d["srcs"], d["refs"], d["prompts"])
            if (cell / "outputs.jsonl").exists() and (cell / "meta.json").exists():
                old_meta = json.loads((cell / "meta.json").read_text(encoding="utf-8"))
                outputs_raw = (cell / "outputs.jsonl").read_text(encoding="utf-8")
                mismatches = []
                if old_meta.get("gpu_name") != gpu_name:
                    mismatches.append(f"gpu_name {old_meta.get('gpu_name')!r} != {gpu_name!r}")
                if package_id is not None and old_meta.get("package_id") != package_id:
                    mismatches.append(f"package_id {old_meta.get('package_id')!r} != {package_id!r}")
                if code_commit is not None and old_meta.get("code_commit") != code_commit:
                    mismatches.append(f"code_commit {old_meta.get('code_commit')!r} != {code_commit!r}")
                if old_meta.get("regime") != regime:
                    mismatches.append(f"regime {old_meta.get('regime')!r} != {regime!r}")
                if old_meta.get("outputs_sha256") and sha256_text(outputs_raw) != old_meta.get("outputs_sha256"):
                    mismatches.append("outputs_sha256 mismatch")
                if old_meta.get("n_sentences") != len(d["idx"]):
                    mismatches.append(f"n_sentences {old_meta.get('n_sentences')} != {len(d['idx'])}")
                if old_meta.get("sentence_set_sha256") != ssha:
                    mismatches.append("sentence_set_sha256 mismatch")
                if mismatches:
                    raise RuntimeError(f"completed cell mismatch {split}/{model_name}/{sch}/{lang}: " + "; ".join(mismatches))
                try:
                    old_rows = [json.loads(x) for x in outputs_raw.splitlines()]
                except Exception as e:
                    raise RuntimeError(f"completed cell mismatch {split}/{model_name}/{sch}/{lang}: invalid outputs.jsonl: {e}")
                if len(old_rows) == len(d["idx"]) and not gate_cell(old_rows, old_meta, model_name, lang):
                    log(f"  skip completed {split}/{model_name}/{sch}/{lang}")
                    _partial_path(cell).unlink(missing_ok=True)
                    continue
            header = dict(model=model_name, scheme=sch, lang=lang, split=split, regime=regime,
                          sentence_set_sha256=ssha, n_sentences=len(d["idx"]),
                          max_new_tokens=max_new_tokens, prompt_examples=prompt_examples,
                          gpu_name=gpu_name, package_id=package_id or "", code_commit=code_commit or "",
                          restarts=0)
            loaded = _load_partial(cell, header, [int(x) for x in d["idx"]], d["prompts"])
            if loaded is None:
                rows, restarts = [], 0
            else:
                rows, restarts = loaded
                header["restarts"] = restarts
                log(f"  resume {split}/{model_name}/{sch}/{lang}: {len(rows)}/{len(d['idx'])} rows from partial (restart #{restarts})")
            t0 = time.time()
            pos = len(rows)
            n = len(d["idx"])
            while pos < n:
                if deadline is not None and now() >= deadline:
                    if rows:
                        _write_partial(cell, header, rows)
                    raise TimeLimitReached(f"max_seconds reached after {pos}/{n} rows for {split}/{model_name}/{sch}/{lang}")
                end = n if checkpoint_every == 0 else min(n, pos + checkpoint_every)
                res = GEN.generate_batch(runner, tokenizer, d["prompt_ids"][pos:end], scheme=sch, max_new_tokens=max_new_tokens,
                                         batch_size=batch_size, stop_on_newline=True, eos_token_ids=[tokenizer.eos_token_id],
                                         pad_id=tokenizer.pad_token_id)
                for j, r in enumerate(res):
                    i = pos + j
                    text = r["text"].strip()
                    rows.append(dict(index=int(d["idx"][i]), src_sha256=sha256_text(d["srcs"][i]),
                                     ref_sha256=sha256_text(d["refs"][i]), prompt_sha256=sha256_text(d["prompts"][i]),
                                     hyp=text, raw_text=r["raw_text"], ids=r["ids"],
                                     truncated=bool(r["truncated"]), empty=bool(not text),
                                     refusal=bool(refusal_like(text)), wrong_script=bool(wrong_script(text, lang)),
                                     stop=r["stop"]))
                pos = end
                if checkpoint_every > 0:
                    _write_partial(cell, header, rows)
            cell.mkdir(parents=True, exist_ok=True)
            outputs_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
            _atomic_write_text(cell / "outputs.jsonl", outputs_text)
            meta = dict(experiment="D-A17", model=model_name, scheme=sch, lang=lang, split=split,
                        regime=regime, device=device, max_new_tokens=max_new_tokens, prompt_examples=prompt_examples,
                        n_sentences=len(rows), sentence_set_sha256=ssha,
                        outputs_sha256=sha256_text(outputs_text),
                        package_id=package_id or "", code_commit=code_commit or "",
                        checkpoint_restarts=int(restarts),
                        flores_hashes=d["hashes"], gates=gates, chrF_signature=sig,
                        prompt_template="English: <en>\\n<Target>: <tgt>, 5 dev examples, target prefix",
                        counts=dict(truncated=sum(r["truncated"] for r in rows), empty=sum(r["empty"] for r in rows),
                                    refusal=sum(r["refusal"] for r in rows), wrong_script=sum(r["wrong_script"] for r in rows)),
                        runner_info=runner_info, gpu_name=gpu_name,
                        seconds=round(time.time() - t0, 1))
            if sch == "fp":
                meta["chrf_fp"] = corpus_chrf([r["hyp"] for r in rows], d["refs"])
            _atomic_write_text(cell / "meta.json", json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
            _partial_path(cell).unlink(missing_ok=True)
            log(f"  saved {split}/{model_name}/{sch}/{lang}: {len(rows)} rows, {meta['seconds']}s"
                + (f", chrF++ {meta['chrf_fp']:.2f}" if "chrf_fp" in meta else ""))
    return gates


PAIR_LANGS_ALL = sorted({l for p in PAIRS.values() for l in p["pair_langs"]})


# ---------------------------------------------------------------- power command
def check_probe_gates(probe_root: pathlib.Path, pair: str):
    """Gates of the probe cells before any power number (chrF_fp>=20, trunc/empty/refusal, recorded run gates)."""
    spec = PAIRS[pair]
    base = pathlib.Path(probe_root) / "dev" / spec["probe_model"]
    reasons = []
    required = ["fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16",
                "prefill_kl_u8", "no_double_quant_u8"]
    regimes = set()
    for lang in spec["probe_langs"]:
        hashes = set()
        for sch in ("fp", "u16", "u8"):
            d = base / sch / lang
            if not (d / "outputs.jsonl").exists() or not (d / "meta.json").exists():
                reasons.append(f"probe cell missing: {sch}/{lang}")
                continue
            rows = [json.loads(x) for x in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            reasons += [f"{sch}/{lang}: {r}" for r in gate_cell(rows, meta, spec["probe_model"], lang)]
            gates = meta.get("gates", {})
            regime = meta.get("regime")
            if regime not in ("bf16", "bf16_kv32", "legacy32", "fp32"):
                reasons.append(f"{sch}/{lang}: missing regime in meta")
            else:
                regimes.add(regime)
            req = list(required) + (["regime_check"] if regime in ("bf16", "bf16_kv32") else [])
            for k in req:
                if not gates.get(k, {}).get("ok"):
                    reasons.append(f"{sch}/{lang}: gate {k} not passed")
            if not meta.get("sentence_set_sha256"):
                reasons.append(f"{sch}/{lang}: missing sentence_set_sha256")
            else:
                hashes.add(meta["sentence_set_sha256"])
        if len(hashes) > 1:
            reasons.append(f"{lang}: different sentence_set_sha256 across probe schemes")
    if len(regimes) > 1:
        reasons.append(f"different regimes across probe cells: {sorted(regimes)}")
    return reasons


def compute_power(probe_root: pathlib.Path, pair: str, flores_dir: pathlib.Path, out_path: pathlib.Path | None = None,
                  b_outer: int = 500, b_inner: int = 1000, seed: int = SEED, log=print):
    """Probe power (PLAN §21, core 16:36 + agy 16:40 + §23).
    Probe must run fp, u16 and u8 and pass its gates.  In every outer draw on N=1012 devtest sentences:
      sibling = compressed probe output on an independent sample outer_idx_B;
      own = compressed probe output on a random half of an independent sample outer_idx_A (Bernoulli 0.5 per
            sentence) and fp output on the other half.
    Effect = sibling chrF loss - own chrF loss (corpus chrF++ from per-sentence sacrebleu statistics); an inner
    paired sentence bootstrap checks that both language lower bounds are > 0.  Also reports the optimistic
    (loss_B - 0.5*point_loss) and independent half-loss (loss_B - 0.5*loss_A) variants and N_needed for power 0.8.
    """
    probe_root = pathlib.Path(probe_root)
    spec = PAIRS[pair]
    base = probe_root / "dev" / spec["probe_model"]
    present = sorted([p.name for p in base.glob("*") if (p / spec["probe_langs"][0] / "outputs.jsonl").exists()])
    assert {"fp", "u16", "u8"} <= set(present), f"probe must run fp, u16 and u8; found {present}"
    gate_reasons = check_probe_gates(probe_root, pair)
    if gate_reasons:
        raise AssertionError(f"probe gates failed: {gate_reasons}")
    langs = list(spec["probe_langs"])
    flores_dir = pathlib.Path(flores_dir).expanduser()
    refs_dev = {l: load_flores(flores_dir, "dev", l)[0][PROMPT_EXAMPLES:] for l in langs}
    stats = {}
    order = None
    for lang in langs:
        row_sets = {}
        for sch in ("fp", "u16", "u8"):
            rows = [json.loads(x) for x in (base / sch / lang / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
            assert [r["index"] for r in rows] == list(range(PROMPT_EXAMPLES, PROMPT_EXAMPLES + 992)), (lang, sch)
            row_sets[sch] = [r["hyp"] for r in rows]
        for sch in ("fp", "u16", "u8"):
            st, order = sentence_stats(row_sets[sch], refs_dev[lang], word_order=2)
            stats[lang, sch] = st
    out = dict(pair=pair, probe_model=spec["probe_model"], langs=langs, n_probe=992, n_target=1012,
               signature=chrf_signature(), seed=seed, b_outer=b_outer, b_inner=b_inner, losses={}, power={},
               sentence_spread={})
    rng = np.random.default_rng(seed)
    n_probe, n_target = 992, 1012
    for scheme in ("u16", "u8"):
        point_loss, sent_spread = {}, {}
        for lang in langs:
            s_fp, s_cm = stats[lang, "fp"], stats[lang, scheme]
            a = float(chrf_from_stats(s_fp.sum(0), order)); b = float(chrf_from_stats(s_cm.sum(0), order))
            point_loss[lang] = a - b
            sd = chrf_from_stats(s_fp, order) - chrf_from_stats(s_cm, order)
            sent_spread[lang] = dict(mean=float(sd.mean()), sd=float(sd.std(ddof=1)),
                                     median=float(np.median(sd)), loss_corpus=float(a - b))
        out["losses"][scheme] = point_loss
        out["sentence_spread"][scheme] = sent_spread
        passes = passes_opt = passes_half = 0
        per_lang_passes = {l: 0 for l in langs}
        se_eff = {l: [] for l in langs}
        for o in range(b_outer):
            idx_B = rng.integers(0, n_probe, size=n_target)       # independent sample for the sibling
            idx_A = rng.integers(0, n_probe, size=n_target)       # independent sample for own model
            inner_idx = rng.integers(0, n_target, size=(b_inner, n_target))
            M = np.zeros((b_inner, n_target), dtype=np.float64)
            np.add.at(M, (np.repeat(np.arange(b_inner), n_target), inner_idx.ravel()), 1.0)
            ok = ok_opt = ok_half = True
            for lang in langs:
                s_fp, s_cm = stats[lang, "fp"], stats[lang, scheme]
                mask = rng.random(n_target) < 0.5
                loss_B = chrf_from_stats(M @ s_fp[idx_B], order) - chrf_from_stats(M @ s_cm[idx_B], order)
                own_test = np.where(mask[:, None], s_cm[idx_A], s_fp[idx_A])
                loss_A = chrf_from_stats(M @ s_fp[idx_A], order) - chrf_from_stats(M @ own_test, order)
                eff = loss_B - loss_A
                lo = float(np.percentile(eff, 2.5))
                good = lo > 0
                per_lang_passes[lang] += int(good)
                ok = ok and good
                eff_opt = loss_B - 0.5 * point_loss[lang]
                ok_opt = ok_opt and (float(np.percentile(eff_opt, 2.5)) > 0)
                loss_A_comp = chrf_from_stats(M @ s_fp[idx_A], order) - chrf_from_stats(M @ s_cm[idx_A], order)
                eff_half = loss_B - 0.5 * loss_A_comp
                ok_half = ok_half and (float(np.percentile(eff_half, 2.5)) > 0)
                se_eff[lang].append(float(np.std(eff, ddof=1)))
            passes += int(ok)
            passes_opt += int(ok_opt)
            passes_half += int(ok_half)
        n_needed, n_needed_joint_per = {}, {}
        for lang in langs:
            mean_eff = 0.5 * point_loss[lang]
            se = float(np.mean(se_eff[lang])) if se_eff[lang] else float("nan")
            if mean_eff > 0 and np.isfinite(se) and se > 0:
                n_needed[lang] = int(math.ceil(n_target * (2.80 * se / mean_eff) ** 2))
                n_needed_joint_per[lang] = int(math.ceil(n_target * (3.21 * se / mean_eff) ** 2))
            else:
                n_needed[lang] = None
                n_needed_joint_per[lang] = None
        n_needed_joint = max([v for v in n_needed_joint_per.values() if v is not None], default=None)
        out["power"][scheme] = dict(probability=passes / b_outer, threshold=0.8,
                                    pass_=bool(passes / b_outer >= 0.8), n_pass=passes,
                                    optimistic_probability=passes_opt / b_outer,
                                    half_independent_probability=passes_half / b_outer,
                                    per_language={l: per_lang_passes[l] / b_outer for l in langs},
                                    n_needed=n_needed, n_needed_joint=n_needed_joint,
                                    b_outer=b_outer, b_inner=b_inner)
        log(f"power {pair} {scheme}: loss={point_loss} spread={sent_spread} power={out['power'][scheme]['probability']:.3f} "
            f"opt={out['power'][scheme]['optimistic_probability']:.3f} half={out['power'][scheme]['half_independent_probability']:.3f} "
            f"per_lang={out['power'][scheme]['per_language']} N_needed={n_needed_joint}")
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out

# ---------------------------------------------------------------- verdict / analysis
def load_cell(root: pathlib.Path, split: str, model: str, scheme: str, lang: str):
    d = pathlib.Path(root) / split / model / scheme / lang
    rows = [json.loads(x) for x in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return rows, meta


def gate_cell(rows, meta, model, lang, max_new_tokens=MAX_NEW_TOKENS):
    reasons = []
    n = len(rows)
    if n != meta.get("n_sentences"):
        reasons.append("sentence count mismatch")
    if any(r["truncated"] for r in rows) and sum(r["truncated"] for r in rows) / n >= 0.02:
        reasons.append(f"truncated {sum(r['truncated'] for r in rows)}/{n} >= 2%")
    if sum(r["empty"] for r in rows) / n >= 0.01:
        reasons.append(f"empty {sum(r['empty'] for r in rows)}/{n} >= 1%")
    if model in INSTRUCT_MODELS:
        bad = sum(r["refusal"] or r["wrong_script"] for r in rows)
        if bad / n >= 0.01:
            reasons.append(f"refusal/wrong script {bad}/{n} >= 1%")
    if meta.get("scheme") == "fp":
        if meta.get("chrf_fp", 0.0) < 20.0:
            reasons.append(f"chrF_fp {meta.get('chrf_fp')} < 20")
    return reasons


def analyze_main(root: pathlib.Path, pair: str, split: str, flores_dir: pathlib.Path, power: dict | None, out_path: pathlib.Path | None = None,
                 b: int = B, seed: int = SEED, log=print):
    spec = PAIRS[pair]
    flores_dir = pathlib.Path(flores_dir).expanduser()
    models = spec["models"]
    langs = list(spec["pair_langs"])
    schemes = ["u16", "u8"]
    refs = {}
    for lang in langs:
        lines, _ = load_flores(flores_dir, split, lang)
        refs[lang] = lines
    # load every cell and gate it before any number
    cells, gate_fail = {}, {}
    for m in models:
        for lang in langs:
            for sch in schemes + ["fp"]:
                rows, meta = load_cell(root, split, m, sch, lang)
                cells[m, sch, lang] = (rows, meta)
                # verify sentence hashes and indices
                reasons = gate_cell(rows, meta, m, lang)
                idx = [r["index"] for r in rows]
                if idx != list(range(len(rows))):
                    reasons.append("indices are not 0..N-1")
                for r in rows:
                    if r["ref_sha256"] != sha256_text(refs[lang][r["index"]]):
                        reasons.append(f"ref hash mismatch at {r['index']}")
                        break
                gate_fail[m, sch, lang] = reasons
    # single-card gate + recorded run gates + sentence-set hashes
    hw = set()
    gpu_names = set()
    sent_hashes = {}
    required_gates = ["fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16", "no_double_quant_u16",
                      "prefill_kl_u8", "no_double_quant_u8"]
    regimes = set()
    for (m, sch, lang), (rows, meta) in cells.items():
        info = meta.get("runner_info") or meta.get("hardware")
        if not isinstance(info, dict) or not info.get("torch") or not info.get("transformers") or not (info.get("gpus") or info.get("device")):
            gate_fail[m, sch, lang] = gate_fail.get((m, sch, lang), []) + ["missing runner_info hardware fields"]
        else:
            gpu = tuple(info.get("gpus") or [info.get("device")])
            hw.add((gpu, info.get("torch"), info.get("transformers")))
            gpu_names.add(tuple([meta.get("gpu_name")]) if meta.get("gpu_name") else gpu)
        regime = meta.get("regime")
        if regime not in ("bf16", "bf16_kv32", "legacy32", "fp32"):
            gate_fail[m, sch, lang] = gate_fail.get((m, sch, lang), []) + ["missing regime in meta"]
            regime = None
        else:
            regimes.add(regime)
        gmeta = meta.get("gates")
        if not isinstance(gmeta, dict):
            gate_fail[m, sch, lang] = gate_fail.get((m, sch, lang), []) + ["missing gates in meta"]
        else:
            req = required_gates + (["regime_check"] if regime in ("bf16", "bf16_kv32") else [])
            for k in req:
                if not gmeta.get(k, {}).get("ok"):
                    gate_fail[m, sch, lang] = gate_fail.get((m, sch, lang), []) + [f"gate {k} not passed"]
        sh = meta.get("sentence_set_sha256")
        if not sh:
            gate_fail[m, sch, lang] = gate_fail.get((m, sch, lang), []) + ["missing sentence_set_sha256"]
        else:
            sent_hashes.setdefault(lang, set()).add(sh)
    if len(regimes) > 1:
        for k in list(gate_fail):
            gate_fail[k] = gate_fail.get(k, []) + [f"different regimes: {sorted(regimes)}"]
    if len(hw) > 1:
        for k in list(gate_fail):
            gate_fail[k] = gate_fail.get(k, []) + [f"different hardware: {sorted(map(str, hw))}"]
    if len(gpu_names) > 1:
        for k in list(gate_fail):
            gate_fail[k] = gate_fail.get(k, []) + [f"different GPU names: {sorted(map(str, gpu_names))}"]
    for lang, hs in sent_hashes.items():
        if len(hs) > 1:
            for k in list(gate_fail):
                if k[2] == lang:
                    gate_fail[k] = gate_fail.get(k, []) + [f"different sentence_set_sha256 for {lang}"]
    all_reasons = sorted({x for rs in gate_fail.values() for x in rs})
    log(f"[D-A17] gates {split} {pair}: {'PASS' if not all_reasons else 'FAIL ' + str(all_reasons)}")
    if all_reasons:
        res = dict(pair=pair, split=split, gates=dict(passed=False, reasons=all_reasons,
                   cells={f"{m}|{sch}|{l}": r for (m, sch, l), r in gate_fail.items()}))
        if out_path:
            pathlib.Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        return res
    # faithful sentence stats and boots
    rng = np.random.default_rng(seed)
    n = len(cells[next(iter(models)), "fp", langs[0]][0])
    C = draws_counts(rng, n, b)
    stats, order = {}, None
    for (m, sch, lang), (rows, meta) in cells.items():
        hyps = [r["hyp"] for r in rows]
        st, order = sentence_stats(hyps, refs[lang], word_order=2)
        stats[m, sch, lang] = st
    chrf = {}
    score_boot = {}
    for key, st in stats.items():
        chrf[key] = float(chrf_from_stats(st.sum(0), order))
        score_boot[key] = chrf_from_stats(C @ st, order)
    losses = {}
    loss_boot = {}
    for (m, sch, lang) in stats:
        if sch == "fp":
            continue
        losses[m, sch, lang] = float(chrf[m, "fp", lang] - chrf[m, sch, lang])
        loss_boot[m, sch, lang] = score_boot[m, "fp", lang] - score_boot[m, sch, lang]
    rel_loss = {}
    for (m, sch, l) in losses:
        rel_loss[f"{m}|{sch}|{l}"] = losses[m, sch, l] / max(chrf[m, "fp", l], 1e-12)
    out = dict(pair=pair, split=split, gates=dict(passed=True, reasons=[]), n=n, signature=chrf_signature(),
               chrf={f"{m}|{sch}|{l}": v for (m, sch, l), v in chrf.items()},
               loss={f"{m}|{sch}|{l}": v for (m, sch, l), v in losses.items()},
               rel_loss=rel_loss, results={}, seed=seed, b=b)
    # pair model mapping: languages taught by the two models
    mA, mB = list(models.keys())
    lA, lB = models[mA], models[mB]
    # Effect A (language taught in A) = loss in B - loss in A; Effect B = loss in A - loss in B
    for sch in schemes:
        # loss_boot arrays have row 0 = full sample point, rows 1..B = paired sentence bootstrap draws
        effA_arr = loss_boot[mB, sch, lA] - loss_boot[mA, sch, lA]
        effB_arr = loss_boot[mA, sch, lB] - loss_boot[mB, sch, lB]
        eff_mean_arr = 0.5 * (effA_arr + effB_arr)
        effA_q, effB_q, mean_q = ci_from_draws(effA_arr), ci_from_draws(effB_arr), ci_from_draws(eff_mean_arr)
        harmA_arr = loss_boot[mB, sch, lA]
        harmB_arr = loss_boot[mA, sch, lB]
        harmA_q, harmB_q = ci_from_draws(harmA_arr), ci_from_draws(harmB_arr)
        harm_mean_arr = 0.5 * (harmA_arr + harmB_arr)
        harm_mean_q = ci_from_draws(harm_mean_arr)
        diff_arr = eff_mean_arr - 0.25 * harm_mean_arr
        diff_q = ci_from_draws(diff_arr)
        pow_info = None
        if power is not None and "power" in power:
            pow_info = power["power"].get(sch)
        if power is not None and (pow_info is None or not pow_info.get("pass_", False)):
            verdict = "не перевірено: потужність проби не підтверджена"
        elif power is None:
            verdict = "не перевірено: немає проби потужності"
        else:
            verdict, _why = verdict_rule(effA_q, effB_q, harmA_q, harmB_q, diff_hi=diff_q["hi"])
        r = dict(language_effects={lA: effA_q, lB: effB_q}, mean=mean_q,
                 sibling_losses={lA: harmA_q, lB: harmB_q}, sibling_loss_mean=harm_mean_q,
                 effect_minus_quarter_sibling=diff_q, power=pow_info, verdict=verdict)
        out["results"][sch] = r
        log(f"{pair} {split} {sch}: effect {mean_q['point']:+.3f} [{mean_q['lo']:+.3f},{mean_q['hi']:+.3f}] "
            f"{lA} {effA_q['point']:+.3f} [{effA_q['lo']:+.3f},{effA_q['hi']:+.3f}] {lB} {effB_q['point']:+.3f} [{effB_q['lo']:+.3f},{effB_q['hi']:+.3f}] -> {verdict}")
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out


def summarize_verdicts(paths: list[str]):
    """§23: one table of the four pairs and the sentence 'repeated on the task in k of pairs with power'."""
    rows = []
    for p in paths:
        d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        pair = d.get("pair", pathlib.Path(p).stem)
        r = d.get("results", {})
        power_ok = []
        for sch, info in r.items():
            pw = info.get("power")
            if pw is not None and pw.get("pass_"):
                power_ok.append(sch)
        # primary level u8 unless only u16 has power
        primary = "u8" if "u8" in power_ok else ("u16" if "u16" in power_ok else None)
        v = r.get(primary, {}).get("verdict") if primary else "немає потужності"
        eff = r.get(primary, {}).get("mean") if primary else None
        rows.append(dict(pair=pair, primary_level=primary, verdict=v, mean=eff, power_levels=power_ok))
    with_power = [r for r in rows if r["primary_level"] is not None]
    k = sum(1 for r in with_power if r["verdict"] == "повторено на завданні")
    summary = f"на завданні повторено в {k} парах із {len(with_power)}, де є потужність"
    return dict(rows=rows, summary=summary)


# ---------------------------------------------------------------- selftest on CPU tiny models
class TinyTokenizer:
    """Minimal deterministic tokenizer for CPU selftests (vocab 64: words via ids, newline = 10)."""
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.vocab = {f"<{i}>": i for i in range(64)}
        self.pad = 0

    def __call__(self, text, add_special_tokens=True):
        ids = [1] + self.encode(text)
        return {"input_ids": ids}

    def encode(self, text, add_special_tokens=True):
        if text == "\n":
            return [10]
        out = []
        for w in text.replace("\n", " \n ").split():
            if w == "\n":
                out.append(10)
            else:
                out.append(3 + (sum(ord(c) for c in w) % 60))
        return out

    def decode(self, ids, skip_special_tokens=True):
        if skip_special_tokens:
            ids = [i for i in ids if i not in (0, 1, 2)]
        return " ".join("" if i == 10 else f"w{i}" for i in ids)


def _tiny_model(archname: str, tmpdir: pathlib.Path):
    import transformers as tf
    torch.manual_seed(0)
    sizes = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, max_position_embeddings=128, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    if archname == "llama":
        cfg = tf.LlamaConfig(**sizes, head_dim=32)
        model = tf.LlamaForCausalLM(cfg)
    elif archname == "mistral":
        cfg = tf.MistralConfig(**sizes, head_dim=32, sliding_window=16)
        model = tf.MistralForCausalLM(cfg)
    elif archname == "gemma3":
        cfg = tf.Gemma3TextConfig(**sizes, head_dim=32, query_pre_attn_scalar=8, sliding_window=16)
        model = tf.Gemma3ForCausalLM(cfg)
    else:
        cfg = tf.Gemma2Config(**sizes, head_dim=32, query_pre_attn_scalar=32, attn_logit_softcapping=50.0,
                              final_logit_softcapping=30.0, sliding_window=16,
                              layer_types=["sliding_attention", "full_attention"])
        model = tf.Gemma2ForCausalLM(cfg)
    model = model.float().eval()
    tmpdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmpdir))
    return tmpdir


def selftest():
    import tempfile
    tok = TinyTokenizer()

    class NewlineTok(TinyTokenizer):
        def encode(self, text, add_special_tokens=True):
            if text == "\n":
                return [10]
            if text == "\n\n":
                return [11]
            return super().encode(text, add_special_tokens)

        def decode(self, ids, skip_special_tokens=True):
            out = ""
            for i in ids:
                if i == 10:
                    out += "\n"
                elif i == 11:
                    out += "\n\n"
                elif skip_special_tokens and i in (0, 1, 2):
                    continue
                else:
                    out += f"w{i} "
            return out
    nl_tok = NewlineTok()
    ok = True
    checks = []

    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    rec("newline_token_multi", "\n" in nl_tok.decode([11], skip_special_tokens=False) and
        nl_tok.decode([11], skip_special_tokens=False) != nl_tok.decode([10], skip_special_tokens=False), "")

    # chrF++ statistic vectorization agrees with sacrebleu on a tiny example
    hyps = ["The cat sits on the mat.", "A small dog runs.", "Кіт спить на ліжку."]
    refs = ["The cat is sitting on the mat.", "A little dog runs fast.", "Кіт спить на ліжку."]
    st, order = sentence_stats(hyps, refs, 2)
    v = float(chrf_from_stats(st.sum(0), order))
    ref = corpus_chrf(hyps, refs, 2)
    rec("chrf_stats_matches_sacrebleu", abs(v - ref) < 1e-9, f"{v:.6f} vs {ref:.6f} ({chrf_signature()})")
    # chrF gate: good translations pass, corrupted fail
    gate = lambda hyps_, refs_: corpus_chrf(hyps_, refs_, 2) >= 20.0
    rec("chrF_gate_good", gate(hyps, refs), "")
    rec("chrF_gate_corrupted", not gate(["x", "y", "z"], refs), "")

    # wrong script / refusal gate
    rec("wrong_script_bg_cyrillic", not wrong_script("Това е български текст", "bul"))
    rec("wrong_script_latin_caught", wrong_script("This is English text", "bul"))
    rec("refusal_caught", refusal_like("I cannot translate this."), "")
    rec("gate_cell_counters_corrupt", bool(gate_cell(
        [dict(truncated=True, empty=False, refusal=False, wrong_script=False) for _ in range(100)],
        dict(n_sentences=100, scheme="fp", chrf_fp=30.0), "mamaylm-9b", "ukr")), "truncated 100% caught")

    # rules on synthetic bootstrap draws: repeat, harm gate, not repeated, undetermined
    def q(lo, hi, pt=None):
        return dict(point=float((lo + hi) / 2 if pt is None else pt), lo=float(lo), hi=float(hi))
    rec("verdict_repeat", verdict_rule(q(0.2, 0.5), q(0.1, 0.4), q(0.1, 0.3), q(0.1, 0.3))[0] == "повторено на завданні")
    rec("verdict_harm_gate", verdict_rule(q(-0.1, 0.5), q(-0.1, 0.4), q(-0.1, 0.1), q(0.2, 0.4))[0] == "невизначено")
    rec("verdict_not_repeated", verdict_rule(q(-0.3, 0.01), q(-0.3, 0.01), q(0.5, 0.8), q(0.5, 0.8),
                                             diff_hi=-0.05)[0] == "не повторено")
    rec("verdict_harm_gate_only_before_not_repeated",
        verdict_rule(q(0.1, 0.3), q(0.1, 0.3), q(-0.1, 0.0), q(-0.1, 0.0), diff_hi=-0.05)[0] == "повторено на завданні")
    rec("verdict_tiny_positive_with_harm_is_not_repeated",
        verdict_rule(q(0.05, 0.09), q(0.05, 0.09), q(0.5, 0.8), q(0.5, 0.8), diff_hi=-0.05)[0] == "не повторено")

    # new batch_repro part 3: synthetic batch noise below vs above the 5% KL threshold
    _N, _V = 7, 5
    _z_fp = torch.zeros(_N, _V)
    _z_fp[:, 0] = 4.0
    _z_single = torch.zeros(_N, _V)
    _z_single[:, 1] = 4.0
    _g = torch.Generator().manual_seed(17)
    _z_low = _z_single + 1e-5 * torch.randn(_N, _V, generator=_g)
    _z_high = _z_single.clone()
    _z_high[:, 2] += 4.0
    _gl = batch_kl_gate_from_logits(_z_single, _z_low, _z_fp)
    _gh = batch_kl_gate_from_logits(_z_single, _z_high, _z_fp)
    rec("batch_repro_kl_gate_synthetic_noise",
        _gl["ok"] and _gl["kl_single_batch_mean"] <= _gl["threshold_kl"]
        and not _gh["ok"] and _gh["kl_single_batch_mean"] > _gh["threshold_kl"],
        f"low={_gl['kl_single_batch_mean']:.3e}/{_gl['threshold_kl']:.3e} "
        f"high={_gh['kl_single_batch_mean']:.3e}/{_gh['threshold_kl']:.3e}")
    # prefill KL pooled equivalence gate: artificial +10% -> red, +1% -> green, per-prompt +-15% noise with pooled +1% -> green
    _pk_ref = 0.007533
    _pk_good = prefill_kl_relative_gate(1.01 * _pk_ref, _pk_ref, tol=0.05)
    _pk_bad = prefill_kl_relative_gate(1.10 * _pk_ref, _pk_ref, tol=0.05)
    rec("prefill_kl_mean_equivalence_synthetic_shift",
        _pk_good["ok"] and abs(_pk_good["rel_diff"] - 0.01) < 1e-12
        and not _pk_bad["ok"] and abs(_pk_bad["rel_diff"] - 0.10) < 1e-12,
        f"1%={_pk_good['rel_diff']:.4f}/{_pk_good['ok']} 10%={_pk_bad['rel_diff']:.4f}/{_pk_bad['ok']}")
    _pk_pairs_1 = [(1.01 * _pk_ref, _pk_ref) for _ in range(16)]
    _pk_pairs_10 = [(1.10 * _pk_ref, _pk_ref) for _ in range(16)]
    # 8 prompts +15% with baseline 8, 8 prompts -15% with baseline 7: weighted pooled is exactly +1%
    _pk_pairs_noise = [((1.15 * 8.0, 8.0) if i % 2 == 0 else (0.85 * 7.0, 7.0)) for i in range(16)]
    _pkp_1 = prefill_kl_pooled_gate(_pk_pairs_1)
    _pkp_10 = prefill_kl_pooled_gate(_pk_pairs_10)
    _pkp_noise = prefill_kl_pooled_gate(_pk_pairs_noise)
    rec("prefill_kl_pooled_equivalence_synthetic",
        _pkp_1["ok"] and abs(_pkp_1["pooled_rel"] - 0.01) < 1e-12
        and not _pkp_10["ok"] and abs(_pkp_10["pooled_rel"] - 0.10) < 1e-12
        and _pkp_noise["ok"] and abs(_pkp_noise["pooled_rel"] - 0.01) < 1e-12
        and min(_pkp_noise["prompt_rel"]) < -0.14 and max(_pkp_noise["prompt_rel"]) > 0.14,
        f"pooled1%={_pkp_1['pooled_rel']:.4f}/{_pkp_1['ok']} "
        f"pooled10%={_pkp_10['pooled_rel']:.4f}/{_pkp_10['ok']} "
        f"noise_pooled={_pkp_noise['pooled_rel']:.4f} range=[{min(_pkp_noise['prompt_rel']):+.2f},{max(_pkp_noise['prompt_rel']):+.2f}]")
    # new harm-equivalence gate (fallback b): synthetic ratio inside vs outside [0.75, 1.33]
    _hf = torch.zeros(4, 5)
    _hs_single = torch.zeros(4, 5)
    _hs_single[:, 1] = 2.0
    _hs_batch_good = _hs_single.clone()
    _hs_batch_zero = _hf.clone()
    _hs_single_weak = _hf.clone()
    _hs_single_weak[:, 1] = 0.05
    _hg = harm_equivalence_from_logits(_hf, _hs_batch_good, _hf, _hs_single)
    _hlo = harm_equivalence_from_logits(_hf, _hs_batch_zero, _hf, _hs_single)
    _hhi = harm_equivalence_from_logits(_hf, _hs_single, _hf, _hs_single_weak)
    rec("batch_repro_harm_equivalence_synthetic_ratio",
        _hg["ok"] and abs(_hg["ratio"] - 1.0) < 1e-12
        and not _hlo["ok"] and _hlo["ratio"] is not None and _hlo["ratio"] < 0.75
        and not _hhi["ok"] and _hhi["ratio"] is not None and _hhi["ratio"] > 1.33,
        f"good={_hg['ratio']} low={_hlo['ratio']} high={_hhi['ratio']}")

    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        # tiny llama: all generation gates pass in fp32, corruptions are caught
        md = _tiny_model("llama", td / "llama")
        runner = HFRunner(str(md), device="cpu", dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
        seq = [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        for sch in ("u16", "u8"):
            g = gate_prefill_kl(runner, seq, sch)
            rec(f"prefill_kl_{sch}", g["ok"], f"max={g['max_abs_diff']:.2e}")
            bad = gate_prefill_kl(runner, seq, "u8", reference_scheme="u16") if sch == "u16" else gate_prefill_kl(runner, seq, "u16", reference_scheme="u8")
            rec(f"prefill_kl_{sch}_corrupt_caught", not bad["ok"], f"max={bad['max_abs_diff']:.2e}")
            g2 = gate_no_double_quant(runner, seq, sch)
            rec(f"no_double_quant_{sch}", g2["ok"], f"prefix_ok={g2['prefix_ok']} calls={g2['calls']}/{g2['expected_calls']}")
            # corrupted double quantization: re-applying quantizer to a cached prefix changes it
            q = GEN.make_quantizer(sch)
            x = torch.randn(1, 2, len(seq), 32, generator=torch.Generator().manual_seed(3))
            bad_dq = float((q._q(x) - q._q(q._q(x))).abs().max()) > 0
            rec(f"double_quant_detectable_{sch}", bad_dq, "")
        _h_full = _full_hidden_b1(runner, seq, None)
        _h0 = torch.zeros_like(_h_full)
        _h1 = torch.zeros_like(_h_full)
        _h0[..., 0] = 1.0
        _h1[..., 1] = 0.75
        del _h_full
        with torch.no_grad():
            _z0, _z1 = runner.logits(_h0), runner.logits(_h1)
            _lp0 = torch.log_softmax(_z0, -1)
            _lp1 = torch.log_softmax(_z1, -1)
            _kl_full = (_lp0.exp() * (_lp0 - _lp1)).sum(-1)[0, :-1].cpu().numpy()
            del _z0, _z1, _lp0, _lp1
        _kl_chunk = _chunked_kl_from_hidden(runner, _h0, _h1, chunk=4)
        _kl_diff = float(np.max(np.abs(_kl_full - _kl_chunk)))
        rec("chunked_kl_matches_full_logits", _kl_chunk.shape == _kl_full.shape and _kl_diff < 1e-12,
            f"maxdiff={_kl_diff:.2e} len={len(_kl_chunk)}")
        del _h0, _h1, _kl_full, _kl_chunk
        _g2 = gate_prefill_kl(runner, [seq, seq[:-2]], "u8")
        _gbad2 = gate_prefill_kl(runner, [seq, seq[:-2]], "u8", reference_scheme="u16")
        rec("prefill_kl_pooled_multiprompt",
            _g2["ok"] and _g2["n_prompts"] == 2 and len(_g2["prompt_rel"]) == 2 and not _gbad2["ok"],
            f"ok={_g2['ok']} n={_g2['n_prompts']} rels={_g2['prompt_rel']} bad_ok={_gbad2['ok']}")
        prompts = [[1, 5, 6, 7, 8, 9], [1, 11, 12, 13, 14]]
        gpar = gate_fp_parity(runner, prompts, tok, max_new_tokens=10, pad_id=0, eos_ids=[2])
        rec("fp_generate_parity", gpar["ok"], f"ours={gpar['ours']} ref={gpar['reference']}")
        # corrupted parity: comparing against a different scheme must fail
        # corrupted parity reference (one token dropped) must fail the parity gate
        bad_ref = [gpar["reference"][0][:-1]] + gpar["reference"][1:]
        bad_parity = all(a == b for a, b in zip(gpar["ours"], bad_ref))
        rec("fp_parity_corrupt_caught", not bad_parity, "")
        # newline stop + truncated counters
        res = GEN.generate_batch(runner, tok, [[1, 5, 6]], scheme="fp", max_new_tokens=2, batch_size=1,
                                 stop_on_newline=False, eos_token_ids=[], pad_id=0)
        rec("truncated_counter", res[0]["truncated"] or res[0]["stop"] == "eos", str(res[0]["stop"]))
        # hash gate: same sentence hashes match, corrupted hash is caught
        h1 = hash_sentence([0, 1], ["a", "b"], ["A", "B"], ["p", "q"])
        h2 = hash_sentence([0, 1], ["a", "b"], ["A", "X"], ["p", "q"])
        rec("sentence_hash_gate", h1 == hash_sentence([0, 1], ["a", "b"], ["A", "B"], ["p", "q"]) and h1 != h2, "")
        # other architectures used by D-A17 (Mistral pair and Gemma-2 9B pair) pass fp parity too
        for arch in ("mistral", "gemma2", "gemma3"):
            md2 = _tiny_model(arch, td / arch)
            r2 = HFRunner(str(md2), device="cpu", dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
            gp = gate_fp_parity(r2, prompts, tok, max_new_tokens=8, pad_id=0, eos_ids=[2])
            rec(f"fp_generate_parity_{arch}", gp["ok"], f"diff={gp['max_token_diff']}")
            if arch in ("mistral", "gemma2"):
                # sequence longer than sliding_window=16: gates must survive eviction of the oldest token
                longseq = [1] + [5 + (i % 20) for i in range(23)]
                gdq = gate_no_double_quant(r2, longseq, "u8")
                rec(f"no_double_quant_{arch}_longer_than_window", gdq["ok"], f"prefix_diff={gdq['max_prefix_diff']:.2e}")
                gkl = gate_prefill_kl(r2, longseq, "u8")
                rec(f"prefill_kl_{arch}_longer_than_window", gkl["ok"], f"max={gkl['max_abs_diff']:.2e}")
                gpf = gate_fp_parity(r2, [longseq], tok, max_new_tokens=4, pad_id=0, eos_ids=[2])
                rec(f"fp_parity_{arch}_longer_than_window", gpf["ok"], f"diff={gpf['max_token_diff']}")
        # model forced to emit token 11 ("\n\n") must stop on newline even though encode("\n") is token 10
        r_nl = HFRunner(str(md), device="cpu", dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
        with torch.no_grad():
            r_nl.lm_w[11].add_(100.0)
        nl_res = GEN.generate_batch(r_nl, nl_tok, [[1, 5, 6]], scheme="fp", max_new_tokens=5, batch_size=1,
                                    stop_on_newline=True, eos_token_ids=[2], pad_id=0)[0]
        rec("stops_on_multichar_newline_token", nl_res["ids"] == [11] and nl_res["stop"] == "newline" and
            not nl_res["truncated"], str(nl_res["ids"]) + "/" + nl_res["stop"])
        four = [[1, 5, 6], [1, 5, 6, 7, 8], [1, 9, 10, 11, 12, 13, 14], [1, 15, 16, 17, 18, 19, 20, 21]]
        r_leg = HFRunner(str(md), device="cpu", dtype="legacy32", threads=2, local_files_only=True, log=lambda s: None)
        gp = gate_fp_parity(r_leg, prompts, tok, max_new_tokens=8, pad_id=0, eos_ids=[2])
        rec("fp_generate_parity_llama_legacy32", gp["ok"], f"diff={gp['max_token_diff']}")
        # the prefill KL reference must be B=1 (no B=2 meter batch): spy on every inner forward during the gate
        seen_batches = []
        orig_inner = runner.inner
        def _spy_inner(*args, **kwargs):
            ids = kwargs.get("input_ids")
            if ids is not None:
                seen_batches.append(int(ids.shape[0]))
            return orig_inner(*args, **kwargs)
        runner.inner = _spy_inner
        try:
            g_spy = gate_prefill_kl(runner, seq, "u16")
        finally:
            runner.inner = orig_inner
        rec("prefill_kl_reference_is_b1", g_spy["ok"] and bool(seen_batches) and max(seen_batches) == 1,
            f"batches={sorted(set(seen_batches))} max={g_spy['max_abs_diff']:.2e}")
        # bf16 regime: all four architectures; prefill B=1, no double quant, fp parity, batch/repro, ratio guard
        for arch in ("llama", "mistral", "gemma2", "gemma3"):
            md_bf = td / f"{arch}_bf16" if arch != "llama" else td / "llama_bf16"
            _tiny_model(arch, md_bf)
            r_bf = HFRunner(str(md_bf), device="cpu", dtype="bf16", threads=2, local_files_only=True, log=lambda s: None)
            rec(f"bf16_dtype_{arch}", r_bf.regime == "bf16" and all(p.dtype == torch.bfloat16 for p in r_bf.model.parameters()), "")
            gpf = gate_prefill_fp(r_bf, seq)
            rec(f"bf16_fp_prefill_{arch}", gpf["ok"], f"max={gpf['max_abs_diff']:.2e}")
            for sch in ("u16", "u8"):
                gkl = gate_prefill_kl(r_bf, seq, sch)
                rec(f"bf16_prefill_kl_{sch}_{arch}", gkl["ok"], f"max={gkl['max_abs_diff']:.2e}")
                gdq = gate_no_double_quant(r_bf, seq, sch)
                rec(f"bf16_no_double_quant_{sch}_{arch}", gdq["ok"], f"prefix_diff={gdq['max_prefix_diff']:.2e}")
            gpar = gate_fp_parity(r_bf, prompts, tok, max_new_tokens=8, pad_id=0, eos_ids=[2])
            rec(f"bf16_fp_generate_parity_{arch}", gpar["ok"], f"diff={gpar['max_token_diff']}")
            gbr2 = gate_batch_and_repro(r_bf, tok, four, schemes=("fp", "u8"), max_new_tokens=6, pad_id=0, eos_ids=[2])
            rec(f"bf16_batch_repro_{arch}", gbr2["ok"], "")
            grc = gate_regime_bf16_vs_legacy32(r_bf, seq, ("u16", "u8"))
            rec(f"bf16_vs_legacy32_ratio_{arch}", grc["ok"] and r_bf.regime == "bf16" and
                all(p.dtype == torch.bfloat16 for p in r_bf.model.parameters()),
                str({k: round(v["ratio"], 3) for k, v in grc["schemes"].items()}))
        # bf16_kv32 regime: q/k/v and attention/KV in fp32, o_proj/residual/MLP/embeddings/norms bf16;
        # tiny Gemma-2, Gemma-3 (q_norm/k_norm + alternating sliding/full) and Llama
        def _tiny_gemma3_alt(tdpath):
            import transformers as _tf
            torch.manual_seed(0)
            sizes = dict(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
            cfg = _tf.Gemma3TextConfig(**sizes, head_dim=32, query_pre_attn_scalar=8, sliding_window=16,
                                       layer_types=["sliding_attention", "full_attention"])
            m = _tf.Gemma3ForCausalLM(cfg).float().eval()
            tdpath.mkdir(parents=True, exist_ok=True)
            m.save_pretrained(str(tdpath))
            return tdpath

        longseq = [1] + [5 + (i % 20) for i in range(23)]
        for arch in ("llama", "gemma2", "gemma3"):
            md_kv = td / f"{arch}_bf16_kv32"
            if arch == "gemma3":
                _tiny_gemma3_alt(md_kv)
            else:
                _tiny_model(arch, md_kv)
            r_kv = HFRunner(str(md_kv), device="cpu", dtype="bf16_kv32", threads=2, local_files_only=True, log=lambda s: None)
            seq_kv = longseq if arch in ("gemma2", "gemma3") else seq
            rec(f"bf16_kv32_dtype_{arch}", r_kv.regime == "bf16_kv32" and
                all(p.dtype == torch.bfloat16 for p in r_kv.model.parameters()), "")
            # dtype path: q/k/v fp32, o_proj input fp32 -> output bf16, rotary fp32, norms/MLP/residual bf16
            obs = {k: set() for k in ("qkv", "q_norm", "k_norm", "o_in", "o_out", "rot", "in_norm", "mlp_in", "mlp_out")}
            handles = []
            def _h(mod, key, pre=False):
                if pre:
                    handles.append(mod.register_forward_pre_hook(lambda m, args, k=key: obs[k].add(str(args[0].dtype))))
                else:
                    handles.append(mod.register_forward_hook(lambda m, i, o, k=key: obs[k].add(str(o.dtype))))
            for name, mod in r_kv.model.named_modules():
                base = name.rsplit(".", 1)[-1]
                if isinstance(mod, torch.nn.Linear):
                    if base in ("q_proj", "k_proj", "v_proj"):
                        _h(mod, "qkv")
                    elif base == "o_proj":
                        _h(mod, "o_in", pre=True); _h(mod, "o_out")
                    elif base in ("gate_proj", "up_proj"):
                        _h(mod, "mlp_in", pre=True)
                    elif base == "down_proj":
                        _h(mod, "mlp_out")
                elif base in ("q_norm", "k_norm"):
                    _h(mod, base)
                elif base == "input_layernorm":
                    _h(mod, "in_norm")
                elif "rotary_emb" in name:
                    def _rot_obs(m, i, o):
                        for t in o:
                            obs["rot"].add(str(t.dtype))
                    handles.append(mod.register_forward_hook(_rot_obs))
            with torch.no_grad():
                hk = r_kv.inner(input_ids=torch.tensor([seq_kv], dtype=torch.long), use_cache=False).last_hidden_state
            for hnd in handles:
                hnd.remove()
            path_ok = (obs["qkv"] == {"torch.float32"} and obs["o_in"] == {"torch.float32"} and
                       obs["o_out"] == {"torch.bfloat16"} and obs["rot"] == {"torch.float32"} and
                       obs["in_norm"] == {"torch.bfloat16"} and obs["mlp_in"] == {"torch.bfloat16"} and
                       obs["mlp_out"] == {"torch.bfloat16"} and str(hk.dtype) == "torch.bfloat16")
            if arch == "gemma3":
                path_ok = path_ok and obs["q_norm"] == {"torch.float32"} and obs["k_norm"] == {"torch.float32"}
            if arch in ("gemma2", "gemma3"):
                lts = list(getattr(r_kv.config.get_text_config(), "layer_types", None) or
                           [getattr(l, "attention_type", None) for l in r_kv.inner.layers])
                path_ok = path_ok and set(lts) == {"sliding_attention", "full_attention"}
            rec(f"bf16_kv32_dtype_path_{arch}", path_ok, str({k: sorted(v) for k, v in obs.items() if v}) + f" layers={lts if arch in ('gemma2','gemma3') else '-'}")
            gpf = gate_prefill_fp(r_kv, seq_kv)
            rec(f"bf16_kv32_fp_prefill_{arch}", gpf["ok"], f"max={gpf['max_abs_diff']:.2e}")
            for sch in ("u16", "u8"):
                gkl = gate_prefill_kl(r_kv, seq_kv, sch)
                rec(f"bf16_kv32_prefill_kl_{sch}_{arch}", gkl["ok"], f"max={gkl['max_abs_diff']:.2e}")
                gdq = gate_no_double_quant(r_kv, seq_kv, sch)
                rec(f"bf16_kv32_no_double_quant_{sch}_{arch}", gdq["ok"], f"prefix_diff={gdq['max_prefix_diff']:.2e}")
            bad_ref_sch = "u8" if arch == "llama" else "u16"
            other_sch = "u16" if bad_ref_sch == "u8" else "u8"
            gbad = gate_prefill_kl(r_kv, seq_kv, bad_ref_sch, reference_scheme=other_sch)
            rec(f"bf16_kv32_prefill_kl_corrupt_caught_{arch}", not gbad["ok"], f"max={gbad['max_abs_diff']:.2e}")
            gpar = gate_fp_parity(r_kv, prompts, tok, max_new_tokens=8, pad_id=0, eos_ids=[2])
            rec(f"bf16_kv32_fp_generate_parity_{arch}", gpar["ok"], f"diff={gpar['max_token_diff']}")
            bad_ref = [gpar["reference"][0][:-1]] + gpar["reference"][1:]
            rec(f"bf16_kv32_fp_parity_corrupt_caught_{arch}", gpar["ours"] != bad_ref, "")
            gbr2 = gate_batch_and_repro(r_kv, tok, four, schemes=("fp", "u8"), max_new_tokens=6, pad_id=0, eos_ids=[2])
            rec(f"bf16_kv32_batch_repro_{arch}", gbr2["ok"], "")
            grc = gate_regime_bf16_vs_legacy32(r_kv, seq_kv, ("u16", "u8"))
            rec(f"bf16_kv32_vs_legacy32_ratio_{arch}", grc["ok"] and r_kv.regime == "bf16_kv32" and
                all(p.dtype == torch.bfloat16 for p in r_kv.model.parameters()),
                str({k: round(v["ratio"], 3) for k, v in grc["schemes"].items()}))
            # exact switch: enter_legacy32 == fresh legacy32, exit restores bf16_kv32 bit for bit
            inp = torch.tensor([seq_kv], dtype=torch.long)
            with torch.no_grad():
                h0 = r_kv.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
            r_leg_fresh = HFRunner(str(md_kv), device="cpu", dtype="legacy32", threads=2, local_files_only=True,
                                   log=lambda s: None)
            r_kv.enter_legacy32()
            with torch.no_grad():
                hs = r_kv.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
                hl = r_leg_fresh.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
            sw_leg = float((hs - hl).abs().max())
            r_kv.exit_legacy32()
            with torch.no_grad():
                h2 = r_kv.inner(input_ids=inp, use_cache=False).last_hidden_state.clone()
            sw_exit = float((h0.float() - h2.float()).abs().max())
            rec(f"bf16_kv32_enter_legacy32_exact_{arch}", sw_leg == 0.0,
                f"maxdiff={sw_leg:.2e} regime_inside={r_kv.regime}")
            rec(f"bf16_kv32_exit_legacy32_exact_{arch}", sw_exit == 0.0 and torch.equal(h0, h2) and
                r_kv.regime == "bf16_kv32" and all(p.dtype == torch.bfloat16 for p in r_kv.model.parameters()),
                f"maxdiff={sw_exit:.2e}")
        gbr = gate_batch_and_repro(runner, tok, four, schemes=("fp", "u16", "u8"), max_new_tokens=8, pad_id=0, eos_ids=[2])
        rec("batch_equals_single_and_reproducible_fp_u8", gbr["ok"],
            {k: (v["gate_ok"], v["batch_equals_single"], v["reproducible"],
                 v.get("harm_ratio"), v.get("kl_single_batch_mean")) for k, v in gbr["details"].items()})
        _tf_ok = all(gbr["details"][s]["mode"] == "harm_equivalence"
                     and gbr["details"][s]["teacher_forcing"]["tokens"] > 0
                     and gbr["details"][s]["gate_ok"]
                     and gbr["details"][s].get("harm_ratio") is not None
                     and 0.75 <= gbr["details"][s]["harm_ratio"] <= 1.33
                     for s in ("u16", "u8"))
        rec("batch_repro_teacher_forcing_details", _tf_ok,
            str({s: (gbr["details"][s].get("kl_fp_scheme_batch_mean"),
                     gbr["details"][s].get("kl_fp_scheme_single_mean"),
                     gbr["details"][s].get("harm_ratio"),
                     gbr["details"][s].get("kl_single_batch_mean"),
                     gbr["details"][s].get("diff_outputs_fraction"),
                     gbr["details"][s].get("first_diff_position")) for s in ("u16", "u8")}))
        gbr_kl = gate_batch_and_repro(runner, tok, four, schemes=("fp", "u16", "u8"), max_new_tokens=8,
                                      pad_id=0, eos_ids=[2], mode="kl")
        _kl_ok = gbr_kl["ok"] and gbr_kl.get("mode") == "kl" and all(
            gbr_kl["details"][s]["mode"] == "teacher_forcing_kl"
            and gbr_kl["details"][s]["teacher_forcing"]["tokens"] > 0
            and gbr_kl["details"][s]["gate_ok"] for s in ("u16", "u8"))
        rec("batch_repro_kl_mode_retained", _kl_ok,
            str({s: (gbr_kl["details"][s].get("kl_single_batch_mean"),
                     gbr_kl["details"][s].get("threshold_kl")) for s in ("u16", "u8")}))
        _ztf, _vtf = _teacher_forced_logits(runner, [[1, 5, 6, 7, 8]], [[1, 2]], "fp", 0)
        rec("teacher_forced_logits_cpu_float64",
            _ztf.dtype == torch.float64 and _ztf.device.type == "cpu"
            and _vtf.dtype == torch.bool and _vtf.device.type == "cpu",
            f"dtype={_ztf.dtype} device={_ztf.device.type} shape={tuple(_ztf.shape)}")
        del _ztf, _vtf
        # end-to-end synthetic analyze (verdict) and probe power on tiny temp FLORES files
        import shutil
        fl = td / "flores"
        fl.mkdir()
        dev_sent = ["cat dog fish bird tree", "sun moon star sky sea", "red blue green white black",
                    "one two three four five", "rain snow wind cloud fog", "road house door window wall"]
        test_sent = ["cat dog fish bird tree", "sun moon star sky sea", "red blue green white black",
                     "one two three four five", "rain snow wind cloud fog", "road house door window wall"]
        dev997 = [f"{dev_sent[i % len(dev_sent)]} {i}" for i in range(997)]
        for code in ("deu_Latn", "pol_Latn"):
            (fl / f"{code}.dev").write_text("\n".join(dev997) + "\n", encoding="utf-8")
            (fl / f"{code}.devtest").write_text("\n".join(test_sent) + "\n", encoding="utf-8")
        root = td / "main"
        for m in ("bielik-7b", "leolm-7b"):
            for lang in ("pol", "deu"):
                for sch in ("fp", "u16", "u8"):
                    d = root / "devtest" / m / sch / lang
                    d.mkdir(parents=True, exist_ok=True)
                    rows = []
                    for i, ref in enumerate(test_sent):
                        if sch == "fp":
                            hyp = ref
                        elif (m == "bielik-7b" and lang == "pol") or (m == "leolm-7b" and lang == "deu"):
                            hyp = " ".join(ref.split()[:-1])          # own language: small loss (1 word)
                        else:
                            hyp = " ".join(ref.split()[:-2])          # sibling language: larger loss
                        rows.append(dict(index=i, src_sha256="0" * 64, ref_sha256=sha256_text(ref), prompt_sha256="0" * 64,
                                         hyp=hyp, raw_text=hyp, ids=[1], truncated=False, empty=False,
                                         refusal=False, wrong_script=False, stop="newline"))
                    (d / "outputs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    req_g = {k: dict(ok=True) for k in ("fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16",
                                                        "no_double_quant_u16", "prefill_kl_u8", "no_double_quant_u8",
                                                        "regime_check")}
                    meta = dict(n_sentences=len(rows), scheme=sch, chrf_fp=100.0 if sch == "fp" else 50.0,
                                regime="bf16",
                                runner_info=dict(device="cpu", gpus=None, torch="test", transformers="test"),
                                gpu_name="cpu", gates=req_g, sentence_set_sha256=sha256_text("sentences-" + lang))
                    (d / "meta.json").write_text(json.dumps(meta))
        pw = dict(power={sch: dict(probability=1.0, threshold=0.8, pass_=True) for sch in ("u16", "u8")})
        res = analyze_main(root, "7b", "devtest", fl, pw, None, b=100, seed=0, log=lambda *x: None)
        rec("analyze_synthetic_gates", res["gates"]["passed"] and res["gates"]["reasons"] == [], "")
        rec("analyze_synthetic_verdict", all(sch in res["results"] and res["results"][sch]["verdict"] in
            ("повторено на завданні", "не повторено", "невизначено") for sch in ("u16", "u8")),
            str({k: v["verdict"] for k, v in res["results"].items()}))
        # corrupted hardware meta must trip the single-card gate
        mm = json.loads((root / "devtest/leolm-7b/fp/pol/meta.json").read_text())
        mm["runner_info"]["gpus"] = ["A100"]
        (root / "devtest/leolm-7b/fp/pol/meta.json").write_text(json.dumps(mm))
        res_hw = analyze_main(root, "7b", "devtest", fl, pw, None, b=10, seed=0, log=lambda *x: None)
        rec("single_card_gate_corrupt_caught", not res_hw["gates"]["passed"] and
            any("different hardware" in r for r in res_hw["gates"]["reasons"]), res_hw["gates"]["reasons"][:1])
        mm["runner_info"]["gpus"] = None
        (root / "devtest/leolm-7b/fp/pol/meta.json").write_text(json.dumps(mm))
        # corrupted run-gate flag and sentence hash must also fail
        mm2 = json.loads((root / "devtest/bielik-7b/u8/pol/meta.json").read_text())
        mm2["gates"]["prefill_kl_u8"]["ok"] = False
        (root / "devtest/bielik-7b/u8/pol/meta.json").write_text(json.dumps(mm2))
        res_g = analyze_main(root, "7b", "devtest", fl, pw, None, b=10, seed=0, log=lambda *x: None)
        rec("run_gate_meta_corrupt_caught", not res_g["gates"]["passed"] and
            any("gate prefill_kl_u8 not passed" in r for r in res_g["gates"]["reasons"]), res_g["gates"]["reasons"][:1])
        mm2["gates"]["prefill_kl_u8"]["ok"] = True
        (root / "devtest/bielik-7b/u8/pol/meta.json").write_text(json.dumps(mm2))
        mm3 = json.loads((root / "devtest/leolm-7b/u8/pol/meta.json").read_text())
        mm3["sentence_set_sha256"] = "corrupted"
        (root / "devtest/leolm-7b/u8/pol/meta.json").write_text(json.dumps(mm3))
        res_s = analyze_main(root, "7b", "devtest", fl, pw, None, b=10, seed=0, log=lambda *x: None)
        rec("sentence_hash_meta_corrupt_caught", not res_s["gates"]["passed"] and
            any("different sentence_set_sha256" in r for r in res_s["gates"]["reasons"]), res_s["gates"]["reasons"][:1])
        mm3["sentence_set_sha256"] = mm["sentence_set_sha256"]
        (root / "devtest/leolm-7b/u8/pol/meta.json").write_text(json.dumps(mm3))
        # power command on synthetic probe outputs (992 dev sentences after 5 prompt examples)
        probe = td / "probe"
        rows_probe = []
        for lang in ("deu", "pol"):
            for sch in ("fp", "u16", "u8"):
                d = probe / "dev" / "mistral-7b" / sch / lang
                d.mkdir(parents=True, exist_ok=True)
                out = []
                for j in range(997):
                    ref = f"alpha beta gamma delta epsilon zeta eta theta iota kappa {j % 17}"
                    if j < 5:
                        out.append(dict(index=j, hyp=ref))
                    else:
                        hyp = ref if sch == "fp" else (" ".join(ref.split()[:-1]) if sch == "u16" else " ".join(ref.split()[:-2]))
                        out.append(dict(index=j, hyp=hyp, truncated=False, empty=False, refusal=False, wrong_script=False))
                (d / "outputs.jsonl").write_text("\n".join(json.dumps(r) for r in out[5:]) + "\n", encoding="utf-8")
                req_g = {k: dict(ok=True) for k in ("fp_prefill", "fp_parity", "batch_repro", "prefill_kl_u16",
                                                    "no_double_quant_u16", "prefill_kl_u8", "no_double_quant_u8",
                                                    "regime_check")}
                (d / "meta.json").write_text(json.dumps(dict(n_sentences=992, scheme=sch, chrf_fp=100.0 if sch == "fp" else 50.0,
                    regime="bf16",
                    runner_info=dict(device="L4", gpus=["L4"], torch="test", transformers="test"),
                    gpu_name="L4", gates=req_g, sentence_set_sha256=sha256_text("probe-" + lang))))
        pw2 = compute_power(probe, "7b", fl, None, b_outer=4, b_inner=4, seed=0, log=lambda *x: None)
        rec("power_synthetic_fp_u16_u8", all(s in pw2["power"] and 0.0 <= pw2["power"][s]["probability"] <= 1.0 for s in ("u16", "u8")),
            str({s: pw2["power"][s]["probability"] for s in ("u16", "u8")}))
        # checkpoint/resume and watchdog time limit on tiny legacy32 model
        (fl / "eng_Latn.dev").write_text("\n".join(dev997) + "\n", encoding="utf-8")
        (fl / "eng_Latn.devtest").write_text("\n".join(test_sent) + "\n", encoding="utf-8")
        r_chk = HFRunner(str(md), device="cpu", dtype="legacy32", threads=2, local_files_only=True, log=lambda s: None)
        cont_root, int_root = td / "chk_cont", td / "chk_int"
        chk_kw = dict(max_new_tokens=4, batch_size=1, regime="legacy32", device="cpu", limit=4, log=lambda *x: None)
        generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, cont_root, ["fp", "u8"],
                       checkpoint_every=2, **chk_kw)
        seq = iter([0.0, 0.0, 100.0])
        def fake_clock():
            try:
                return next(seq)
            except StopIteration:
                return 100.0
        got_timeout = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, int_root, ["fp", "u8"],
                           checkpoint_every=2, max_seconds=50.0, clock=fake_clock, **chk_kw)
        except TimeLimitReached:
            got_timeout = True
        partial = int_root / "devtest" / "checkpoint-test" / "fp" / "deu" / ".partial.jsonl"
        rec("checkpoint_timeout_partial_saved", got_timeout and TIME_LIMIT_EXIT == 42 and partial.exists(),
            f"timeout={got_timeout} partial={partial.exists()}")
        # corrupted partial: wrong sentence_set_sha256
        corrupt_root = td / "chk_corrupt"
        bad_dir = corrupt_root / "devtest" / "checkpoint-test" / "fp" / "deu"
        bad_dir.mkdir(parents=True, exist_ok=True)
        plines = partial.read_text(encoding="utf-8").splitlines()
        ph = json.loads(plines[0]); ph["sentence_set_sha256"] = "0" * 64
        (bad_dir / ".partial.jsonl").write_text("\n".join([json.dumps(ph)] + plines[1:]) + "\n", encoding="utf-8")
        bad_hash = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, corrupt_root, ["fp"],
                           checkpoint_every=2, **chk_kw)
        except RuntimeError as e:
            bad_hash = "partial checkpoint" in str(e)
        # corrupted partial: wrong regime
        corrupt2 = td / "chk_corrupt2"
        bad_dir2 = corrupt2 / "devtest" / "checkpoint-test" / "fp" / "deu"
        bad_dir2.mkdir(parents=True, exist_ok=True)
        ph2 = json.loads(plines[0]); ph2["regime"] = "bf16"
        (bad_dir2 / ".partial.jsonl").write_text("\n".join([json.dumps(ph2)] + plines[1:]) + "\n", encoding="utf-8")
        bad_regime = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, corrupt2, ["fp"],
                           checkpoint_every=2, **chk_kw)
        except RuntimeError as e:
            bad_regime = "partial checkpoint" in str(e)
        # corrupted partial: wrong index prefix
        corrupt3 = td / "chk_corrupt3"
        bad_dir3 = corrupt3 / "devtest" / "checkpoint-test" / "fp" / "deu"
        bad_dir3.mkdir(parents=True, exist_ok=True)
        prow = json.loads(plines[2]); prow["index"] = int(prow["index"]) + 7
        (bad_dir3 / ".partial.jsonl").write_text("\n".join([plines[0], plines[1], json.dumps(prow)]) + "\n", encoding="utf-8")
        bad_index = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, corrupt3, ["fp"],
                           checkpoint_every=2, **chk_kw)
        except RuntimeError as e:
            bad_index = "partial checkpoint" in str(e)
        corrupt4 = td / "chk_corrupt4"
        bad_dir4 = corrupt4 / "devtest" / "checkpoint-test" / "fp" / "deu"
        bad_dir4.mkdir(parents=True, exist_ok=True)
        ph4 = json.loads(plines[0]); ph4["package_id"] = "wrong-package"
        (bad_dir4 / ".partial.jsonl").write_text("\n".join([json.dumps(ph4)] + plines[1:]) + "\n", encoding="utf-8")
        bad_pkg = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, corrupt4, ["fp"],
                           checkpoint_every=2, **chk_kw)
        except RuntimeError as e:
            bad_pkg = "partial checkpoint" in str(e)
        rec("checkpoint_corrupt_partial_rejected", bad_hash and bad_regime and bad_index and bad_pkg,
            f"hash={bad_hash} regime={bad_regime} index={bad_index} package={bad_pkg}")
        # resume interrupted run and compare with continuous run bit-for-bit
        generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, int_root, ["fp", "u8"],
                       checkpoint_every=2, **chk_kw)
        same_ids_hyp = True
        same_outputs = True
        for sch in ("fp", "u8"):
            cp = cont_root / "devtest/checkpoint-test" / sch / "deu"
            ip = int_root / "devtest/checkpoint-test" / sch / "deu"
            cr = [json.loads(x) for x in (cp / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
            ir = [json.loads(x) for x in (ip / "outputs.jsonl").read_text(encoding="utf-8").splitlines()]
            same_ids_hyp &= ([r.get("ids") for r in cr] == [r.get("ids") for r in ir] and
                             [r.get("hyp") for r in cr] == [r.get("hyp") for r in ir])
            same_outputs &= (cp / "outputs.jsonl").read_bytes() == (ip / "outputs.jsonl").read_bytes()
            ip_bytes = (ip / "outputs.jsonl").read_bytes()
            ip_meta = json.loads((ip / "meta.json").read_text(encoding="utf-8"))
            same_ids_hyp &= (ip_meta.get("outputs_sha256") == sha256_bytes(ip_bytes) and
                             int(ip_meta.get("checkpoint_restarts", 0)) >= (1 if sch == "fp" else 0))
        rec("checkpoint_resume_exact_legacy32", same_ids_hyp and same_outputs and not partial.exists(),
            f"ids_hyp={same_ids_hyp} bytes={same_outputs}")
        # completed-cell identity/hash mismatches must fail fast (no silent skip/overwrite)
        import shutil as _shutil
        bad_gpu = td / "chk_done_gpu"
        _shutil.copytree(cont_root, bad_gpu)
        mpath = bad_gpu / "devtest/checkpoint-test/fp/deu/meta.json"
        mm = json.loads(mpath.read_text(encoding="utf-8")); mm["gpu_name"] = "other-gpu"
        mpath.write_text(json.dumps(mm), encoding="utf-8")
        rej_gpu = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, bad_gpu, ["fp"], **chk_kw)
        except RuntimeError as e:
            rej_gpu = "completed cell mismatch" in str(e) and "gpu_name" in str(e)
        bad_pkg = td / "chk_done_pkg"
        _shutil.copytree(cont_root, bad_pkg)
        rej_pkg = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, bad_pkg, ["fp"],
                           package_id="pkg-other", code_commit="commit-other", **chk_kw)
        except RuntimeError as e:
            rej_pkg = "completed cell mismatch" in str(e) and "package_id" in str(e)
        bad_out = td / "chk_done_out"
        _shutil.copytree(cont_root, bad_out)
        opath = bad_out / "devtest/checkpoint-test/fp/deu/outputs.jsonl"
        opath.write_text(opath.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        rej_out = False
        try:
            generate_cells(r_chk, tok, "checkpoint-test", ["deu"], "devtest", fl, bad_out, ["fp"], **chk_kw)
        except RuntimeError as e:
            rej_out = "completed cell mismatch" in str(e) and "outputs_sha256" in str(e)
        rec("completed_cell_mismatch_rejected", rej_gpu and rej_pkg and rej_out,
            f"gpu={rej_gpu} package={rej_pkg} outputs={rej_out}")
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def verdict_rule(effA_q, effB_q, harmA_q, harmB_q, diff_hi=None):
    """Pure rule after core 16:36 and agy 16:40: the harm gate blocks only 'not repeated', not 'repeated';
    when the harm gate passes and hi(effect - 0.25*sibling loss) < 0 with both effect lower bounds > 0
    (a tiny positive effect), 'not repeated' takes precedence (agy)."""
    harm_ok = harmA_q["lo"] > 0 and harmB_q["lo"] > 0
    if harm_ok and diff_hi is not None and diff_hi < 0:
        return "не повторено", "гейт шкоди пройдено і верхня межа (ефект - 0.25*втрата брата) < 0"
    if effA_q["lo"] > 0 and effB_q["lo"] > 0:
        return "повторено на завданні", "обидві нижні межі > 0"
    return "невизначено", "жодна умова"


def cmd_run(a):
    runner, tok = load_model_and_tokenizer(a.model, a.model_dir, a.device, a.regime, a.threads,
                                           device_map=getattr(a, "device_map", None))
    try:
        generate_cells(runner, tok, a.model, a.langs.split(","), a.split, a.flores_dir, a.out, a.schemes.split(","),
                       a.max_new_tokens, a.batch_size, a.regime, a.device, limit=a.limit, prompt_examples=a.prompt_examples,
                       gate_only=getattr(a, "gate_only", False),
                       checkpoint_every=getattr(a, "checkpoint_every", 0),
                       max_seconds=getattr(a, "max_seconds", None),
                       package_id=getattr(a, "package_id", None),
                       code_commit=getattr(a, "code_commit", None),
                       batch_gate_mode=getattr(a, "batch_gate_mode", None))
    except TimeLimitReached as e:
        print(f"[D-A17] time limit reached, partial saved: {e}", flush=True)
        sys.exit(TIME_LIMIT_EXIT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--model-dir")
    r.add_argument("--langs", required=True)
    r.add_argument("--schemes", default="fp,u16,u8")
    r.add_argument("--split", choices=("dev", "devtest"), default="devtest")
    r.add_argument("--flores-dir", default="~/tenzo-refs/datasets/flores200")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--regime", choices=("bf16", "bf16_kv32", "legacy32", "fp32"), default="bf16")
    r.add_argument("--device-map", default=None)
    r.add_argument("--gate-only", action="store_true")
    r.add_argument("--checkpoint-every", type=int, default=0)
    r.add_argument("--max-seconds", type=float, default=None)
    r.add_argument("--package-id", default=None)
    r.add_argument("--code-commit", default=None)
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    r.add_argument("--batch-size", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--prompt-examples", type=int, default=PROMPT_EXAMPLES)
    r.add_argument("--batch-gate-mode", choices=("harm_equivalence", "kl"), default=None)
    p = sub.add_parser("power")
    p.add_argument("--probe-root", required=True)
    p.add_argument("--pair", choices=list(PAIRS), required=True)
    p.add_argument("--flores-dir", default="~/tenzo-refs/datasets/flores200")
    p.add_argument("--out", required=True)
    p.add_argument("--b-outer", type=int, default=400)
    p.add_argument("--b-inner", type=int, default=400)
    v = sub.add_parser("verdict")
    v.add_argument("--root", required=True)
    v.add_argument("--pair", choices=list(PAIRS), required=True)
    v.add_argument("--split", default="devtest")
    v.add_argument("--flores-dir", default="~/tenzo-refs/datasets/flores200")
    v.add_argument("--power")
    v.add_argument("--out", required=True)
    su = sub.add_parser("summary")
    su.add_argument("--verdicts", required=True, help="comma-separated verdict JSON files")
    su.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "power":
        power = compute_power(pathlib.Path(a.probe_root), a.pair, pathlib.Path(a.flores_dir), pathlib.Path(a.out),
                              b_outer=a.b_outer, b_inner=a.b_inner)
    elif a.cmd == "verdict":
        pw = json.loads(pathlib.Path(a.power).read_text()) if a.power else None
        analyze_main(pathlib.Path(a.root), a.pair, a.split, pathlib.Path(a.flores_dir), pw, pathlib.Path(a.out))
    elif a.cmd == "summary":
        out = summarize_verdicts(a.verdicts.split(","))
        print(json.dumps(out, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
