#!/usr/bin/env python3
"""D-A22 part A: Global-MMLU accuracy under cached KV compression (legacy32).

Rule: PLAN.md (claude/2026-12-22-bits @ 7fe68dc5), three D-A22 records (02.01 02:25, 02.29, 02:33,
amendments 1-9 take precedence).

Dataset: CohereLabs/Global-MMLU @ 0e619dbeb34206cd48705a1a0ea7fb21cae09993, test split, Apache-2.0.
Filter: English prompt (question stripped, options stripped, lines A. .. D. .., Answer:) <= 600 chars;
drop the 5 questions whose German answer differs from the English one -> 11 180 questions (11 185 before).

Three modes:
  probe  Mistral-7B base, pol + deu, 3000 questions, seed 0, fp/u16/u8; prints R, accuracy, speed and
         checks the package gate on 200 questions (batched exact-length groups vs singles)
  check  fp only, 2000 questions, adapted sibling models; outputs feed the accuracy gate (> 30 % fp)
  main   fp and u8 on all questions, resumes after interruption and reuses already computed fp

The prompt cache is compressed over the whole prompt; the LM head is applied only at the last position.
Output per question and state: id, answer, four log probabilities (no question text).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
import bits_measure as BM  # noqa: E402
from bits_da22 import ci, PAIRS as B_PAIRS, verdict_rule, verdict_note  # noqa: E402
from tenzo.kv.runners import HFRunner  # noqa: E402

DATASET = "CohereLabs/Global-MMLU"
REVISION = "0e619dbeb34206cd48705a1a0ea7fb21cae09993"
PROMPT_MAX = 600
B, SEED = 10000, 0
G = 32
LANG_CODE = {"eng": "en", "deu": "de", "pol": "pl", "ell": "el", "fra": "fr", "ukr": "uk"}
# A pairs: (tag, model a taught x, model b taught y).  CoT-SFT is printed separately.
A_PAIRS = [
    dict(tag="Mistral-7B", a="bielik-7b", x="pol", b="leolm-7b", y="deu"),
    dict(tag="Llama-2-7B", a="qra-7b", x="pol", b="leolm-llama2-7b", y="deu"),
    dict(tag="D-A20", a="pllum-8b", x="pol", b="krikri-8b", y="ell"),
]
A_COT = dict(tag="CoT-SFT", a="qwen3-8b-de", x="deu", b="qwen3-8b-fr", y="fra")
A_PLACEBO = ("ukr", "fra")
A_MODELS_LOCAL = dict(BM.MODELS)
A_MODELS_LOCAL.update({
    "qwen3-8b-de": ("lightonai/Qwen3-8B-DE", "fe14e4e54a5ad6dafbbbaed05b8ec4418097af6f", "qwen_nobos", "Qwen3", 0),
    "qwen3-8b-fr": ("lightonai/Qwen3-8B-FR", "a53d601e18842b62bd43b3718cf3900ba2d7bbf6", "qwen_nobos", "Qwen3", 0),
})
A_NEEDED = ["mistral-7b", "bielik-7b", "leolm-7b", "llama-2-7b", "qra-7b", "leolm-llama2-7b",
            "llama-3.1-8b", "pllum-8b", "krikri-8b", "qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr"]
BASE_TOKEN_FLIP = dict(pol=6.631092138029171 / 100, deu=6.776659209545116 / 100)
# core_ds_72 (02.01 02:45): answer token ids are the context form encode(prompt + " X") - encode(prompt).
# These values are fixed expectations for every tokenizer used by D-A22 part A.
EXPECTED_ANSWER_IDS = {
    "11c08db21487c885d8c792180f0be237f6a261b89a46f128a6a80a3aa4bd1720": {"A": 330, "B": 365, "C": 334, "D": 384},  # mistral-7b
    "fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc": {"A": 330, "B": 365, "C": 334, "D": 384},  # bielik/leolm
    "f7b50bcf6d6672eade5e43514d48e9c1e4e63a56aef7b14acdaca94ce93436f7": {"A": 319, "B": 350, "C": 315, "D": 360},  # llama-2-7b
    "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e": {"A": 319, "B": 350, "C": 315, "D": 360},  # llama2 group
    "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b": {"A": 362, "B": 426, "C": 356, "D": 423},  # llama-3.1/pllum
    "1b12728a215cde26d96f3add66a7a10f0e47147afbf2e677cc0a70ba49228ada": {"A": 362, "B": 426, "C": 356, "D": 423},  # krikri
    "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539": {"A": 362, "B": 425, "C": 356, "D": 422},  # qwen3-8b
    "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4": {"A": 362, "B": 425, "C": 356, "D": 422},  # qwen3-8b-de/fr
}


# ---------------------------------------------------------------- tiny tokenizer (selftest) and real tokenizer
class TinyTokenizer:
    """Character-level tokenizer for the CPU selftest. Keeps ' A'..' D' as single tokens 1..4 in context."""
    A = {" A": 1, " B": 2, " C": 3, " D": 4}

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            hit = None
            for tok, tid in self.A.items():
                if text.startswith(tok, i):
                    hit = (tok, tid)
                    break
            if hit:
                ids.append(hit[1])
                i += len(hit[0])
            else:
                ids.append(5 + (ord(text[i]) % 250))
                i += 1

        class Out:
            def __init__(self, ids):
                self.ids = ids
        return Out(ids)

    def decode(self, ids, skip_special_tokens=False):
        return "".join("<A>" if i == 1 else "<B>" if i == 2 else "<C>" if i == 3 else "<D>" if i == 4 else "?" for i in ids)


def load_tokenizer(model_dir=None, model=None, tokenizer_path=None):
    from tokenizers import Tokenizer
    if tokenizer_path:
        b = pathlib.Path(tokenizer_path).read_bytes()
        return Tokenizer.from_str(b.decode("utf-8")), tokenizer_path
    if model_dir:
        p = pathlib.Path(model_dir) / "tokenizer.json"
        if p.exists():
            return Tokenizer.from_str(p.read_text(encoding="utf-8")), str(p)
    if model and model in A_MODELS_LOCAL:
        repo, rev = A_MODELS_LOCAL[model][0], A_MODELS_LOCAL[model][1]
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo, "tokenizer.json", revision=rev)
        return Tokenizer.from_str(pathlib.Path(p).read_text(encoding="utf-8")), p
    raise ValueError("tokenizer not found: pass --tokenizer or --model-dir with tokenizer.json")


def token_check(tok, sample_prompt=None, expected=None):
    """Check answer tokens ' A'..' D' in context after Answer:. expected: hard-coded ids from core_ds_72."""
    letters = "ABCD"
    isolated = {}
    for c in letters:
        ids = tok.encode(f" {c}", add_special_tokens=False).ids
        isolated[c] = ids
    dummy = sample_prompt or "Question?\nA. one\nB. two\nC. three\nD. four\nAnswer:"
    pre = tok.encode(dummy, add_special_tokens=True).ids
    ctx = {}
    for c in letters:
        full = tok.encode(dummy + f" {c}", add_special_tokens=True).ids
        if full[:len(pre)] != pre:
            raise ValueError(f"prompt tokenization changed when appending answer {c!r}")
        tail = full[len(pre):]
        if len(tail) != 1:
            raise ValueError(f"answer token for ' {c}' is not one token in context: {tail}")
        ctx[c] = int(tail[0])
        if expected is not None and ctx[c] != expected[c]:
            raise ValueError(f"answer token id for {c!r}: got {ctx[c]}, expected {expected[c]}")
    return dict(in_context_ids=ctx, isolated_ids=isolated,
                isolated_single={c: len(isolated[c]) == 1 for c in letters},
                in_context_single={c: True for c in letters},
                expected_ids=expected,
                note="isolated encode(' A') adds SentencePiece leading space in some tokenizers; the context form after Answer: is one token everywhere")


# ---------------------------------------------------------------- dataset
def format_prompt(row):
    """Question stripped, options stripped, lines A. .. D. .. and Answer:; outer whitespace only is stripped."""
    q = str(row["question"]).strip()
    lines = [q]
    for c in "ABCD":
        val = row["option_" + c.lower()]
        lines.append(f"{c}. {str(val).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def _table(lang, dataset_dir=None):
    import pandas as pd
    code = LANG_CODE[lang]
    if dataset_dir:
        p = pathlib.Path(dataset_dir) / f"{code}.parquet"
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(DATASET, f"{code}/test-00000-of-00001.parquet", repo_type="dataset", revision=REVISION)
    return pd.read_parquet(p)


def load_filtered(dataset_dir=None, langs=("eng",), need_meta=True):
    """Return filtered English table, dict of target tables, and metadata; filter uses English prompt <= 600 and drops German answer mismatches."""
    cache = {}
    def get(l):
        if l not in cache:
            cache[l] = _table(l, dataset_dir)
        return cache[l]
    en, de = get("eng"), get("deu")
    if len(en) != len(de) or list(en["sample_id"]) != list(de["sample_id"]):
        raise ValueError("English and German tables differ in sample ids or order")
    en_prompts = [format_prompt(r) for _, r in en.iterrows()]
    len_ok = np.array([len(p) <= PROMPT_MAX for p in en_prompts])
    same_ans = (en["answer"].to_numpy() == de["answer"].to_numpy())
    keep = len_ok & same_ans
    idx = np.where(keep)[0]
    real = len(en) == 14042
    meta = dict(dataset=DATASET, revision=REVISION, split="test", license="Apache-2.0",
                filter="English prompt (question/options stripped, lines A. .. D. .., Answer:) <= 600 chars, drop German answer mismatches",
                n_raw=len(en), n_len_ok=int(len_ok.sum()), n_answer_drop=int((~same_ans).sum()),
                n_kept=int(len(idx)))
    if real:
        assert len(idx) == 11180 and int(len_ok.sum()) == 11185, (len(idx), int(len_ok.sum()))
    out = {"en": en, "idx": idx, "ids": [str(x) for x in en["sample_id"].iloc[idx]],
           "answers": [str(x) for x in en["answer"].iloc[idx]], "meta": meta, "tables": {}}
    for l in langs:
        t = get(l)
        if list(t["sample_id"]) != list(en["sample_id"]):
            raise ValueError(f"{l}: sample ids differ from English")
        # answers after dropping the five German mismatches agree everywhere in the real dataset
        if l != "eng" and not (t["answer"].iloc[idx].to_numpy() == en["answer"].iloc[idx].to_numpy()).all():
            raise ValueError(f"{l}: answers differ from English among kept questions")
        out["tables"][l] = t
    return out


def select_indices(n, count, seed):
    if not count or count >= n:
        return np.arange(n)
    idx = np.random.default_rng(seed).choice(n, size=int(count), replace=False)
    return np.sort(idx)


def build_prompts(data, lang, sel):
    t = data["tables"][lang]
    rows = t.iloc[data["idx"][sel]]
    return [format_prompt(r) for _, r in rows.iterrows()]


# ---------------------------------------------------------------- scoring under a compressed cache
class BatchHook:
    """Apply u<L> (Hadamard rotation, groups of 32 channels) to all rows of a batched sequence."""

    def __init__(self, scheme, device, levels=16):
        assert scheme in ("u16", "u8"), scheme
        self.scheme = scheme
        self.L = int(scheme[1:])
        self.device = device
        self.layers_seen = set()

    def __call__(self, k, v, layer):
        self.layers_seen.add(int(layer))
        n = (self.L - 1)
        B = k.shape[0]
        nn = torch.full((B, 1, 1, 1, 1), n, dtype=torch.float32, device=k.device)
        def q(x):
            R = BM.rotation(x)
            y = x @ R
            shp = y.shape
            assert shp[-1] % G == 0
            z = BM.uniform_levels(y.reshape(*shp[:-1], shp[-1] // G, G), nn).reshape(shp)
            return z @ R.T
        return q(k), q(v)


class MMLURunner:
    def __init__(self, runner: HFRunner, tokenizer, answer_tokens):
        self.r = runner
        self.tok = tokenizer
        self.ans = answer_tokens
        self.meter = BM.Meter(runner, 64)
        self.hooks = {}

    def hook(self, scheme):
        if scheme == "fp":
            return None
        if scheme not in self.hooks:
            self.hooks[scheme] = BatchHook(scheme, self.r.device)
        return self.hooks[scheme]

    def score_batch(self, seqs, scheme):
        """seqs: list of equal-length token lists. Returns log p of ' A'..' D' at the last position [B,4]."""
        assert len({len(s) for s in seqs}) == 1, "batch must have equal token length"
        inp = torch.tensor(seqs, dtype=torch.long, device=self.r.device)
        self.r.state.hook = self.hook(scheme)
        self.r.state.masks = None
        with torch.no_grad():
            h = self.r.inner(input_ids=inp, use_cache=False).last_hidden_state[:, -1]
            z = self.meter.logits(h)          # [B, vocab] fp64 logits, last position only
            lp = torch.log_softmax(z, -1)
            out = lp[:, [self.ans[c] for c in "ABCD"]]
        self.r.state.hook = None
        return out.double().cpu().numpy()

    def score_batch_layer_group(self, seqs, scheme):
        """Layer-by-layer scoring for a group of questions of any lengths: one fp32 copy of each
        layer's weights per group, every question passed through the layer separately with B = 1;
        lm_head weights are also cast to fp32 once per group.  No padding and no padding masks."""
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        inner = self.r.inner
        hook = self.hook(scheme)
        self.r.state.hook = hook
        self.r.state.masks = None
        if hook is not None:
            hook.layers_seen = set()
        with torch.no_grad():
            params = inspect.signature(create_causal_mask).parameters
            embeds_arg = "inputs_embeds" if "inputs_embeds" in params else "input_embeds"
            inps = [torch.tensor([s], dtype=torch.long, device=self.r.device) for s in seqs]
            hs = [inner.embed_tokens(inp) for inp in inps]
            pos = [torch.arange(len(s), dtype=torch.long, device=self.r.device).unsqueeze(0) for s in seqs]
            pos_embs = [inner.rotary_emb(h, p) for h, p in zip(hs, pos)]
            mistral_sliding = (inner.config.model_type == "mistral" and getattr(inner.config, "sliding_window", None) is not None)
            has_sliding = bool(getattr(inner, "has_sliding_layers", False))
            masks = []
            for h, p in zip(hs, pos):
                mk = dict(config=inner.config, attention_mask=None, past_key_values=None, position_ids=p)
                mk[embeds_arg] = h
                if "cache_position" in params:
                    mk["cache_position"] = p[0]
                if mistral_sliding:
                    masks.append({"full_attention": create_sliding_window_causal_mask(**mk)})
                else:
                    mm = {"full_attention": create_causal_mask(**mk)}
                    if has_sliding:
                        mm["sliding_attention"] = create_sliding_window_causal_mask(**mk)
                    masks.append(mm)
            for layer in inner.layers:
                self.r._layer_f32.clear()
                for sub in layer.modules():
                    if isinstance(sub, torch.nn.Linear):
                        self.r._layer_f32[sub] = (sub.weight.float(), None if sub.bias is None else sub.bias.float())
                for i in range(len(hs)):
                    self.r.state.idx = i
                    att_type = getattr(layer, "attention_type", "full_attention") or "full_attention"
                    out = layer(hs[i], attention_mask=masks[i][att_type], position_ids=pos[i],
                                past_key_values=None, use_cache=False, cache_position=pos[i][0],
                                position_embeddings=pos_embs[i])
                    hs[i] = out[0] if isinstance(out, tuple) else out
                self.r._layer_f32.clear()
            if hook is not None:
                expected = set(range(len(inner.layers)))
                if not expected <= hook.layers_seen:
                    raise RuntimeError(f"compression hook saw layers {sorted(hook.layers_seen)}, expected {sorted(expected)}")
            last = [inner.norm(h)[0, -1] for h in hs]
            orig_w, orig_b = self.r.lm_w, getattr(self.r, "lm_b", None)
            try:
                self.r.lm_w = orig_w.to(self.r.device).float()
                if orig_b is not None:
                    self.r.lm_b = orig_b.to(self.r.device).float()
                outs = []
                for h in last:
                    z = self.meter.logits(h.unsqueeze(0))
                    lp = torch.log_softmax(z, -1)
                    outs.append(lp[:, [self.ans[c] for c in "ABCD"]])
                res = torch.cat(outs, 0).double().cpu().numpy()
            finally:
                self.r.lm_w, self.r.lm_b = orig_w, orig_b
        self.r.state.hook = None
        return res

    def tokenize_prompts(self, prompts, qids, expected):
        out = []
        for qid, p in zip(qids, prompts):
            pre = self.tok.encode(p, add_special_tokens=True).ids
            for c in "ABCD":
                full = self.tok.encode(p + f" {c}", add_special_tokens=True).ids
                tail = full[len(pre):]
                if full[:len(pre)] != pre or len(tail) != 1 or int(tail[0]) != int(expected[c]):
                    raise ValueError(f"answer token check failed for question {qid}: letter {c}, tail={tail}, expected={expected[c]}")
            out.append(pre)
        return out

    def score_grouped(self, ids_list, index_list, scheme, batch_size):
        """Group questions by exact token length (no padding, no masks), process in chunks, return results by index."""
        groups = {}
        for idx, ids in zip(index_list, ids_list):
            groups.setdefault(len(ids), []).append((idx, ids))
        out = {}
        for length in sorted(groups):
            items = groups[length]
            for b0 in range(0, len(items), batch_size):
                chunk = items[b0:b0 + batch_size]
                logp = self.score_batch([ids for _, ids in chunk], scheme)
                for (idx, _), row in zip(chunk, logp):
                    out[idx] = [float(x) for x in row]
        return out


def read_jsonl(path):
    rows = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rows[r["id"]] = r
    return rows


def load_jsonl_resume(path: pathlib.Path):
    """Load a partial JSONL result file for resume: discard an unfinished last line (no trailing
    newline), drop duplicates by id, and rewrite the cleaned file atomically only if needed."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    changed = False
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n")
        raw = raw[:cut + 1] if cut >= 0 else b""
        changed = True
    rows = {}
    lines = raw.decode("utf-8").splitlines() if raw else []
    for ln in lines:
        if not ln.strip():
            changed = True
            continue
        r = json.loads(ln)
        qid = r["id"]
        if qid in rows:
            changed = True
        rows[qid] = r
    if changed:
        atomic_write_jsonl(path, rows, list(rows.keys()))
    return rows


def atomic_write_jsonl(path: pathlib.Path, rows, order):
    path.parent.mkdir(parents=True, exist_ok=True)
    seen, lines = set(), []
    for qid in order:
        if qid in rows:
            lines.append(json.dumps(rows[qid], ensure_ascii=False))
            seen.add(qid)
    for qid in sorted(rows):
        if qid not in seen:
            lines.append(json.dumps(rows[qid], ensure_ascii=False))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(("\n".join(lines) + ("\n" if lines else "")))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: pathlib.Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def find_fp_files(reuse_roots, lang):
    """Collect fp.jsonl files for a language under reuse roots (a direct run dir or a tree of model dirs)."""
    out = []
    for root in reuse_roots or []:
        p = pathlib.Path(root)
        if p.is_file():
            out.append(p)
            continue
        cands = [p / lang / "fp.jsonl", p / f"{lang}_fp.jsonl"]
        out.extend([c for c in cands if c.exists()])
        if p.exists():
            out.extend(sorted(p.glob(f"*/{lang}/fp.jsonl")))
            out.extend(sorted(p.glob(f"*/*/{lang}/fp.jsonl")))
    return list(dict.fromkeys(out))


def _norm_card(card):
    if card is None:
        return None
    if isinstance(card, (list, tuple)):
        return [str(x) for x in card]
    return [str(card)]


def _meta_card(m):
    c = m.get("card")
    if c is None:
        info = m.get("info", {}) or {}
        c = info.get("gpus") or ([info.get("device")] if info.get("device") is not None else None)
    return _norm_card(c)


def _fp_source_meta(fp_file: pathlib.Path):
    for p in (fp_file.parent.parent / "meta.json", fp_file.parent / "meta.json"):
        if p.exists():
            return p, json.loads(p.read_text(encoding="utf-8"))
    return None, None


def get_git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def init_model(model_dir=None, model=None, device="cpu", regime="legacy32", threads=0):
    if model_dir:
        runner = HFRunner(model_dir, device, regime, threads or None, local_files_only=True, log=lambda *x: None)
    else:
        repo, rev = A_MODELS_LOCAL[model][0], A_MODELS_LOCAL[model][1]
        runner = HFRunner(repo, device, regime, threads or None, revision=rev, log=lambda *x: None)
    return runner


# ---------------------------------------------------------------- runner
def run_mmlu(mode, out, model=None, model_dir=None, tokenizer_path=None, langs=None, schemes=None,
             question_count=None, seed=0, batch_size=32, layer_group=64, gate_questions=200, device="cpu",
             regime="legacy32", threads=0, dataset_dir=None, reuse_fp=None, tokenizer=None, log=print,
             dataset_data=None, model_label=None):
    """Actual runner used by both the CLI and the CPU tiny-model selftest."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if langs is None:
        langs = ["pol", "deu"] if mode == "probe" else []
    if not langs:
        raise ValueError("--langs is required for check/main")
    if mode == "probe" and model and model != "mistral-7b":
        raise ValueError("probe mode is defined for Mistral-7B base only (got %s)" % model)
    if model in ("qwen3-8b-de", "qwen3-8b-fr") and mode in ("probe", "main") and not gate_questions:
        raise ValueError("package gate is mandatory before a CoT-SFT run")
    if layer_group < 0:
        raise ValueError("--layer-group must be >= 0")
    if layer_group > 0 and gate_questions <= 0:
        raise ValueError("--gate-questions must be > 0 when --layer-group > 0 (layer gate is mandatory)")
    if schemes is None:
        schemes = {"probe": ["fp", "u16", "u8"], "check": ["fp"], "main": ["fp", "u8"]}[mode]
    if question_count is None:
        question_count = {"probe": 3000, "check": 2000, "main": 0}[mode]
    t0 = time.time()
    if tokenizer is None:
        tokenizer, tok_src = load_tokenizer(model_dir, model, tokenizer_path)
        tok_sha = hashlib.sha256(pathlib.Path(tok_src).read_bytes()).hexdigest() if pathlib.Path(tok_src).exists() else None
    else:
        tok_src, tok_sha = "tiny-selftest", None
    expected = EXPECTED_ANSWER_IDS.get(tok_sha) if tok_sha else None
    if tok_sha and expected is None:
        raise ValueError(f"unknown tokenizer.json sha256 {tok_sha}: add its expected answer token ids to EXPECTED_ANSWER_IDS")
    data = dataset_data or load_filtered(dataset_dir, langs=tuple(dict.fromkeys(langs)))
    n_total = len(data["ids"])
    sel = select_indices(n_total, question_count, seed)
    ids_sel = [data["ids"][i] for i in sel]
    answers_sel = {data["ids"][i]: data["answers"][i] for i in sel}
    prompts = {lang: build_prompts(data, lang, sel) for lang in langs}
    # token checks on the first actual prompt of each language
    tchecks = {lang: token_check(tokenizer, prompts[lang][0] if prompts[lang] else None, expected) for lang in langs}
    # all answer ids must agree across languages (same tokenizer)
    ans_ids = {lang: tchecks[lang]["in_context_ids"] for lang in langs}
    if len({tuple(sorted(v.items())) for v in ans_ids.values()}) != 1:
        raise ValueError("answer token ids differ between languages")
    expected_ids = ans_ids[langs[0]]
    runner = init_model(model_dir, model, device, regime, threads)
    labels = model_label or (model if model else (str(model_dir) if model_dir else "local"))
    info = runner.info()
    card = _norm_card(info.get("gpus") or [str(info.get("device", device))])
    meta_p = out / "meta.json"
    existing = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else None
    have_jsonl = any(out.rglob("*.jsonl"))
    if existing is not None:
        old_batch = existing.get("batch_size")
        old_card = _meta_card(existing)
        if old_batch is not None and old_batch != batch_size:
            raise RuntimeError(f"existing results in {out} used batch_size {old_batch}, current run has {batch_size}")
        if old_card is not None and old_card != card:
            raise RuntimeError(f"existing results in {out} used card {old_card}, current run has {card}")
        if (old_batch is None or old_card is None) and (existing.get("runs") or have_jsonl):
            raise RuntimeError(f"existing results in {out} have no batch_size/card in meta; refusing to mix sessions")
    elif have_jsonl:
        raise RuntimeError(f"existing results in {out} have no meta.json with batch_size/card; refusing to mix sessions")
    meta = existing or {}
    meta.update(dict(mode=mode, model=labels, model_dir=str(model_dir) if model_dir else None,
                     tokenizer_source=tok_src, tokenizer_sha256=tok_sha,
                     answer_tokens=tchecks, dataset=data["meta"], selection=dict(n_total=n_total, n_questions=int(len(sel)),
                                                                                 seed=seed, question_count=question_count,
                                                                                 ids_sha256=hashlib.sha256("\n".join(ids_sel).encode()).hexdigest()),
                     langs=langs, schemes=schemes, batch_size=batch_size, layer_group=layer_group,
                     card=card, commit=get_git_commit(), regime=regime, device=device, info=info))
    meta.setdefault("runs", {})
    if tokenizer is not None and tok_src == "tiny-selftest":
        meta["answer_tokens"] = {lang: {k: v for k, v in tchecks[lang].items() if k in ("in_context_ids", "isolated_ids", "isolated_single", "in_context_single")} for lang in langs}
    mmlu = MMLURunner(runner, tokenizer, expected_ids)
    # tokenize all selected prompts once per language, verifying the four context answer tokens on every question
    seqs = {lang: mmlu.tokenize_prompts(prompts[lang], ids_sel, expected_ids) for lang in langs}
    # ---------------- package gate (probe mode): batched equal-length groups vs singles
    package_single = None
    if mode in ("probe", "main") and gate_questions:
        n_gate = min(int(gate_questions), len(sel))
        gate_idx = list(range(n_gate))
        # singles for fp and every compressed state, on both/all probe languages pooled
        single, batched = {}, {}
        for scheme in schemes:
            single[scheme] = {}
            batched[scheme] = {}
            for lang in langs:
                for i in gate_idx:
                    single[scheme][lang, i] = mmlu.score_batch([seqs[lang][i]], scheme)[0]
                g = mmlu.score_grouped([seqs[lang][i] for i in gate_idx], gate_idx, scheme, batch_size)
                for i in gate_idx:
                    batched[scheme][lang, i] = g[i]
        all_keys = [(lang, i) for lang in langs for i in gate_idx]
        gate = {}
        fp_single, fp_batch = single["fp"], batched["fp"]
        fp_max = max(float(np.abs(np.array(fp_batch[k]) - np.array(fp_single[k])).max()) for k in all_keys)
        fp_same = all(int(np.argmax(fp_batch[k])) == int(np.argmax(fp_single[k])) for k in all_keys)
        gate["fp"] = dict(questions=len(all_keys), max_abs_dlogp=fp_max, same_answers=bool(fp_same),
                          passed=bool(fp_same and fp_max <= 1e-3))
        ok = gate["fp"]["passed"]
        for scheme in schemes:
            if scheme == "fp":
                continue
            d_pkg, d_cmp = [], []
            same_pkg = 0
            same_cmp = 0
            for k in all_keys:
                a = np.array(single[scheme][k]); b = np.array(batched[scheme][k]); z = np.array(fp_single[k])
                d_pkg.append(float(np.abs(b - a).max()))
                d_cmp.append(float(np.abs(a - z).max()))
                same_pkg += int(int(np.argmax(a)) != int(np.argmax(b)))
                same_cmp += int(int(np.argmax(a)) != int(np.argmax(z)))
            med_pkg = float(np.median(d_pkg))
            med_cmp = float(np.median(d_cmp))
            passed = bool(med_pkg <= 0.25 * med_cmp) if med_cmp > 0 else bool(med_pkg <= 0.0)
            gate[scheme] = dict(questions=len(all_keys),
                                median_pkg_vs_single=med_pkg,
                                median_compressed_vs_fp=med_cmp,
                                different_answers_pkg_vs_single=int(same_pkg),
                                different_answers_compressed_vs_fp=int(same_cmp),
                                passed=passed)
            ok = ok and passed
        package_single = single
        meta["package_gate"] = gate
        atomic_write_json(meta_p, meta)
        log(f"[gate] {labels} package vs singles on {len(all_keys)} question-responses: fp max|dlp|={fp_max:.2e} same={fp_same}; "
            + "; ".join(f"{sc} median pkg-single={v['median_pkg_vs_single']:.3g} median compressed-fp={v['median_compressed_vs_fp']:.3g} "
                        f"diff answers pkg={v['different_answers_pkg_vs_single']} compressed={v['different_answers_compressed_vs_fp']}"
                        for sc, v in gate.items() if sc != "fp"))
        if not ok:
            raise RuntimeError("package gate failed: fp or compressed-vs-single median criterion not met")
    # ---------------- layer-by-layer gate (when --layer-group > 0)
    layer_gate = None
    if layer_group > 0 and gate_questions:
        n_gate = min(int(gate_questions), len(sel))
        gate_idx = list(range(n_gate))
        lg_schemes, ok = {}, True
        for scheme in schemes:
            if package_single is not None and scheme in package_single:
                ref = {(lang, i): package_single[scheme][lang, i] for lang in langs for i in gate_idx}
            else:
                ref = {(lang, i): mmlu.score_batch([seqs[lang][i]], scheme)[0] for lang in langs for i in gate_idx}
            max_diff, exact, same_ans, n_checked = 0.0, True, True, 0
            for lang in langs:
                for c0 in range(0, len(gate_idx), layer_group):
                    chunk = gate_idx[c0:c0 + layer_group]
                    got = mmlu.score_batch_layer_group([seqs[lang][i] for i in chunk], scheme)
                    for row_i, i in enumerate(chunk):
                        a = np.asarray(got[row_i])
                        b = np.asarray(ref[lang, i])
                        if not np.array_equal(a, b):
                            exact = False
                        max_diff = max(max_diff, float(np.abs(a - b).max()))
                        if int(np.argmax(a)) != int(np.argmax(b)):
                            same_ans = False
                        n_checked += 1
            lg_schemes[scheme] = dict(questions=n_checked, max_abs_dlogp=max_diff,
                                      exact_zero=bool(exact), same_answers=bool(same_ans),
                                      passed=bool(exact and same_ans))
            ok = ok and lg_schemes[scheme]["passed"]
        layer_gate = dict(layer_group=layer_group, questions_per_language=n_gate, langs=langs,
                          schemes=lg_schemes, passed=bool(ok))
        meta["layer_group_gate"] = layer_gate
        atomic_write_json(meta_p, meta)
        log(f"[layer-gate] {labels} group={layer_group} on {n_gate} questions/language: "
            + "; ".join(f"{sc} max|dlp|={v['max_abs_dlogp']:.3g} exact={v['exact_zero']} same={v['same_answers']}"
                        for sc, v in lg_schemes.items()))
        if not ok:
            raise RuntimeError("layer-group gate failed: layer-by-layer log p is not exactly equal to single score_batch")
    elif layer_group == 0:
        meta.pop("layer_group_gate", None)
    # ---------------- measure
    reuse_roots = reuse_fp or []
    for scheme in schemes:
        for lang in langs:
            fpath = out / lang / f"{scheme}.jsonl"
            done = load_jsonl_resume(fpath)
            reused = 0
            if scheme == "fp":
                for fp_file in find_fp_files(reuse_roots, lang):
                    src_p, src_m = _fp_source_meta(fp_file)
                    if src_m is None:
                        raise RuntimeError(f"reused fp {fp_file}: meta.json with batch_size/card not found")
                    sb = src_m.get("batch_size")
                    sc = _meta_card(src_m)
                    if sb != batch_size:
                        raise RuntimeError(f"reused fp {src_p}: batch_size {sb}, current run has {batch_size}")
                    if sc != card:
                        raise RuntimeError(f"reused fp {src_p}: card {sc}, current run has {card}")
                    for qid, row in read_jsonl(fp_file).items():
                        if qid in answers_sel and qid not in done:
                            done[qid] = row
                            reused += 1
            todo_pos = [j for j, qid in enumerate(ids_sel) if qid not in done]
            elapsed = 0.0
            n_new = 0
            tok_count = 0
            if todo_pos:
                t1 = time.time()
                fpath.parent.mkdir(parents=True, exist_ok=True)
                since_fsync = 0
                with open(fpath, "a", encoding="utf-8") as fout:
                    if layer_group > 0:
                        for c0 in range(0, len(todo_pos), layer_group):
                            chunk = todo_pos[c0:c0 + layer_group]
                            lp = mmlu.score_batch_layer_group([seqs[lang][j] for j in chunk], scheme)
                            for j, row in zip(chunk, lp):
                                qid = ids_sel[j]
                                rec = dict(id=qid, answer=answers_sel[qid],
                                           logp_A=float(row[0]), logp_B=float(row[1]),
                                           logp_C=float(row[2]), logp_D=float(row[3]))
                                done[qid] = rec
                                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                fout.flush()
                                since_fsync += 1
                                if since_fsync >= 100:
                                    os.fsync(fout.fileno())
                                    since_fsync = 0
                            tok_count += sum(len(seqs[lang][j]) for j in chunk)
                            n_new += len(chunk)
                    else:
                        groups = {}
                        for j in todo_pos:
                            groups.setdefault(len(seqs[lang][j]), []).append(j)
                        for length in sorted(groups):
                            items = groups[length]
                            for b0 in range(0, len(items), batch_size):
                                chunk = items[b0:b0 + batch_size]
                                lp = mmlu.score_batch([seqs[lang][j] for j in chunk], scheme)
                                for j, row in zip(chunk, lp):
                                    qid = ids_sel[j]
                                    rec = dict(id=qid, answer=answers_sel[qid],
                                               logp_A=float(row[0]), logp_B=float(row[1]),
                                               logp_C=float(row[2]), logp_D=float(row[3]))
                                    done[qid] = rec
                                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    fout.flush()
                                    since_fsync += 1
                                    if since_fsync >= 100:
                                        os.fsync(fout.fileno())
                                        since_fsync = 0
                                tok_count += length * len(chunk)
                                n_new += len(chunk)
                    if since_fsync:
                        os.fsync(fout.fileno())
                elapsed = time.time() - t1
            # full atomic write in stable order at the end of the cell
            atomic_write_jsonl(fpath, done, ids_sel)
            total_tokens = sum(len(seqs[lang][j]) for j in todo_pos)
            meta["runs"][f"{lang}_{scheme}"] = dict(
                file=str(fpath.relative_to(out)), questions=len(ids_sel), computed=n_new,
                batch_size=batch_size, layer_group=layer_group, card=card,
                already_done=len(ids_sel) - len(todo_pos), reused_fp=reused if scheme == "fp" else 0,
                elapsed_s=round(elapsed, 3), tokens=int(total_tokens),
                seconds_per_pass=round(elapsed / n_new, 4) if n_new > 0 and elapsed > 0 else None,
                tokens_per_s=round(total_tokens / elapsed, 1) if elapsed > 0 else None,
                questions_per_s=round(n_new / elapsed, 3) if elapsed > 0 else None)
            meta["runs"][f"{lang}_{scheme}"]["rows"] = len(done)
            atomic_write_json(meta_p, meta)
            spp = meta["runs"][f"{lang}_{scheme}"]["seconds_per_pass"]
            log(f"[{labels}] {lang} {scheme}: computed {n_new}/{len(ids_sel)} (reused fp {reused if scheme == 'fp' else 0}), "
                f"{elapsed:.1f}s, {spp} s/pass, layer_group={layer_group}")
    meta["elapsed_s"] = round(time.time() - t0, 2)
    atomic_write_json(meta_p, meta)
    # probe report
    if mode == "probe":
        rep = probe_report(out, langs=langs)
        meta["probe_report"] = rep
        atomic_write_json(meta_p, meta)
        c3 = rep.get("combined_three_bits") or {}
        log(f"[probe] {labels}: R={rep['R']:.3f} acc={rep['accuracy_pp']} speed={rep['speed']} "
            f"D={c3.get('D')} net_loss_pp={c3.get('net_loss_pp')} k={c3.get('k')} k_ci={c3.get('k_ci')} "
            f"second_condition={c3.get('second_condition')}")
    return meta


# ---------------------------------------------------------------- analysis
def load_rows(path):
    return read_jsonl(pathlib.Path(path))


def row_accuracy(rows, ids):
    out = np.zeros(len(ids), float)
    for i, qid in enumerate(ids):
        r = rows.get(qid)
        if r is None:
            raise KeyError(qid)
        vals = [float(r[f"logp_{c}"]) for c in "ABCD"]
        out[i] = float("ABCD"[int(np.argmax(vals))] == r["answer"])
    return out


def probe_report(out, langs=("pol", "deu"), draws=B, seed=SEED):
    out = pathlib.Path(out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    schemes = meta.get("schemes", ["fp", "u16", "u8"])
    acc, changed = {}, {}
    common_ids = None
    rows_by = {}
    for lang in langs:
        rows_s = {}
        for sch in schemes:
            rows = load_rows(out / lang / f"{sch}.jsonl")
            rows_s[sch] = rows
            ids = sorted(rows)
            if common_ids is None:
                common_ids = ids
            elif ids != common_ids:
                raise ValueError(f"{lang} {sch}: question ids differ")
        rows_by[lang] = rows_s
        acc[lang] = {}
        changed[lang] = {}
        for sch in schemes:
            arr = row_accuracy(rows_s[sch], common_ids)
            acc[lang][sch] = float(arr.mean())
        fp = rows_s["fp"]
        for sch in schemes[1:]:
            a = []
            for qid in common_ids:
                v0 = [float(fp[qid][f"logp_{c}"]) for c in "ABCD"]
                v1 = [float(rows_s[sch][qid][f"logp_{c}"]) for c in "ABCD"]
                a.append(int(np.argmax(v0)) != int(np.argmax(v1)))
            changed[lang][sch] = float(np.mean(a))
    ratios = {}
    for lang in langs:
        ratios[lang] = changed[lang]["u8"] / BASE_TOKEN_FLIP[lang] if "u8" in changed[lang] and lang in BASE_TOKEN_FLIP else None
    vals = [v for v in ratios.values() if v is not None]
    R = float(np.mean(vals)) if vals else None
    speed = {}
    for lang in langs:
        r = meta.get("runs", {}).get(f"{lang}_u8", {})
        speed[lang] = dict(tokens_per_s=r.get("tokens_per_s"), questions_per_s=r.get("questions_per_s"))
    # combined over languages, 3 bits (u8), pooled question-language responses
    combined = None
    if "u8" in schemes and common_ids:
        nq = len(common_ids)
        n_langs = len(langs)
        Nresp = nq * n_langs
        ans_changed = np.zeros(nq, float)
        corr_changed = np.zeros(nq, float)
        loss_diff = np.zeros(nq, float)
        fp_corr_total = 0.0
        q_corr_total = 0.0
        for lang in langs:
            fp_rows, q_rows = rows_by[lang]["fp"], rows_by[lang]["u8"]
            for i, qid in enumerate(common_ids):
                gold = fp_rows[qid]["answer"]
                v0 = [float(fp_rows[qid][f"logp_{c}"]) for c in "ABCD"]
                v1 = [float(q_rows[qid][f"logp_{c}"]) for c in "ABCD"]
                a0, a1 = int(np.argmax(v0)), int(np.argmax(v1))
                c0 = ("ABCD"[a0] == gold)
                c1 = ("ABCD"[a1] == gold)
                ans_changed[i] += int(a0 != a1)
                corr_changed[i] += int(c0 != c1)
                loss_diff[i] += int(c0) - int(c1)
                fp_corr_total += int(c0)
                q_corr_total += int(c1)
        C = bootstrap_questions(nq, draws, seed)
        changed_draw = C @ ans_changed / Nresp
        loss_draw = C @ loss_diff / Nresp
        flip_point = float(changed_draw[0])
        loss_point = float(loss_draw[0])
        k_draw = np.where(changed_draw > 0, loss_draw / np.where(changed_draw > 0, changed_draw ** 2, 1.0), np.nan)
        k_point = float(loss_point / flip_point ** 2) if flip_point > 0 else float("nan")
        def cidraw(arr):
            good = np.asarray(arr)[1:]
            good = good[np.isfinite(good)]
            if not len(good):
                return None
            return [float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))]
        loss_ci = cidraw(loss_draw)
        k_ci = cidraw(k_draw)
        n_ans = float(ans_changed.sum())
        n_corr = float(corr_changed.sum())
        D = n_corr / n_ans if n_ans > 0 else float("nan")
        combined = dict(n_questions=nq, n_languages=n_langs, n_responses=Nresp, scheme="u8",
                        accuracy_fp=fp_corr_total / Nresp, accuracy_u8=q_corr_total / Nresp,
                        changed_answers_fraction=flip_point,
                        changed_correctness_count=int(n_corr), changed_answers_count=int(n_ans),
                        D=D, disc_effective=max(0.55, D) if np.isfinite(D) else 0.55,
                        net_loss_fraction=loss_point, net_loss_pp=100 * loss_point,
                        k=k_point, draws=draws, seed=seed,
                        net_loss_pp_ci=[100 * x for x in loss_ci] if loss_ci else None,
                        k_ci=k_ci,
                        loss_positive=bool(loss_point > 0),
                        k_upper_ge_0_4=bool(k_ci is not None and k_ci[1] >= 0.4),
                        second_condition=bool(loss_point > 0 and k_ci is not None and k_ci[1] >= 0.4))
    rep = dict(
        langs=list(langs), schemes=schemes,
        accuracy={l: {s: acc[l][s] for s in schemes} for l in langs},
        changed_answers={l: {s: changed[l][s] for s in schemes[1:]} for l in langs},
        token_flip_reference={l: BASE_TOKEN_FLIP[l] for l in langs if l in BASE_TOKEN_FLIP},
        ratios={l: ratios[l] for l in langs}, R=R,
        accuracy_pp={l: {s: 100 * acc[l][s] for s in schemes} for l in langs},
        combined_three_bits=combined,
        speed=speed, package_gate=meta.get("package_gate"))
    return rep


# ---------------------------------------------------------------- A accuracy check and verdict analysis
def bootstrap_questions(n, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (b, n))
    C = np.zeros((b + 1, n), float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), n), idx.ravel()), 1.0)
    return C


def pair_cells(p):
    return [(p["a"], p["x"]), (p["b"], p["x"]), (p["a"], p["y"]), (p["b"], p["y"])]


def load_cell_arrays(root, model, lang, schemes=("fp", "u8")):
    """Read model/lang files under <root>/<model>; returns ids, accuracy arrays by scheme."""
    mroot = pathlib.Path(root) / model
    out = {}
    ids = None
    for sch in schemes:
        rows = load_rows(mroot / lang / f"{sch}.jsonl")
        cur = sorted(rows)
        if ids is None:
            ids = cur
        elif cur != ids:
            raise ValueError(f"{model}/{lang}/{sch}: ids differ")
        out[sch] = rows
    acc = {sch: row_accuracy(out[sch], ids) for sch in schemes}
    return ids, acc


def analyze_a_check(root, pairs=A_PAIRS, b=B, seed=SEED, log=print, expected_n=2000):
    """Accuracy gate: fp accuracy lower bound > 30 % in all four cells of a pair."""
    results, reasons = {}, []
    for p in pairs:
        cells = {}
        ok = True
        for model, lang in pair_cells(p):
            try:
                ids, acc = load_cell_arrays(root, model, lang, ("fp",))
            except Exception as e:
                reasons.append(f"{p['tag']} {model}/{lang}: {e}")
                ok = False
                continue
            n = len(ids)
            if expected_n is not None and n != expected_n:
                raise AssertionError(f"{model}/{lang}: {n} questions, expected {expected_n}")
            C = bootstrap_questions(n, b, seed)
            arr = C @ acc["fp"]
            accd = arr / n
            q = ci(accd)
            q["point"] = float(acc["fp"].mean())
            q["questions"] = n
            cells[f"{model}|{lang}"] = q
            if not (q["lo"] > 0.30):
                ok = False
        results[p["tag"]] = dict(cells=cells, eligible=bool(ok))
        log(f"A check advice {p['tag']}: eligible={ok} " + ", ".join(f"{k}: {v['point']*100:.1f}% [{v['lo']*100:.1f},{v['hi']*100:.1f}]" for k, v in cells.items()))
    eligible = [t for t, r in results.items() if r["eligible"]]
    out = dict(mode="check", seed=seed, draws=b, pairs=results, eligible_pairs=eligible,
               can_launch_main=bool(len(eligible) >= 2), reasons=reasons)
    return out


def _pair_draws_from_acc(p, cells, C, schemes=("fp", "u8"), scheme="u8"):
    """cells[(model,lang)] = {fp: bool array, u8: bool array}; return effect draws etc (question bootstrap)."""
    a, b, x, y = p["a"], p["b"], p["x"], p["y"]
    n = len(cells[(a, x)]["fp"])
    def loss(model, lang):
        fp = C @ cells[(model, lang)]["fp"].astype(float)
        cm = C @ cells[(model, lang)][scheme].astype(float)
        return 100.0 * (fp - cm) / n
    Lax, Lay = loss(a, x), loss(a, y)
    Lbx, Lby = loss(b, x), loss(b, y)
    ex = Lbx - Lax
    ey = Lay - Lby
    eff = 0.5 * (ex + ey)
    brother = 0.5 * (Lbx + Lay)
    own = 0.5 * (Lax + Lby)
    eminus = eff - 0.25 * brother
    return dict(effect=eff, lang_x=ex, lang_y=ey, brother=brother, own=own, eminus=eminus,
                ci=dict(lang_x=ci(ex), lang_y=ci(ey), effect=ci(eff), brother_loss=ci(brother),
                        own_loss=ci(own), effect_minus_quarter_brother=ci(eminus)))


def _meta_batch_card(root, model):
    p = pathlib.Path(root) / model / "meta.json"
    if not p.exists():
        return None, None
    m = json.loads(p.read_text(encoding="utf-8"))
    card = m.get("card")
    if card is None:
        card = (m.get("info", {}) or {}).get("gpus") or [(m.get("info", {}) or {}).get("device")]
    return m.get("batch_size"), card


def analyze_a_verdict(root, eligible, pairs=A_PAIRS, cot=A_COT, b=B, seed=SEED, log=print,
                       schemes=("fp", "u8"), scheme="u8", expected_n=11180, require_meta=True):
    """Main A analysis: equal-weight mean over eligible pairs, question bootstrap (10 000, seed 0).
    The eligible list is mandatory and comes from the accuracy check JSON; fewer than two pairs stops.
    Every loaded cell must contain exactly expected_n (11 180) questions.
    Verdict refuses if batch_size or card differs between the two models of a pair."""
    eligible = list(eligible or [])
    if len(eligible) < 2:
        return dict(mode="main", stopped=True, reason="eligible pair list must contain at least two pairs (from accuracy check)",
                    eligible_pairs=eligible, verdict=None, verdict_label=None, pairs={}, cot=None,
                    mean_effect=None, means_without_each_pair={}, placebo={}, placebo_warning={})
    pairs_to_load = [p for p in pairs if p["tag"] in eligible]
    cot_ok, cot_disabled = bool(cot), None
    if require_meta:
        for p in pairs_to_load:
            ba, ca = _meta_batch_card(root, p["a"])
            bb, cb = _meta_batch_card(root, p["b"])
            if ba is None or bb is None or ba != bb:
                return dict(mode="main", stopped=True,
                            reason=f"pair {p['tag']}: batch_size missing or different in the pair ({ba} vs {bb})",
                            eligible_pairs=eligible, verdict=None, verdict_label=None, pairs={}, cot=None,
                            mean_effect=None, means_without_each_pair={}, placebo={}, placebo_warning={})
            if ca is None or cb is None or ca != cb:
                return dict(mode="main", stopped=True,
                            reason=f"pair {p['tag']}: card differs in the pair ({ca} vs {cb})",
                            eligible_pairs=eligible, verdict=None, verdict_label=None, pairs={}, cot=None,
                            mean_effect=None, means_without_each_pair={}, placebo={}, placebo_warning={})
        if cot:
            ba, ca = _meta_batch_card(root, cot["a"])
            bb, cb = _meta_batch_card(root, cot["b"])
            if ba is None or bb is None or ba != bb:
                cot_ok, cot_disabled = False, f"pair CoT-SFT: batch_size missing or different ({ba} vs {bb})"
            elif ca is None or cb is None or ca != cb:
                cot_ok, cot_disabled = False, f"pair CoT-SFT: card differs ({ca} vs {cb})"
    cells, ids_common = {}, None
    for p in pairs_to_load:
        for model, lang in pair_cells(p):
            try:
                ids, acc = load_cell_arrays(root, model, lang, schemes)
            except Exception as e:
                return dict(mode="main", stopped=True,
                            reason=f"pair {p['tag']}: missing cell {model}|{lang} ({e})",
                            eligible_pairs=eligible, verdict=None, verdict_label=None, pairs={}, cot=None,
                            mean_effect=None, means_without_each_pair={}, placebo={}, placebo_warning={})
            if ids_common is None:
                ids_common = ids
            if ids != ids_common:
                raise ValueError(f"{model}/{lang}: question ids differ from other cells")
            if expected_n is not None and len(ids) != expected_n:
                raise AssertionError(f"{model}/{lang}: {len(ids)} questions, expected {expected_n}")
            cells[(model, lang)] = acc
    if cot and cot_ok:
        for model, lang in pair_cells(cot):
            try:
                ids, acc = load_cell_arrays(root, model, lang, schemes)
                if ids != ids_common:
                    raise ValueError("question ids differ from pair cells")
                if expected_n is not None and len(ids) != expected_n:
                    raise ValueError(f"{len(ids)} questions, expected {expected_n}")
            except Exception as e:
                cot_ok, cot_disabled = False, f"CoT-SFT missing/incomplete cell {model}|{lang}: {e}"
                break
            cells[(model, lang)] = acc
    if ids_common is None:
        return dict(mode="main", stopped=True, reason="no data for eligible pairs", eligible_pairs=eligible,
                    verdict=None, verdict_label=None, pairs={}, cot=None, mean_effect=None,
                    means_without_each_pair={}, placebo={}, placebo_warning={})
    n = len(ids_common)
    C = bootstrap_questions(n, b, seed)
    pair_results, draw_cache, eff_draws = {}, {}, {}
    for p in pairs:
        if p["tag"] not in eligible:
            pair_results[p["tag"]] = dict(eligible=False, skipped=True)
            continue
        d = _pair_draws_from_acc(p, cells, C, schemes, scheme)
        pair_results[p["tag"]] = dict(eligible=True, **d["ci"])
        draw_cache[p["tag"]] = d
        eff_draws[p["tag"]] = d["effect"]
    cot_res = None
    if cot and cot_ok:
        try:
            d = _pair_draws_from_acc(cot, cells, C, schemes, scheme)
            cot_res = dict(eligible=False, **d["ci"])  # descriptive only, never in the verdict mean
            pair_results[cot["tag"]] = cot_res
            draw_cache[cot["tag"]] = d
        except KeyError as e:
            log(f"skip CoT-SFT: missing {e}")
            cot_disabled = f"CoT-SFT missing cell ({e})"
    if cot_disabled:
        log(f"CoT-SFT row disabled: {cot_disabled}")
    representative = [p["tag"] for p in pairs if p["tag"] in eff_draws]
    if len(representative) < 2:
        return dict(mode="main", stopped=True, reason="fewer than two eligible pairs with data", eligible_pairs=eligible,
                    verdict=None, verdict_label=None, pairs=pair_results, cot=cot_res, mean_effect=None,
                    means_without_each_pair={}, placebo={}, placebo_warning={})
    eff_stack = np.stack([eff_draws[t] for t in representative], 0)
    mean_eff = ci(eff_stack.mean(0))
    brother_m = ci(np.mean([draw_cache[t]["brother"] for t in representative], 0))
    own_m = ci(np.mean([draw_cache[t]["own"] for t in representative], 0))
    eminus_m = ci(np.mean([draw_cache[t]["eminus"] for t in representative], 0))
    no_m_tags = [t for t in representative if t != "Mistral-7B"]
    no_m = ci(np.stack([eff_draws[t] for t in no_m_tags], 0).mean(0)) if no_m_tags else None
    verdict = verdict_rule(mean_eff, no_m, brother_m, eminus_m, require_without=False)
    vnote = verdict_note(verdict, eminus_m)
    label = "за" if verdict == "повторено" else "проти" if verdict == "протилежне" else verdict
    means_without = {}
    if len(representative) > 1:
        for t in representative:
            rest = [u for u in representative if u != t]
            means_without[t] = ci(np.stack([eff_draws[u] for u in rest], 0).mean(0))
    # placebo on ukr/fra, pairs only (never CoT-SFT: French is taught there)
    placebo, placebo_warning = {}, {}
    for p in pairs:
        if p["tag"] not in eligible:
            continue
        pl = {}
        okpl = True
        for model in (p["a"], p["b"]):
            for lang in A_PLACEBO:
                try:
                    ids, acc = load_cell_arrays(root, model, lang, schemes)
                except Exception:
                    okpl = False
                    break
                if ids_common is not None and ids != ids_common:
                    okpl = False
                    break
                if expected_n is not None and len(ids) != expected_n:
                    raise AssertionError(f"{model}/{lang}: {len(ids)} questions, expected {expected_n}")
                pl[(model, lang)] = acc
            if not okpl:
                break
        if not okpl:
            continue
        a, bmod = p["a"], p["b"]
        def lp(model, lang):
            acc = pl[(model, lang)]
            return 100.0 * (C @ (acc["fp"].astype(float) - acc[scheme].astype(float))) / n
        u, v = A_PLACEBO
        arr = 0.5 * ((lp(bmod, u) - lp(a, u)) + (lp(a, v) - lp(bmod, v)))
        q = ci(arr)
        placebo[p["tag"]] = q
        effp = pair_results[p["tag"]]["effect"]
        warn = abs(q["point"]) >= abs(effp["point"])
        placebo_warning[p["tag"]] = warn
        if warn:
            log(f"A placebo warning {p['tag']}: |placebo| {abs(q['point']):.3f} >= |effect| {abs(effp['point']):.3f}; "
                "у цій парі різниця не більша, ніж між невченими мовами, тому навчанню її приписати не можна")
    tab = {}
    for (model, lang), acc in cells.items():
        ap = float(acc["fp"].mean()); aq = float(acc[scheme].mean())
        loss = 100 * (ap - aq)
        tab[f"{model}|{lang}"] = dict(acc_fp=ap, acc_q=aq, loss_pp=loss,
                                      ratio=loss / (100 * ap - 25) if 100 * ap > 25 else None)
    out = dict(mode="main", stopped=False, n_questions=n, seed=seed, draws=b, scheme=scheme,
               pairs=pair_results, cot=cot_res, mean_effect=mean_eff,
               mean_without_mistral=no_m, means_without_each_pair=means_without,
               brother_loss=brother_m, own_loss=own_m,
               effect_minus_quarter_brother=eminus_m, verdict=verdict, verdict_note=vnote,
               verdict_label=label, placebo=placebo, placebo_warning=placebo_warning,
               cot_disabled=cot_disabled if cot else None,
               cells=tab, eligible_pairs=representative)
    log(f"A main: {verdict} ({label})" + (f"; {vnote}" if vnote else "") + f"; mean {mean_eff}")
    return out

# ---------------------------------------------------------------- selftest
def selftest():
    import pandas as pd
    import transformers as tf
    ok = True

    def rec(name, cond, info=""):
        nonlocal ok
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    # synthetic controlled analysis branches (no model needed)
    n = 600
    for tag, want in (("repeated", "повторено"), ("opposite", "протилежне"),
                      ("not_repeated", "не повторено"), ("only_strongest", "повторено")):
        rng = np.random.default_rng(0)
        fp = rng.random(n) < 0.70
        cells = {}
        for p in A_PAIRS:
            big = p["tag"] == "Mistral-7B"
            for model, taught in ((p["a"], p["x"]), (p["b"], p["y"])):
                for lang in (p["x"], p["y"]):
                    own = lang == taught
                    if tag == "repeated":
                        keep = 0.99 if own else 0.85
                    elif tag == "opposite":
                        keep = 0.85 if own else 0.99
                    elif tag == "not_repeated":
                        keep = 0.85
                    else:  # only_strongest
                        keep = (0.99 if own else 0.80) if big else 0.90
                    q = fp & (rng.random(n) < keep)
                    cells[(model, lang)] = {"fp": fp, "u8": q}
        b = 300
        C = bootstrap_questions(n, b, 0)
        pair_res, effs, bros, emis = {}, [], [], []
        for p in A_PAIRS:
            d = _pair_draws_from_acc(p, cells, C)
            pair_res[p["tag"]] = d
            effs.append(d["effect"]); bros.append(d["brother"]); emis.append(d["eminus"])
        mean_eff = ci(np.stack(effs).mean(0))
        no_m = ci(np.stack([pair_res[p["tag"]]["effect"] for p in A_PAIRS if p["tag"] != "Mistral-7B"]).mean(0))
        brother = ci(np.stack(bros).mean(0)); eminus = ci(np.stack(emis).mean(0))
        got = verdict_rule(mean_eff, no_m, brother, eminus, require_without=False)
        rec(f"analysis_branch_{tag}", got == want, f"{got} mean={mean_eff}")

    # synthetic tiny model + parquet dataset; runs the actual runner on CPU
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        cfg = tf.LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                             max_position_embeddings=512)
        tiny = td / "tiny_model"
        tf.LlamaForCausalLM(cfg).float().save_pretrained(str(tiny))
        ds = td / "dataset"
        ds.mkdir()
        rows = []
        for i in range(205):
            q = f"Q{i}?"
            opts = [f"o{i}{c}" for c in "abcd"]
            rows.append(dict(sample_id=f"subject/test/{i}", subject="subject", subject_category="STEM", question=q,
                             option_a=opts[0], option_b=opts[1], option_c=opts[2], option_d=opts[3],
                             answer="ABCD"[i % 4], required_knowledge="[]", time_sensitive="[]", reference="[]",
                             culture="[]", region="[]", country="[]", cultural_sensitivity_label="-", is_annotated=False))
        df = pd.DataFrame(rows)
        en = df.copy(); en.to_parquet(ds / "en.parquet")
        # German differs nowhere in this synthetic set; Polish/German prompts are simple variants
        de = df.copy(); de["question"] = [f"F{i}?" for i in range(len(df))]; de.to_parquet(ds / "de.parquet")
        pl = df.copy(); pl["question"] = [f"P{i}?" for i in range(len(df))]; pl.to_parquet(ds / "pl.parquet")
        tok = TinyTokenizer()
        # tokenizer check on tiny: in context all four are single tokens
        chk = token_check(tok, "Q?\nA. a\nB. b\nC. c\nD. d\nAnswer:")
        rec("tiny_token_check", all(chk["in_context_single"].values()) and len(set(chk["in_context_ids"].values())) == 4)
        probe_out = td / "probe"
        meta = run_mmlu("probe", probe_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                        schemes=["fp", "u16", "u8"], question_count=205, seed=0, batch_size=32,
                        gate_questions=200, device="cpu", regime="legacy32", threads=2,
                        dataset_dir=ds, log=lambda *x: None)
        rec("runner_probe_files", all((probe_out / l / f"{s}.jsonl").exists() for l in ("pol", "deu") for s in ("fp", "u16", "u8")))
        pg = meta["package_gate"]
        rec("runner_probe_gate_passed", all(pg[s]["passed"] for s in pg)
            and pg["fp"]["same_answers"] and pg["fp"]["max_abs_dlogp"] <= 1e-3
            and all(pg[s]["median_pkg_vs_single"] <= 0.25 * pg[s]["median_compressed_vs_fp"] for s in ("u16", "u8"))
            and all(k in pg["u8"] for k in ("median_pkg_vs_single", "median_compressed_vs_fp",
                                             "different_answers_pkg_vs_single", "different_answers_compressed_vs_fp")),
            {s: {k: v for k, v in pg[s].items() if k != "questions"} for s in pg})
        rec("runner_meta_batch_card", meta["batch_size"] == 32 and meta["card"] == ["cpu"], (meta["batch_size"], meta["card"]))
        rep = probe_report(probe_out, ("pol", "deu"), draws=200, seed=0)
        comb = rep["combined_three_bits"]
        rec("runner_probe_report_R", rep["R"] is not None and np.isfinite(rep["R"]) and set(rep["accuracy"]["pol"]) == {"fp", "u16", "u8"}
            and comb is not None and "D" in comb and "k_ci" in comb and "net_loss_pp" in comb
            and "second_condition" in comb and comb["n_responses"] == 410, comb)
        # no question text in output or meta
        txt = (probe_out / "pol" / "fp.jsonl").read_text(encoding="utf-8") + (probe_out / "meta.json").read_text(encoding="utf-8")
        rec("runner_no_question_text", "Q0?" not in txt and "o0a" not in txt and "logp_A" in (probe_out / "pol" / "fp.jsonl").read_text())
        # check mode -> 200 fp rows
        check_out = td / "check"
        mcheck = run_mmlu("check", check_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                          schemes=["fp"], question_count=200, seed=0, batch_size=32, gate_questions=2,
                          device="cpu", dataset_dir=ds, log=lambda *x: None)
        rec("runner_check_rows", len(read_jsonl(check_out / "pol" / "fp.jsonl")) == 200 and
            all(v["computed"] == 200 for v in mcheck["runs"].values()))
        # partial last line is discarded and resumed output equals an uninterrupted run byte for byte
        ref_out = td / "check_ref"
        run_mmlu("check", ref_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                 schemes=["fp"], question_count=200, seed=0, batch_size=1, gate_questions=2,
                 device="cpu", dataset_dir=ds, log=lambda *x: None)
        ref_bytes = (ref_out / "pol" / "fp.jsonl").read_bytes()
        partial_out = td / "check_partial"
        (partial_out / "pol").mkdir(parents=True)
        (partial_out / "meta.json").write_text((ref_out / "meta.json").read_text())
        lines_b = ref_bytes.splitlines(keepends=True)
        (partial_out / "pol" / "fp.jsonl").write_bytes(b"".join(lines_b[:50]) + lines_b[50][:10])
        run_mmlu("check", partial_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                 schemes=["fp"], question_count=200, seed=0, batch_size=1, gate_questions=2,
                 device="cpu", dataset_dir=ds, log=lambda *x: None)
        same_after_partial = (partial_out / "pol" / "fp.jsonl").read_bytes() == ref_bytes
        rec("runner_partial_line_resume_exact", same_after_partial
            and len(read_jsonl(partial_out / "pol" / "fp.jsonl")) == 200,
            (len(lines_b),))
        # main mode: reuse fp from check (200) and finish all 205, then resume test
        main_out = td / "main"
        mmain = run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                         schemes=["fp", "u8"], question_count=0, seed=0, batch_size=32, gate_questions=2,
                         device="cpu", dataset_dir=ds, reuse_fp=[check_out], log=lambda *x: None)
        rec("runner_main_reuses_fp", len(read_jsonl(main_out / "pol" / "fp.jsonl")) == 205 and
            mmain["runs"]["pol_fp"]["computed"] == 5 and mmain["runs"]["pol_fp"]["reused_fp"] == 200,
            (mmain["runs"]["pol_fp"]["computed"], mmain["runs"]["pol_fp"]["reused_fp"]))
        # simulate interruption: keep only 50 u8 rows and rerun main in the same directory
        u8p = main_out / "pol" / "u8.jsonl"
        rows_u8 = [json.loads(x) for x in u8p.read_text().splitlines() if x.strip()]
        u8p.write_text("\n".join(json.dumps(r) for r in rows_u8[:50]) + "\n")
        mmain2 = run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                          schemes=["fp", "u8"], question_count=0, seed=0, batch_size=32, gate_questions=2,
                          device="cpu", dataset_dir=ds, log=lambda *x: None)
        rec("runner_main_resume", len(read_jsonl(u8p)) == 205 and mmain2["runs"]["pol_u8"]["computed"] == 155 and
            mmain2["runs"]["pol_fp"]["computed"] == 0, mmain2["runs"]["pol_u8"])
        # continuation in a directory with a different batch_size or card must refuse
        mp = main_out / "meta.json"; orig_main_meta = mp.read_text()
        mm = json.loads(orig_main_meta); mm["batch_size"] = 16; mp.write_text(json.dumps(mm))
        try:
            run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"], schemes=["fp", "u8"],
                     question_count=0, seed=0, batch_size=32, gate_questions=2, device="cpu",
                     dataset_dir=ds, log=lambda *x: None)
            rec("runner_refuse_existing_batch_mismatch", False, "no error")
        except RuntimeError as e:
            rec("runner_refuse_existing_batch_mismatch", "batch_size" in str(e), str(e))
        mm = json.loads(orig_main_meta); mm["card"] = ["other"]; mp.write_text(json.dumps(mm))
        try:
            run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"], schemes=["fp", "u8"],
                     question_count=0, seed=0, batch_size=32, gate_questions=2, device="cpu",
                     dataset_dir=ds, log=lambda *x: None)
            rec("runner_refuse_existing_card_mismatch", False, "no error")
        except RuntimeError as e:
            rec("runner_refuse_existing_card_mismatch", "card" in str(e), str(e))
        mp.write_text(orig_main_meta)
        # reused fp from a directory with another card/batch_size must refuse
        cp = check_out / "meta.json"; orig_check_meta = cp.read_text()
        cm = json.loads(orig_check_meta); cm["card"] = ["other"]; cp.write_text(json.dumps(cm))
        try:
            run_mmlu("main", td / "bad_reuse_card", model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                     schemes=["fp", "u8"], question_count=0, seed=0, batch_size=32, gate_questions=2,
                     device="cpu", dataset_dir=ds, reuse_fp=[check_out], log=lambda *x: None)
            rec("runner_refuse_reused_fp_card_mismatch", False, "no error")
        except RuntimeError as e:
            rec("runner_refuse_reused_fp_card_mismatch", "card" in str(e), str(e))
        cm = json.loads(orig_check_meta); cm["batch_size"] = 16; cp.write_text(json.dumps(cm))
        try:
            run_mmlu("main", td / "bad_reuse_batch", model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                     schemes=["fp", "u8"], question_count=0, seed=0, batch_size=32, gate_questions=2,
                     device="cpu", dataset_dir=ds, reuse_fp=[check_out], log=lambda *x: None)
            rec("runner_refuse_reused_fp_batch_mismatch", False, "no error")
        except RuntimeError as e:
            rec("runner_refuse_reused_fp_batch_mismatch", "batch_size" in str(e), str(e))
        cp.write_text(orig_check_meta)
        # synthetic analysis: check gate and verdict use the real files
        # Build a complete 3-pair synthetic output tree with controlled correctness differences
        root = td / "analysis"
        for out_model in ("bielik-7b", "leolm-7b", "qra-7b", "leolm-llama2-7b", "pllum-8b", "krikri-8b",
                          "qwen3-8b-de", "qwen3-8b-fr"):
            mroot = root / out_model
            mroot.mkdir(parents=True, exist_ok=True)
            (mroot / "meta.json").write_text(json.dumps(dict(batch_size=32, card=["cpu"], info=dict(gpus=["cpu"], device="cpu"))))
            for lang in ("pol", "deu", "ell", "fra", "ukr"):
                d = mroot / lang
                d.mkdir(parents=True, exist_ok=True)
                for sch in ("fp", "u8"):
                    with open(d / f"{sch}.jsonl", "w", encoding="utf-8") as f:
                        for i in range(240):
                            qid = f"q{i}"
                            ans = "ABCD"[i % 4]
                            # fp mostly correct; u8 slightly more correct in own model, less in sibling
                            fp_corr = i % 10 != 0
                            u8_corr = fp_corr and (i % 10 not in (1, 2))
                            # make templates vary by model/lang later? keep simple; verdict test below uses synthetic cells
                            if sch == "fp":
                                logp = [2.0 if "ABCD"[j] == ans and fp_corr else 1.0 for j in range(4)]
                            else:
                                logp = [2.0 if "ABCD"[j] == ans and u8_corr else 1.0 for j in range(4)]
                            f.write(json.dumps(dict(id=qid, answer=ans, logp_A=logp[0], logp_B=logp[1],
                                                    logp_C=logp[2], logp_D=logp[3])) + "\n")
        chk_res = analyze_a_check(root, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_check_shape", set(chk_res) >= {"pairs", "eligible_pairs", "can_launch_main"})
        elig = chk_res["eligible_pairs"]
        ver = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_verdict_shape", not ver.get("stopped") and "verdict" in ver and "mean_effect" in ver
            and set(ver["pairs"]) >= {"Mistral-7B", "Llama-2-7B", "D-A20", "CoT-SFT"}
            and set(ver["means_without_each_pair"]) == {"Mistral-7B", "Llama-2-7B", "D-A20"}
            and set(ver["placebo_warning"]) <= {"Mistral-7B", "Llama-2-7B", "D-A20"}
            and ver["pairs"]["CoT-SFT"]["eligible"] is False, ver.get("verdict"))
        # no eligible pairs / one pair -> stop, not a CoT-SFT verdict
        for elig_bad in ([], ["Mistral-7B"]):
            vb = analyze_a_verdict(root, elig_bad, b=20, expected_n=240, log=lambda *x: None)
            rec(f"analysis_stop_eligible_{len(elig_bad)}", vb.get("stopped") is True and vb.get("verdict") is None,
                vb.get("reason"))
        # exact question count assert on production default (240 != 11180)
        try:
            analyze_a_verdict(root, elig, b=5, log=lambda *x: None)
            rec("analysis_assert_11180", False, "no assertion")
        except AssertionError as e:
            rec("analysis_assert_11180", "11180" in str(e), str(e))
        # batch_size / card mismatch inside a pair -> refuse verdict
        mp = root / "leolm-7b" / "meta.json"; saved_meta = mp.read_text()
        mm = json.loads(saved_meta); mm["batch_size"] = 16; mp.write_text(json.dumps(mm))
        vb = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_refuse_batch_size_mismatch", vb.get("stopped") is True and vb.get("verdict") is None
            and "batch_size" in vb.get("reason", ""), vb.get("reason"))
        mm = json.loads(saved_meta); mm["card"] = ["other"]; mp.write_text(json.dumps(mm))
        vb = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_refuse_card_mismatch", vb.get("stopped") is True and vb.get("verdict") is None
            and "card" in vb.get("reason", ""), vb.get("reason"))
        mp.write_text(saved_meta)
        # CoT-SFT meta missing / mismatched disables only its row, not the main verdict
        cot_meta = root / "qwen3-8b-de" / "meta.json"; cot_orig = cot_meta.read_text(); cot_tmp = root / "qwen3-8b-de" / "meta.bak"
        cot_meta.rename(cot_tmp)
        vc = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_cot_missing_meta_only_row", not vc.get("stopped") and vc.get("verdict") is not None
            and "CoT-SFT" not in vc.get("pairs", {}) and "CoT-SFT" in (vc.get("cot_disabled") or ""),
            (vc.get("stopped"), vc.get("cot_disabled")))
        cot_tmp.rename(cot_meta)
        cm = json.loads(cot_orig); cm["batch_size"] = 16; cot_meta.write_text(json.dumps(cm))
        vc2 = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_cot_mismatch_only_row", not vc2.get("stopped") and vc2.get("verdict") is not None
            and "CoT-SFT" not in vc2.get("pairs", {}) and "CoT-SFT" in (vc2.get("cot_disabled") or ""),
            (vc2.get("stopped"), vc2.get("cot_disabled")))
        cot_meta.write_text(cot_orig)
        # one missing cell of an eligible pair stops with the cell name, no verdict
        missing_cell = root / "leolm-7b" / "pol" / "u8.jsonl"; bak = missing_cell.with_suffix(".bak")
        missing_cell.rename(bak)
        vm = analyze_a_verdict(root, elig, b=20, expected_n=240, log=lambda *x: None)
        rec("analysis_missing_pair_cell_stops", vm.get("stopped") is True and vm.get("verdict") is None
            and "leolm-7b|pol" in (vm.get("reason") or ""), vm.get("reason"))
        bak.rename(missing_cell)
        # layer-by-layer mode on tiny llama, mistral and qwen3 (CPU): exact 0 vs single score_batch,
        # fp/u16/u8, varying lengths, resume equality, meta fields and equality with layer_group=0 path
        ds_var = td / "dataset_var"; ds_var.mkdir()
        vrows = []
        for i in range(12):
            pad = "x" * (2 * i)
            opts = [f"{c}{pad}" for c in "abcd"]
            vrows.append(dict(sample_id=f"subj/test/{i}", subject="subj", subject_category="STEM",
                              question=f"Q{i}?", option_a=opts[0], option_b=opts[1], option_c=opts[2], option_d=opts[3],
                              answer="ABCD"[i % 4], required_knowledge="[]", time_sensitive="[]", reference="[]",
                              culture="[]", region="[]", country="[]", cultural_sensitivity_label="-", is_annotated=False))
        vdf = pd.DataFrame(vrows)
        vdf.to_parquet(ds_var / "en.parquet")
        for lc, qpre in (("de", "F"), ("pl", "P")):
            dd = vdf.copy(); dd["question"] = [f"{qpre}{i}?" for i in range(12)]; dd.to_parquet(ds_var / f"{lc}.parquet")
        for aname, C, Md, kw in (("llama", tf.LlamaConfig, tf.LlamaForCausalLM, {}),
                                 ("mistral", tf.MistralConfig, tf.MistralForCausalLM, {"sliding_window": 16}),
                                 ("qwen3", tf.Qwen3Config, tf.Qwen3ForCausalLM, {})):
            torch.manual_seed(7)
            cfg_a = C(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=512, **kw)
            mdir = td / f"tiny_{aname}"
            Md(cfg_a).float().save_pretrained(str(mdir))
            refd = td / f"lg_ref_{aname}"
            run_mmlu("check", refd, model_dir=mdir, tokenizer=tok, langs=["pol", "deu"],
                     schemes=["fp", "u16", "u8"], question_count=12, seed=0, batch_size=1,
                     layer_group=0, gate_questions=0, device="cpu", dataset_dir=ds_var, log=lambda *x: None)
            lgd = td / f"lg_{aname}"
            mlg = run_mmlu("check", lgd, model_dir=mdir, tokenizer=tok, langs=["pol", "deu"],
                           schemes=["fp", "u16", "u8"], question_count=12, seed=0, batch_size=1,
                           layer_group=4, gate_questions=6, device="cpu", dataset_dir=ds_var, log=lambda *x: None)
            same_files = all((lgd / l / f"{s2}.jsonl").read_bytes() == (refd / l / f"{s2}.jsonl").read_bytes()
                             for l in ("pol", "deu") for s2 in ("fp", "u16", "u8"))
            lg_gate = mlg.get("layer_group_gate") or {}
            gate_ok = (lg_gate.get("passed") is True and lg_gate.get("questions_per_language") == 6
                       and all(v.get("exact_zero") is True and v.get("same_answers") is True
                               and v.get("max_abs_dlogp") == 0.0 for v in lg_gate.get("schemes", {}).values()))
            meta_ok = (mlg.get("layer_group") == 4 and bool(mlg.get("commit"))
                       and all("seconds_per_pass" in v for v in mlg.get("runs", {}).values()))
            rec(f"layer_group_{aname}", same_files and gate_ok and meta_ok,
                (same_files, lg_gate.get("passed"), lg_gate.get("schemes"), mlg.get("commit")))
            saved = {(l, s2): (lgd / l / f"{s2}.jsonl").read_bytes()
                     for l in ("pol", "deu") for s2 in ("fp", "u16", "u8")}
            tp = lgd / "pol" / "u8.jsonl"
            lines_p = tp.read_bytes().splitlines(keepends=True)
            tp.write_bytes(b"".join(lines_p[:3]) + lines_p[3][:8])
            mlg2 = run_mmlu("check", lgd, model_dir=mdir, tokenizer=tok, langs=["pol", "deu"],
                            schemes=["fp", "u16", "u8"], question_count=12, seed=0, batch_size=1,
                            layer_group=4, gate_questions=6, device="cpu", dataset_dir=ds_var, log=lambda *x: None)
            same_res = all((lgd / l / f"{s2}.jsonl").read_bytes() == saved[(l, s2)]
                           for l in ("pol", "deu") for s2 in ("fp", "u16", "u8"))
            rec(f"layer_group_{aname}_resume", same_res and (mlg2.get("layer_group_gate") or {}).get("passed") is True)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=("probe", "check", "main"), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", choices=A_NEEDED)
    r.add_argument("--model-dir")
    r.add_argument("--tokenizer")
    r.add_argument("--langs", default=None, help="comma list: pol,deu,ell,fra,ukr")
    r.add_argument("--schemes", default=None, help="comma list of fp,u16,u8")
    r.add_argument("--question-count", type=int, default=None)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--layer-group", type=int, default=64, help="questions per fp32 weight-cast group (0 = old per-batch path)")
    r.add_argument("--gate-questions", type=int, default=200)
    r.add_argument("--device", default="cpu")
    r.add_argument("--regime", default="legacy32", choices=("legacy32", "fp32"))
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--dataset-dir")
    r.add_argument("--reuse-fp", default=None, help="comma list of directories with already computed fp.jsonl")
    c = sub.add_parser("check-tokens")
    c.add_argument("--tok", action="append", required=True, help="NAME=tokenizer.json")
    pr = sub.add_parser("probe-report")
    pr.add_argument("--dir", required=True)
    pr.add_argument("--langs", default="pol,deu")
    pr.add_argument("--out", default=None)
    ac = sub.add_parser("analyze-check")
    ac.add_argument("--root", required=True)
    ac.add_argument("--out", default=None)
    av = sub.add_parser("analyze-verdict")
    av.add_argument("--root", required=True)
    av.add_argument("--check-json", required=True, help="JSON written by analyze-check with eligible_pairs")
    av.add_argument("--out", default=None)
    av.add_argument("--no-cot", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "check-tokens":
        res = {}
        for spec in a.tok:
            name, path = spec.split("=", 1)
            tok = load_tokenizer(tokenizer_path=path)[0]
            sha = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
            res[name] = token_check(tok, expected=EXPECTED_ANSWER_IDS.get(sha))
            res[name]["tokenizer_json_sha256"] = sha
            print(name, "context", res[name]["in_context_ids"], "isolated single", res[name]["isolated_single"])
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    if a.cmd == "run":
        langs = [x for x in a.langs.split(",") if x] if a.langs else None
        schemes = [x for x in a.schemes.split(",") if x] if a.schemes else None
        reuse = [x for x in a.reuse_fp.split(",") if x] if a.reuse_fp else None
        run_mmlu(a.mode, a.out, model=a.model, model_dir=a.model_dir, tokenizer_path=a.tokenizer,
                 langs=langs, schemes=schemes, question_count=a.question_count, seed=a.seed,
                 batch_size=a.batch_size, layer_group=a.layer_group, gate_questions=a.gate_questions,
                 device=a.device, regime=a.regime, threads=a.threads, dataset_dir=a.dataset_dir, reuse_fp=reuse)
        return
    if a.cmd == "probe-report":
        rep = probe_report(a.dir, [x for x in a.langs.split(",") if x])
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n")
        return
    if a.cmd == "analyze-check":
        res = analyze_a_check(a.root)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        return
    if a.cmd == "analyze-verdict":
        chk = json.loads(pathlib.Path(a.check_json).read_text(encoding="utf-8"))
        elig = chk.get("eligible_pairs")
        res = analyze_a_verdict(a.root, elig, cot=None if a.no_cot else A_COT)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        return


if __name__ == "__main__":
    main()
