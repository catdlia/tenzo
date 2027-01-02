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
import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
import bits_measure as BM  # noqa: E402
from bits_da22 import ci, PAIRS as B_PAIRS, verdict_rule  # noqa: E402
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

    def __call__(self, k, v, layer):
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

    def score_grouped(self, ids_list, index_list, scheme, batch_size, on_batch=None):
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
                if on_batch:
                    on_batch(len(chunk))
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


def init_model(model_dir=None, model=None, device="cpu", regime="legacy32", threads=0):
    if model_dir:
        runner = HFRunner(model_dir, device, regime, threads or None, local_files_only=True, log=lambda *x: None)
    else:
        repo, rev = A_MODELS_LOCAL[model][0], A_MODELS_LOCAL[model][1]
        runner = HFRunner(repo, device, regime, threads or None, revision=rev, log=lambda *x: None)
    return runner


# ---------------------------------------------------------------- runner
def run_mmlu(mode, out, model=None, model_dir=None, tokenizer_path=None, langs=None, schemes=None,
             question_count=None, seed=0, batch_size=8, gate_questions=200, device="cpu",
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
    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    meta.update(dict(mode=mode, model=labels, model_dir=str(model_dir) if model_dir else None,
                     tokenizer_source=tok_src, tokenizer_sha256=tok_sha,
                     answer_tokens=tchecks, dataset=data["meta"], selection=dict(n_total=n_total, n_questions=int(len(sel)),
                                                                                 seed=seed, question_count=question_count,
                                                                                 ids_sha256=hashlib.sha256("\n".join(ids_sel).encode()).hexdigest()),
                     langs=langs, schemes=schemes, batch_size=batch_size, regime=regime, device=device,
                     info=runner.info(), runs={}))
    if tokenizer is not None and tok_src == "tiny-selftest":
        meta["answer_tokens"] = {lang: {k: v for k, v in tchecks[lang].items() if k in ("in_context_ids", "isolated_ids", "isolated_single", "in_context_single")} for lang in langs}
    mmlu = MMLURunner(runner, tokenizer, expected_ids)
    # tokenize all selected prompts once per language, verifying the four context answer tokens on every question
    seqs = {lang: mmlu.tokenize_prompts(prompts[lang], ids_sel, expected_ids) for lang in langs}
    # ---------------- package gate (probe mode): batched equal-length groups vs singles
    if mode == "probe" and gate_questions:
        n_gate = min(int(gate_questions), len(sel))
        gate_idx = list(range(n_gate))
        gate = {}
        ok = True
        for lang in langs:
            gate[lang] = {}
            for scheme in schemes:
                single = {}
                for i in gate_idx:
                    single[i] = mmlu.score_batch([seqs[lang][i]], scheme)[0]
                batched = mmlu.score_grouped([seqs[lang][i] for i in gate_idx], gate_idx, scheme, batch_size)
                max_diff = 0.0
                same_ans = True
                for i in gate_idx:
                    a = np.array(single[i]); b = np.array(batched[i])
                    max_diff = max(max_diff, float(np.abs(a - b).max()))
                    if int(np.argmax(a)) != int(np.argmax(b)):
                        same_ans = False
                gate[lang][scheme] = dict(questions=n_gate, max_abs_dlogp=max_diff, same_answers=bool(same_ans),
                                          passed=bool(same_ans and max_diff <= 1e-3))
                ok = ok and gate[lang][scheme]["passed"]
        meta["package_gate"] = gate
        atomic_write_json(meta_p, meta)
        log(f"[gate] {labels} package vs singles on {n_gate}: " + ", ".join(
            f"{l}/{s} max|dlp|={v['max_abs_dlogp']:.2e} same={v['same_answers']}"
            for l, g in gate.items() for s, v in g.items()))
        if not ok:
            raise RuntimeError("package gate failed: batched and single answers/log p differ beyond 1e-3")
    # ---------------- measure
    reuse_roots = reuse_fp or []
    for scheme in schemes:
        for lang in langs:
            fpath = out / lang / f"{scheme}.jsonl"
            done = read_jsonl(fpath)
            reused = 0
            if scheme == "fp":
                for fp_file in find_fp_files(reuse_roots, lang):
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
                def on_batch(n):
                    nonlocal n_new, tok_count
                    n_new += n
                    tok_count += n  # updated below with true token count
                # group and process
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
                            done[qid] = dict(id=qid, answer=answers_sel[qid],
                                             logp_A=float(row[0]), logp_B=float(row[1]),
                                             logp_C=float(row[2]), logp_D=float(row[3]))
                        tok_count += length * len(chunk)
                        n_new += len(chunk)
                        atomic_write_jsonl(fpath, done, ids_sel)
                elapsed = time.time() - t1
            else:
                atomic_write_jsonl(fpath, done, ids_sel)
            total_tokens = sum(len(seqs[lang][j]) for j in todo_pos)
            meta["runs"][f"{lang}_{scheme}"] = dict(
                file=str(fpath.relative_to(out)), questions=len(ids_sel), computed=n_new,
                already_done=len(ids_sel) - len(todo_pos), reused_fp=reused if scheme == "fp" else 0,
                elapsed_s=round(elapsed, 3), tokens=int(total_tokens),
                tokens_per_s=round(total_tokens / elapsed, 1) if elapsed > 0 else None,
                questions_per_s=round(n_new / elapsed, 3) if elapsed > 0 else None)
            meta["runs"][f"{lang}_{scheme}"]["rows"] = len(done)
            atomic_write_json(meta_p, meta)
            log(f"[{labels}] {lang} {scheme}: computed {n_new}/{len(ids_sel)} (reused fp {reused if scheme == 'fp' else 0}), {elapsed:.1f}s")
    meta["elapsed_s"] = round(time.time() - t0, 2)
    atomic_write_json(meta_p, meta)
    # probe report
    if mode == "probe":
        rep = probe_report(out, langs=langs)
        meta["probe_report"] = rep
        atomic_write_json(meta_p, meta)
        log(f"[probe] {labels}: R={rep['R']:.3f} acc={rep['accuracy_pp']} speed={rep['speed']}")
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


def probe_report(out, langs=("pol", "deu")):
    out = pathlib.Path(out)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    schemes = meta.get("schemes", ["fp", "u16", "u8"])
    acc, changed, files = {}, {}, {}
    common_ids = None
    for lang in langs:
        rows_s = {}
        for sch in schemes:
            p = out / lang / f"{sch}.jsonl"
            rows = load_rows(p)
            rows_s[sch] = rows
            ids = sorted(rows)
            if common_ids is None:
                common_ids = ids
            elif ids != common_ids:
                raise ValueError(f"{lang} {sch}: question ids differ")
        acc[lang] = {}
        changed[lang] = {}
        for sch in schemes:
            arr = row_accuracy(rows_s[sch], common_ids)
            acc[lang][sch] = float(arr.mean())
        # changed answers vs fp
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
    if not vals:
        speed["overall"] = {}
    rep = dict(
        langs=list(langs), schemes=schemes,
        accuracy={l: {s: acc[l][s] for s in schemes} for l in langs},
        changed_answers={l: {s: changed[l][s] for s in schemes[1:]} for l in langs},
        token_flip_reference={l: BASE_TOKEN_FLIP[l] for l in langs if l in BASE_TOKEN_FLIP},
        ratios={l: ratios[l] for l in langs}, R=R,
        accuracy_pp={l: {s: 100 * acc[l][s] for s in schemes} for l in langs},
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


def analyze_a_check(root, pairs=A_PAIRS, b=B, seed=SEED, log=print):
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
            C = bootstrap_questions(n, b, seed)
            arr = C @ acc["fp"]
            accd = arr / n
            q = ci(accd)
            # bootstrap fp accuracy is just the sample mean; ci on draws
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


def analyze_a_verdict(root, pairs=A_PAIRS, cot=A_COT, eligible=None, b=B, seed=SEED, log=print,
                       schemes=("fp", "u8"), scheme="u8"):
    """Main A analysis: equal-weight mean over eligible pairs, question bootstrap, same branch rule as B."""
    # load all cells needed for pairs and optionally cot
    all_pairs = list(pairs) + ([cot] if cot else [])
    cells = {}
    ids_common = None
    for p in all_pairs:
        for model, lang in pair_cells(p):
            try:
                ids, acc = load_cell_arrays(root, model, lang, schemes)
            except Exception as e:
                log(f"missing {model}/{lang}: {e}")
                continue
            if ids_common is None:
                ids_common = ids
            elif ids != ids_common:
                raise ValueError(f"{model}/{lang}: question ids differ from other cells")
            cells[(model, lang)] = acc
    if ids_common is None:
        return dict(error="no data")
    n = len(ids_common)
    C = bootstrap_questions(n, b, seed)
    pair_results = {}
    eff_draws = {}
    for p in pairs:
        if eligible is not None and p["tag"] not in eligible:
            pair_results[p["tag"]] = dict(eligible=False, skipped=True)
            continue
        try:
            d = _pair_draws_from_acc(p, cells, C, schemes, scheme)
        except KeyError as e:
            log(f"skip pair {p['tag']}: missing {e}")
            continue
        pair_results[p["tag"]] = dict(eligible=True, **d["ci"])
        eff_draws[p["tag"]] = d["effect"]
    cot_res = None
    if cot:
        try:
            d = _pair_draws_from_acc(cot, cells, C, schemes, scheme)
            cot_res = dict(eligible=True, **d["ci"])
            eff_draws[cot["tag"]] = d["effect"]
            pair_results[cot["tag"]] = cot_res
        except KeyError as e:
            log(f"skip CoT-SFT: missing {e}")
    # eligible list: all pairs present (main already after check)
    main_pair_tags = [p["tag"] for p in pairs if pair_results.get(p["tag"], {}).get("eligible")]
    if eff_draws:
        representative = [t for t in main_pair_tags if t in eff_draws] or list(eff_draws)
        stack = np.stack([eff_draws[t] for t in representative], 0)
        mean_eff = ci(stack.mean(0))
        # brother/eminus mean over the same pairs (need draws; recompute from stored ci? store in pair_res hidden)
        bvals, emivals, ovals = [], [], []
        for t in representative:
            p = next(q for q in all_pairs if q["tag"] == t)
            d = _pair_draws_from_acc(p, cells, C, schemes, scheme)
            bvals.append(d["brother"]); emivals.append(d["eminus"]); ovals.append(d["own"])
        brother_m = ci(np.mean(bvals, 0))
        eminus_m = ci(np.mean(emivals, 0))
        own_m = ci(np.mean(ovals, 0))
        # without Mistral-7B
        no_m_tags = [t for t in representative if t != "Mistral-7B"]
        no_m = ci(np.stack([eff_draws[t] for t in no_m_tags], 0).mean(0)) if no_m_tags else None
        verdict = verdict_rule(mean_eff, no_m or dict(lo=float("nan"), hi=float("nan")), brother_m, eminus_m)
        # the "за/проти" wording of the original rule; keep both
        label = "за" if verdict == "повторено" else "проти" if verdict in ("протилежне",) else verdict
    else:
        mean_eff, no_m, brother_m, own_m, eminus_m, verdict, label = None, None, None, None, None, "не встановлено", "не встановлено"
    # placebo on ukr/fra: for each pair where both models/langs exist
    placebo = {}
    for p in pairs:
        pl = {}
        for model in (p["a"], p["b"]):
            for lang in A_PLACEBO:
                try:
                    ids, acc = load_cell_arrays(root, model, lang, schemes)
                    Cpl = bootstrap_questions(len(ids), b, seed)
                    pl[(model, lang)] = (acc, Cpl, len(ids))
                except Exception:
                    pass
        if all((m, l) in pl for m in (p["a"], p["b"]) for l in A_PLACEBO):
            # same contrast formula for (u=ukr, v=fra); if sample ids align across cells, use common C
            a, bmod = p["a"], p["b"]
            # align lengths/ids: use each cell's own C only if ids match; require same n here
            lens = {(m, l): pl[(m, l)][2] for m in (a, bmod) for l in A_PLACEBO}
            if len(set(lens.values())) == 1:
                npl = next(iter(lens.values()))
                Cpl = bootstrap_questions(npl, b, seed)
                def lp(model, lang):
                    acc = pl[(model, lang)][0]
                    return 100.0 * (Cpl @ (acc["fp"].astype(float) - acc[scheme].astype(float))) / npl
                u, v = A_PLACEBO
                arr = 0.5 * ((lp(bmod, u) - lp(a, u)) + (lp(a, v) - lp(bmod, v)))
                placebo[p["tag"]] = ci(arr)
    # cell table ratios loss/(accuracy-25%)
    tab = {}
    for (model, lang), acc in cells.items():
        ap = float(acc["fp"].mean()); aq = float(acc[scheme].mean())
        loss = 100 * (ap - aq)
        tab[f"{model}|{lang}"] = dict(acc_fp=ap, acc_q=aq, loss_pp=loss,
                                      ratio=loss / (100 * ap - 25) if 100 * ap > 25 else None)
    out = dict(mode="main", n_questions=n, seed=seed, draws=b, scheme=scheme,
               pairs=pair_results, cot=cot_res, mean_effect=mean_eff,
               mean_without_mistral=no_m, brother_loss=brother_m, own_loss=own_m,
               effect_minus_quarter_brother=eminus_m, verdict=verdict, verdict_label=label,
               placebo=placebo, cells=tab, eligible_pairs=main_pair_tags)
    log(f"A main: {verdict} ({label}); mean {mean_eff}")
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
                      ("not_repeated", "не повторено"), ("only_strongest", "лише за рахунок найсильнішої пари")):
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
        got = verdict_rule(mean_eff, no_m, brother, eminus)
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
                        schemes=["fp", "u16", "u8"], question_count=205, seed=0, batch_size=8,
                        gate_questions=200, device="cpu", regime="legacy32", threads=2,
                        dataset_dir=ds, log=lambda *x: None)
        rec("runner_probe_files", all((probe_out / l / f"{s}.jsonl").exists() for l in ("pol", "deu") for s in ("fp", "u16", "u8")))
        rec("runner_probe_gate_passed", all(v["passed"] for g in meta["package_gate"].values() for v in g.values()),
            meta["package_gate"])
        rep = probe_report(probe_out, ("pol", "deu"))
        rec("runner_probe_report_R", rep["R"] is not None and np.isfinite(rep["R"]) and set(rep["accuracy"]["pol"]) == {"fp", "u16", "u8"})
        # no question text in output or meta
        txt = (probe_out / "pol" / "fp.jsonl").read_text(encoding="utf-8") + (probe_out / "meta.json").read_text(encoding="utf-8")
        rec("runner_no_question_text", "Q0?" not in txt and "o0a" not in txt and "logp_A" in (probe_out / "pol" / "fp.jsonl").read_text())
        # check mode -> 200 fp rows
        check_out = td / "check"
        mcheck = run_mmlu("check", check_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                          schemes=["fp"], question_count=200, seed=0, batch_size=8, gate_questions=0,
                          device="cpu", dataset_dir=ds, log=lambda *x: None)
        rec("runner_check_rows", len(read_jsonl(check_out / "pol" / "fp.jsonl")) == 200 and
            all(v["computed"] == 200 for v in mcheck["runs"].values()))
        # main mode: reuse fp from check (200) and finish all 205, then resume test
        main_out = td / "main"
        mmain = run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                         schemes=["fp", "u8"], question_count=0, seed=0, batch_size=8, gate_questions=0,
                         device="cpu", dataset_dir=ds, reuse_fp=[check_out], log=lambda *x: None)
        rec("runner_main_reuses_fp", len(read_jsonl(main_out / "pol" / "fp.jsonl")) == 205 and
            mmain["runs"]["pol_fp"]["computed"] == 5 and mmain["runs"]["pol_fp"]["reused_fp"] == 200,
            (mmain["runs"]["pol_fp"]["computed"], mmain["runs"]["pol_fp"]["reused_fp"]))
        # simulate interruption: keep only 50 u8 rows and rerun main in the same directory
        u8p = main_out / "pol" / "u8.jsonl"
        rows_u8 = [json.loads(x) for x in u8p.read_text().splitlines() if x.strip()]
        u8p.write_text("\n".join(json.dumps(r) for r in rows_u8[:50]) + "\n")
        mmain2 = run_mmlu("main", main_out, model_dir=tiny, tokenizer=tok, langs=["pol", "deu"],
                          schemes=["fp", "u8"], question_count=0, seed=0, batch_size=8, gate_questions=0,
                          device="cpu", dataset_dir=ds, log=lambda *x: None)
        rec("runner_main_resume", len(read_jsonl(u8p)) == 205 and mmain2["runs"]["pol_u8"]["computed"] == 155 and
            mmain2["runs"]["pol_fp"]["computed"] == 0, mmain2["runs"]["pol_u8"])
        # synthetic analysis: check gate and verdict use the real files
        # Build a complete 3-pair synthetic output tree with controlled correctness differences
        root = td / "analysis"
        for out_model in ("bielik-7b", "leolm-7b", "qra-7b", "leolm-llama2-7b", "pllum-8b", "krikri-8b",
                          "qwen3-8b-de", "qwen3-8b-fr"):
            for lang in ("pol", "deu", "ell", "fra", "ukr"):
                d = root / out_model / lang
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
        chk_res = analyze_a_check(root, b=20, log=lambda *x: None)
        rec("analysis_check_shape", set(chk_res) >= {"pairs", "eligible_pairs", "can_launch_main"})
        ver = analyze_a_verdict(root, b=20, log=lambda *x: None)
        rec("analysis_verdict_shape", "verdict" in ver and "mean_effect" in ver and set(ver["pairs"]) >= {"Mistral-7B", "Llama-2-7B", "D-A20", "CoT-SFT"})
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
    r.add_argument("--batch-size", type=int, default=8)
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
    av.add_argument("--out", default=None)
    av.add_argument("--eligible", default=None, help="comma list of eligible pairs from analyze-check")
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
                 batch_size=a.batch_size, gate_questions=a.gate_questions, device=a.device,
                 regime=a.regime, threads=a.threads, dataset_dir=a.dataset_dir, reuse_fp=reuse)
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
        elig = [x for x in a.eligible.split(",") if x] if a.eligible else None
        res = analyze_a_verdict(a.root, eligible=elig, cot=None if a.no_cot else A_COT)
        # strip arrays / numpy
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        return


if __name__ == "__main__":
    main()
