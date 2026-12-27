#!/usr/bin/env python3
"""D-A16: controlled adaptation of Llama-3.2-1B to Ukrainian and Bulgarian, PLAN.md §20 and §22.

Subcommands:
  prepare       deduplicate FineWeb-2 ukr_Cyrl/bul_Cyrl and FineWeb-Edu English by 13-grams against
                FLORES/NTREX/WMT24++, build the disjoint token slices UK-0/UK-1/UK-2/BG-1/BG-2 + replay
  train         deterministic continued pretraining (AdamW recipe of §20), checkpoints and resume
  measure       legacy32 cache (and optional weights) windows for a base/adapted model directory
  probe-verdict compute did on FLORES for UK-0 checkpoints and apply the binary probe rule
  verdict       gates, E/N contrasts, did, NLL gate, forgetting and the main D-A16 verdict
  selftest      CPU checks on tiny random data/model, including corrupted-data gate failures

Texts, weights and raw tokens are written only to --out/--data-dir paths chosen by the caller (outside git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time
from collections import Counter

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

SEED = 0
BASES = {
    "llama-3.2-1b": dict(name="llama-3.2-1b", repo="unsloth/Llama-3.2-1B", revision="9535bd9b1d1dea6acafbdc4813b728796aeb28da"),
    "qwen3-1.7b": dict(name="qwen3-1.7b", repo="Qwen/Qwen3-1.7B-Base", revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
}
BASE_IDS = {"llama-3.2-1b": "llama3", "qwen3-1.7b": "qwen_nobos"}
BASE = BASES["llama-3.2-1b"]
NGRAM = 13
SEQ_LEN = 2048
GLOBAL_BATCH = 64
PEAK_LR = 5e-5
WARMUP_FRAC = 0.02
MIN_LR_FRAC = 0.10
WD = 0.1
BETAS = (0.9, 0.95)
TARGET_BUDGETS = {
    "ukr": [("UK-0", 50_000_000), ("UK-1", 100_000_000), ("UK-2", 100_000_000)],
    "bul": [("BG-1", 100_000_000), ("BG-2", 100_000_000)],
}
ENG_MAIN = 10_000_000
ENG_PROBE = 5_000_000
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
WMT24_LANGS = ("eng", "ukr", "bul", "pol")


# ---------------------------------------------------------------- small tokenizer for CPU selftest (byte ids, 0=EOS)
class ByteTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    bos_token_id = 1

    def __call__(self, text, add_special_tokens=True):
        ids = [1] if add_special_tokens else []
        ids += self.encode(text, add_special_tokens=False)
        return {"input_ids": ids}

    def encode(self, text, add_special_tokens=False):
        return [b + 2 for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=False):
        b = bytes([i - 2 for i in ids if i >= 2 and not (skip_special_tokens and i < 2)])
        return b.decode("utf-8", errors="replace")


# ---------------------------------------------------------------- data preparation
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def iter_jsonl_docs(path: str | pathlib.Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                yield r.get("text", r.get("document", "")), r.get("id")


def iter_hf_docs(dataset: str, config: str, split: str = "train", revision: str | None = None):
    from datasets import load_dataset
    ds = load_dataset(dataset, name=config, split=split, streaming=True, revision=revision)
    for r in ds:
        yield r.get("text", ""), r.get("id")


def _ids_group(base=None):
    base = base or BASE
    return base.get("ids_group") or BASE_IDS.get(base.get("name"), "llama3")


def resolve_base(a):
    """Resolve base from --base plus optional explicit --base-repo/--base-revision/--ids-group flags."""
    name = getattr(a, "base", "llama-3.2-1b") or "llama-3.2-1b"
    base = dict(BASES[name])
    repo = getattr(a, "base_repo", None)
    rev = getattr(a, "base_revision", None)
    ids = getattr(a, "ids_group", None)
    if repo:
        base["repo"] = repo
    if rev:
        base["revision"] = rev
    if ids:
        base["ids_group"] = ids
    if ("qwen3-1.7b" in str(base["repo"]).lower()) or ids == "qwen_nobos":
        base["name"] = "qwen3-1.7b"
        if not ids and "ids_group" in base:
            pass
        elif ids:
            base["ids_group"] = ids
        elif base["name"] == "qwen3-1.7b" and getattr(a, "base", None) != "qwen3-1.7b":
            base["ids_group"] = "qwen_nobos"
    return base


def build_eval_13grams(ids_dir: pathlib.Path | None = None, base=None):
    """13-gram set from committed ids of FLORES, NTREX and WMT24++ for the base tokenizer (raw text never needed)."""
    base = base or BASE
    group = _ids_group(base)
    ids_dir = ids_dir or (ROOT / "results/2026-12-22_bits/ids")
    wmt_dir = ROOT / "results/2026-12-22_support/wmt24pp/ids"
    files = {
        "flores": sorted(ids_dir.glob(f"flores_{group}_*.ids")),
        "ntrex": sorted(ids_dir.glob(f"ntrex_{group}_*.ids")),
        "wmt24pp": sorted(wmt_dir.glob(f"wmt24pp_{group}_*.ids")),
    }
    if not files["wmt24pp"]:
        files["wmt24pp"] = sorted(ids_dir.glob(f"wmt24pp_{group}_*.ids"))
    meta_bits = json.loads((ids_dir.parent / "ids_meta.json").read_text(encoding="utf-8")).get("groups", {})
    meta_wmt_p = wmt_dir.parent / "ids_meta.json"
    meta_wmt = json.loads(meta_wmt_p.read_text(encoding="utf-8")).get("groups", {}) if meta_wmt_p.exists() else {}
    bos_bits = meta_bits.get(group, {}).get("bos")
    bos_wmt = meta_wmt.get(group, {}).get("bos", bos_bits)
    sets = {}
    for corpus, fs in files.items():
        s = set()
        bos = bos_wmt if corpus == "wmt24pp" else bos_bits
        for p in fs:
            if p.name.endswith("_fra.ids"):
                continue        # French windows belong to D-A21; D-A16 evaluation corpora are the original 8 languages
            for ln in p.read_text(encoding="utf-8").splitlines():
                ids = [int(x) for x in ln.split()]
                if ids and bos is not None and ids[0] == bos:
                    ids = ids[1:]
                elif ids and corpus != "wmt24pp" and bos is None and p.name.startswith("ntrex_llama3_"):
                    pass
                for i in range(0, len(ids) - NGRAM + 1):
                    s.add(tuple(ids[i:i + NGRAM]))
        sets[corpus] = s
    assert all(sets.values()), {k: len(v) for k, v in sets.items()}
    return sets


def make_eval_filter(tokenizer=None, ids_dir=None, extra_texts=None, base=None):
    """Return dict corpus -> set of 13-gram tuple, optionally adding texts tokenized by `tokenizer`."""
    sets = build_eval_13grams(ids_dir, base=base)
    if extra_texts:
        for corpus, texts in extra_texts.items():
            s = sets.setdefault(corpus, set())
            for t in texts:
                ids = tokenizer.encode(t, add_special_tokens=False)
                for i in range(0, len(ids) - NGRAM + 1):
                    s.add(tuple(ids[i:i + NGRAM]))
    union = set().union(*sets.values())
    return sets, union


def doc_overlaps_corpora(ids, eval_sets, union=None):
    """Return list of corpora whose 13-gram set occurs in ids (exact tuple check)."""
    if len(ids) < NGRAM:
        return []
    union = union if union is not None else set().union(*eval_sets.values())
    for i in range(len(ids) - NGRAM + 1):
        g = tuple(ids[i:i + NGRAM])
        if g in union:
            return sorted(c for c, s in eval_sets.items() if g in s)
    return []


def scan_overlap_array(arr, eval_sets, union, ngram=NGRAM, chunk=1_000_000):
    """Exact 13-gram overlap check of a final token array against all evaluation corpora."""
    hits = {c: 0 for c in eval_sets}
    if len(arr) < ngram:
        return hits
    tail = []
    for start in range(0, len(arr), chunk):
        seq = tail + [int(x) for x in arr[start:start + chunk]]
        for i in range(0, len(seq) - ngram + 1):
            g = tuple(seq[i:i + ngram])
            if g in union:
                for c, es in eval_sets.items():
                    if g in es:
                        hits[c] += 1
        tail = seq[-(ngram - 1):]
    return hits


def prepare_data(out_dir, tokenizer, docs_source, budgets=None, eng_main=ENG_MAIN, eng_probe=ENG_PROBE,
                 eval_sets=None, eng_docs_source=None, log=print, max_docs=None, base=None):
    """Build exact token slices and document hashes; docs_source: callable(config)->iterable[(text,id)].

    `tokenizer` must have encode(text, add_special_tokens=False) and eos_token_id (or 0).
    Nothing except token binaries, hashes and logs is written.  Documents are filtered by 13-grams
    against each evaluation corpus; the final 13-gram overlap is verified to be zero.
    """
    budgets = budgets or TARGET_BUDGETS
    base = base or BASE
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if eval_sets is None:
        eval_sets, _ = make_eval_filter(tokenizer, base=base)
    eval_union = set().union(*eval_sets.values())
    sep = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    meta = dict(base=base, ngram=NGRAM, budgets=budgets, eng_main=eng_main, eng_probe=eng_probe,
                slices={}, docs={}, dedup={}, eng={})
    doc_hash_sets = {}
    dedup_records = []
    eval_union = set().union(*eval_sets.values())
    sep_in_eval = any(sep in g for g in eval_union)
    assert not sep_in_eval, f"separator token {sep} occurs in evaluation 13-grams"
    seen_hashes = set()
    dup_skipped = 0

    def build_slice(lang, slice_name, budget, source):
        nonlocal dup_skipped
        toks = np.zeros(0, dtype=np.uint32)
        pieces = []
        filled = 0
        docs_hashes = []
        checked = removed = dup = 0
        removed_by = Counter()
        nonlocal_seen = seen_hashes
        for text, _id in source:
            if filled >= budget:
                break
            checked += 1
            if max_docs is not None and checked > max_docs:
                break
            h = sha256_text(text)
            if h in seen_hashes:
                dup += 1
                dup_skipped += 1
                continue
            seen_hashes.add(h)
            ids = tokenizer.encode(text, add_special_tokens=False)
            hits = doc_overlaps_corpora(ids, eval_sets, eval_union)
            if hits:
                removed += 1
                for c in hits:
                    removed_by[c] += 1
                dedup_records.append(dict(slice=slice_name, doc_sha256=h, overlap=hits, tokens=len(ids)))
                continue
            take = min(len(ids), budget - filled)
            if take <= 0:
                continue
            if docs_hashes and sep is not None:
                # separator prevents cross-document 13-grams; count it in the token budget
                if budget - filled <= 1:
                    if budget - filled == 1:
                        pieces.append(np.array([sep], dtype=np.uint32))
                        filled += 1
                    break
                if filled + 1 + take > budget:
                    take = budget - filled - 1
                if take <= 0:
                    break
                pieces.append(np.array([sep], dtype=np.uint32))
                filled += 1
            pieces.append(np.array(ids[:take], dtype=np.uint32))
            filled += take
            docs_hashes.append(h)
        arr = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint32)
        assert len(arr) == filled and len(arr) == budget, (slice_name, len(arr), budget)
        p = out / f"{slice_name}.tokens"
        arr.tofile(p)
        meta["slices"][slice_name] = dict(lang=lang, tokens=int(len(arr)), path=p.name,
                                          sha256=sha256_bytes(p.read_bytes()),
                                          n_docs=len(docs_hashes))
        meta["docs"][slice_name] = docs_hashes
        doc_hash_sets[slice_name] = set(docs_hashes)
        final_hits = scan_overlap_array(arr, eval_sets, eval_union)
        assert all(v == 0 for v in final_hits.values()), (slice_name, final_hits)
        meta["dedup"][slice_name] = dict(checked=checked, removed=removed, dup_skipped=dup,
                                         removed_by_corpus=dict(removed_by), final_overlap=final_hits,
                                         final_overlap_scanned_tokens=int(len(arr)),
                                         separator_token=sep, separator_in_eval_ngrams=sep_in_eval,
                                         eval_ngrams={c: len(s) for c, s in eval_sets.items()})
        log(f"prepare {slice_name}: {len(arr)} tokens from {len(docs_hashes)} docs, {checked} checked, {removed} removed, {dup} duplicate skipped, overlap {final_hits}")
        return arr, docs_hashes

    for lang, specs in budgets.items():
        src_iter = docs_source(lang)
        for slice_name, budget in specs:
            build_slice(lang, slice_name, budget, src_iter)
    # English replay: same sample, main 10M, probe prefix 5M (a token prefix, exactly as stated in §22/review)
    eng_arr, eng_hashes = build_slice("eng", "ENG", max(eng_main, eng_probe), eng_docs_source())

    # Disjointness by document sha256 and slice overlap verification
    names = [n for n, _ in budgets["ukr"]] + [n for n, _ in budgets["bul"]]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = doc_hash_sets[a] & doc_hash_sets[b]
            assert not inter, (a, b, len(inter))
    for a in names:
        assert not (doc_hash_sets[a] & set(eng_hashes)), ("target/eng doc overlap", a)
    meta["eng"] = dict(main_tokens=min(eng_main, len(eng_arr)), probe_tokens=min(eng_probe, len(eng_arr)),
                       subset_prefix=True, sha256=sha256_bytes(eng_arr[:eng_probe].tobytes()),
                       main_sha256=sha256_bytes(eng_arr.tobytes()), n_docs=len(eng_hashes))
    meta["docs"]["ENG"] = eng_hashes
    meta["disjoint_by_sha256"] = True
    meta["final_overlap_zero"] = all(all(v == 0 for v in rec["final_overlap"].values()) for rec in meta["dedup"].values())
    meta["dup_skipped"] = dup_skipped
    meta_path = out / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    (out / "dedup_log.json").write_text(json.dumps(dict(records=dedup_records, slices=meta["dedup"],
                                                        final_overlap_zero=meta["final_overlap_zero"]), ensure_ascii=False, indent=1) + "\n")
    (out / "docs_sha256.json").write_text(json.dumps(meta["docs"], ensure_ascii=False, indent=1) + "\n")
    return meta


def load_prior_docs(path):
    """Load first-base document hash lists (dict slice -> [sha256]) from a prepared data dir or JSON file."""
    p = pathlib.Path(path)
    if p.is_dir():
        for fn in ("docs_sha256.json", "meta.json"):
            q = p / fn
            if q.exists():
                d = json.loads(q.read_text(encoding="utf-8"))
                if "docs" in d:
                    return d["docs"]
                if isinstance(d, dict) and all(isinstance(v, list) for v in d.values()):
                    return d
        raise FileNotFoundError(f"no docs_sha256.json or meta.json with docs in {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["docs"] if isinstance(d, dict) and "docs" in d else d


def prepare_data_reuse(out_dir, tokenizer, docs_source, prior_docs, budgets=None, eng_main=ENG_MAIN, eng_probe=ENG_PROBE,
                       eval_sets=None, eng_docs_source=None, log=print, base=None):
    """Second base: reuse each first-base run's ordered document list, tokenize with the new tokenizer and cut to
    the new token budget; if a list is exhausted before the budget, continue the same stream after it (never taking
    documents of another run). Applies the same 13-gram evaluation filter and zero-overlap gate."""
    budgets = budgets or TARGET_BUDGETS
    base = base or BASE
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    if eval_sets is None:
        eval_sets, _ = make_eval_filter(tokenizer, base=base)
    eval_union = set().union(*eval_sets.values())
    sep = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    assert not any(sep in g for g in eval_union), f"separator token {sep} occurs in evaluation 13-grams"
    prior = {k: list(v) for k, v in prior_docs.items()}
    need = [n for _, specs in budgets.items() for n, _ in specs] + ["ENG"]
    assert all(n in prior and prior[n] for n in need), f"prior docs missing slices: {[n for n in need if n not in prior]}"
    meta = dict(base=base, ngram=NGRAM, budgets=budgets, eng_main=eng_main, eng_probe=eng_probe,
                slices={}, docs={}, dedup={}, eng={},
                first_base_docs={n: dict(n_docs=len(prior[n]), list_sha256=sha256_text("\n".join(prior[n])))
                                 for n in need})
    seen_hashes = set()
    dup_skipped = 0
    dedup_records = []

    class Builder:
        def __init__(self, name, lang, budget):
            self.name, self.lang, self.budget = name, lang, budget
            self.prior = prior[name]; self.ptr = 0; self.done = False
            self.prior_pos = {h: i for i, h in enumerate(self.prior)}
            self.prior_dup_skipped = 0
            self.pieces = []; self.filled = 0; self.docs_hashes = []
            self.checked = self.removed = self.dup = self.removed_prior = 0
            self.accepted_prior = []
            self.removed_by = Counter()
        def feed(self, text, h, is_prior=False):
            nonlocal dup_skipped
            if self.done:
                return False
            if h in seen_hashes:
                self.dup += 1; dup_skipped += 1
                return False
            seen_hashes.add(h)
            self.checked += 1
            ids = tokenizer.encode(text, add_special_tokens=False)
            hits = doc_overlaps_corpora(ids, eval_sets, eval_union)
            if hits:
                self.removed += 1
                if is_prior:
                    self.removed_prior += 1
                for c in hits:
                    self.removed_by[c] += 1
                dedup_records.append(dict(slice=self.name, doc_sha256=h, overlap=hits, tokens=len(ids)))
                return False
            take = min(len(ids), self.budget - self.filled)
            if take <= 0:
                return False
            if self.docs_hashes and sep is not None:
                if self.budget - self.filled <= 1:
                    if self.budget - self.filled == 1:
                        self.pieces.append(np.array([sep], dtype=np.uint32)); self.filled += 1
                    self.done = self.filled >= self.budget
                    return False
                if self.filled + 1 + take > self.budget:
                    take = self.budget - self.filled - 1
                if take <= 0:
                    return False
                self.pieces.append(np.array([sep], dtype=np.uint32)); self.filled += 1
            self.pieces.append(np.array(ids[:take], dtype=np.uint32)); self.filled += take
            self.docs_hashes.append(h)
            if is_prior:
                self.accepted_prior.append(h)
            if self.filled >= self.budget:
                self.done = True
            return True
        def finish(self):
            arr = np.concatenate(self.pieces) if self.pieces else np.zeros(0, dtype=np.uint32)
            assert len(arr) == self.filled and len(arr) == self.budget, (self.name, len(arr), self.budget)
            p = out / f"{self.name}.tokens"; arr.tofile(p)
            overlap_pct = 100.0 * len(set(self.docs_hashes) & set(self.prior)) / max(1, len(self.docs_hashes))
            meta["slices"][self.name] = dict(lang=self.lang, tokens=int(len(arr)), path=p.name,
                                             sha256=sha256_bytes(p.read_bytes()), n_docs=len(self.docs_hashes),
                                             docs_overlap_with_llama_pct=overlap_pct)
            meta["docs"][self.name] = self.docs_hashes
            final_hits = scan_overlap_array(arr, eval_sets, eval_union)
            assert all(v == 0 for v in final_hits.values()), (self.name, final_hits)
            meta["dedup"][self.name] = dict(checked=self.checked, removed=self.removed, dup_skipped=self.dup,
                                            removed_by_corpus=dict(self.removed_by), final_overlap=final_hits,
                                            final_overlap_scanned_tokens=int(len(arr)),
                                            separator_token=sep, separator_in_eval_ngrams=False,
                                            eval_ngrams={c: len(s) for c, s in eval_sets.items()},
                                            prior_total_docs=len(self.prior), prior_consumed_docs=self.ptr,
                                            prior_removed=self.removed_prior,
                                            prior_dup_skipped=self.prior_dup_skipped,
                                            prior_exact_prefix=(self.removed_prior == 0 and
                                                                self.accepted_prior == self.prior[:len(self.accepted_prior)] and
                                                                self.docs_hashes[:len(self.accepted_prior)] == self.accepted_prior))
            log(f"prepare {self.name}: {len(arr)} tokens from {len(self.docs_hashes)} docs "
                f"(prior {self.ptr}/{len(self.prior)}, removed_prior {self.removed_prior}), overlap {final_hits}")
            return arr

    for lang, specs in budgets.items():
        builders = [Builder(n, lang, b) for n, b in specs]
        owner = {h: b for b in builders for h in b.prior}
        src = iter(docs_source(lang))
        pending = {b.name: len(b.prior) for b in builders}
        # Phase 1: walk the stream in first-base order and route the known prior documents.
        while any(pending.values()):
            try:
                text, _id = next(src)
            except StopIteration:
                raise RuntimeError(f"stream ended before all prior documents of {lang} were found: {pending}")
            h = sha256_text(text)
            b = owner.get(h)
            if b is None:
                continue
            i = b.prior_pos[h]
            if i < b.ptr:
                b.prior_dup_skipped += 1
                continue
            if i > b.ptr:
                raise RuntimeError(f"prior document order differs for {b.name} at {b.ptr}: expected {b.prior[b.ptr]}, got {h}")
            if not b.done:
                b.feed(text, h, is_prior=True)
            else:
                seen_hashes.add(h); b.checked += 1
            b.ptr += 1; pending[b.name] -= 1
        # Phase 2: if a run's list is short for the new tokenizer, continue the same stream after all prior docs.
        for b in builders:
            while not b.done:
                try:
                    text, _id = next(src)
                except StopIteration:
                    raise RuntimeError(f"stream ended before budget of {b.name} was filled")
                h = sha256_text(text)
                if h in owner:      # never take a document of another first-base run
                    continue
                b.feed(text, h, is_prior=False)
        for b in builders:
            b.finish()
        # records need slice name/lang cleanup handled in finish
    # English replay uses the same prior English document list
    eb = Builder("ENG", "eng", max(eng_main, eng_probe))
    src = iter(eng_docs_source())
    while eb.ptr < len(eb.prior):
        try:
            text, _id = next(src)
        except StopIteration:
            raise RuntimeError("English stream ended before all prior ENG documents were found")
        h = sha256_text(text)
        i = eb.prior_pos.get(h)
        if i is None:
            continue
        if i < eb.ptr:
            eb.prior_dup_skipped += 1
            continue
        if i > eb.ptr:
            raise RuntimeError(f"prior ENG document order differs at {eb.ptr}")
        if not eb.done:
            eb.feed(text, h, is_prior=True)
        else:
            seen_hashes.add(h); eb.checked += 1
        eb.ptr += 1
    while not eb.done:
        try:
            text, _id = next(src)
        except StopIteration:
            raise RuntimeError("English stream ended before ENG budget was filled")
        h = sha256_text(text)
        if h in eb.prior_pos:
            continue
        eb.feed(text, h, is_prior=False)
    eng_arr = eb.finish()
    eng_hashes = eb.docs_hashes
    names = [n for _, specs in budgets.items() for n, _ in specs]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (set(meta["docs"][a]) & set(meta["docs"][b])), (a, b)
    for a in names:
        assert not (set(meta["docs"][a]) & set(eng_hashes)), ("target/eng doc overlap", a)
    meta["eng"] = dict(main_tokens=min(eng_main, len(eng_arr)), probe_tokens=min(eng_probe, len(eng_arr)),
                       subset_prefix=True, sha256=sha256_bytes(eng_arr[:eng_probe].tobytes()),
                       main_sha256=sha256_bytes(eng_arr.tobytes()), n_docs=len(eng_hashes),
                       prior_dup_skipped=eb.prior_dup_skipped)
    meta["docs"]["ENG"] = eng_hashes
    meta["disjoint_by_sha256"] = True
    meta["final_overlap_zero"] = all(all(v == 0 for v in rec["final_overlap"].values()) for rec in meta["dedup"].values())
    meta["dup_skipped"] = dup_skipped
    meta["prior_docs_exact"] = all(meta["dedup"][n]["prior_exact_prefix"] for n in need)
    meta["prior_docs_removed"] = sum(meta["dedup"][n]["prior_removed"] for n in need)
    meta["prior_dup_skipped"] = {n: meta["dedup"][n]["prior_dup_skipped"] for n in need}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    (out / "dedup_log.json").write_text(json.dumps(dict(records=dedup_records, slices=meta["dedup"],
                                                        final_overlap_zero=meta["final_overlap_zero"]), ensure_ascii=False, indent=1) + "\n")
    (out / "docs_sha256.json").write_text(json.dumps(meta["docs"], ensure_ascii=False, indent=1) + "\n")
    return meta


def real_sources(flores_dir, fineweb2_revision=None, fineweb_edu_revision="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"):
    def target(lang):
        config = {"ukr": "ukr_Cyrl", "bul": "bul_Cyrl"}[lang]
        return iter_hf_docs("HuggingFaceFW/fineweb-2", config, revision=fineweb2_revision)
    def eng():
        return iter_hf_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", revision=fineweb_edu_revision)
    return target, eng


# ---------------------------------------------------------------- training
def lr_at(step, total_steps, peak=PEAK_LR, warmup_frac=WARMUP_FRAC, min_frac=MIN_LR_FRAC):
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup:
        return peak * float(step + 1) / warmup
    if total_steps <= warmup:
        return peak
    p = float(step - warmup) / max(1, total_steps - warmup)
    return peak * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0))))


def build_schedule(n_target_seq, n_eng_seq, seed, global_batch=GLOBAL_BATCH, order_seed_eng=0):
    """Deterministic sequence labels for full global batches + target/english permutations."""
    total = n_target_seq + n_eng_seq
    full_steps = (total + global_batch - 1) // global_batch
    labels = []
    prev = 0
    for i in range(total):
        cur_e = ((i + 1) * n_eng_seq) // total if total else 0
        labels.append("eng" if cur_e > prev else "target")
        prev = cur_e
    # the alternate Bresenham direction makes exact counts over `slots` close; indices are deterministic
    t_idx = np.random.default_rng(seed).permutation(n_target_seq)
    e_idx = np.random.default_rng(order_seed_eng).permutation(n_eng_seq)
    return dict(labels=labels, target_order=t_idx, eng_order=e_idx, full_steps=full_steps)


def load_tokens(path):
    return np.memmap(path, dtype=np.uint32, mode="r")


def sequence_from_mem(arr, seq_idx, seq_len=SEQ_LEN, pad=0):
    start = int(seq_idx) * seq_len
    chunk = np.asarray(arr[start:start + seq_len], dtype=np.int64)
    if len(chunk) < seq_len:
        chunk = np.concatenate([chunk, np.full(seq_len - len(chunk), pad, dtype=np.int64)])
    return chunk


def sequence_with_labels(arr, seq_idx, seq_len=SEQ_LEN, pad=0):
    """Return (input_ids, labels) with labels=-100 on padded positions of the last incomplete sequence."""
    start = int(seq_idx) * seq_len
    remain = max(0, len(arr) - start)
    valid = min(seq_len, remain)
    ids = np.full(seq_len, pad, dtype=np.int64)
    lab = np.full(seq_len, -100, dtype=np.int64)
    if valid > 0:
        ids[:valid] = np.asarray(arr[start:start + valid], dtype=np.int64)
        lab[:valid] = ids[:valid]
    return ids, lab


def train_run(run: str, data_dir, out_dir, model_dir=None, base_repo=None, base_revision=None,
              seed=SEED, device="cuda", dtype="auto", seq_len=SEQ_LEN, global_batch=GLOBAL_BATCH,
              total_steps_override=None, max_steps=None, save_milestones=True, save_tokenizer=True, micro_batch=4, save_every=100, log=print, threads=0, resume=None, base=None):
    """Continued pretraining of one run (UK-0/UK-1/UK-2/BG-1/BG-2) with the exact recipe of §20."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = base or BASE
    if base_repo is None:
        base_repo = base["repo"]
    if base_revision is None:
        base_revision = base["revision"]
    data_dir = pathlib.Path(data_dir)
    out = pathlib.Path(out_dir) / run
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())
    assert not meta["dedup"] or meta.get("final_overlap_zero", True)
    assert meta.get("base", {}).get("name") in (None, base["name"]), f"data base {meta.get('base')} != requested {base}"
    slice_name = run
    assert slice_name in meta["slices"], f"slice {slice_name} not prepared"
    assert micro_batch >= 1 and global_batch % micro_batch == 0, (micro_batch, global_batch)
    target = load_tokens(data_dir / meta["slices"][slice_name]["path"])
    eng = load_tokens(data_dir / meta["slices"]["ENG"]["path"])
    is_probe = run == "UK-0"
    eng_len = meta["eng"]["probe_tokens"] if is_probe else meta["eng"]["main_tokens"]
    n_t = len(target) // seq_len
    n_e = eng_len // seq_len
    sched = build_schedule(n_t, n_e, seed=seed, global_batch=global_batch, order_seed_eng=0)
    total_steps = sched["full_steps"] if total_steps_override is None else int(total_steps_override)
    run_steps = total_steps if max_steps is None else min(total_steps, int(max_steps))
    if dtype == "auto":
        dtype = "bf16" if str(device).startswith("cuda") else "fp32"
    td = torch.bfloat16 if dtype == "bf16" else torch.float32
    if threads:
        torch.set_num_threads(threads)
    log(f"[D-A16] train {run}: target seq {n_t}, eng seq {n_e}, steps {run_steps}/{total_steps}, dtype {dtype}")
    src = model_dir or base_repo
    model = AutoModelForCausalLM.from_pretrained(src, revision=None if model_dir else base_revision,
                                                 torch_dtype=td, local_files_only=bool(model_dir))
    if dtype == "bf16" and str(device).startswith("cuda"):
        model = model.to(device=device, dtype=td)
    else:
        model = model.to(device=device, dtype=td)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable") and str(device).startswith("cuda"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=PEAK_LR, betas=BETAS, weight_decay=WD, eps=1e-8)
    state = dict(step=0, t_pos=0, e_pos=0, consumed_target=0, consumed_eng=0, seed=seed, saved_milestones=[])
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state.update(ck["state"])
        log(f"[D-A16] resumed from {resume} at step {state['step']}")
    log_p = out / "train_log.jsonl"
    if state["step"] == 0 and log_p.exists():
        log_p.unlink()
    milestones = []
    if is_probe and save_milestones:
        milestones = [12_500_000, 25_000_000, 50_000_000]

    def save(path, weights_only=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(model=model.state_dict(), state=state)
        if not weights_only:
            payload["optimizer"] = opt.state_dict()
        tmp = path.with_name(path.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    t0 = time.time()
    model.train()
    pending_milestones = [m for m in milestones if m not in state.get("saved_milestones", [])]
    for step in range(state["step"], run_steps):
        lr = lr_at(step, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        batch_rows, batch_labels = [], []
        for k in range(global_batch):
            slot = step * global_batch + k
            if slot >= len(sched["labels"]):
                batch_rows.append(np.zeros(seq_len, dtype=np.int64))
                batch_labels.append(np.full(seq_len, -100, dtype=np.int64))
                continue
            label = sched["labels"][slot]
            if label == "eng":
                seq_idx = sched["eng_order"][state["e_pos"] % n_e]
                state["e_pos"] += 1
                state["consumed_eng"] += seq_len
                seq, lab = sequence_with_labels(eng, seq_idx, seq_len, pad=0)
            else:
                seq_idx = sched["target_order"][state["t_pos"] % n_t]
                state["t_pos"] += 1
                state["consumed_target"] += seq_len
                seq, lab = sequence_with_labels(target, seq_idx, seq_len, pad=0)
            batch_rows.append(seq)
            batch_labels.append(lab)
        ids_all = torch.tensor(np.stack(batch_rows), dtype=torch.long, device=device)
        labels_all = torch.tensor(np.stack(batch_labels), dtype=torch.long, device=device)
        valid_all = int((labels_all != -100).sum().item())
        if valid_all == 0:
            state["step"] = step + 1
            continue
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for m0 in range(0, global_batch, micro_batch):
            ids_m = ids_all[m0:m0 + micro_batch]
            lab_m = labels_all[m0:m0 + micro_batch]
            valid_m = int((lab_m != -100).sum().item())
            if valid_m == 0:
                continue
            out_m = model(input_ids=ids_m, labels=lab_m)
            loss = out_m.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {loss}")
            (loss * (valid_m / valid_all)).backward()
            loss_val += float(loss.detach().cpu()) * (valid_m / valid_all)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        state["step"] = step + 1
        rec = dict(step=step + 1, lr=lr, loss=loss_val, tokens_target=state["consumed_target"],
                   tokens_eng=state["consumed_eng"], seconds=round(time.time() - t0, 2))
        with open(log_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 10 == 0 or step + 1 == run_steps:
            log(f"  step {step+1}/{total_steps} loss {rec['loss']:.4f} lr {lr:.2e} target {state['consumed_target']} eng {state['consumed_eng']}")
        if is_probe and pending_milestones and state["consumed_target"] + seq_len >= pending_milestones[0]:
            m = pending_milestones.pop(0)
            mp = out / f"milestone_{m/1_000_000:g}M"
            mp.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(mp))
            state.setdefault("saved_milestones", []).append(m)
            (mp / "meta.json").write_text(json.dumps(dict(run=run, target_tokens=m, state=state, config=dict(seed=seed,
                seq_len=seq_len, global_batch=global_batch, micro_batch=micro_batch, lr=PEAK_LR, betas=BETAS, wd=WD)), indent=1) + "\n")
        if save_every and (state["step"] % save_every == 0) and state["step"] < total_steps:
            save(out / "latest" / "checkpoint.pt", weights_only=False)
    final = out / "final"
    save(final / "checkpoint.pt", weights_only=False)
    model.save_pretrained(str(final))
    if save_tokenizer:
        tok_dir = model_dir or base_repo
        tok = AutoTokenizer.from_pretrained(tok_dir, revision=None if model_dir else base_revision, local_files_only=bool(model_dir))
        tok.save_pretrained(str(final))
    gpu_name = (torch.cuda.get_device_name(0) if str(device).startswith("cuda") and torch.cuda.is_available() else str(device))
    overlap_pct = meta["slices"][slice_name].get("docs_overlap_with_llama_pct")
    if overlap_pct is None:
        overlap_pct = 100.0 if base.get("name") == "llama-3.2-1b" else None
    train_meta = dict(run=run, seed=seed, slice=slice_name, slice_sha256=meta["slices"][slice_name]["sha256"],
                      docs_digest=sha256_text("\n".join(meta["docs"][slice_name])),
                      n_docs=meta["slices"][slice_name]["n_docs"], docs_overlap_with_llama_pct=overlap_pct,
                      milestones=[f"{m/1_000_000:g}M" for m in milestones] if is_probe else [],
                      saved_milestones=state.get("saved_milestones", []),
                      steps=state["step"], tokens_target=state["consumed_target"], tokens_eng=state["consumed_eng"],
                      seq_len=seq_len, global_batch=global_batch, micro_batch=micro_batch, lr=PEAK_LR, betas=BETAS, wd=WD,
                      warmup_frac=WARMUP_FRAC, min_lr_frac=MIN_LR_FRAC, dtype=dtype, base=base, device=str(device),
                      gpu_name=gpu_name, data_dir=str(data_dir), loss_finite=True)
    (out / "train_meta.json").write_text(json.dumps(train_meta, ensure_ascii=False, indent=1) + "\n")
    return train_meta


# ---------------------------------------------------------------- measurement (legacy32 cache and weights)
def batch_schemes_for_rows(rows):
    """`--rows` is the total batch size including the fp row; return the number of scheme rows per batch."""
    rows = int(rows)
    assert rows >= 1, f"rows must be >= 1, got {rows}"
    return max(1, rows - 1)


def scheme_batches_of(schemes, batch_schemes):
    """Split scheme names into batches of at most `batch_schemes` schemes (fp row is added to each batch)."""
    batch_schemes = int(batch_schemes)
    assert batch_schemes >= 1, f"batch_schemes must be >= 1, got {batch_schemes}"
    return [list(schemes[i:i + batch_schemes]) for i in range(0, len(schemes), batch_schemes)]


def measure_model(model_dir, out_dir, run_name, corpora_langs, schemes, stage="cache", device="cuda",
                  regime="legacy32", threads=0, eager_windows=2, rot_pre=0, rot_seed=0, ids_group="llama3", rows=5,
                  split=False, peak_target=None, ids_overrides=None, log=print):
    import bits_measure as BM
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kv = dict(local_files_only=True)
    if stage == "wq":
        assert all(str(x).startswith("w") for x in schemes), f"wq stage needs w<L> schemes, got {schemes}"
    else:
        assert all(str(x).startswith("u") for x in schemes), f"cache stage needs u<L> schemes, got {schemes}"
    BM.ROT_PRE = int(rot_pre)
    BM.ROT_SEED = int(rot_seed)
    runner = BM.HFRunner(str(model_dir), device=device, dtype=regime, threads=threads or None, local_files_only=True,
                         device_map="balanced" if split else None, log=log)
    meter = BM.Meter(runner, 64)
    if stage == "wq":
        meter.install_weight_quantizer()
    assert int(rows) >= 1, f"rows must be >= 1, got {rows}"
    on_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    gpu_names = ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if on_cuda else [str(device)])
    gpu_name = gpu_names[0]
    peak_memory_allocated = None
    csv_path = out / "windows.csv"
    cols = ["corpus", "lang", "scheme", "window", "n", "kl_sum", "lp_fp_sum", "p2_sum"]
    eager_max = 0.0
    eager_kl = 0.0
    n_eager = 0
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        scheme_batches = scheme_batches_of(schemes, batch_schemes_for_rows(rows))
        for corpus, langs in corpora_langs.items():
            for lang in langs:
                group = (ids_overrides or {}).get((corpus, lang), ids_group)
                seqs, off = BM.read_ids(corpus, group, lang, 0)
                for wi, seq in enumerate(seqs):
                    from torch import no_grad
                    acc = {}
                    ref_lp = None
                    is_target = bool(peak_target is not None and tuple(peak_target) == (corpus, lang, wi))
                    if is_target and on_cuda:
                        for gi in range(torch.cuda.device_count()):
                            torch.cuda.reset_peak_memory_stats(gi)
                    with no_grad():
                        for bi, batch in enumerate(scheme_batches):
                            rows_b = ["fp"] + batch
                            w = meter.window(seq, rows_b, BM.MainHook(rows_b, runner.device))
                            if bi == 0:
                                npos = w["kl"].shape[1] - off
                                lp_fp_s = w["lp_fp"][off:].sum()
                                p2_s = w["p2"][off:].sum()
                                ref_lp = w["lp_fp"]
                                if wi < eager_windows:
                                    ref, kval = meter.eager_check(seq)
                                    eager_max = max(eager_max, float(np.abs(ref - ref_lp).max()))
                                    eager_kl = max(eager_kl, float(kval))
                                    n_eager += 1
                            for j, sch in enumerate(batch):
                                acc[sch] = float(w["kl"][j, off:].sum())
                    corp_label = "ntrexwq" if stage == "wq" else corpus
                    f.write(f"{corp_label},{lang},fp,{wi},{npos},0,{float(lp_fp_s):.10g},{float(p2_s):.10g}\n")
                    for sch in schemes:
                        f.write(f"{corp_label},{lang},{sch},{wi},{npos},{acc[sch]:.10g},"
                                f"{float(lp_fp_s):.10g},{float(p2_s):.10g}\n")
                    if is_target and on_cuda:
                        peak_memory_allocated = {f"cuda:{gi}": int(torch.cuda.max_memory_allocated(gi))
                                                 for gi in range(torch.cuda.device_count())}
                    if wi % 8 == 7:
                        log(f"measure {run_name} {corpus} {lang} {wi+1}/{len(seqs)}")
    meta = dict(run=run_name, model_dir=str(model_dir), stage=stage, regime=regime, device=device, gpu_name=gpu_name,
                gpu_names=gpu_names, split=bool(split), peak_memory_target_window=(
                    f"{peak_target[0]}_{peak_target[1]}_{peak_target[2]}" if peak_target is not None else None),
                peak_memory_allocated=peak_memory_allocated or {},
                rot_pre=int(rot_pre), rot_seed=int(rot_seed), ids_group=ids_group, rows_per_batch=int(rows),
                info=runner.info(), corpora={k: list(v) for k, v in corpora_langs.items()},
                schemes=list(schemes), eager_max_abs_dlp=eager_max, eager_mean_kl=eager_kl,
                n_eager_windows=n_eager, rows=rows)
    if ids_overrides:
        meta["ids_overrides"] = {f"{c}_{l}": g for (c, l), g in ids_overrides.items()}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    log(f"measure {run_name}: eager max |dlp|={eager_max:.2e}, mean KL={eager_kl:.2e}; wrote {csv_path}")
    return meta


# ---------------------------------------------------------------- analysis helpers
def load_windows(csv_path, corpus=None):
    """Return {lang: {scheme: arrays [kl,n,lp,p2] over windows}} for one corpus."""
    rows = {}
    with open(csv_path, encoding="utf-8") as f:
        import csv as _csv
        for r in _csv.DictReader(f):
            if "variant" in r and r["variant"] and r["variant"] != "a":
                continue
            if corpus is not None and r["corpus"] != corpus:
                continue
            d = rows.setdefault(r["lang"], {}).setdefault(r["scheme"], {})
            w = int(r["window"])
            klv = float(r["kl"]) if "kl" in r and r["kl"] != "" else float(r["kl_sum"])
            if "lp_fp_sum" in r and r["lp_fp_sum"] != "":
                lpv = float(r["lp_fp_sum"])
            elif "nfp" in r and r["nfp"] != "":
                lpv = -float(r["nfp"])
            else:
                lpv = 0.0
            p2v = float(r["p2_sum"]) if "p2_sum" in r and r["p2_sum"] != "" else float("nan")
            d[w] = dict(n=int(r["n"]), kl=klv, lp=lpv, p2=p2v)
    out = {}
    for lang, by_s in rows.items():
        out[lang] = {}
        for sch, by_w in by_s.items():
            ws = sorted(by_w)
            out[lang][sch] = dict(w=np.array(ws), n=np.array([by_w[w]["n"] for w in ws], dtype=float),
                                  kl=np.array([by_w[w]["kl"] for w in ws], dtype=float),
                                  lp=np.array([by_w[w]["lp"] for w in ws], dtype=float),
                                  p2=np.array([by_w[w]["p2"] for w in ws], dtype=float))
    return out


def delta_from_curves(curves, target=None, levels=(8, 11, 16, 23, 32, 64), clip=(-1.0, 2.0)):
    """curves: dict L -> kl (or array over boot rows); target: EN KL at L=16 (same shape without levels).
    Returns b_lang - 4, clipped to [-1, 2]."""
    ls = sorted(levels)
    bits = np.log2(np.array(ls, dtype=float))
    kk = np.stack([curves[L] for L in ls], -1)        # [..., levels]
    if target is None:
        target = kk[..., ls.index(16)]
    # largest crossing from above to below
    y = np.log(np.maximum(kk, 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    # broadcast t over last axis
    above = y > t[..., None]
    n = len(ls)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = np.where(np.abs(y1 - y0) < 1e-300, 1e-300, y1 - y0)
    b = bits[i] + (t - y0) * (bits[i + 1] - bits[i]) / den
    d = b - 4.0
    d = np.where((b < bits[0] - 1) | (b > bits[-1] + 1), np.nan, d)
    if clip is not None:
        d = np.clip(d, clip[0], clip[1])
    return d


def pair_effect_from_deltas(dELTA, m1, m2, l1, l2):
    # model m1 taught l1, m2 taught l2; positive = taught language cheaper in its model
    return 0.5 * ((dELTA[m2][l1] - dELTA[m1][l1]) + (dELTA[m1][l2] - dELTA[m2][l2]))


def nll_corpus(lang_data, lang, corpus_label="fp"):
    d = lang_data[lang]["fp"]
    return float(-d["lp"].sum() / d["n"].sum())


def nll_ratio(model_w, base_w, lang):
    return nll_corpus(model_w, lang) / max(nll_corpus(base_w, lang), 1e-30)


def check_measure_gates(base_dir, run_dirs, corpora_langs, stage="cache"):
    """Gates on measured windows: tokens identical across five models, KL monotone in L, eager < 1e-3."""
    reasons = []
    if stage == "cache":
        for corpus, langs in corpora_langs.items():
            for lang in langs:
                base_meta = json.loads((pathlib.Path(base_dir) / "meta.json").read_text())
                b = load_windows(pathlib.Path(base_dir) / "windows.csv", corpus)
                for name, d in run_dirs.items():
                    m = json.loads((pathlib.Path(d) / "meta.json").read_text())
                    if m.get("eager_max_abs_dlp", 0.0) >= 1e-3:
                        reasons.append(f"eager gate {name} {corpus} {lang}: {m['eager_max_abs_dlp']}")
                    for dd in (b, load_windows(pathlib.Path(d) / "windows.csv", corpus)):
                        if lang not in dd or "fp" not in dd[lang]:
                            reasons.append(f"missing data {name} {corpus} {lang}")
                            continue
                        n = dd[lang]["fp"]["n"]
                        if not np.array_equal(n, b[lang]["fp"]["n"]):
                            reasons.append(f"tokens differ {name} {corpus} {lang}")
                        ks = [dd[lang][f"u{L}"]["kl"].sum() for L in (8, 11, 16, 23, 32, 64)]
                        if not all(np.diff(ks) < 0):
                            reasons.append(f"KL not falling {name} {corpus} {lang}")
    return reasons


# ---------------------------------------------------------------- analysis: probe and main verdict
def scheme_prefix(corpus: str) -> str:
    return "w" if str(corpus).endswith("wq") else "u"


def delta_point_and_boot(w, models, langs, counts, levels=(8, 11, 16, 23, 32, 64), clip=(-1.0, 2.0), prefix="u"):
    """Return {model: {lang: boot array [B+1]}}; row 0 is the full-sample point estimate."""
    out = {}
    for m in models:
        out[m] = {}
        en_d = w[m]["eng"][f"{prefix}16"]
        target = (counts @ en_d["kl"]) / (counts @ en_d["n"])
        for lang in langs:
            curves = {}
            for L in levels:
                d = w[m][lang][f"{prefix}{L}"]
                ks = counts @ d["kl"]
                ns = counts @ d["n"]
                curves[L] = ks / ns
            out[m][lang] = delta_from_curves(curves, target=target, levels=levels, clip=clip)
    return out


def delta_point_raw(w, lang, levels=(8, 11, 16, 23, 32, 64), clip=None, prefix="u"):
    """Raw delta for one language of one measured model, target = that model's English L=16 KL/token."""
    curves = {}
    for L in levels:
        d = w[lang][f"{prefix}{L}"]
        curves[L] = d["kl"].sum() / d["n"].sum()
    en = w["eng"][f"{prefix}16"]
    target = en["kl"].sum() / en["n"].sum()
    return float(delta_from_curves(curves, target=target, levels=levels, clip=clip))


def ci(arr):
    arr = np.asarray(arr, dtype=float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)) if len(good) else None,
                hi=float(np.percentile(good, 97.5)) if len(good) else None,
                nan=int((~np.isfinite(arr[1:])).sum()))


def windows_draws(nw=32, b=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def _gpu_of_meta(m):
    info = m.get("info", {}) if isinstance(m, dict) else {}
    return (tuple(info.get("gpus", [])) or (info.get("device"),), m.get("gpu_name"), info.get("torch"), info.get("transformers"))


def _train_meta_for_measure(dir_):
    d = pathlib.Path(dir_)
    m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    md = m.get("model_dir")
    cands = []
    if md:
        cands += [pathlib.Path(md).parent / "train_meta.json", pathlib.Path(md) / "train_meta.json"]
    cands.append(d / "train_meta.json")
    for c in cands:
        if c.exists():
            return json.loads(c.read_text(encoding="utf-8")), m
    return None, m


def _dedup_ok(train_meta):
    if not train_meta or not train_meta.get("data_dir"):
        return False, "train_meta missing data_dir"
    p = pathlib.Path(train_meta["data_dir"]) / "dedup_log.json"
    if not p.exists():
        return False, f"dedup_log missing at {p}"
    d = json.loads(p.read_text(encoding="utf-8"))
    return bool(d.get("final_overlap_zero")), "dedup final_overlap_zero is not true"


def probe_decision(did50: float):
    return "основні прогони 100 млн" if did50 >= 0.10 else "стоп"


def analyze_probe(base_dir, checkpoint_dirs, out_path=None, b=10000, log=print):
    """FLORES did for UK-0 checkpoints; all measurement/training gates are checked before any number."""
    base_path = pathlib.Path(base_dir)
    base_meta = json.loads((base_path / "meta.json").read_text(encoding="utf-8"))
    base_w = load_windows(base_path / "windows.csv", "flores")
    reasons = []
    if base_meta.get("eager_max_abs_dlp", 0.0) >= 1e-3:
        reasons.append(f"eager gate base: {base_meta.get('eager_max_abs_dlp')}")
    if base_meta.get("gpu_name") is None:
        reasons.append("base meta missing gpu_name")
    others = [l for l in LANGS8 if l not in ("eng", "ukr")]
    cp_ws = {}
    for label, d in checkpoint_dirs.items():
        try:
            m = json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))
            w = load_windows(pathlib.Path(d) / "windows.csv", "flores")
        except Exception as e:
            reasons.append(f"checkpoint {label}: cannot load ({e})")
            continue
        if m.get("eager_max_abs_dlp", 0.0) >= 1e-3:
            reasons.append(f"eager gate {label}: {m.get('eager_max_abs_dlp')}")
        if m.get("gpu_name") != base_meta.get("gpu_name"):
            reasons.append(f"different gpu {label}: {m.get('gpu_name')} vs base {base_meta.get('gpu_name')}")
        tm, _ = _train_meta_for_measure(d)
        if tm is None or not tm.get("loss_finite"):
            reasons.append(f"train_meta loss_finite missing/false for {label}")
        else:
            okd, why = _dedup_ok(tm)
            if not okd:
                reasons.append(f"{label}: {why}")
        for lang in ("eng", "ukr", *others):
            if lang not in w or lang not in base_w:
                reasons.append(f"missing {label} {lang}")
                continue
            if not np.array_equal(w[lang]["fp"]["n"], base_w[lang]["fp"]["n"]):
                reasons.append(f"tokens differ {label} {lang}")
            ks = [w[lang][f"u{L}"]["kl"].sum() for L in (8, 11, 16, 23, 32, 64)]
            ks0 = [base_w[lang][f"u{L}"]["kl"].sum() for L in (8, 11, 16, 23, 32, 64)]
            if not all(np.diff(ks) < 0) or not all(np.diff(ks0) < 0):
                reasons.append(f"KL not falling {label} {lang}")
        cp_ws[label] = w
    if reasons:
        log("probe gates FAILED:", reasons)
        res = dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
        if out_path:
            pathlib.Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        return res
    C = windows_draws(32, b)
    base_d = delta_point_and_boot({"base": base_w}, ["base"], ["ukr", *others], C, prefix="u")
    res = dict(gates=dict(passed=True, reasons=[]), did={}, checkpoints={},
               rule="did(50M) >= 0.10 -> main 100M, else stop")
    for label, w in cp_ws.items():
        cp_d = delta_point_and_boot({"cp": w}, ["cp"], ["ukr", *others], C, prefix="u")
        ukr_drop = base_d["base"]["ukr"] - cp_d["cp"]["ukr"]
        other_drop = np.mean(np.stack([base_d["base"][l] - cp_d["cp"][l] for l in others], 0), axis=0)
        q = ci(ukr_drop - other_drop)
        res["did"][label] = dict(point=q["point"], lo=q["lo"], hi=q["hi"], nan=q["nan"])
        log(f"probe did {label}: {q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]")
    last = sorted(res["did"], key=lambda s: float(s.rstrip("M")))[-1] if res["did"] else None
    if last:
        res["decision"] = probe_decision(res["did"][last]["point"])
        res["decision_at"] = last
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    return res


def effect_components(delta, m1, m2, l1="ukr", l2="bul"):
    e_l1 = delta[m2][l1] - delta[m1][l1]
    e_l2 = delta[m1][l2] - delta[m2][l2]
    return 0.5 * (e_l1 + e_l2), e_l1, e_l2


def verdict_main_rule(E_ukr, E_bul, E_mean, diff, maxN):
    """PLAN §20 + agy bug 5: not-repeated (mean E upper < 0.12) is checked FIRST; then repeated
    (both language lower bounds > 0 and lower(E - max|N|) > 0); otherwise undetermined."""
    if E_mean["hi"] is not None and E_mean["hi"] < 0.12:
        return "не повторено"
    if E_ukr["lo"] is not None and E_bul["lo"] is not None and E_ukr["lo"] > 0 and E_bul["lo"] > 0 and diff["lo"] > 0:
        return "повторено в контрольованому навчанні"
    return "невизначено"


def nll_gate_run(base_w, run_w, taught_lang, min_drop=0.02):
    rb = nll_corpus(base_w, taught_lang)
    rr = nll_corpus(run_w, taught_lang)
    ok = rr <= rb * (1.0 - min_drop)
    return dict(ok=bool(ok), base=rb, run=rr, ratio=rr / rb)


def analyze_main(base_dir, run_dirs, corpora_langs, out_path=None, b=10000, probe_train_meta=None, log=print,
                 expected_base=None):
    """Main D-A16 analysis: ALL gates first (no E/N numbers on gate failure), then E/N/did/NLL/forgetting."""
    models = ["base"] + list(run_dirs.keys())
    three_runs = (set(run_dirs.keys()) == {"UK-1", "UK-2", "BG-1"})
    reasons = []
    loaded = {}
    # ---------------- gates pass (no bootstrap and no numbers before this block passes)
    for corpus, langs in corpora_langs.items():
        prefix = scheme_prefix(corpus)
        try:
            base_w = load_windows(pathlib.Path(base_dir) / "windows.csv", corpus)
            w = {"base": base_w}
            for name, d in run_dirs.items():
                w[name] = load_windows(pathlib.Path(d) / "windows.csv", corpus)
        except Exception as e:
            reasons.append(f"cannot load {corpus}: {e}")
            continue
        loaded[corpus] = w
        # hardware/eager meta checks (base included)
        metas = {}
        for name, d in [("base", base_dir), *run_dirs.items()]:
            m = json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))
            metas[name] = m
            if m.get("eager_max_abs_dlp", 0.0) >= 1e-3:
                reasons.append(f"eager gate {name}: {m.get('eager_max_abs_dlp')}")
        gpus = {name: _gpu_of_meta(m) for name, m in metas.items()}
        if len(set(gpus.values())) > 1:
            reasons.append(f"different GPU/versions in measurement meta: {sorted(map(str, set(gpus.values())))}")
        for lang in langs:
            for name in models:
                if lang not in w[name] or "fp" not in w[name][lang]:
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                if not np.array_equal(w[name][lang]["fp"]["n"], base_w[lang]["fp"]["n"]):
                    reasons.append(f"tokens differ {name} {corpus} {lang}")
                ks = [w[name][lang][f"{prefix}{L}"]["kl"].sum() for L in (8, 11, 16, 23, 32, 64)]
                if not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
        if corpus == "wmt24pp":
            w["_nll_gate"] = {}
            for name, d in run_dirs.items():
                taught = "ukr" if name.startswith("UK") else "bul"
                if taught in base_w:
                    g = nll_gate_run(base_w, w[name], taught, 0.02)
                    w["_nll_gate"][name] = g
                    if not g["ok"]:
                        reasons.append(f"NLL gate failed {name} {taught}: {g['ratio']:.4f} >= 0.98")
    # training meta gates (loss finite, same training GPU, distinct docs digests, dedup log zero)
    train_metas = {}
    for name, d in run_dirs.items():
        tm, mm = _train_meta_for_measure(d)
        if tm is None:
            reasons.append(f"train_meta.json missing for {name}")
            continue
        train_metas[name] = tm
        if not tm.get("loss_finite"):
            reasons.append(f"loss_finite false/missing for {name}")
        if expected_base is not None and tm.get("base", {}).get("name") != expected_base.get("name"):
            reasons.append(f"{name}: train_meta base {tm.get('base')} != {expected_base.get('name')}")
        okd, why = _dedup_ok(tm)
        if not okd:
            reasons.append(f"{name}: {why}")
    if train_metas:
        t_gpus = {name: tm.get("gpu_name") for name, tm in train_metas.items()}
        if probe_train_meta is not None:
            tp = pathlib.Path(probe_train_meta)
            ptm = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
            if not ptm or not ptm.get("gpu_name"):
                reasons.append("probe train_meta missing or missing gpu_name")
            else:
                t_gpus["UK-0"] = ptm.get("gpu_name")
        if len(set(t_gpus.values())) > 1 or any(v is None for v in t_gpus.values()):
            reasons.append(f"different/missing training GPU names: {t_gpus}")
        digs = [tm.get("docs_digest") for tm in train_metas.values()]
        if any(d is None for d in digs) or len(set(digs)) != len(digs):
            reasons.append("training docs_digest missing or not distinct across runs")
    if reasons:
        log("GATES FAILED:", reasons)
        out = dict(runs=list(run_dirs), gates=dict(passed=False, reasons=sorted(set(reasons))))
        if out_path:
            pathlib.Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
        return out
    # ---------------- numbers only after every gate passed
    out = dict(runs=list(run_dirs), corpora={}, gates=dict(passed=True, reasons=[]),
               signature="legacy32 cache/weights, per_token L=16; 10k bootstrap")
    for corpus, langs in corpora_langs.items():
        prefix = scheme_prefix(corpus)
        w = loaded[corpus]
        base_w = w["base"]
        C = windows_draws(32, b)
        present_langs = [l for l in LANGS8 if l in base_w]
        d = delta_point_and_boot(w, models, present_langs, C, prefix=prefix)
        clipped = sum(1 for m in models for l in present_langs if
                      (delta_point_raw(w[m], l, clip=None, prefix=prefix) <= -1.0 or
                       delta_point_raw(w[m], l, clip=None, prefix=prefix) >= 2.0))
        contrasts = {}
        E_ukr_list, E_bul_list = [], []
        if three_runs:
            # PLAN §26: BG-2 cut -> E = 1/2*((UK-1 - BG-1) + (UK-2 - BG-1)), N = N(UK-1, UK-2)
            for i in (1, 2):
                e, eu, eb = effect_components(d, f"UK-{i}", "BG-1")
                contrasts[f"UK{i}-BG1"] = dict(ukr=ci(eu), bul=ci(eb), mean=ci(e))
                E_ukr_list.append(eu); E_bul_list.append(eb)
            E_ukr = np.mean(np.stack(E_ukr_list, 0), 0)
            E_bul = np.mean(np.stack(E_bul_list, 0), 0)
            E_contrast = 0.5 * (np.stack(E_ukr_list, 0).mean(0) + np.stack(E_bul_list, 0).mean(0))
            E_mean = E_contrast
            n_uk, _, _ = effect_components(d, "UK-1", "UK-2")
            n_bg = None
            maxN = np.abs(n_uk)
            maxN_pt = abs(float(n_uk[0]))
        else:
            for i in (1, 2):
                for j in (1, 2):
                    e, eu, eb = effect_components(d, f"UK-{i}", f"BG-{j}")
                    contrasts[f"UK{i}-BG{j}"] = dict(ukr=ci(eu), bul=ci(eb), mean=ci(e))
                    E_ukr_list.append(eu); E_bul_list.append(eb)
            E_ukr = np.mean(np.stack(E_ukr_list, 0), 0)
            E_bul = np.mean(np.stack(E_bul_list, 0), 0)
            E_mean = 0.5 * (E_ukr + E_bul)
            n_uk, _, _ = effect_components(d, "UK-1", "UK-2")
            n_bg, _, _ = effect_components(d, "BG-1", "BG-2")
            maxN = np.maximum(np.abs(n_uk), np.abs(n_bg))
            maxN_pt = max(abs(float(n_uk[0])), abs(float(n_bg[0])))
        diff_arr = E_mean - maxN
        diff_arr[0] = E_mean[0] - maxN_pt
        E_ukr_q, E_bul_q, E_q, diff_q = ci(E_ukr), ci(E_bul), ci(E_mean), ci(diff_arr)
        verdict = verdict_main_rule(E_ukr_q, E_bul_q, E_q, diff_q, maxN_pt)
        def kl16_boot(model_name, lang):
            d16 = w[model_name][lang][f"{prefix}16"]
            return (C @ d16["kl"]) / (C @ d16["n"])
        we_uk, we_bg = [], []
        bg_js = (1,) if three_runs else (1, 2)
        for i in (1, 2):
            for j in bg_js:
                we_uk.append(0.5 * np.log2(kl16_boot(f"BG-{j}", "ukr") / kl16_boot(f"UK-{i}", "ukr")))
                we_bg.append(0.5 * np.log2(kl16_boot(f"UK-{i}", "bul") / kl16_boot(f"BG-{j}", "bul")))
        E_we = 0.5 * (np.mean(np.stack(we_uk, 0), 0) + np.mean(np.stack(we_bg, 0), 0))
        def delta_noise_boot(model_name, lang):
            dl = w[model_name][lang]["fp"]; de = w[model_name]["eng"]["fp"]
            pl = (C @ dl["p2"]) / (C @ dl["n"]); pe = (C @ de["p2"]) / (C @ de["n"])
            return 0.5 * np.log2((1.0 - pl) / np.maximum(1.0 - pe, 1e-12))
        d_adj = {m: {l: d[m][l] - delta_noise_boot(m, l) for l in d[m]} for m in d}
        E_adj = []
        for i in (1, 2):
            for j in bg_js:
                E_adj.append(effect_components(d_adj, f"UK-{i}", f"BG-{j}")[0])
        E_p2_adj = ci(np.mean(np.stack(E_adj, 0), 0))
        did = {}
        for name in run_dirs:
            taught = "ukr" if name.startswith("UK") else "bul"
            others = [l for l in present_langs if l not in ("eng", taught)]
            drop_taught = d["base"][taught] - d[name][taught]
            drop_others = np.mean(np.stack([d["base"][l] - d[name][l] for l in others], 0), 0)
            did[name] = dict(merged=ci(drop_taught - drop_others), other_languages=others)
        p2adj = {}
        for l in present_langs:
            vals = {}
            for name in models:
                pu = w[name][l]["fp"]["p2"].sum() / w[name][l]["fp"]["n"].sum()
                pe = w[name]["eng"]["fp"]["p2"].sum() / w[name]["eng"]["fp"]["n"].sum()
                vals[name] = 0.5 * math.log2((1.0 - pu) / max(1.0 - pe, 1e-12))
            p2adj[l] = vals
        nll = {name: {l: nll_corpus(w[name], l) for l in present_langs} for name in models}
        forgetting = {name: nll[name].get("eng", float("nan")) / nll["base"].get("eng", float("nan")) for name in models}
        tok_counts = {l: int(w["base"][l]["fp"]["n"].sum()) for l in present_langs}
        asym = None
        if "ukr" in tok_counts and "bul" in tok_counts and tok_counts["ukr"] > 0:
            asym = dict(ukr=tok_counts["ukr"], bul=tok_counts["bul"],
                        bul_over_ukr_pct=100.0 * (tok_counts["bul"] / tok_counts["ukr"] - 1.0))
            log(f"{corpus}: token asymmetry UK={tok_counts['ukr']} BG={tok_counts['bul']} ({asym['bul_over_ukr_pct']:+.1f}%)")
        out["corpora"][corpus] = dict(E=E_q, E_ukr=E_ukr_q, E_bul=E_bul_q, N_uk=ci(n_uk),
                                      N_bg=(ci(n_bg) if n_bg is not None else None), three_runs=bool(three_runs),
                                      max_abs_N=maxN_pt, E_minus_maxN=diff_q, verdict=verdict,
                                      E_without_english=ci(E_we), E_p2_adjusted=E_p2_adj,
                                      contrasts=contrasts, did=did, nll=nll, forgetting_eng=forgetting,
                                      p2_adjustment_u16=p2adj, clipped_cells=clipped,
                                      nll_gate=w.get("_nll_gate", {}), scheme_prefix=prefix,
                                      token_counts=tok_counts, token_asymmetry_bg_vs_ukr=asym)
        log(f"{corpus} ({prefix}): E {E_q['point']:+.3f} [{E_q['lo']:+.3f},{E_q['hi']:+.3f}] "
            f"ukr {E_ukr_q['point']:+.3f} bul {E_bul_q['point']:+.3f} max|N| {maxN_pt:.3f} "
            f"E-maxN {diff_q['point']:+.3f} [{diff_q['lo']:+.3f},{diff_q['hi']:+.3f}] -> {verdict}")
    vs = [out["corpora"][c]["verdict"] for c in out["corpora"]]
    out["overall_verdict"] = ("не повторено" if "не повторено" in vs else
                              "невизначено" if "невизначено" in vs else
                              "повторено в контрольованому навчанні" if vs and all(v == "повторено в контрольованому навчанні" for v in vs) else "невизначено")
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    return out


def summarize_bases(first: dict, second: dict):
    """PLAN §26 summary of two bases: both repeated -> two bases; one repeated -> one of two; else both verdicts."""
    v1 = first.get("overall_verdict")
    v2 = second.get("overall_verdict")
    rep = "повторено в контрольованому навчанні"
    if v1 == rep and v2 == rep:
        summary = "повторено на двох базах двох родин"
    elif (v1 == rep) != (v2 == rep):
        summary = "на одній базі з двох"
    else:
        summary = f"перша база: {v1}; друга база: {v2}"
    return dict(first_base=first.get("base_name", "llama-3.2-1b"), second_base=second.get("base_name", "qwen3-1.7b"),
                first_verdict=v1, second_verdict=v2, summary=summary)


def cost_cut_plan(rate_tokens_per_s: float, units_per_hour: float = 9.59, limit_units: float = 165.0,
                  probe_tokens: int = 55_000_000, main_run_tokens: int = 110_000_000,
                  weights_extra_hours: float = 0.5, measure_hours: float = 2.0,
                  bg2_measure_hours: float = 0.2, probe_measure_hours: float = 0.3):
    """PLAN §26 budget after the probe speed: cut weights first, then BG-2, else probe only; never exceed limit."""
    if rate_tokens_per_s <= 0:
        raise ValueError("rate_tokens_per_s must be positive")
    def est(tokens, meas_h):
        hours = tokens / (rate_tokens_per_s * 3600.0) + meas_h
        return dict(tokens=int(tokens), hours=round(hours, 2), units=round(hours * units_per_hour, 1))
    full_tokens = probe_tokens + 4 * main_run_tokens
    full = est(full_tokens, measure_hours + weights_extra_hours)
    no_weights = est(full_tokens, measure_hours)
    no_bg2_tokens = probe_tokens + 3 * main_run_tokens
    no_bg2 = est(no_bg2_tokens, measure_hours - bg2_measure_hours)
    probe_only = est(probe_tokens, probe_measure_hours)
    if full["units"] <= limit_units:
        decision, plan = "повні прогони (з вагами)", full
    elif no_weights["units"] <= limit_units:
        decision, plan = "вирізати ваги", no_weights
    elif no_bg2["units"] <= limit_units:
        decision, plan = "вирізати ваги і BG-2 (розкид рецепта лише з UK)", no_bg2
    else:
        decision, plan = "друга база: лише проба", probe_only
    return dict(rate_tokens_per_s=rate_tokens_per_s, units_per_hour=units_per_hour, limit_units=limit_units,
                forecasts=dict(full=full, no_weights=no_weights, no_weights_no_bg2=no_bg2, probe_only=probe_only),
                decision=decision, chosen=plan)


# ---------------------------------------------------------------- selftest on CPU (tiny synthetic data/model)
def _write_synthetic_windows(path, nw=32, n=100, loss_shift=0.0, token_shift=0, taught=(), prefix="u"):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    corpora = ("ntrexwq",) if prefix == "w" else ("ntrex", "wmt24pp", "flores")
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in corpora:
            for lang in LANGS8:
                for wi in range(nw):
                    nn = n + token_shift + (wi % 3)
                    lp0 = -1.8 * nn if lang in taught else -2.0 * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp0:.6f},{0.3*nn:.6f}\n")
                    for L in (8, 11, 16, 23, 32, 64):
                        base = math.exp(-2.0 * (math.log2(L) - 4.0) + 0.3 * (LANGS8.index(lang) if lang in LANGS8 else 0) + loss_shift)
                        f.write(f"{corpus},{lang},{prefix}{L},{wi},{nn},{base*nn:.8f},{lp0:.6f},{0.3*nn:.6f}\n")


def selftest():
    import tempfile
    ok = True
    checks = []

    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    tok = ByteTokenizer()
    # delta synthetic check: constant ratio 2^(2*0.5) shifts crossing by 0.5 bits
    levels = (8, 11, 16, 23, 32, 64)
    en = {L: 2.0 ** (-2 * (math.log2(L) - 4.0)) * 100 for L in levels}
    target = en[16]
    d0 = float(delta_from_curves(en, target=target, levels=levels))
    shifted = {L: en[L] * 2.0 ** (2 * 0.5) for L in levels}
    dhalf = float(delta_from_curves(shifted, target=target, levels=levels))
    rec("delta_interpolation", abs(d0) < 1e-9 and abs(dhalf - 0.5) < 1e-9, f"{d0:.3f}/{dhalf:.3f}")
    rec("probe_decision_binary", probe_decision(0.10) == "основні прогони 100 млн" and probe_decision(0.099) == "стоп")
    rec("probe_decision_threshold", probe_decision(0.0) == "стоп")

    # synthetic prepare: overlapping document is removed, slices exact and disjoint
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        overlap_text = "this document overlaps evaluation text and must be removed"
        ot = tok.encode(overlap_text, add_special_tokens=False)
        eval_sets = {"flores": {tuple(ot[i:i + NGRAM]) for i in range(0, max(1, len(ot) - NGRAM + 1))}}
        docs = {}
        for lang in ("ukr", "bul", "eng"):
            arr = [("OVERLAP " + overlap_text, None)]
            for k in range(200):
                arr.append((f"{lang} unique document number {k} " * 4, None))
            arr.append(arr[1])           # duplicate in the stream must be skipped, not crash
            docs[lang] = arr
        src = lambda lang: iter(docs[lang])
        budget = {"ukr": [("UK-0", 200), ("UK-1", 200), ("UK-2", 200)],
                  "bul": [("BG-1", 200), ("BG-2", 200)]}
        meta = prepare_data(td / "data", tok, src, budgets=budget, eng_main=100, eng_probe=60,
                            eval_sets=eval_sets, eng_docs_source=lambda: iter(docs["eng"]), log=lambda *x: None)
        rec("prepare_exact_tokens", all(meta["slices"][n]["tokens"] == b for n, b in
            [("UK-0", 200), ("UK-1", 200), ("UK-2", 200), ("BG-1", 200), ("BG-2", 200)]), "")
        rec("prepare_disjoint_docs", meta["disjoint_by_sha256"] and not (set(meta["docs"]["UK-0"]) & set(meta["docs"]["UK-1"])))
        rec("prepare_dedup_removed_overlap", meta["dedup"]["UK-0"]["removed"] >= 1 and meta["final_overlap_zero"],
            meta["dedup"]["UK-0"])
        rec("prepare_eng_probe_prefix", meta["eng"]["probe_tokens"] == 60 and meta["eng"]["main_tokens"] == 100)
        rec("prepare_duplicate_skipped", meta["dup_skipped"] >= 1, meta["dup_skipped"])

        # tiny model and two-step deterministic training / resume
        import transformers as tf
        torch.manual_seed(0)
        cfg = tf.LlamaConfig(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                             bos_token_id=1, eos_token_id=0, pad_token_id=0)
        tiny = pathlib.Path(td / "tiny")
        tf.LlamaForCausalLM(cfg).float().save_pretrained(str(tiny))
        m1 = train_run("UK-0", td / "data", td / "train1", model_dir=str(tiny), device="cpu", dtype="fp32",
                       seq_len=8, global_batch=2, micro_batch=1, save_every=0, total_steps_override=2, max_steps=2, save_milestones=False, save_tokenizer=False,
                       log=lambda *x: None)
        rec("train_two_steps_finite", m1["loss_finite"] and m1["steps"] == 2, m1["steps"])
        m2 = train_run("UK-0", td / "data", td / "train_res", model_dir=str(tiny), device="cpu", dtype="fp32",
                       seq_len=8, global_batch=2, micro_batch=1, save_every=1, total_steps_override=2, max_steps=1, save_milestones=False, save_tokenizer=False,
                       log=lambda *x: None)
        m3 = train_run("UK-0", td / "data", td / "train_res2", model_dir=str(tiny), device="cpu", dtype="fp32",
                       seq_len=8, global_batch=2, micro_batch=1, save_every=0, total_steps_override=2, max_steps=2, save_milestones=False,
                       resume=td / "train_res/UK-0/latest/checkpoint.pt", save_tokenizer=False, log=lambda *x: None)
        l1 = [json.loads(x)["loss"] for x in (td / "train1/UK-0/train_log.jsonl").read_text().splitlines()]
        l3 = [json.loads(x)["loss"] for x in (td / "train_res2/UK-0/train_log.jsonl").read_text().splitlines()]
        rec("train_resume_deterministic", len(l1) == 2 and len(l3) == 1 and abs(l1[-1] - l3[0]) < 1e-6,
            f"{l1} vs {l3}")
        rec("train_latest_checkpoint_saved", (td / "train_res/UK-0/latest/checkpoint.pt").exists())
        for mb in (1, 2):
            train_run("UK-0", td / "data", td / f"train_mb{mb}", model_dir=str(tiny), device="cpu", dtype="fp32",
                      seq_len=8, global_batch=2, micro_batch=mb, save_every=0, total_steps_override=1, max_steps=1,
                      save_milestones=False, save_tokenizer=False, log=lambda *x: None)
        s1 = torch.load(td / "train_mb1/UK-0/final/checkpoint.pt", map_location="cpu", weights_only=False)["model"]
        s2 = torch.load(td / "train_mb2/UK-0/final/checkpoint.pt", map_location="cpu", weights_only=False)["model"]
        mdiff = max(float((s1[k].float() - s2[k].float()).abs().max()) for k in s1)
        rec("micro_batch_1_vs_2_equivalence", mdiff < 1e-5, f"max_param_diff={mdiff:.2e}")
        # different prepared slices have different document digests
        dig = [sha256_text("\n".join(meta["docs"][n])) for n in ("UK-1", "UK-2", "BG-1", "BG-2")]
        rec("seed_samples_distinct", len(set(dig)) == 4)

        # NLL gate: passing and corrupted
        def mk_nll(lp_taught, n=100):
            return {"ukr": {"fp": {"n": np.array([n], float), "lp": np.array([-float(lp_taught)], float)}},
                    "bul": {"fp": {"n": np.array([n], float), "lp": np.array([-float(lp_taught)], float)}}}
        g = nll_gate_run(mk_nll(200), mk_nll(190), "ukr")
        gbad = nll_gate_run(mk_nll(200), mk_nll(199), "ukr")
        rec("nll_gate_pass_and_fail", g["ok"] and not gbad["ok"], f"{g['ratio']:.3f}/{gbad['ratio']:.3f}")

        # verdict rule: repeat, not repeated, undetermined
        q = lambda lo, hi: dict(point=(lo + hi) / 2, lo=lo, hi=hi)
        rec("verdict_repeat", verdict_main_rule(q(0.2, 0.5), q(0.2, 0.5), q(0.2, 0.5), q(0.1, 0.3), 0.1) ==
            "повторено в контрольованому навчанні")
        rec("verdict_not_repeated", verdict_main_rule(q(-0.1, 0.05), q(-0.1, 0.05), q(-0.1, 0.05), q(-0.2, -0.01), 0.1)
            == "не повторено")
        rec("verdict_undetermined", verdict_main_rule(q(-0.1, 0.2), q(-0.1, 0.2), q(-0.1, 0.3), q(-0.2, 0.1), 0.1)
            == "не визначено" or verdict_main_rule(q(-0.1, 0.2), q(-0.1, 0.2), q(-0.1, 0.3), q(-0.2, 0.1), 0.1)
            == "невизначено")

        # synthetic analyze_main: gates pass, corrupted token/hardware/NLL are caught
        syn_data = td / "data_syn"
        syn_data.mkdir()
        (syn_data / "dedup_log.json").write_text(json.dumps({"final_overlap_zero": True}))
        def write_meta(d, name, eager=1e-5, gpu="L4"):
            d.mkdir(parents=True, exist_ok=True)
            meta = dict(eager_max_abs_dlp=eager, gpu_name=gpu,
                        info=dict(gpus=[gpu], device="cuda", torch="test", transformers="test"),
                        model_dir=str(d / "model"))
            (d / "meta.json").write_text(json.dumps(meta))
            if name != "base":
                (d / "model").mkdir(exist_ok=True)
                (d / "train_meta.json").write_text(json.dumps(dict(loss_finite=True, gpu_name="L4",
                    docs_digest=f"doc-{name}-{d.name}", data_dir=str(syn_data))))
        base = td / "m_base"
        runs = {name: td / f"m_{name}" for name in ("UK-1", "UK-2", "BG-1", "BG-2")}
        _write_synthetic_windows(base / "windows.csv", loss_shift=0.0)
        write_meta(base, "base")
        for name, d in runs.items():
            _write_synthetic_windows(d / "windows.csv", loss_shift=0.05,
                                     taught=("ukr",) if name.startswith("UK") else ("bul",))
            write_meta(d, name)
        res = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"], "wmt24pp": ["eng", "ukr", "bul", "pol"]},
                           b=50, log=lambda *x: None)
        rec("analyze_synthetic_gates_pass", res["gates"]["passed"], res["gates"]["reasons"])
        _write_synthetic_windows(runs["UK-1"] / "windows.csv", loss_shift=0.05, token_shift=1, taught=("ukr",))
        res2 = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"], "wmt24pp": ["eng", "ukr", "bul", "pol"]},
                            b=10, log=lambda *x: None)
        rec("analyze_token_mismatch_caught", not res2["gates"]["passed"] and
            any("tokens differ" in r for r in res2["gates"]["reasons"]) and "corpora" not in res2,
            res2["gates"]["reasons"][:1])
        _write_synthetic_windows(runs["UK-1"] / "windows.csv", loss_shift=0.05, taught=("ukr",))
        # corrupted eager gate in base meta must stop before any numbers
        write_meta(base, "base", eager=0.01)
        res3 = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"]}, b=10, log=lambda *x: None)
        rec("analyze_gate_failure_no_numbers", not res3["gates"]["passed"] and "corpora" not in res3)
        write_meta(base, "base")
        # corrupted train_meta loss_finite / dedup
        tm_p = runs["UK-2"] / "train_meta.json"
        tm_old = tm_p.read_text()
        tm_p.write_text(json.dumps(dict(loss_finite=False, gpu_name="L4", docs_digest="x", data_dir=str(syn_data))))
        res4 = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"]}, b=10, log=lambda *x: None)
        rec("analyze_loss_finite_caught", not res4["gates"]["passed"] and "corpora" not in res4)
        tm_p.write_text(tm_old)
        # corrupted hardware meta
        mm = json.loads((runs["UK-1"] / "meta.json").read_text())
        mm["gpu_name"] = "A100"; mm["info"]["gpus"] = ["A100"]
        (runs["UK-1"] / "meta.json").write_text(json.dumps(mm))
        res_hw = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"]}, b=10, log=lambda *x: None)
        rec("analyze_different_gpu_caught", not res_hw["gates"]["passed"] and "corpora" not in res_hw)
        write_meta(runs["UK-1"], "UK-1")
        # weights prefix w works in analyze_main
        wbase = td / "w_base"
        wruns = {name: td / f"w_{name}" for name in ("UK-1", "UK-2", "BG-1", "BG-2")}
        _write_synthetic_windows(wbase / "windows.csv", prefix="w")
        write_meta(wbase, "base")
        for name, d in wruns.items():
            _write_synthetic_windows(d / "windows.csv", prefix="w",
                                     taught=("ukr",) if name.startswith("UK") else ("bul",))
            write_meta(d, name)
        wres = analyze_main(wbase, wruns, {"ntrexwq": ["eng", "ukr", "bul", "pol"]}, b=20, log=lambda *x: None)
        rec("analyze_weights_prefix_w", wres["gates"]["passed"] and "ntrexwq" in wres["corpora"] and
            wres["corpora"]["ntrexwq"]["scheme_prefix"] == "w", wres["gates"]["reasons"])
        # probe analysis gates and decision
        pbase = td / "p_base"
        pcp = {lab: td / f"p_{lab}" for lab in ("12.5M", "25M", "50M")}
        _write_synthetic_windows(pbase / "windows.csv")
        write_meta(pbase, "base")
        for lab, d in pcp.items():
            _write_synthetic_windows(d / "windows.csv", loss_shift=-0.05 * (lab == "50M"))
            write_meta(d, "cp")
        pres = analyze_probe(pbase, pcp, b=20, log=lambda *x: None)
        rec("analyze_probe_gates_and_decision", pres["gates"]["passed"] and "decision" in pres)
        mm = json.loads((pcp["50M"] / "meta.json").read_text())
        mm["eager_max_abs_dlp"] = 0.01
        (pcp["50M"] / "meta.json").write_text(json.dumps(mm))
        pres_bad = analyze_probe(pbase, pcp, b=20, log=lambda *x: None)
        rec("analyze_probe_gate_corrupt_no_numbers", not pres_bad["gates"]["passed"] and "did" not in pres_bad)
        # D-A16 second base: default first-base parameter is byte-identical to explicit BASE
        rec("base_default_matches_explicit", BASE == BASES["llama-3.2-1b"] and
            build_eval_13grams() == build_eval_13grams(base=BASES["llama-3.2-1b"]), "")
        d_def, d_exp = td / "prep_def", td / "prep_exp"
        src_again = lambda lang: iter(docs[lang])
        md_def = prepare_data(d_def, tok, src_again, budgets=budget, eng_main=100, eng_probe=60,
                              eval_sets=eval_sets, eng_docs_source=lambda: iter(docs["eng"]), log=lambda *x: None)
        md_exp = prepare_data(d_exp, tok, lambda lang: iter(docs[lang]), budgets=budget, eng_main=100, eng_probe=60,
                              eval_sets=eval_sets, eng_docs_source=lambda: iter(docs["eng"]), log=lambda *x: None,
                              base=BASES["llama-3.2-1b"])
        same_bytes = all((d_def / f"{n}.tokens").read_bytes() == (d_exp / f"{n}.tokens").read_bytes()
                         for n in ("UK-0", "UK-1", "UK-2", "BG-1", "BG-2", "ENG"))
        rec("base_first_bytewise_default", same_bytes and (d_def / "meta.json").read_text() == (d_exp / "meta.json").read_text(),
            "")
        # second base prior document list reuse, with continuation when the list is exhausted
        class PairTok(ByteTokenizer):
            def encode(self, text, add_special_tokens=False):
                b = text.encode("utf-8")
                ids = [2 + ((b[i] * 131 + (b[i + 1] if i + 1 < len(b) else 17)) % 200) for i in range(0, len(b), 2)]
                return ids or [2]
        ptok = PairTok()
        doc2 = {lang: [(f"{lang} reuse document unique number {k} " * 3, None) for k in range(60)]
                for lang in ("ukr", "bul", "eng")}
        dummy_eval = {"flores": {tuple([999999] * NGRAM)}}
        md1 = prepare_data(td / "r1", tok, lambda lang: iter(doc2[lang]), budgets=budget, eng_main=100, eng_probe=60,
                           eval_sets=dummy_eval, eng_docs_source=lambda: iter(doc2["eng"]), log=lambda *x: None)
        md2 = prepare_data_reuse(td / "r2", ptok, lambda lang: iter(doc2[lang]), md1["docs"], budgets=budget,
                                 eng_main=100, eng_probe=60, eval_sets=dummy_eval,
                                 eng_docs_source=lambda: iter(doc2["eng"]), log=lambda *x: None,
                                 base=BASES["qwen3-1.7b"])
        prefix_ok = all(md2["docs"][n][:len(md1["docs"][n])] == md1["docs"][n] for n in ("UK-0", "UK-1", "UK-2", "BG-1", "BG-2", "ENG"))
        cont_used = any(len(md2["docs"][n]) > len(md1["docs"][n]) for n in ("UK-0", "UK-1", "UK-2", "BG-1", "BG-2"))
        disjoint_ok = all(not (set(md2["docs"][a]) & set(md2["docs"][b]))
                          for a in ("UK-0", "UK-1", "UK-2", "BG-1", "BG-2") for b in ("UK-0", "UK-1", "UK-2", "BG-1", "BG-2") if a < b)
        rec("base_second_reuse_docs", md2["base"]["name"] == "qwen3-1.7b" and md2["disjoint_by_sha256"] and
            md2["final_overlap_zero"] and prefix_ok and cont_used and disjoint_ok and md2["prior_docs_exact"] and
            all(md2["slices"][n]["tokens"] == b for n, b in [("UK-0", 200), ("UK-1", 200), ("UK-2", 200), ("BG-1", 200), ("BG-2", 200)]),
            f"prefix={prefix_ok} cont={cont_used} exact={md2['prior_docs_exact']}")
        # prior walk in reuse: a repeat of an already-taken document is skipped and counted;
        # a real permutation still fails; a repeat after a run's list is exhausted is skipped too.
        def _doc(prefix, i):
            return f"{prefix}{i:06d}"
        ua = [_doc("ua", i) for i in range(3)]
        ub = [_doc("ub", i) for i in range(3)]
        bg = [_doc("bg", i) for i in range(3)]
        en = [_doc("en", i) for i in range(3)]
        def _reuse_case(tag, u_stream, b_stream, e_stream, u_lists, b_lists, e_list):
            prior = {f"UK-{i}": [sha256_text(x) for x in lst] for i, lst in enumerate(u_lists)}
            prior.update({f"BG-{i + 1}": [sha256_text(x) for x in lst] for i, lst in enumerate(b_lists)})
            prior["ENG"] = [sha256_text(x) for x in e_list]
            budgets = {"ukr": [(f"UK-{i}", 26) for i in range(len(u_lists))],
                       "bul": [(f"BG-{i + 1}", 26) for i in range(len(b_lists))]}
            streams = {"ukr": [(x, None) for x in u_stream], "bul": [(x, None) for x in b_stream]}
            eng = [(x, None) for x in e_stream]
            return prepare_data_reuse(td / tag, tok, lambda lang: iter(streams[lang]), prior,
                                      budgets=budgets, eng_main=26, eng_probe=16, eval_sets=dummy_eval,
                                      eng_docs_source=lambda: iter(eng), log=lambda *x: None, base=BASES["qwen3-1.7b"])
        m_clean_reuse = _reuse_case("reuse_dup_clean", ua, bg, en, [ua], [bg], en)
        m_dup_reuse = _reuse_case("reuse_dup_skip", [ua[0], ua[1], ua[0], ua[2]],
                                  [bg[0], bg[1], bg[1], bg[2]], [en[0], en[1], en[0], en[2]], [ua], [bg], en)
        names_reuse = ("UK-0", "BG-1", "ENG")
        same_docs_reuse = all(m_dup_reuse["docs"][n] == m_clean_reuse["docs"][n] for n in names_reuse)
        same_bytes_reuse = all((td / "reuse_dup_skip" / f"{n}.tokens").read_bytes() ==
                               (td / "reuse_dup_clean" / f"{n}.tokens").read_bytes() for n in names_reuse)
        dup_cnts = (m_dup_reuse["dedup"]["UK-0"]["prior_dup_skipped"],
                    m_dup_reuse["dedup"]["BG-1"]["prior_dup_skipped"],
                    m_dup_reuse["dedup"]["ENG"]["prior_dup_skipped"],
                    m_dup_reuse["eng"]["prior_dup_skipped"],
                    m_dup_reuse["prior_dup_skipped"])
        rec("base_reuse_prior_duplicate_skip", same_docs_reuse and same_bytes_reuse and
            m_dup_reuse["prior_docs_exact"] and dup_cnts == (1, 1, 1, 1, {"UK-0": 1, "BG-1": 1, "ENG": 1}),
            f"counts={dup_cnts} same={same_docs_reuse and same_bytes_reuse}")
        m_ex_clean = _reuse_case("reuse_exh_clean", ua + ub, bg, en, [ua, ub], [bg], en)
        m_ex_dup = _reuse_case("reuse_exh_skip", [ua[0], ua[1], ua[2], ub[0], ua[0], ub[1], ub[2]],
                               bg, en, [ua, ub], [bg], en)
        same_ex = all(m_ex_dup["docs"][n] == m_ex_clean["docs"][n] for n in ("UK-0", "UK-1", "BG-1", "ENG"))
        ex_counts = (m_ex_dup["dedup"]["UK-0"]["prior_dup_skipped"],
                     m_ex_dup["dedup"]["UK-1"]["prior_dup_skipped"],
                     m_ex_dup["dedup"]["ENG"]["prior_dup_skipped"])
        rec("base_reuse_prior_duplicate_exhausted_list", same_ex and m_ex_dup["prior_docs_exact"] and
            ex_counts == (1, 0, 0), f"counts={ex_counts} same={same_ex}")
        def _reuse_reorder_fails(tag, u_stream, b_stream, e_stream, needle):
            try:
                _reuse_case(tag, u_stream, b_stream, e_stream, [ua], [bg], en)
            except RuntimeError as e:
                return needle in str(e)
            return False
        perm_u = _reuse_reorder_fails("reuse_perm_u", [ua[0], ua[2], ua[1]], bg, en,
                                      "prior document order differs for UK-0")
        perm_e = _reuse_reorder_fails("reuse_perm_e", ua, bg, [en[0], en[2], en[1]],
                                      "prior ENG document order differs")
        rec("base_reuse_prior_permutation_fails", perm_u and perm_e, f"ukr={perm_u} eng={perm_e}")
        # second base training meta records the requested base
        mq = train_run("UK-0", td / "r2", td / "train_q", model_dir=str(tiny), device="cpu", dtype="fp32",
                       seq_len=8, global_batch=2, micro_batch=1, save_every=0, total_steps_override=1, max_steps=1,
                       save_milestones=False, save_tokenizer=False, log=lambda *x: None, base=BASES["qwen3-1.7b"])
        rec("base_train_meta_records_base", mq["base"]["name"] == "qwen3-1.7b" and
            mq.get("n_docs") == len(md2["docs"]["UK-0"]) and mq.get("docs_overlap_with_llama_pct") is not None and
            0.0 <= mq["docs_overlap_with_llama_pct"] <= 100.0,
            (mq["base"]["name"], mq.get("n_docs"), mq.get("docs_overlap_with_llama_pct")))
        # micro_batch 4 and 8 (same global batch 8) are equivalent within numerical tolerance
        for mb in (4, 8):
            train_run("UK-0", td / "data", td / f"train_mb8_{mb}", model_dir=str(tiny), device="cpu", dtype="fp32",
                      seq_len=8, global_batch=8, micro_batch=mb, save_every=0, total_steps_override=1, max_steps=1,
                      save_milestones=False, save_tokenizer=False, log=lambda *x: None)
        sa = torch.load(td / "train_mb8_4/UK-0/final/checkpoint.pt", map_location="cpu", weights_only=False)["model"]
        sb = torch.load(td / "train_mb8_8/UK-0/final/checkpoint.pt", map_location="cpu", weights_only=False)["model"]
        mdiff48 = max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)
        rec("micro_batch_4_vs_8_equivalence", mdiff48 < 1e-4, f"max_param_diff={mdiff48:.2e}")
        # tiny Qwen3Config (qk_norm/vocab) trains and records its base
        torch.manual_seed(1)
        qcfg = tf.Qwen3Config(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=64,
                              bos_token_id=1, eos_token_id=0, pad_token_id=0)
        tiny_q = td / "tiny_qwen3"; tf.Qwen3ForCausalLM(qcfg).float().save_pretrained(str(tiny_q))
        mq2 = train_run("UK-0", td / "r2", td / "train_qwen3", model_dir=str(tiny_q), device="cpu", dtype="fp32",
                        seq_len=8, global_batch=2, micro_batch=2, save_every=0, total_steps_override=2, max_steps=2,
                        save_milestones=False, save_tokenizer=False, log=lambda *x: None, base=BASES["qwen3-1.7b"])
        rec("qwen3_tiny_train_finite", mq2["loss_finite"] and mq2["base"]["name"] == "qwen3-1.7b" and
            mq2["steps"] == 2, (mq2["steps"], mq2["base"]["name"]))
        # explicit base flags resolve to the Qwen base without --base; default resolves to llama
        from types import SimpleNamespace
        rb = resolve_base(SimpleNamespace(base="llama-3.2-1b", base_repo=BASES["qwen3-1.7b"]["repo"],
                                          base_revision=BASES["qwen3-1.7b"]["revision"], ids_group=None))
        rd = resolve_base(SimpleNamespace(base="llama-3.2-1b", base_repo=None, base_revision=None, ids_group=None))
        rec("base_explicit_flags_resolve", rb["name"] == "qwen3-1.7b" and rb["repo"] == BASES["qwen3-1.7b"]["repo"] and
            _ids_group(rb) == "qwen_nobos" and rd == BASES["llama-3.2-1b"] and _ids_group(rd) == "llama3", (rb, rd))
        # BG-2 cut: three main runs UK-1, UK-2, BG-1 -> E=1/2[(UK1-BG1)+(UK2-BG1)], N=UK1-UK2
        runs3 = {k: v for k, v in runs.items() if k != "BG-2"}
        res3 = analyze_main(base, runs3, {"ntrex": ["eng", "ukr", "bul", "pol"], "wmt24pp": ["eng", "ukr", "bul", "pol"]},
                            b=20, log=lambda *x: None)
        c3 = res3.get("corpora", {}).get("ntrex", {})
        e_formula = 0.5 * (c3.get("contrasts", {}).get("UK1-BG1", {}).get("mean", {}).get("point", 0.0) +
                           c3.get("contrasts", {}).get("UK2-BG1", {}).get("mean", {}).get("point", 0.0)) if c3 else 0.0
        rec("bg2_cut_three_runs", res3["gates"]["passed"] and c3.get("three_runs") is True and
            c3.get("N_bg") is None and set(c3.get("contrasts", {})) == {"UK1-BG1", "UK2-BG1"} and
            abs(c3["E"]["point"] - e_formula) < 1e-12 and
            abs(c3["max_abs_N"] - abs(c3["N_uk"]["point"])) < 1e-12,
            (res3["gates"]["reasons"][:1], c3.get("three_runs")))
        # summary of two bases and cost cut order
        rep = "повторено в контрольованому навчанні"
        s_both = summarize_bases(dict(overall_verdict=rep), dict(overall_verdict=rep))["summary"]
        s_one = summarize_bases(dict(overall_verdict=rep), dict(overall_verdict="невизначено"))["summary"]
        s_none = summarize_bases(dict(overall_verdict="не повторено"), dict(overall_verdict="невизначено"))["summary"]
        rec("summarize_bases", s_both == "повторено на двох базах двох родин" and s_one == "на одній базі з двох" and
            "перша база" in s_none, (s_both, s_one, s_none))
        cp_full = cost_cut_plan(10000)["decision"]
        cp_w = cost_cut_plan(9200)["decision"]
        cp_bg = cost_cut_plan(8000)["decision"]
        cp_pr = cost_cut_plan(2000)["decision"]
        rec("cost_cut_plan_order", "повні" in cp_full and cp_w == "вирізати ваги" and "BG-2" in cp_bg and
            "лише проба" in cp_pr, (cp_full, cp_w, cp_bg, cp_pr))
        # expected_base gate catches a verdict mixing bases
        res_base_bad = analyze_main(base, runs, {"ntrex": ["eng", "ukr", "bul", "pol"]}, b=10, log=lambda *x: None,
                                    expected_base=BASES["llama-3.2-1b"])
        rec("analyze_expected_base_gate", not res_base_bad["gates"]["passed"] and
            any("train_meta base" in r for r in res_base_bad["gates"]["reasons"]), res_base_bad["gates"]["reasons"][:1])
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


# ---------------------------------------------------------------- CLI
def cmd_prepare(a):
    from transformers import AutoTokenizer
    base = resolve_base(a)
    base_repo = base["repo"]
    base_revision = base["revision"]
    tok_dir = a.model_dir or base_repo
    tok = AutoTokenizer.from_pretrained(tok_dir, revision=None if a.model_dir else base_revision,
                                        local_files_only=bool(a.model_dir))
    if a.local_jsonl_dir:
        d = pathlib.Path(a.local_jsonl_dir)
        target = lambda lang: iter_jsonl_docs(d / f"{lang}.jsonl")
        eng = lambda: iter_jsonl_docs(d / "eng.jsonl")
    else:
        target, eng = real_sources(a.flores_dir, a.fineweb2_revision, a.fineweb_edu_revision)
    eval_sets, _ = make_eval_filter(tok, a.eval_ids_dir, base=base)
    if a.prior_docs:
        prior = load_prior_docs(a.prior_docs)
        meta = prepare_data_reuse(a.out, tok, target, prior, budgets=TARGET_BUDGETS, eng_main=ENG_MAIN,
                                  eng_probe=ENG_PROBE, eval_sets=eval_sets, eng_docs_source=eng, log=print, base=base)
        print(json.dumps({k: meta[k] for k in ("base", "eng", "disjoint_by_sha256", "final_overlap_zero",
                                               "prior_docs_exact", "prior_docs_removed")}, ensure_ascii=False))
    else:
        assert base["name"] == "llama-3.2-1b", "second base requires --prior-docs DIR of the first base prepared data"
        meta = prepare_data(a.out, tok, target, budgets=TARGET_BUDGETS, eng_main=ENG_MAIN, eng_probe=ENG_PROBE,
                            eval_sets=eval_sets, eng_docs_source=eng, log=print, base=base)
        print(json.dumps({k: meta[k] for k in ("eng", "disjoint_by_sha256", "final_overlap_zero")}, ensure_ascii=False))


def cmd_train(a):
    r = train_run(a.run, a.data_dir, a.out, model_dir=a.model_dir, base_repo=a.base_repo, base_revision=a.base_revision,
                  seed=a.seed, device=a.device, dtype=a.dtype, seq_len=a.seq_len, global_batch=a.global_batch,
                  total_steps_override=a.steps, max_steps=a.max_steps, micro_batch=a.micro_batch, save_every=a.save_every,
                  log=print, threads=a.threads, resume=a.resume, save_milestones=not a.no_milestones,
                  base=resolve_base(a))
    print(json.dumps(r, ensure_ascii=False)[:500])


def parse_corpora(spec):
    out = {}
    for part in spec.split(";"):
        corpus, langs = part.split(":", 1)
        out[corpus] = [x.strip() for x in langs.split(",") if x.strip()]
    return out


def cmd_measure(a):
    corpora = parse_corpora(a.corpora)
    if a.schemes is None:
        sch = "w8,w11,w16,w23,w32,w64" if a.stage == "wq" else "u8,u11,u16,u23,u32,u64"
    else:
        sch = a.schemes
    base = resolve_base(a)
    group = a.ids_group or _ids_group(base)
    measure_model(a.model_dir, a.out, a.run_name, corpora, [x for x in sch.split(",") if x],
                  stage=a.stage, device=a.device, regime=a.regime, threads=a.threads, eager_windows=a.eager_windows,
                  rot_pre=a.rot_pre, rot_seed=a.rot_seed, ids_group=group, rows=a.rows, log=print)


def cmd_probe(a):
    import csv as _csv
    cp = {}
    for part in a.checkpoints.split(","):
        label, d = part.split("=", 1)
        cp[label] = d
    analyze_probe(a.base_dir, cp, a.out, b=a.draws, log=print)


def cmd_verdict(a):
    runs = dict(x.split("=", 1) for x in a.runs.split(","))
    corpora = parse_corpora(a.corpora)
    esb = resolve_base(a)
    res = analyze_main(a.base_dir, runs, corpora, a.out, b=a.draws, probe_train_meta=a.probe_train_meta, log=print,
                       expected_base=esb)
    res["base_name"] = esb["name"]
    if a.weights_base and a.weights_runs:
        wruns = dict(x.split("=", 1) for x in a.weights_runs.split(","))
        wres = analyze_main(a.weights_base, wruns, {"ntrexwq": ["eng", "ukr", "bul", "pol"]}, None, b=a.draws, log=print)
        res["weights"] = wres
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.add_argument("--model-dir")
    p.add_argument("--base", choices=list(BASES), default="llama-3.2-1b")
    p.add_argument("--prior-docs", help="first-base prepared data dir or docs_sha256.json/meta.json")
    p.add_argument("--base-repo", default=None)
    p.add_argument("--base-revision", default=None)
    p.add_argument("--ids-group", default=None)
    p.add_argument("--flores-dir", default="~/tenzo-refs/datasets/flores200")
    p.add_argument("--eval-ids-dir", type=pathlib.Path)
    p.add_argument("--fineweb2-revision")
    p.add_argument("--fineweb-edu-revision", default="87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
    p.add_argument("--local-jsonl-dir", help="offline test directory with ukr/bul/eng jsonl files")
    t = sub.add_parser("train")
    t.add_argument("--run", choices=["UK-0", "UK-1", "UK-2", "BG-1", "BG-2"], required=True)
    t.add_argument("--data-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--model-dir")
    t.add_argument("--base", choices=list(BASES), default="llama-3.2-1b")
    t.add_argument("--base-repo", default=None)
    t.add_argument("--base-revision", default=None)
    t.add_argument("--ids-group", default=None)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--device", default="cuda")
    t.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    t.add_argument("--seq-len", type=int, default=SEQ_LEN)
    t.add_argument("--global-batch", type=int, default=GLOBAL_BATCH)
    t.add_argument("--steps", type=int)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--save-every", type=int, default=100)
    t.add_argument("--threads", type=int, default=0)
    t.add_argument("--resume")
    t.add_argument("--no-milestones", action="store_true")
    m = sub.add_parser("measure")
    m.add_argument("--model-dir", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--run-name", required=True)
    m.add_argument("--stage", choices=("cache", "wq"), default="cache")
    m.add_argument("--corpora", default="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol")
    m.add_argument("--schemes", default=None)
    m.add_argument("--device", default="cuda")
    m.add_argument("--regime", default="legacy32")
    m.add_argument("--threads", type=int, default=0)
    m.add_argument("--eager-windows", type=int, default=2)
    m.add_argument("--rot-pre", type=int, default=0)
    m.add_argument("--rot-seed", type=int, default=0)
    m.add_argument("--base", choices=list(BASES), default="llama-3.2-1b")
    m.add_argument("--base-repo", default=None)
    m.add_argument("--base-revision", default=None)
    m.add_argument("--ids-group", default=None)
    m.add_argument("--rows", type=int, default=5)
    pr = sub.add_parser("probe-verdict")
    pr.add_argument("--base-dir", required=True)
    pr.add_argument("--checkpoints", required=True, help="12.5M=DIR,25M=DIR,50M=DIR")
    pr.add_argument("--out", required=True)
    pr.add_argument("--draws", type=int, default=10000)
    v = sub.add_parser("verdict")
    v.add_argument("--base", choices=list(BASES), default="llama-3.2-1b")
    v.add_argument("--base-repo", default=None)
    v.add_argument("--base-revision", default=None)
    v.add_argument("--ids-group", default=None)
    v.add_argument("--base-dir", required=True)
    v.add_argument("--runs", required=True, help="UK-1=DIR,UK-2=DIR,BG-1=DIR,BG-2=DIR")
    v.add_argument("--corpora", default="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol")
    v.add_argument("--weights-base")
    v.add_argument("--weights-runs")
    v.add_argument("--probe-train-meta")
    v.add_argument("--out", required=True)
    v.add_argument("--draws", type=int, default=10000)
    sb = sub.add_parser("summarize-bases")
    sb.add_argument("--first", required=True); sb.add_argument("--second", required=True); sb.add_argument("--out")
    cp = sub.add_parser("cost-plan")
    cp.add_argument("--rate", type=float, required=True, help="tokens/s measured by the probe")
    cp.add_argument("--units-per-hour", type=float, default=9.59)
    cp.add_argument("--limit", type=float, default=165.0)
    cp.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "summarize-bases":
        r = summarize_bases(json.loads(pathlib.Path(a.first).read_text()), json.loads(pathlib.Path(a.second).read_text()))
        print(json.dumps(r, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
        return
    if a.cmd == "cost-plan":
        r = cost_cut_plan(a.rate, a.units_per_hour, a.limit)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        if a.out:
            pathlib.Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n")
        return
    {"prepare": cmd_prepare, "train": cmd_train, "measure": cmd_measure, "probe-verdict": cmd_probe,
     "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
