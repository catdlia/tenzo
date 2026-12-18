#!/usr/bin/env python3
"""H6: Belebele multiple choice under KV schemes (rules in results/2026-12-18_kvlib/PLAN.md).

    python scripts/kvlib_h6_belebele.py run --model Qwen/Qwen2.5-1.5B --name qwen2.5-1.5b --device cuda --dtype fp32 \
        --out results/2026-12-18_kvlib/h6/qwen2.5-1.5b [--score-langs en,uk] [--limit 20]
    python scripts/kvlib_h6_belebele.py analyze --dir results/2026-12-18_kvlib/h6/qwen2.5-1.5b

`run` writes <out>/<scheme>_<lang>.tsv (question id, correct answer, chosen answer, four mean log-probs) and no text.
The set of dropped (too long) questions is decided from all five languages, whatever --score-langs says, so several
jobs can score different languages of the same model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

LANGS = {"en": "eng_Latn", "uk": "ukr_Cyrl", "pl": "pol_Latn", "bg": "bul_Cyrl", "cs": "ces_Latn"}
SCHEMES = ["fp", "S3+s4r32", "S3V4+s4r32"]
PRIMARY = "S3+s4r32"
MAX_TOKENS = 1024
BOOT = 10000


def question_id(row: dict) -> str:
    return f"{hashlib.sha1(row['link'].encode('utf-8')).hexdigest()[:12]}-{row['question_number']}"


def load_belebele() -> tuple[dict[str, dict[str, dict]], str]:
    """{lang: {question id: row}} in EN order, and the dataset revision."""
    from huggingface_hub import HfApi, hf_hub_download

    rev = HfApi().dataset_info("facebook/belebele").sha
    data = {}
    for lang, code in LANGS.items():
        path = hf_hub_download("facebook/belebele", f"data/{code}.jsonl", repo_type="dataset", revision=rev)
        rows = [json.loads(ln) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        data[lang] = {question_id(r): r for r in rows}
        assert len(data[lang]) == len(rows), f"{lang}: question ids are not unique"
    keys = list(data["en"])
    for lang, rows in data.items():
        assert set(rows) == set(keys), f"{lang} and en do not have the same questions"
        assert all(rows[k]["correct_answer_num"] == data["en"][k]["correct_answer_num"] for k in keys), lang
    return {lang: {k: rows[k] for k in keys} for lang, rows in data.items()}, rev


def build_sequences(data, tokenizer, bos: int) -> tuple[dict, list[str]]:
    """{lang: {qid: [(ids, n_answer_tokens) x 4]}} and the ids dropped in all languages for length."""
    seqs, too_long = {}, set()
    for lang, rows in data.items():
        seqs[lang] = {}
        for qid, r in rows.items():
            ctx = f"P: {r['flores_passage']}\nQ: {r['question']}\nA:"
            ctx_ids = [bos] + tokenizer.encode(ctx, add_special_tokens=False).ids
            items = []
            for i in range(1, 5):
                ans = tokenizer.encode(f" {r[f'mc_answer{i}']}", add_special_tokens=False).ids
                items.append((ctx_ids + ans, len(ans)))
            if max(len(s) for s, _ in items) > MAX_TOKENS:
                too_long.add(qid)
            seqs[lang][qid] = items
    return seqs, sorted(too_long)


def run(a) -> int:
    from tokenizers import Tokenizer

    from tenzo.kv import HFRunner
    from tenzo.kv.cli import model_file, package_commit

    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data, revision = load_belebele()
    runner = HFRunner(a.model, device=a.device, dtype=a.dtype, threads=a.threads or None,
                      local_files_only=a.local_files_only)
    tok = Tokenizer.from_file(model_file(a.model, "tokenizer.json", None))
    bos = runner.config.bos_token_id if a.bos is None else a.bos
    assert bos is not None, "pass --bos"
    seqs, dropped = build_sequences(data, tok, bos)
    keys = [k for k in data["en"] if k not in set(dropped)]
    if a.limit:
        keys = keys[:a.limit]
    score_langs = a.score_langs.split(",") if a.score_langs else list(LANGS)
    schemes = a.schemes.split(",") if a.schemes else SCHEMES

    meta = dict(name=a.name, dataset="facebook/belebele", dataset_revision=revision, bos=bos, limit=a.limit,
                questions=len(keys), dropped_too_long=dropped, max_tokens=MAX_TOKENS, commit=package_commit(),
                info=runner.info(), score_langs=score_langs, schemes=schemes)
    pair = [seqs["en"][keys[0]][0][0], seqs["uk"][keys[0]][0][0]]
    if runner.regime == "legacy":
        meta["parity_max_abs_dlp"] = runner.check_parity(pair, ("fp", PRIMARY), tol=1e-5)
    else:
        meta["parity_max_abs_dlp"] = runner.check_parity(pair, ("fp",), tol=1e-4)
        meta["lm_head_vs_model_max_abs_dlp"] = runner.check_logits(pair[0])

    for scheme in schemes:
        runner.set_scheme(scheme)
        for lang in score_langs:
            path = out / f"{scheme.replace('+', '_')}_{lang}.tsv"
            done = {}
            if path.exists():
                done = {ln.split("\t")[0]: ln for ln in path.read_text().splitlines() if ln.count("\t") == 6}
            todo = [k for k in keys if k not in done]
            for b0 in range(0, len(todo), a.chunk):
                batch = todo[b0:b0 + a.chunk]
                flat = [s for k in batch for s, _ in seqs[lang][k]]
                lps = runner.score_seqs(flat)
                for j, k in enumerate(batch):
                    scores = [float(np.mean(lps[4 * j + i][-seqs[lang][k][i][1]:])) for i in range(4)]
                    gold = int(data[lang][k]["correct_answer_num"])
                    done[k] = "\t".join([k, str(gold), str(int(np.argmax(scores)) + 1)] + [f"{x:.9f}" for x in scores])
                path.write_text("".join(done[k] + "\n" for k in keys if k in done))
                if b0 % (25 * a.chunk) == 0:
                    print(f"  {a.name} {scheme} {lang} {len(done)}/{len(keys)} t={time.time() - t0:.0f}s", flush=True)
            acc = np.mean([done[k].split("\t")[1] == done[k].split("\t")[2] for k in keys])
            print(f"[done] {a.name} {scheme} {lang} acc={acc:.3f} n={len(keys)} t={time.time() - t0:.0f}s", flush=True)
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (out / f"meta_{'_'.join(score_langs)}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return 0


def analyze(a) -> int:
    d = pathlib.Path(a.dir)
    metas = [json.loads(p.read_text()) for p in sorted(d.glob("meta_*.json"))]
    assert metas, f"no meta_*.json in {d}"
    assert len({(m["questions"], m["limit"], tuple(m["dropped_too_long"]), m["dataset_revision"]) for m in metas}) == 1
    n, limit = metas[0]["questions"], metas[0]["limit"]
    correct, keys = {}, None
    for scheme in SCHEMES:
        for lang in LANGS:
            p = d / f"{scheme.replace('+', '_')}_{lang}.tsv"
            if not p.exists():
                continue
            rows = [ln.split("\t") for ln in p.read_text().splitlines()]
            if len(rows) != n:
                print(f"incomplete: {p.name} {len(rows)}/{n}")
                continue
            ids = [r[0] for r in rows]
            keys = keys or ids
            assert ids == keys, p
            correct[(scheme, lang)] = np.array([r[1] == r[2] for r in rows], dtype=np.float64)
    idx = np.random.default_rng(0).integers(0, n, size=(BOOT, n))
    boot = {k: v[idx].mean(axis=1) for k, v in correct.items()}

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    rep = dict(model=metas[0]["name"], questions=n, dropped_too_long=len(metas[0]["dropped_too_long"]),
               smoke=bool(limit), accuracy={}, drop={}, disparity={})
    for (scheme, lang), v in correct.items():
        rep["accuracy"][f"{scheme} {lang}"] = dict(acc=float(v.mean()), ci=ci(boot[(scheme, lang)]))
    for scheme in SCHEMES[1:]:
        for lang in LANGS:
            if ("fp", lang) in correct and (scheme, lang) in correct:
                rep["drop"][f"{scheme} {lang}"] = dict(
                    pp=100 * float(correct[("fp", lang)].mean() - correct[(scheme, lang)].mean()),
                    ci=[100 * x for x in ci(boot[("fp", lang)] - boot[(scheme, lang)])])
        for lang in [x for x in LANGS if x != "en"]:
            need = [("fp", lang), (scheme, lang), ("fp", "en"), (scheme, "en")]
            if all(k in correct for k in need):
                g = (correct[need[0]].mean() - correct[need[1]].mean()) - (correct[need[2]].mean() - correct[need[3]].mean())
                gb = (boot[need[0]] - boot[need[1]]) - (boot[need[2]] - boot[need[3]])
                rep["disparity"][f"{scheme} {lang}"] = dict(G_pp=100 * float(g), ci=[100 * x for x in ci(gb)])

    need = [("fp", "en"), ("fp", "uk"), (PRIMARY, "en"), (PRIMARY, "uk")]
    if limit:
        rep["verdict"] = "none (smoke run)"
    elif not all(k in correct for k in need):
        rep["verdict"] = "not_evaluated (incomplete)"
    else:
        g = rep["disparity"][f"{PRIMARY} uk"]
        if min(ci(boot[("fp", "en")])[0], ci(boot[("fp", "uk")])[0]) <= 0.25:
            rep["verdict"] = "uninformative_at_chance"
        elif g["G_pp"] > 0 and g["ci"][0] > 0:
            rep["verdict"] = "disparity_confirmed"
        elif g["G_pp"] < 0 and g["ci"][1] < 0:
            rep["verdict"] = "reverse"
        else:
            rep["verdict"] = "inconclusive"
    (d / "verdict.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--dtype", default="auto")
    r.add_argument("--threads", type=int, default=0)
    r.add_argument("--schemes", default="")
    r.add_argument("--score-langs", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--chunk", type=int, default=16, help="questions per score_seqs call")
    r.add_argument("--bos", type=int, default=None)
    r.add_argument("--local-files-only", action="store_true")
    an = sub.add_parser("analyze")
    an.add_argument("--dir", required=True)
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
