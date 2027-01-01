#!/usr/bin/env python3
"""Own recount of the D-A17 probes (support PLAN.md section 27): chrF++ loss of the base model under the 3- and 4-bit cache, FLORES-200 dev.
Loss = corpus chrF++ (sacrebleu CHRF word_order=2) uncompressed minus compressed; 95% interval by a paired bootstrap of sentences, default_rng(0), 10000.
Reads full outputs (manifest checked), not the redacted copies in git; references from the FLORES-200 dev files; nothing of the texts is written.
    python scripts/recount_da17_probe.py FLORES_DEV_DIR ROOT_4B ROOT_7B [ROOT_9B [ROOT_LLAMA2]] > results/paper/recount_da17_probe.txt"""
import hashlib, json, pathlib, subprocess, sys, numpy as np
from sacrebleu.metrics import CHRF
dev, r4, r7 = map(pathlib.Path, sys.argv[1:4])
r9 = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else None
rl = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else None
CODE = dict(ukr="ukr_Cyrl", bul="bul_Cyrl", deu="deu_Latn", pol="pol_Latn")
M = CHRF(word_order=2); rng = np.random.default_rng(0)
PAIRS = [(r4, "gemma-3-4b-pt", ("ukr", "bul")), (r7, "mistral-7b", ("pol", "deu"))] + ([(r9, "gemma-2-9b-it", ("ukr", "bul"))] if r9 else []) + ([(rl, "llama-2-7b", ("pol", "deu"))] if rl else [])
for root, model, langs in PAIRS:
    ok = subprocess.run(["sha256sum", "-c", "--quiet", "manifest.sha256"], cwd=root, capture_output=True, text=True)
    print(f"== {model}: manifest {'OK' if ok.returncode == 0 and not ok.stdout.strip() else 'FAILED ' + ok.stdout[:200]}")
    for l in langs:
        ref = (dev / f"{CODE[l]}.dev").read_text(encoding="utf-8").splitlines()
        H = {}
        for s in ("fp", "u16", "u8"):
            rows = [json.loads(x) for x in (root / "dev" / model / s / l / "outputs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            rows = {r["index"]: r for r in rows}; H[s] = rows
        idx = sorted(H["fp"]); assert all(sorted(H[s]) == idx for s in H), "indices differ"
        bad = sum(hashlib.sha256(ref[i].encode()).hexdigest() != H["fp"][i]["ref_sha256"] for i in idx)
        refs = [ref[i] for i in idx]
        st = {s: np.array(M._extract_corpus_statistics([H[s][i]["hyp"] for i in idx], [refs])) for s in H}
        sc = lambda a: M._compute_score_from_stats(list(a)).score
        fp = sc(st["fp"].sum(0)); B = rng.integers(0, len(idx), (10000, len(idx)))
        out = []
        for s in ("u16", "u8"):
            loss = fp - sc(st[s].sum(0))
            boot = np.array([sc(st["fp"][b].sum(0)) - sc(st[s][b].sum(0)) for b in B])
            lo, hi = np.percentile(boot, [2.5, 97.5]); out.append(f"{s} {loss:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        print(f"  {l}: n {len(idx)}, ref hash mismatches {bad}; chrF++ uncompressed {fp:.2f}; loss " + " | ".join(out))
M.corpus_score(["a"], [["a"]]); print("sacrebleu chrF++ signature:", M.get_signature())
