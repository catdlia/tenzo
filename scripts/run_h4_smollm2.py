#!/usr/bin/env python3
"""H4 control: Evaluate HuggingFaceTB/SmolLM2-1.7B (full precision, head_dim=64) on FLORES-32 EN/UK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import kv_eval_lib as K  # noqa: E402

H3_META = ROOT / "results" / "2026-11-24_agent2" / "H3" / "flores_windows_meta.json"
FLORES_TEXTS = pathlib.Path("~/tenzo-refs/datasets/flores200/windows_flores_texts.json").expanduser()
SMOLLM_DIR = pathlib.Path("~/tenzo-refs/hf/smollm2-1.7b").expanduser()
OUT_DIR = ROOT / "results" / "2026-12-17_agent2" / "H4"


def prepare_flores_ids() -> tuple[dict[str, pathlib.Path], dict]:
    from tokenizers import Tokenizer as FastTok

    tok_p = SMOLLM_DIR / "tokenizer.json"
    cfg_p = SMOLLM_DIR / "config.json"
    assert tok_p.exists() and cfg_p.exists(), f"Missing tokenizer/config in {SMOLLM_DIR}"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    bos_id = int(cfg["bos_token_id"])
    ft = FastTok.from_file(str(tok_p))

    h3_meta = json.loads(H3_META.read_text(encoding="utf-8"))
    texts = json.loads(FLORES_TEXTS.read_text(encoding="utf-8"))["windows"]
    assert len(texts) == len(h3_meta["windows"]) == 32

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids_out: dict[str, list[list[int]]] = {"en": [], "uk": []}
    win_meta = []
    for w_txt, w_ref in zip(texts, h3_meta["windows"]):
        assert int(w_txt["wid"]) == int(w_ref["wid"])
        assert int(w_txt["sent_start"]) == int(w_ref["sent_start"])
        assert int(w_txt["sent_end"]) == int(w_ref["sent_end"])
        en_s = w_txt["en_text"]
        uk_s = w_txt["uk_text"]
        assert hashlib.sha256(en_s.encode("utf-8")).hexdigest()[:16] == w_ref["en_sha256_16"]
        assert hashlib.sha256(uk_s.encode("utf-8")).hexdigest()[:16] == w_ref["uk_sha256_16"]

        e_toks = ft.encode(en_s, add_special_tokens=False).ids
        u_toks = ft.encode(uk_s, add_special_tokens=False).ids
        assert len(e_toks) <= 1023 and len(u_toks) <= 1023, (w_txt["wid"], len(e_toks), len(u_toks))
        ids_out["en"].append([bos_id] + list(e_toks))
        ids_out["uk"].append([bos_id] + list(u_toks))
        win_meta.append({
            "wid": int(w_txt["wid"]),
            "en_scored": len(e_toks),
            "uk_scored": len(u_toks),
        })

    ids_paths = {}
    ids_sha = {}
    for lang, seqs in ids_out.items():
        p = OUT_DIR / f"flores_smollm2_{lang}.ids"
        p.write_text("\n".join(" ".join(map(str, s)) for s in seqs) + "\n", encoding="utf-8")
        ids_paths[lang] = p
        ids_sha[lang] = hashlib.sha256(p.read_bytes()).hexdigest()

    meta = {
        "model": "HuggingFaceTB/SmolLM2-1.7B",
        "bos_token_id": bos_id,
        "n_windows": len(win_meta),
        "max_en_scored": max(w["en_scored"] for w in win_meta),
        "max_uk_scored": max(w["uk_scored"] for w in win_meta),
        "tot_en_scored": sum(w["en_scored"] for w in win_meta),
        "tot_uk_scored": sum(w["uk_scored"] for w in win_meta),
        "ids_sha256": ids_sha,
        "windows": win_meta,
    }
    (OUT_DIR / "flores_smollm2_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return ids_paths, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemes", default="fp,tenzo_int8,S3+s4r32")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ids_paths, prep_meta = prepare_flores_ids()
    print(
        f"[prep] SmolLM2 FLORES-32: N={prep_meta['n_windows']} "
        f"tot_en={prep_meta['tot_en_scored']} tot_uk={prep_meta['tot_uk_scored']} "
        f"max_uk={prep_meta['max_uk_scored']} phi={prep_meta['tot_uk_scored']/prep_meta['tot_en_scored']:.4f}",
        flush=True,
    )

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    scores_dir = OUT_DIR / "scores" / "smollm2"
    scores_dir.mkdir(parents=True, exist_ok=True)

    runner = K.EuroLLMRunner(SMOLLM_DIR, threads=args.threads)
    head_dim = getattr(runner.cfg, "head_dim", runner.cfg.hidden_size // runner.cfg.num_attention_heads)
    print(
        f"[model] arch={runner.cfg.architectures} layers={runner.cfg.num_hidden_layers} "
        f"H={runner.cfg.num_attention_heads} Hkv={runner.cfg.num_key_value_heads} head_dim={head_dim} "
        f"dtype=bfloat16+per_layer_fp32_linear",
        flush=True,
    )
    assert head_dim == 64, f"Expected head_dim=64, got {head_dim}"

    en_seqs = K.read_ids(ids_paths["en"])
    uk_seqs = K.read_ids(ids_paths["uk"])
    pair = [en_seqs[0], uk_seqs[0]]
    chk = {}
    for sch in schemes:
        runner.set_scheme(sch)
        got = runner.score_seqs(pair)
        use_kvq = sch != "fp"
        ref = [runner.score_b1_hf_eager(s, use_kvq=use_kvq) for s in pair]
        md = max(max(abs(a - b) for a, b in zip(ref[k], got[k])) for k in (0, 1))
        print(f"[smollm2 parity {sch}] max_abs_lp_diff={md:.3e} rss={K.rss_gb():.2f}GB", flush=True)
        assert md < 1e-5, f"Parity failed on {sch}: {md}"
        chk[sch] = md
    (scores_dir / "batch_identity.json").write_text(json.dumps(chk, indent=1) + "\n", encoding="utf-8")

    K.run_eval_matrix(
        model_name="smollm2",
        runner=runner,
        ids_paths=ids_paths,
        schemes=schemes,
        out_dir=scores_dir,
        batch_size=args.batch,
        fresh=args.fresh,
    )

    wt_path = SMOLLM_DIR / "model.safetensors"
    wt_sha = hashlib.sha256(wt_path.read_bytes()).hexdigest()[:16] if wt_path.exists() else "missing"
    meta_out = {
        "model": "HuggingFaceTB/SmolLM2-1.7B",
        "model_dir": str(SMOLLM_DIR),
        "weights_safetensors_sha256_16": wt_sha,
        "load_dtype": "torch.bfloat16",
        "compute_dtype": "per-layer float32 linear + float32 kv_ptq + float32 softmax/log_softmax",
        "head_dim": head_dim,
        "ctx_budget": 1024,
        "batch_size": args.batch,
        "threads": args.threads,
        "schemes": schemes,
        "batch_identity_max_abs_lp_diff": chk,
        "elapsed_s": round(time.time() - t0, 1),
        "peak_rss_gb": round(K.peak_gb(), 3),
        "disk_free_gb": round(shutil.disk_usage("/").free / (1024 ** 3), 2),
    }
    (scores_dir / "meta.json").write_text(json.dumps(meta_out, indent=1) + "\n", encoding="utf-8")
    print(f"[done] H4 SmolLM2 FLORES-32 in {meta_out['elapsed_s']}s peak_rss={meta_out['peak_rss_gb']}GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
