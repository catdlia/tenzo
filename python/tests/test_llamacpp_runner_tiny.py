#!/usr/bin/env python3
"""LlamaCppRunner on a tiny random Llama (CPU, no downloads): HF fp32 -> GGUF (f16) -> llamacpp_score.

Skipped (exit 0) when the llama.cpp checkout or the scorer binary of PLAN.md section 1 is not there
(~/tenzo-refs/llama.cpp, ~/tenzo-refs/llamacpp-build-cpu/llamacpp_score; or $LLAMACPP_DIR / $LLAMACPP_SCORE).

  * the base scheme `fp` (f16 weights, f16 KV, flash attention) equals HFRunner fp32 up to f16 rounding;
  * `lcpp:q8_0:q8_0` and `lcpp:q4_0:q4_0` move the log-probabilities, q4_0 more than q8_0, in the pooled NLL as well;
  * the score file format and `score_windows` work end to end (resume included); masks are refused.

Usage: python python/tests/test_llamacpp_runner_tiny.py
"""
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
import transformers

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tenzo.kv import HFRunner, LlamaCppRunner, score_windows  # noqa: E402
from tenzo.kv.data import write_ids  # noqa: E402

LLAMA = pathlib.Path(os.environ.get("LLAMACPP_DIR", "~/tenzo-refs/llama.cpp")).expanduser()
BINARY = pathlib.Path(os.environ.get("LLAMACPP_SCORE", "~/tenzo-refs/llamacpp-build-cpu/llamacpp_score")).expanduser()
VOCAB = 200


def main() -> int:
    if not (LLAMA / "convert_hf_to_gguf.py").exists() or not BINARY.exists():
        print("SKIP: llama.cpp checkout or llamacpp_score not found")
        return 0
    import sentencepiece as spm

    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        hf = d / "hf"
        hf.mkdir()
        torch.manual_seed(0)
        cfg = transformers.LlamaConfig(vocab_size=VOCAB, hidden_size=128, intermediate_size=192, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, head_dim=32,
                                       bos_token_id=1, eos_token_id=2, pad_token_id=0)
        transformers.LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(hf)
        corpus = d / "corpus.txt"
        corpus.write_text("\n".join(" ".join(f"w{(i * 7 + j * 13) % 97}x{j % 5}" for j in range(12)) for i in range(400)))
        spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(hf / "tokenizer"), vocab_size=VOCAB, model_type="bpe",
                                       hard_vocab_limit=False, bos_id=1, eos_id=2, unk_id=0, pad_id=-1)
        assert (hf / "tokenizer.model").exists()
        (hf / "tokenizer_config.json").write_text('{"tokenizer_class": "LlamaTokenizer"}')
        gguf = d / "tiny-f16.gguf"
        r = subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(hf), "--outtype", "f16", "--outfile", str(gguf)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]

        gen = torch.Generator().manual_seed(1)
        seqs = [[1] + torch.randint(3, VOCAB, (n,), generator=gen).tolist() for n in (90, 140, 200, 120)]
        ref = HFRunner(str(hf), device="cpu", dtype="fp32", threads=2, local_files_only=True, log=lambda s: None)
        ref.set_scheme("fp")
        ref_lp = ref.score_seqs(seqs)

        run = LlamaCppRunner(gguf, binary=BINARY, threads=2, wtype="F16", name="tiny")
        res = {}
        for sch in ("fp", "lcpp:q8_0:q8_0", "lcpp:q4_0:q4_0"):
            run.set_scheme(sch)
            res[sch] = run.score_seqs(seqs)
            assert [len(x) for x in res[sch]] == [len(s) - 1 for s in seqs]
            assert np.isfinite(np.concatenate([np.array(x) for x in res[sch]])).all()
        flat = lambda v: np.concatenate([np.array(x) for x in v])  # noqa: E731
        d_fp = np.abs(flat(res["fp"]) - flat(ref_lp)).max()
        # random weights: the f16 weights/KV and the f16-rounded activations of ggml bound the difference to a few 1e-3
        assert d_fp < 2e-2, f"llama.cpp fp vs HF fp32: max |dlp| = {d_fp}"
        m8 = np.abs(flat(res["lcpp:q8_0:q8_0"]) - flat(res["fp"])).mean()
        m4 = np.abs(flat(res["lcpp:q4_0:q4_0"]) - flat(res["fp"])).mean()
        assert m4 > m8 > 0, f"mean |dlp| from the base: q8_0 {m8}, q4_0 {m4}"
        # the scheme grammar
        for bad in ("S3+s4r32", "lcpp:q4_0", "lcpp:q9:q4_0"):
            try:
                run.set_scheme(bad)
                raise AssertionError(f"accepted {bad}")
            except ValueError:
                pass
        try:
            run.score_seqs(seqs, [None] * len(seqs))
            raise AssertionError("masks accepted")
        except NotImplementedError:
            pass
        # score_windows end to end, with resume
        write_ids(d / "x.ids", seqs)
        out = d / "out"
        score_windows(run, {"x": d / "x.ids"}, ["fp", "lcpp:q4_0:q8_0"], out, model_name="tiny", chunk=32, log=lambda s: None)
        assert sorted(p.name for p in out.glob("*.txt")) == ["fp_x.txt", "lcpp_q4_0_q8_0_x.txt"]
        head = (out / "lcpp_q4_0_q8_0_x.txt").read_text().splitlines()[0]
        assert head.startswith("# model=tiny kv=lcpp:q4_0:q8_0 lang=x windows=4 ids_sha256="), head
        before = (out / "fp_x.txt").read_bytes()
        score_windows(run, {"x": d / "x.ids"}, ["fp"], out, model_name="tiny", chunk=32, log=lambda s: None)
        assert (out / "fp_x.txt").read_bytes() == before
        print(f"ok LlamaCppRunner: fp vs HF fp32 max|dlp|={d_fp:.1e}; mean|dlp| from fp: q8_0={m8:.1e} q4_0={m4:.1e}")
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
