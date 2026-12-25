# D-A21 code and French windows (26.12)

- French windows in commit 395c2a39: `make_french_ids.py`; NTREX fra_Latn 32 windows (same rows/bounds as
  English, 9743 tokens, sha256 92d7d0a6...), WMT24++ en-fr_FR at revision fd7405c0 (32 windows, 10460
  tokens, sha256 9bd2e87b...); window hashes and source hash in `ids_meta.json`. Full qwen_nobos group for
  8 WMT languages + fra was added (new group; existing groups untouched).
- Tokenizer parity: `tokenizer_parity.json` verifies the three Qwen3 tokenizers (Base @49e3418f sha c038...
  and DE/FR @a53d601e/fe14e4e5 sha aeb133...) re-encode the committed qwen_nobos ids byte for byte on all
  18 files (9 NTREX + 9 WMT24++).
- `scripts/bits_da21.py`: measure (legacy32, cache u8..u64, qwen_nobos, default rows 3, optional split),
  memory-probe on the longest qwen_nobos WMT window, check-ids, verdict, selftest.
- Verdict gates first: exact three model dirs, regime legacy32, ids_group qwen_nobos, eager <1e-3, same
  hardware, 32 windows, KL monotone/finite, identical tokens n in every window/language across all three
  models, committed ids sha256, and the **cross NLL gate** on WMT24++:
  NLL(DE,deu) < NLL(FR,deu) and NLL(FR,fra) < NLL(DE,fra); ratios to base printed descriptively.
  No numbers are returned if a gate fails.
- Rule (PLAN §24/agy): not repeated first if hi(mean per_token) < 0.12; repeated if lo(deu per_token)>0 and
  lo(fra per_token)>0; otherwise undetermined. Beside: same_text, placebo max over unordered pairs of the
  six untaught non-English languages, against-base descriptive, no-anchor 0.5 log2 KL at u16.
- Label: `CoT-SFT, ~10B tokens`, separate from CPT pairs.
