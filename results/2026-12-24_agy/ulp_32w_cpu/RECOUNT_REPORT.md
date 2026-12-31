# Blind Independent 32-Window ULP Perturbation Recount (Qra-1b & OLMo-2-1B)

Descriptive recount only — **no threshold and no verdict**.

## Method
- Implementation: pure Python standard library (`recount_ulp32_cpu.py`), zero imports from `ds`, `core`, or `scripts/bits_*`.
- Blindness: performed without reading `PLAN.md` entries after `2026-12-31 19:45` or `results/2026-12-22_support/ulp_32w_cpu/`.
- Corpus / scheme: `ntrex`, `u16`, windows `0..31`, variants `orig` and `step_alt_s0..s4`, reference language `eng`, target languages `ukr, deu, pol, ces, bul, tur, ell` (`7 × 5 = 35` `(lang, seed)` pairs; `7 × 5 × 32 = 1120` `(lang, seed, window)` triples per model).
- Formulas:
  - `KL(lang, v) = sum(kl_sum) / sum(n)` (identical for `Delta` to raw `kl_sum` because `N_eng / N_lang` cancels; numerically checked `< 1e-13`).
  - `delta(lang, v) = 0.5 * log2(KL(lang, v) / KL(eng, v))`.
  - `Delta = delta(perturbed) - delta(orig)`.
  - Individual-window median is explicitly `median(|Delta|)`, not `|median(Delta)|`.

## Input Checksums
- `qra-1b` (`OPI-PG/Qra-1b`, commit `e2c5f99cc8207336f1b7eb25b94aba30c54643c6`): `qra-1b/raw/ulp_windows/qra-1b/ntrex/windows_ulp.csv` sha256=`c96a397ca555fa534968b71398f33924440c129b4ad6e1d33da721f2af9cfd3b` (inv_sum=`2.22e-16`, inv_win=`4.44e-16`)
- `olmo-2-1b` (`allenai/OLMo-2-0425-1B`, commit `87f53c96242b026f6875a1b454a07cd48bce7a7a`): `olmo-2-1b/raw/ulp_windows/olmo-2-1b/ntrex/windows_ulp.csv` sha256=`b945974d2a2e3253611a66a8a2c3a4405fc1b725f00ca57569d815fe5d6e70ab` (inv_sum=`2.22e-16`, inv_win=`4.44e-16`)

## Headline Summary (bits)

| Model | `sum_32w` max `|Delta|` (argmax) | `window_0` max `|Delta|` (argmax) | 1120 windows median `|Delta|` | 1120 windows max `|Delta|` (argmax) | 32 window-maxes median |
|---|---|---|---|---|---|
| `qra-1b` | 0.042291 (`deu`, s2, Δ=-0.042291) | 0.137257 (`deu`, s2, Δ=-0.137257) | 0.035687 | 0.271148 (`deu`, s1, w15, Δ=-0.271148) | 0.122035 |
| `olmo-2-1b` | 0.051918 (`ukr`, s1, Δ=+0.051918) | 0.084205 (`deu`, s1, Δ=-0.084205) | 0.040371 | 0.274741 (`ces`, s2, w15, Δ=+0.274741) | 0.109394 |

## Per-Language Breakdown: `qra-1b`

| Lang | `sum_32w` max `|Delta|` (seed) | `window_0` max `|Delta|` (seed) | 160 windows median `|Delta|` | 160 windows max `|Delta|` (seed, window) |
|---|---|---|---|---|
| `ukr` | 0.030651 (s2, Δ=-0.030651) | 0.098986 (s2, Δ=-0.098986) | 0.034487 | 0.166862 (s2, w26, Δ=-0.166862) |
| `deu` | 0.042291 (s2, Δ=-0.042291) | 0.137257 (s2, Δ=-0.137257) | 0.035597 | 0.271148 (s1, w15, Δ=-0.271148) |
| `pol` | 0.023251 (s2, Δ=-0.023251) | 0.093326 (s4, Δ=+0.093326) | 0.038352 | 0.151761 (s2, w21, Δ=+0.151761) |
| `ces` | 0.039876 (s2, Δ=-0.039876) | 0.085476 (s1, Δ=-0.085476) | 0.035220 | 0.215155 (s3, w29, Δ=-0.215155) |
| `bul` | 0.030130 (s2, Δ=-0.030130) | 0.110722 (s2, Δ=-0.110722) | 0.032923 | 0.172338 (s2, w2, Δ=-0.172338) |
| `tur` | 0.032915 (s2, Δ=-0.032915) | 0.113413 (s2, Δ=-0.113413) | 0.037803 | 0.203255 (s2, w26, Δ=-0.203255) |
| `ell` | 0.033771 (s2, Δ=-0.033771) | 0.090709 (s2, Δ=-0.090709) | 0.034947 | 0.197425 (s2, w26, Δ=-0.197425) |

## Per-Language Breakdown: `olmo-2-1b`

| Lang | `sum_32w` max `|Delta|` (seed) | `window_0` max `|Delta|` (seed) | 160 windows median `|Delta|` | 160 windows max `|Delta|` (seed, window) |
|---|---|---|---|---|
| `ukr` | 0.051918 (s1, Δ=+0.051918) | 0.027452 (s4, Δ=+0.027452) | 0.046634 | 0.252228 (s2, w15, Δ=+0.252228) |
| `deu` | 0.042567 (s1, Δ=+0.042567) | 0.084205 (s1, Δ=-0.084205) | 0.038322 | 0.239978 (s2, w15, Δ=+0.239978) |
| `pol` | 0.047009 (s1, Δ=+0.047009) | 0.069459 (s3, Δ=-0.069459) | 0.036682 | 0.233616 (s2, w15, Δ=+0.233616) |
| `ces` | 0.045277 (s2, Δ=+0.045277) | 0.056810 (s4, Δ=+0.056810) | 0.039060 | 0.274741 (s2, w15, Δ=+0.274741) |
| `bul` | 0.045884 (s1, Δ=+0.045884) | 0.065901 (s2, Δ=+0.065901) | 0.042340 | 0.268730 (s2, w15, Δ=+0.268730) |
| `tur` | 0.040703 (s1, Δ=+0.040703) | 0.051500 (s4, Δ=+0.051500) | 0.035448 | 0.250634 (s2, w15, Δ=+0.250634) |
| `ell` | 0.047362 (s2, Δ=+0.047362) | 0.028484 (s3, Δ=-0.028484) | 0.043608 | 0.263758 (s2, w15, Δ=+0.263758) |
