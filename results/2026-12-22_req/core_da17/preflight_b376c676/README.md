# D-A17 preflight of the start gates, code b376c676 (core 46-50), Colab L4, 30.12

A diagnostic, not a run: no translations, no threshold changed. Prefill KL column: signed mean_ours / mean_bits_measure - 1 on the gate's
single 64-token sequence (the few-shot header), threshold 5 %. `preflight.json` has every number; `diag_prefill_kl_llama2_16` in it is the
spread of that gate over 16 dev prompts (core 47, 48). Stopped unfinished on 30.12 12:11 by core 51 (the gate changes to a pooled one):
bielik-7b batch gate and all of leolm-7b were never run (no card from 05:11 on; the first L4 session was lost at ~04:57).

| model | fp prefill | prefill KL u16 | prefill KL u8 | no double quant | fp parity | batch gate (harm u16/u8) |
|---|---|---|---|---|---|---|
| gemma-3-4b-pt | ok | ok +0.0090 | ok +0.0148 | ok | ok | ok B=32 1.013/1.034 (copied from 99907ecc) |
| llama-2-7b | ok | ok -0.0039 | **RED** +0.0952 | ok | ok | ok B=6 1.230/1.009 (copied from 99907ecc) |
| mamaylm-4b | ok | ok -0.0322 | ok +0.0231 | ok | ok | ok B=32 1.068/0.935 |
| bggpt-4b | ok | **RED** -0.0673 | **RED** -0.0766 | ok | ok | ok B=32 1.114/1.113 |
| qra-7b | ok | ok -0.0264 | ok -0.0455 | ok | ok | ok B=6 0.923/1.045 |
| leolm-llama2-7b | ok | **RED** +0.1295 | **RED** +0.0525 | ok | ok | ok B=6 1.053/0.945 |
| mistral-7b | ok | ok -0.0021 | ok -0.0063 | ok | ok | ok B=12 1.004/1.033 |
| bielik-7b | ok | **RED** +0.1634 | ok +0.0451 | ok | ok | not run |
