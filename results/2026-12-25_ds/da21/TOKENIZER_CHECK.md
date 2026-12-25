# D-A21: byte-identical tokenizer ids for Base / DE / FR (all 18 files)

Checked on CPU from pinned Hugging Face revisions, without committing raw text:

| model | revision | tokenizer.json sha256 |
|---|---|---|
| Qwen/Qwen3-8B-Base | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| lightonai/Qwen3-8B-DE | `fe14e4e54a5ad6dafbbbaed05b8ec4418097af6f` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| lightonai/Qwen3-8B-FR | `a53d601e18842b62bd43b3718cf3900ba2d7bbf6` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |

For each of the 18 committed qwen_nobos files (9 NTREX in `results/2026-12-22_bits/ids/` and 9 WMT24++
in `results/2026-12-22_support/wmt24pp/ids/`), every line's ids were decoded with the Base tokenizer and
re-encoded with the DE and FR tokenizers. Both re-encodings matched the committed `.ids` file byte for byte.
`tokenizer_parity.json` contains `all_same: true`, tokenizer hashes and sha256 of all 18 files.
