# D-A20 Kaggle dry-run (26.12.2026)

Template `notebooks/kaggle_da20.py` now downloads the pinned model before running commands:
if `CONFIG["repo"]`/`CONFIG["revision"]` are present, it imports `huggingface_hub.snapshot_download`
(installing `huggingface_hub` if needed) and downloads to `/tmp/model` with
`allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.jinja"]`. All four job configs use
`--model-dir /tmp/model`; repo/revision are pinned:
- llama-3.1-8b: unsloth/Meta-Llama-3.1-8B @ e9a141a2091ea561b96483212645a2a05e6f99fc
- pllum-8b: CYFRAGOVPL/Llama-PLLuM-8B-base @ 5f6d2690f0011813f7b5ac445057dac0fb13fcfc
- krikri-8b: ilsp/Llama-Krikri-8B-Base @ 0383614fccad6679644b03319b3841d927a0db3f

Dry-run (nothing pushed; `--no-push` only writes generated kernel files to /tmp):

```
$ python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da20_probe_krikri.json --dir /tmp/opencode/kaggle_dry/bits_da20_probe_krikri --no-push
kernel catdlia/tenzo-da20-probe-krikri commit c3abde3c05a7ae71192a71492d7a996ab1699cf8 jobs []

exit: 0
generated file: True marker_replaced: True repo_in_config: True rev_in_config: True tmp_model_in_commands: True

$ python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da20_llama31.json --dir /tmp/opencode/kaggle_dry/bits_da20_llama31 --no-push
kernel catdlia/tenzo-da20-llama31 commit c3abde3c05a7ae71192a71492d7a996ab1699cf8 jobs []

exit: 0
generated file: True marker_replaced: True repo_in_config: True rev_in_config: True tmp_model_in_commands: True

$ python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da20_pllum.json --dir /tmp/opencode/kaggle_dry/bits_da20_pllum --no-push
kernel catdlia/tenzo-da20-pllum commit c3abde3c05a7ae71192a71492d7a996ab1699cf8 jobs []

exit: 0
generated file: True marker_replaced: True repo_in_config: True rev_in_config: True tmp_model_in_commands: True

$ python3 scripts/kaggle_push.py notebooks/kaggle_jobs/bits_da20_krikri.json --dir /tmp/opencode/kaggle_dry/bits_da20_krikri --no-push
kernel catdlia/tenzo-da20-krikri commit c3abde3c05a7ae71192a71492d7a996ab1699cf8 jobs []

exit: 0
generated file: True marker_replaced: True repo_in_config: True rev_in_config: True tmp_model_in_commands: True

```

`scripts/bits_da20.py selftest`: selftest RESULT: PASS (16/16 checks)
