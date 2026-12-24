# The empty-directory check of docs/KV_PLAN.md, Qwen3-0.6B-Base, CPU Kaggle

Kernel `catdlia/tenzo-fix-tool`, version 2, commit `7e05dd27` (the checked-out code is `c59ba630` plus handoff notes).
Status COMPLETE after 18609 s; the tool part alone 17855 s (`tool_s`, `elapsed_s` in `result.json`).

- `result.json`: `order` (FORECAST before PLAN before CHECK), `eurollm_line_as_in_readme`, `server_used_the_plan` all `true`; the completion of "The capital of France is" was " Paris. The capital of Germany is Berlin".
- `tool.txt`: the README command on en/uk/tr texts decoded from `results/2026-12-22_bits/ids/ntrex_qwen_nobos_*.ids`; FORECAST 86 % less KL than uniform q5_0, PLAN 5.50 bits per element, 308 MiB at 8192 cells, CHECK better in 4 of 4 windows per language.
- `server.log`: llama.cpp 1.2.0 (`7b923e60`) + `engine/kv_plan.patch`; `llama_kv_plan_load: per-layer cache types from plan_dir/llama.plan (28 layers)`, `size = 308.00 MiB (8192 cells, 28 layers, 4/1 seqs), K (plan): 178.00 MiB, V (plan): 130.00 MiB`, listening on `127.0.0.1:9931`.
- `sens_llamacpp.csv`: the 16 measured calibration windows of the run; `llama.plan`, `plan.json`, `eurollm.txt`: the files and outputs of the run.

Run 1 (commit `d36c14e5`, 23.12 20:44 - 24.12 01:59) ended ERROR: the tool part passed with the same numbers, the engine check polled port 8080 while llama.cpp 1.2.0 listens on 9931 by default (#30159), and the "logs: reduce" change (#23021) hides the library's info logs - including the plan line - at the default verbosity. Both were reproduced on a local build of the same commit with the patch and fixed in `c59ba630`: `-lv 4` in the README and the tool's RUN line, and the port is read from the "listening on" line of the server log. Run 2 is the first complete pass.
