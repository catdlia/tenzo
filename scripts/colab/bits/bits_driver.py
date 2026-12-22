#!/usr/bin/env python3
"""Driver for the BITS queues on the Colab VM (results/2026-12-22_bits/COLAB_JOB.md of origin/claude/2026-12-22-bits).
The experiment script scripts/bits_measure.py is NOT touched; this file only runs the coordinator's own command
sequences as one detached bash process and marks each model when its part of the queue finishes, so the agent can poll
with poll_bits.py and stop between models if the unit budget demands it. bits_measure.py itself skips completed pairs
(recovery of COLAB_JOB.md section 3), so a stopped driver is resumed by running the same queue file again.

    colab exec -s c5b --timeout 100 --env QUEUE=<name> -f bits_driver.py

Queue files (bash, one coordinator command per line, kept in /content/queues/<name>.sh by the agent):
  q2a  section 8 item 1: tur,ell for gemma-2-9b-it, mamaylm-9b, bggpt-9b and bul,tur,ell for llama-3.1-8b (checkout 7639d9c)
  q2b  section 8 item 2: pllum-8b, krikri-8b, granite-3.3-8b, mistral-7b, bielik-7b, leolm-7b, meltemi-7b (all 8 languages)
  q1a  section 3 first loop: gemma-2-9b-it, mamaylm-9b, bggpt-9b (flores, rotations; checkout b792594)
  q1b  section 3 second loop: llama-3.1-8b, eurollm-9b-it, qwen3-8b, gemma-3-12b-pt, qwen3-14b
The driver prints the queue before starting, echoes every command into /content/bits_run.log and writes
/content/bits_markers/<queue>.done (exit code) when the whole queue file has been executed.
"""
import os
import subprocess
import sys
import time

QUEUE = os.environ.get("QUEUE", "")
QF = f"/content/queues/{QUEUE}.sh"
LOG = "/content/bits_run.log"
MARK = f"/content/bits_markers/{QUEUE}"

if not QUEUE or not os.path.exists(QF):
    raise SystemExit(f"QUEUE={QUEUE!r}: no such queue file {QF}")

os.makedirs("/content/bits_markers", exist_ok=True)
body = open(QF).read()
print(f"queue {QUEUE}: {len(body.splitlines())} lines", flush=True)
with open(LOG, "a") as f:
    f.write(f"\n=== queue {QUEUE} start {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n")
    f.write(body)
    f.flush()
    p = subprocess.Popen(["bash", QF], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
with open(f"{MARK}.pid", "w") as f:
    f.write(str(p.pid))
print(f"driver detached: bash pid {p.pid}, log {LOG}, markers {MARK}", flush=True)
