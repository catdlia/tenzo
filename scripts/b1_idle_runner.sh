#!/bin/bash
# Self-gated idle benchmark runner for B1 (T38).
# Pre-gate: waits until AC power online, 20 consecutive 30s checks with load1 < LOAD_THRESH (10 min),
# and zero forbidden processes (firefox|zen-bin|neko|steam|qemu-system|clion|idea|java).
# During each item (pinned to P-cores cpu 0-3): samples E-cores (cpu4..7) via /proc/stat every 2s.
# Valid iff rc == 0 AND foreign_cpu_mean < FOREIGN_THRESH (0.15) AND no forbidden procs before/after.
# load1_before/after are logged for provenance only. Invalid runs wait for idle again (up to 3 tries/item);
# exhausting 3 tries marks the item failed and advances to the next queue item (final STATUS: done or done_with_failures).
# Never commits or pushes. Resumes cleanly via item_done_<item>.ok markers.
# v2 (2026-11-25, coordinator): while waiting, logs the blocking reason every BLOCK_LOG_SEC; default timeout 168 h;
# probes systemd-inhibit once at start (falls back to idle:sleep, then to no inhibit) and smoke uses the same path;
# after a valid item that ended < 5 min ago the next item needs only CONSEC_NEXT idle checks; forbidden regex is an option.

set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

OUT_DIR="$ROOT/results/2026-11-24-b_B1"
DRY_RUN=0
SMOKE=0
LOAD_THRESH=1.0
FOREIGN_THRESH=0.15
SAMPLE_SEC=2
CONSEC_REQ=20
INTERVAL_SEC=30
TIMEOUT_HOURS=168
CONSEC_NEXT=4
BLOCK_LOG_SEC=900
FORBIDDEN_RE='^(firefox|zen-bin|neko|steam|qemu-system|clion|idea|java)'
INHIBIT_WHAT=""
LAST_VALID_END=0
FAKE_CMD=""
PIN_CPUS="0-3"
FOREIGN_CPUS_REGEX="^cpu[4-7] "
FOREIGN_MODE="ecore"
CGROUP_PATH=""
THERMAL_GATE="none"
EXPECTED_MAX_MHZ="2147"
N_CPUS=4
QUEUE_FILE=""
MAX_ATTEMPTS=3

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; FOREIGN_THRESH=99.0; shift ;;
    --smoke) SMOKE=1; shift ;;
    --out|--out-dir) OUT_DIR="$2"; shift 2 ;;
    --load-threshold) LOAD_THRESH="$2"; shift 2 ;;
    --foreign-threshold) FOREIGN_THRESH="$2"; shift 2 ;;
    --sample-sec) SAMPLE_SEC="$2"; shift 2 ;;
    --during-threshold) shift 2 ;; # legacy compatibility no-op
    --consec) CONSEC_REQ="$2"; shift 2 ;;
    --consec-next) CONSEC_NEXT="$2"; shift 2 ;;
    --block-log-sec) BLOCK_LOG_SEC="$2"; shift 2 ;;
    --forbidden-regex) FORBIDDEN_RE="$2"; shift 2 ;;
    --interval) INTERVAL_SEC="$2"; shift 2 ;;
    --timeout-hours) TIMEOUT_HOURS="$2"; shift 2 ;;
    --fake-cmd) FAKE_CMD="$2"; shift 2 ;;
    --pin-cpus) PIN_CPUS="$2"; shift 2 ;;
    --foreign-mode) FOREIGN_MODE="$2"; shift 2 ;;
    --cgroup-path) CGROUP_PATH="$2"; shift 2 ;;
    --thermal-gate) THERMAL_GATE="$2"; shift 2 ;;
    --expected-max-mhz) EXPECTED_MAX_MHZ="$2"; shift 2 ;;
    --n-cpus) N_CPUS="$2"; shift 2 ;;
    --queue-file) QUEUE_FILE="$2"; shift 2 ;;
    --max-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

case "$OUT_DIR" in
  /*) ;;
  *) OUT_DIR="$ROOT/$OUT_DIR" ;;
esac

mkdir -p "$OUT_DIR"
STATUS_FILE="$OUT_DIR/STATUS"
LOG_FILE="$OUT_DIR/runner.log"
SUMMARY_CSV="$OUT_DIR/b1_summary.csv"
RPI_TELEM_CSV="$OUT_DIR/rpi_telemetry.csv"

if [ ! -f "$SUMMARY_CSV" ]; then
  echo "item,status,attempt,load1_before,load1_after,foreign_cpu_mean,foreign_cpu_max,governor,ac_online,temp_c,out_csv,rc" > "$SUMMARY_CSV"
fi
if [ "$THERMAL_GATE" = "rpi" ] && [ ! -f "$RPI_TELEM_CSV" ]; then
  echo "item,attempt,status,temp_start_c,temp_max_c,freq_min_mhz,freq_expected_mhz,throttled_before,throttled_after,throttled_cur_any,new_sticky_bits,pswpin_delta,pswpout_delta,wall_s,host_busy_s,bench_cpu_s,foreign_cpu,freq_min_all_mhz,loaded_samples" > "$RPI_TELEM_CSV"
fi

ORIG_GOV=""
cleanup_rpi() {
  if [ -n "$ORIG_GOV" ]; then
    log "Restoring governor note: original was $ORIG_GOV"
  fi
}
trap cleanup_rpi EXIT

log() {
  echo "[$(date -Is)] $*" | tee -a "$LOG_FILE"
}

get_ac() {
  local ac="1"
  for f in /sys/class/power_supply/A*/online; do
    [ -r "$f" ] || continue
    if [ "$(cat "$f" 2>/dev/null)" != "1" ]; then
      ac="0"
    fi
  done
  echo "$ac"
}

get_gov() {
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "unknown"
}

get_load1() {
  cut -d' ' -f1 /proc/loadavg
}

get_temp_c() {
  if [ "$THERMAL_GATE" = "rpi" ] && command -v vcgencmd >/dev/null 2>&1; then
    vcgencmd measure_temp 2>/dev/null | sed -E "s/.*temp=([0-9.]+).*/\1/" || echo "0.0"
    return
  fi
  local max_mc=0 z v
  for z in /sys/class/thermal/thermal_zone*/temp; do
    [ -r "$z" ] || continue
    v=$(cat "$z" 2>/dev/null || echo 0)
    if [ "$v" -gt "$max_mc" ] 2>/dev/null; then
      max_mc=$v
    fi
  done
  awk -v m="$max_mc" 'BEGIN { printf "%.1f", m / 1000.0 }'
}

get_throttled_hex() {
  vcgencmd get_throttled 2>/dev/null | cut -d= -f2 || echo "0x0"
}

get_arm_mhz() {
  vcgencmd measure_clock arm 2>/dev/null | awk -F= '{printf "%.2f", $2 / 1000000.0}' || echo "0.00"
}

read_host_busy_ticks() {
  awk '/^cpu / { printf "%.0f\n", $2 + $3 + $4 + $7 + $8 + $9; exit }' /proc/stat
}

read_swap_counts() {
  awk '/^pswpin /{pi=$2} /^pswpout /{po=$2} END { printf "%d %d\n", pi+0, po+0 }' /proc/vmstat
}

read_cgroup_usec() {
  if [ -n "$CGROUP_PATH" ] && [ -r "$CGROUP_PATH/cpu.stat" ]; then
    awk '/^usage_usec /{print $2; exit}' "$CGROUP_PATH/cpu.stat"
  else
    echo 0
  fi
}

wait_rpi_cooldown() {
  if [ "$THERMAL_GATE" != "rpi" ] || [ "$SMOKE" -eq 1 ]; then
    return 0
  fi
  local start_w now_w cur_t
  start_w=$(date +%s)
  while true; do
    cur_t=$(get_temp_c)
    if awk -v t="$cur_t" 'BEGIN { exit !(t <= 55.0) }'; then
      return 0
    fi
    now_w=$(date +%s)
    if [ $((now_w - start_w)) -ge 600 ]; then
      log "thermal pre-wait timeout after 600s (temp=${cur_t}C > 55.0C); starting item"
      return 0
    fi
    log "thermal wait: temp=${cur_t}C > 55.0C; sleeping 15s"
    sleep 15
  done
}

# Print "total_jiffies idle_jiffies" summed over E-cores (cpu4..7) from /proc/stat.
read_ecore_stat() {
  awk -v re="$FOREIGN_CPUS_REGEX" '
    $0 ~ re {
      tot += $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9
      idl += $5 + $6
    }
    END { printf "%.0f %.0f\n", tot, idl }
  ' /proc/stat
}

compute_ecore_util() {
  local prev_t="$1" prev_i="$2" cur_t="$3" cur_i="$4"
  awk -v pt="$prev_t" -v pi="$prev_i" -v ct="$cur_t" -v ci="$cur_i" '
    BEGIN {
      dt = ct - pt
      di = ci - pi
      if (dt <= 0) { printf "0.0000\n" }
      else {
        u = (dt - di) / dt
        if (u < 0) u = 0
        if (u > 1) u = 1
        printf "%.4f\n", u
      }
    }
  '
}

has_forbidden_procs() {
  if [ "$DRY_RUN" -eq 1 ]; then
    return 1
  fi
  ps -eo comm= | grep -qE "$FORBIDDEN_RE"
}

forbidden_procs_list() {
  ps -eo comm= | grep -E "$FORBIDDEN_RE" | sort -u | tr '\n' ',' | sed 's/,$//'
}

# "comm(pid) comm(pid) ..." for the blocking log
forbidden_procs_pids() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "dry-run: not checked"
    return
  fi
  ps -eo pid=,comm= | awk -v re="$FORBIDDEN_RE" '$2 ~ re { printf "%s(%s) ", $2, $1 }' | sed 's/ $//'
}

# Decide once which systemd-inhibit locks this context may take (a user unit is not in a session, and polkit may
# refuse handle-lid-switch there). Sets INHIBIT_WHAT ("" = run without inhibit).
probe_inhibit() {
  INHIBIT_WHAT=""
  if ! command -v systemd-inhibit >/dev/null 2>&1; then
    log "inhibit=none (systemd-inhibit not found)"
    return
  fi
  local w
  for w in "idle:sleep:handle-lid-switch" "idle:sleep"; do
    if systemd-inhibit --what="$w" --why="tenzo B1 probe" true >/dev/null 2>&1; then
      INHIBIT_WHAT="$w"
      log "inhibit=$w"
      return
    fi
  done
  log "inhibit=none (all probes failed; running without inhibit)"
}

# Returns 0 when idle gate met; 1 on timeout (gave_up).
wait_until_idle() {
  if [ "$SMOKE" -eq 1 ]; then
    log "SMOKE mode: skipping wait_until_idle pre-gate"
    return 0
  fi
  local consec=0 req="$CONSEC_REQ" last_block_log=0
  local start_ts now_ts max_wait_sec
  start_ts=$(date +%s)
  if [ "$LAST_VALID_END" -gt 0 ] && [ $((start_ts - LAST_VALID_END)) -lt 300 ]; then
    req="$CONSEC_NEXT"
    log "previous item valid $((start_ts - LAST_VALID_END))s ago: short re-gate ($req checks)"
  fi
  max_wait_sec=$((TIMEOUT_HOURS * 3600))
  echo "waiting $(date -Is)" > "$STATUS_FILE"
  while true; do
    now_ts=$(date +%s)
    if [ $((now_ts - start_ts)) -ge "$max_wait_sec" ]; then
      echo "gave_up $(date -Is) timeout=${TIMEOUT_HOURS}h" > "$STATUS_FILE"
      log "GAVE UP waiting for idle state after ${TIMEOUT_HOURS}h"
      return 1
    fi
    local ac l1 ok_l1=0 ok_proc=0
    ac=$(get_ac)
    l1=$(get_load1)
    if awk -v l="$l1" -v t="$LOAD_THRESH" 'BEGIN { exit !(l < t) }'; then
      ok_l1=1
    fi
    if ! has_forbidden_procs; then
      ok_proc=1
    fi
    if [ "$ac" = "1" ] && [ "$ok_l1" -eq 1 ] && [ "$ok_proc" -eq 1 ]; then
      consec=$((consec + 1))
      log "idle check $consec/$req OK (load1=$l1 < $LOAD_THRESH, ac=$ac)"
      if [ "$consec" -ge "$req" ]; then
        return 0
      fi
    else
      if [ "$consec" -gt 0 ]; then
        log "idle streak reset ($consec -> 0): ac=$ac load1=$l1 ok_proc=$ok_proc"
      fi
      consec=0
      if [ $((now_ts - last_block_log)) -ge "$BLOCK_LOG_SEC" ]; then
        log "blocked: ac=$ac load1=$l1 (need < $LOAD_THRESH) procs=[$(forbidden_procs_pids)]"
        last_block_log=$now_ts
      fi
    fi
    sleep "$INTERVAL_SEC"
  done
}

ANY_FAILED=0

# Return value: 0 = item succeeded (valid) or skipped; 1 = item failed max attempts (continue queue); 2 = idle timeout (gave_up).
run_item() {
  local item="$1"
  local out_csv="$2"
  local cmd_str="$3"
  local done_flag="$OUT_DIR/item_done_${item}.ok"
  local fail_flag="$OUT_DIR/item_failed_${item}.fail"
  if [ -f "$done_flag" ]; then
    log "SKIP $item (already done)"
    return 0
  fi

  local max_attempts="$MAX_ATTEMPTS"
  if [ "$SMOKE" -eq 1 ]; then
    max_attempts=1
  fi

  local attempt=1
  while [ "$attempt" -le "$max_attempts" ]; do
    wait_until_idle || return 2
    wait_rpi_cooldown
    echo "running $item attempt=$attempt $(date -Is)" > "$STATUS_FILE"

    local lb proc_before=0 procs_b_str=""
    lb=$(get_load1)
    if has_forbidden_procs; then
      proc_before=1
      procs_b_str=$(forbidden_procs_list)
    fi
    local gov ac tc
    gov=$(get_gov)
    ac=$(get_ac)
    tc=$(get_temp_c)

    if [ "$FOREIGN_MODE" = "proc" ] || [ "$THERMAL_GATE" = "rpi" ]; then
      mkdir -p "$OUT_DIR/samples"
      local sample_file="$OUT_DIR/samples/${item}_attempt${attempt}.log"
      : > "$sample_file"
      local thr_b pi_b po_b busy_b cg_b t0_ns hz
      thr_b=$(get_throttled_hex)
      read -r pi_b po_b < <(read_swap_counts)
      busy_b=$(read_host_busy_ticks)
      cg_b=$(read_cgroup_usec)
      t0_ns=$(date +%s%N)
      hz=$(getconf CLK_TCK 2>/dev/null || echo 100)

      (
        sleep 1
        while true; do
          local b0 b1 b1b b2 bf_pre bf_post bf_min thr_s tmp_s mhz_s
          b0=$(read_host_busy_ticks)
          sleep 0.2
          b1=$(read_host_busy_ticks)
          thr_s=$(get_throttled_hex)
          tmp_s=$(get_temp_c)
          mhz_s=$(get_arm_mhz)
          b1b=$(read_host_busy_ticks)
          sleep 0.2
          b2=$(read_host_busy_ticks)
          bf_pre=$(awk -v a="$b1" -v b="$b0" -v n="$N_CPUS" -v hz="$hz" 'BEGIN{printf "%.4f", (a-b)/(0.2*n*hz)}')
          bf_post=$(awk -v a="$b2" -v b="$b1b" -v n="$N_CPUS" -v hz="$hz" 'BEGIN{printf "%.4f", (a-b)/(0.2*n*hz)}')
          bf_min=$(awk -v x="$bf_pre" -v y="$bf_post" 'BEGIN{printf "%.4f", (x<y)?x:y}')
          printf "%s %s %s %s %s %s %s\n" "$(date -Is)" "$thr_s" "$tmp_s" "$mhz_s" "$bf_min" "$bf_pre" "$bf_post" >> "$sample_file"
          sleep "$SAMPLE_SEC"
        done
      ) &
      local mon_pid=$!

      log "RUN $item attempt=$attempt pinned=$PIN_CPUS proc_before=$proc_before($procs_b_str) temp=${tc}C thr=$thr_b cmd: $cmd_str"
      local rc=0
      if [ -n "$INHIBIT_WHAT" ]; then
        systemd-inhibit --what="$INHIBIT_WHAT" --why="tenzo B1" taskset -c "$PIN_CPUS" bash -c "$cmd_str" >> "$LOG_FILE" 2>&1 || rc=$?
      else
        taskset -c "$PIN_CPUS" bash -c "$cmd_str" >> "$LOG_FILE" 2>&1 || rc=$?
      fi

      kill "$mon_pid" 2>/dev/null || true
      wait "$mon_pid" 2>/dev/null || true

      local thr_a pi_a po_a busy_a cg_a t1_ns
      t1_ns=$(date +%s%N)
      thr_a=$(get_throttled_hex)
      read -r pi_a po_a < <(read_swap_counts)
      busy_a=$(read_host_busy_ticks)
      cg_a=$(read_cgroup_usec)
      if [ ! -s "$sample_file" ]; then
        local fb_bf
        fb_bf=$(awk -v a="$busy_a" -v b="$busy_b" -v t1="$t1_ns" -v t0="$t0_ns" -v n="$N_CPUS" -v hz="$hz" 'BEGIN{ws=(t1-t0)/1e9; if(ws<=0) ws=1e-6; printf "%.4f", (a-b)/(ws*n*hz)}')
        printf "%s %s %s %s %s\n" "$(date -Is)" "$thr_a" "$(get_temp_c)" "$(get_arm_mhz)" "$fb_bf" >> "$sample_file"
      fi

      local la proc_after=0 procs_a_str=""
      la=$(get_load1)
      if has_forbidden_procs; then
        proc_after=1
        procs_a_str=$(forbidden_procs_list)
      fi

      local eval_res
      eval_res=$(python3 - <<PY
import pathlib
thr_b = int("$thr_b", 16)
thr_a = int("$thr_a", 16)
temps = [float("$tc")]
freqs = []
bfs = []
cur_any = 1 if (thr_b & 0xF) or (thr_a & 0xF) else 0
new_sticky = 1 if ((thr_a & 0xFFFF0000) & ~thr_b) else 0
for line in pathlib.Path("$sample_file").read_text().splitlines():
    parts = line.split()
    if len(parts) < 4:
        continue
    tv = int(parts[1], 16)
    if tv & 0xF:
        cur_any = 1
    if (tv & 0xFFFF0000) & ~thr_b:
        new_sticky = 1
    temps.append(float(parts[2]))
    freqs.append(float(parts[3]))
    bfs.append(float(parts[4]) if len(parts) >= 5 else 1.0)
temp_max = max(temps) if temps else float("$tc")
freq_min_all = min(freqs) if freqs else 0.0
loaded_freqs = [f for f, bf in zip(freqs, bfs) if bf >= 0.20]
loaded_n = len(loaded_freqs)
freq_min = min(loaded_freqs) if loaded_n > 0 else freq_min_all
wall_s = max(1e-6, (int("$t1_ns") - int("$t0_ns")) / 1e9)
host_busy_s = max(0.0, (int("$busy_a") - int("$busy_b")) / float("$hz"))
bench_cpu_s = max(0.0, (int("$cg_a") - int("$cg_b")) / 1e6) if "$CGROUP_PATH" else 0.0
foreign_cpu = max(0.0, (host_busy_s - bench_cpu_s) / (wall_s * float("$N_CPUS")))
dpi = int("$pi_a") - int("$pi_b")
dpo = int("$po_a") - int("$po_b")
exp_mhz = float("$EXPECTED_MAX_MHZ")
ok_thr = (cur_any == 0 and new_sticky == 0)
ok_temp = (temp_max < 80.0)
ok_freq = (freq_min >= 0.97 * exp_mhz)
ok_fcpu = (foreign_cpu < float("$FOREIGN_THRESH"))
ok_swap = (dpi == 0 and dpo == 0)
ok_proc = (int("$proc_before") == 0 and int("$proc_after") == 0)
ok_rc = (int("$rc") == 0)
if "$DRY_RUN" == "1":
    ok_thr = ok_temp = ok_freq = ok_fcpu = ok_swap = ok_proc = True
if ok_rc and ok_thr and ok_temp and ok_freq and ok_fcpu and ok_swap and ok_proc:
    st = "valid"
elif not ok_thr:
    st = "invalid_throttled"
elif not ok_temp:
    st = "invalid_temp"
elif not ok_freq:
    st = "invalid_freq"
elif not ok_swap:
    st = "invalid_swap"
elif not ok_proc:
    st = "invalid_proc"
elif not ok_fcpu:
    st = "invalid_foreign_cpu"
else:
    st = "failed"
print(f"{st}|{temp_max:.1f}|{freq_min:.2f}|{cur_any}|{new_sticky}|{dpi}|{dpo}|{wall_s:.2f}|{host_busy_s:.3f}|{bench_cpu_s:.3f}|{foreign_cpu:.4f}|{freq_min_all:.2f}|{loaded_n}")
PY
)
      IFS='|' read -r st temp_max freq_min cur_any new_sticky dpi dpo wall_s host_busy_s bench_cpu_s fmean freq_min_all loaded_n <<< "$eval_res"
      local fmax="$fmean"
      echo "$item,$attempt,$st,$tc,$temp_max,$freq_min,$EXPECTED_MAX_MHZ,$thr_b,$thr_a,$cur_any,$new_sticky,$dpi,$dpo,$wall_s,$host_busy_s,$bench_cpu_s,$fmean,$freq_min_all,$loaded_n" >> "$RPI_TELEM_CSV"
      if [ "$st" = "valid" ]; then
        echo "$item,valid,$attempt,$lb,$la,$fmean,$fmax,$gov,$ac,$temp_max,$out_csv,$rc" >> "$SUMMARY_CSV"
        touch "$done_flag"
        LAST_VALID_END=$(date +%s)
        log "OK $item attempt=$attempt temp=${tc}->${temp_max}C freq_min=${freq_min}MHz thr=${thr_b}->${thr_a} foreign_cpu=$fmean swap=${dpi}/${dpo}"
        return 0
      else
        echo "$item,$st,$attempt,$lb,$la,$fmean,$fmax,$gov,$ac,$temp_max,$out_csv,$rc" >> "$SUMMARY_CSV"
        log "RETRY $item attempt=$attempt status=$st rc=$rc temp=${tc}->${temp_max}C freq_min=${freq_min}MHz thr=${thr_b}->${thr_a} foreign_cpu=$fmean swap=${dpi}/${dpo} proc=${proc_before}/${proc_after}"
        attempt=$((attempt + 1))
        continue
      fi
    fi

    local util_file="$OUT_DIR/.fcpu_${item}_${attempt}"
    : > "$util_file"
    read -r prev_t prev_i < <(read_ecore_stat)

    # Background 2s E-core (/proc/stat cpu4..7) foreign CPU sampler
    (
      pt="$prev_t"; pi="$prev_i"
      while true; do
        sleep "$SAMPLE_SEC"
        read -r ct ci < <(read_ecore_stat)
        u=$(compute_ecore_util "$pt" "$pi" "$ct" "$ci")
        echo "$u" >> "$util_file"
        pt="$ct"; pi="$ci"
        echo "[monitor $item#$attempt $(date -Is)] foreign_cpu=$u load1=$(get_load1) temp_c=$(get_temp_c)" >> "$LOG_FILE"
      done
    ) &
    local mon_pid=$!

    log "RUN $item attempt=$attempt pinned=$PIN_CPUS proc_before=$proc_before($procs_b_str) cmd: $cmd_str"
    local rc=0
    if [ -n "$INHIBIT_WHAT" ]; then
      systemd-inhibit --what="$INHIBIT_WHAT" --why="tenzo B1" taskset -c "$PIN_CPUS" bash -c "$cmd_str" >> "$LOG_FILE" 2>&1 || rc=$?
    else
      taskset -c "$PIN_CPUS" bash -c "$cmd_str" >> "$LOG_FILE" 2>&1 || rc=$?
    fi

    kill "$mon_pid" 2>/dev/null || true
    wait "$mon_pid" 2>/dev/null || true

    # Fallback single sample across whole command if run took < SAMPLE_SEC
    if [ ! -s "$util_file" ]; then
      read -r end_t end_i < <(read_ecore_stat)
      compute_ecore_util "$prev_t" "$prev_i" "$end_t" "$end_i" >> "$util_file"
    fi

    local f_stats fmean fmax
    f_stats=$(awk '
      BEGIN { sum=0; n=0; mx=0 }
      { v=$1+0; sum+=v; n++; if (v>mx) mx=v }
      END { if (n==0) printf "0.0000 0.0000\n"; else printf "%.4f %.4f\n", sum/n, mx }
    ' "$util_file")
    rm -f "$util_file"
    fmean="${f_stats%% *}"
    fmax="${f_stats##* }"

    local la proc_after=0 procs_a_str=""
    la=$(get_load1)
    if has_forbidden_procs; then
      proc_after=1
      procs_a_str=$(forbidden_procs_list)
    fi

    local ok_fcpu=0
    if awk -v m="$fmean" -v t="$FOREIGN_THRESH" 'BEGIN { exit !(m < t) }'; then
      ok_fcpu=1
    fi

    if [ "$rc" -eq 0 ] && [ "$ok_fcpu" -eq 1 ] && [ "$proc_before" -eq 0 ] && [ "$proc_after" -eq 0 ]; then
      echo "$item,valid,$attempt,$lb,$la,$fmean,$fmax,$gov,$ac,$tc,$out_csv,$rc" >> "$SUMMARY_CSV"
      touch "$done_flag"
      LAST_VALID_END=$(date +%s)
      log "OK $item attempt=$attempt foreign_cpu_mean=$fmean foreign_cpu_max=$fmax load1=$lb->$la temp=${tc}C"
      return 0
    else
      local st="failed"
      if [ "$ok_fcpu" -eq 0 ]; then
        st="invalid_foreign_cpu"
      elif [ "$proc_before" -ne 0 ] || [ "$proc_after" -ne 0 ]; then
        st="invalid_proc"
      fi
      echo "$item,$st,$attempt,$lb,$la,$fmean,$fmax,$gov,$ac,$tc,$out_csv,$rc" >> "$SUMMARY_CSV"
      log "RETRY $item attempt=$attempt status=$st rc=$rc foreign_cpu_mean=$fmean (max=$fmax, thresh=$FOREIGN_THRESH) proc_b=$proc_before($procs_b_str) proc_a=$proc_after($procs_a_str) load1=$lb->$la"
      attempt=$((attempt + 1))
    fi
  done

  log "FAILED $item after $max_attempts attempts; continuing queue"
  touch "$fail_flag"
  ANY_FAILED=1
  return 1
}

log "=== B1 runner starting (dry_run=$DRY_RUN smoke=$SMOKE pin=$PIN_CPUS foreign_thresh=$FOREIGN_THRESH sample=${SAMPLE_SEC}s load_thresh=$LOAD_THRESH consec=$CONSEC_REQ consec_next=$CONSEC_NEXT interval=${INTERVAL_SEC}s timeout=${TIMEOUT_HOURS}h block_log=${BLOCK_LOG_SEC}s forbidden=$FORBIDDEN_RE) ==="
if [ "$DRY_RUN" -eq 0 ]; then
  probe_inhibit
fi

if [ "$DRY_RUN" -eq 1 ]; then
  FAKE="${FAKE_CMD:-echo DRY_RUN_BENCH_OK; sleep 2}"
  run_item "dryrun_item" "$OUT_DIR/dryrun.csv" "$FAKE"
  rc=$?
  echo "done $(date -Is) dry_run=1 rc=$rc" > "$STATUS_FILE"
  exit "$rc"
fi

if [ "$SMOKE" -eq 1 ]; then
  if [ -n "$FAKE_CMD" ]; then
    run_item "smoke_rpi_telemetry" "$OUT_DIR/smoke.csv" "$FAKE_CMD"
  else
    run_item "smoke_ab_gemv_pp16_tg16" "$OUT_DIR/smoke_ab_gemv.csv" "scripts/ab_gemv_speed.sh '$OUT_DIR/smoke_ab_gemv.csv' 1 int8_fused 16 16"
  fi
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "done $(date -Is) smoke=1 valid=1" > "$STATUS_FILE"
  else
    echo "done_with_failures $(date -Is) smoke=1 valid=0" > "$STATUS_FILE"
  fi
  exit 0
fi

if [ -n "$QUEUE_FILE" ]; then
  if [ ! -r "$QUEUE_FILE" ]; then
    log "ERROR: queue file not readable: $QUEUE_FILE"
    exit 2
  fi
  # shellcheck disable=SC1090
  source "$QUEUE_FILE"
else
  # Real B1 benchmark queue (all runs confined to P-cores 0-3)
  run_item "ab_gemv_pp128"   "$OUT_DIR/ab_gemv_pp128.csv"   "scripts/ab_gemv_speed.sh '$OUT_DIR/ab_gemv_pp128.csv' 5 int8_fused 128 128"
  [ $? -eq 2 ] && exit 1
  run_item "ab_gemv_pp512"   "$OUT_DIR/ab_gemv_pp512.csv"   "scripts/ab_gemv_speed.sh '$OUT_DIR/ab_gemv_pp512.csv' 5 int8_fused 512 128"
  [ $? -eq 2 ] && exit 1
  run_item "e2e_fair_v3"     "$OUT_DIR/e2e_fair_v3.csv"     "python3 scripts/run_e2e_fair.py --out '$OUT_DIR/e2e_fair_v3.csv' --reps 5 --gen 128 --prompts 16,128,512 --tenzo-kv fp32,int8_fused --model models/bitnet-1.58b-v2 --llama-ctk f16,q8_0 --bench /home/illia/tenzo-refs/BitNet/build/bin/llama-bench --bench-in-container"
  [ $? -eq 2 ] && exit 1
  run_item "ab_prefill_pp128" "$OUT_DIR/ab_prefill_pp128.csv" "scripts/ab_prefill_speed.sh '$OUT_DIR/ab_prefill_pp128.csv' 5 int8_fused 128 32"
  [ $? -eq 2 ] && exit 1
  run_item "ab_prefill_pp512" "$OUT_DIR/ab_prefill_pp512.csv" "scripts/ab_prefill_speed.sh '$OUT_DIR/ab_prefill_pp512.csv' 5 int8_fused 512 32"
  [ $? -eq 2 ] && exit 1
  run_item "decode_kv_modes" "$OUT_DIR/decode_kv_modes.csv" "scripts/bench_decode_modes.sh '$OUT_DIR/decode_kv_modes.csv' 3"
  [ $? -eq 2 ] && exit 1
fi

if [ "$ANY_FAILED" -eq 1 ]; then
  echo "done_with_failures $(date -Is)" > "$STATUS_FILE"
  log "=== B1 runner COMPLETE (with failures) ==="
else
  echo "done $(date -Is)" > "$STATUS_FILE"
  log "=== B1 runner COMPLETE ==="
fi
exit 0
