# Queue for scripts/b1_idle_runner.sh (sourced): speed of the compiler-built GEMV on an idle laptop.
#   MODELS=<dir with bitnet-1.58b-v2> scripts/b1_idle_runner.sh --out results/2026-12-22_core/speed --queue-file scripts/core_speed_queue.sh
: "${MODELS:?directory with bitnet-1.58b-v2}"
dk() { echo "docker run --rm --init --memory 5g --memory-swap 5g --cpuset-cpus $1 -e OMP_PLACES=cores -e OMP_PROC_BIND=spread $3 -v '$ROOT:/app' -v '$MODELS:/models:ro' -w /app tenzo-dev:latest $2"; }
R=/app/${OUT_DIR#"$ROOT"/}
run_item kernel_bench "$OUT_DIR/kernel_bench.csv" "$(dk 0 "cmake-build-debug/gemv_i2s_check bench $R/kernel_bench.csv 40")"
[ $? -eq 2 ] && exit 1
run_item e2e_kernels "$OUT_DIR/e2e_kernels.csv" "$(dk 0-3 "scripts/ab_kernels_speed.sh $R/e2e_kernels.csv 4")"
[ $? -eq 2 ] && exit 1
for i in 1 2 3; do
  run_item "profile_$i" "$OUT_DIR/profile_$i.log" "$(dk 0-3 "cmake-build-debug/tenzo-inference -m /models/bitnet-1.58b-v2 --kv-quant int8_fused -c 1024 --ids-file results/2026-11-18_overnight/e2e_ids.txt --bench-pp 128 --bench-tg 128" "-e TENZO_KPROF=1") > '$OUT_DIR/profile_$i.log'"
  [ $? -eq 2 ] && exit 1
done
