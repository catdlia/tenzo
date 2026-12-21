#!/bin/bash
# aarch64 kernels under qemu: exact comparison with the scalar definition and the hand kernels (simd_arm_compat.h).
# Needs: `ninja tenzo-kernels` done (cross-compiled objects) and a docker-container buildx builder (it bundles qemu; nothing is
# registered on the host). Usage: scripts/arm64_kernel_test.sh <out_dir>
set -eu
cd "$(dirname "$0")/.."
OUT=${1:?out dir}; mkdir -p "$OUT"; CTX=$(mktemp -d); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/ctx" "$CTX/empty"; cp -r src "$CTX/ctx/src"; mkdir "$CTX/ctx/kernels"; cp cmake-build-debug/kernels/gemv_{i2s,i8}_{neon,dotprod}.o "$CTX/ctx/kernels/"
cp docker/Dockerfile.arm64-bench "$CTX/empty/Dockerfile"
# both Dockerfiles in one build: the bench image is an extra named context, so its layers are cached between runs
docker buildx build --platform linux/arm64 "$CTX/empty" -o "type=oci,dest=$CTX/base.tar" --progress plain > "$OUT/base_build.log" 2>&1
mkdir "$CTX/base"; tar -xf "$CTX/base.tar" -C "$CTX/base"
for cpu in cortex-a72 cortex-a76; do
  docker buildx build --platform linux/arm64 --build-context "tenzo-arm64-bench=oci-layout://$CTX/base" --build-arg CPU=$cpu \
    -f docker/Dockerfile.arm64-kernel-test "$CTX/ctx" -o "type=local,dest=$OUT" --progress plain > "$OUT/build_$cpu.log" 2>&1
  cat "$OUT/test_$cpu.txt"
done
