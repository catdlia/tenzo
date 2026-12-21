#!/bin/bash
# What is inside the compiler-built objects: size, opcode classes, stack spills, external symbols. Run in the container.
# Usage: scripts/kernel_objects.sh <out.csv>
set -eu
OUT=${1:?csv}; D=/app/cmake-build-debug/kernels
OD=$(command -v llvm-objdump-21 || command -v llvm-objdump)
echo "kernel,target,format,text_bytes,instructions,vec_mul_8bit_smull,smlal_family,sdot_udot,sve_regs,maddubs,maddwd,vpdpbusd,vec_stack_store,vec_stack_load,undefined_symbols" > "$OUT"
for k in gemv_i2s gemv_i8; do for t in avx2 avxvnni avx2_widen neon dotprod; do
  o=$D/${k}_$t.o; a=$(mktemp); "$OD" -d --no-show-raw-insn "$o" > "$a"
  c() { grep -cE "$1" "$a" || true; }
  echo "$k,$t,$("$OD" -f "$o" | sed -n 's/.*file format //p'),$("$OD" -h "$o" | awk '$2==".text"{print "0x"$3}' | xargs printf "%d"),$(c '^ +[0-9a-f]+:'),$(c '\ssmull2?\s'),$(c '\s(smlal2?|smlsl2?)\s'),$(c '\s[su]dot\s'),$(c '\sz[0-9]+\.|\sptrue'),$(c 'vpmaddubsw'),$(c 'vpmaddwd'),$(c 'vpdpbusd'),$(c 'vmov[a-z0-9]+\s+%[xy]mm[0-9]+, .*\(%r[sb]p|\sst[pr]\s+q[0-9].*\[(sp|x29)'),$(c 'vmov[a-z0-9]+\s+-?(0x[0-9a-f]+)?\(%r[sb]p.*%[xy]mm|\sld[pr]\s+q[0-9].*\[(sp|x29)'),$(${OD/objdump/nm} -u "$o" | wc -l)" >> "$OUT"
  rm "$a"
done; done
cat "$OUT"
