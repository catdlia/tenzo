cd /app; D=results/2026-12-22_core/probe
for f in bitlinear_elut matmul_q8 rmsnorm; do for t in "x86_64-linux-gnu haswell +avx2 x86" "aarch64-linux-gnu cortex-a72 +neon a72"; do set -- $t
cmake-build-debug/tenzo-kernelc probe $D/$f.mlir linalg $1 $2 $3 /tmp/$f.$4.s >/dev/null 2>&1
if [ $4 = x86 ]; then ps=$(grep -cE 'v(fmadd|mul|add)[a-z0-9]*ps' /tmp/$f.$4.s); ss=$(grep -cE 'v(fmadd|mul|add)[a-z0-9]*ss' /tmp/$f.$4.s); g=$(grep -cE 'gather|insertps' /tmp/$f.$4.s); else ps=$(grep -cE '(fmla|fmul|fadd|fmadd).*\.4s' /tmp/$f.$4.s); ss=$(grep -cE '(fmadd|fmul|fadd)\s+s[0-9]' /tmp/$f.$4.s); g=$(grep -cE 'ld1.*\.s' /tmp/$f.$4.s); fi
echo "$f $4 packed_fp=$ps scalar_fp=$ss gather_or_insert=$g malloc=$(grep -cE '(call|bl).*malloc' /tmp/$f.$4.s)"; done; done
