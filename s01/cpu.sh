#!/bin/sh
# Compute: how many cores, and which vector instructions a kernel can use.
lscpu | grep -E '^(Model name|CPU\(s\)|Thread\(s\) per core|Hypervisor vendor):'
echo "vector instructions:"
for f in fma avx2 avx512f avx512_bf16 amx_tile ; do
  if grep -qw $f /proc/cpuinfo ; then r=yes ; else r=no ; fi
  printf '  %-12s %s\n' $f $r
done
