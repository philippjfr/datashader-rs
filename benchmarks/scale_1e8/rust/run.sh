#!/bin/bash
# usage: run.sh BIN [POINTS]
# Runs one benchmark binary from both builds (target-a, target-b) and a memory pass, writing
# the output to $BENCH_OUT (default ~/scratch/bench-1e8/results). Checks for 24 GB first.
set -e
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
out=${BENCH_OUT:-$HOME/scratch/bench-1e8/results}
mkdir -p "$out"
bin=$1; shift
for t in a b; do
  "$root/scripts/check-mem.sh" 24
  "$root/scripts/to.sh" 3600 target-$t/release/$bin "$@" 2>&1 | tee "$out/$bin-$t.md"
done
"$root/scripts/check-mem.sh" 24
MALLOC_MMAP_THRESHOLD_=65536 "$root/scripts/to.sh" 3600 target-a/release/$bin "$@" > "$out/$bin-mem.md" 2>&1
echo "memory pass: $out/$bin-mem.md"
