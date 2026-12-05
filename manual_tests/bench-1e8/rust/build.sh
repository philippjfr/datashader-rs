#!/bin/bash
# Builds the benchmark binaries twice into separate target directories (target-a, target-b),
# so numbers can be checked across two independent builds on an unstable machine.
set -e
cd "$(dirname "$0")"
for t in a b; do
  CARGO_TARGET_DIR=target-$t cargo build --release --features cuda,wgpu,index,selection --bins
done
