#!/bin/bash
# usage: scripts/check-mem.sh [MIN_GB]  -> exits 1 if free+inactive memory is below MIN_GB (default 8)
min=${1:-8}
pg=$(sysctl -n hw.pagesize)
avail=$(vm_stat | awk -v pg=$pg '/Pages free|Pages inactive|Pages speculative/ {gsub("\\.","",$NF); s+=$NF} END {printf "%d", s*pg/2^30}')
echo "available: ${avail} GB (need ${min})"
[ "$avail" -ge "$min" ]
