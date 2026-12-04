#!/bin/bash
# usage: scripts/check-mem.sh [MIN_GB]  -> exits 1 if available memory is below MIN_GB (default 8)
# Available memory is MemAvailable on Linux and free+inactive+speculative pages on macOS.
min=${1:-8}
case "$(uname -s)" in
  Linux)
    avail=$(awk '/^MemAvailable:/ {printf "%d", $2/2^20}' /proc/meminfo)
    ;;
  Darwin)
    pg=$(sysctl -n hw.pagesize)
    avail=$(vm_stat | awk -v pg="$pg" '/Pages free|Pages inactive|Pages speculative/ {gsub("\\.","",$NF); s+=$NF} END {printf "%d", s*pg/2^30}')
    ;;
  *)
    echo "check-mem.sh: unsupported OS $(uname -s)" >&2
    exit 2
    ;;
esac
if [ -z "$avail" ]; then
  echo "check-mem.sh: could not read available memory" >&2
  exit 2
fi
echo "available: ${avail} GB (need ${min})"
[ "$avail" -ge "$min" ]
