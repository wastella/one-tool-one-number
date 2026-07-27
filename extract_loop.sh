#!/bin/bash
# Resumable driver for extract_estimates.py, mirroring run_full_loop.sh:
# re-invokes on exit so a transient crash/disconnect doesn't halt the whole
# batch, and waits for T7 to be mounted first in case this starts at boot.
while [ ! -d /Volumes/T7/navsim/venv/bin ]; do
  echo "$(date) : waiting for /Volumes/T7 to be mounted..."
  sleep 10
done

source /Volumes/T7/navsim/env.sh 2>/dev/null
cd /Volumes/T7/oton

while true; do
  echo "=== $(date) : invoking extract_estimates.py ==="
  python3 extract_estimates.py
  echo "=== $(date) : extract_estimates.py exited with $?, sleeping 60s ==="
  sleep 60
done
