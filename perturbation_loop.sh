#!/bin/bash
# Resumable driver for perturbation_test.py, same pattern as run_full_loop.sh
# and extract_loop.sh: re-invokes on exit so a transient crash/disconnect
# doesn't halt the batch, waits for T7 first in case this starts at boot.
while [ ! -d /Volumes/T7/navsim/venv/bin ]; do
  echo "$(date) : waiting for /Volumes/T7 to be mounted..."
  sleep 10
done

source /Volumes/T7/navsim/env.sh 2>/dev/null
cd /Volumes/T7/oton

while true; do
  echo "=== $(date) : invoking perturbation_test.py ==="
  python3 perturbation_test.py
  echo "=== $(date) : perturbation_test.py exited with $?, sleeping 60s ==="
  sleep 60
done
