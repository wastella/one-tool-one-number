#!/bin/bash
# Persistent overnight driver: re-invokes run_full.py repeatedly so (a) a
# crash (network blip that exhausted run_pilot.py's own in-call retries,
# any other unexpected error) doesn't silently halt progress for the rest
# of the night, and (b) newly-discovered in-band tokens from
# extend_risk1_gate_survey.py (running concurrently) get picked up without
# needing a manual re-trigger -- load_in_band_tokens() is re-read fresh on
# every invocation. Sleeps 15 minutes between invocations: each invocation
# pays a ~60-90s scene/model-loading cost regardless of how much new work
# there is, so looping much faster than that would be mostly overhead.
# Launched by launchd at every login/boot (see ~/Library/LaunchAgents/com.oton.run_full_loop.plist),
# so on a fresh boot the T7 external drive may not be mounted yet -- wait for it
# rather than failing immediately, since launchd's own KeepAlive restart would
# otherwise just spin through the mount race on every throttled relaunch.
while [ ! -d /Volumes/T7/navsim/venv/bin ]; do
  echo "$(date) : waiting for /Volumes/T7 to be mounted..."
  sleep 10
done

source /Volumes/T7/navsim/env.sh 2>/dev/null
cd /Volumes/T7/oton

while true; do
  echo "=== $(date) : invoking run_full.py ==="
  python3 run_full.py
  echo "=== $(date) : run_full.py exited with $?, sleeping 900s ==="
  sleep 900
done
