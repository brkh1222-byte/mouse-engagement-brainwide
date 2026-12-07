#!/bin/bash
# Second queue (2026-12-07): waits for the first queue (src/run_decode_queue.sh) to finish, then runs
# S5 (amendment A8, both sides) and S6 (amendment A9). Same 6 workers, so the two never overlap.
cd "$(dirname "$0")/.."
while pgrep -f "bash src/run_decode_queue.sh" > /dev/null; do sleep 300; done
exec bash src/run_decode_queue.sh S5_left S5_right S6_pseudo_null
