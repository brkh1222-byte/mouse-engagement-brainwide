#!/bin/bash
# Mac A queue (2026-12-07): split with Mac B (see ~/Desktop/mouse-engagement-macB/PLAN_MAC_B.md).
# Waits for the running primary decode (PID given as $1), aggregates it, then runs Mac A's share.
# Mac B runs: S3_trialnum_pupil S4_thr07 S4_thr09 S5_left S5_right S6_pseudo_null (merged back later).
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 120; done
echo "=== $(date '+%F %T') primary decode process ended"
.venv/bin/python src/aggregate.py --analysis primary > results/aggregate_primary.log 2>&1
echo "=== $(date '+%F %T') aggregate exit $? for primary"
exec bash src/run_decode_queue.sh S7_k4 S1_block_labels S10_wheel_only S9_right_me_licks
