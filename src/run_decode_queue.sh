#!/bin/bash
# Run the decoding analyses one after another (resumable: finished sessions are skipped).
# Order (coordinator, 2026-12-07): primary -> S7 (next to H1) -> remaining IBL sensitivity analyses.
# S5 and S6 are added once implemented. 6 workers: 2 of the 8 cores stay free for the other job.
# Usage: nohup caffeinate -i bash src/run_decode_queue.sh [analysis ...] > results/decode_queue.log 2>&1 &
cd "$(dirname "$0")/.."
ANALYSES=${@:-primary S7_k4 S1_block_labels S10_wheel_only S9_right_me_licks S3_trialnum_pupil S4_thr07 S4_thr09}
for a in $ANALYSES; do
  echo "=== $(date '+%F %T') start $a"
  .venv/bin/python -u src/decode.py --analysis "$a" --workers 6 > "results/decode_${a}.log" 2>&1
  echo "=== $(date '+%F %T') decode exit $? for $a"
  .venv/bin/python src/aggregate.py --analysis "$a" > "results/aggregate_${a}.log" 2>&1
  echo "=== $(date '+%F %T') aggregate exit $? for $a"
done
echo "=== $(date '+%F %T') queue finished"
