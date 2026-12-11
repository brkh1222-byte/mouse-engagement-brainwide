#!/bin/bash
# 2026-12-09: Mac B's six analyses on Mac A; worker count from $WORKERS (default 4).
# Resumable (finished sessions are skipped). If Mac B returns the same analyses, keep one copy.
cd "$(dirname "$0")/.."
for a in ${@:-S3_trialnum_pupil S4_thr07 S4_thr09 S5_left S5_right S6_pseudo_null}; do
  echo "=== $(date '+%F %T') start $a"
  .venv/bin/python -u src/decode.py --analysis "$a" --workers "${WORKERS:-4}" > "results/decode_${a}.log" 2>&1
  echo "=== $(date '+%F %T') decode exit $? for $a"
  .venv/bin/python src/aggregate.py --analysis "$a" > "results/aggregate_${a}.log" 2>&1
  echo "=== $(date '+%F %T') aggregate exit $? for $a"
done
echo "=== $(date '+%F %T') queue finished"
