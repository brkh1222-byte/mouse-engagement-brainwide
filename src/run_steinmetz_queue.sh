#!/bin/bash
# 2026-12-14: Steinmetz decoding (A11, A12). Resumable. Aggregation with aggregate.py after each.
cd "$(dirname "$0")/.."
for a in ${@:-ST_primary ST_S8 ST_S2 ST_primary_pseudo ST_S8_pseudo ST_S2_pseudo ST_S9 ST_S3}; do
  echo "=== $(date '+%F %T') start $a"
  .venv/bin/python -u src/decode_steinmetz.py --analysis "$a" --workers "${WORKERS:-8}" > "results/decode_${a}.log" 2>&1
  echo "=== $(date '+%F %T') decode exit $? for $a"
  .venv/bin/python src/aggregate.py --analysis "$a" > "results/aggregate_${a}.log" 2>&1
  echo "=== $(date '+%F %T') aggregate exit $? for $a"
done
echo "=== $(date '+%F %T') queue finished"
