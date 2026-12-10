#!/bin/bash
# 2026-12-10: amendment A10 pooled IBL regions (13 coarse labels), 2 workers at nice 10 next to the macBshare queue.
cd "$(dirname "$0")/.."
echo "=== $(date '+%F %T') start A10_pooled"
nice -n 10 .venv/bin/python -u src/decode.py --analysis A10_pooled --workers "${WORKERS:-2}" > results/decode_A10_pooled.log 2>&1
echo "=== $(date '+%F %T') decode exit $? for A10_pooled"
.venv/bin/python src/aggregate.py --analysis A10_pooled > results/aggregate_A10_pooled.log 2>&1
echo "=== $(date '+%F %T') aggregate exit $? for A10_pooled"
