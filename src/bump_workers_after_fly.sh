#!/bin/bash
# 2026-12-09: wait until the fly follow-up job ends, then restart the Mac-B-share queue with 7 workers (resumable).
cd "$(dirname "$0")/.."
while pgrep -f "scripts/cpu_followup.sh" > /dev/null; do sleep 300; done
echo "=== $(date '+%F %T') fly follow-up ended; restarting queue with 7 workers"
pkill -f "run_decode_queue_macBshare.sh"; pkill -f "src/decode.py"
while pgrep -f "src/decode.py" > /dev/null; do sleep 5; done
WORKERS=7 exec caffeinate -i nice -n 10 bash src/run_decode_queue_macBshare_w.sh
