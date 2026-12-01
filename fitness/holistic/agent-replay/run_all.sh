#!/usr/bin/env bash
# Runs every config once (speed + replay), one engine at a time. Logs to $OUT/run.log, outside the repository.
set -uo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-$HOME/.cache/factory/agent-replay}
mkdir -p $OUT
for c in "$@"; do
	echo "=== $c $(date -u +%T)" | tee -a $OUT/run.log
	timeout 7200 python3 -u bench.py both --config "$c" --out $OUT >>$OUT/run.log 2>&1 || echo "FAILED $c ($?)" | tee -a $OUT/run.log
	pkill -f 'llama-server .*--port 8190' ; pkill -f 'server.py --engine strata --config .*enginebench' ; sleep 5
done
echo "=== done $(date -u +%T)" | tee -a $OUT/run.log
