#!/bin/bash
# Runs on the card of scripts/e2_closed.sh <gpu> libero once that queue has ended: the executed-actions baseline.
cd "$(dirname "$0")/.." || exit 1
gpu=$1
until grep -q E2_DONE logs/s3_e2_libero$gpu.log; do sleep 30; done
scripts/run_executed.sh "$gpu" libero 20
scripts/run_executed.sh "$gpu" libero 15
scripts/run_executed.sh "$gpu" plus 20
scripts/run_executed.sh "$gpu" plus 15
echo "== $(date '+%F %T') AFTER_DONE"
