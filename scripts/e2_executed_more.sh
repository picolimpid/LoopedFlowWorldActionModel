#!/bin/bash
# After scripts/e2_after_libero.sh <gpu> has ended: where executing more actions per query breaks (30 of the 32), and
# whether fewer loops still cost the same when 20 actions are executed per query.
cd "$(dirname "$0")/.." || exit 1
gpu=$1
until grep -q AFTER_DONE logs/s3_e2_executed$gpu.log; do sleep 30; done
scripts/run_executed.sh "$gpu" libero 30
scripts/run_executed.sh "$gpu" libero 20 results/e2/edits/k4_v3.pt results/e2/edits/k1_v3.pt
scripts/run_executed.sh "$gpu" plus 30
scripts/run_executed.sh "$gpu" plus 20 results/e2/edits/k4_v3.pt
echo "== $(date '+%F %T') MORE_DONE"
