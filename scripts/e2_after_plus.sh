#!/bin/bash
# Runs on the card of scripts/e2_closed.sh <gpu> plus once that queue has ended: the alternating schedule with 3 video
# loops on both sides (k1_v3 on every other query, k4_v3 on the others), LIBERO-Plus and then standard LIBERO.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; policy=results/e2/policies/sched_k1v3_k4v3_alt.pt
until grep -q E2_DONE logs/s3_e2_plus$gpu.log; do sleep 30; done
(
  export LWM_LIBERO=plus
  CASES=data/plus_cases/test.json OUT=results/e2/test scripts/run_edits.sh "$gpu" 32 1 $policy
  CASES=data/plus_cases/guard.json OUT=results/e2/guard scripts/run_edits.sh "$gpu" 32 1 $policy
  CASES=data/plus_cases/pilot.json OUT=results/e2/closed scripts/run_edits.sh "$gpu" 32 1 $policy
)
OUT=results/e2/libero scripts/run_edits.sh "$gpu" 32 50 $policy
echo "== $(date '+%F %T') AFTER_DONE"
