#!/bin/bash
# Executed actions per query, continued: 25 of the 32 (between 20, which costs about a point, and 30, which does not
# hold), and the action budgets of section 7 with 20 executed actions.   usage: scripts/e2_executed_frontier.sh <gpu>
cd "$(dirname "$0")/.." || exit 1
gpu=$1
scripts/run_executed.sh "$gpu" libero 25
scripts/run_executed.sh "$gpu" plus 25
scripts/run_executed.sh "$gpu" libero 20 results/q2/edits/align_k3_123_g1.3.pt results/q2/edits/align_k2_23_g1.75.pt results/e4/policies/sched_k1_k4_alt.pt
echo "== $(date '+%F %T') FRONTIER_DONE"
