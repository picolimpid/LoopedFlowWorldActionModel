#!/usr/bin/env bash
# One FlowWAM setting on the 500 randomized-scene episodes of docs/RESULTS.md section 6 (10 tasks x 50 episodes):
# 10 tasks x 20 episodes with seed 0, then the same tasks x 30 episodes with seed 1 (in two task sets).
#   scripts/run_flowwam_rand500.sh <gpu> <name>:<video steps>:<action steps>[:<stop>]     (run on server03)
# Logs: logs/flowwam/{rand,rand2,rand2b}_<name>_s<i>/. Table: scripts/flowwam_table.py rand_<name>+rand2_<name>+rand2b_<name>.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; item=$2
export TASK_CONFIG=demo_randomized
TASKSET= SEED=0 scripts/run_flowwam_queue.sh "$gpu" 20 "rand_$item"
TASKSET=rand4 SEED=1 scripts/run_flowwam_queue.sh "$gpu" 30 "rand2_$item"
TASKSET=rand6 SEED=1 scripts/run_flowwam_queue.sh "$gpu" 30 "rand2b_$item"
echo "== $(date '+%F %T') RAND500_DONE"
