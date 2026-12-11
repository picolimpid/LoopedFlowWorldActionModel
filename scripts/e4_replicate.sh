#!/bin/bash
# E4: the alternating schedule (k1 on every other query) on the guard and pilot cases. usage: scripts/e4_replicate.sh <gpu>
cd "$(dirname "$0")/.." || exit 1
export LWM_LIBERO=plus
CASES=data/plus_cases/guard.json OUT=results/e4/guard scripts/run_edits.sh "$1" 32 1 results/e4/policies/sched_k1_k4_alt.pt
CASES=data/plus_cases/pilot.json OUT=results/e4/closed scripts/run_edits.sh "$1" 32 1 results/e4/policies/sched_k1_k4_alt.pt
