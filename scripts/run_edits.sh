#!/usr/bin/env bash
# Closed-loop LIBERO evaluation of edits of the fixed LoopedWAM (files written by lwm.armc_fit), one after another.
#   scripts/run_edits.sh <gpu> <workers> <trials> <edit.pt> [<edit.pt> ...]
# 2 denoising steps, single-query servers, every-step rendering, the released protocol's first <trials> initial
# states per task. Results: results/armc/closed/<edit file name>_t<trials>; a finished task is skipped on a rerun.
# WAIT_PID=<pid> waits for that process to exit first. SPG=<n>: server processes per GPU (default 4).
# LIBERO-Plus: LWM_LIBERO=plus CASES=data/plus_cases/pilot.json OUT=results/plus_edits scripts/run_edits.sh <gpu> 32 1 ...
cd "$(dirname "$0")/.." || exit 1
source env.sh
gpu=$1; workers=$2; trials=$3; shift 3
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done; fi
for edit in "$@"; do
  out=${OUT:-results/armc/closed}/$(basename "$edit" .pt)_t$trials
  echo "== $(date '+%F %T') $edit -> $out"
  "$LWM_PY" -m lwm.libero_eval --model fixed --loops 4 --steps 2 --edit "$edit" --render every \
      --trials "$trials" --max-batch 1 ${CASES:+--cases "$CASES"} --gpus "$gpu" --servers-per-gpu "${SPG:-4}" --workers "$workers" \
      --out "$out" 2>&1 | grep -v -i "warn\|\[info\]\|gym\|^$"
done
echo "== $(date '+%F %T') ALL_DONE"
