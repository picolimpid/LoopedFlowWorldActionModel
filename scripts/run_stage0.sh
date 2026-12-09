#!/usr/bin/env bash
# Stage 0 reproduction on LIBERO (4 suites x 10 tasks x 50 initial states per row).
#   scripts/run_stage0.sh <gpu> <workers> <row> [<row> ...]     row = model:loops:steps[:render]
# Rows finish one after another; a finished task is skipped when the script is run again.
cd "$(dirname "$0")/.." || exit 1
source env.sh
gpu=$1; workers=$2; shift 2
for row in "$@"; do
  IFS=: read -r model loops steps render <<< "$row"
  render=${render:-query}
  out=results/stage0/${model}_k${loops}_n${steps}_${render}
  spg=4; [ "$steps" -ge 5 ] && spg=8
  echo "== $(date '+%F %T') $row -> $out"
  "$LWM_PY" -m lwm.libero_eval --model "$model" --loops "$loops" --steps "$steps" --render "$render" \
      --gpus "$gpu" --servers-per-gpu "$spg" --workers "$workers" --out "$out" 2>&1 | grep -v -i "warn\|\[info\]"
done
echo "== $(date '+%F %T') ALL_DONE"
