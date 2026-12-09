#!/usr/bin/env bash
# LIBERO evaluation rows, one after another on one GPU.
#   scripts/run_rows.sh <gpu> <workers> <group> <row> [<row> ...]
#   row = model:loops:steps[:render[:trials[:max_batch]]]   (defaults query, 50, 1)
# Results go to results/<group>/<model>_k<loops>_n<steps>_<render>[_t<trials>][_b<max_batch>]; a finished task is
# skipped on a rerun. max_batch 1 keeps every query identical to the released single-query code; a larger batch
# is faster for 5 and 10 steps but changes bf16 results slightly, so those runs are not bitwise repeatable.
# WAIT_PID=<pid> waits for that process to exit first.
cd "$(dirname "$0")/.." || exit 1
source env.sh
gpu=$1; workers=$2; group=$3; shift 3
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done; fi
for row in "$@"; do
  IFS=: read -r model loops steps render trials batch <<< "$row"
  render=${render:-query}; trials=${trials:-50}; batch=${batch:-1}
  out=results/$group/${model}_k${loops}_n${steps}_${render}
  [ "$trials" != 50 ] && out=${out}_t$trials
  [ "$batch" != 1 ] && out=${out}_b$batch
  spg=4; [ "$batch" != 1 ] && spg=2
  echo "== $(date '+%F %T') $row -> $out"
  "$LWM_PY" -m lwm.libero_eval --model "$model" --loops "$loops" --steps "$steps" --render "$render" \
      --trials "$trials" --max-batch "$batch" --gpus "$gpu" --servers-per-gpu "$spg" --workers "$workers" \
      --out "$out" 2>&1 | grep -v -i "warn\|\[info\]\|gym\|^$"
done
echo "== $(date '+%F %T') ALL_DONE"
