#!/usr/bin/env bash
# Closed loop with more of the 32-action chunk executed per query (released protocol: 10), the unedited 4-loop model
# or an edit file. A baseline for every saving per query: executing 20 actions halves the queries at no model cost.
#   scripts/run_executed.sh <gpu> libero|plus <executed> [<edit.pt> ...]      (no edit: the unedited 4 loops)
# Results: results/e2/{libero,test,guard,closed}/<k4 or edit name>_x<executed>_t{50,1}; 2 steps, every-step rendering.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; kind=$2; executed=$3; shift 3
row() {   # <trials> <out group> [edit]
  local name=k4; [ -n "${3:-}" ] && name=$(basename "$3" .pt)
  local out=results/e2/$2/${name}_x${executed}_t$1
  echo "== $(date '+%F %T') $name, $executed actions per query -> $out"
  "$LWM_PY" -m lwm.libero_eval --model fixed --loops 4 --steps 2 ${3:+--edit "$3"} --render every --trials "$1" \
      --executed "$executed" --max-batch 1 ${CASES:+--cases "$CASES"} --gpus "$gpu" --servers-per-gpu 4 --workers 32 \
      --out "$out" 2>&1 | grep -v -i "warn\|\[info\]\|gym\|^$"
}
[ "$kind" = plus ] && export LWM_LIBERO=plus
source env.sh
for edit in "${@:-}"; do
  if [ "$kind" = libero ]; then
    row 50 libero "$edit"
  else
    CASES=data/plus_cases/test.json row 1 test "$edit"
    CASES=data/plus_cases/guard.json row 1 guard "$edit"
    CASES=data/plus_cases/pilot.json row 1 closed "$edit"
  fi
done
echo "== $(date '+%F %T') EXECUTED_DONE"
