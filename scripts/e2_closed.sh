#!/bin/bash
# E2 closed loop: action budgets with fewer video loops (edit files of `lwm.video_loops edits`).
#   scripts/e2_closed.sh <gpu> libero <name> [<name> ...]     standard LIBERO, 50 initial states per task
#   scripts/e2_closed.sh <gpu> plus <name> [<name> ...]       LIBERO-Plus: the 700 new, 420 guard and 280 pilot cases
# <name> is <action budget>_<video setting>, e.g. k1_v3. Results: results/e2/{libero,test,guard,closed}/<name>_t{50,1}.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; kind=$2; shift 2
files=(); for n in "$@"; do files+=("results/e2/edits/$n.pt"); done
if [ "$kind" = libero ]; then
  OUT=results/e2/libero scripts/run_edits.sh "$gpu" 32 50 "${files[@]}"
else
  export LWM_LIBERO=plus
  CASES=data/plus_cases/test.json OUT=results/e2/test scripts/run_edits.sh "$gpu" 32 1 "${files[@]}"
  CASES=data/plus_cases/guard.json OUT=results/e2/guard scripts/run_edits.sh "$gpu" 32 1 "${files[@]}"
  CASES=data/plus_cases/pilot.json OUT=results/e2/closed scripts/run_edits.sh "$gpu" 32 1 "${files[@]}"
fi
echo "== $(date '+%F %T') E2_DONE"
