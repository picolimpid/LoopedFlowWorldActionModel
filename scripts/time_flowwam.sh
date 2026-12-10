#!/usr/bin/env bash
# Seconds per FlowWAM query with nothing else on the card: one stream, 2 episodes of beat_block_hammer per setting.
#   scripts/time_flowwam.sh <gpu> <tag>:<video steps>:<action steps>[:<stop>] [...]     (run on server03)
# WAIT_PID=<pid> waits for that process first. Query times are written by lwm/flowwam_server.py to
# logs/flowwam/time_<tag>/server.log; the summary (median without each server's first 2 queries) goes to
# results/flowwam/query_seconds.txt.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; shift
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done; fi
unset WAIT_PID
mkdir -p results/flowwam
keep=${LWM_KEEP_ON_GPU:+keep_}    # LWM_KEEP_ON_GPU=1: models stay on the card (lwm/flowwam_server.py); rows are named keep_<tag>
for item in "$@"; do
  IFS=: read -r tag video action stop <<< "$item"
  VIDEO_INFERENCE_STEPS=$video ACTION_INFERENCE_STEPS=$action LWM_SERVER=1 LWM_VIDEO_STOP=${stop:-} \
      scripts/run_flowwam.sh "$gpu" $((8090 + 100 * gpu)) "time_$keep$tag" 2 beat_block_hammer
  grep -a ' query [0-9.]* s' "logs/flowwam/time_$keep$tag/server.log" | sed 's/.* query \([0-9.]*\) s.*/\1/' | tail -n +3 | sort -n \
    | awk -v t="$keep$tag" -v v="$video" -v a="$action" -v s="${stop:--}" '{x[NR]=$1} END {if (NR) printf "%-14s video %2d  action %2d  stop %2s  queries %3d  median %.3f s  min %.3f s\n", t, v, a, s, NR, x[int((NR+1)/2)], x[1]}' \
    >> results/flowwam/query_seconds.txt
done
echo "== $(date '+%F %T') TIMING_DONE"
