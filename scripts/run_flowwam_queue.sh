#!/usr/bin/env bash
# FlowWAM configurations one after another on one server03 card (4 streams each, scripts/run_flowwam_config.sh).
#   scripts/run_flowwam_queue.sh <gpu> <episodes> <tag>:<video steps>:<action steps>[:<stop>] [...]
# <stop>: stop the video schedule after that many of its steps (lwm/flowwam_server.py); 0 = no video denoising.
# WAIT_PID=<pid> waits for that process first; WAIT_TAG=<tag> waits for a configuration already running.
# The card is free between configurations only for the seconds it takes to start the next one, and after the last.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; episodes=$2; shift 2
finished() { [ "$(cat logs/s3_flowwam_${1}_s[0-3].log 2>/dev/null | grep -c 'ALL_DONE\|server died\|server not ready')" -ge 4 ]; }
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done; fi
if [ -n "${WAIT_TAG:-}" ]; then until finished "$WAIT_TAG"; do sleep 30; done; fi
unset WAIT_PID WAIT_TAG
for item in "$@"; do
  IFS=: read -r tag video action stop <<< "$item"
  echo "== $(date '+%F %T') $tag: video $video, action $action steps${stop:+, video schedule stopped after $stop}"
  VIDEO_INFERENCE_STEPS=$video ACTION_INFERENCE_STEPS=$action LWM_SERVER=${stop:+1} LWM_VIDEO_STOP=${stop:-} \
      scripts/run_flowwam_config.sh "$gpu" "$tag" "$episodes"
  until finished "$tag"; do sleep 30; done
  sleep 20
done
echo "== $(date '+%F %T') QUEUE_DONE"
