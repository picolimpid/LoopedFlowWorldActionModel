#!/usr/bin/env bash
# One FlowWAM configuration on the 10-task RoboTwin subset, as 4 parallel streams (server + simulator each) on one card.
#   scripts/run_flowwam_config.sh <gpu> <tag> <episodes>      (run on server03; returns at once, streams run detached)
# TASKSET=hard takes the 8-task hard subset instead, TASKSET=hard4 four of those, TASKSET=rand4 four of the 10 tasks, TASKSET=rand6 the other six; SEED=<n> other seeds (default 0). Environment as scripts/run_flowwam.sh (VIDEO_INFERENCE_STEPS, ACTION_INFERENCE_STEPS, ACTION_COND_SIGMA, START_SERVER,
# WAIT_PID). Logs: logs/flowwam/<tag>_s<i>/ and logs/s3_flowwam_<tag>_s<i>.log. Table: scripts/flowwam_table.py.
cd "$(dirname "$0")/.." || exit 1
gpu=$1; tag=$2; episodes=$3
streams=("adjust_bottle turn_switch press_stapler" "beat_block_hammer rotate_qrcode stamp_seal" \
         "click_bell place_object_stand" "place_dual_shoes move_stapler_pad")
if [ "${TASKSET:-}" = hard ]; then    # 8 tasks with long horizons and the lowest success rates in FlowWAM's paper
  streams=("open_microwave hanging_mug" "stack_bowls_three place_can_basket" \
           "blocks_ranking_size place_object_basket" "handover_block put_object_cabinet")
fi
if [ "${TASKSET:-}" = hard4 ]; then   # the 4 hard tasks where the first 20 episodes differed most between settings
  streams=("hanging_mug" "open_microwave" "place_can_basket" "blocks_ranking_size")
fi
if [ "${TASKSET:-}" = rand4 ]; then   # the 4 tasks that differed most between settings in the randomized scenes
  streams=("turn_switch" "move_stapler_pad" "place_dual_shoes" "stamp_seal")
fi
if [ "${TASKSET:-}" = rand6 ]; then   # the other 6 of the 10 tasks
  streams=("adjust_bottle press_stapler" "beat_block_hammer rotate_qrcode" "click_bell" "place_object_stand")
fi
for i in 0 1 2 3; do
  port=$((8100 + 100 * gpu + 10 * i + ${PORT_OFFSET:-0}))
  nohup setsid scripts/run_flowwam.sh "$gpu" "$port" "${tag}_s$i" "$episodes" ${streams[$i]} \
      > "logs/s3_flowwam_${tag}_s$i.log" 2>&1 < /dev/null &
done
sleep 1; echo "started 4 streams of $tag on gpu $gpu"
