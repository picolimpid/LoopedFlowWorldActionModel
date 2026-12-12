#!/usr/bin/env bash
# FlowWAM on RoboTwin 2.0 (demo_clean), on one server03 card: start the inference server, evaluate the given tasks
# one after another, stop the server. Nothing holds the card after the last task.
#   scripts/run_flowwam.sh <gpu> <port> <tag> <episodes> <task> [<task> ...]
# Environment: VIDEO_INFERENCE_STEPS (25), ACTION_INFERENCE_STEPS (50), ACTION_COND_SIGMA (0.0), EXECUTE_WINDOW (25),
# SEED (0), TASK_CONFIG (demo_clean; demo_randomized = cluttered table, random backgrounds, lights and table height),
# WAIT_PID=<pid> waits for that process to exit first, LWM_SERVER=1 serves with lwm/flowwam_server.py
# (query times in the log; LWM_VIDEO_STOP=<m> stops the video schedule after m steps).
# Logs: logs/flowwam/<tag>/server.log and <task>.log; RoboTwin writes ext/RoboTwin/eval_result/<task>/flowwam/...
# Local changes in ext/RoboTwin (stable_2.0): script/eval_policy.py takes the number of episodes from
# ROBOTWIN_TEST_NUM; envs/_base_task.py and script/test_render.py take the ray-tracing denoiser from ROBOTWIN_DENOISER.
# The benchmark's OIDN denoiser has no device on server03 (the frames stay noisy), so this script uses OptiX.
cd "$(dirname "$0")/.." || exit 1
R=$(pwd)
gpu=$1; port=$2; tag=$3; episodes=$4; shift 4
if [ -n "${WAIT_PID:-}" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 20; done; fi
log=$R/logs/flowwam/$tag; mkdir -p "$log" "$R/tmp/s3_home" "$R/tmp/xdg_cache" "$R/tmp/mpl" "$R/tmp/cuda_cache"
base=$(dirname "$R")
export HOME=$R/tmp/s3_home XDG_CACHE_HOME=$R/tmp/xdg_cache TMPDIR=$R/tmp MPLCONFIGDIR=$R/tmp/mpl CUDA_CACHE_PATH=$R/tmp/cuda_cache
export HF_HOME=$base/.cache/huggingface HF_HUB_OFFLINE=1 MODELSCOPE_CACHE=$R/tmp/modelscope_cache
export OPENSSL_CONF=/usr/lib/ssl/openssl.cnf SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt SSL_CERT_DIR=/etc/ssl/certs
cd "$R/ext/FlowWAM" || exit 1
(
  export PYTHON=$base/.conda/envs/flowwam/bin/python3.10 CUDA_VISIBLE_DEVICES=$gpu PORT=$port
  export CHECKPOINT=checkpoints/flowwam_robotwin.safetensors ACTION_NORM_PATH=checkpoints/flowwam_robotwin_action_norm_stats.npz
  if [ -n "${LWM_SERVER:-}" ]; then    # the same launcher with lwm/flowwam_server.py as the server (timing, LWM_VIDEO_STOP)
    export LOCAL_MODEL_PATH=$R/ext/FlowWAM/inference/models
    sed "s#\"\${SCRIPT_DIR}/flow_action_server.py\"#\"$R/lwm/flowwam_server.py\"#" inference/start_server.sh > "$log/start_server.sh"
    grep -q "lwm/flowwam_server.py" "$log/start_server.sh" || { echo "could not rewrite start_server.sh"; exit 1; }
    exec bash "$log/start_server.sh"
  fi
  exec bash inference/start_server.sh
) > "$log/server.log" 2>&1 &
server=$!
stop_server() { pkill -P $server 2>/dev/null; kill $server 2>/dev/null; sleep 5; pkill -9 -P $server 2>/dev/null; kill -9 $server 2>/dev/null; }
trap stop_server EXIT
trap 'exit 143' TERM INT
echo "== $(date '+%F %T') server pid $server on gpu $gpu port $port (video ${VIDEO_INFERENCE_STEPS:-25}, action ${ACTION_INFERENCE_STEPS:-50} steps)"
for _ in $(seq 180); do
  grep -qi "server ready\|serving on" "$log/server.log" && break
  kill -0 $server 2>/dev/null || { echo "server died"; tail -20 "$log/server.log"; exit 1; }
  sleep 10
done
grep -qi "server ready\|serving on" "$log/server.log" || { echo "server not ready after 30 min"; exit 1; }
export PATH=$base/.conda/envs/robotwin/bin:$PATH PYTHON=$base/.conda/envs/robotwin/bin/python3.10
export ROBOTWIN_ROOT=$R/ext/RoboTwin ROBOTWIN_TEST_NUM=$episodes
export ROBOTWIN_DENOISER=${ROBOTWIN_DENOISER:-optix} PYTHONUNBUFFERED=1
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d
export SERVER_HOST=127.0.0.1 SERVER_PORT=$port EXECUTE_WINDOW=${EXECUTE_WINDOW:-25}
for task in "$@"; do
  echo "== $(date '+%F %T') $task"
  bash inference/robotwin_policy/eval.sh "$task" "${TASK_CONFIG:-demo_clean}" "${SEED:-0}" "$gpu" > "$log/$task.log" 2>&1
  grep -a "Success rate" "$log/$task.log" | tail -1 | sed 's/\x1b\[[0-9;]*m//g'
done
echo "== $(date '+%F %T') ALL_DONE"
