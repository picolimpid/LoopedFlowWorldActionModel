#!/usr/bin/env bash
# Score a navhard two-stage submission with the official NAVSIM v2 scorer and keep per-scene rows with weights.
#   bash score_submission.sh <submission.pkl> <output dir>
# Needs LOOPDRIVE_ROOT and EVAL_LAYOUT as in run_depths.sh. Writes <output dir>/{per_token.csv,mapping.json,<time>.csv}.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
sub=$(realpath "${1:?submission.pkl}"); out=${2:?output directory}
: "${LOOPDRIVE_ROOT:?}" "${EVAL_LAYOUT:?}"
v2="$LOOPDRIVE_ROOT/.deps/navsim-navhard"
mkdir -p "$out"; out=$(realpath "$out")
read -r cache root < <(python - "$EVAL_LAYOUT" <<'PY'
import sys
from omegaconf import OmegaConf
d = OmegaConf.load(sys.argv[1])["navhard_two_stage"]
print(d.metric_cache, d.dataset_root)
PY
)
cd "$v2"
LWM_SCORE_DUMP="$out" NAVSIM_DEVKIT_ROOT="$v2" NAVSIM_EXP_ROOT="$out" OPENSCENE_DATA_ROOT="$root" \
PYTHONPATH="$v2:$v2/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}" \
python "$here/score_dump.py" "submission_file_path=$sub" "metric_cache_path=$cache" \
    train_test_split=navhard_two_stage scorer.config.human_penalty_filter=true experiment_name=loopdrive \
    "output_dir=$out"
