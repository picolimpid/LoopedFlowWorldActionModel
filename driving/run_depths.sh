#!/usr/bin/env bash
# Evaluate one LoopDrive checkpoint on NAVSIM v2 navhard (two-stage) at several encoder loop counts.
#
#   export LOOPDRIVE_ROOT=/path/to/LoopDrive        # set up as in its README (scripts/setup_navsim.sh done)
#   export EVAL_LAYOUT=/path/to/eval-layout.yaml    # LoopDrive configs/README.md, "Evaluation inputs"
#   export DINO_WEIGHTS=/path/to/model.safetensors
#   bash run_depths.sh <checkpoint.ckpt> <output dir> [counts, default "8 10 12 15"]
#
# For each count K it writes <output dir>/enc<K>/ with submission.pkl, scores/<time>.csv (official scorer) and
# dump/{per_token.csv,mapping.json} (the per-scene scores with their stage-two weights, see score_dump.py).
# A count whose directory already holds dump/per_token.csv is skipped.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ckpt=${1:?checkpoint}; out=${2:?output directory}; counts=${3:-"8 10 12 15"}
: "${LOOPDRIVE_ROOT:?}" "${EVAL_LAYOUT:?}" "${DINO_WEIGHTS:?}"
v2="$LOOPDRIVE_ROOT/.deps/navsim-navhard"
mkdir -p "$out"
for k in $counts; do
  dir="$out/enc$k"
  if [ -f "$dir/dump/per_token.csv" ]; then echo "enc$k: done, skipping"; continue; fi
  rm -rf "$dir"; mkdir -p "$dir"
  # the loop count is a field of the config; everything else is LoopDrive's navhard recipe
  sed "s/^encoder_count: .*/encoder_count: $k/" "$LOOPDRIVE_ROOT/configs/navhard.yaml" > "$dir/navhard_enc$k.yaml"
  grep -q "^encoder_count: $k$" "$dir/navhard_enc$k.yaml" || { echo "could not set encoder_count"; exit 1; }
  # 1) predictions + official score (LoopDrive's own entry point; it refuses an existing scores/ directory)
  PYTHONPATH="$v2${PYTHONPATH:+:$PYTHONPATH}" python -m navsim.planning.script.evaluate_loopdrive \
      --config "$dir/navhard_enc$k.yaml" --data "$EVAL_LAYOUT" --dino "$DINO_WEIGHTS" \
      --checkpoint "$ckpt" --output "$dir/eval"
  mv "$dir/eval/submission.pkl" "$dir/submission.pkl"; mv "$dir/eval/scores" "$dir/scores"
  # 2) the same official scorer once more, keeping the per-scene rows with their weights
  bash "$here/score_submission.sh" "$dir/submission.pkl" "$dir/dump"
done
echo "all counts done: $out"
