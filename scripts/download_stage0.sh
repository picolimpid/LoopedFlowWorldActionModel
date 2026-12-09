#!/usr/bin/env bash
# Downloads for Stage 0 (LIBERO): LoopedWAM and LoopedWAM-E checkpoints, the Wan2.1 VAE and text encoder.
# Usage: scripts/download_stage0.sh <target dir>      (about 17 GB; resumes partial files)
set -u
T=${1:?target directory}
get() {  # repo, file, subdir
  mkdir -p "$T/$3/$(dirname "$2")"
  curl -sS -L --retry 5 -C - -o "$T/$3/$2" "https://huggingface.co/$1/resolve/main/$2" || echo "FAILED $1 $2"
}
for f in SHA256SUMS libero/LoopedWAM/dataset_stats.json libero/LoopedWAM/policy.pt \
         libero/LoopedWAM-E/dataset_stats.json libero/LoopedWAM-E/policy.pt; do
  get anhdao69/LoopedWAM "$f" LoopedWAM
done
for f in Wan2.1_VAE.pth google/umt5-xxl/special_tokens_map.json google/umt5-xxl/spiece.model \
         google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json models_t5_umt5-xxl-enc-bf16.pth; do
  get Wan-AI/Wan2.1-T2V-1.3B "$f" Wan2.1-T2V-1.3B
done
echo DOWNLOAD_DONE
