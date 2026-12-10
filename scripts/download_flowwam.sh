#!/usr/bin/env bash
# Weights for the FlowWAM test (user approved 2026-12-09; delete when the test is done, see docs/DOWNLOADS.md).
#   Wan2.2-TI2V-5B (DiT, VAE, UMT5-XXL encoder), 34.2 GB -> models/Wan-AI/Wan2.2-TI2V-5B
#   FlowWAM RoboTwin checkpoint and action statistics, 13.3 GB -> models/FlowWAM
# Anonymous download (no token is sent). Run on server01:  scripts/download_flowwam.sh > logs/download_flowwam.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export HF_HUB_DISABLE_TELEMETRY=1
"$LWM_PY" - <<'PY'
import os
from huggingface_hub import snapshot_download, hf_hub_download
root = os.environ['LWM_MODELS']
snapshot_download('Wan-AI/Wan2.2-TI2V-5B', local_dir=f'{root}/Wan-AI/Wan2.2-TI2V-5B', token=False, max_workers=4,
                  allow_patterns=['*.safetensors', '*.pth', '*.json', 'google/*'])
for name in ('flowwam_robotwin.safetensors', 'flowwam_robotwin_action_norm_stats.npz'):
    hf_hub_download('YixiangChen/FlowWAM', name, local_dir=f'{root}/FlowWAM', token=False)
print('DOWNLOAD_DONE')
PY
du -sh models/Wan-AI/Wan2.2-TI2V-5B models/FlowWAM
