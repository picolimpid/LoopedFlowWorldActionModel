# Feasibility: open driving WAMs on NAVSIM v2 navhard (two-stage)

Checked 2026-12-09 (repos, model cards, HF API `blobs=true`; nothing downloaded).

## Facts

| # | Fact | Source |
|---|---|---|
| 1 | **SimWAM** licence is inconsistent: LICENSE says MIT, README badge Apache-2.0, HF card `other` | github.com/H-EmbodVis/SimWAM; huggingface.co/H-EmbodVis/SimWAM |
| 2 | 5 checkpoints of 12.04 GB each; `SimWAM.pt` = NAVSIM IL | HF API H-EmbodVis/SimWAM |
| 3 | Needs Wan2.2-TI2V-5B (Apache-2.0): VAE 2.82 + T5 11.36 + DiT 20.0 = 34.2 GB (ActionDiT init uses it) | HF API Wan-AI/Wan2.2-TI2V-5B; SimWAM `configs/model/simwam_navsim.yaml` |
| 4 | No video generated at inference (isolated mask). Knob: `EVALUATION.num_inference_steps` (navhard default 20) | SimWAM README; `experiments/navsim/predict_navhard.py` |
| 5 | navhard script exists; writes one `.npy` per token, then v2 scoring | SimWAM README |
| 6 | **DriveWAM**: code Apache-2.0, no licence on the card. Checkpoint 12.48 GB, metric cache 3.17 GB, base LingBot-VA 24.4 GB | github.com/chenshi3/DriveWAM; HF chenchenshi/DriveWAM, robbyant/lingbot-va-base |
| 7 | Autoregressive with a KV cache. Flags: `--num-video-steps` 3, `--num-action-steps` 10, `--video-denoise-fraction` 0.6. Video cannot be switched off. Navtest (v1) only. Per-token PDM rows | DriveWAM `src/navsim/eval.py` |
| 8 | **UNIVERSE**: code Apache-2.0. Checkpoint 10.02 GB + full Wan2.2. Flags: `NUM_INFERENCE_STEPS` 3, `INFER_TRAJECTORY_ONLY` (video on/off). NAVSIM v1 only | github.com/xiaomi-research/universe `UNIVERSE_infer/scripts/eval_navsim_v1.sh`; HF mengmengliu1998/UNIVERSE |
| 9 | GPU memory: no README states it. Estimate ~12 GB bf16 weights, under 48 GB | sizes above |
| 10 | navhard synthetic data 38.5 GB, pre-rendered (no renderer). CC BY-NC-SA 4.0, not gated; no account needed (nuPlan licence applies). Maps 0.97 GB | navsim `download/download_navhard_two_stage.sh`, `docs/install.md`; HF OpenDriveLab/OpenScene |
| 11 | Stage one uses the `test` split: cameras 127.9 GB (32 tars), logs 0.5 GB | navsim `docs/splits.md`; SimWAM `predict_navhard.py` L115 |
| 12 | 5,912 tokens (stage one + synthetic), so ~5.9k model calls; scoring writes an evaluation CSV | navsim `scene_filter/navhard_two_stage.yaml`, `docs/metrics.md` |
| 13 | **LoopDrive**: code and 29 checkpoints (~85 MB each, incl. navhard) are public; no licence found. A DrivoR planner with 4 cameras, not a WAM | github.com/AFARI-Research/LoopDrive; HF AFARI-Research/LoopDrive |
| 14 | Trained with sampled loop counts: `--variant s/main/l/max` = 8/10/12/15 encoder loops at inference | arXiv 2612.06316 Sec. L; LoopDrive `evaluate_loopdrive.py` |
| 15 | **ReactBench-AD**: ReactNAV is on HF, 41.6 GB, CC BY-NC-SA, not gated, and needs your own navtest. ReactPAI must be regenerated after accepting the NVIDIA PhysicalAI-AV licence | github.com/niktheod/reactbench-ad; HF niktheod/reactbench-ad |
| 16 | **WOD-E2E**: the download page requires Google sign-in and Waymo licence acceptance | waymo.com/open/download |

## Blockers

- Only SimWAM runs navhard as released. DriveWAM and UNIVERSE (the models with video/KV loops, Q2) need a port.
- SimWAM's only inference loop is L1 (action steps).
- The test cameras (128 GB, all 8 cameras) dominate the download, though SimWAM uses only CAM_F0.
- The SimWAM licence is ambiguous; all data is non-commercial.
- GPU memory is unmeasured. Set `NPROC_PER_NODE=1` (default 2).
- DriveWAM's torch is cu126, so server03 (sm_120) needs cu128. Server01 needs no EGL/Vulkan.

## Start with

**SimWAM + navhard_two_stage on one A6000.** Download ≈ **214 GB**: checkpoint 12.0 + Wan2.2 34.2 + navhard 38.5 + test cameras 127.9 + logs 0.5 + maps 1.0. LoopDrive (+0.2 GB, same data) is the native-L4 control.

**Verdict:** possible with work: SimWAM+navhard runs as released (action-step knob only, ~214 GB); video/KV loops need DriveWAM or UNIVERSE ported to navhard.
