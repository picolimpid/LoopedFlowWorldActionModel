# What this project has put on disk1, and when to delete it

The user's rule (2026-12-09): downloads are allowed, and are deleted when the experiments that need them are done.
Everything is under `/mnt/disk1/hanqim2/`. Paths are relative to the repository unless they start with `/`.

| Item | Path | Size | Source | Needed for | Delete when |
|---|---|---|---|---|---|
| LoopedWAM and LoopedWAM-E, LIBERO checkpoints | `models/LoopedWAM/` | 4.8 GB | huggingface.co/anhdao69/LoopedWAM (Apache-2.0); SHA-256 verified | all LIBERO-family experiments | Arms A-C are finished |
| Wan2.1 VAE and UMT5 tokenizer | `models/Wan2.1-T2V-1.3B/` | 0.5 GB | huggingface.co/Wan-AI/Wan2.1-T2V-1.3B (Apache-2.0) | image encoding | with the checkpoints |
| LIBERO code, task files and initial states | `ext/LIBERO/` | 0.64 GB | github.com/Lifelong-Robot-Learning/LIBERO (MIT) | simulation | end of project |
| LoopedWAM code | `ext/LoopedWAM/` | 1 MB | github.com/anhdao69/LoopedWAM at 51aac25 (MIT) | model code | end of project |
| Instruction embeddings: the 40 LIBERO instructions and all 1,509 other instructions of LIBERO-Plus | `data/text_cache/` | 1.6 GB | computed here | evaluation | end of project |
| Python environment (simulators, torch 2.7.1+cu128) | `/mnt/disk1/hanqim2/envs/lwam_sim` | 8.2 GB | pip | everything | end of project |
| OSMesa libraries | `/mnt/disk1/hanqim2/envs/lwam_osmesa` | 0.37 GB | conda-forge | software rendering on server01 | end of project |
| LIBERO-Plus code, task files and assets (457,675 files) | `ext/LIBERO-plus/` | 9.7 GB | github.com/sylvestf/LIBERO-plus at 4976dc3 (no licence file); assets from huggingface.co/datasets/Sylvest/LIBERO-plus (card: MIT) | Arm A (shifted scenes) | Arm A and Arm B are finished |
| ImageMagick | `/mnt/disk1/hanqim2/envs/lwam_magick` | 0.58 GB | conda-forge | LIBERO-Plus sensor-noise cases (`wand`) | with LIBERO-Plus |
| Python 3.11 for server03, and the twin env that uses it | `/mnt/disk1/hanqim2/envs/lwam_py311`, `envs/lwam_sim_s3` (links only) | 0.18 GB | conda-forge | running `lwam_sim` on server03, whose system Python is 3.12 | end of project |
| Calibration observations (5,068 queries of the fixed model on new initial states) | `data/states/fixed_k4_n2_reset7/` | 0.77 GB | computed here | Arm C fits, rewrite sessions, `lwm.skip_signal` | Arm C is finished |
| Perturbed observations (420 LIBERO-Plus cases, 11,464 queries of the fixed model) | `data/states/plus_guard_fixed_k4_n2/` | 1.7 GB | computed here | guard of the pass rule, SHIFT records of sessions | Arm C is finished |
| The action expert as float32 tensors (what an edit may replace) | `runs/original.safetensors` | 0.4 GB | exported from the checkpoint | rewrite sessions | with the checkpoints |
| `openai` Python package (with httpx) | in `envs/lwam_sim` | small | pip | the editor of rewrite sessions | end of project |
| Wan2.2-TI2V-5B (DiT, VAE, UMT5-XXL encoder) for FlowWAM | `models/Wan-AI/Wan2.2-TI2V-5B/` (its UMT5 encoder is also linked from `models/Wan2.1-T2V-1.3B/`, where the loader looks for it) | 34.2 GB | huggingface.co/Wan-AI/Wan2.2-TI2V-5B (`scripts/download_flowwam.sh`) | the FlowWAM test (user approved 2026-12-09, to run after the LIBERO queue, on the same two cards) | the FlowWAM test is finished |
| FlowWAM RoboTwin checkpoint and action statistics | `models/FlowWAM/` | 13.3 GB | huggingface.co/YixiangChen/FlowWAM (Apache-2.0) | the FlowWAM test | with it |
| FlowWAM code | `ext/FlowWAM/` | 2 MB | github.com/YixiangChen515/FlowWAM at 68abaa2 (Apache-2.0) | the FlowWAM test | with it |
| RoboTwin 2.0 code (branch `stable_2.0` at 13c3c47, the layout FlowWAM's policy package expects) with the `aloha-agilex` embodiments (0.9 GB) and objects (4.4 GB); background textures (11 GB, for `demo_randomized`, downloaded 2026-12-11) | `ext/RoboTwin/` | 16.5 GB | github.com/RoboTwin-Platform/RoboTwin; assets from its Hugging Face dataset | the FlowWAM test | with it |
| Env for the FlowWAM server (torch 2.7.1+cu128) | `/mnt/disk1/hanqim2/.conda/envs/flowwam` | 7.3 GB | pip | the FlowWAM test | with it |
| Env for RoboTwin (SAPIEN 3.0.0b1, mplib, curobo 0.7.8 built for sm_120, CUDA 12.8 compiler) | `/mnt/disk1/hanqim2/.conda/envs/robotwin` | 13 GB | pip, conda | the FlowWAM test | with it |

Planned, not downloaded yet: RoboCasa-GR1 (about 21 GB) only if Arm A reaches it. The driving data (about 41 GB for
LoopDrive on navhard) is **not** downloaded here: `driving/` holds code for a collaborator. `wand` and `scikit-image`
were added to `envs/lwam_sim` for LIBERO-Plus.

Removed so far (all 2026-12-09):
- about 6 GB of repositories cloned for the feasibility checks;
- the LIBERO-Plus archive `assets.zip` (6.4 GB) after extraction;
- `lit/pdf/` (234 arXiv PDFs, 1.8 GB): the text versions in `lit/txt/` and the notes stay, and
  `scripts/fetch_arxiv.py` fetches any of them again;
- the UMT5-XXL text encoder `models_t5_umt5-xxl-enc-bf16.pth` (11.4 GB), after every instruction of LIBERO and
  LIBERO-Plus was encoded into `data/text_cache/`; a new instruction needs `scripts/download_stage0.sh` again;
- the conda package archives this project's installs left in `/mnt/disk1/hanqim2/.conda/pkgs` (0.23 GB).
- hidden-state dumps of finished rewrite sessions (`runs/<session>/WORK/read_*.npz`, 1.9 GB and 2.0 GB) and two
  test sessions (0.4 GB): the engine recomputes any of them from the logged request.
