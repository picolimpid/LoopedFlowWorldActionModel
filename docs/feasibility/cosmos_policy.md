# Cosmos Policy: feasibility check

Checked on 2026-12-09 against the repository, the model cards, the Hugging Face API, the issue tracker and the
paper's HTML. Nothing was installed or run, and no weights or datasets were downloaded. Every statement about
behaviour therefore comes from reading code and documents, not from a test.

**Verdict: possible with work.** The code and all four checkpoints are public, and the model needs 7 to 10 GB of
GPU memory, so one A6000 is enough. Four pieces of work stand before a first run:

1. Build the environment by hand (Python 3.10, torch 2.7.0+cu128). The repository documents Docker only, and we
   cannot use Docker.
2. Get the VAE weights. The code downloads them from a gated NVIDIA repository. Either accept its terms with a
   Hugging Face account, or point the config at the identical file in an ungated repository.
3. Render the simulator without server01's GPUs: software rendering on server01, or run on server03.
4. Add per-state control of the loops. Today every loop setting is a command-line constant for a whole run.

Planning mode runs on the LIBERO and RoboCasa checkpoints through flags. NVIDIA released a planning checkpoint,
and reported planning results, only for the real ALOHA robot.

## How sources are cited

- `R/<path>:<lines>`: a file of https://github.com/NVlabs/cosmos-policy at commit
  18a2accadf4e7a3531e56754102af5a24d2316da, the head of `main`. Full URL:
  `https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/<path>`.
- `HF-API <id>`: `https://huggingface.co/api/models/<id>?blobs=true` (datasets: `/api/datasets/<id>?blobs=true`).
- `CARD <id>`: `https://huggingface.co/<id>/raw/main/README.md`.
- `PAPER`: https://arxiv.org/html/2601.16163 (version 1, 2026-01-22).
- `ISSUE #n`: https://github.com/NVlabs/cosmos-policy/issues/n, read through the GitHub API lists
  `https://api.github.com/repos/NVlabs/cosmos-policy/issues` and `.../issues/comments`.
- `LR/<path>`: a file of https://github.com/huggingface/lerobot, branch `main` at
  ee71fefc172ed602244aff906c204e16332dfbf5 (`https://raw.githubusercontent.com/huggingface/lerobot/main/<path>`).
- `local`: a command run on server01 today.

"Evaluation" below means one forward pass of the 2B diffusion transformer. "Direct mode" is the policy without
planning.

## Facts

### 1. Code and licences

| Fact | Source |
|---|---|
| The repository is public. The last code push was 2026-01-23, one day after release. 899 stars, 18 open issues and pull requests. | https://api.github.com/repos/NVlabs/cosmos-policy; `git ls-remote` |
| The code licence is Apache-2.0. Two config files still carry an "NVIDIA proprietary ... strictly confidential" header. | R/LICENSE; R/cosmos_policy/config/config.py:1-13; R/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py:1-13 |
| The checkpoints are under the NVIDIA One-Way Noncommercial License (NSCLv1): non-commercial use only. | CARD nvidia/Cosmos-Policy-LIBERO-Predict2-2B |

### 2. Checkpoints and other downloads

| Fact | Source |
|---|---|
| `nvidia/Cosmos-Policy-LIBERO-Predict2-2B`: not gated, 3.96 GB. Weights `.pt` 3.91 GB, T5 text embeddings of the benchmark instructions 0.04 GB, action statistics, config. | HF-API |
| `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B`: not gated, 4.38 GB. Weights 3.91 GB, T5 embeddings 0.46 GB. | HF-API |
| `nvidia/Cosmos-Policy-ALOHA-Predict2-2B` and `nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B`: not gated, 3.92 GB each. They are for a real robot; the repository has no ALOHA simulator. | HF-API; R/ALOHA.md |
| The VAE ("tokenizer") is not in the checkpoint repositories. The code fetches `tokenizer/tokenizer.pth` (0.51 GB) from `nvidia/Cosmos-Predict2-2B-Video2World`, which is gated (click-through, NVIDIA Open Model License). Without access, loading stops with a 401 error. | R/cosmos_policy/config/defaults/tokenizer.py:27; HF-API nvidia/Cosmos-Predict2-2B-Video2World; ISSUE #26 |
| The same file, byte for byte, is `Wan2.1_VAE.pth` in `Wan-AI/Wan2.1-T2V-1.3B`: same size (507,609,880 bytes) and same SHA-256 (`38071ab5...fd981`). That repository is not gated and is Apache-2.0. The loader accepts a local path. | HF-API Wan-AI/Wan2.1-T2V-1.3B; R/cosmos_policy/_src/imaginaire/utils/checkpoint_db.py:937-955 |
| By code reading, loading any config also downloads two files a benchmark run never uses: the base video model (3.91 GB, same gated repository) and the ALOHA policy (3.91 GB). The experiment config calls the downloader when it is imported. Issue #26 reports only the tokenizer request failing, so this is unconfirmed. | R/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py:148,404-405; R/cosmos_policy/config/config_v2.py (`make_config_v2`); ISSUE #26 |
| The T5-11B text encoder is needed only for an instruction that is missing from the shipped embedding file. | R/cosmos_policy/experiments/robot/cosmos_utils.py:387; R/cosmos_policy/_src/predict2/inference/get_t5_emb.py |
| The `.pt` checkpoint and the `.pkl` embeddings are read with Python pickle (`weights_only=False`), which can run code stored in the file. They come from NVIDIA's own repositories. | R/cosmos_policy/_src/predict2/utils/model_loader.py:228; R/cosmos_policy/experiments/robot/cosmos_utils.py:366 |
| Training data, not needed for inference and none of it gated: `nvidia/LIBERO-Cosmos-Policy` 27.6 GB, `nvidia/RoboCasa-Cosmos-Policy` 187.6 GB, `nvidia/ALOHA-Cosmos-Policy` 0.66 GB. The LIBERO set includes `all_episodes/` (12.7 GB): every demonstration replayed in the simulator, one file per episode, labelled success or failure. | HF-API (datasets); https://huggingface.co/datasets/nvidia/LIBERO-Cosmos-Policy/raw/main/README.md |
| Training is outside our budget: 64 H100 for about 48 hours (LIBERO), 32 H100 for about 48 hours (RoboCasa), 8 H100 for the ALOHA planning checkpoint. | CARD (LIBERO, RoboCasa, ALOHA planning) |

### 3. Model and released inference settings

| Fact | Source |
|---|---|
| The network is the 2B Cosmos-Predict2 diffusion transformer, unchanged: 28 separate blocks, width 2048, 16 heads, cross-attention to T5 text embeddings. No block shares weights with another. | R/cosmos_policy/_src/predict2/configs/video2world/defaults/net.py; R/cosmos_policy/_src/predict2/networks/minimal_v4_dit.py:1530-1543 |
| Actions, robot state and value are written into latent video frames. LIBERO uses 9 latent frames (blank, robot state, wrist image, main image, action chunk, future robot state, future wrist image, future main image, value); the first 4 are clean inputs. RoboCasa uses 11 frames, the first 5 clean. | R/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py:116-123,236-240 |
| Images are 224x224 and the latent is 28x28 per frame. With a patch size of 2 that is 196 tokens per frame: 1764 tokens for LIBERO and 2156 for RoboCasa (derived). | same file :140; R/cosmos_policy/experiments/robot/cosmos_utils.py:1113-1121 |
| Denoising steps: 5 for LIBERO and RoboCasa, 10 for ALOHA. The flag is `--num_denoising_steps_action`, and the model card says "configurable without retraining". In direct mode the one count covers the action, future-state and value frames together. | R/cosmos_policy/experiments/robot/libero/run_libero_eval.py:207-209; R/LIBERO.md; CARD (LIBERO) |
| The step count equals the number of evaluations: the sampler runs steps-1 solver steps and one final denoise, and 1 step is a single denoise from the highest noise level. Noise runs from sigma 80 down to 4. There is no classifier-free guidance. | R/cosmos_policy/modules/cosmos_sampler.py:85-93,125-136; R/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py:192-193; R/cosmos_policy/models/policy_video2world_model.py |
| Action chunk and replan interval: LIBERO predicts 16 actions and executes 16; RoboCasa predicts 32 and executes 16; ALOHA predicts 50 and executes 50. The interval is the flag `--num_open_loop_steps`. | R/cosmos_policy/experiments/robot/libero/run_libero_eval.py:215-216; R/cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py:182-183; R/cosmos_policy/experiments/robot/aloha/deploy.py |
| Each chunk is generated from the current observation alone. Nothing is carried over from the previous chunk and no key/value cache exists. Every step runs all frames, clean ones included, through full bidirectional attention. | R/cosmos_policy/experiments/robot/cosmos_utils.py:851-1237 (`get_action`); R/cosmos_policy/models/policy_video2world_model.py (`denoise`) |
| The authors' own ablation: RoboCasa success is 67.1% with 5 steps and 66.4% with 1 step. Latency on one H100 is 0.61 s per chunk with 5 steps, 0.16 s with 1 step and 0.95 s with 10 steps. | PAPER, Table 5 and Appendix A.4.2 |

### 4. Planning mode

| Fact | Source |
|---|---|
| What it does: sample N action chunks with different seeds. For each, a second diffusion pass predicts the future state that the chunk leads to, and a third predicts the value of that state. The chunk with the highest value is executed. Ensembles (3 future states, 5 values each) and a deeper search are optional. | R/cosmos_policy/experiments/robot/libero/run_libero_eval.py:439-560; R/cosmos_policy/experiments/robot/cosmos_utils.py:1239-1560 |
| The flags exist in both simulator scripts (`--num_queries_best_of_n`, `--ar_future_prediction`, `--ar_value_prediction`, ensemble sizes, `--search_depth`). Without a planning checkpoint the base checkpoint acts as its own world model and value function. Search depth above 1 is implemented in the RoboCasa script and in the multi-GPU worker, not in the single-GPU LIBERO path. | R/cosmos_policy/experiments/robot/libero/run_libero_eval.py:192-236,470-520; R/cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py:198-203,557-559 |
| A planning checkpoint exists for ALOHA only. It was fine-tuned on 648 policy rollouts that are not released. There is no planning config or checkpoint for LIBERO or RoboCasa. | CARD nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B; R/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py:375-459 |
| The paper's planning results cover two hard ALOHA tasks: +12.5 points of average score. It states that training on demonstrations alone is not enough for effective planning, and it gives no planning numbers for LIBERO or RoboCasa. | PAPER, Sections 4.3 and 5.3 |
| Cost in the paper: N=8 on 8 H100 in parallel takes 4.9 s per chunk, against 0.95 s for direct mode on one H100. Memory is 10 GB per GPU. | PAPER, Appendix A.4.2; R/README.md:14-16 |
| Cost counted from the code: ensemble members use different step counts (3 future states: 1, 3, 5; 5 values: 1, 2, 3, 4, 5). The ALOHA recipe is 10 + 9 + 45 = 64 evaluations per candidate, 512 for N=8, against 10 in direct mode. With the script defaults (5, 1, 1 steps, no ensembles) it is 7 per candidate. | R/cosmos_policy/experiments/robot/cosmos_utils.py:1329-1333,1482-1484; R/cosmos_policy/experiments/robot/aloha/deploy.py; counts derived |
| The only planning numbers for RoboCasa are a third party's: 60.8% without and 65.8% with planning, 20 episodes per task. Per task the change runs from -15 to +85 points (CloseSingleDoor 10% to 95%). With 480 episodes per arm, 5 points is about 1.6 standard errors (my calculation). | ISSUE #24, comment of 2026-05-07 |
| An open, unanswered issue reports that different seeds give nearly identical action proposals on the RoboCasa and ALOHA checkpoints. | ISSUE #12 |

### 5. Evaluation

| Fact | Source |
|---|---|
| LIBERO: one command per suite, 10 tasks x 50 episodes = 500 episodes. The paper protocol is 4 suites x 3 seeds = 6000 episodes. Episodes end after 220 to 520 steps plus 10 wait steps. Scoring is local (the simulator's success check); there is no evaluation server. | R/LIBERO.md; R/cosmos_policy/experiments/robot/libero/run_libero_eval.py:172-177,244,394-395; CARD (LIBERO) |
| RoboCasa: one command per task, 24 tasks x 50 episodes (5 test scenes x 10), 3 seeds = 3600 episodes. Held-out objects, limits of 300 to 1000 steps, three 224x224 cameras. Scoring is local. | R/ROBOCASA.md; R/cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py:115-144,212-217,341-345; CARD (RoboCasa) |
| Published results: LIBERO 98.1 / 100.0 / 98.2 / 97.6, average 98.5%. RoboCasa 67.1%. | CARD (LIBERO, RoboCasa) |
| The repository gives no runtime. One user reports almost 6 hours for the 500-episode LIBERO-10 run, hardware not stated. That is about 43 s per episode. | ISSUE #23 |
| The results were produced on an H100 with PyTorch 2.7.0. The guide says results "may vary slightly" with a different PyTorch version or different hardware. | R/LIBERO.md:80; R/ROBOCASA.md:87 |
| LIBERO simulator: PyPI `libero` 0.1.1 with robosuite 1.4.0 and MuJoCo 3.3.2. On first use it downloads 0.42 GB of assets into `~/.cache/libero`, and its first import asks a question on standard input unless a config file exists. `LIBERO_CONFIG_PATH` moves the config directory. | https://pypi.org/pypi/libero/0.1.1/json and its source archive (`libero/libero/__init__.py`, `libero/libero/utils/download_utils.py`); HF-API jadechoghari/libero-assets; R/uv.lock |
| RoboCasa simulator: the fork `moojink/robocasa-cosmos-policy` with robosuite 1.5.1 and MuJoCo 3.2.6, plus about 5 GB of assets fetched by an interactive script. The fork pins numpy 1.23.3, while this repository forces numpy 2 or later. | R/ROBOCASA.md; https://raw.githubusercontent.com/moojink/robocasa-cosmos-policy/main/robocasa/scripts/download_kitchen_assets.py; https://raw.githubusercontent.com/moojink/robocasa-cosmos-policy/main/setup.py; R/pyproject.toml:229 |
| Both simulators render with MuJoCo offscreen rendering (EGL or OSMesa), not Vulkan. The repository sets no `MUJOCO_GL`. | R/cosmos_policy/experiments/robot/libero/libero_utils.py; R/cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py:345 |

### 6. Dependencies and our hardware

| Fact | Source |
|---|---|
| Setup is documented for Docker only (image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`). Inside it the install is `uv sync --extra cu128 --group libero --python 3.10`. | R/SETUP.md; R/docker/Dockerfile:16-42; R/LIBERO.md |
| Pins: torch 2.7.0 with CUDA 12.8, flash-attn 2.7.3, natten 0.21.0, transformer-engine 2.2.0, xformers, megatron-core, transformers 4.57.1. A second set uses torch 2.9.0 with CUDA 13.0. | R/pyproject.toml:152-191 |
| flash-attn, natten and transformer-engine come as prebuilt Python 3.10 wheels from an NVIDIA index, so nothing has to be compiled. The network imports Transformer Engine unconditionally. | R/pyproject.toml:265-272; https://nvidia-cosmos.github.io/cosmos-dependencies/v1.2.0/cu128_torch27/simple/flash-attn/; R/cosmos_policy/_src/predict2/networks/minimal_v4_dit.py:36 |
| GPU memory: 6.8 GB (LIBERO), 8.9 GB (RoboCasa), 10 GB with planning. NVIDIA tested on H100 and A100, in bfloat16 only. A third party ran a LIBERO episode on an L4. | R/README.md:9-16; CARD (LIBERO); ISSUE #26 |
| Attention backend: a GPU of compute capability 8.0 or higher, other than 9.0, 10.0 and 10.3, gets flash-attn 2 first, then cuDNN, then natten. The A6000 (8.6) and the RTX PRO 6000 Blackwell (12.0) both take this branch. | R/cosmos_policy/_src/imaginaire/attention/backends.py:107-146; R/cosmos_policy/_src/imaginaire/attention/utils/__init__.py:31-44 |
| server01: 10 x A6000 (49 GB), driver 550.163.01. Only Mesa EGL is installed: no NVIDIA EGL and no OSMesa library. The user is not in the docker group. | local (`nvidia-smi`, `ldconfig -p`, `id`) |
| server01 has a `uv` binary at `/mnt/disk1/hanqim2/envs/scijev-boot/bin/uv` and a uv-managed CPython 3.10.22 under `/mnt/disk1/hanqim2/.uv/python/`. disk1 has 877 GB free (96% used). | local (`find`, `ls`, `df`) |

### 7. Cosmos3 policies in LeRobot (the newer alternative)

| Fact | Source |
|---|---|
| `lerobot/Cosmos3-Nano-Policy-LIBERO`: not gated, 32.96 GB, OpenMDW 1.1 licence, 16.5B parameters (36 layers, width 4096). `lerobot/Cosmos3-Edge-Policy-LIBERO`: not gated, 9.15 GB, same licence, 4.6B parameters (28 layers, width 2048). Both were created on 2026-11-03. | HF-API (both); CARD (both); LR/docs/source/cosmos3.mdx |
| Released inference settings, the same for both: UniPC solver with 30 steps (`num_inference_steps`), no classifier-free guidance (`guidance_scale` 1.0), `sampling_shift` 5.0, a chunk of 16 actions, all executed (`chunk_size` 16, `n_action_steps` 16), two 256x256 cameras, video and actions denoised together on one schedule. | https://huggingface.co/lerobot/Cosmos3-Nano-Policy-LIBERO/raw/main/config.json; https://huggingface.co/lerobot/Cosmos3-Edge-Policy-LIBERO/raw/main/config.json |
| These are plain config fields. The command line is applied on top of the stored config, as the guide does for `--policy.dtype`, so `--policy.num_inference_steps` should work the same way (not tested). Only UniPC and the joint video-and-action mode are implemented. | LR/src/lerobot/policies/cosmos3/configuration_cosmos3.py:336-337,406-421,463-484; LR/docs/source/cosmos3.mdx |
| Results on 500 episodes per suite: Nano 98.0 / 99.4 / 97.4 / 96.8, average 97.90%; Edge 98.6 / 99.4 / 97.2 / 96.6, average 97.95%. | CARD lerobot/Cosmos3-Nano-Policy-LIBERO; LR/docs/source/cosmos3.mdx |
| Evaluation memory in bfloat16 with 10 parallel environments, measured on an 80 GB A800: 39 GB (Nano), 15 GB (Edge). No latency figure is published. | LR/docs/source/cosmos3.mdx, "Hardware requirements" |
| The published results were measured with MuJoCo 2.3.7, installed over the 3.8.1 of the LeRobot lock file ("MuJoCo 3.x changes the outcome of contact rich LIBERO tasks"), with `MUJOCO_GL=egl` on an NVIDIA GPU. The card used PyTorch 2.11.0+cu128 and plain PyTorch attention; no custom CUDA extension is required. Cosmos Policy evaluates LIBERO on MuJoCo 3.3.2, so the two success rates come from different simulator versions. | CARD lerobot/Cosmos3-Nano-Policy-LIBERO; LR/docs/source/cosmos3.mdx; R/pyproject.toml:122 |
| By code reading, the text pathway never sees the noisy tokens or the timestep, yet all 30 solver steps recompute it. No key/value cache exists. | LR/src/lerobot/policies/cosmos3/modeling_cosmos3.py:1582-1634,1660-1696,1726-1815 |

## Loop knobs

Settable today from the command line, with no retraining:

- Denoising steps per chunk (the project's loop type L1): `--num_denoising_steps_action` (5 by default; 1 works,
  see section 3).
- Replan interval (loop type L3): `--num_open_loop_steps`, from 1 up to the chunk size. The script prints a
  warning when it differs from the chunk size. The chunk size itself is fixed by training.
- Planning: on or off, number of candidates (`--num_queries_best_of_n`), steps of the world-model and value passes
  (`--num_denoising_steps_future_state`, `--num_denoising_steps_value`), ensemble sizes, value aggregation rule,
  search depth (RoboCasa), and extra sampling noise (`--use_variance_scale`).
- Cosmos3 in LeRobot: `num_inference_steps` (30), `sampling_shift`, `n_action_steps`.

Free signal: in direct mode every chunk already comes with a value estimate and predicted future images.

Needs a small code change:

- A per-state choice of any knob above. The episode loops in `run_libero_eval.py` and `run_robocasa_eval.py`
  read each setting once for the whole run.
- Skipping the VAE decode of the predicted future images, which serve only the saved videos.
- Any reuse across denoising steps or across chunks (no cache exists to switch on).

Not available in this model: chunk-by-chunk generation with a key/value cache (loop type L2), and weight-tied
blocks (loop type L4).

## Blockers and work

1. **No Docker.** Build a Python 3.10 environment on disk1 with the existing `uv` binary, and keep the uv cache,
   the environment and the Hugging Face cache on disk1. The system packages in the Dockerfile cannot be installed
   without root; the Mesa EGL library is already present.
2. **Gated VAE file.** The user accepts the terms of `nvidia/Cosmos-Predict2-2B-Video2World` on Hugging Face, or
   we download the identical `Wan2.1_VAE.pth` and set `vae_pth` to the local path. In the second case the two
   import-time download lines in the experiment config also have to be replaced by plain strings.
3. **Rendering.** server01 has no NVIDIA EGL. Use Mesa software rendering there (slower, and the images differ
   slightly from GPU rendering), or run the evaluation on server03, where the limit is two cards and no card may
   be held idle. torch 2.7.0+cu128 is a CUDA 12.8 build, which those cards require.
4. **Root disk.** Put the LIBERO assets inside the installed package on disk1 and set `LIBERO_CONFIG_PATH`,
   otherwise the package writes to `~/.cache/libero` and `~/.libero` and waits for keyboard input. Run from a
   disk1 directory: rollout videos go to `./rollouts`.
5. **RoboCasa extras.** Install the fork, fetch about 5 GB of assets with an interactive script, and settle the
   numpy pin conflict.
6. **Baseline first.** NVIDIA's numbers are from H100. Measure direct mode on our cards before comparing anything.
7. **Planning on simulators is unvalidated by the authors.** No planning checkpoint, no published numbers, and a
   report that candidates lack diversity. A planning checkpoint of our own would need rollout collection and
   fine-tuning, which is outside the budget.
8. **Licence.** The weights are non-commercial. That suits research use; the user should confirm.

## Cost estimates

Published figures are marked; the rest are my estimates and were not measured.

- **Disk.** LIBERO only: 4.0 GB checkpoint + 0.5 GB VAE + 0.4 GB assets, plus an environment of about 10 to 15 GB
  (estimate). RoboCasa adds 4.4 GB and about 5 GB of assets. If the import-time downloads are left in, add 7.8 GB.
  Cosmos3 adds 33 GB (Nano) or 9.2 GB (Edge) and a LeRobot environment.
- **GPU memory.** 6.8 to 10 GB per process (published), so several processes fit on one 48 GB card. Cosmos3
  with 10 environments: 39 GB (Nano) and 15 GB (Edge), published, measured on an 80 GB card.
- **Time per chunk.** 0.61 s with 5 steps and 0.16 s with 1 step on an H100 (published). Expect an A6000 to be
  2 to 4 times slower (estimate).
- **LIBERO.** About 43 s per episode in the one user report, so about 6 hours per 500-episode suite for LIBERO-10
  and less for the three shorter suites. All four suites for one seed: roughly 15 GPU-hours at that speed, and
  up to about 30 on an A6000 (estimate).
- **RoboCasa.** No runtime is published. With up to 63 chunks per episode and a slower simulator, expect 1 to 3
  minutes per episode: 20 to 60 GPU-hours for the 1200 episodes of one seed (estimate).
- **Planning.** The ALOHA recipe costs about 50 times the direct mode per chunk (derived from the code). On a
  single GPU that is about 40 s per chunk on an H100 (8 x 4.9 s), which rules out full-benchmark planning runs.
  A reduced setting such as 4 candidates without ensembles costs 6 to 12 times the direct mode.

## What this means for the project

- **Denoising steps are a weak lever here.** The model already uses 5 steps, and the authors' 1-step run loses
  0.7 points on RoboCasa. A per-state step decision has at most that much to recover on average. Per-task
  1-step results are not published.
- **Planning is the loop with headroom.** It costs 7 to 64 evaluations per candidate, against 5 for a direct
  chunk, and the one per-task table shows changes from -15 to +85 points. Deciding when to plan, and with how many
  candidates, is the natural use of a fast decision model. The free value estimate is a ready input for it.
- **LIBERO is saturated** at 98.5%. It can show that a cheaper setting loses nothing, not that a setting gains.
  RoboCasa has spread: 10% to 100% per task in the third-party table.
- **Key/value reuse.** The clean input frames are 44% of the tokens (784 of 1764 on LIBERO) and are reprocessed
  in every step. Attention is bidirectional, so reusing them would be an approximation, not an exact cache.
- **Weight edits.** The model is an ordinary 28-block transformer in a single file, so gradient-free edits are
  possible. The small 5-step to 1-step gap leaves little for them to win on steps.

## Not verified

- Nothing was installed or timed. All speeds on our cards are estimates.
- Whether the prebuilt flash-attn 2.7.3 wheel runs on the Blackwell cards.
- Whether MuJoCo renders through Mesa EGL on server01.
- Whether the import-time downloads in section 2 really happen.
- How `uv` resolves the numpy conflict with the RoboCasa fork.
- The download size of T5-11B.
