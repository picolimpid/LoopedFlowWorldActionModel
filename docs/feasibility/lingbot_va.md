# LingBot-VA: feasibility check

Checked 2026-12-09 against the repositories, model cards and issue trackers. Nothing was installed, no weights or
datasets were downloaded, and no GPU job was run. Entries marked *(computed)* or *(estimate)* are derived here; no
source reports them.

**Verdict: possible with work.** The code and weights are public (Apache-2.0, not gated), the model fits one
RTX A6000 48 GB, and the denoising, KV-cache and chunk settings are inference-time options. The work: build the env
(nothing is installed), set up headless LIBERO rendering, move the text encoder off the CPU, and install LIBERO-Plus
without root. Official weights cover only LIBERO-Long, so LIBERO-Plus is limited to its 2,519 Long variants unless
unofficial checkpoints are used.

Source keys:
- **R** = https://github.com/Robbyant/lingbot-va at commit 7c6ffa9 (2026-07-10). **R#N** = issue or PR N there.
- **L** = https://github.com/huggingface/lerobot at commit ee71fef (2026-12-09, version 0.7.1). **L#N** = PR N there.
- **HF:id** = https://huggingface.co/id (model card, files, and `https://huggingface.co/api/models/id?blobs=true`).
- **lit/** = `/mnt/disk1/hanqim2/loopworldmodel/lit/txt/`.

## Facts

| # | Fact | Source |
|---|------|--------|
| | **Code and checkpoints** | |
| 1 | The official code is public under Apache-2.0 (2,010 stars, 78 open issues, last push 2026-07-09). It contains the inference server, the LIBERO and RoboTwin evaluation clients and the post-training code. | https://api.github.com/repos/Robbyant/lingbot-va; R `LICENSE.txt`, `README.md` |
| 2 | The released weights are a shared backbone: video and action tokens go through the same 30 blocks. The paper's two-stream (MoT) version is unreleased, and LingBot-VA 2.0 is a paper only. | R `wan_va/modules/model.py`; R `README.md` (News, 2026-01-29); R#10, R#48, R#114 |
| 3 | LeRobot has a native port (`policy.type=lingbot_va`) since release 0.6.0. Release 0.7.0 needs Python >= 3.12, torch >= 2.7 and transformers 5.22.x. | https://pypi.org/pypi/lerobot/0.7.0/json; L `pyproject.toml`; L `src/lerobot/policies/lingbot_va/` |
| 4 | `lerobot/lingbot_va_libero_long`, `lerobot/lingbot_va_robotwin` and `lerobot/lingbot_va_base` are public, not gated, Apache-2.0, 10.18 GB each (transformer only). The frozen VAE (2.82 GB), UMT5-XXL text encoder (11.36 GB) and tokenizer come from the matching `robbyant/` repo. | HF:lerobot/lingbot_va_libero_long (also `config.json`); HF:lerobot/lingbot_va_robotwin; HF:lerobot/lingbot_va_base |
| 5 | `robbyant/lingbot-va-posttrain-libero-long`, `robbyant/lingbot-va-posttrain-robotwin` and `robbyant/lingbot-va-base` are public, not gated, Apache-2.0, 24.38 GB each. Their VAE and UMT5 files have identical SHA-256, so one 14.2 GB copy serves all checkpoints. | HF:robbyant/lingbot-va-posttrain-libero-long; HF:robbyant/lingbot-va-posttrain-robotwin; HF:robbyant/lingbot-va-base |
| 6 | For LIBERO, only the LIBERO-Long (`libero_10`) checkpoint is official. Spatial, Object and Goal exist only as community uploads, e.g. `JunhaoWu7/lingbot-va-libero-{spatial,object,goal}` (10.18 GB each; the Spatial card reports 95.3%). | R#75; R `README.md`; HF:JunhaoWu7/lingbot-va-libero-spatial |
| | **Released inference settings** | |
| 7 | LIBERO: 128x128, two cameras, 20 video steps, 50 action steps, guidance 5 on video and 1 on action, `snr_shift` 5.0, `action_snr_shift` 0.05, `frame_chunk_size` 4 x `action_per_frame` 4 = 16 actions per chunk, `attn_window` 30. Partial denoising is off (`video_exec_step = -1`). | R `wan_va/configs/va_libero_cfg.py`; HF:lerobot/lingbot_va_libero_long `config.json` |
| 8 | RoboTwin: 256x320, three cameras, 25 video and 50 action steps, 2 x 16 = 32 actions per chunk, `attn_window` 72, `action_snr_shift` 1.0. The real-robot configs use 5 video and 10 action steps. | R `wan_va/configs/va_robotwin_cfg.py`, `va_franka_cfg.py`, `va_demo_cfg.py` |
| 9 | The paper's setting (3 video steps to s = 0.6, 10 action steps) is not what the simulation checkpoints run with. The authors: "We use 3 steps for real world experiment and 25 steps for simulator." The paper's video setting equals `num_inference_steps=5, video_exec_step=3` *(computed from the scheduler)*. | R `LingBot_VA_paper.pdf` Sec. 4.2; R#16; R#92 (unanswered); R `wan_va/utils/scheduler.py` |
| 10 | One chunk on LIBERO costs 21 video passes + 51 action passes + 2 cache-refresh passes = 74 passes through the 30-block transformer at batch 2; 79 on RoboTwin *(computed)*. | R `wan_va/wan_va_server.py` (`_infer`, `_compute_kv_cache`) |
| 11 | Replanning: the whole chunk is executed open-loop, 16 environment steps on LIBERO (12 for the first chunk) and 32 on RoboTwin. Then the frames observed during execution and the executed actions are encoded and passed through the transformer twice; their K/V replace the predicted ones in the cache. | R `evaluation/libero/client.py` lines 98-124; R `wan_va/wan_va_server.py` |
| 12 | The KV cache holds `attn_window // 2` chunks, first in, first out. LIBERO: 15 chunks = 2,160 token slots = 240 environment steps. RoboTwin: 36 chunks = 9,792 slots. | R `wan_va/modules/model.py` (`create_empty_cache`, `allocate_slots`, `clear_pred_cache`) |
| 13 | Training randomised the chunk size over 1-4 frames and the attention window over 4-64, and added noise to the video history with probability 0.5, drawn from the lower-noise half of the schedule. | R `wan_va/train.py` lines 192-196 and 245-246 |
| | **Memory and latency** | |
| 14 | GPU memory: about 18 GB (image-to-video-action) to 24 GB (RoboTwin evaluation) with the VAE and text encoder on the CPU, and 32 GB with everything on the GPU. Measured peaks: 20.2 GB on an RTX 4090 and 18.9 GiB in the Light-WAM paper. | R `README.md`; R#22; R#99; L `docs/source/lingbot_va.mdx`; lit/2606.08242.txt |
| 15 | Latency per call measured by others: 3.40 s on a TITAN RTX (LIBERO; FGA-WAM, which counts 10 steps x 30 blocks per call), 4.13 s median on an H100 (LIBERO; FAR), 5.23 s with the RoboTwin settings against 0.48 s with 3 + 5 steps (robustness study), 8.1 s on an L40S (RoboTwin, 75 steps; Flash-WAM). | lit/2612.12151.txt; lit/2612.07966.txt; https://arxiv.org/abs/2603.22078 (v5, Table 5); lit/2606.05254.txt |
| 16 | The only LIBERO timing of the LeRobot port: three `libero_10` episodes (264-298 steps) took 399 s on an AMD Radeon AI PRO R9700, including one 110.5 s text encoding on the CPU. That is about 96 s per episode and 5.3 s per chunk *(computed)*. LeRobot encodes the prompt again at every episode reset. | L#5443 (open); L `src/lerobot/policies/lingbot_va/modeling_lingbot_va.py` (`reset`) |
| | **Evaluation and reported results** | |
| 17 | Official evaluation is a websocket server plus a client: `libero_10`, 10 tasks x 50 episodes, at most 800 steps, one JSON success rate and one mp4 per task. LeRobot: `lerobot-eval --policy.path=lerobot/lingbot_va_libero_long --env.type=libero --env.task=libero_10 --env.observation_height=128 --env.observation_width=128 --eval.n_episodes=50 --eval.batch_size=1`, at most 520 steps, one environment at a time. | R `evaluation/libero/launch_server.sh`, `launch_client.sh`, `client.py`; L `docs/source/lingbot_va.mdx`; L `src/lerobot/sim/integrations/libero.py` |
| 18 | LIBERO success reported by the authors: 98.5 / 99.6 / 97.2 / 98.5 for Spatial / Object / Goal / Long. For the public Long checkpoint others got 96% (48/50, LeRobot port), 97.2% (486/500, official scripts) and about 97% under OSMesa software rendering. | R `README.md`; L#3731; R#112; R#121 |
| 19 | LIBERO-Plus: FGA-WAM reports 82.2% for dense LingBot-VA over all variants (Camera 69.9, Robot 89.0, Language 87.5, Light 91.3, Background 81.3, Noise 77.6, Layout 81.5), using "a per-suite checkpoint" for each suite. It does not say where the Spatial, Object and Goal checkpoints come from, and its text gives no code link. | lit/2612.12151.txt lines 428 and 970-971 |
| 20 | No other LIBERO-Plus number for LingBot-VA holds up. The LIBERO-Plus leaderboard has no row for it. The robustness study tests it only on RoboTwin 2.0-Plus (74.2%); its 82.2% on LIBERO-Plus is Cosmos-Policy. One user got 19.4% with the official checkpoint, and an unmerged PR explains that the stock launcher runs only the first ten Plus variants, 50 times each. An AWS sample reports 10/14 on `libero_10` variants without naming the checkpoint. | https://github.com/sylvestf/LIBERO-plus (README); https://arxiv.org/abs/2603.22078 (v5, Tables 3-4); R#115; R#116; https://github.com/aws-samples/sample-rfm-simulation-on-aws/pull/58 |
| 21 | LIBERO-Plus has 10,030 variants (Spatial 2,402, Object 2,518, Goal 2,591, Long 2,519), one episode each, scored locally. It needs the `sylvestf/LIBERO-plus` fork, `robosuite==1.4.1`, a 6.40 GB `assets.zip` (MIT, open) and ImageMagick. LeRobot runs it with `--env.type=libero_plus`. | L `docs/source/libero_plus.mdx`; L `docker/Dockerfile.sim`; https://huggingface.co/datasets/Sylvest/LIBERO-plus |
| 22 | RoboTwin 2.0: the authors report 92.9 (Easy) and 91.6 (Hard) with the shared-backbone checkpoint. The protocol is 50 tasks x 100 episodes, laid out for 8 GPUs, and needs SAPIEN, Vulkan and CuRobo. | R `README.md`; R `evaluation/robotwin/launch_client_multigpus.sh`; R#10; L `docs/source/lingbot_va.mdx` |
| | **Fit to our hardware** | |
| 23 | Official pins: Python 3.10.16, torch 2.9.0 (CUDA 12.6), diffusers 0.36.0, transformers 4.55.2, and `flash_attn`, which `model.py` imports unconditionally. Users ran it on torch 2.9.0+cu128. The LeRobot port does not need flash-attn. | R `README.md`, `requirements.txt`, `wan_va/modules/model.py`; R#99; R#112; L `docs/source/lingbot_va.mdx` |
| 24 | Text-encoder trap: the checkpoint stores only `shared.weight` and sets `tie_word_embeddings: false`. With transformers 5.0.0 RoboTwin success fell to about 28%; 4.55.2 fixed it, yet the Robbyant model card still lists 5.0.0. With transformers 5.22.2 the LeRobot port scored 3/3 on one task. | R#10; R#59; HF:robbyant/lingbot-va-posttrain-libero-long (`README.md`, `text_encoder/config.json`, `text_encoder/model.safetensors.index.json`); L#5443 |
| 25 | server01 has only Mesa EGL and no system OSMesa or ImageMagick packages. Python 3.12.16 and 3.10.22 are under `/mnt/disk1/hanqim2/.uv/python`. `/mnt/disk1` has 877 GB free. GPUs 6-9 were free. | server01, 2026-12-09: `/usr/share/glvnd/egl_vendor.d/` (only `50_mesa.json`), `dpkg -l`, `df`, `nvidia-smi` |
| 26 | server03 has NVIDIA EGL and the NVIDIA Vulkan driver, and no ImageMagick package. GPUs 1, 3, 7 and 8 were free. | server03 over ssh, 2026-12-09: `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, `/etc/vulkan/icd.d/nvidia_icd.json`, `dpkg -l`, `nvidia-smi` |
| 27 | The LIBERO package writes its config to `~/.libero` and downloads 0.42 GB of assets to `~/.cache/libero/assets`, both on the full root disk. `LIBERO_CONFIG_PATH` moves the config. | https://github.com/huggingface/LIBERO (`libero/libero/__init__.py`, `libero/libero/utils/download_utils.py`); https://huggingface.co/datasets/lerobot/libero-assets |
| | **Other problems reported in issues** | |
| 28 | Success varies between runs and the official code has no determinism switch. A from-scratch post-training run with the published recipe reached only 77.8%. One user's RoboTwin inference crashed in the VAE with `frame_chunk_size=2`. A first-chunk cold start of about 1000 s was reported. Asynchronous inference from the paper is not in the release. | R#104; R#121; R#97; R#93; R#8 |

## What can be changed at inference without retraining

All of these are `--policy.<name>=...` flags in LeRobot, or lines in `wan_va/configs/va_libero_cfg.py`.

- **L1, video denoising.**
  - `num_inference_steps` (released 20) and `snr_shift`.
  - `video_exec_step` (released -1): a value k > 0 stops after k steps, and the action stream then reads the K/V of
    the partly denoised frames. With 20 steps, k >= 11 stays inside the noise range used in training *(computed)*.
  - `guidance_scale`: at 1 the model runs at batch 1 instead of 2.
- **L1, action denoising.** `action_num_inference_steps` (released 50; the paper used 10) and `action_snr_shift`.
- **L2, chunks and KV cache.** `attn_window` (cache length; 4-64 in training) and `frame_chunk_size` (frames per
  chunk; 1-4 in training).
- **L3, replanning.** Tied to the chunk: all `frame_chunk_size x action_per_frame` actions run, then the cache is
  refreshed. Executing fewer actions needs a code change (`n_action_steps` is a read-only property in LeRobot).
- **L4, weight-tied blocks.** None: the 30 blocks have separate weights.
- **Small code edits, no retraining.** Skip or reuse the two cache-refresh passes; keep predicted K/V instead of
  recomputing them from real frames; reuse K/V or skip blocks across steps and calls; stop denoising early. Fixed
  start noise for paired runs already exists (`noise=`, `video_noise=` in LeRobot, L#4815).
- **Fixed by the checkpoint.** `action_per_frame`, resolution and cameras, action normalisation, the shared backbone.

## Blockers

1. Only LIBERO-Long has an official checkpoint. Four-suite LIBERO and the full LIBERO-Plus need unofficial community
   checkpoints or our own post-training.
2. The published LIBERO-Plus number (82.2%) cannot be reproduced from public artifacts. For the 2,519 Long variants
   that the official checkpoint can run, no reference number exists.
3. The public model is the shared-backbone version and runs 20-25 video and 50 action steps in simulation. Results
   on it do not carry over to the paper's two-stream model or its 3 + 10 step latency.
4. It is slow: about 5 s per call, so each setting costs an estimated 11-18 GPU-hours for a 500-episode LIBERO-Long
   evaluation on one A6000.
5. LIBERO-Plus needs ImageMagick. Neither server has it and there is no root, so it must come from conda-forge inside
   the env (untested).
6. server01 has no GPU rendering for MuJoCo. LIBERO there must use OSMesa software rendering, or run on server03
   (2 cards at most).
7. RoboTwin cannot run on server01 (no NVIDIA Vulkan), and its 5,000-episode protocol is out of reach on 2 cards.

## Work needed

1. Build one env on `/mnt/disk1`: Python 3.12, a torch cu128 build (needed for the Blackwell cards),
   `lerobot[lingbot_va,libero]`, and a twin env for server03.
2. Point `HF_HOME`, `LIBERO_CONFIG_PATH` and the LIBERO assets at `/mnt/disk1`.
3. Rendering: `MUJOCO_GL=egl` on server03, OSMesa on server01.
4. Put the text encoder on the GPU (`--policy.text_encoder_device=cuda`, about 32 GB in total) or cache the ten prompt
   embeddings. On the CPU it adds about 110 s per episode.
5. After loading, check that `encoder.embed_tokens.weight` equals `shared.weight`. Then reproduce 96-98% on LIBERO-Long.
6. LIBERO-Plus: fork at commit 4976dc3, `robosuite==1.4.1`, the 6.4 GB assets, ImageMagick from conda-forge. Run the
   Long subset with one episode per variant, not the official launcher defaults (R#115).
7. For loop experiments beyond the flags, patch `_infer` and `_compute_kv_cache` in the LeRobot port.

## Cost *(estimates)*

- **Disk:** about 50 GB: 24.4 GB weights, 0.4 GB LIBERO assets, 6.4 GB LIBERO-Plus zip plus its unpacked copy (size
  not published), about 10 GB env. Each further checkpoint adds 10.2 GB.
- **GPU memory:** 18-24 GB with the text encoder on the CPU, about 32 GB with it on the GPU. One A6000 48 GB is enough.
- **Per call:** about 5 s on an A6000 at the released settings (4-7 s; no A6000 measurement exists).
- **Per LIBERO-Long episode:** 1.5-2 min when it succeeds (17-19 calls), about 3 min when it runs to 520 steps.
- **LIBERO-Long, 500 episodes:** 11-18 GPU-hours on one A6000, 3-5 h on the four free cards.
- **LIBERO-Plus, 2,519 Long variants:** 60-100 GPU-hours. All 10,030 variants: 200-300 GPU-hours.
- **Paper-like steps** (`num_inference_steps=5`, `video_exec_step=3`, 10 action steps): 16 passes per chunk instead
  of 74. Success at these settings on LIBERO is unreported.
- **Setup:** 0.5-1 day for the env and a smoke test, and as much again for LIBERO-Plus.

The scratch clones under `tmp/feas/lingbot_va/` were deleted after this check.
