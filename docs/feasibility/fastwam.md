# Fast-WAM as a testbed: feasibility check (2026-12-09)

**Verdict: ready for LIBERO.** The official code (MIT) and three official checkpoints are public and not gated.
Inference needs about 24 GB of GPU memory, so one RTX A6000 48 GB is enough. One official LIBERO checkpoint
(`libero_optional_idm_2cam224.pt`) switches between "generate the future video first" and "no imagination" with a
command-line flag, and the number of denoising steps is a config value. Two things are **possible with work** only:

- RoboTwin evaluation: the simulator cannot run on server01, its setup is fragile, and no RoboTwin checkpoint
  with imagination exists.
- LIBERO-Plus evaluation of the official checkpoints: the official repo has no LIBERO-Plus script; LeRobot and
  two forks have one.

Nothing was run for this check: no weights were downloaded and no GPU job was started, as the task required.
"Runs on our hardware" rests on the pinned requirements, the authors' statements in issues, and what is installed
on our servers.

## Facts

Read on 2026-12-09: official repo at commit `7faa711`, LeRobot at `ee71fef`, Simple-WAM at `396cba1`, EasyWAM at
`cbf3313`, AMD's faster-action-models at `a5fa731`. "HF API" is `https://huggingface.co/api/models/<id>?blobs=true`, the file list with sizes. Issue
numbers refer to `https://github.com/yuantianyuan01/FastWAM/issues/<n>`.

### Code and checkpoints

| Fact | Source |
|---|---|
| The official code is public: `yuantianyuan01/FastWAM`, MIT licence (third-party code keeps its own), last commit 2026-08-20, 1,694 stars, 44 open issues and pull requests. | [LICENSE](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/LICENSE), [GitHub API](https://api.github.com/repos/yuantianyuan01/FastWAM) |
| The code has model classes and training configs for four variants: Fast-WAM ("uncond": no future video at test time), Joint (video and action denoised together), IDM (inverse dynamics: the future video is generated first and the action is inferred from it) and Optional IDM (one model trained for both the IDM mode and the Fast-WAM mode). | [models](https://github.com/yuantianyuan01/FastWAM/tree/7faa711/src/fastwam/models/wan22), [task configs](https://github.com/yuantianyuan01/FastWAM/tree/7faa711/configs/task) |
| Official checkpoints, `yuanty/fastwam`: `libero_uncond_2cam224.pt`, `libero_optional_idm_2cam224.pt`, `robotwin_uncond_3cam_384.pt`, 12.04 GB each (36.1 GB in total), plus dataset statistics. Not gated; the repo states no licence. | [HF API](https://huggingface.co/api/models/yuanty/fastwam?blobs=true) |
| There is no official Joint checkpoint, no pure IDM checkpoint, and no RoboTwin checkpoint with imagination. Requests have been open since March. The author answered on 2026-03-31: "We'll consider releasing them, but the timeline depends on how much demand there is." | issues [#7](https://github.com/yuantianyuan01/FastWAM/issues/7), [#82](https://github.com/yuantianyuan01/FastWAM/issues/82), [#85](https://github.com/yuantianyuan01/FastWAM/issues/85) |
| LeRobot ports, 12.04 GB `model.safetensors` each, not gated: `lerobot/fastwam_libero_uncond_2cam224` (no licence in the card), `lerobot/fastwam_robotwin_uncond_3cam_384`, and `lerobot/fastwam_base` (Apache-2.0, a starting point for fine-tuning without evaluation results). Only the uncond variant is ported: the LeRobot code has no IDM or Joint mode. | [HF API libero](https://huggingface.co/api/models/lerobot/fastwam_libero_uncond_2cam224?blobs=true), [HF API robotwin](https://huggingface.co/api/models/lerobot/fastwam_robotwin_uncond_3cam_384?blobs=true), [HF API base](https://huggingface.co/api/models/lerobot/fastwam_base?blobs=true), [modular.py](https://github.com/huggingface/lerobot/blob/ee71fef/src/lerobot/policies/fastwam/wan/modular.py) |
| The policy is in LeRobot from v0.6.0 on (absent in v0.5.1). v0.7.0 adds `compile_action_infer` and `text_encoder_device`. `return_predicted_video` exists only on `main` (version 0.7.1 in `pyproject.toml`). | [v0.5.1 (404)](https://raw.githubusercontent.com/huggingface/lerobot/v0.5.1/src/lerobot/policies/fastwam/configuration_fastwam.py), [v0.6.0](https://raw.githubusercontent.com/huggingface/lerobot/v0.6.0/src/lerobot/policies/fastwam/configuration_fastwam.py), [v0.7.0](https://raw.githubusercontent.com/huggingface/lerobot/v0.7.0/src/lerobot/policies/fastwam/configuration_fastwam.py), [main](https://github.com/huggingface/lerobot/blob/ee71fef/src/lerobot/policies/fastwam/configuration_fastwam.py) |
| The LeRobot ports do not contain the Wan VAE and the UMT5 text encoder, although their cards say so. The code loads them from `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache-2.0; VAE 2.82 GB, text encoder about 11.4 GB). | [modeling_fastwam.py](https://github.com/huggingface/lerobot/blob/ee71fef/src/lerobot/policies/fastwam/modeling_fastwam.py), [HF API](https://huggingface.co/api/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers?blobs=true) |
| Third-party Joint checkpoints: `rpzhou/Simple-WAM`, from the paper arXiv 2609.34981, whose code `LeapLabTHU/Simple-WAM` (MIT) is a fork of Fast-WAM. LIBERO: full-data, few-shot and held-out-suite versions. RoboTwin: few-shot and held-out-task versions only. 12.04 GB each. The weights repo has no card and no licence, and is not gated. | [HF API](https://huggingface.co/api/models/rpzhou/Simple-WAM?blobs=true), [README](https://github.com/LeapLabTHU/Simple-WAM/blob/396cba1/README.md), [arXiv](https://arxiv.org/abs/2609.34981) |
| Third-party matched set for LIBERO: `OpenMOSS-Team/EasyWAM-MoT-Wan22` (the Fast-WAM architecture, retrained in EasyWAM's code), `EasyWAM-MoT-Joint-Wan22` and `EasyWAM-MoT-IDM-Wan22`, one 12.04 GB full checkpoint each, CC BY-NC 4.0, not gated. The code `OpenMOSS/EasyWAM` (MIT) builds on Fast-WAM's code. No RoboTwin checkpoint is in these repos. | [HF API MoT](https://huggingface.co/api/models/OpenMOSS-Team/EasyWAM-MoT-Wan22?blobs=true), [HF API Joint](https://huggingface.co/api/models/OpenMOSS-Team/EasyWAM-MoT-Joint-Wan22?blobs=true), [HF API IDM](https://huggingface.co/api/models/OpenMOSS-Team/EasyWAM-MoT-IDM-Wan22?blobs=true), [README](https://github.com/OpenMOSS/EasyWAM/blob/cbf3313/README.md) |

### What "uncond" means, and where imagination can be switched

| Fact | Source |
|---|---|
| "uncond" means the video model is not conditioned on actions: `video_dit_config.action_conditioned: false` in every released config. With `true`, the video model would get an action embedding and future frames would attend to action tokens. | [fastwam.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/model/fastwam.yaml), [wan_video_dit.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/wan_video_dit.py), [LeRobot config.json](https://huggingface.co/lerobot/fastwam_libero_uncond_2cam224/raw/main/config.json) |
| Base Fast-WAM at test time: the video model (Wan2.2-TI2V-5B, 30 layers) runs once over the clean first-frame latents at timestep 0, and its keys and values are cached per layer. The action model (30 layers, width 1024) then runs N denoising steps that read this cache. Action tokens attend only to first-frame video tokens. | [fastwam.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/fastwam.py) (`infer_action`, `_build_mot_attention_mask`), [mot.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/mot.py) (`prefill_video_cache_tensor`) |
| The uncond checkpoint can still generate future video: `EVALUATION.visualize_future_video=true` in the official repo, `--policy.return_predicted_video=true` in LeRobot `main`. The video does not change the action ("Actions are unchanged"), so this is a visualisation and not an imagination switch. | [eval_libero_single.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/experiments/libero/eval_libero_single.py), [fastwam.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/fastwam.mdx) |
| A real switch in one official checkpoint: `libero_optional_idm_2cam224.pt` with `+EVALUATION.action_infer_mode=idm` (denoise the future video, then denoise the action on the cache of that video) or `first_frame` (Fast-WAM mode). Reported LIBERO averages over 40 tasks x 50 episodes: 98.55% (`idm`) and 97.75% (`first_frame`). LIBERO only; not ported to LeRobot. | [README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md), [fastwam_optional_idm.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/fastwam_optional_idm.py), [fastwam_idm.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/fastwam_idm.py) |
| A second switch, third party: Simple-WAM's joint checkpoints with `EVALUATION.freeze_future_video_noise=true` (one video pass over fully noised future tokens, then N action steps) or `false` (video and action denoised together for N steps). | [fastwam_joint.py](https://github.com/LeapLabTHU/Simple-WAM/blob/396cba1/src/simplewam/models/wan22/fastwam_joint.py), [README](https://github.com/LeapLabTHU/Simple-WAM/blob/396cba1/README.md) |

### Inference settings in the released configs

| Fact | Source |
|---|---|
| Denoising steps: `eval_num_inference_steps: 10`, passed as `EVALUATION.num_inference_steps`. IDM and Joint use the same count for the video (IDM: 10 video steps, then 10 action steps). | [train.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/train.yaml), [sim_libero.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/sim_libero.yaml), [fastwam_idm.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/fastwam_idm.py) |
| LIBERO: action horizon 32 (33 frames, of which 9 are video frames), replan every 10 actions, two 224x224 cameras side by side (224x448), 7-dim action, 8-dim state, bf16, seed 42, `text_cfg_scale: 1.0`, `compile_action_infer: true`. | [sim_libero.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/sim_libero.yaml), [libero_2cam.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/data/libero_2cam.yaml), [eval_libero_single.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/experiments/libero/eval_libero_single.py) |
| `EVALUATION.sigma_shift` must be 5.0 for the two uncond checkpoints and 1.0 for the Optional IDM checkpoint. | [README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md) |
| RoboTwin: 384x320 input (head camera 320x256 above two 160x128 wrist cameras), 14-dim action and state, horizon 32, replan every 24 actions, 10 steps. | [sim_robotwin.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/sim_robotwin.yaml), [robotwin.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/data/robotwin.yaml), [deploy_policy.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/experiments/robotwin/fastwam_policy/deploy_policy.py) |
| LeRobot defaults: `num_inference_steps=10`, `action_horizon=32`, `n_action_steps=32` (the documented command sets 10), `inference_seed=42`, `dtype=bfloat16` (the documented command sets `float32`). `num_inference_steps`, `sigma_shift` and `seed` can also be overridden per call through the batch. | [configuration_fastwam.py](https://github.com/huggingface/lerobot/blob/ee71fef/src/lerobot/policies/fastwam/configuration_fastwam.py), [modeling_fastwam.py](https://github.com/huggingface/lerobot/blob/ee71fef/src/lerobot/policies/fastwam/modeling_fastwam.py), [fastwam.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/fastwam.mdx) |

### What can be changed at inference without retraining (loop knobs)

- **Action denoising steps**: `EVALUATION.num_inference_steps` (official), `--policy.num_inference_steps` or the
  batch key (LeRobot). A user reports 95.75 / 96.35 / 96.85 / 96.95% on LIBERO with 1 / 2 / 5 / 10 steps, and a
  commenter reports that one step on RoboTwin gives only 73.9% (clean) and 72.2% (randomized)
  ([#73](https://github.com/yuantianyuan01/FastWAM/issues/73)).
- **Imagination on or off**: `action_infer_mode=idm|first_frame` on the Optional IDM checkpoint;
  `freeze_future_video_noise` on Simple-WAM checkpoints.
- **Video denoising steps**: tied to the action step count in the IDM and Joint code. Separate counts need a small
  code change in `infer_action`, not retraining.
- **Replan interval**: `EVALUATION.replan_steps` (official), `--policy.n_action_steps` (LeRobot). The official
  LIBERO script also has `EVALUATION.use_action_ensembler` (off by default).
- **Scheduler shift, text guidance scale, seed**: `EVALUATION.sigma_shift`, `EVALUATION.text_cfg_scale`, `seed`.
- **Speed and output options**: `EVALUATION.compile_action_infer`, `EVALUATION.visualize_future_video`,
  `--policy.return_predicted_video`, `--policy.text_encoder_device=cpu`.
- **The cache itself**: `infer_action` holds the video keys and values as one tensor per layer
  (`video_cache_k`, `video_cache_v`), so a small head or a repeated pass can reuse them with the backbone frozen.
  The "kvadapter" repo below does this with a 22.6M-parameter head.

### Dependencies and our hardware

| Fact | Source |
|---|---|
| Python 3.10, `torch==2.7.1+cu128`, `torchvision==0.22.1+cu128`, `transformers==4.49.0`, `numpy==2.2.6`. Attention is PyTorch's `scaled_dot_product_attention`; the model code has no custom CUDA extension. | [pyproject.toml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/pyproject.toml), [wan_video_dit.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/wan_video_dit.py) |
| Evaluation does not need the 20 GB Wan video model file (`skip_dit_load_from_pretrain: true`). It needs the UMT5 text encoder (11.36 GB), the Wan2.2 VAE (1.41 GB) and the tokenizer. The loader fetches them from ModelScope by default (`DiffSynth-Studio/Wan-Series-Converted-Safetensors`); that repo id does not exist on Hugging Face. The same weights are on Hugging Face in `Wan-AI/Wan2.2-TI2V-5B` (`.pth` files, Apache-2.0, not gated). | [loader.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/helpers/loader.py), [io.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/src/fastwam/models/wan22/helpers/io.py), [ModelScope file list](https://modelscope.cn/api/v1/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/repo/files?Revision=master&Recursive=true), [HF API](https://huggingface.co/api/models/Wan-AI/Wan2.2-TI2V-5B?blobs=true), [AMD MODEL_ZOO.md](https://github.com/AMD-AGI/faster-action-models/blob/a5fa731/MODEL_ZOO.md) |
| GPU memory: "about 24 GB for bfloat16 inference" (author). A 24 GB card runs out of memory unless the text encoder is offloaded, which saves over 10 GB. The author recommends a 48 GB card, and a user confirms that an RTX 6000 Ada 48 GB works. | issues [#3](https://github.com/yuantianyuan01/FastWAM/issues/3), [#18](https://github.com/yuantianyuan01/FastWAM/issues/18), [#74](https://github.com/yuantianyuan01/FastWAM/issues/74) |
| Latency per action chunk with 10 steps, text and VAE encoding included: 110 ms on an RTX 4090 and 210 ms on an H20 after the August optimisation; 364 ms on an H100 without compilation, 85% of it in the action loop; over 600 ms on an A100 with the older code. No number exists for an RTX A6000. | [README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md), issues [#34](https://github.com/yuantianyuan01/FastWAM/issues/34), [#14](https://github.com/yuantianyuan01/FastWAM/issues/14) |
| server01 (RTX A6000 48 GB, driver 550.163.01) has no NVIDIA EGL or Vulkan libraries, only Mesa. MuJoCo renders there only in software through OSMesa (32-93 ms per step for a toy scene), and SAPIEN cannot run. Docker is installed but the user is not in the docker group. | `nvidia-smi`, `ls /usr/share/vulkan/icd.d /usr/share/glvnd/egl_vendor.d` and `id -nG` on server01 today; `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md` |
| A CUDA 12.8 build of torch already runs on server01's driver (env `vllm0191`, torch 2.10.0+cu128). CUDA 12.8 builds are also what server03's Blackwell cards need, and the author measured Fast-WAM on an RTX 5090D, a card of that generation. | `/mnt/disk1/hanqim2/CLAUDE.md`, `/mnt/disk1/hanqim2/vllm_direct/start_direct_vllm.sh`, issues [#14](https://github.com/yuantianyuan01/FastWAM/issues/14), [#34](https://github.com/yuantianyuan01/FastWAM/issues/34) |
| RoboTwin needs SAPIEN (Vulkan rendering), cuRobo (compiled CUDA code), pytorch3d and mplib. The copy inside the official repo (upstream commit `bf44be5`) lacks `task_config/` and the assets, so the official RoboTwin installation is required. | [README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md), [README.vendor.md](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/third_party/RoboTwin/README.vendor.md), [_install.sh](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/third_party/RoboTwin/script/_install.sh) |
| The LeRobot route needs its own environment: Python 3.12 or later, `torch>=2.7`, and the `fastwam` extra (LeRobot's transformers and diffusers pins). | [pyproject.toml](https://github.com/huggingface/lerobot/blob/ee71fef/pyproject.toml) |

### Evaluation: commands, protocol, time

Official repo ([README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md)); set
`MULTIRUN.num_gpus` to the number of cards, and the LIBERO manager takes the first ones listed in
`CUDA_VISIBLE_DEVICES`:

```bash
# LIBERO, Fast-WAM (uncond)
python experiments/libero/run_libero_manager.py task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 MULTIRUN.num_gpus=8

# LIBERO, Optional IDM: idm = imagine first, first_frame = Fast-WAM mode
python experiments/libero/run_libero_manager.py task=libero_optional_idm_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_optional_idm_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_optional_idm_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=1.0 +EVALUATION.action_infer_mode=idm MULTIRUN.num_gpus=8

# RoboTwin 2.0, Fast-WAM (uncond)
python experiments/robotwin/run_robotwin_manager.py task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 MULTIRUN.num_gpus=8
```

LeRobot ([fastwam.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/fastwam.mdx)):

```bash
lerobot-eval --policy.path=lerobot/fastwam_libero_uncond_2cam224 --policy.device=cuda \
  --policy.dtype=float32 --policy.n_action_steps=10 --env.type=libero --env.task=libero_10 \
  --env.observation_height=224 --env.observation_width=224 \
  --eval.batch_size=1 --eval.n_episodes=50 --seed=0 --env.episode_length=600
```

| Fact | Source |
|---|---|
| LIBERO protocol: 4 suites x 10 tasks x 50 trials = 2,000 episodes; the score is the success rate per suite and their average. Episodes are cut at 400 steps (700 for LIBERO-10). It needs the official LIBERO repo and `mujoco==3.3.2`. | [sim_libero.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/sim_libero.yaml), [eval_libero_single.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/experiments/libero/eval_libero_single.py), [README](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/README.md) |
| Time: a user's run took 650-1,255 s per task of 50 episodes, 841 s on average. That is 13-25 s per episode and 9.3 GPU-hours for the full 2,000 episodes; the GPU is not named. AMD's reproduction says a full Fast-WAM LIBERO run takes "about 12-20 h on one GPU" with MuJoCo on the CPU. | issue [#25](https://github.com/yuantianyuan01/FastWAM/issues/25), [AMD README](https://github.com/AMD-AGI/faster-action-models/blob/a5fa731/README.md) |
| The LeRobot port scores 96.4% on LIBERO on average (97.6 / 99.0 / 95.0 / 94.0 for Spatial / Object / Goal / LIBERO-10) in LeRobot's own evaluation. Its model card says 97.6%. | [fastwam.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/fastwam.mdx), [model card](https://huggingface.co/lerobot/fastwam_libero_uncond_2cam224/raw/main/README.md) |
| RoboTwin protocol: 50 tasks x 100 episodes, once with `demo_clean` and once with `demo_randomized`, with unseen instructions. That is 10,000 episodes per checkpoint. The manager runs two tasks per GPU on GPU ids 0 to N-1. No timing is published. | [sim_robotwin.yaml](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/configs/sim_robotwin.yaml), [run_robotwin_manager.py](https://github.com/yuantianyuan01/FastWAM/blob/7faa711/experiments/robotwin/run_robotwin_manager.py) |
| LeRobot evaluates RoboTwin through `--env.type=robotwin`, with the simulator in a Docker image or in a separate environment (torch 2.7.1, cuRobo, pytorch3d). The script `scripts/robotwin/eval_robotwin_fastwam.py` named in the RoboTwin port's model card is not in the LeRobot repository. | [robotwin.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/robotwin.mdx), [model card](https://huggingface.co/lerobot/fastwam_robotwin_uncond_3cam_384/raw/main/README.md) |

### LIBERO-Plus

| Fact | Source |
|---|---|
| The benchmark has 10,030 perturbed task variants (Spatial 2,402, Object 2,518, Goal 2,591, Long 2,519), one episode each. Results are reported per perturbation type: background, camera, language, layout, light, noise, robot. | [libero_plus.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/libero_plus.mdx), [EasyWAM libero_plus.md](https://github.com/OpenMOSS/EasyWAM/blob/cbf3313/docs/instructions/benchmark/libero_plus.md) |
| Access: code `sylvestf/LIBERO-plus` (commit `4976dc3`), assets `assets.zip` 6.40 GB in the dataset repo `Sylvest/LIBERO-plus` (MIT, open). It installs under the same Python package name as LIBERO, so it needs its own environment. | [HF API](https://huggingface.co/api/datasets/Sylvest/LIBERO-plus?blobs=true), [EasyWAM libero_plus.md](https://github.com/OpenMOSS/EasyWAM/blob/cbf3313/docs/instructions/benchmark/libero_plus.md) |
| The official Fast-WAM repo does not support it. A pull request that added a LIBERO-Plus script was closed without merging. | [PR #68](https://github.com/yuantianyuan01/FastWAM/pull/68) |
| LeRobot supports it with `--env.type=libero_plus` (documented from v0.6.0), so the ported uncond checkpoint can be evaluated there. | [libero_plus.mdx](https://github.com/huggingface/lerobot/blob/ee71fef/docs/source/libero_plus.mdx), [v0.6.0 page](https://raw.githubusercontent.com/huggingface/lerobot/v0.6.0/docs/source/libero_plus.mdx) |
| Two Fast-WAM forks support it for their own checkpoints: Simple-WAM (same manager with `EVALUATION.num_trials=1`, plus a summary script) and EasyWAM (`experiments/libero_plus/run_libero_plus_manager.py`, with filters by suite, perturbation type, difficulty and task id). | [Simple-WAM README](https://github.com/LeapLabTHU/Simple-WAM/blob/396cba1/README.md), [EasyWAM libero_plus.md](https://github.com/OpenMOSS/EasyWAM/blob/cbf3313/docs/instructions/benchmark/libero_plus.md) |
| EasyWAM's LIBERO-Plus averages with the Wan2.2 backbone: 71.7% without imagination (MoT, the Fast-WAM design), 73.3% Joint, 75.3% IDM. The largest gap is on language perturbations: 71.4% against 94.1% (IDM). On standard LIBERO the three score 96.7 / 97.7 / 98.6%. | [EasyWAM README](https://github.com/OpenMOSS/EasyWAM/blob/cbf3313/README.md), [model card](https://huggingface.co/OpenMOSS-Team/EasyWAM-MoT-IDM-Wan22/raw/main/README.md) |

### The two other Hugging Face repos

| Fact | Source |
|---|---|
| `TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep` is an action head only: 22.6M parameters, 0.23 GB, licence "other" (non-commercial, inherited from FasterWAM's PolyForm Noncommercial code), not gated. It sits on the frozen video model of Simple-WAM's LIBERO joint checkpoint and predicts the 32-step action chunk in one pass, with no denoising loop. | [HF API](https://huggingface.co/api/models/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep?blobs=true), [model card](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/README.md), [config.json](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/config.json) |
| A "kvadapter" is a learned per-attention-head map applied to the cached video keys and values before the action queries read them: `k = (1 + tanh(scale(k))) * k + shift(k)`, and the same for `v`, where `scale` and `shift` are one small matrix and bias per head (`PerHeadKVMap`). | [architecture.py](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/architecture.py) |
| The head has only an offline error (action MSE 0.0425 on a fixed subset of 500 episodes) and no rollout success rate. The repo ships a LIBERO-Plus rollout script. It was trained for 10 epochs (2,190 steps) at batch size 1,024. | [model card](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/README.md), [offline_metrics.json](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/offline_metrics.json), [rollout_libero_plus.py](https://huggingface.co/TongtongLiang/simpler-faster-wam-libero-rope-kvadapter-10ep/raw/main/rollout_libero_plus.py) |
| `amd/CAE-FastWAM` is a retrained Fast-WAM for LIBERO with a compact action model: its width is cut from 1,024 to 32 (about 30M parameters) and it denoises 8 latent tokens from an action autoencoder instead of the 32x7 action chunk. `policy.pt` is 10.05 GB; Apache-2.0; not gated. Reported: 97.28% with 10 steps (12.8 ms) and 97.33% with 4 steps (8.8 ms) on an AMD MI355X. | [HF API](https://huggingface.co/api/models/amd/CAE-FastWAM?blobs=true), [model card](https://huggingface.co/amd/CAE-FastWAM/raw/main/README.md), [MODEL_ZOO.md](https://github.com/AMD-AGI/faster-action-models/blob/a5fa731/MODEL_ZOO.md) |
| Its code, `AMD-AGI/faster-action-models` (Apache-2.0), is written for AMD GPUs with ROCm and starts Docker containers. It includes a copy of the Fast-WAM code, so running the checkpoint on NVIDIA cards is plausible but undocumented. | [README](https://github.com/AMD-AGI/faster-action-models/blob/a5fa731/README.md) |

### Known problems in the official repo's issues

- **LIBERO depends on the MuJoCo version.** One user got 95.85% and then 96.75% after installing `mujoco==3.3.2`;
  with MuJoCo 3.8 one Spatial task fell to 50% ([#25](https://github.com/yuantianyuan01/FastWAM/issues/25),
  [#71](https://github.com/yuantianyuan01/FastWAM/issues/71)).
- **An 8-GPU LIBERO run hangs** for one user while one GPU works
  ([#60](https://github.com/yuantianyuan01/FastWAM/issues/60)).
- **RoboTwin results are hard to reproduce.** Users report 64.7%, 71.8% and 8.6% where the paper has 91.8%. The
  author answers that RoboTwin "can be quite sensitive" to the environment; one user fixed it by reinstalling
  RoboTwin ([#23](https://github.com/yuantianyuan01/FastWAM/issues/23)).
- **RoboTwin setup failures.** The seed search hangs for hours
  ([#61](https://github.com/yuantianyuan01/FastWAM/issues/61)), cuRobo crashes with an illegal instruction
  ([#54](https://github.com/yuantianyuan01/FastWAM/issues/54)), and SAPIEN finds no rendering device on a
  compute-only driver ([#37](https://github.com/yuantianyuan01/FastWAM/issues/37)), which is server01's situation.
- **Weak out of distribution.** A commenter reports that Fast-WAM "does underperform compared to models that
  generate future images during inference" on LIBERO-Plus
  ([#42](https://github.com/yuantianyuan01/FastWAM/issues/42)). EasyWAM's table above agrees.

## Blockers and work needed

None of these blocks LIBERO experiments with the official checkpoints.

1. **No imagination on RoboTwin.** The only official RoboTwin checkpoint is uncond. Joint or IDM on RoboTwin
   means training (the paper used 64 GPUs) or Simple-WAM's few-shot and held-out-task joint checkpoints.
2. **RoboTwin cannot run on server01**, which has no NVIDIA Vulkan libraries. It needs server03 or server02, a
   build of cuRobo and pytorch3d against torch 2.7.1 with CUDA 12.8, the RoboTwin assets (about 15 GB), and
   patience with the problems listed above.
3. **LIBERO on server01 renders in software.** `MUJOCO_GL=egl` fails there; OSMesa works but has not been timed on
   LIBERO scenes. server03 has EGL but is limited to two cards.
4. **LIBERO-Plus for the official checkpoints needs a port.** The uncond checkpoint can go through LeRobot. The
   Optional IDM checkpoint, the one with the switch, is not in LeRobot, so the LIBERO-Plus evaluator of Simple-WAM
   or EasyWAM has to be adapted to the official code. Both build on that code.
5. **A full LIBERO-Plus run is 10,030 episodes**, five times a LIBERO run, per setting. Sweeps over knobs need a
   fixed subsample.
6. **Licences.** The official weights and the Simple-WAM weights state no licence. EasyWAM weights are CC BY-NC
   4.0, and the kvadapter head is non-commercial.
7. **Model downloads default to ModelScope.** For Hugging Face, set `DIFFSYNTH_DOWNLOAD_SOURCE=huggingface` and
   `model.redirect_common_files=false`, or place the files by hand under `DIFFSYNTH_MODEL_BASE_PATH`.
8. **Docker-based routes do not work on server01** (LeRobot's simulator images, AMD's launchers): the user is not
   in the docker group.

## Budget

- **Disk:** about 38 GB for the minimal LIBERO setup (two official checkpoints 24.1 GB, text encoder 11.4 GB,
  VAE 1.4-2.8 GB), plus roughly 10 GB for the Python environment (my estimate). Each further checkpoint is
  12 GB. LIBERO-Plus assets are 6.4 GB and RoboTwin assets about 15 GB. Training data, only if a head is trained:
  LIBERO 9.4 GB, RoboTwin 79.1 GB. Everything together is about 140 GB.
- **GPU memory:** about 24 GB in bf16 with the text encoder on the GPU (authors), so about 13 GB with the 11 GB
  text encoder offloaded. One RTX A6000 48 GB is enough; a 96 GB card can hold several workers. LeRobot's
  documented command uses `float32`, which by file-size arithmetic needs about 50 GB unless
  `--policy.text_encoder_device=cpu` or `bfloat16` is used.
- **Time (estimates; nothing was timed here):** setup and downloads about half a day. One LIBERO episode
  13-25 s and a full LIBERO run 9-20 GPU-hours on the GPUs others used; expect the upper end or more on one A6000
  with software rendering, and divide by the number of cards. A full LIBERO-Plus run is about five times that.
  RoboTwin: 10,000 episodes per checkpoint, no published timing, and one to three days of setup.

## Not verified

- Latency and memory on an RTX A6000, and OSMesa rendering speed on real LIBERO scenes.
- Whether the Simple-WAM or EasyWAM evaluators load the official checkpoints unchanged. Simple-WAM writes the
  same checkpoint keys (`mot`, `proprio_encoder`).
- Whether LeRobot's `float32` command fits in 48 GB.
- Whether `amd/CAE-FastWAM` runs on NVIDIA cards.
- A related repo found late and not examined: `hustvl/FasterWAM` (arXiv 2608.04404, MIT weights, 11.1 GB each
  for LIBERO and RoboTwin, with LIBERO-Plus and RoboTwin evaluation code). It computes future representations
  once and reuses them during action denoising
  ([README](https://github.com/hustvl/FasterWAM/blob/658fce0/README.md),
  [HF API](https://huggingface.co/api/models/hustvl/FasterWAM?blobs=true)).
