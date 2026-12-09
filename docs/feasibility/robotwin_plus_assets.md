# Feasibility: RoboTwin 2.0 assets and the RoboTwin 2.0-Plus robustness suite

Checked 2026-12-09 against the repositories, the Hugging Face API and the two paper texts. Nothing was downloaded,
installed or run on a GPU. "Plus" = `Robot-Robustness/RoboTwin2.0-Plus` at commit `8f07761`; "upstream" =
`RoboTwin-Platform/RoboTwin` at commit `1170211` (main, 2026-12-01).

**Verdict: possible with work.** Code and assets are public (MIT, not gated) and 14.93 GB in total. The work is:
(1) build the simulator env for the Blackwell cards (torch 2.7.1+cu128, cuRobo v0.7.8 compiled for sm_120 with an
nvcc 12.8 that server03 does not have); (2) write a policy adapter, because Plus ships none for any WAM;
(3) cache valid seeds and add a per-episode watchdog, because the expert check is not reproducible and SAPIEN is
reported to hang intermittently on RTX PRO 6000 Blackwell.

## 1. Files needed to run evaluation (not the dataset)

| Fact | Value | Source |
|---|---|---|
| HF dataset repo | `TianxingChen/RoboTwin2.0`, licence MIT, not gated, sha `3dc3b79`, last modified 2026-09-22, 529 files, 1,530.5 GB in total | https://huggingface.co/api/datasets/TianxingChen/RoboTwin2.0?blobs=true |
| `background_texture.zip` | 10.971 GB | same API call |
| `objects.zip` | 3.738 GB | same |
| `embodiments.zip` | 0.220 GB | same |
| Sum of the three zips | 14.93 GB (unzipped size not measured) | same |
| What else is in the repo (not needed) | `dataset/` 1,384.5 GB (50 tasks, 510 zips); `cotrain_ckpt/` 124.6 GB (11 official checkpoints, 3.2-31.2 GB each, including FastWAM 9.65 GB and X_WAM 31.15 GB); `lerobot_dataset/` 6.5 GB | same |
| The asset script fetches exactly these three zips | `snapshot_download(..., allow_patterns=["background_texture.zip","embodiments.zip","objects.zip"])`, then unzips and deletes the zips | Plus `assets/_download.py`, `script/_download_assets.sh` (identical in upstream) |
| Textures are only needed for background randomisation | LeRobot's image downloads only embodiments and objects and skips the textures for `demo_clean`. Plus `demo_background_plus` sets `random_background: true`, so the full Plus protocol needs all three | https://raw.githubusercontent.com/huggingface/lerobot/main/docker/Dockerfile.sim ; Plus `task_config/demo_background_plus.yml` |
| Pinned Python stack | Python 3.10, `torch==2.4.1`, `sapien==3.0.0b1`, `mplib==0.2.1`, `scipy==1.10.1`, `open3d==0.18.0`; upstream adds `numpy==1.26.4`. Docs recommend CUDA 12.1 | Plus `script/requirements.txt`; upstream `scripts/requirements.txt`; https://robotwin-platform.github.io/doc/usage/robotwin-install.html |
| cuRobo | Built from source with `pip install -e . --no-build-isolation` (compiles CUDA kernels with nvcc). Upstream pins `v0.7.8` since commit `0aeea2d` (2026-04-19). Plus clones cuRobo unpinned, so pin it by hand | upstream `scripts/_install.sh`; Plus `script/_install.sh` |
| pytorch3d | Built from source (`git+https://github.com/facebookresearch/pytorch3d.git@stable`, about 10 min). Optional: it is imported in a try/except and only used for point-cloud sampling; the Plus configs set `pointcloud: false` | Plus `envs/camera/camera.py` lines 17-39; install doc above |
| Two site-package patches | The install script edits `mplib/planner.py` (removes `or collide`) and `sapien/wrapper/urdf_loader.py` | Plus `script/_install.sh` |
| Rendering | Ray tracing through Vulkan: `set_camera_shader_dir("rt")`, 32 samples per pixel, OIDN denoiser. Needs an NVIDIA Vulkan driver, so not server01 | Plus `envs/_base_task.py` lines 368-376; install doc |
| A tested recipe for CUDA 12.8 exists | LeRobot's `robotwin_native` Docker stage: nvcc 12.8, `torch==2.7.1`, cuRobo v0.7.8 with `warp-lang==1.12.1`, `TORCH_CUDA_ARCH_LIST` (default list stops at 9.0, so add 12.0), RoboTwin commit `0aeea2d` | https://raw.githubusercontent.com/huggingface/lerobot/main/docker/Dockerfile.sim |
| Our servers | server03 has only CUDA 12.4 (`/usr/local/cuda-12.4`, nvcc 12.4.131, not on PATH), gcc 13.3, driver 580.65.06, `/etc/vulkan/icd.d/nvidia_icd.json`; no cmake, ninja, ffmpeg or vulkaninfo on PATH | `ssh uiuc-server03` read-only check, 2026-12-09 |

## 2. RoboTwin 2.0-Plus

| Fact | Value | Source |
|---|---|---|
| Repository | https://github.com/Robot-Robustness/RoboTwin2.0-Plus , public, 36 commits, last commit 2026-07-29, 18 stars, 3 open issues | `git log` of a full clone; repository page |
| Licence | MIT text in `LICENSE` (GitHub shows no licence badge because the file has an added paragraph); bundled `policy/` baselines keep their own licences | Plus `LICENSE`, `NOTICE` |
| Upstream base | The first commit `4f5edb3` ("Initial commit: upstream RoboTwin v2.0") has the same tree as upstream commit `666f4ae` (2026-02-11, "Merge pull request #263"): 1,497 of 1,498 files identical, only `.gitignore` differs. 76 upstream files under `policy/*/models/` are missing in Plus | tree comparison of the two clones over all 674 upstream commits |
| Consequence of the old base | Plus uses the old layout (`script/eval_policy.py`, `policy/<Name>/deploy_policy.py`). Upstream main moved to XPolicyLab (`scripts/eval_policy.sh`, `XPolicyLab/policy/<POLICY>/model.py`) and has only `demo_clean` and `demo_randomized`; the Plus perturbations are not in upstream | upstream `README.md`, `env_cfg/task_config/` |
| Protocol | 50 tasks x 8 configs (1 clean + 7 perturbed) x 50 episodes = 20,000 episodes; embodiment aloha-agilex; three D435 cameras at 320x240 | paper Appendix A.2 and Table 7 (`lit/txt/2603.22078.txt` lines 1005-1007, 1113-1123) |
| Episode count is not the script default | `eval_policy.py` uses `test_num = usr_args.get("test_num", 100)`; `episode_num: 50` in the YAMLs is for data collection. Pass `--test_num 50` | Plus `script/eval_policy.py` line 174 |
| Noise | `demo_vision_noise.yml`: top-level `apply_sensor_noise: true`, `sensor_noise_probability: 1.0`, `sensor_noise_types: [motion, gaussian, zoom, fog, glass]` | Plus `task_config/demo_vision_noise.yml` |
| Light | `demo_light.yml`: `domain_randomization.apply_lighting_ablation: true` | Plus `task_config/demo_light.yml` |
| Camera | `demo_camera.yml`: `domain_randomization.apply_camera_ablation: true`, `camera.c1` (scale 0.85-1.0) and `camera.c3` (0-5 deg) enabled, `camera.c2.enabled: false` | Plus `task_config/demo_camera.yml` |
| Robot state | `demo_robot_state.yml`: `domain_randomization.apply_robot_init_random: true`, `robot_init.joint_std: 0.1`, `max_clip_rad: 0.225`, `gripper_extreme_prob: 0.25` | Plus `task_config/demo_robot_state.yml` |
| Background | `demo_background_plus.yml`: `random_background: true`, `clean_background_rate: 0.02`, `background_plus.enabled: true` (`color_tint`, `tint_range: [0.4, 1.8]`, `surface_material`, `floor_texture`) | Plus `task_config/demo_background_plus.yml` |
| Layout | `demo_objects_plus.yml`: `cluttered_table: true`, `object_plus.enabled: true`, `distractor_min: 3`, `distractor_max: 15`, `target_pose_perturbation` (`position_std: 0.02`, `rotation_max_deg: 15`) | Plus `task_config/demo_objects_plus.yml` |
| Language | `demo_language_plus.yml`: top-level `language.mode: language_plus`; draws from 50 JSON files with 50 variants each (15 R1, 25 R2, 10 R3 in `beat_block_hammer.json`) | Plus `task_config/demo_language_plus.yml`, `description/task_instruction_plus/` |
| Models in the paper | X-VLA, MOTUS, LingBot-VA (released RoboTwin checkpoints), Fast-WAM (`robotwin_uncond_3cam_384`), and pi0.5 fine-tuned by the authors in JAX (60k steps) | paper section 3.2 (lines 428-475) |
| Results (Original / Camera / Robot / Language / Light / Background / Noise / Layout / Total) | pi0.5 78.4 / 45.6 / 27.6 / 74.4 / 49.6 / 71.7 / 64.9 / 56.8 / 58.6; X-VLA 65.6 / 23.2 / 65.2 / 64.4 / 63.1 / 58.6 / 49.7 / 34.8 / 53.1; MOTUS 87.0 / 21.6 / 85.0 / 83.2 / 84.6 / 84.4 / 43.1 / 82.8 / 71.5; LingBot-VA 92.1 / 28.9 / 36.2 / 87.3 / 89.0 / 91.3 / 80.9 / 87.9 / 74.2; Fast-WAM 91.2 / 30.4 / 53.2 / 86.7 / 88.8 / 90.0 / 76.4 / 83.2 / 72.7. Total is the mean of all eight columns, the clean one included (checked for pi0.5 and LingBot-VA) | paper Table 3 (lines 446-457) |
| Public checkpoints of those models | `yuanty/fastwam` file `robotwin_uncond_3cam_384.pt` 12.04 GB (no licence field), also `lerobot/fastwam_robotwin_uncond_3cam_384` 12.04 GB; `robbyant/lingbot-va-posttrain-robotwin` 24.38 GB, Apache-2.0; `motus-robotics/Motus_robotwin2` 16.05 GB, Apache-2.0; `2toINF/X-VLA-RoboTwin2` 3.52 GB, Apache-2.0. None gated. The authors' pi0.5 checkpoint: no release found | https://huggingface.co/api/models/<id>?blobs=true for each id |
| Inference settings the paper used | LingBot-VA on RoboTwin: 25 video and 50 action denoising steps, chunk 32, 5,230 ms per call; MOTUS 10 and 10 steps, chunk 16, 1,175 ms; Fast-WAM chunk 32, 190 ms (not re-measured by the authors) | paper Table 5 and RQ 4 (lines 627-655) |
| Plugging in a policy | Copy `policy/Your_Policy/`: `deploy_policy.py` defines `get_model(usr_args)`, `eval(TASK_ENV, model, observation)`, `reset_model(model)`; `deploy_policy.yml` holds the arguments; `eval.sh <task> <task_config> <ckpt_setting> <seed> <gpu>` calls `script/eval_policy.py`. Inside `eval()` the adapter itself calls `TASK_ENV.take_action(action, action_type='qpos')` per action, so the number of executed actions per chunk is the adapter's choice. Result: `eval_result/<task>/<policy>/<config>/<ckpt>/<time>/_result.txt` (local scoring, no server) | Plus `policy/Your_Policy/`, `script/eval_policy.py` |
| No WAM adapter in Plus | `policy/` has ACT, DP, DP3, RDT, pi0, pi05, openvla-oft, TinyVLA, DexVLA, LLaVA-VLA, GO1, Your_Policy. Nothing for LingBot-VA, MOTUS, Fast-WAM or X-VLA (no match for those names in the repo) | Plus `policy/`, grep |
| Two-env mode lacks the language branch | `script/eval_policy_client.py` (policy in a separate conda env over a socket) has no `language_plus` handling and hard-codes `test_num = 100`; only `script/eval_policy.py` reads `language.mode` | Plus `script/eval_policy_client.py` lines 329, 425-428; `script/eval_policy.py` lines 84-95, 275-288 |
| Step limits | 400 to 1,700 actions per episode depending on the task (e.g. `adjust_bottle` 400, `put_bottles_dustbin` 1,700) | Plus `task_config/_eval_step_limit.yml` |
| Open bug | Noise severity is always 2 (`np.random.randint(2, 3)`), the paper says uniform in [2, 3]; N1 motion blur is isotropic. Issue open since 2026-07-31 | https://github.com/Robot-Robustness/RoboTwin2.0-Plus/issues/1 ; Plus `envs/_base_task.py` line 82 |

## 3. Expert check and valid seeds

| Fact | Value | Source |
|---|---|---|
| What the check does | For each candidate seed (starting at `100000 * (1 + seed)`) the scripted expert plays the episode with cuRobo; only seeds where it succeeds are given to the policy. Every policy episode therefore costs at least one expert rollout first | Plus `script/eval_policy.py` lines 172, 230-264 |
| Plus: no switch | `expert_check = True` is a hard-coded local variable (line 212). The valid seeds are collected in `suc_test_seed_list` but never written to disk. No precomputed eval seed list in either repo | Plus `script/eval_policy.py` lines 212, 218, 260; grep of both clones |
| Upstream: there is a switch | `--expert_check false` (`--no-expert-check` in the multi-task launcher). With it off, the episode info is empty and the instruction falls back to the task name if generation fails | upstream `scripts/eval_policy_xpolicylab.py` lines 553, 675-692, 1060-1080, 1490; `scripts/eval_policy_multitask.py` lines 250-254 |
| Skipping breaks instructions in Plus | In "seen" mode the instruction is built from `episode_info["info"]` returned by the expert's `play_once()` (49 of the task files fill it there). So a seed cache must store this dict as well as the seed | Plus `script/eval_policy.py` lines 237, 275-278; `envs/*.py` |
| LeRobot's harness runs without the check | `RoboTwinEnv.reset()` calls `setup_demo(seed=episode_index, is_test=True)` and never calls `play_once()`; the instruction is the task name | https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/sim/integrations/robotwin.py lines 495-517 |
| Skipping the check does not remove cuRobo | `load_robot()` calls `Robot.set_planner()`, which constructs two `CuroboPlanner` objects for every process, in both repos. Joint-position actions themselves only use mplib TOPP. Removing cuRobo needs a code patch (not tested) | Plus `envs/_base_task.py` lines 699-706, 1995-2030; `envs/robot/robot.py` lines 257-275; upstream `envs/robot/robot.py` lines 282-286 |
| The expert is not reproducible | With pinned cuRobo v0.7.8, 3 of 80 seeds changed expert outcome between two identical runs, so the evaluated seed set can differ between runs; a patch is described but not merged. A commenter reports cuRobo v0.7.8 rebuilt for sm_120 with torch 2.7.1+cu128 on RTX PRO 6000 Blackwell | https://github.com/RoboTwin-Platform/RoboTwin/issues/572 (opened 2026-12-08) |
| Blackwell: runs, with hangs | RoboTwin-compatible evaluation on RTX PRO 6000 Blackwell (Workstation Edition, driver 580.159.03, torch 2.7.1+cu128, SAPIEN 3.0.0b1): some seeds hang in rendering with no exception; a restart continues. Open, no fix | https://github.com/RoboTwin-Platform/RoboTwin/issues/477 |
| Upstream still pins torch 2.4.1 | Issue 496 (support new torch / CUDA / 50-series) is open; `scripts/requirements.txt` on main still has `torch==2.4.1` | https://github.com/RoboTwin-Platform/RoboTwin/issues/496 ; upstream `scripts/requirements.txt` |

## 4. Compute for a full evaluation

| Fact | Value | Source |
|---|---|---|
| RoboSeed, OpenWAM, local checkpoint | 10,000 episodes (50 tasks x 100 x Clean and Randomized); 17:03:02 + 16:42:39 = 33:45:41 wall on four H200 = 135.046 GPU-hours. The claim in the task brief holds | `lit/txt/2610.40026.txt` lines 1647-1650, Tables 16-17 |
| Same, official weights | 29:10:05 wall = 116.672 GPU-hours | same, line 1650 |
| Concurrency behind those numbers | Four services per GPU, 16 slots; policy and simulator share the GPUs; videos off; RoboTwin commit `0aeea2d` | same, lines 1675-1678, 909-910 |
| Smaller policies in the same paper | Qwen3.5-0.8B VLA: 4.15 h + 5.52 h wall on four GPUs, six workers per GPU, 10,000 episodes | same, Table 6 (lines 893-900) |
| Plus paper | Reports no evaluation time or GPU-hours | grep of `lit/txt/2603.22078.txt` |

Derived by me, not reported anywhere: 135.046 GPU-hours / 10,000 = 0.0135 H200 GPU-hours per episode, or about 194
seconds per episode per slot. The full Plus protocol (20,000 episodes) at that rate is about 270 GPU-hours, which
is about 135 hours of wall time on two cards if four slots per card also work on the Blackwell cards. At the
0.8B-VLA rate (at most 38.7 GPU-hours per 10,000 episodes) it is about 77 GPU-hours, or about 39 hours on two
cards. A 10-task subset is one fifth of either figure.

## Blockers and risks

1. No adapter for any WAM in Plus, and Plus is 10 months behind upstream (old policy interface). Our model needs its
   own `deploy_policy.py`; adapters written for upstream main (XPolicyLab `model.py`) do not plug in directly.
2. Blackwell build: the pinned stack is torch 2.4.1 / CUDA 12.1. server03 needs torch 2.7.1+cu128, cuRobo v0.7.8
   compiled for sm_120, and an nvcc 12.8 installed without root (server03 only has 12.4).
3. Intermittent SAPIEN render hangs are reported on RTX PRO 6000 Blackwell with no fix. On server03 a hung job
   holds a card idle, which the admin's guard kills after 30 minutes, so a per-episode timeout and restart is
   required.
4. The expert check cannot be switched off in Plus and is not reproducible across runs. Paired comparisons of
   loop settings need a cache of valid seeds plus the per-seed episode info, per task and per config (400 pairs).
5. Cost: 20,000 episodes, each preceded by an expert rollout. A full run is days on two cards for a Wan-5B-class
   policy; plan a task subset.
6. Known suite defects: noise severity fixed at 2; the language branch is missing in the two-env client.
7. server01 cannot run it at all (no Vulkan). server02 (A6000, full Vulkan stack per the project memory) would
   fit the pinned torch 2.4.1 stack, but its use for this project has not been approved.

Other clones under `tmp/feas/` belong to other feasibility checks and were left alone; the two directories of
this check (`rtplus_clones`, `rtplus_work`) were deleted.
