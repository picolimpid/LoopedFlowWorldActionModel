# Feasibility: RoboCasa-GR1 tabletop benchmark (24 tasks)

Checked 2026-12-09 against the repositories and model cards. Nothing was installed, downloaded or run.
An earlier, interrupted run had saved clones and API responses; every fact below was re-read today, and the
items marked (live) were re-fetched today from the source.

**Verdict: ready.** Code, simulator assets and checkpoints are all public and ungated, and the released
LoopedWAM evaluation should run as written on server03 (NVIDIA EGL present, torch 2.7.1+cu128, 0.58B model).
Setup is routine (two environments, about 21 GB of downloads). Running on server01 needs a small OSMesa patch,
and software rendering of the 1280x800 camera has not been timed.

## Facts

| # | Fact | Source |
|---|------|--------|
| 1 | LoopedWAM pins three repositories for this benchmark: robosuite `v1.5.1`, `robocasa/robocasa-gr1-tabletop-tasks` at `4840e671596f93ca03651524b9f72ffb1aadfeff`, `starVLA/starVLA` at `13d8ad43eb4128554c57227507055ecf9c3a62a2`. The simulator gets its own Python 3.10 venv with CPU torch 2.7.1, numpy 1.26.4, mujoco 3.2.6, gymnasium 1.2.2. | `tmp/feas/loopedwam_ucf/repo/experiments/robocasa_gr1/setup_robocasa_gr1.sh` |
| 2 | The pinned task commit is still the head of `robocasa-gr1-tabletop-tasks` (last commit 2025-08-09); LoopedWAM head is `51aac25` (2026-11-19); starVLA has moved on (head `68239d1`, default branch `starVLA_dev`). Isaac-GR00T pins the same task commit. (live, `git ls-remote`) | https://github.com/robocasa/robocasa-gr1-tabletop-tasks ; https://github.com/anhdao69/LoopedWAM ; https://github.com/starVLA/starVLA ; https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/eval/sim/robocasa-gr1-tabletop-tasks/setup_RoboCasaGR1TabletopTasks.sh |
| 3 | Licences: task code MIT (NVIDIA GEAR); starVLA MIT with an added attribution clause; LoopedWAM code MIT, weights Apache-2.0. | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/blob/4840e67/LICENSE ; https://github.com/starVLA/starVLA/blob/13d8ad4/LICENSE ; `tmp/feas/loopedwam_ucf/repo/LICENSE` ; https://huggingface.co/api/models/anhdao69/LoopedWAM |
| 4 | Assets: `download_tabletop_assets.py -y` fetches four zips from utexas.box.com (textures 0.54 GB, fixtures 0.47 GB, objaverse 2.12 GB, generative textures 0.59 GB; the 5.80 GB `aigen_objs` zip is skipped) and two from the HF dataset `nvidia/PhysicalAI-DigitalCousin-Assets` at revision `1b01883` (lightwheel 0.21 GB, sketchfab 0.06 GB). About 4.0 GB zipped, no login, not gated. (live, sizes from one-byte range requests and the HF API) | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/blob/4840e67/robocasa/scripts/download_kitchen_assets.py ; `.../download_groot_assets.py` ; https://huggingface.co/api/datasets/nvidia/PhysicalAI-DigitalCousin-Assets?blobs=true |
| 5 | Asset licences are mixed: lightwheel CC-BY 4.0, sketchfab CC-BY or CC-BY-NC per asset, objaverse per-object CC licences; the HF asset dataset is tagged cc-by-nc-4.0. Research use is fine, commercial use is not. | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/blob/4840e67/robocasa/models/assets/LICENSE ; HF API as above |
| 6 | Cameras and resolution: one camera (`egoview`), rendered at 1280x800 every control step, then cropped, padded and resized to 256x256. Two 256x256 keys are produced; evaluations use the background-cropped one (`video.ego_view_bg_crop_pad_res256_freq20`, renamed `video.ego_view`). The crop asserts an 800x1280 input, so the render size cannot be lowered without changing code and image statistics. | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/blob/4840e67/robocasa/models/robots/__init__.py (`GR1ArmsAndWaistKeyConverter.get_camera_config`) ; `.../robocasa/utils/gym_utils/gymnasium_groot.py` ; https://github.com/starVLA/starVLA/blob/13d8ad4/examples/simBenchmarks/Robocasa_tabletop/eval_files/simulation_env.py |
| 7 | Control runs at 20 Hz; state and action are 29 joints (7+7 arms, 6+6 hands, 3 waist), absolute joint targets. | `.../robocasa/environments/tabletop/tabletop.py` line 278 ; `tmp/feas/loopedwam_ucf/repo/src/loopedwam/data/robocasa_gr1.py` |
| 8 | Episode length: every episode runs the full 720 environment steps. The env is built with `ignore_done=True` and the wrapper ends an episode only at `max_episode_steps`; success is "reward > 0 at any step". At 12 actions per query that is 60 policy queries per episode. | `.../robocasa/utils/gym_utils/gymnasium_basic.py` ; starVLA `eval_files/wrappers/multistep_wrapper.py` and `simulation_env.py` at `13d8ad4` |
| 9 | Protocol used by LoopedWAM (starVLA Robocasa_tabletop): 24 tasks x 50 episodes = 1,200 episodes, 720 steps, 12 of 32 predicted actions executed per query, env seed 0, policy-noise seed 42, one env per task (`n_envs=1`), up to 24 simulator processes at once (`--parallel 24`), one policy server per GPU. Scoring is local (per-task JSON plus `summary.json`); there is no evaluation server. | `tmp/feas/loopedwam_ucf/repo/experiments/robocasa_gr1/eval_robocasa_gr1.py` ; `.../sim_client.py` ; `tmp/feas/loopedwam_ucf/repo/README.md` |
| 10 | Protocols differ between groups, so published numbers are not directly comparable: starVLA 50 episodes, 12 actions per query, `n_envs=1`; Isaac-GR00T `--n-action-steps 8 --n-envs 5` (N1.7 table uses 20 trials per task); OpenWAM 10 episodes per task (240 total), 16 actions per query. | https://github.com/starVLA/starVLA/blob/13d8ad4/examples/simBenchmarks/Robocasa_tabletop/README.md ; https://github.com/NVIDIA/Isaac-GR00T/blob/main/examples/robocasa-gr1-tabletop-tasks/README.md (live) ; https://github.com/OpenWAM-Official/OpenWAM/blob/main/benchmarks/robocasa_gr1/README.md (live) |
| 11 | Rendering backend: every released harness sets `MUJOCO_GL=egl` (LoopedWAM hard-codes it and passes `MUJOCO_EGL_DEVICE_ID`; OpenWAM says rendering "needs a working NVIDIA EGL runtime"). robosuite v1.5.1 forces EGL unless `MUJOCO_GL` is `osmesa` or `glx`, and has an OSMesa context, so software rendering is supported by the code but used by nobody. (live: file identical to tag v1.5.1) | `eval_robocasa_gr1.py` (env dict of the simulator client) ; https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.5.1/robosuite/utils/binding_utils.py lines 37-43, 68-71 ; OpenWAM README as above |
| 12 | Reported wall time (maintainer, one H100, GR00T policy): 50 episodes take about 30 min at `n_envs=1` (about 36 s per episode) and about 13 min at `n_envs=5`. A user reported 1,002 s for 100 episodes at `n_envs=5`. Neither LoopedWAM nor starVLA states a wall time for the 1,200-episode protocol. | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/18 ; https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/4 |
| 13 | LoopedWAM checkpoints: `anhdao69/LoopedWAM`, Apache-2.0, not gated, 14.46 GB in total; `robocasa_gr1/LoopedWAM/policy.pt` 2.34 GB and `robocasa_gr1/LoopedWAM-E/policy.pt` 2.34 GB (FP32, 0.58B parameters). They also need the VAE (0.51 GB) and UMT5-XXL encoder (11.36 GB) from `Wan-AI/Wan2.1-T2V-1.3B` (Apache-2.0, 17.6 GB whole repo). (live) | https://huggingface.co/api/models/anhdao69/LoopedWAM?blobs=true ; https://huggingface.co/anhdao69/LoopedWAM/raw/main/README.md ; https://huggingface.co/api/models/Wan-AI/Wan2.1-T2V-1.3B?blobs=true |
| 14 | LoopedWAM inference settings: 256x256 single frame, encoded once into a 30-layer video key/value cache; no future video is generated at test time; a 32-action chunk is denoised with Euler steps (CFG 1). LoopedWAM: 4 action loops, N = 10 steps by default. LoopedWAM-E: `--action-loops {1,2,4}` x `--steps {2,5,10}`, passed per call to `infer_action`. Policy env pins torch 2.7.1 / torchvision 0.22.1 (cu128), transformers 4.49.0; no custom CUDA extensions. | `tmp/feas/loopedwam_ucf/repo/src/loopedwam/policy.py` ; `.../models/loopedwam.py` ; `.../models/elastic.py` ; `.../experiments/robocasa_gr1/policy_server.py` ; `pyproject.toml` ; `README.md` |
| 15 | OpenWAM-Alpha-Sim-RoboCasa-GR1: `OpenWAM/OpenWAM-Alpha-Sim-RoboCasa-GR1`, Apache-2.0, not gated, 24.8 GB (one safetensors); Wan2.2-TI2V-5B backbone (repo 34.2 GB; VAE 2.82 GB, T5 11.36 GB). Deploy defaults: 10 denoising steps, sync, 33 frames at stride 4 (9 video frames), 32-action chunk, 384x320, EEF-33 actions solved by IK in the client; recommended run executes 16 actions per chunk with the DiT cache off. Reported 60.5% (paper) / 63.3% (240-episode validation). Pins torch 2.7.1+cu128. (live) | https://huggingface.co/api/models/OpenWAM/OpenWAM-Alpha-Sim-RoboCasa-GR1?blobs=true ; https://huggingface.co/OpenWAM/OpenWAM-Alpha-Sim-RoboCasa-GR1/raw/main/config.yaml ; https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/deploy.yaml ; `.../benchmarks/robocasa_gr1/README.md` ; `.../docker/requirements-cu128.txt` |
| 16 | GR00T: `nvidia/GR00T-N1.6-3B` (6.57 GB, not gated, NVIDIA non-commercial licence) is evaluated on these tasks directly with `--embodiment-tag GR1`, 47.6% average; 4 action denoising steps, action horizon 50 in the config, 8 executed. `nvidia/GR00T-N1.7-3B` (6.93 GB, NVIDIA open model licence) retired that tag; a community fine-tune exists (`nvkartik/GR00T-N1.7-3B-RoboCasa-GR1-Tabletop-60k`, 6.92 GB). `youliangtan/gr00t-n1.5-robocasa-tabletop-posttrain` (7.59 GB) is the N1.5 post-trained model. | https://huggingface.co/api/models/nvidia/GR00T-N1.6-3B?blobs=true ; https://huggingface.co/nvidia/GR00T-N1.6-3B/raw/main/config.json ; https://github.com/NVIDIA/Isaac-GR00T/blob/n1.6-release/examples/robocasa-gr1-tabletop-tasks/README.md ; main-branch README as in row 10 ; HF API for the other ids |
| 17 | Other public checkpoints (all ungated): `StarVLA/Qwen3-VL-GR00T-Robocasa-gr1` 10.0 GB (47.8%, 4 action steps, horizon 16) and `StarVLA/Qwen3-VL-OFT-Robocasa` 9.79 GB (48.8%), no licence tag; `TeliMa/dit4dit_robocasa_gr1` 21.3 GB, Apache-2.0 (DiT4DiT, a video-action model on Cosmos-Predict2.5-2B; 1 future-video step, 4 action steps, horizon 16); `RLWRLD/RLDX-1-FT-GR1` 13.8 GB, RLWRLD model licence; `Vincent2311/VP-VLA-Robocasa-Tabletop` 9.79 GB checkpoint. | https://huggingface.co/api/models/<id>?blobs=true for each id ; config.yaml of the StarVLA and TeliMa repos ; starVLA Robocasa_tabletop README |
| 18 | Training data (not needed for inference): 24 `gr1_unified.*_1000` folders of `nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim` (CC-BY-4.0, not gated), 1.3-2.0 GB per folder in the two folders measured, so roughly 30-50 GB; LoopedWAM's VAE latent cache for it is 590 GB. (live) | https://huggingface.co/api/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f/<folder>?recursive=true ; `tmp/feas/loopedwam_ucf/repo/README.md` |
| 19 | Our machines: server01 has 96 cores, Python 3.10 with venv, and an OSMesa prefix (`envs/lwam_osmesa`), but no NVIDIA EGL. server03 has 96 cores, `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` and `libEGL_nvidia.so.580.65.06`, but only system Python 3.12 (no 3.10). disk1 has 871 GB free. | commands run today (`nproc`, `ls`, `df`, one read-only `ssh uiuc-server03`) ; memory note `gpu-rendering-by-server.md` |
| 20 | Known problems: EGL initialisation failures on headless or Docker hosts (`'MjRenderContextOffscreen' object has no attribute 'con'`); Box download failures for `textures.zip`; sketchfab `book` assets missing from the HF zip (the object sampler prints a warning and skips a category with no files; `book` is one of four optional back-edge distractors in the task generator `tabletop_24dc.py`); starVLA's vectorised evaluation reuses env 0's instruction for all parallel envs (LoopedWAM avoids it with `n_envs=1`); several reports of failing to reproduce the starVLA and GR00T numbers. LoopedWAM has 4 open issues, none about this evaluation (one questions the paper's 2.05 GB peak-memory figure against 2.34 GB of FP32 weights). | https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/9 , /7 , /17 , /26 , /22 , /27 ; https://github.com/starVLA/starVLA/issues/400 , /392 , /355 , /231 ; https://github.com/anhdao69/LoopedWAM/issues/3 |

## Loop knobs available without retraining

- LoopedWAM-E: action loops Ka in {1, 2, 4} and action denoising steps N in {2, 5, 10}; both are arguments of
  `infer_action`, so they can be chosen per query. The released schedules are flat (same Ka at every step);
  a per-step schedule would need a few lines in `elastic.py` and is outside what the checkpoint was distilled for.
- Replan interval: `--n-action-steps` 1-32 (12 by default).
- No video-generation steps exist at test time (the frame is encoded once into a key/value cache), so there is
  no video branch to skip; reuse of that cache across queries is not implemented.
- OpenWAM on the same benchmark adds: joint video+action denoising steps (`--denoise-steps`), async denoising,
  `--inference-horizon`, and a built-in DiT velocity cache that skips the video DiT when the prediction is
  stable (cosine threshold 0.99, at most 3 skips).
- No decision model or weight rewrite is used by any of these harnesses to set loops or steps.

## Cost estimates (not measured here)

- Disk for LoopedWAM on this benchmark: about 21 GB of downloads (4.7 GB checkpoints, 11.9 GB Wan2.1 VAE + T5,
  4.0 GB asset zips) plus two environments; about 30 GB in all. OpenWAM adds up to 39 GB (24.8 GB checkpoint, Wan2.2 VAE 2.8 GB, T5 11.4 GB), GR00T N1.6 6.6 GB.
- GPU memory for one LoopedWAM policy server: about 15 GB (2.34 GB weights, 0.5 GB VAE, 11.4 GB BF16 text
  encoder on the GPU), an estimate from file sizes; fits an A6000.
- Time: simulation dominates. At the maintainer's 36 s per episode, 1,200 episodes are about 12 process-hours;
  with 24 simulator processes that is roughly 0.5-1 h per operating point, and 5-9 h for all nine LoopedWAM-E
  budgets. The policy itself costs 60 queries x 25-86 ms, a few seconds per episode, so savings from fewer
  loops show up in policy latency, not in evaluation wall time.

## Blockers and work items

1. Nothing has been run yet: build the policy env (torch 2.7.1+cu128) and the simulator env on the shared
   disk, download about 21 GB, and time one task before planning sweeps.
2. server03 has no Python 3.10: set `PYTHON` to a conda or uv 3.10 interpreter on the shared disk (GR00T's
   setup shows the simulator also works on Python 3.12 with gymnasium 0.29.1).
3. server01 cannot use EGL. The simulator client would need `MUJOCO_GL=osmesa` in place of the hard-coded
   `egl` in `eval_robocasa_gr1.py`. Software rendering of 1280x800 frames, 720 per episode, is untimed and
   may be several times slower than EGL.
4. server03 limits: two cards, no idle card holding. One 1,200-episode run per launch fits that rule.
5. Paired comparisons across loop budgets need identical scenes. LoopedWAM seeds each env at construction
   (`seed * 1000 + idx`), but whether episode k is the same scene under two budgets has not been verified.
   The gym wrapper exposes no state save/restore, so branching from saved states needs extra code.
6. Per-task estimates are noisy at 50 episodes per task (about 7 points standard error at 50% success).
7. Asset licences include non-commercial terms.

Clones used for this check were deleted from `tmp/feas/robocasa_gr1`; `tmp/feas/loopedwam_ucf` was kept.
