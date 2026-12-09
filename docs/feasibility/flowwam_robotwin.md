# FlowWAM on RoboTwin 2.0: feasibility check (2026-12-09)

Checked against the repositories, the Hugging Face API, model cards, docs and issue trackers. Nothing was installed
or run, and no weights or datasets were downloaded, so every statement about behaviour comes from reading code and
reports, not from a test. Entries marked *(estimate)* or *(inference)* are mine; no source states them.

**Verdict: possible with work.** Code and weights are public (Apache-2.0, not gated), the model should fit one
RTX A6000 48 GB, and the loop settings are launch arguments. All of the work is around the simulator:

1. Pin RoboTwin to branch `stable_2.0` (commit `13c3c47`). FlowWAM's client does not fit the current `main`.
2. Run the simulator on server02 or server03, not server01: it ray-traces its cameras through NVIDIA Vulkan.
   server02 (A6000) matches RoboTwin's pinned stack, but this project has no permission to use it yet.
   server03 (Blackwell, two cards allowed) needs a newer build and has an open report of render hangs.
3. Build the RoboTwin env (cuRobo v0.7.8 compiled from source, SAPIEN 3.0.0b1, two small package patches).
4. Freeze the episode list once (seed, instruction, expert information) and patch `eval_policy.py` to read it.
   The stock script admits seeds with a planner that is not reproducible, so two runs can test different episodes.
5. Patch the FlowWAM server for paired runs: seed the action noise, take loop settings per request, and expose
   early exit of the video loop.
6. Measure latency first and evaluate a subset of tasks: the full protocol is 10,000 episodes, by my estimate
   250 to 600 hours for one simulator and one model server.

Source keys:
- **FW:path** = file in https://github.com/YixiangChen515/FlowWAM at commit `68abaa2` (2026-07-14), that is
  `https://github.com/YixiangChen515/FlowWAM/blob/68abaa2b4c609febcc7b230cf06407880e85f5b8/<path>`. **FW#N** = issue N.
- **RS:path** = file in https://github.com/RoboTwin-Platform/RoboTwin on branch `stable_2.0`
  (`.../blob/13c3c47ff4312dd62484bcd51be034af55c062d1/<path>`). **RM:path** = the same repository on `main` at
  `1170211` (2026-12-01). **RT#N** = issue or pull request N there. **RT-log** = `git log` on a blobless clone.
- **SAP:path** = file in https://github.com/haosulab/SAPIEN at tag `3.0.0b1`. **SAP#N**, **CU#N**
  (https://github.com/NVlabs/curobo) and **MS#N** (https://github.com/mani-skill/ManiSkill) are issues.
- **HF:x** = `https://huggingface.co/api/<x>?blobs=true`; sizes are the byte counts it returns.
- **DOC-I** = https://robotwin-platform.github.io/doc/usage/robotwin-install.html, **DOC-C** =
  https://robotwin-platform.github.io/doc/common-issue/index.html.
- **LR** = LeRobot's RoboTwin recipe: https://huggingface.co/docs/lerobot/robotwin.md and
  https://raw.githubusercontent.com/huggingface/lerobot/main/docker/Dockerfile.sim.
- **P** = `/mnt/disk1/hanqim2/loopworldmodel/lit/txt/2607.13017.txt` (the FlowWAM paper).
- **RSK** = https://arxiv.org/pdf/2611.03850 (v2, "RoboScope Kit"). A paper, used only for timing and memory
  figures that no repository documents.
- **MEM** = `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md`.

The clones I read from were deleted afterwards; the keys give the commit of each.

## 1. Code and weights

| Fact | Source |
|---|---|
| Code is public under Apache-2.0: inference server, RoboTwin client, training code, data-generation patch. Created 2026-07-13, last push 2026-07-15. | https://api.github.com/repos/YixiangChen515/FlowWAM, FW:README.md |
| Checkpoint repo `YixiangChen/FlowWAM`, Apache-2.0, not gated: `flowwam_robotwin.safetensors` 13,249,920,488 B (13.25 GB) plus `flowwam_robotwin_action_norm_stats.npz` (612 B). `flowwam_worldarena_stage1.safetensors` (10.14 GB) is a world-model checkpoint, not needed. | HF:models/YixiangChen/FlowWAM, https://huggingface.co/YixiangChen/FlowWAM |
| The base model is needed too, because the loader builds the Wan pipeline and then overwrites the DiT with the checkpoint: `Wan-AI/Wan2.2-TI2V-5B`, Apache-2.0, not gated, 34.20 GB (text encoder 11.36, DiT 20.00, VAE 2.82), and the tokenizer files `google/*` of `Wan-AI/Wan2.1-T2V-1.3B` (21 MB). | HF:models/Wan-AI/Wan2.2-TI2V-5B, HF:models/Wan-AI/Wan2.1-T2V-1.3B, FW:inference/pipeline_loader.py, FW:README.md |
| Only one policy checkpoint exists. The EgoDex-pretrained stage-1 weights are not released (FW#3, open, no reply), and neither card nor README says which column of the paper's table the released file is. | FW#3, https://huggingface.co/YixiangChen/FlowWAM |
| Training data `YixiangChen/FlowWAM_RoboTwin` (Apache-2.0, not gated, 504.7 GB) is not needed for evaluation. Eight of its archives fail to download (FW#2, open, no reply). | HF:datasets/YixiangChen/FlowWAM_RoboTwin, FW#2 |
| The server's requirements are pure Python: no torch pin, no compiled CUDA extension. "Tested with torch 2.5.1 / torchvision 0.20.1 on CUDA 12.4", Python 3.10. | FW:requirements.txt, FW:README.md |
| Model server and simulator are two processes in two conda envs, joined by a WebSocket (`SERVER_HOST`, `SERVER_PORT`), so they can be on different machines. One server per GPU on ports 8000+g (`NUM_GPUS=4 bash eval_all.sh demo_clean`). | FW:README.md, FW:inference/robotwin_policy/eval.sh, FW:inference/robotwin_policy/eval_all.sh |
| None of the three open issues is answered by the authors, and none reports an evaluation run, so the tracker holds no independent confirmation of the published numbers. | https://api.github.com/repos/YixiangChen515/FlowWAM/issues |

## 2. Released inference settings

| Setting | Value | Source |
|---|---|---|
| Model | Wan2.2-TI2V-5B DiT with an RGB and an optical-flow stream, plus an action expert of about 780M parameters (30 layers, width 1024) that reads the DiT's hidden states of every layer; bf16 | P Table 3, FW:inference/pipeline_loader.py |
| Video denoising | 25 steps (`VIDEO_INFERENCE_STEPS`), `SIGMA_SHIFT=5.0`, one conditional forward per step (no classifier-free guidance) | FW:inference/start_server.sh, FW:inference/flow_action_server.py L199-L219, P Table 3 |
| Action denoising | 50 steps (`ACTION_INFERENCE_STEPS`; the Python default is 10, the launch script sets 50), `ACTION_SNR_SHIFT=5.0` | FW:inference/start_server.sh, FW:inference/flow_action_server.py L253-L296 |
| Horizon | 9 video frames (3 latent frames) and 33 action steps: the current joint state plus 32 actions | FW:inference/start_server.sh, P Table 3 |
| Resolution | 320x256 per camera; the head view above two half-size wrist views gives one 320x384 image | FW:inference/start_server.sh, FW:inference/flow_action_server.py, P Table 3 |
| Replan interval | 25 actions (`EXECUTE_WINDOW=25`): the client asks for 26 steps and skips the first, which is the current joint state. One camera render per replan (`skip_get_obs_within_replan: true`). Instruction type `unseen`. | FW:inference/robotwin_policy/eval.sh, FW:inference/robotwin_policy/deploy_policy.yml, FW:inference/robotwin_policy/deploy_policy.py |
| Work per replan | 25 DiT forwards, 1 more DiT forward to read the per-layer features (labelled as noise level `ACTION_COND_SIGMA=0.0`), 50 action-expert forwards. `load_models_to_device` also moves models between CPU and GPU on every call *(my reading of the code)*. | FW:inference/flow_action_server.py L199-L298, FW:diffsynth/utils/__init__.py |

## 3. What can change at inference without retraining

| Knob | Status | Source |
|---|---|---|
| Video denoising steps | Free: `VIDEO_INFERENCE_STEPS`, any count. | FW:inference/start_server.sh |
| Action denoising steps | Free: `ACTION_INFERENCE_STEPS`, any count. | FW:inference/start_server.sh |
| Replan interval | Free from 1 to 32 actions (`EXECUTE_WINDOW`); the client rejects `action_chunk_size + overlap > 33`. `overlap` blends consecutive chunks. | FW:inference/robotwin_policy/eval.sh, FW:inference/robotwin_policy/flowwam_model.py |
| Early exit of the video loop | Supported by training, not by the server. Training noises the conditioning video with probability 0.5 (`COND_NOISE_PROB`, default of `train.sh`) to a random level over the whole schedule and tells the action expert that level, so the expert has seen partly noised video. The server always runs every video step, and `--action_cond_sigma` changes only the label. Stopping the loop at step k and passing that timestep is a patch of about ten lines *(inference)*. | FW:training/flow_action_train.py L769-L799 and L1158, FW:training/train.sh L81, FW:inference/flow_action_server.py L231-L241 and L481 |
| Sampler shift | `SIGMA_SHIFT` (video) is a free sampler setting. `ACTION_SNR_SHIFT` and `COND_LAYER_STRIDE` "must match training". | FW:inference/flow_action_server.py L474-L484 |
| Fixed by training | 33 action steps and 9 video frames, 14-D actions, 30 action layers, velocity target, the trained resolution. | https://huggingface.co/YixiangChen/FlowWAM |
| Not available | A guidance scale: neither loop uses guidance. | FW:inference/flow_action_server.py |

All of these are launch arguments of the server, so comparing settings means one server per setting or a small
patch that accepts them per request.

## 4. Which RoboTwin commit

| Fact | Source |
|---|---|
| FlowWAM's client is a `policy/flowwam/` package "driven by RoboTwin's stock `script/eval_policy.py`". The README pins no RoboTwin commit. | FW:README.md, FW:inference/robotwin_policy/eval.sh |
| On branch `feat/xpolicylab`, `85c7f84` (2026-07-11) deleted `script/eval_policy.py`, `4f00483` (2026-07-14) renamed `script/` to `scripts/` and deleted every `policy/*`, and `2a6d9f5` (2026-07-14) added the `XPolicyLab` submodule. They reached `main` in merge `13fabb8` (pull request 480, 2026-08-07 02:14 +08:00). | RT-log |
| **Last compatible commit: `13c3c47ff4312dd62484bcd51be034af55c062d1`** (2026-07-26), the first parent of that merge and the head of branch `stable_2.0`. On that branch `envs/` last changed on 2025-10-22 (`6e75b8b`), so it is the simulator code FlowWAM was evaluated on *(inference)*. | RT-log, https://github.com/RoboTwin-Platform/RoboTwin/tree/stable_2.0 |
| `main` has 24 later commits that touch `envs/`, including reproducibility fixes that `stable_2.0` lacks (section 9). Its evaluator speaks the XPolicyLab client protocol, which FlowWAM's client does not. | RT-log, RM:scripts/eval_policy_xpolicylab.py |

## 5. Does evaluation need torch CUDA in the simulator process

| Fact | Source |
|---|---|
| As shipped, yes. `eval_policy.py` hard-codes `expert_check = True` (L200) and runs the scripted expert, planned by cuRobo, on every candidate seed (L225); only seeds the expert solves are used (L246). | RS:script/eval_policy.py |
| cuRobo cannot be left out or put on the CPU without a patch: the `CuroboPlanner` class is defined inside a `try:` (L13-L30) and calls `.cuda()` directly (L131, L211, L216); `robot.py` imports it unconditionally (L15) and `set_planner()` builds one per arm for every robot (L257-L275). "curobo is CUDA-only" (RT#504). | RS:envs/robot/planner.py, RS:envs/robot/robot.py, RT#504 |
| The policy's own actions need no GPU planner: `take_action` time-parameterises each joint target with mplib TOPP on the CPU. | RS:envs/_base_task.py L1479-L1665 |
| pytorch3d is optional: imported in a try/except and used for point clouds only, which both task configs switch off. "If you are not using 3D data, a failed installation of pytorch3d will not affect the functionality of the project." | RS:envs/camera/camera.py, RS:task_config/demo_clean.yml, RS:task_config/demo_randomized.yml, DOC-I |
| Skipping the expert with a precomputed list is an established practice: `main` has an `--expert_check` flag; "Given a verified seed cache, the runtime skips this check and, for joint-position actions, cuRobo initialization" (RSK); "Expert-valid seeds were obtained from a cached expert-validation list" (RT#570). | RM:scripts/eval_policy_xpolicylab.py, RSK section 3.6, RT#570 |
| On `stable_2.0` the patch has three parts *(inference from the code)*: read seed, expert `episode_info` and instruction from a file; restore `arm_tag` (and `origin_z`) for open_laptop, place_object_scale and put_object_cabinet, whose `check_success` reads values that only the expert run sets; make the cuRobo import and planner lazy. The simulator then needs Vulkan but no torch CUDA. The list itself must be built once with cuRobo on a CUDA card. | RS:envs/open_laptop.py, RS:envs/place_object_scale.py, RS:envs/put_object_cabinet.py, LR |

## 6. torch 2.7+, CUDA 12.8, RTX 50-series and Blackwell

| Fact | Source |
|---|---|
| Official pins: torch 2.4.1, sapien 3.0.0b1, mplib 0.2.1, cuRobo v0.7.8 built from source, warp-lang 1.12.0; Python 3.10, "CUDA version: 12.1 (Recommended)". `main` still pins torch 2.4.1. | RS:script/requirements.txt, RS:script/_install.sh, RM:scripts/requirements.txt, DOC-I |
| A tested recipe with torch 2.7.1 exists: LeRobot builds RoboTwin at `0aeea2d` (an ancestor of `stable_2.0` with the same `envs/`) with nvcc 12.8, torch 2.7.1, sapien 3.0.0b1, mplib 0.2.1, pytorch3d from source and cuRobo v0.7.8 with warp-lang 1.12.1. Its default CUDA architecture list ends at 9.0, so Blackwell (12.0) has to be added. | LR, RT-log |
| SAPIEN 3.0.0b1 on RTX 50-series and Blackwell: the bundled OIDN 2.0.1 fails ("OIDN Error: unsupport device type: CUDA"). The fix is to copy OIDN 2.3.3 libraries into `site-packages/sapien/oidn_library/` and edit `sapien/_oidn_tricks.py`. Reported solved on an RTX 5090 and on an RTX PRO 6000 Blackwell. | RT#52, SAP#243 |
| Open problem on our server03 card type: "Intermittent SAPIEN render hangs on RTX PRO 6000 Blackwell during RoboTwin evaluation" (driver 580.159.03, torch 2.7.1+cu128, SAPIEN 3.0.0b1). Some seeds hang without output, also with `clear_cache_freq: 1` and the denoiser off. Opened 2026-07-26, no maintainer answer. | RT#477 |
| cuRobo 0.7.x on Blackwell has two kernel faults with workarounds: "too many resources requested for launch" on an RTX 5090 with torch 2.7.0+cu128 (add `-maxrregcount=64`), and "illegal memory access" on an RTX PRO 6000 Blackwell (remove the fast-math nvcc flags). The maintainers fixed both in v0.8, which RoboTwin cannot use because its API changed. | CU#716, CU#732, RT#449 |
| One user reports cuRobo v0.7.8 "rebuilt for sm_120" running with torch 2.7.1+cu128 on an RTX PRO 6000 Blackwell. cuRobo built with nvcc 12.6 against torch 2.6.0+cu126 also works. warp-lang must stay below 1.13, which removed `wp.torch`. | RT#572 (comment of 2026-12-09), RT#452, LR |
| ManiSkill, which uses the same renderer: RTX 5090 users report a segmentation fault, while a maintainer has it "working fine on my 5090" with `mani-skill-nightly` (open). Another user runs SAPIEN 3.0.0b1 ray tracing on Blackwell with CUDA 12.8. | MS#1323, MS#1522 |
| pytorch3d: no report specific to Blackwell found. LeRobot compiles it against torch 2.7.1; we do not need it. | LR |
| A6000: the pinned stack is the documented path. The docs warn that "Hopper/Ampere series GPUs (e.g., A100, H100) may occasionally experience unexpected hangs" and advise deleting `assets/objects/objaverse/pencil`; the reports are for data-centre cards, and "3090 works well for me". I found no report that names the A6000. | DOC-C, RT#83 |
| On our machines *(inference)*: server02 runs the pinned stack unchanged. server03 needs torch cu128 in both envs, nvcc 12.8 from conda (its toolkit is 12.4), the two cuRobo build changes, the OIDN swap, and a watchdog that restarts hung episodes. | MEM, CU#716, CU#732, RT#52, RT#477 |

## 7. Assets and disk

| Fact | Source |
|---|---|
| `assets/_download.py` fetches three files of the dataset `TianxingChen/RoboTwin2.0` (MIT, not gated): `background_texture.zip` 10,970,687,027 B (10.97 GB), `embodiments.zip` 219,847,741 B (0.22 GB), `objects.zip` 3,737,778,549 B (3.74 GB). Total 14,928,313,317 B (14.93 GB). | RS:assets/_download.py, HF:datasets/TianxingChen/RoboTwin2.0 |
| The rest of that dataset repository (1,530 GB of demonstrations) is not needed. LeRobot skips the background textures; they are used by the randomized setting. | HF:datasets/TianxingChen/RoboTwin2.0, LR |
| Downloads for evaluation: 13.25 + 34.20 + 0.02 + 14.93 = 62.4 GB. With unzipped assets, two conda envs and episode videos, plan about 100 GB *(estimate)*. | computed from the rows above |

## 8. Rendering and GPU memory

| Fact | Source |
|---|---|
| Camera images are ray-traced by default, and this is hard-coded: shader `rt`, 32 samples per pixel, path depth 8, denoiser `oidn`. No config key switches it in either repository layout; turning it off is a code edit and changes the images the policy was trained on. | RS:envs/_base_task.py L214-L217, RM:envs/_base_task.py L215-L218, RT#504 |
| It needs an NVIDIA RTX card with the Vulkan driver: "Ray tracing: NVIDIA Driver >= 470", "Denoising (OIDN): NVIDIA Driver >= 520". `eval.sh` points Vulkan at `/etc/vulkan/icd.d/nvidia_icd.json`. Mesa's software Vulkan has no ray tracing ("lavapipe reports `rayTracing=0`"). | DOC-I, FW:inference/robotwin_policy/eval.sh, RT#504 |
| server01 has only the NVIDIA compute libraries and Mesa, so the simulator cannot run there. server02 (driver 550.107.02) and server03 (driver 580.65.06) have the full graphics stack. | MEM |
| GPU memory per simulator process is not documented by RoboTwin. Measured by others: 3.3 GiB per simulator process on the clean setting without the expert; 41.0 GiB peak for 8 simulator workers plus one 3B policy model on a 48 GiB card, and 16 workers ran out of memory. | RSK appendix B.4 and Table 18 |
| Under the randomized setting memory grows between cache clears (`clear_cache_freq: 5`): +110 MiB of host memory per episode measured, because every episode loads new clutter meshes. | RS:task_config/demo_randomized.yml, RT#573 |
| Sharing a card has a known failure: "Diagnostic workers shared a GPU with another evaluation. Startup logs included OIDN out-of-memory errors". | RT#570 |
| One render of the three policy cameras (320x240 each) takes about 30 ms, of all four about 42 ms. | RSK appendix D.3, RS:envs/camera/camera.py |
| FlowWAM server memory *(estimate from file sizes, not measured, not published)*: DiT 10 GB and action expert 1.6 GB in bf16 stay on the GPU; the text encoder (11.4 GB) and VAE (1.4 GB) are loaded when used. About 13 GB with offloading, about 25 GB with everything resident. One A6000 48 GB is enough. | HF:models/Wan-AI/Wan2.2-TI2V-5B, HF:models/YixiangChen/FlowWAM, FW:diffsynth/pipelines/wan_video_new.py |

## 9. Step limits, seeds, determinism, saved state

| Fact | Source |
|---|---|
| Step limits count policy actions and are per task: 400 (24 tasks), 500 (5), 600 (3), 700 (7), 800 (3), 900 (2), 1200 (4), 1500 (open_microwave), 1700 (put_bottles_dustbin). Mean 620. The file is identical on `main`. | RS:task_config/_eval_step_limit.yml, RM:env_cfg/task_config/_eval_step_limit.yml |
| At 25 actions per replan that is at most 16, 20, 24, 28, 32, 36, 48, 60 and 68 model calls per episode, 24.8 on average, and at most 124,000 calls for 50 tasks x 100 episodes. An episode ends at the first physics step where `check_success()` holds, so successful episodes use fewer. | computed, RS:envs/_base_task.py L1653-L1659 |
| Seeds: `st_seed = 100000 * (1 + seed)` (FlowWAM passes seed 0), then counting up. A seed is admitted if the expert solves it, until 100 are admitted. The admitted list stays in memory and is not saved. | RS:script/eval_policy.py L160-L250, FW:inference/robotwin_policy/eval_all.sh |
| The admitted set is not reproducible: cuRobo v0.7.8 kernels read stale shared memory, so "Running the rule-based expert twice on the same seeds, with the same code, does not give the same per-seed outcomes" (28 of 1,000 seeds), and "The evaluated seed set can therefore differ between runs even with identical settings". | RT#572 |
| The simulation itself replays exactly: with recorded planner outputs "two further runs reproduced every planner input and every seed outcome exactly. The simulation side is reproducible". Three evaluators given one frozen episode list agreed on success and final step in all 500 episodes. | RT#572, RSK Table 3 |
| `stable_2.0` has three defects that `main` fixed. (a) Five tasks pick an object variant from an unsorted directory listing (fix `4bf7b48`; 18 of 500 seeds differed between two hosts). (b) For put_bottles_dustbin and dump_bin_bigbin the clutter region shifts with every `setup_demo` call (fix `3ada624`: "Replaying an episode by restoring its seed alone does not restore its clutter region"). (c) The instruction is drawn without a seed (fix: pull request 509). | RT-log, RS:envs/_base_task.py, RSK appendix B.4 |
| The published FlowWAM numbers come from the unfixed code. Fixing (b) changes those two tasks under the randomized setting; for another policy put_bottles_dustbin went from 41.5% without clutter to 10.0% with fixed clutter. | RT#570 |
| The episode seed sets NumPy and torch; Python's `random` is not seeded (the line is commented out). | RS:envs/_base_task.py L58-L60 |
| FlowWAM server: the video noise uses the same fixed seed on every call; the action noise is an unseeded `torch.randn`. A call depends only on the current images, joint state, instruction and noise. | FW:inference/flow_action_server.py L190-L197 and L255 |
| Saved state: SAPIEN 3.0.0b1 has `PhysxCpuSystem.pack()` and `unpack(bytes)`. They store poses and velocities of rigid bodies and, for articulations, root pose, joint positions, joint velocities and drive targets, but no contact or solver caches. RoboTwin keeps further state in Python (`take_action_cnt`, `eval_success`, the NumPy generator, task attributes). | SAP:python/py_package/pysapien/physx.pyi, SAP:src/physx/physx_system.cpp, RS:envs/_base_task.py |
| For paired branches *(inference)*: branch by replay, that is, reset with the same frozen episode and re-execute the logged actions up to the branch point. It needs no model calls and costs about 1 s per replayed replan (41 ms per control step on RSK's host). `pack`/`unpack` would be an approximate shortcut only. | RSK Table 12, rows above |

## 10. Protocol, scoring, time

| Fact | Source |
|---|---|
| Protocol: 50 tasks, 100 admitted episodes each, under `demo_clean` and `demo_randomized` (random background, table clutter, table height within 3 cm, lighting), aloha-agilex robot, unseen instructions. The score is successes out of 100 per task, written to `eval_result/<task>/flowwam/<task_config>/.../_result.txt`. | RS:script/eval_policy.py, RS:task_config/demo_randomized.yml, P appendix A.3 |
| Published averages: FlowWAM 92.94 clean and 92.14 randomized (82.40 and 80.80 without video pretraining); Fast-WAM 91.88 and 91.78. I re-computed all 16 column averages of Table 4 from its rows; they match. | P Table 4 |
| FlowWAM publishes no latency, memory or evaluation time. | FW:README.md, P |
| Reference timing for the stock evaluator with a fast policy: 5,000 clean episodes in 63,036 s on four GPUs, one evaluator each, which is about 50 s per episode; 6.4 s of that is the expert check (3,177 s per 500 episodes). | RSK Tables 3 and 4 |
| FlowWAM *(estimate, unmeasured)*: 5 to 15 s per replan on an A6000, 1.5 to 3.5 min per episode, 2.5 to 6 h for 100 episodes of one task and setting on one simulator with one server. The full protocol is 10,000 episodes, so 250 to 600 such hours. The low-success tasks are the long ones (limits up to 1500), so they take about twice the average. | computed from sections 2, 9 and the row above |

## 11. Per-task success of FlowWAM with pretraining (P Table 4)

Percent of 100 episodes; in brackets the step limit and the largest number of replans.

- **Lowest 10, clean:** place_can_basket 63 (700, 28), hanging_mug 65 (900, 36), open_microwave 67 (1500, 60),
  stack_bowls_three 81 (1200, 48), blocks_ranking_size 82 (1200, 48), place_dual_shoes 82 (600, 24),
  place_object_basket 82 (700, 28), turn_switch 83 (400, 16), press_stapler 88 (400, 16), rotate_qrcode 88 (400, 16).
  Next is move_stapler_pad at 89.
- **Lowest 10, randomized:** place_can_basket 56, hanging_mug 68, open_microwave 72, turn_switch 75,
  place_dual_shoes 77, handover_block 78 (800, 32), move_stapler_pad 83 (400, 16), place_object_basket 83,
  stack_bowls_three 83, click_bell 85 (400, 16). Next is put_object_cabinet at 86.
- **Highest, clean:** 100 for grab_roller, move_pillbottle_pad, move_playingcard_away, pick_dual_bottles,
  place_empty_cup, stack_blocks_two. Eleven tasks tie at 99 for the other four places: adjust_bottle,
  beat_block_hammer, blocks_ranking_rgb, handover_mic, open_laptop, place_a2b_right, place_burger_fries,
  place_cans_plasticbox, place_shoe, shake_bottle, stack_blocks_three.
- **Highest, randomized:** 100 for adjust_bottle, beat_block_hammer, blocks_ranking_rgb, click_alarmclock, lift_pot,
  place_empty_cup, place_shoe, stack_blocks_two. Six tasks tie at 99 for the other two places: grab_roller,
  handover_mic, move_playingcard_away, open_laptop, pick_dual_bottles, place_burger_fries.
- **Spread:** clean has 17 tasks at 99 or more and 11 below 90; randomized has 14 and 12. FlowWAM fails 353 of
  5,000 clean episodes and 393 randomized ones, and the lowest ten tasks hold 219 and 240 of these. The largest
  gaps between settings are handover_block (96 clean, 78 randomized) and blocks_ranking_size (82, 94).

## 12. Blockers and work

1. **Old layout only.** Pin RoboTwin to `stable_2.0` (`13c3c47`). Nothing to patch in FlowWAM for this.
2. **No simulator on server01.** Ray tracing is hard-coded and needs NVIDIA Vulkan; the stock script also needs
   CUDA for cuRobo. The model server can run on any working A6000 and be reached over the WebSocket.
3. **Where the simulator runs is a decision for the user.** server02 fits the pinned stack, but the memory note says
   to ask before this project uses it. server03 is allowed (two cards), needs the Blackwell build changes of
   section 6, and has the unanswered hang report RT#477. On server03 the simulator should share a card with the
   model server: alone on a card it renders for well under 5% of the time, which the idle guard there reclaims
   *(inference)*.
4. **Stock evaluation is not repeatable.** Seed admission varies between runs (RT#572), instructions are unseeded,
   and three `stable_2.0` defects tie scenes to file order and call history. Build one frozen episode list and
   patch `eval_policy.py` to read it (section 5). Decide whether to keep the old clutter behaviour (comparable with
   the paper) or the fixed one (replayable); for paired comparisons the fixed one is the safe choice.
5. **Server patches for paired runs:** seed the action noise per call, accept loop settings per request, add early
   exit of the video loop, and keep the models on the GPU between calls.
6. **Cost.** No latency is published. Measure three episodes first, then choose a subset: the ten lowest tasks hold
   about 60% of all failures, and tasks at 99 to 100 can only show harm.
7. **Branching.** No exact saved-state restore; branch by replaying the action prefix.
8. **One checkpoint, silent maintainers.** There is no checkpoint without pretraining, and no issue has an answer.

## 13. Not verified

- Latency and GPU memory of the FlowWAM server on our cards, and GPU memory of a simulator process with cuRobo.
- That the released checkpoint reproduces Table 4, and that it was trained with `COND_NOISE_PROB=0.5`.
- That SAPIEN ray tracing works on an RTX A6000 in particular (the working reports name RTX 3090 and 4090 cards).
- Bit-exact replay of an episode on our machines; this is the first thing to test after the smoke run.
- Whether server01 and server02 can reach each other on the server port (an SSH tunnel would do otherwise).
- Unzipped size of the assets and size of the two envs.
- SAPIEN releases 3.0.0 to 3.0.3 as replacements for 3.0.0b1, and whether RoboTwin merged a hang watchdog.

**Verdict: possible with work** (pin `stable_2.0`; simulator on server02 or server03; frozen episode list and a
patched evaluation script; server patches for seeded, per-request loop settings; evaluate a task subset).
