# Feasibility: code of "Not Where You Think: Which Steps Matter to Robot Policies" (arXiv 2612.03212)

Checked on 2026-12-09 from server01 against the repositories, the model cards and this machine. Nothing was
installed, no weights or datasets were downloaded, and no GPU job was run.

**Verdict: possible with work.** The harness (`nwyt`, MIT) and every checkpoint it needs for Cosmos Policy and
RynnVLA-002 on LIBERO are public and download without an account (the one gated file, Cosmos's video tokenizer,
has an identical ungated copy), and both policies fit one RTX A6000 (6.4 GB and 18.0 GB). Saving and
restoring simulator state, seeded policy noise, phase labels and the rollout engine can be reused unchanged. Three
things must be done first:

1. **Write the branch.** The Cosmos Policy worker hard-codes 5 denoising steps. A branch that uses fewer steps at
   one query needs a per-query step count in the worker, a rollout hook, a branch type and its analysis rows
   (about 1-2 days; my estimate).
2. **Make drawing work on server01.** GPU drawing is impossible there (no NVIDIA EGL library), and software drawing
   stops as shipped: Mesa's software rasterizer is EGL device 10 of 11, and MuJoCo reads 10 entries. The software
   device itself initializes, so raising the device cap in two places should be enough. This was not run end to end.
3. **Install build tools.** `cmake` is missing and `uv` is not on PATH.

RynnVLA-002 as wired in the harness has no denoising or sampling loop (one forward pass and a regression head), so
for it only the replan interval can be varied.

## Sources

Repository files were read in shallow clones at the commits below; the clones were deleted afterwards. A source
such as `H/docs/policies.md` is that file at that commit.

| Prefix | Repository and commit |
| :-- | :-- |
| `H/` | https://github.com/FlowerNeverFade/Not-Where-You-Think/blob/26ba4889b325243c15531b02c8640e7a2ed5212f/ (the harness, 2026-12-03) |
| `C/` | https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/ (2026-01-22; the commit the harness pins) |
| `R/` | https://github.com/alibaba-damo-academy/RynnVLA-002/blob/e548ccc2977ba4fc06013de18192fa6245e454a4/ (2025-12-02; the commit the harness pins) |
| `P` | `/mnt/disk1/hanqim2/loopworldmodel/lit/txt/2612.03212.txt` (the paper's text; line numbers given) |
| `s01` | measured on server01 on 2026-12-09 with the command named |

Terms: a *start* is a saved state of an unperturbed base run from which branches run; *N* is the branch without a
push; *WAM* (world action model) is the paper's name for Cosmos Policy and RynnVLA-002.

## Facts

### Release

| Fact | Source |
| :-- | :-- |
| The code is public under the MIT licence at github.com/FlowerNeverFade/Not-Where-You-Think: one commit ("Initial release", 2026-12-03), 2 stars, 0 forks, no issue or pull request yet. The paper's PDF and the project page both link to it. | https://api.github.com/repos/FlowerNeverFade/Not-Where-You-Think ; link annotations of `/mnt/disk1/hanqim2/loopworldmodel/lit/pdf/2612.03212.pdf` ; https://not-where-you-think.github.io/ |
| The repository holds both measures (package `nwyt`: `base`, `break`, `fix`, `why`, analysis) and the result tables. It has LIBERO workers for six policies, among them Cosmos Policy and RynnVLA-002, and ports of the breaking measure to RoboCasa (Cosmos Policy, GR00T N1.6), RoboCasa365, SimplerEnv and VLABench. The fixing measure runs on LIBERO only. | `H/README.md` |
| Released data: Hugging Face dataset `FlowerNeverFade/Not-Where-You-Think` (MIT, not gated, 322 files, 0.2 GB: result tables and real-robot videos). Not released: base runs with their snapshots, start files, trained residuals. `base`, `break` and `fix` write them again; a base run of 100 episodes is a 0.4 GB file. | https://huggingface.co/api/datasets/FlowerNeverFade/Not-Where-You-Think ; `H/docs/data.md` |

### How state and noise are fixed

| Fact | Source |
| :-- | :-- |
| A snapshot stores MuJoCo's flat state, `mocap_pos`, `mocap_quat`, `ctrl`, `qacc_warmstart`, `qfrc_applied`, `xfrc_applied`, the model's body positions and quaternions, the gripper's current action, the step counter, the time, the done flag and the state of numpy's random generator. `restore()` writes them back, runs `sim.forward()`, observes, and restores the warm start again so that the continuation repeats bit for bit. A base run stores one snapshot before every step. | `H/nwyt/envs/libero.py` ; `H/nwyt/base_run.py` |
| Policy noise: every query gets the seed `int(sha256("<salt>\|<init_key>\|<step>").hexdigest()[:12], 16)` (48 bits). A branch built with the base salt draws the base run's noise at every step; branch S uses another salt. | `H/nwyt/seeds.py` |
| The Cosmos Policy worker draws the sampler's start noise per observation from that seed, the solver adds no further noise, and the transformer always runs a fixed batch of 8 (`--pad 8`), so one observation's actions do not depend on the others in the call. | `H/nwyt/policies/cosmos.py` |
| Branches of the breaking measure: N (no push), P (4-step push, four horizontal directions, sizes 0.5 and 1.0), D0 and PD (delayed re-query), S (new noise salt), Z (zero push; must repeat N). Every start is a query step of the base run. | `H/nwyt/breaking/run.py` |
| Runs repeat bit for bit on one machine. Another GPU model changes the last bits of the policy's output, and episodes then diverge: in the authors' fresh run of one OpenVLA-OFT cell on another GPU model, 93% of the branches ended as released, with losses of 26.0 / 40.0 / 6.0 / 3.7 pp (free motion, approach, grasp, release) against 26.5 / 41.5 / 9.0 / 3.2 pp. With GPU drawing, LIBERO-Long tasks 2, 3, 8 and 9 are not bit-repeatable; software drawing (`--render cpu`) is the default. | `H/README.md` ; `H/docs/running.md` ; `H/docs/setup.md` ; `P` lines 1132-1145 |
| The paper ran the breaking measure of the two WAMs on LIBERO-Long with software rendering, which is the only mode server01 can offer. | `P` lines 823-826 |

### Phase labels

| Fact | Source |
| :-- | :-- |
| The phase rules are in the code (`nwyt/phases.py`, with tests): `NEAR = 0.12` m, `ONSET_SLACK = 3`, `PLACE_WINDOW = 15`, `APPROACH_LEAD = 10`, `DELAY = 8`, `WINDOW = 16` control steps (20 Hz). They read privileged simulator state (hand-object distances, goal predicates) and the recorded gripper commands. | `H/nwyt/phases.py` ; `H/tests/test_phases.py` |
| Grasp onset g: the first step at which the gripper command switches from open to closed with an object within 12 cm (within 3 steps). Release onset r: the first closed-to-open switch after g such that an "on" or "in" goal that is false at g holds 15 steps later. | `H/nwyt/phases.py` (`events`) ; `P` lines 908-915 and 853-866 (Sec. S2.2) |
| Starts: free motion = a query step drawn among those whose next `exec_steps + 8` steps all keep every object farther than 12 cm with the gripper open and end at or before g; approach = the last query step at or before g - 10; grasp = the query step nearest g; release = the query step nearest r. | `H/nwyt/phases.py` (`breaking_starts`) ; `P` lines 864-877 |

### Checkpoints

| Fact | Source |
| :-- | :-- |
| Cosmos Policy, LIBERO: `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` (revision `cb689ec`), not gated, 3.95 GB, one checkpoint for the four suites. Licence: NVIDIA One-Way Noncommercial License (NSCLv1), no commercial use. Card results: Spatial 98.1, Object 100.0, Goal 98.2, Long 97.6. | https://huggingface.co/api/models/nvidia/Cosmos-Policy-LIBERO-Predict2-2B?blobs=true ; https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/raw/main/README.md |
| The Cosmos code also loads `tokenizer/tokenizer.pth` from `nvidia/Cosmos-Predict2-2B-Video2World`, which is gated (anonymous download fails with HTTP 401; upstream issue 26, open). The same file (507,609,880 bytes, same SHA-256) is `Wan2.1_VAE.pth` in `Wan-AI/Wan2.1-T2V-1.3B` (Apache-2.0, not gated); the harness documents an offline cache folder that links it in place. | https://github.com/NVlabs/cosmos-policy/issues/26 ; https://huggingface.co/api/models/nvidia/Cosmos-Predict2-2B-Video2World?blobs=true ; https://huggingface.co/api/models/Wan-AI/Wan2.1-T2V-1.3B?blobs=true ; `H/docs/policies.md` |
| Cosmos Policy, RoboCasa: `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B` (revision `4b2a04c`), not gated, 4.38 GB; the harness documents the same non-commercial licence. | https://huggingface.co/api/models/nvidia/Cosmos-Policy-RoboCasa-Predict2-2B?blobs=true ; `H/docs/robocasa.md` |
| RynnVLA-002: `Alibaba-DAMO-Academy/RynnVLA-002` (revision `be44787`), not gated, 169.3 GB in twelve folders of 14.1 GB: `VLA_model_256`, `Action_World_model_512` and `World_model_512`, each per LIBERO suite. The harness uses `VLA_model_256/<suite>` (one fine-tune per suite). The card says Apache 2.0; its metadata names no licence, and the code repository has no licence file. | https://huggingface.co/api/models/Alibaba-DAMO-Academy/RynnVLA-002?blobs=true ; `H/docs/policies.md` ; https://api.github.com/repos/alibaba-damo-academy/RynnVLA-002 |
| RynnVLA-002 tokenizers: image tokenizer from `Alibaba-DAMO-Academy/WorldVLA`, folder `chameleon/tokenizer` (0.29 GB, Apache-2.0, not gated; the whole repository is 140.6 GB); text tokenizer from `Alpha-VLLM/Lumina-mGPT-7B-768` (five JSON files, 10 MB, not gated, no licence stated). | https://huggingface.co/api/models/Alibaba-DAMO-Academy/WorldVLA?blobs=true ; https://huggingface.co/api/models/Alpha-VLLM/Lumina-mGPT-7B-768 ; `H/docs/policies.md` |

### Inference settings in the released configs

| Fact | Source |
| :-- | :-- |
| Cosmos Policy on LIBERO: 5 denoising steps for the actions, chunk of 16 actions, all 16 executed (a new query every 0.8 s at 20 Hz), seed 195, deterministic, JPEG and flipped images. Action, future state and value come from one joint pass ("parallel" mode); the separate future-state and value passes (1 step each) are switched off. The harness worker copies these values. | `C/LIBERO.md` ; `C/cosmos_policy/experiments/robot/libero/run_libero_eval.py` ; `H/nwyt/policies/cosmos.py` |
| Cosmos Policy inputs: third-person and wrist camera drawn at 256 px, resized to 224 px with a 90% center crop, 9-D proprioception; bfloat16; noise range sigma 80 to 4; future state predicted 16 steps ahead. The card states "Denoising steps: 5 (configurable without retraining)". | https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/raw/main/README.md ; `C/cosmos_policy/experiments/robot/cosmos_utils.py` |
| Cosmos sampler: `generate_samples_from_batch(..., num_steps=35, solver_option="2ab", ...)` takes any integer step count; the solver options are 2ab, 2mid and 1euler; one network call per step plus one final clean pass, so 5 steps are 6 transformer passes; no classifier-free guidance (always conditional). | `C/cosmos_policy/models/policy_text2world_model.py` ; `C/cosmos_policy/_src/imaginaire/modules/res_sampler.py` ; `C/cosmos_policy/models/policy_video2world_model.py` |
| Cosmos sequence on LIBERO: 9 latent frames of 16 x 28 x 28. Four are given (blank, proprioception, wrist image, third-person image) and five are generated (action chunk, future proprioception, two future images, value). The 2B network default has 28 blocks, width 2048 and spatial patch 2, so one pass covers about 1,764 tokens (derived). | `C/cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py` ; `C/cosmos_policy/_src/predict2/configs/video2world/defaults/net.py` |
| Cosmos Policy on RoboCasa: predicts 32 actions and executes 16, 5 denoising steps, three 224 px cameras, 11 latent frames. | `H/nwyt/policies/cosmos_robocasa.py` |
| RynnVLA-002 in the harness: 256 px images (276 tokens each), prompt of two time steps of third-person and wrist images plus state and instruction, one causal forward pass of the 7B Chameleon model in bfloat16, then a regression head that outputs the whole chunk: 10 actions on LIBERO-Long and LIBERO-Spatial, 5 on LIBERO-Object and LIBERO-Goal, all executed. "Nothing is sampled ...: the seed has no effect." | `H/nwyt/policies/rynn.py` |
| RynnVLA-002 upstream also has a discrete action mode (greedy token loop, `max_new_tokens=action_steps*12`) with lower reported success (LIBERO-Long 87.6 against 94.4) taken from another training epoch (24 against 35), and 512 px world-model checkpoints. The harness wires in neither. | `R/README.md` ; `R/rynnvla-002/libero_util/Chameleon_utils.py` ; `R/rynnvla-002/evals_libero/` (the `continous` and `discrete` scripts of `libero_10`) |
| Query time on one GPU: Cosmos Policy 2.74 s for 8 observations (0.52 s for one with `--pad 0`); RynnVLA-002 1.4 to 2.3 s for 8 (0.84 s for one). | `H/nwyt/policies/cosmos.py` ; `H/nwyt/policies/rynn.py` |

### Reuse for a "fewer denoising steps at this query" branch

| Fact | Source |
| :-- | :-- |
| A rollout is a `Spec(key, horizon, start_t, snapshot, queue0, hist_snaps, window, mode, salt, seed_key, tag, group, hook)`. `hook.observe(t, item)` returns the observation the policy is queried with at step t, and the engine passes that dictionary to the worker unchanged apart from the language and the seed. | `H/nwyt/runtime/rollouts.py` |
| `HeldImage` is a shipped hook that changes the query input only for `lo <= t < hi`: the pattern for "change one query". The docs name `nwyt/breaking/run.py` as the model for perturbations of another kind. | `H/nwyt/why/wrist_held.py` ; `H/docs/extend.md` |
| The Cosmos worker has no step option: 5 is fixed in `OFFICIAL_CFG`, and its options are `--suite --checkpoint --hf-cache --repo --exec-steps --pad --cpu-threads`. One `num_steps` applies to a whole transformer batch, so observations with different step counts need separate batches. | `H/nwyt/policies/cosmos.py` |
| `nwyt/breaking/run.py` builds its branches without a hook, and `nwyt/breaking/analyze.py` computes losses from push size and direction, so a step-count branch needs its own runner and row builder. The bootstrap and pooling code can be reused. | `H/nwyt/breaking/run.py` ; `H/nwyt/breaking/analyze.py` |
| The Cosmos worker returns its value estimate and future proprioception for every query, but the engine drops them (`chunks, _ = policy.infer(items)`). | `H/nwyt/policies/cosmos.py` ; `H/nwyt/runtime/rollouts.py` |
| `nwyt why probe` restores single states and queries the policy once without running an episode; it already has a "new noise draw" probe. With OpenVLA-OFT, 3,715 queries took 5.3 min. This is the cheap first experiment: compare the chunk at k steps with the chunk at 5 steps on saved states. | `H/nwyt/why/probe.py` ; `H/docs/why.md` |
| The replan interval is already a run-level option (`--exec-steps`), and the paper reports it for RynnVLA-002 at 10, 5 and 1 actions: unpushed success 86.0, 86.8 and 64.0% on five LIBERO-Long tasks. | `H/nwyt/base_run.py` ; `H/docs/why.md` ; `P` lines 3575-3640 (Table S29) |
| Noise floor for Cosmos Policy on LIBERO-Long: a new noise salt alone flips the outcome at 2.8% (free motion), 4.6% (approach), 1.8% (grasp) and 0.9% (release) of the starts. Push losses at size 1.0 are 2.9, 27.4, 11.9 and 8.4 pp; for RynnVLA-002 10.3, 53.1, 17.1 and 10.6 pp. These are my unweighted means of the released per-task estimates, not the paper's pooled values. | `H/results/breaking/cells_libero_10.csv` |
| Headroom: Cosmos Policy succeeds in 489 of 500 unperturbed LIBERO-Long runs (47 to 50 of 50 per task) and in 319 of 500 on RoboCasa (16 to 44 of 50 per task); RynnVLA-002 in 459 of 500 on LIBERO-Long (42 to 50 per task). | `H/results/breaking/base_success.csv` |

### Dependencies and our hardware

| Fact | Source |
| :-- | :-- |
| The harness runs three kinds of processes in separate environments that talk over local sockets, so simulator and policy must be on one machine: main (Python 3.10 or 3.11, numpy below 2), simulator (Python 3.8, MuJoCo 3.2.3, robosuite 1.4.1, LIBERO at `8f1084e`) and one per policy. They take 1.0, 1.8 and 8 to 14 GB; the LIBERO checkout takes 0.7 GB. | `H/docs/setup.md` ; `H/envs/sim-libero.txt` ; `H/nwyt/runtime/pool.py` |
| Cosmos Policy environment: Python 3.10, torch 2.7.0+cu128, flash-attn 2.7.3, natten 0.21.0, xformers 0.0.30, triton 3.3.0; 13.6 GB; built with `uv sync` in 139 s. flash-attn and natten come as prebuilt wheels from NVIDIA's cosmos-dependencies index. The build needs `cmake`, `make` and C and C++ compilers (egl-probe is built from source); CMake 4 needs `CMAKE_POLICY_VERSION_MINIMUM=3.5`. | `H/envs/cosmos-freeze.txt` ; `H/scripts/setup_cosmos.sh` ; `H/docs/policies.md` ; `C/pyproject.toml` |
| RynnVLA-002 environment: Python 3.10, torch 2.2.0 (CUDA 12.1), transformers 4.43.0, no flash-attn; 8.2 GB; built in 351 s from the harness's frozen list, because upstream's `requirements.txt` cannot be installed as it is. | `H/envs/rynn-freeze.txt` ; `H/docs/policies.md` |
| GPU memory of the policy process: Cosmos Policy 6.4 GB (the card says 6.8 GB), RynnVLA-002 18.0 GB, both with batches of 8. GPU drawing would add 7.6 GB for eight simulator workers. | `H/docs/policies.md` ; `H/docs/running.md` |
| server01: 10 x RTX A6000 (49,140 MiB), driver 550.163.01; 2 x Xeon Gold 5318Y, 96 logical CPUs, AVX-512 present, so the `SkylakeX` linear-algebra kernel that the harness pins by default for repeatability across CPUs can be used. | `s01`: `nvidia-smi`, `lscpu` ; `H/docs/running.md` ; `H/docs/setup.md` |
| server01 has no NVIDIA EGL library (only `/usr/share/glvnd/egl_vendor.d/50_mesa.json`), so `--render gpu` cannot work there. | `s01`: `ls /usr/share/glvnd/egl_vendor.d /usr/lib/x86_64-linux-gnu` ; `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md` |
| On server01 Mesa lists 11 EGL devices: ten DRM devices, on which `eglInitialize` fails (the user is in neither the `video` nor the `render` group), and the software rasterizer as device 10. A caller that asks for 10 entries gets no software device. | `s01`: ctypes calls of `eglQueryDevicesEXT` and `eglInitialize` in `/usr/lib/x86_64-linux-gnu/libEGL.so.1` |
| MuJoCo 3.2.3 asks for 10 entries (`def eglQueryDevicesEXT(max_devices=10)`), robosuite 1.4.1 calls the same function, and the harness stops when the software device has index 10 or more ("MuJoCo reads only the first 10"). The docs state this limit for machines with 10 or more cards. | https://raw.githubusercontent.com/google-deepmind/mujoco/3.2.3/python/mujoco/egl/egl_ext.py ; https://raw.githubusercontent.com/ARISE-Initiative/robosuite/v1.4.1/robosuite/renderers/context/egl_context.py ; `H/nwyt/runtime/gpu.py` ; `H/docs/setup.md` |
| The software device itself works on server01 when addressed directly: EGL 1.5, a surfaceless OpenGL 4.5 context, renderer `llvmpipe (LLVM 15.0.7, 256 bits)`, Mesa 23.2.1. So what stops MuJoCo's EGL path here is the 10-entry cap; MuJoCo itself was not run on this device. This refines the project's memory note, which records `MUJOCO_GL=egl` as failing on server01. | `s01`: ctypes test on EGL device 10 (context created, `glGetString`) ; `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md` |
| server01 tools: `cmake` is not installed; `uv` is not on PATH, but uv 0.13.8 exists at `/mnt/disk1/hanqim2/envs/scijev-boot/bin/uv`; `make`, `gcc` 11.4 and `g++` are present. | `s01`: `command -v`, `ls`, `uv --version` |
| A torch build for CUDA 12.8 already runs under server01's driver: `envs/vllm0191` (torch 2.10.0, CUDA runtime 12.8.90) is the environment of the vLLM servers used on this machine. torch 2.7.0+cu128 itself was not tried. | `/mnt/disk1/hanqim2/envs/vllm0191/lib/python3.11/site-packages` (package list) ; `/mnt/disk1/hanqim2/vllm_direct/start_direct_vllm.sh` ; `/mnt/disk1/hanqim2/CLAUDE.md` |
| server03 has the full NVIDIA graphics stack, and its Blackwell cards need torch built for CUDA 12.8 or later. The Cosmos environment meets that on paper; the RynnVLA-002 environment (CUDA 12.1) does not, so RynnVLA-002 can run on the A6000 cards only. | `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md` ; `/mnt/disk1/hanqim2/CLAUDE.md` |
| Disk: `/mnt/disk1` has 877 GB free (96% used); the root disk has 37 GB free (98% used). | `s01`: `df -h /mnt/disk1 /` |
| Paths that default to the root disk and can be moved: triton and XDG caches (`env = { TRITON_CACHE_DIR = ..., XDG_CACHE_HOME = ... }` in `configs/machine.toml`), the LIBERO config (`LIBERO_CONFIG_PATH`, default `~/.libero`) and the sockets (`NWYT_SOCKET_DIR`, default under the system temp folder; a socket path may be about 100 bytes long). The checkpoint folder must stay writable. | `H/docs/policies.md` ; `H/nwyt/envs/libero.py` ; `H/nwyt/runtime/pool.py` |

### Evaluation protocol and cost

| Fact | Source |
| :-- | :-- |
| Protocol: per suite 10 tasks x 50 official initial states (500 episodes); 10 settling steps, then at most 520, 220, 280 or 300 steps (Long, Spatial, Object, Goal). Success is `env.check_success()`, scored locally; there is no evaluation server. `nwyt base` can add freshly drawn initial states and ends with replay checks. | `H/nwyt/envs/libero.py` ; `H/nwyt/base_run.py` ; `C/LIBERO.md` |
| Cost measured by the authors on one NVIDIA L40S with 8 simulator workers (OpenVLA-OFT, LIBERO-Long task 0): `base` on 100 initial states 12 min with GPU drawing and 14 to 15 min with software drawing; `break` on 50 initial states (197 starts, 988 branches) 64 to 66 min and 84 to 90 min. That is about 400 to 500 episodes or 660 to 930 branch rollouts per GPU-hour (derived). | `H/docs/running.md` |
| For the two WAMs on LIBERO only `base` on 10 initial states is timed (GPU drawing, including model load and replay checks): Cosmos Policy 3.9 min, RynnVLA-002 2.9 min. | `H/docs/running.md` |
| Cosmos Policy on RoboCasa (`OpenDrawer`, 12 workers, GPU drawing, shared machine): `base` on 8 initial states 2.8 min; `break` with 66 branches 6.8 and 9.2 min, about 430 to 580 branch rollouts per GPU-hour (derived). | `H/docs/robocasa.md` |
| The paper states no GPU-hours or run times. Its scale: 3,787 starts and 68,166 rollouts for the two WAMs on LIBERO-Long (1,893 starts for Cosmos Policy). | `P` (searched for GPU, hour, NVIDIA) ; `P` line 884 ; `H/results/breaking/starts.csv` |
| RoboCasa port: needs its own environment (13 GB) and assets (7.6 GB); the paper's runs drew on the GPU and software drawing "gives other pictures"; the fixing measure is not ported. | `H/docs/robocasa.md` |

### Known problems

| Fact | Source |
| :-- | :-- |
| The harness was released six days ago (2026-12-03) and has no issue or pull request, so there is no outside report of it running. Its authors checked the released Cosmos Policy and RynnVLA-002 workers on 10 initial states each: all 10 initial states equal the paper's, and 9 of 10 and 10 of 10 episodes succeeded. | https://api.github.com/repos/FlowerNeverFade/Not-Where-You-Think/issues?state=all ; `H/docs/policies.md` |
| Cosmos Policy upstream (899 stars, 18 open issues and pull requests): 26 gated tokenizer (above); 20 jittery actions at inference; 12 best-of-N search gets too little variety from different seeds; 22 latency question, unanswered. | https://api.github.com/repos/NVlabs/cosmos-policy ; https://github.com/NVlabs/cosmos-policy/issues/26 , /20 , /12 , /22 |
| Cosmos Policy upstream warns to test on the GPU type used for training ("Otherwise, performance may drop substantially"); the card lists H100 and A100 as test hardware. The paper's own base runs reach 97.8% on LIBERO-Long, and the repository's timings come from an L40S. Nobody reports a run on an A6000. | `C/LIBERO.md` ; https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B/raw/main/README.md ; `H/results/breaking/base_success.csv` |
| RynnVLA-002 upstream (1,144 stars; titles only were read): 22 and 23 "Action World Model weights on Hugging Face seem wrong, the image-generation weights are scrambled" (closed without a comment); 18 "requirement error" (open); 21 "please update complete inference code!" (open); 16 hardware requirements (open, unanswered). | https://api.github.com/repos/alibaba-damo-academy/RynnVLA-002/issues?state=all |

## How the branch would be built

1. Worker: let `nwyt/policies/cosmos.py` read an optional step count from each observation (default 5), group a
   call's observations by it, and run one fixed batch of 8 per group. The start noise depends only on the seed, so
   a branch with k steps starts from the same noise as N and differs only in the solver's schedule.
2. Hook: a copy of `HeldImage` whose `observe(t, item)` sets the step count for `lo <= t < hi`, either the single
   query at the start or every query of a phase.
3. Runner: a variant of `nwyt/breaking/run.py` with, per start, N (5 steps), one branch per reduced step count, S
   (new noise, the control for "any change of the action") and a neutral branch (5 steps set through the hook)
   that must repeat N, as the zero push does today.
4. Analysis: a row builder for these branches next to `nwyt/breaking/analyze.py`.
5. For a decision model that picks the step count: record the value estimate that the worker already returns (a
   two-line change in `nwyt/runtime/rollouts.py`); phase labels and privileged state are already in the base runs.

Fix for drawing on server01 (untested): raise the default of `eglQueryDevicesEXT(max_devices=10)` in the simulator
environment's `mujoco/egl/egl_ext.py` and `MUJOCO_EGL_DEVICES = 10` in `nwyt/runtime/gpu.py` to 11 or more.
The project's OSMesa environment (`envs/lwam_osmesa`) is the fallback, but the harness sets `MUJOCO_GL=egl` and
builds robosuite's EGL context itself (`nwyt/envs/libero.py`, `nwyt/envs/ondemand.py`), so that route needs
changes to the simulator adapter.

## Blockers and risks

- No denoising-step control in the harness: the Cosmos Policy worker fixes 5 steps; worker option, hook, branch
  runner and analysis rows have to be written.
- RynnVLA-002 has no denoising or sampling loop as wired (regression head, no noise). Only the replan interval
  (`--exec-steps`) can be varied without writing a new worker for its discrete mode.
- Drawing on server01: no GPU drawing, and software drawing stops as shipped because of MuJoCo's 10-entry EGL
  device list. The fix above is small but has not been run with MuJoCo or the harness.
- `cmake` is not installed and `uv` is not on PATH on server01; both are needed by `scripts/setup_cosmos.sh`.
- The Cosmos code asks for a gated tokenizer file; the harness's workaround with the identical ungated Wan 2.1 VAE
  file has to be set up by hand.
- Licence: the Cosmos Policy checkpoints are for non-commercial use only.
- Base runs and start files are not released, so every start must be regenerated, and results on an A6000 with
  Mesa 23.2.1 will not be bit-identical to the paper's records. Pairing within one machine still holds.
- Little headroom on LIBERO: Cosmos Policy succeeds in 97.8% of LIBERO-Long runs, so fewer steps can only show up
  as a loss. The heterogeneous cell is RoboCasa (16 to 44 of 50 per task). The paper drew it on the GPU; software
  drawing gives other pictures, so runs on server01 would not match the released rows. GPU drawing means server03,
  where the Cosmos environment's prebuilt flash-attn, natten and xformers wheels are unverified on Blackwell cards.
- No published `break` timing for the two WAMs on LIBERO, and none at all on an A6000.

## Estimates

- **Disk:** about 25 GB for Cosmos Policy on LIBERO (environments 16.4, LIBERO 0.7, checkpoint 3.95, tokenizer
  0.5, base runs about 2 GB per 500 episodes); about 48 GB with RynnVLA-002 on one suite (environment 8.2,
  checkpoint 14.1, tokenizers 0.3); about 90 GB with its four suites; RoboCasa adds about 25 GB.
- **GPU memory:** Cosmos Policy 6.4 GB, RynnVLA-002 18.0 GB; either fits one A6000 (48 GB), and both fit together.
- **Time (mine, not measured; one A6000 with software drawing):** setup on server01 half a day; code changes and
  checks 1-2 days; a 500-episode LIBERO suite with Cosmos Policy 2-4 h; a pilot of 2 tasks x 20 initial states
  (about 150 starts x 5 branches) 2-3 h; all Cosmos Policy starts of LIBERO-Long (1,893 x 5 branches, about 9,500
  rollouts) 20-30 GPU-hours, which splits over cards by task.

## Loop knobs (changeable at inference, no retraining)

- **Cosmos Policy.** Denoising steps of the joint action, future-state and value pass: default 5 (6 transformer
  passes), any integer in upstream code, fixed in the harness worker. Solver: 2ab, 2mid or 1euler. Replan
  interval: `--exec-steps` (16 of 16 on LIBERO, 16 of 32 on RoboCasa), a run-level option. Upstream only: separate
  future-state and value passes with their own step counts, ensembles of 3 and 5, best-of-N search. There is no
  classifier-free guidance to drop.
- **RynnVLA-002.** Replan interval only (`--exec-steps`; chunk 10 or 5). Upstream has a discrete autoregressive
  action decoder and separate 512 px world-model checkpoints, not wired into the harness.
- Neither model has weight-tied blocks or a block-skipping option.

## Not checked

- No environment was built and nothing from the harness was run; the EGL fix was tested only up to an OpenGL
  context on the software device.
- Whether fewer than 5 steps still gives usable actions, and how a query's time splits between the video tokenizer
  and the transformer passes.
- Whether the harness draws on server03 and whether the Cosmos environment's prebuilt wheels run on Blackwell.
- The bodies of the RynnVLA-002 issues, and the SimplerEnv and VLABench ports beyond their requirements.
