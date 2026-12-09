# Code and weight releases of the closest concurrent works: feasibility check

Checked on 2026-12-09 against the repositories, the released configs, the Hugging Face file lists and the issue
trackers, not the papers. No weights or datasets were downloaded, nothing was installed and no GPU job was run, so
"fits our hardware" rests on pinned requirements, on what the authors and users report, and on what is installed on
our servers. Entries marked *(estimate)* are derived here; no source reports them.

**Verdict: possible with work.** Eleven of the sixteen named works have public code and public, ungated weights,
and their pinned stacks match what our cards support. Five of them can switch or skip part of the loop without
retraining: KIWI, GlanceWAM, Fast-WAM with its Optional-IDM checkpoint, DreamZero and RealtimeWAM (2610.10079);
see section 2. The work before a first result:

1. Build two simulator environments. LIBERO (MuJoCo) runs on server01 with software rendering or on server03 with
   EGL. RoboTwin 2.0 (SAPIEN, Vulkan, CuRobo) runs only on server03, or on server02 after asking.
2. Write the per-state loop controller ourselves. Only KIWI, GlanceWAM, DreamZero and RealtimeWAM (2610.10079)
   ship a switch that changes from call to call; everywhere else a loop setting is a constant for a whole run.
3. Re-implement the four closest accelerators, which have no public code: FGA-WAM, C3ache, EdgeWAM and X-Cache.
   The host models of the first two are public (Fast-WAM for C3ache; LingBot-VA and Fast-WAM for FGA-WAM).
4. JEV-WAM cannot be run at all: its model, evaluation code and weights are unreleased.

Best starting points, in this order: Fast-WAM family on LIBERO (A6000 is enough, many matched checkpoints),
GlanceWAM on LIBERO (cheapest full evaluation, imagination refresh is a client option), KIWI on RoboTwin 2.0 (the
only public model with a learned per-chunk world-expert gate that an outside router can override).

## How sources are cited

- `repo@hash:path` is a file of `https://github.com/<repo>` at that commit (the head of the default branch on
  2026-12-09). `repo#N` is issue N of that repository.
- `HF:<id>` is `https://huggingface.co/api/models/<id>?blobs=true`; `HF-data:<id>` is
  `https://huggingface.co/api/datasets/<id>?blobs=true`. These give the file list with sizes, the licence tag and
  the gated flag. Sizes are decimal GB.
- `lit/` is `/mnt/disk1/hanqim2/loopworldmodel/lit/`.

## 1. What is public

| Work | Code | Public weights (size, licence, gated) | Benchmarks of the public weights | Source |
|---|---|---|---|---|
| **KIWI** (2612.08995) | `Rvosuke/kiwi`, last commit 2026-12-07, Apache-2.0 text in `LICENSES/`; 0 stars and 0 issues, so nobody outside has reported a run | `Rvosuke/KIWI`, 7.82 GB, licence "other" (own terms: RynnBrain part Apache-2.0, Sana part under NVIDIA's non-commercial licence), not gated | RoboTwin 2.0 only. No DexJoCo checkpoint; key-interval labels for both are included | `Rvosuke/kiwi@e6acb7d:README.md`; `HF:Rvosuke/KIWI`; `https://huggingface.co/Rvosuke/KIWI/resolve/main/LICENSE.md` |
| **FGA-WAM** (2612.12151) | None found: no link in the abstract or PDF, GitHub repository search has 0 hits | None. `a2jinhee/piper-pen-fga-wam` (14.95 GB) is a third party's pi0.5 fine-tune for a real-robot pen task, not the paper's models, and its code is not linked | none | `lit/pdf/2612.12151.pdf` (link annotations); `https://api.github.com/search/repositories?q=FGA-WAM`; `https://huggingface.co/a2jinhee/piper-pen-fga-wam/resolve/main/README.md` |
| **C3ache** (2606.08962) | No official code found. A third party re-implemented it on Fast-WAM in `gabhinav001/cache-or-denoise-less` | None | none | `lit/pdf/2606.08962.pdf` (link annotations); `https://raw.githubusercontent.com/gabhinav001/cache-or-denoise-less/main/README.md` |
| **X-Cache** (2604.20289) | None. The project page returns 404; the blog it moved to links only to arXiv | None; the host model (X-World) is internal | none | `https://x-cache-1.github.io/`; `https://www.rabin.ai/en/blog/x-cache/` |
| **EdgeWAM** (2612.08581) | None found (no link in the abstract or PDF, searches empty) | None | none | `lit/pdf/2612.08581.pdf` (link annotations); `https://api.github.com/search/repositories?q=EdgeWAM` |
| **FAR** (2612.07966) | `adobe-research/ASimpleWAM`, Adobe Research License (non-commercial research) | `haodongli/FAR`, 21.76 GB (14 action heads of 1.55 GB), apache-2.0, not gated. All assets are about 59 GB; the two DINOv3 encoders need access approval | LIBERO and RoboTwin 2.0, seven backbones each | `adobe-research/ASimpleWAM@b8e56f5:FAR/README.md`, `LICENSE`; `HF:haodongli/FAR` |
| **GlanceWAM** (2608.23927) | `linhanwang/GlanceWAM`, MIT | `LinhanWang/GlanceWAM` (a dataset repo), 21.29 GB, licence "other", not gated. LIBERO bundle 5.0 GB (checkpoint 3.17 GB), RoboCasa bundle 16.2 GB | LIBERO 0.989 (2,000 episodes), RoboCasa kitchen 0.721 (24 tasks x 50) | `linhanwang/GlanceWAM@11ef12e:README.md`; `HF-data:LinhanWang/GlanceWAM` |
| **Flash-WAM** (2606.05254) | `NU-World-Model-Embodied-AI/Flash-WAM`, CC BY-NC 4.0 (bundled `wan_va/` Apache-2.0); evaluation follows LingBot-VA | `NU-World-Model-Embodied-AI/FlashWAM-RoboTwin`, 24.38 GB, apache-2.0 tag, not gated. Teacher `robbyant/lingbot-va-posttrain-robotwin`, 24.38 GB, apache-2.0 | RoboTwin 2.0 only | `NU-World-Model-Embodied-AI/Flash-WAM@5b8df13:README.md`, `LICENSE.txt`; `HF:NU-World-Model-Embodied-AI/FlashWAM-RoboTwin`; `HF:robbyant/lingbot-va-posttrain-robotwin` |
| **RealtimeWAM** (2610.06617), the one FGA-WAM cites | Inside `ModelTC/LightX2V`, Apache-2.0: inference and evaluation code, no training code | `lightx2v/RealtimeWAM`, 72.03 GB (four BF16 files of 11.1 to 12.0 GB, four FP8 files of 5.7 to 6.1 GB), apache-2.0, not gated | LIBERO, LIBERO-Plus, RoboTwin 2.0 (one-step students of Fast-WAM and Faster-WAM) | `ModelTC/LightX2V@c5759be:scripts/realtimewam/README.md`; `HF:lightx2v/RealtimeWAM` |
| **RealtimeWAM** (2610.10079), a different paper with the same name | `Na2Ssss/RealtimeWAM`, Apache-2.0: a training-free runtime for OpenWAM. "FastWAM and the full closed-loop evaluation suite are outside this release" | Uses `OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full`, 24.84 GB, apache-2.0, not gated | RoboTwin 2.0 model; the release measures latency only | `Na2Ssss/RealtimeWAM@3eb4a12:README.md`; `HF:OpenWAM/OpenWAM-Alpha-Sim-RoboTwin-Full` |
| **LightWAM** (2606.08242) | `L1ziang/Light-WAM`, MIT | `l1ziang/lightwam-checkpoints`, 18.60 GB (5 files of 3.72 GB), no licence tag, not gated | LIBERO (one checkpoint per suite), RoboTwin 2.0 | `L1ziang/Light-WAM@db7d05e:README.md`; `HF:l1ziang/lightwam-checkpoints` |
| **PFD** (2604.25859) | `PengchengFang-cs/PFD`, MIT | `AmberJar/PFD`, 12.04 GB, licence "other", not gated | LIBERO only (98.10% over 2,000 episodes); no RoboTwin checkpoint | `PengchengFang-cs/PFD@338f00b:README.md`; `HF:AmberJar/PFD` |
| **RIFT** (2608.11521) | `ChushanZhang/RIFT`, MIT | `PoopBear/RIFT`, 113.14 GB in total, licence "other" (card: RIFT files Apache-2.0), not gated. LIBERO: RIFT 12.06 GB plus matched Fast-WAM, IDM and joint baselines of 12.04 GB each | LIBERO and a LIBERO-Plus launcher; no RoboTwin checkpoint | `ChushanZhang/RIFT@662297e:README.md`; `HF:PoopBear/RIFT` |
| **DreamZero** | `dreamzero0/dreamzero`, Apache-2.0 | `GEAR-Dreams/DreamZero-DROID`, 64.79 GB (45.9 GB weights, 18.9 GB TensorRT/ONNX), cc-by-nc-4.0, not gated | DROID sim-evals, RoboArena, MolmoSpaces. No LIBERO or RoboTwin in the official repo | `dreamzero0/dreamzero@ab790c1:README.md`; `HF:GEAR-Dreams/DreamZero-DROID` |
| DreamZero LIBERO fine-tune (RLinf) | `RLinf/RLinf`, Apache-2.0, plus the fork `RLinf/dreamzero` | `RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Step26000`, 25.25 GB, no licence, no model card, not gated. The `...Step18000` name in the docs resolves to this repository | LIBERO: the shipped config covers LIBERO-Spatial. The docs report 96.68% at step 18,000 (512 trajectories) and no number for step 26,000 | `RLinf/RLinf@e33a868:docs/source-en/rst_source/examples/embodied/sft_dreamzero.rst`; `HF:RLinf/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Step26000` |
| **Motus** (2512.13030) | `thu-ml/Motus`, Apache-2.0 | `motus-robotics/Motus_robotwin2`, 16.05 GB, apache-2.0, not gated | RoboTwin 2.0 (87.02% average) | `thu-ml/Motus@88f6fe3:README.md`; `HF:motus-robotics/Motus_robotwin2` |
| **X-WAM** (2604.26694) | `sharinka0715/X-WAM`, Apache-2.0 | `sharinka0715/X-WAM-checkpoints`, 116.68 GB (pretrained, RoboCasa and RoboTwin files of 38.89 GB each), apache-2.0, not gated | RoboCasa 79.2%, RoboTwin 2.0 89.8 / 90.7 (clean / randomized) | `sharinka0715/X-WAM@72cfb86:README.md`; `HF:sharinka0715/X-WAM-checkpoints` |
| **JEV-WAM** (2612.09104) | `primorLee/JEV-WAM`, Apache-2.0: only the EGO representation and the JEV segment selector (partial). The world action model, action expert and evaluation code are listed as not released | `wenqqqq/JEV-WAM` holds a README only: "checkpoints will be uploaded" | none | `primorLee/JEV-WAM@c540f1e:README.md`; `HF:wenqqqq/JEV-WAM` |

Related releases found on the way, all public and ungated:

| Release | What it adds | Source |
|---|---|---|
| Fast-WAM (base of PFD, RIFT, LightWAM, RealtimeWAM, FasterWAM; the model that C3ache and FGA-WAM accelerate in their papers) | `yuanty/fastwam`, 36.13 GB: LIBERO uncond, LIBERO Optional-IDM and RoboTwin uncond checkpoints, 12.04 GB each, no licence tag; code MIT | `yuantianyuan01/FastWAM@7faa711:README.md`; `HF:yuanty/fastwam`; `lit/txt/2606.08962.txt`; `lit/txt/2612.12151.txt` |
| FasterWAM (2608.04404) | `hustvl/FasterWAM`, 22.24 GB (LIBERO and RoboTwin, 11.12 GB each), MIT tag; code Apache-2.0 with LIBERO, LIBERO-Plus and RoboTwin environments locked by `uv.lock`; keeps Fast-WAM and joint baselines | `hustvl/FasterWAM@658fce0:README.md`; `HF:hustvl/FasterWAM` |
| L1FT ("You Only Denoise Once", in the FAR repository) | `haodongli/L1FT`, 88.27 GB, apache-2.0: one-step versions of Fast-WAM, FasterWAM and ImageWAM for LIBERO and RoboTwin 2.0 | `adobe-research/ASimpleWAM@b8e56f5:L1FT/README.md`; `HF:haodongli/L1FT` |
| MARS (2610.17141) | `PKU-VaLuE-Lab/MARS`: training-free acceleration of Cosmos Policy, OpenPI and Fast-WAM. Skips attention branches, uses one step for coarse motion and the full solver for fine stages, and reuses predicted visual tokens across queries after a check | `https://raw.githubusercontent.com/PKU-VaLuE-Lab/MARS/main/README.md` |
| "Cache or Denoise Less?" (CoRL 2026 workshop) | `gabhinav001/cache-or-denoise-less`, CC BY 4.0: Fast-WAM on LIBERO measured on an RTX A6000, with a C3ache-style cache arm | `https://raw.githubusercontent.com/gabhinav001/cache-or-denoise-less/main/README.md` |

## 2. Released inference settings and what can change without retraining

| Work | Settings in the released config | Options at inference | Source |
|---|---|---|---|
| KIWI | Chunk of 32 actions, all executed before the next call. 32 action steps (`num_inference_timesteps`), 32 world steps (`world_steps`), gate threshold `keyframe_gate_tau` 0.7, images 256, bfloat16, unseen instructions. World expert: Sana-600M (an image model) | **World expert on or off per chunk**: `routing` is `kip` (learned gate), `always_on`, `always_off`, `random` or `periodic`; in code, `sample_actions(..., world_kv_enabled=True/False/None)` takes the decision from outside. **World steps** from 1 to 32. `measure_latency: true` logs time and the share of chunks with the world expert. No block skipping and no replan option | `Rvosuke/kiwi@e6acb7d:experiments/robotwin/eval.yaml`, `experiments/robotwin/policy.py`, `models/kiwi.py`, `models/action_model/action_model.py`; `https://huggingface.co/Rvosuke/KIWI/resolve/main/config.json` |
| GlanceWAM | LIBERO: action horizon 8 (0.4 s), 4 action steps, `goal_gen_steps` 10 for the imagined goal, goal 2.4 s ahead, input 224 x 448 | **Imagination refresh is decided in the client**: `refresh = self._cached_goal is None or self._steps_since_refresh >= H`, and the held goal latent is sent back in between. In the LIBERO client H is `goal_horizon_rows` from the server; the RoboCasa client reads `GOAL_REFRESH_ROWS` and `GOAL_STALE_ROWS` from the environment. `drop_goal=True` removes imagination. `goal_gen_steps` is marked eval-only. Action steps: `--num-inference-timesteps` | `linhanwang/GlanceWAM@11ef12e:examples/LIBERO/train_files/config_glancewam_libero.yaml`, `examples/LIBERO/eval_files/model2libero_interface.py`, `examples/Robocasa_kitchen/eval_files/model2robocasa_kitchen_interface.py`, `glancewam/model/framework/wam/GlanceWAM.py` |
| Fast-WAM, and PFD, RIFT, LightWAM on the same stack | 10 action steps (`eval_num_inference_steps`), action horizon 32, replan every 10 steps (LIBERO) or 24 (RoboTwin), LIBERO 224 x 448, RoboTwin 384 x 320. No video denoising at test time in the uncond model | `EVALUATION.num_inference_steps`, `replan_steps`, `action_horizon`, `sigma_shift`. **Imagination on or off** only with the Optional-IDM LIBERO checkpoint: `+EVALUATION.action_infer_mode=idm` or `first_frame` (98.55% against 97.75%). No block skipping | `yuantianyuan01/FastWAM@7faa711:configs/sim_libero.yaml`, `configs/sim_robotwin.yaml`, `configs/train.yaml`, `src/fastwam/models/wan22/fastwam_optional_idm.py`, `README.md` |
| RealtimeWAM (2610.06617) | `action_infer_steps` 1, chunk 32, `actions_per_plan` 10 (LIBERO); the Fast-WAM baseline config in the same repo uses 20 action steps | JSON keys `action_infer_steps`, `actions_per_plan`, `kv_fusion`, `action_condition_interval`, `t5_cpu_offload`, FP8 weights. The students are distilled to one step | `ModelTC/LightX2V@c5759be:configs/realtimewam/libero_fastwam_i2va.json`, `configs/realtimewam/robotwin_fasterwam_i2va.json`, `configs/fastwam/libero_i2va.json` |
| RealtimeWAM (2610.10079) | Ten Euler updates per request on OpenWAM | **Per-request choice of 2 or 4 full transformer evaluations** from predicted end-effector motion (`adaptive_2f4f`, `motion_threshold` 0.08 m), and reuse of observation tokens across requests (`reuse_tokens`, `refresh_buckets`) | `Na2Ssss/RealtimeWAM@3eb4a12:README.md` |
| LingBot-VA (teacher of Flash-WAM; with Fast-WAM, a host model of FGA-WAM) | RoboTwin: 25 video steps, 50 action steps, guidance 5, 2 latent frames and 32 actions per chunk, attention window 72, 256 x 320. LIBERO: 20 and 50 steps, 128 x 128 | `num_inference_steps`, `action_num_inference_steps`, `video_exec_step` (cuts the video loop short), `guidance_scale`, `attn_window`, `frame_chunk_size`. The KV cache across chunks is built in | `robbyant/lingbot-va@7c6ffa9:wan_va/configs/va_robotwin_cfg.py`, `wan_va/configs/va_libero_cfg.py`, `wan_va/wan_va_server.py` |
| Flash-WAM | Student with 1 video step and 1 or 2 action steps: 88.42 / 82.66 (1 and 2 steps) and 82.56 / 80.26 (1 and 1) against the teacher's 92.93 / 91.55; 8.1 s to 348 ms per chunk | Step counts are fixed by distillation | `NU-World-Model-Embodied-AI/Flash-WAM@5b8df13:README.md` |
| Motus | 10 joint steps (`num_inference_timesteps`), 8 predicted frames, 384 x 320 | `num_inference_timesteps`. A mode switch (policy only, world model, inverse dynamics) is described in the README but was not found as an option of the RoboTwin policy | `thu-ml/Motus@88f6fe3:configs/robotwin.yaml`, `inference/robotwin/Motus/deploy_policy.py` |
| X-WAM | 50 video steps, 10 action steps, 9 frames at 5 fps | `--denoise_steps`, `--action_denoise_steps`. The policy server calls `generate(..., early_stop=True)`: the loop ends after the 10 action steps, so the other 40 video steps do not run during evaluation | `sharinka0715/X-WAM@72cfb86:configs/model/wan22_5b_sft.yaml`, `evaluation/policy_server.py`, `runners/xwam_runner.py` |
| DreamZero (DROID) | 16 steps, guidance 5.0, action horizon 24, 33 frames, 320 x 176, KV cache across blocks | `NUM_DIT_STEPS` (5 to 8 of the 16), `--enable-dit-cache`, and **`DYNAMIC_CACHE_SCHEDULE=true`: skips 4 or 2 evaluations when the last two velocity predictions have cosine similarity above 0.95 or 0.93** | `dreamzero0/dreamzero@ab790c1:groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py`, `README.md` |
| DreamZero LIBERO (RLinf) | Wan2.2-5B, action horizon 16, 33 frames, 160 x 320, bfloat16; evaluation with 128 parallel environments | `rollout.sglang.server.pipeline_config.default_num_inference_steps` in the SGLang path | `RLinf/RLinf@e33a868:evaluations/libero/libero_spatial_dreamzero_eval.yaml`, `docs/source-en/rst_source/evaluations/guides/dreamzero_sglang.rst` |
| FAR | No denoising and no imagination: one forward pass of a 12-layer head. Horizon 16 (LIBERO) or 32 (RoboTwin), replan every 10 or 24 steps | Only `replan_steps`. Useful as the zero-loop reference | `adobe-research/ASimpleWAM@b8e56f5:FAR/far/config.py` |

## 3. Fit to our hardware

| Fact | Source |
|---|---|
| The Fast-WAM family (Fast-WAM, PFD, RIFT, LightWAM, FasterWAM, RealtimeWAM 2610.06617, FAR, Motus) pins `torch==2.7.1` built for CUDA 12.8. GlanceWAM pins torch 2.10.0, X-WAM was tested with 2.8.0+cu129, DreamZero pins 2.8.0 and asks for "CUDA 12.9+", LingBot-VA documents 2.9.0 with CUDA 12.6 | `yuantianyuan01/FastWAM@7faa711:README.md`; `linhanwang/GlanceWAM@11ef12e:pyproject.toml`; `sharinka0715/X-WAM@72cfb86:README.md`; `dreamzero0/dreamzero@ab790c1:pyproject.toml`, `README.md`; `robbyant/lingbot-va@7c6ffa9:README.md` |
| A CUDA 12.8 build of torch already runs on server01's A6000s: `envs/vllm0191` holds torch 2.10.0 with `nvidia_cuda_runtime_cu12-12.8.90`, and the vLLM launcher uses it on GPUs 6 and 7. Driver there: 550.163.01. server03's Blackwell cards need exactly such a build | `/mnt/disk1/hanqim2/vllm_direct/start_direct_vllm.sh`; `/mnt/disk1/hanqim2/envs/vllm0191/lib/python3.11/site-packages/`; `nvidia-smi` on server01 |
| Fast-WAM takes 23.14 GiB with T5 on the GPU and runs out of memory on a 24 GB card; the maintainers recommend 48 GB. RealtimeWAM reports 24.84 GiB in `nvidia-smi` after warm-up (initialization peaks excluded), 16.58 with T5 offloaded, 11.01 with FP8 weights | `yuantianyuan01/FastWAM#74`; `ModelTC/LightX2V@c5759be:scripts/realtimewam/README.md` |
| LingBot-VA and Flash-WAM need about 24 GB for RoboTwin evaluation with the VAE and text encoder offloaded. Motus needs more than 24 GB with pre-encoded T5 and about 41 GB without | `robbyant/lingbot-va@7c6ffa9:README.md`; `thu-ml/Motus@88f6fe3:README.md` |
| RealtimeWAM (2610.10079) asks for at least 48 GiB and compiles its own CUDA extension (`_cublaslt_inference.cpp`, needs the CUDA 12.x developer toolkit) | `Na2Ssss/RealtimeWAM@3eb4a12:README.md` |
| DreamZero-DROID (14B) lists "Minimum: 2 GPUs for distributed inference", tested on GB200 and H100, about 3 s per inference on an H100. It does not fit one A6000. A user saw model loading ask for more than 96 GB of RAM | `dreamzero0/dreamzero@ab790c1:README.md`; `dreamzero0/dreamzero#48` |
| The RLinf SGLang evaluation path "requires CUDA 13.0 or later"; the plain path has no such note | `RLinf/RLinf@e33a868:docs/source-en/rst_source/evaluations/guides/dreamzero_sglang.rst` |
| KIWI and GlanceWAM state no memory requirement. Their weights are 7.82 GB and 3.17 GB, so one A6000 should be enough *(estimate)*. X-WAM states none either; its checkpoint file is 38.89 GB, so plan a 96 GB card *(estimate)* | `HF:Rvosuke/KIWI`; `HF-data:LinhanWang/GlanceWAM`; `HF:sharinka0715/X-WAM-checkpoints` |
| `flash-attn` is a default dependency of KIWI (switch: `KIWI_ATTN_IMPLEMENTATION`), LingBot-VA and Flash-WAM (switch: `attn_mode: "torch"`), Motus, X-WAM and DreamZero | `Rvosuke/kiwi@e6acb7d:experiments/robotwin/README.md`; `robbyant/lingbot-va@7c6ffa9:README.md`; `thu-ml/Motus@88f6fe3:README.md` |
| RoboTwin 2.0 needs Vulkan ("the graphics capability is essential"), Python 3.10, SAPIEN 3.0.0b1, CuRobo and pytorch3d. The RealtimeWAM setup also asks for CUDA Toolkit 12.8 through `CUDA_HOME`. Simulator assets: 14.93 GB zipped, MIT, not gated. Scoring is local | `https://robotwin-platform.github.io/doc/usage/robotwin-install.html`; `robbyant/lingbot-va@7c6ffa9:README.md` (SAPIEN pin); `ModelTC/LightX2V@c5759be:scripts/realtimewam/README.md`; `HF-data:TianxingChen/RoboTwin2.0` |
| server01 has no NVIDIA Vulkan or EGL: SAPIEN cannot run there and MuJoCo renders only through OSMesa. server03 has the full graphics stack but only the CUDA 12.4 toolkit | `/home/hanqim2/.claude/projects/-mnt-disk1-hanqim2-loopworldmodel/memory/gpu-rendering-by-server.md` |
| FAR and GlanceWAM call MuJoCo with EGL (`MUJOCO_GL=egl`); GlanceWAM runs LIBERO in a separate Python 3.8 environment over a websocket | `adobe-research/ASimpleWAM@b8e56f5:FAR/README.md`; `linhanwang/GlanceWAM@11ef12e:examples/LIBERO/eval_files/README.md` |
| disk1 has 877 GB free. All public checkpoints in section 1 together are about 780 GB *(sum of the sizes above)* | `df -h /mnt/disk1` on 2026-12-09 |

## 4. Evaluation protocol and time

| Fact | Source |
|---|---|
| LIBERO: 4 suites x 10 tasks x 50 trials = 2,000 episodes, scored locally. Fast-WAM's managers default to 8 GPUs (`MULTIRUN.num_gpus`) | `yuantianyuan01/FastWAM@7faa711:configs/sim_libero.yaml` |
| RoboTwin 2.0: 50 tasks x 100 episodes x (clean, randomized) = 10,000 episodes per checkpoint, unseen instructions in Fast-WAM, Motus and KIWI; LingBot-VA uses seen instructions, worth "one or two points" | `yuantianyuan01/FastWAM@7faa711:configs/sim_robotwin.yaml`, `README.md`; `adobe-research/ASimpleWAM@b8e56f5:FAR/README.md` |
| LIBERO-Plus: one rollout per task variant; launchers exist in RIFT, FasterWAM and LightX2V | `ChushanZhang/RIFT@662297e:README.md`; `hustvl/FasterWAM@658fce0:README.md`; `ModelTC/LightX2V@c5759be:scripts/realtimewam/README.md` |
| GlanceWAM: 2,000 LIBERO episodes on one GPU in about 35 min (one H200, 32 shards); 1,200 RoboCasa episodes on 4 GPUs in about 45 min | `linhanwang/GlanceWAM@11ef12e:README.md`, `examples/LIBERO/eval_files/README.md` |
| Fast-WAM on LIBERO: one user's summary shows 841 s per task of 50 trials on average, about 17 s per episode with model loading included; a full pass is then 9 to 10 worker-hours *(estimate)* | `yuantianyuan01/FastWAM#25`; `yuantianyuan01/FastWAM@7faa711:experiments/libero/summarize_results.py` |
| Fast-WAM on an RTX A6000: 202 ms per call with 10 action steps, 92 to 94 ms with 2, 81 ms with 1. On an H100 a user measured 364 ms, 85% of it in the 10 action steps | `https://raw.githubusercontent.com/gabhinav001/cache-or-denoise-less/main/README.md`; `yuantianyuan01/FastWAM#34` |
| RoboTwin with Fast-WAM: a user reported about 38 h on 4 x A800 80 GB for results on the clean half. A full pass is then on the order of 150 to 300 GPU-hours, several days on two cards *(estimate)* | `yuantianyuan01/FastWAM#23` |
| KIWI's README reports 68.20% average success on RoboTwin 2.0 with the world expert called on 47.34% of chunks. The repository has the policy adapter but no script that runs the whole benchmark | `Rvosuke/kiwi@e6acb7d:README.md`, `experiments/robotwin/README.md` |

## 5. Known problems in the issue trackers

| Problem | Source |
|---|---|
| RoboTwin results depend on the simulator install. With the official Fast-WAM checkpoint, users got 64.7%, 71.8% and 8.6% where the paper has 91.8%; reinstalling RoboTwin fixed one case, and others reproduced 92.2 / 91.3. Maintainer: "RoboTwin can be quite sensitive to these details" | `yuantianyuan01/FastWAM#23` |
| LIBERO results depend on the MuJoCo version (3.3.2 is pinned) and on rendering. One user got 95.85% where the paper has 97.0%; the maintainer names "rendering differences" between GPU models as a cause | `yuantianyuan01/FastWAM#25` |
| Motus: a user reproduced about 45% on one RoboTwin task where the paper has about 88%; no resolution is recorded | `thu-ml/Motus#11` |
| LingBot-VA: post-training reproduced about 20 points lower on RoboTwin; the example needs 32 GB without offload, 18 GB with it | `https://api.github.com/search/issues?q=repo:Robbyant/lingbot-va+is:issue` (titles); `Robbyant/lingbot-va#22` |
| DreamZero: no plan for a fast 5B checkpoint; `flash-attn` build problems | `dreamzero0/dreamzero#31`; `https://api.github.com/search/issues?q=repo:dreamzero0/dreamzero+is:issue` (titles) |
| GlanceWAM: the simulator clock does not advance while the policy runs, so staleness settings change success rates but hide no latency; latency must be measured separately | `linhanwang/GlanceWAM#1` |
| The RoboTwin guide warns that data collection can hang on A-series and H-series GPUs (SAPIEN issue 219) | `https://robotwin-platform.github.io/doc/usage/robotwin-install.html` |
| KIWI has no issues yet: the repository is two days old | `https://api.github.com/search/issues?q=repo:Rvosuke/kiwi+is:issue` |

## 6. Blockers

1. **No code or weights for the closest accelerators**: FGA-WAM, C3ache (official), EdgeWAM and X-Cache. A
   comparison needs our own re-implementation or their published numbers. C3ache is the easiest: its host is
   Fast-WAM and a third-party version exists. FGA-WAM also needs a 1,000-step fine-tune on 2 to 4 H200 cards
   (paper, appendix C.2 in `lit/txt/2612.12151.txt`). X-Cache's host model is not public at all.
2. **JEV-WAM is not runnable**: only the segment selector is public.
3. **RoboTwin 2.0 is tied to server03** (two cards) or to server02 after asking. Its setup needs CuRobo and
   pytorch3d builds, a CUDA 12.8 toolkit that server03 lacks, and a check that our install reproduces the
   published numbers before any comparison (see the first row of section 5). KIWI, Flash-WAM, Motus and X-WAM
   have RoboTwin weights only (X-WAM also RoboCasa).
4. **A full RoboTwin pass is 10,000 episodes**, several days on two cards per configuration. Loop studies there
   need a task subset.
5. **KIWI is new and weak as a base model**: 68.2% on RoboTwin 2.0 where the Fast-WAM family is near 92%, no
   outside reproduction, no benchmark runner, and licence terms that limit the Sana part to non-commercial
   research on NVIDIA processors.
6. **DreamZero-DROID is out of reach for a first testbed**: 14B, two GPUs at least, and no LIBERO or RoboTwin
   evaluation. The RLinf LIBERO fine-tune has no licence and no model card.
7. **LIBERO on server01 renders in software only.** Results can shift with the renderer, so one machine and one
   renderer must be kept for all arms.
8. **Licences are research-only in several places**: FAR code, Flash-WAM code, DreamZero-DROID weights, KIWI's
   Sana part; Fast-WAM, LightWAM and RLinf weights carry no licence tag.
9. **Little room is left in the action denoising loop on LIBERO.** Two steps already match ten on Fast-WAM
   (96.6% against 96.4% over 500 states), one-step students exist (RealtimeWAM, L1FT), and a C3ache-style cache
   of 8 of 10 steps falls to 63% at sampler shift 1. A loop study on Fast-WAM has to target imagination and
   replanning, not the number of action steps.

## 7. Cost

- **Disk.** First LIBERO set: about 55 GB (Fast-WAM uncond and Optional-IDM 24.1 GB, Wan2.2 T5 and VAE 14.2 GB,
  GlanceWAM LIBERO bundle 5.0 GB, one RealtimeWAM or FasterWAM LIBERO file 11 to 12 GB); about 90 GB with RIFT's
  matched IDM and joint arms. RoboTwin set: about 60 GB more (KIWI 7.8 GB, Fast-WAM RoboTwin 12.0 GB, simulator
  assets 14.9 GB zipped, LingBot-VA 24.4 GB), 85 GB with Flash-WAM. Do not mirror everything: 780 GB against
  877 GB free. Sizes of `Wan-AI/Wan2.2-TI2V-5B` files: `HF:Wan-AI/Wan2.2-TI2V-5B`.
- **GPU memory.** One A6000 48 GB for the Fast-WAM family, GlanceWAM, KIWI, LingBot-VA, Flash-WAM and Motus; a
  96 GB card for X-WAM and RealtimeWAM (2610.10079); two 96 GB cards for DreamZero-DROID.
- **Time** *(estimate)*. About one day to build a Fast-WAM-family LIBERO environment, one to two more for RoboTwin
  on server03. A full LIBERO pass: about an hour for GlanceWAM on a 96 GB card (35 min on an H200 in its
  README), 2 to 5 hours for Fast-WAM with 2 to 4 workers. A RoboTwin subset of 10 tasks x 50 episodes: about 15 GPU-hours at the rate in section 4.
