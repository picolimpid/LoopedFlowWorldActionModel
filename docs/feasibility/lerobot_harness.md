# Feasibility: LeRobot as one harness for several WAMs on LIBERO-family benchmarks

Checked 2026-12-09 from server01 against the repositories, docs and Hub files (not papers or memory).
Nothing was installed, no weights or datasets were downloaded, and no GPU job was run. Figures marked
"derived" are my arithmetic from published numbers, not measurements on our cards.

**Verdict: possible with work.** One `lerobot-eval` CLI already runs five public, ungated WAM families
(FastWAM, LingBot-VA, Cosmos3, Long-WAM, LaWAM) on LIBERO, and LIBERO-plus is a built-in env type whose
10,030 variants carry difficulty labels 1-5. The work is:
1. a new Python 3.12 env with torch 2.11.0+cu128 (one build for the A6000s and the Blackwell cards; not yet built or tested);
2. a manual, root-free LIBERO-plus install (ImageMagick is missing on both servers);
3. our own in-process rollout loop, because LeRobot has no public simulator-state API;
4. a stratified LIBERO-plus subset, because the full 10,030-episode run is too long for these models;
5. latency and memory measurements on our cards (none exist for Cosmos3 and Long-WAM).

Source prefixes used below:
- `LR/` = https://github.com/huggingface/lerobot/blob/ee71fefc172ed602244aff906c204e16332dfbf5/ (main, 2026-12-09)
- `LP/` = https://github.com/sylvestf/LIBERO-plus/blob/4976dc30028e805ff8094b55501d532c48fec182/
- `HL/` = https://github.com/huggingface/lerobot-libero/blob/14fd6f022ff6647defc24e73563b95aa36670f43/
- `HF/` = https://huggingface.co/ (sizes, licence and gating from `HF/api/models/<id>?blobs=true`)
- `CI` = https://huggingface.co/spaces/lerobot/health-dashboard/resolve/main/data/40663284410-1/results.json
  (LeRobot CI run 40663284410, 2026-10-28: L40S 48 GB, torch 2.11.0+cu128, batch 1, first chunk after `reset`)

## 1. Code, versions, dependencies

| Fact | Source |
|---|---|
| Code is public, Apache-2.0. Main is `ee71fef` (2026-12-09, version 0.7.1). The latest release is v0.7.0 (tag `410c095`, 2026-11-05; PyPI `lerobot` 0.7.0). Python >= 3.12 is required. | `git ls-remote`; `LR/pyproject.toml`; https://pypi.org/pypi/lerobot/json |
| WAM policy types on main: `fastwam`, `lingbot_va`, `cosmos3_nano` / `cosmos3_edge`, `longwam`, `lawam`, `vla_jepa`, `flux3`, `praxis`. v0.7.0 has all of them except `praxis`. | `LR/src/lerobot/policies`; `git ls-tree v0.7.0 src/lerobot/policies/` |
| Env types (identical on main and v0.7.0): envhub, aloha, pusht, gym_manipulator, libero, metaworld, robocasa, vlabench, isaaclab_arena, unitree_g1_mujoco, libero_plus, robocerebra, robotwin, robomme, robolab. Only libero, metaworld, aloha and pusht have a pip extra; libero_plus, robocasa, robotwin, vlabench and robomme are manual or Docker installs. | `LR/src/lerobot/envs/configs.py`; `LR/pyproject.toml` |
| Pins: `torch>=2.7,<2.16.0`, `torchvision>=0.22.0,<0.30.0`, `transformers>=5.22.0,<5.23.0`, `diffusers>=0.38.0,<0.40.0`, `numpy>=2.0.0,<2.6.0`. `uv.lock` resolves torch 2.15.0 with CUDA 13 libraries, mujoco 3.8.1, hf-libero 0.1.5, robosuite 1.4.0. | `LR/pyproject.toml`; `LR/uv.lock` |
| The default PyPI torch wheels are CUDA 13 builds that need NVIDIA driver >= 580.65. For older drivers the docs use the cu126 index, where torch 2.14 is the newest. | `LR/docs/source/installation.mdx` |
| The cu128 index has Python 3.12 wheels for torch 2.7.0 to 2.11.0, all inside LeRobot's pin range. LeRobot's CI profiling ran on torch 2.11.0+cu128. | https://download.pytorch.org/whl/cu128/torch/ ; `CI` |
| Our drivers: server01 550.163.01 (below 580.65, so the default wheels will not work there); server03 580.65.06. | `nvidia-smi --query-gpu=driver_version` on both servers, 2026-12-09 |
| The fastwam, lingbot_va, cosmos3, longwam and lawam extras are transformers + diffusers (+ accelerate or sentencepiece): no custom CUDA extension. flux3 needs a NATTEN wheel matched to torch and CUDA. RoboTwin needs SAPIEN (Vulkan) and CuRobo compiled with nvcc 12.8 against torch 2.7.1; the Dockerfile's default `CUROBO_CUDA_ARCHS` ends at 9.0 (no sm_120). RoboMME is Vulkan and Docker-first. | `LR/pyproject.toml`; `LR/docs/source/flux3.mdx`; `LR/docs/source/robotwin.mdx`; `LR/docs/source/robomme.mdx`; `LR/docker/Dockerfile.sim` |

## 2. Checkpoints (all public, none gated)

| Policy | Model id | GB | Licence | Fetched separately at load |
|---|---|---|---|---|
| FastWAM | `lerobot/fastwam_libero_uncond_2cam224` | 12.04 | no licence tag | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` `vae/` 2.82 + `text_encoder/` 11.36 (apache-2.0); `google/umt5-xxl` tokenizer |
| FastWAM | `lerobot/fastwam_base` | 12.04 | apache-2.0 | same |
| LingBot-VA | `lerobot/lingbot_va_libero_long` (LIBERO-Long only; also `_robotwin`, `_base`) | 10.18 | apache-2.0 | VAE 2.82 + UMT5 11.36 + tokenizer from `robbyant/lingbot-va-posttrain-libero-long` (docs: "~20 GB") |
| Cosmos3 Edge (4.6B) | `lerobot/Cosmos3-Edge-Policy-LIBERO`, `...-LIBERO_10` | 9.15 | OpenMDW-1.1 | tokenizer from `nvidia/Cosmos3-Edge` |
| Cosmos3 Nano (16.5B) | `lerobot/Cosmos3-Nano-Policy-LIBERO`, `...-LIBERO_10` | 32.96 | OpenMDW-1.1 | tokenizer from `nvidia/Cosmos3-Nano` |
| Long-WAM | `Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot`, `...-COD-LeRobot` | 24.81 each | apache-2.0 | `google/umt5-xxl` tokenizer |
| LaWAM | `jialei02/lawam-libero-sft-lerobot` | 7.17 | MIT | `Qwen/Qwen3-VL-2B-Instruct` (4.27, apache-2.0) |
| VLA-JEPA | `lerobot/VLA-JEPA-LIBERO` | 6.16 | apache-2.0 | `facebook/vjepa2-vitl-fpc64-256` and a Qwen backbone |
| Baselines | `lerobot/smolvla_libero_plus` 0.93 (apache-2.0); `lerobot/pi05_libero_finetuned` 7.47 (gemma) | | | |

Sources: `HF/api/models/<id>?blobs=true` for each id; each repo's `config.json`; `LR/docs/source/lingbot_va.mdx`.
No WAM checkpoint is trained on LIBERO-plus. The only LIBERO-plus checkpoint found is SmolVLA.
Benchmark files: LIBERO-plus `assets.zip` 6.40 GB (dataset `Sylvest/LIBERO-plus`, MIT, not gated); vanilla LIBERO
assets 0.42 GB (`lerobot/libero-assets`). Scoring is local; there is no evaluation server.

## 3. Released inference settings

| Checkpoint | Video loop | Action loop | Chunk | Replan every | Resolution | Guidance |
|---|---|---|---|---|---|---|
| FastWAM `fastwam_libero_uncond_2cam224` | none by default: one video pass at t=0 fills a per-layer K/V cache; future video only with `return_predicted_video` (main only) | 10 flow steps (class default; key absent from `config.json`), 30 action layers each reading the cache | 32 | config 32; the docs' command sets 10 | 2 x 224x224, concatenated to 224x448 | `text_cfg_scale` 1.0 |
| LingBot-VA `lingbot_va_libero_long` | 20 steps per chunk, autoregressive with a K/V cache across chunks (`attn_window` 30) | 50 steps | 16 actions (4 latent frames x 4; first chunk 12) | 16 (fixed property) | model 128x128 | 5.0 on video (every pass at batch 2), 1.0 on actions |
| Cosmos3 `Cosmos3-{Edge,Nano}-Policy-LIBERO` | 30 UniPC steps, video and actions sampled jointly; no K/V cache | same 30 steps | 16 | 16 | 256x256 | 1.0 (no CFG) |
| Long-WAM IDM | `imagine_steps` 4 at `imagine_sigma` 0.9, then one pass that returns a video cache | 10 steps reading the cache | `action_horizon` 32, `inference_action_horizon` 80 | 10 | 2 x 224x224, 48-step history | none |
| Long-WAM COD | 4 joint steps | same 4 | same | 10 | same | none |
| LaWAM `lawam-libero-sft-lerobot` | none (latent actions) | `flow_num_inference_steps` 10 | `action_horizon` 8 | 8 | 256x256 | 1.0 |
| VLA-JEPA `VLA-JEPA-LIBERO` | none | `num_inference_timesteps` 4 | 7 | 7 | 224x224 | |

Sources: `HF/<id>/resolve/main/config.json` for each checkpoint;
`LR/src/lerobot/policies/fastwam/configuration_fastwam.py`, `.../fastwam/wan/modular.py#L2097-L2220`;
`LR/src/lerobot/policies/lingbot_va/configuration_lingbot_va.py#L80-L89`, `.../modeling_lingbot_va.py#L784-L900`;
`LR/src/lerobot/policies/cosmos3/configuration_cosmos3.py#L336-L430`, `.../modeling_cosmos3.py#L880-L905`;
`LR/src/lerobot/policies/longwam/modeling_longwam.py#L243-L279`.
No weight-tied (looped) block option appears in the fastwam, lingbot_va, cosmos3, longwam or lawam code
(`grep` over those policy directories), so loop type L4 is not covered by any released checkpoint.

## 4. Loop knobs changeable at inference, without retraining

- **FastWAM**: `num_inference_steps` (action steps; also overridable per call through the batch key
  `num_inference_steps`, `modeling_fastwam.py#L503`, already in v0.7.0), `n_action_steps` 1-32,
  `sigma_shift`, `text_cfg_scale`, `compile_action_infer`, `return_predicted_video`. Reusing the video K/V
  cache across replans needs a small code change: `infer_action` recomputes it on every call
  (`wan/modular.py#L2170`), but `mot.prefill_video_cache`, `mot.prepare_action_kv_context` and
  `_predict_action_noise_with_cache` are separate methods. Faster-WAM options (`action_expert_layers`,
  `lite_kv_fusion`, ...) need new weights.
- **LingBot-VA**: `num_inference_steps` (video) and `action_num_inference_steps`, both re-read on every
  chunk (`modeling_lingbot_va.py#L839-L840`); `video_exec_step`; `guidance_scale` (1.0 removes the CFG
  doubling); `attn_window`. The K/V feedback pass `_compute_kv_cache` (`#L784`) and the per-block caches
  (`transformer.blocks[i].attn1.attn_caches`) can be edited in code. Chunk size is fixed at 16.
- **Cosmos3**: `num_inference_steps`, `sampling_shift`, `guidance_scale`, `guidance_interval` (all read
  per call, `modeling_cosmos3.py#L572-L574,#L903`), `n_action_steps` up to 16, Edge versus Nano. The video
  cannot be skipped: it is sampled jointly with the actions.
- **Long-WAM**: `imagine_steps`, `imagine_sigma`, `num_inference_steps`, `n_action_steps`,
  `inference_action_horizon` (read per call, `modeling_longwam.py#L258-L265`); IDM versus COD is a
  checkpoint choice.
- **LaWAM**: `flow_num_inference_steps` (read at construction, `modeling_lawam.py#L128`), `n_action_steps`.

## 5. Evaluation protocol and commands (from the docs)

LIBERO: 4 suites x 10 tasks, 10 episodes per task = 400 episodes; step caps 280 / 280 / 300 / 520;
reports `pc_success` with a 95% Wilson interval. The WAM model cards use 50 episodes per task (2,000).
LIBERO-plus: 10,030 variants (spatial 2,402, object 2,518, goal 2,591, long 2,519), 7 perturbation
dimensions, one episode per variant; `--env.task_ids` selects variant indices and the same list applies to
every suite. `LP/libero/libero/benchmark/task_classification.json` gives each variant a category and a
difficulty level (suite index = id - 1, checked for all 10,030):

| Suite | L1 | L2 | L3 | L4 | L5 | none |
|---|---|---|---|---|---|---|
| libero_spatial | 480 | 669 | 630 | 432 | 191 | 0 |
| libero_object | 410 | 511 | 507 | 481 | 609 | 0 |
| libero_goal | 397 | 572 | 473 | 450 | 578 | 121 |
| libero_10 | 357 | 450 | 484 | 523 | 705 | 0 |

Sources: `LR/docs/source/libero.mdx`; `LR/docs/source/libero_plus.mdx`;
`LR/src/lerobot/sim/integrations/libero.py#L134-L139`; `LP/README.md`.

```bash
# LIBERO-plus install (LR/docs/source/libero_plus.mdx); the apt line needs root
sudo apt install libexpat1 libfontconfig1-dev libmagickwand-dev
pip install -e ".[libero]" "robosuite==1.4.1" bddl easydict mujoco wand scikit-image gym
git clone https://github.com/sylvestf/LIBERO-plus.git
cd LIBERO-plus && pip install --no-deps -e .
pip uninstall -y hf-libero
export MUJOCO_GL=egl
# then unpack assets.zip (dataset Sylvest/LIBERO-plus) into <package_root>/libero/assets/

# LIBERO-plus, full run: 10,030 episodes
lerobot-eval --policy.path="your-policy-id" --env.type=libero_plus \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --eval.batch_size=1 --eval.n_episodes=1 --env.max_parallel_tasks=1

# LIBERO-plus, one variant
lerobot-eval --policy.path="your-policy-id" --env.type=libero_plus --env.task=libero_spatial \
  --env.task_ids='[0]' --eval.batch_size=1 --eval.n_episodes=1

# FastWAM on LIBERO (LR/docs/source/fastwam.mdx; --env.episode_length=300 for the other three suites)
lerobot-eval --policy.path=lerobot/fastwam_libero_uncond_2cam224 --policy.device=cuda \
  --policy.dtype=float32 --policy.n_action_steps=10 --env.type=libero --env.task=libero_10 \
  --env.observation_height=224 --env.observation_width=224 --eval.batch_size=1 \
  --eval.n_episodes=50 --seed=0 --env.episode_length=600

# LingBot-VA (LR/docs/source/lingbot_va.mdx; batch size 1 only)
lerobot-eval --policy.path=lerobot/lingbot_va_libero_long --policy.device=cuda \
  --env.type=libero --env.task=libero_10 --env.observation_height=128 --env.observation_width=128 \
  --eval.n_episodes=50 --eval.batch_size=1 --output_dir=outputs/eval/lingbot_va_libero

# Cosmos3 (LR/docs/source/cosmos3.mdx)
lerobot-eval --policy.path=lerobot/Cosmos3-Nano-Policy-LIBERO --policy.dtype=bfloat16 --tf32=false \
  --env.type=libero --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.observation_height=256 --env.observation_width=256 --eval.n_episodes=10 --eval.batch_size=10 \
  --output_dir=outputs/eval/cosmos3_nano_libero

# Long-WAM (LR/docs/source/longwam.mdx; 600 steps for libero_10; replace IDM with COD)
pip install -e ".[longwam,libero]"
lerobot-eval --policy.path=Efficient-Large-Model/Long-WAM-LIBERO-IDM-LeRobot \
  --policy.device=cuda --policy.dtype=bfloat16 --env.type=libero --env.task=libero_spatial \
  --env.observation_height=256 --env.observation_width=256 --env.episode_length=300 \
  --eval.batch_size=1 --eval.n_episodes=50 --seed=1

# LaWAM (LR/docs/source/lawam.mdx)
pip install -e ".[lawam,libero]" "mujoco==3.3.2"
```

Reported LIBERO averages: FastWAM 96.4 (2,000 episodes), Long-WAM IDM 99.00 / COD 98.45 (2,000 each),
Cosmos3 Nano 97.90 / Edge 97.95 (500 per suite), LaWAM 98.5. Vanilla LIBERO is therefore near its ceiling;
difficulty spread has to come from LIBERO-plus levels and libero_10.
Other benchmarks: Meta-World is a pip extra (`--env.type=metaworld --env.task=medium`, 10 episodes per
task); RoboCasa is a manual MuJoCo install; RoboTwin 2.0 and RoboMME are SAPIEN / Vulkan in a separate env
or Docker (`LR/docs/source/{metaworld,robocasa,robotwin,robomme}.mdx`).

## 6. Simulator state save / restore

| Fact | Source |
|---|---|
| `LiberoEnv` keeps LIBERO's `OffScreenRenderEnv` in the private `self._env`, built lazily. `LocalVectorEnv.call()` exposes only `_max_episode_steps`, `task`, `task_description` and `render`; anything else raises `AttributeError`. Reset options are rejected. Worker processes and the env server have no state call. | `LR/src/lerobot/sim/local_vector_env.py#L391,#L433-L447`; `LR/src/lerobot/sim/integrations/libero.py#L294-L312`; `grep` over `LR/src/lerobot/env_server` and `LR/src/lerobot/sim` |
| In-process only (batch size 1 or `--eval.use_async_envs=false`; `parallel = use_async_envs and n_envs > 1`) the simulator is reachable as `vec_env._envs[i]._env`. | `LR/src/lerobot/envs/factory.py#L228`; `LR/src/lerobot/sim/local_vector_env.py#L355` |
| LIBERO's `ControlEnv` has `sim`, `get_sim_state()` (`sim.get_state().flatten()`), `set_state()` and `regenerate_obs_from_state()`, in hf-libero and in the LIBERO-plus fork. | `HL/libero/libero/envs/env_wrapper.py#L115-L139`; `LP/libero/libero/envs/env_wrapper.py#L362-L386` |

So branching from a saved state is possible, but only through private attributes in our own loop. The loop
must also snapshot `LocalVectorEnv._elapsed_steps`, the robosuite controller state and the policy state:
the action queue, LingBot-VA's K/V cache and observation buffer, Long-WAM's 48-step history. LIBERO-plus
sensor-noise variants draw blur parameters from `np.random` inside `step` (`LP/.../env_wrapper.py#L50,#L288`),
so the NumPy RNG state has to be saved too.

## 7. Fit to our hardware

| Fact | Source |
|---|---|
| CI on an L40S 48 GB, bf16, batch 1, first chunk: FastWAM 584 ms, 25.1 GB allocated / 37.5 GB reserved (`lerobot/fastwam_base`, UMT5 on the GPU); LingBot-VA 4,446 ms, 13.4 GB (random weights, default config); LaWAM 268 ms, 7.2 GB; VLA-JEPA 103 ms, 6.2 GB; SmolVLA 247 ms, 1.3 GB. Cosmos3 and Long-WAM are not in that run. | `CI` |
| Docs: LingBot-VA inference "roughly 18-24 GB of VRAM"; Cosmos3 evaluation in bf16 with 10 envs takes 39 GB (Nano) and 15 GB (Edge) on an A800 80 GB; FastWAM's UMT5 is "about 11 GB" and `policy.text_encoder_device=cpu` keeps it off the GPU; Long-WAM was "tested on NVIDIA GB200", with no memory figure. | `LR/docs/source/{lingbot_va,cosmos3,fastwam,longwam}.mdx` |
| EGL: server01 has only Mesa (`50_mesa.json`, `libEGL_mesa.so.0`, `swrast_dri.so`) and no libOSMesa; server03 has `10_nvidia.json` and `libEGL_nvidia.so.0`. | `ls /usr/share/glvnd/egl_vendor.d`, `ldconfig -p` on both, 2026-12-09 |
| LIBERO-plus imports ImageMagick bindings at module import (`from wand.api import library`). Neither server has libMagickWand. | `LP/libero/libero/envs/env_wrapper.py#L15-L16`; `ldconfig -p` on both |
| Docker is installed on both servers but the account is not in the `docker` group, so `lerobot-env-server --docker=true` is not available. | `id -nG` on both |
| LIBERO reads `LIBERO_CONFIG_PATH` (default `~/.libero`) and calls `input()` on import if `config.yaml` is missing. | `HL/libero/libero/__init__.py#L6-L8,#L69`; `LR/docker/Dockerfile.sim#L111` |
| Python 3.12.16 is available under `/mnt/disk1/hanqim2/.uv/python`; the existing `envs/vllm0191` is Python 3.11 and cannot host LeRobot. That env's torch 2.10.0+cu128 is the build already used on server01's A6000s and server03's Blackwell cards, so a cu128 build is expected to run under both drivers. | `ls /mnt/disk1/hanqim2/.uv/python`; `/mnt/disk1/hanqim2/CLAUDE.md` |

Every published memory figure fits one A6000 48 GB (Cosmos3 Nano at 39 GB with 10 envs is the tightest;
Long-WAM is unknown). MuJoCo needs no Vulkan; it needs EGL (GPU on server03) or software rendering
(server01, untested).

## 8. Time and disk (derived)

- Only published wall-clock for LIBERO-plus: SmolVLA, 400 episodes in 1,542.8 s = 3.86 s per episode
  (batch 1, 360 px, `n_action_steps` 50; an older 40-task run). The docs give no duration.
  Source: `HF/lerobot/smolvla_libero_plus/resolve/main/eval/libero_plus/eval_info.json`.
- FastWAM at `n_action_steps=10`: 0.58 s per chunk, so 17 s of policy time for a 300-step episode and 35 s
  for a 600-step one; about 10-40 s per episode. LIBERO 2,000 episodes: about 6-22 GPU-hours.
  LIBERO-plus 10,030 episodes: about 30-110 GPU-hours.
- LingBot-VA: 4.45 s per 16-action chunk, so about 150 s for a 520-step libero_10 episode, before the K/V
  feedback passes that the CI figure omits; 500 episodes: about 12-20 GPU-hours or more.
- Cosmos3 and Long-WAM: no latency figure found; must be measured.
- All CI timings are from an L40S; A6000 and Blackwell were not measured.
- Disk: FastWAM 26.2 GB and LingBot-VA 24.4 GB with their frozen parts, Cosmos3 Edge 9.2 GB, LIBERO-plus
  assets 6.4 GB zipped, env about 10-15 GB (guess): about 90 GB. Adding Cosmos3 Nano (33.0), both
  Long-WAM modes (49.6), LaWAM (11.4 with Qwen3-VL-2B), VLA-JEPA (6.2) and two baselines (8.4): about
  200 GB. `/mnt/disk1` has 877 GB free.
- Setup effort (my estimate): about one week before the first loop experiment.

## 9. Known problems (issues read)

- LeRobot #4390 (open): MuJoCo >= 3.4.0 changes the reset settle of libero_spatial task 5; hf-libero's pin
  `<3.9.0` allows it and `uv.lock` resolves 3.8.1. LaWAM's docs report 18/50 on that task with 3.8.1 and
  47/50 with 3.3.2. https://github.com/huggingface/lerobot/issues/4390 ; `LR/docs/source/lawam.mdx`
- LeRobot #5116 (closed): `ZibinDong/fastwam_libero_uncond_2cam224` normalises images twice and scores
  0/2; the `lerobot/` mirror is correct. An independent run of FastWAM got 95.05% over 2,000 episodes.
  https://github.com/huggingface/lerobot/issues/5116
- LeRobot #5048 (closed, Faster-WAM): on an A100 in bf16, default FastWAM spends 797 ms of a 938 ms chunk
  in the 10 action-denoising steps, 90 ms in video prefill, 43 ms in the text encoder and 13 ms in the VAE.
  https://github.com/huggingface/lerobot/issues/5048
- LeRobot #4614 (closed): SmolVLA loses about 20 points on LIBERO at `n_action_steps` 50 versus 10, so
  the replan interval is a real accuracy knob. https://github.com/huggingface/lerobot/issues/4614
- LeRobot #5185 (open): `LiberoEnv` renders 360 px by default; pass each checkpoint's resolution.
  https://github.com/huggingface/lerobot/issues/5185
- LeRobot #5418 (open): `eval_info.json` records no per-episode seed or initial state for LIBERO, and
  `--seed` does not choose the initial state. https://github.com/huggingface/lerobot/issues/5418
- LIBERO-plus #64 and #65 (open): for non-language variants the instruction is built from the variant
  file name, so text such as "view 0 0 100 2 352 initstate 0" is appended to the prompt; #65 measured
  +8.08 points for pi0.5 on 396 camera variants once it was removed. LeRobot passes this string
  (`task.language`, `LR/src/lerobot/sim/integrations/libero.py#L216`); the clean text is in
  `env.language_instruction`. https://github.com/sylvestf/LIBERO-plus/issues/64 , `/issues/65`
- LIBERO-plus #60 (open): 6,287 registered names have no BDDL file. Not a blocker: the wrapper strips the
  `_view_..._initstate_...` suffix, and all 10,030 names resolved to an existing file in my check of the
  clone. https://github.com/sylvestf/LIBERO-plus/issues/60 ; `LP/libero/libero/envs/env_wrapper.py#L207-L209`
- LIBERO-plus has no LICENSE file (issue #68, title only read); the assets dataset is tagged MIT.
- Related work inside LeRobot: draft PR #5591 adds opt-in K/V reuse between frames for VLA inference
  (pi0.5 adapter); open PR #5317 adds CAE-FastWAM with a 25M-parameter action expert.
  https://github.com/huggingface/lerobot/pull/5591 ; https://github.com/huggingface/lerobot/pull/5317

## 10. Blockers and the work they imply

1. **No public state API.** Write our own rollout loop on `make_env` + `policy.select_action`, in-process,
   with `get_sim_state()` / `set_state()` and policy-state snapshots (section 6).
2. **ImageMagick missing, no root.** Put ImageMagick into the env from conda-forge and point Wand at it
   (untested here), or patch the two import lines if sensor-noise variants are excluded.
3. **Rendering.** GPU EGL exists only on server03 (two cards at most, no idle holding). On server01 use
   Mesa software EGL or an OSMesa from conda (both untested).
4. **Docker unavailable.** All sims must be native installs; RoboTwin and RoboMME are out for now.
5. **Checkpoint coverage.** No WAM is trained on LIBERO-plus, so those numbers are zero-shot robustness;
   LingBot-VA covers LIBERO-Long only; no checkpoint has weight-tied blocks (L4).
6. **Run time.** Use a subset stratified by suite, perturbation category and difficulty level, with one
   `lerobot-eval` call per suite (the `task_ids` list is shared across suites) or our own loop.
7. **Reproducibility.** Pin MuJoCo (3.3.x for vanilla LIBERO; the LIBERO-plus Docker stage pins 3.7.0 with
   robosuite 1.4.1), set `LIBERO_CONFIG_PATH` on disk1, log seed and initial state per episode, strip the
   file-name suffix from LIBERO-plus prompts.
8. **Licences.** FastWAM's LIBERO checkpoint has no licence tag, Cosmos3 weights are OpenMDW-1.1, and the
   LIBERO-plus code has no licence file. Check the terms before redistributing weights or code.
9. **Unmeasured.** Cosmos3 and Long-WAM latency and memory, and everything on A6000 and Blackwell.

**Verdict: possible with work** (items 1-3 and 6 are the required work; none needs training).
