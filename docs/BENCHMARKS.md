# Benchmarks and testbeds (state of 2026-12-09)

Adaptive loop budgets can only pay where states differ in difficulty and where the loop count changes the outcome.
This file lists what was checked, what it costs on our machines, and what to start with. Sources for every row are
in `docs/feasibility/*.md` (checked against repositories and model cards; nothing in those reports was run) and in
the reading notes. Rows marked *measured* were run here.

## Recommendation

| Role | Benchmark | Model | Why | Where it runs |
|---|---|---|---|---|
| **Robotics, primary** | **LIBERO-Plus** (10,030 single-trial cases, 7 shift types, difficulty levels 1-5) | LoopedWAM-E (LIBERO checkpoint, 1/2/4 action loops x 2/5/10 steps) | graded difficulty and distinct shift types; loop depth has a measured, type-dependent effect on it (Looped-WAM: 66.3 / 69.4 / 70.5 / 70.2 at 1-4 loops); MuJoCo only | server01: simulators on CPU (OSMesa), policy on one A6000 |
| Robotics, second | **RoboCasa-GR1** tabletop (24 tasks x 50 episodes) | LoopedWAM-E (RoboCasa checkpoint) | not saturated, and the only benchmark where LoopedWAM-E's loop count moves success: 43.2-47.4 with one action loop, 50.8-51.6 with two, 51.7-53.5 with four | server03 (EGL), two cards |
| Robotics, later | **LIBERO-Dynamic** (1,800 episodes, moving targets, policy latency charged) | LoopedWAM-E, Fast-WAM | the only suite where fewer loops can raise success through lower latency | server03 preferred; needs an adapter and an off-protocol per-request latency source |
| **Long-tail driving, primary** | **NAVSIM v2 navhard two-stage** (5,912 scenes incl. pre-rendered synthetic follow-ups; per-scene scores) | **LoopDrive** (looped planner, 21M parameters, public checkpoints at 8/10/12/15 encoder loops) and SimWAM (action steps) | single-shot scenes make "which scenes need more loops" a clean question; no simulator GPU | server01, one A6000 |
| Driving, paired test | **ReactBench-AD (ReactNAV)**: the same scene with and without an inserted hazard | same | direct test of "the hazard scene should get more loops" | server01; needs navtest sensors |
| No-regression only | LIBERO (4 suites), RoboTwin 2.0 | any | saturated: LoopedWAM-E scores 95.2-96.2 on LIBERO at every budget | - |

Not recommended now: RoboTwin 2.0 / 2.0-Plus (about 135 H200 GPU-hours per 10,000 episodes, cuRobo must be built
for the Blackwell cards with a compiler server03 lacks, SAPIEN reported to hang on those cards); WOD-E2E (Google
sign-in and Waymo licence needed, open-loop only); Bench2Drive (CARLA, unstable and slow); AlpaSim (gated,
1.8 TB, Docker).

## Hardware map

| Machine | Cards | Rendering | Use |
|---|---|---|---|
| server01 | RTX A6000 48 GB (cards 0 and 2 broken) | no NVIDIA EGL or Vulkan. MuJoCo renders in software through OSMesa (`envs/lwam_osmesa`) | policies; LIBERO-family simulators on CPU (96 cores); NAVSIM |
| server03 | RTX PRO 6000 Blackwell 96 GB, at most two for this project | EGL and Vulkan; torch must be a CUDA 12.8+ build | RoboCasa-GR1, LIBERO-Dynamic, anything SAPIEN |
| server02 | RTX A6000 | full stack | not cleared for this project yet |

*Measured* on server01 (CPU only, 2026-12-09; LIBERO scenes with the two 256x256 cameras of LoopedWAM's evaluation,
robosuite 1.4.0, mujoco 3.3.2, llvmpipe):

| Setting | Time per environment step |
|---|---|
| physics only | 17 ms |
| render at every step, 1 / 4 / 8 threads | 560 / 230-370 / 325 ms |
| render only at policy queries (every 10 steps), 4 threads | 45-54 ms |

Rendering only at query steps gives images that differ from robosuite's default by 0.3-0.7 grey levels on average
(the default samples cameras one simulation substep into the control step). All arms of a paired comparison would
use the same rule, but a published success rate must be reproduced once with it before it is trusted.
With 20 simulator processes (80 cores) a 2,000-episode LIBERO run then needs well under an hour of simulator time.
RoboCasa-GR1 renders 1280x800 at each of 720 steps per episode and is not practical in software.

## Robotics benchmarks

| Benchmark | What makes it heterogeneous | Size and protocol | Access | Notes |
|---|---|---|---|---|
| LIBERO-Plus 2510.13626 | camera, robot initial state, language, light, background, sensor noise, layout; levels 1-5 by how many of four reference models solve a case | 10,030 cases, one trial each; policies trained on stock LIBERO, no retraining | code `sylvestf/LIBERO-plus` (no licence file), assets 6.40 GB (card says MIT); replaces the `libero` package | OpenVLA-OFT falls 97.1 to 37.2 (robot) and 59.7 (camera); Fast-WAM 97.6 to 51.5. Needs ImageMagick (conda-forge, no root) |
| RoboCasa-GR1 tabletop | 24 humanoid tabletop tasks, unsaturated (public models 43-63%) | 1,200 episodes, 720 steps each, 12 of 32 actions per query | task code MIT; assets about 4.0 GB, some non-commercial; weights Apache-2.0 | two environments, about 21 GB in all; about 0.5-1 h per operating point with 24 simulators (estimate from the maintainers' 36 s per episode); protocols differ between groups |
| LIBERO-Dynamic 2610.24579 | targets move at 0.03-0.09 m/s; inference latency becomes stale control steps, D = ceil(latency x 20 Hz) | 1,800 episodes | MIT; 0.4 GB | static 94-98% falls to 27-58%; Fast-WAM 32.1. The formal protocol charges one fixed latency per run, so per-state budgets need a new latency source (about 50 lines) |
| LIBERO-MAX 2609.36518, LIBERO-Pro2.0 2610.24587 | mid-task events; static and runtime interventions | 1,600 (Lite) / 339 instances x seeds | no licence for their own code; Pro2.0 needs EGL | no latency charged; useful later because the event step is known |
| RoboTwin 2.0 (+Plus, 2603.22078) | 50 bimanual tasks; Plus adds 7 perturbation axes (camera 28.9-30.4, robot 36.2-53.2 for WAMs) | 10,000 / 20,000 episodes | MIT; assets 14.93 GB | see "not recommended now" |

Models that can serve as the policy (all public, ungated; details in the feasibility reports):

| Model | Size | Loops that can be changed at inference | Benchmarks with checkpoints |
|---|---|---|---|
| **LoopedWAM / LoopedWAM-E** | 0.58B; 2.3-2.8 GB per checkpoint; needs the Wan2.1 VAE and text encoder (11.9 GB) | action loops 1/2/4 and steps 2/5/10, both arguments of `infer_action` per call. The fixed model for the fewer-loops test is the separate LoopedWAM checkpoint (the LoopedWAM-E file stores the student in place of the teacher's action expert) | LIBERO, RoboTwin 2.0, RoboCasa-GR1 |
| Looped-WAM (USTC) | about 3B; RoboTwin policy 6.1 GB + backbone 10.2 GB | 1-4 loops, fixed or with the learned gate; gate-training code is public | RoboTwin only so far; LIBERO-Plus policy and gate checkpoints are listed but not uploaded |
| Fast-WAM | 12.0 GB per checkpoint + 12.8 GB encoder and VAE | action steps; imagination on/off with the Optional-IDM LIBERO checkpoint; replan interval | LIBERO, RoboTwin |
| FlowWAM | about 48 GB | 25 video + 50 action steps, replan every 25 actions | RoboTwin only |
| LingBot-VA, Cosmos Policy | 24.4 GB; 7-10 GB memory | video and action steps, KV cache, best-of-N planning | LIBERO-Long, RoboTwin; LIBERO, RoboCasa |

## Driving benchmarks

| Benchmark | Long-tail content | Size and protocol | Access | Notes |
|---|---|---|---|---|
| **NAVSIM v2 navhard two-stage** | unprotected turns, dense traffic; second stage replays 3DGS-rendered views near the planned endpoint | 5,912 scenes; EPDMS per scene; about 5.9k model calls, no renderer at evaluation time | no account; CC BY-NC-SA; navhard 38.5 GB + test cameras 127.9 GB + logs and maps 1.5 GB | open WAM scores are low here (SimWAM 37.8, DriveWAM 35.9 per GuidedWAM) against 91-94 PDMS on navtest: real headroom |
| ReactBench-AD 2611.20011 (ReactNAV) | pedestrians or cars composited onto the ego path; exact pairs with the original scene | 41.6 GB, CC BY-NC-SA, not gated | needs navtest sensors (223 GB) | SimWAM and DriveWAM barely react (+2.3 and +5.6 points) |
| WOD-E2E | 4,021 segments of rare events | open-loop rater score | Google sign-in + licence, by the user | later, if wanted |
| HUGSIM, Bench2Drive, AlpaSim | closed loop | 60 GB; CARLA; 1.8 TB gated | - | only if closed-loop evidence is needed |

| Driving model | Loops | Status |
|---|---|---|
| **LoopDrive** 2612.06316 | weight-tied ViT encoder and trajectory decoder; 8/10/12/15 encoder loops selectable (`--variant`) | code and 29 checkpoints of about 85 MB (including navhard) are public; no licence found; a planner on 4 cameras, not a video WAM |
| SimWAM 2608.07468 | action denoising steps (default 20 on navhard); no video at inference | 12.0 GB + Wan2.2 34.2 GB; licence statements disagree (MIT / Apache-2.0 / other); runs navhard as released |
| DriveWAM, UNIVERSE | video steps and a KV cache (DriveWAM); video on/off (UNIVERSE) | navtest only; need a port to navhard |

Driving-specific facts that limit the idea: action denoising is already 1-3 steps in most driving planners and
most deployable driving WAMs drop the video loop at inference; a Jev call (about 0.13-0.7 s) is as long as a whole
model call (0.3-0.5 s); and a learned predictor of "would more reasoning help this scene" barely beat random in
SAGE-Drive. Driving is therefore a test of whether a judge can *rank* scenes by needed depth, not a latency win.

## Downloads a first experiment would need (nothing has been downloaded)

| Item | Size |
|---|---|
| LoopedWAM + LoopedWAM-E, LIBERO and RoboCasa-GR1 checkpoints | 9.8 GB |
| Wan2.1-T2V-1.3B VAE and text encoder | 11.9 GB |
| LIBERO-Plus assets | 6.4 GB |
| RoboCasa-GR1 assets | 4.0 GB |
| **Robotics total** | **about 32 GB** |
| NAVSIM navhard + logs + maps; LoopDrive checkpoints (LoopDrive reads stage-one cameras from the navhard package; unverified) | about 41 GB |
| the same plus the test-split cameras, which SimWAM's navhard script reads | about 168 GB |
| SimWAM checkpoint + Wan2.2-TI2V-5B (optional) | 46 GB |
